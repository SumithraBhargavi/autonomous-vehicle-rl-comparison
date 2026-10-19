from __future__ import annotations

from pathlib import Path
import json
from typing import Any

from stable_baselines3.common.save_util import load_from_zip_file


def load_for_inference(model_class, checkpoint: str | Path, env, *, device: str = "cpu", seed: int = 0):
    """Load a checkpoint, falling back to policy-only restore for stale optimizer formats.

    Optimizer state is unused during deterministic inference. The fallback is
    restricted to the SB3 optimizer parameter-group mismatch and verifies the
    saved observation/action spaces before copying policy tensors.
    """
    checkpoint = Path(checkpoint)
    metadata_path = checkpoint.parent / "training_config.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        version = metadata.get("environment_contract_version", metadata.get("observation_contract_version"))
        if version == "urban_v2":
            raise ValueError("urban_v2 checkpoints are incompatible with urban_v3 and are rejected")
        if version is not None and version != "urban_v3":
            raise ValueError(f"Unsupported urban checkpoint contract: {version}")
        if version == "urban_v3":
            from autonomous_rl.environment.urban_environment import (
                URBAN_ACTION_CONTRACT_VERSION, URBAN_CONTINUOUS_ACTION_CONTRACT,
                URBAN_DQN_ACTION_CONTRACT,
            )
            if metadata.get("action_contract_version") != URBAN_ACTION_CONTRACT_VERSION:
                raise ValueError("Checkpoint is missing the current urban_v3 action-contract version")
            algorithm_name = model_class.__name__.lower()
            expected_action = URBAN_DQN_ACTION_CONTRACT if algorithm_name == "dqn" else URBAN_CONTINUOUS_ACTION_CONTRACT
            if metadata.get("action_contract") != expected_action:
                raise ValueError("Checkpoint action contract does not match urban_v3")
    try:
        return model_class.load(str(checkpoint), env=env, device=device), "full_checkpoint"
    except ValueError as error:
        if "parameter group" not in str(error) and "optimizer" not in str(error).lower():
            raise

    data, parameters, _ = load_from_zip_file(str(checkpoint), device=device)
    if data is None or parameters is None or "policy" not in parameters:
        raise ValueError(f"Checkpoint has no policy state for inference: {checkpoint}")
    if data.get("observation_space") != env.observation_space:
        raise ValueError(
            "Checkpoint observation space does not match the selected environment adapter; "
            "the input contract will not be silently changed."
        )
    if data.get("action_space") != env.action_space:
        raise ValueError(
            "Checkpoint action space does not match the selected environment; "
            "the action contract will not be silently changed."
        )

    # SB3's project registry uses the same MLP policy architecture for these
    # benchmark policies. Build a fresh inference shell, then restore policy
    # weights only; the incompatible optimizer state is deliberately omitted.
    from autonomous_rl.agents.registry import build_model

    algorithm = {"DQN": "dqn", "PPO": "ppo", "SAC": "sac", "DDPG": "ddpg"}.get(model_class.__name__)
    if algorithm is None:
        raise ValueError(f"Unsupported inference model class: {model_class.__name__}")
    model = build_model(algorithm, env, seed=seed, device=device)
    model.set_parameters({"policy": parameters["policy"]}, exact_match=False, device=device)
    model.policy.set_training_mode(False)
    return model, "policy_weights_only_optimizer_incompatible"
