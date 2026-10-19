from __future__ import annotations

from typing import Any

from stable_baselines3 import DQN, DDPG, PPO, SAC

from gymnasium import spaces


def build_model(algorithm: str, env, seed: int = 0, **kwargs: Any):
    name = algorithm.lower()
    base_env = getattr(env, "unwrapped", env)
    is_urban_env = hasattr(base_env, "ego_route") and hasattr(base_env, "set_sensor_degradation")
    if name not in ("dqn",) and is_urban_env and not getattr(base_env, "legacy_policy_compatibility", False):
        expected_low = [-1.0, -1.0]
        expected_high = [1.0, 1.0]
        if (not isinstance(env.action_space, spaces.Box)
                or env.action_space.shape != (2,)
                or env.action_space.low.tolist() != expected_low
                or env.action_space.high.tolist() != expected_high):
            raise ValueError("urban_v3 continuous policies require normalized steering and longitudinal actions in [-1, 1]")
    defaults = {
        "verbose": 0,
        "seed": seed,
        "device": "cuda",
    }
    defaults.update(kwargs)

    if name == "dqn":
        return DQN(
            "MlpPolicy",
            env,
            learning_rate=1e-4,
            buffer_size=20000,
            learning_starts=1000,
            batch_size=32,
            train_freq=4,
            target_update_interval=1000,
            exploration_fraction=0.15,
            exploration_final_eps=0.05,
            policy_kwargs={"net_arch": [64, 64]},
            **defaults,
        )

    if name == "ppo":
        if "device" not in kwargs:
            defaults["device"] = "cpu"
        return PPO(
            "MlpPolicy",
            env,
            n_steps=2048,
            batch_size=64,
            learning_rate=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            policy_kwargs={"net_arch": [64, 64]},
            **defaults,
        )

    if name == "sac":
        return SAC(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            batch_size=256,
            buffer_size=100000,
            train_freq=4,
            gradient_steps=4,
            policy_kwargs={"net_arch": [64, 64]},
            **defaults,
        )

    if name == "ddpg":
        import numpy as np
        from stable_baselines3.common.noise import NormalActionNoise
        n_actions = env.action_space.shape[-1]
        action_noise = kwargs.pop("action_noise", NormalActionNoise(mean=np.zeros(n_actions), sigma=0.15 * np.ones(n_actions)))
        return DDPG(
            "MlpPolicy",
            env,
            learning_rate=1e-4,
            batch_size=128,
            buffer_size=100000,
            train_freq=4,
            gradient_steps=4,
            action_noise=action_noise,
            policy_kwargs={"net_arch": [64, 64]},
            **defaults,
        )

    raise ValueError(f"Unsupported algorithm: {algorithm}")
