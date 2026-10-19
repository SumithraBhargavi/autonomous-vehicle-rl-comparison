from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from scripts.train_urban_models import (
    MODEL_SELECTION_SCENARIOS,
    create_unique_run_dir,
    make_training_config,
    make_training_scenarios,
    validate_resume_checkpoint,
    validate_resume_identity,
    write_fresh_training_config,
)
from autonomous_rl.environment.urban_environment import URBAN_OBSERVATION_VERSION
from autonomous_rl.config import ROAD_CONDITIONS


def test_unique_training_run_rejects_existing_directory_without_changing_files(tmp_path):
    base = tmp_path / "runs"
    run_dir = create_unique_run_dir(base, "audit_run")
    existing = run_dir / "checkpoint.zip"
    existing.write_bytes(b"protected")
    with pytest.raises(FileExistsError):
        create_unique_run_dir(base, "audit_run")
    assert existing.read_bytes() == b"protected"


def test_training_root_protects_benchmark_directory(tmp_path):
    from scripts.train_urban_models import ROOT

    benchmark_root = ROOT / "models" / "benchmark_gpu"
    if benchmark_root.is_dir():
        with pytest.raises(ValueError, match="protected benchmark"):
            create_unique_run_dir(benchmark_root, "forbidden")


def test_fresh_training_configuration_can_be_created_without_model_training(tmp_path):
    args = argparse.Namespace(
        timesteps=1234,
        maps=["small_city_block", "residential"],
        include_sensor_degradation=True,
    )
    scenarios = make_training_scenarios(args.maps, args.include_sensor_degradation)
    assert all(scenario not in MODEL_SELECTION_SCENARIOS for scenario in scenarios)
    assert {scenario["map_id"] for scenario in scenarios} == set(args.maps)
    assert {scenario["road_condition"] for scenario in scenarios} <= set(ROAD_CONDITIONS)
    config = make_training_config("dqn", 101, args, scenarios, "cpu")
    target = tmp_path / "training_config.json"
    write_fresh_training_config(target, config)
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["observation_contract_version"] == URBAN_OBSERVATION_VERSION
    assert data["observation_width"] == 50
    assert data["seed"] == 101 and data["algorithm"] == "dqn"
    with pytest.raises(FileExistsError):
        write_fresh_training_config(target, config)
    assert json.loads(target.read_text(encoding="utf-8")) == data


def test_prepare_only_cli_creates_config_without_model_or_checkpoint(tmp_path):
    import os
    import subprocess
    import sys
    from scripts.train_urban_models import ROOT

    command = [
        sys.executable, str(ROOT / "scripts" / "train_urban_models.py"),
        "--algorithms", "dqn", "--seeds", "101", "--maps", "small_city_block",
        "--timesteps", "100", "--model-root", str(tmp_path / "runs"),
        "--run-id", "config_only", "--prepare-only", "--no-include-sensor-degradation",
    ]
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(command, capture_output=True, text=True, check=True, env=environment)
    output = tmp_path / "runs" / "config_only" / "dqn" / "seed_101"
    assert (output / "training_config.json").is_file()
    assert not list(output.rglob("*.zip"))
    assert "no models were initialized or trained" in result.stdout


def test_terminal_progress_is_encodable_in_windows_legacy_terminal(monkeypatch):
    import time
    from scripts.train_urban_models import TerminalProgressCallback

    class Cp1252Output:
        encoding = "cp1252"
        def __init__(self):
            self.value = ""
        def write(self, value):
            value.encode(self.encoding)
            self.value += value
        def flush(self):
            pass

    output = Cp1252Output()
    monkeypatch.setattr("scripts.train_urban_models.sys.stdout", output)
    callback = TerminalProgressCallback("dqn", 101, 100)
    callback.initial_timesteps = 0
    callback.num_timesteps = 25
    callback.started_at = time.monotonic() - 2
    callback.completed_episodes = 3
    callback._render(force=True)
    assert "DQN | Seed 101" in output.value
    assert "25%" in output.value
    assert "25/100 steps" in output.value
    assert "Episodes: 3" in output.value
    assert "Elapsed: 00:00:02" in output.value


def test_resume_rejects_old_observation_contract_before_loading_checkpoint(tmp_path):
    run = tmp_path / "old" / "dqn" / "seed_101"
    run.mkdir(parents=True)
    checkpoint = run / "checkpoint.zip"
    checkpoint.write_bytes(b"legacy weights are not loaded")
    (run / "training_config.json").write_text(json.dumps({"algorithm": "dqn", "seed": 101}), encoding="utf-8")
    with pytest.raises(ValueError, match="different urban observation contract"):
        validate_resume_identity(checkpoint, "dqn", 101)


def test_resume_rejects_algorithm_or_seed_mismatch(tmp_path):
    run = tmp_path / "urban_v3" / "ppo" / "seed_202"
    run.mkdir(parents=True)
    checkpoint = run / "checkpoint.zip"
    checkpoint.write_bytes(b"unused")
    (run / "training_config.json").write_text(json.dumps({
        "algorithm": "ppo", "seed": 202, "observation_contract_version": URBAN_OBSERVATION_VERSION,
        "action_contract": "continuous_steer_signed_longitudinal_v3",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="algorithm/seed"):
        validate_resume_identity(checkpoint, "ppo", 101)


def test_off_policy_resume_requires_saved_replay_buffer(tmp_path):
    run = tmp_path / "urban_v3" / "sac" / "seed_303"
    run.mkdir(parents=True)
    checkpoint = run / "checkpoint.zip"
    checkpoint.write_bytes(b"unused")
    (run / "training_config.json").write_text(json.dumps({
        "algorithm": "sac", "seed": 303, "observation_contract_version": URBAN_OBSERVATION_VERSION,
        "action_contract": "continuous_steer_signed_longitudinal_v3",
    }), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="replay buffer"):
        validate_resume_identity(checkpoint, "sac", 303)


@pytest.mark.parametrize("algorithm", ("dqn", "sac", "ddpg"))
@pytest.mark.parametrize("replay_name", (
    "checkpoint_100_steps_replay_buffer.pkl",
    "checkpoint_replay_buffer_100_steps.pkl",
))
def test_resume_loads_replay_buffer_only_for_matching_contract(tmp_path, monkeypatch, algorithm, replay_name):
    import gymnasium as gym
    import scripts.train_urban_models as trainer

    run = tmp_path / "urban_v3" / algorithm / "seed_101"
    run.mkdir(parents=True)
    checkpoint = run / "checkpoint_100_steps.zip"
    checkpoint.write_bytes(b"checkpoint placeholder")
    replay = run / replay_name
    replay.write_bytes(b"replay placeholder")
    (run / "training_config.json").write_text(json.dumps({
        "algorithm": algorithm, "seed": 101, "observation_contract_version": URBAN_OBSERVATION_VERSION,
        "action_contract": "urban_dqn_v3" if algorithm == "dqn" else "continuous_steer_signed_longitudinal_v3",
    }), encoding="utf-8")

    class FakeModel:
        seed = 101
        def __init__(self):
            self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(50,), dtype=float)
            self.action_space = gym.spaces.Discrete(42) if algorithm == "dqn" else gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=float)
            self.restored = None
        @classmethod
        def load(cls, *_args, **_kwargs):
            return cls()
        def load_replay_buffer(self, path):
            self.restored = Path(path)

    monkeypatch.setitem(trainer.MODEL_CLASSES, algorithm, FakeModel)
    model, _ = validate_resume_checkpoint(checkpoint, algorithm, 101, FakeModel(), "cpu")
    assert model.restored == replay


def test_resume_selection_history_is_limited_to_resume_checkpoint(tmp_path):
    import csv
    from scripts.train_urban_models import _copy_resume_selection_state

    source = tmp_path / "old_run" / "dqn" / "seed_101"
    selection = source / "selection_eval"
    selection.mkdir(parents=True)
    checkpoint = source / "checkpoint_100_steps.zip"
    checkpoint.write_bytes(b"unchanged")
    with (selection / "evaluation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("timesteps", "selection_score"))
        writer.writeheader()
        writer.writerows(({"timesteps": 50, "selection_score": 1}, {"timesteps": 150, "selection_score": 9}))
    output = tmp_path / "new_run" / "dqn" / "seed_101"
    output.mkdir(parents=True)
    _copy_resume_selection_state(checkpoint, output, 100)
    with (output / "selection_eval" / "evaluation.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["timesteps"]) for row in rows] == [50]
    assert checkpoint.read_bytes() == b"unchanged"
