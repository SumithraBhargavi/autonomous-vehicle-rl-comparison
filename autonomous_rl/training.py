from __future__ import annotations

from pathlib import Path

from autonomous_rl.agents.registry import build_model
from autonomous_rl.config import TrainingConfig
from autonomous_rl.environment.driving_env import make_env


def train_algorithm(algorithm: str, config: TrainingConfig, track_type: str = "medium", seed: int = 0, total_timesteps: int | None = None):
    env = make_env(config=config, track_type=track_type, algorithm=algorithm, seed=seed)
    model = build_model(algorithm, env, seed=seed)
    steps = total_timesteps or config.total_timesteps
    model.learn(total_timesteps=steps)
    path = Path("models") / algorithm
    path.mkdir(parents=True, exist_ok=True)
    model.save(path / f"{algorithm}_{track_type}_{seed}")
    env.close()
    return model
