from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from stable_baselines3 import DDPG, DQN, PPO, SAC

from autonomous_rl.environment.driving_env import make_env


MODEL_LOADERS = {
    "dqn": DQN.load,
    "ppo": PPO.load,
    "sac": SAC.load,
    "ddpg": DDPG.load,
}


def evaluate_model(model, env, episodes: int = 5):
    results = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        cumulative_reward = 0.0
        cte_history = []
        lap_complete = False
        collision = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            cumulative_reward += float(reward)
            cte_history.append(float(info.get("cte", 0.0)))
            lap_complete = bool(info.get("lap_complete", False) or lap_complete)
            collision = bool(info.get("collision", False) or collision)
            done = bool(terminated or truncated)
        results.append({
            "reward": cumulative_reward,
            "cte": float(np.mean(cte_history)) if cte_history else 0.0,
            "lap_complete": lap_complete,
            "collision": collision,
        })
    return results


def run_evaluation(algorithm: str, model_path: str, save_dir: str = "results"):
    env = make_env(algorithm=algorithm)
    loader = MODEL_LOADERS[algorithm.lower()]
    model = loader(model_path)
    performance = evaluate_model(model, env, episodes=5)
    out_dir = Path(save_dir)
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / f"{algorithm}_evaluation.json", "w", encoding="utf-8") as handle:
        json.dump(performance, handle, indent=2)
    env.close()
    return performance
