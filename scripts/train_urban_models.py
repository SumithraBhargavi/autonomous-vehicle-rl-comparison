from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DDPG, DQN, PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autonomous_rl.agents.registry import build_model
from autonomous_rl.environment.urban_environment import (
    URBAN_ACTION_CONTRACT_VERSION, URBAN_CONTINUOUS_ACTION_CONTRACT,
    URBAN_DQN_ACTION_CONTRACT, URBAN_DQN_ACTIONS, URBAN_DQN_LONGITUDINAL_COMMANDS,
    URBAN_OBSERVATION_VERSION, URBAN_STATE_FEATURES, UrbanDrivingEnv,
)
from autonomous_rl.environment.urban_map import available_maps

ALGORITHMS = ("dqn", "ppo", "sac", "ddpg")
MODEL_CLASSES = {"dqn": DQN, "ppo": PPO, "sac": SAC, "ddpg": DDPG}
SEEDS = (101, 202, 303)
TRAINING_METRIC_FIELDS = (
    "algorithm", "seed", "run_id", "timestep", "episode", "episode_reward", "episode_length",
    "route_progress", "destination_completed", "collision", "off_road", "average_speed",
    "maximum_speed", "acceleration_fraction", "coast_fraction", "braking_fraction",
    "safety_override_count", "sensor_noise", "beam_dropout", "scenario", "map",
)
EPISODE_METRIC_FIELDS = TRAINING_METRIC_FIELDS + ("terminal_reason",)
CHECKPOINT_METRIC_FIELDS = (
    "algorithm", "seed", "timestep", "checkpoint_path", "checkpoint_hash", "episode",
    "mean_reward", "completion_rate", "collision_rate", "offroad_rate",
    "mean_route_progress", "mean_episode_length",
)
EVALUATION_METRIC_FIELDS = (
    "algorithm", "model_seed", "evaluation_seed", "scenario", "map", "sensor_noise", "beam_dropout",
    "episode", "reward", "episode_length", "route_progress", "destination_completed", "collision",
    "off_road", "average_speed", "maximum_speed", "safety_override_count", "braking_fraction",
    "coast_fraction", "acceleration_fraction", "evaluation_phase", "run_id", "timestep",
)


def initialize_csv(path: Path, fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        handle.flush()


def append_csv_row(path: Path, fields: tuple[str, ...], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if not exists or path.stat().st_size == 0:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fields})
        handle.flush()
MODEL_SELECTION_SCENARIOS = (
    {"map_id": "small_city_block", "vehicles": 5, "pedestrians": 2, "obstacles": 1,
     "traffic": "medium", "gaussian_noise": 0.1, "beam_dropout": 0.1, "road_condition": "NORMAL"},
    {"map_id": "complex_intersections", "vehicles": 5, "pedestrians": 4, "obstacles": 1,
     "traffic": "medium", "gaussian_noise": 0.1, "beam_dropout": 0.1, "road_condition": "NORMAL"},
    {"map_id": "residential", "vehicles": 3, "pedestrians": 2, "obstacles": 2,
     "traffic": "low", "gaussian_noise": 0.1, "beam_dropout": 0.1, "road_condition": "NORMAL"},
)


def make_training_scenarios(map_ids, include_sensor_degradation=False):
    scenarios = []
    for map_id in map_ids:
        scenarios.extend((
            {"map_id": map_id, "vehicles": 1, "pedestrians": 0, "obstacles": 0, "traffic": "low",
             "gaussian_noise": 0.0, "beam_dropout": 0.0, "road_condition": "NORMAL"},
            {"map_id": map_id, "vehicles": 3, "pedestrians": 0, "obstacles": 0, "traffic": "low",
             "gaussian_noise": 0.0, "beam_dropout": 0.0, "road_condition": "NORMAL"},
            {"map_id": map_id, "vehicles": 5, "pedestrians": 2, "obstacles": 1, "traffic": "medium",
             "gaussian_noise": 0.0, "beam_dropout": 0.0, "road_condition": "NORMAL"},
            {"map_id": map_id, "vehicles": 1, "pedestrians": 0, "obstacles": 3, "traffic": "low",
             "gaussian_noise": 0.0, "beam_dropout": 0.0, "road_condition": "NORMAL"},
        ))
        if include_sensor_degradation:
            scenarios.append({
                "map_id": map_id, "vehicles": 3, "pedestrians": 2, "obstacles": 1, "traffic": "medium",
                "gaussian_noise": 0.05, "beam_dropout": 0.05, "road_condition": "REDUCED_FRICTION",
            })
    return scenarios


def create_unique_run_dir(model_root: str | Path, run_id: str | None = None) -> Path:
    base = Path(model_root)
    if not base.is_absolute():
        base = ROOT / base
    base = base.resolve()
    protected = (ROOT / "models" / "benchmark_gpu").resolve()
    if base == protected or protected.is_relative_to(base) or base.is_relative_to(protected):
        raise ValueError(f"Training output root may not be or contain the protected benchmark directory: {protected}")
    identifier = run_id or datetime.now(timezone.utc).strftime("urban_%Y%m%dT%H%M%S_%fZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", identifier):
        raise ValueError("run-id must contain only letters, digits, dot, underscore, or hyphen")
    run_dir = base / identifier
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_training_config(algorithm: str, seed: int, args: argparse.Namespace,
                        training_scenarios: list[dict], device: str,
                        resume_path: Path | None = None) -> dict:
    return {
        "algorithm": algorithm, "seed": seed, "additional_timesteps": args.timesteps,
        "device": device, "map_ids": list(args.maps),
        "observation_contract_version": URBAN_OBSERVATION_VERSION,
        "environment_contract_version": URBAN_OBSERVATION_VERSION,
        "action_contract_version": URBAN_ACTION_CONTRACT_VERSION,
        "observation_features": [*(f"lidar_{index:02d}" for index in range(32)), *URBAN_STATE_FEATURES],
        "observation_width": 50,
        "action_contract": URBAN_DQN_ACTION_CONTRACT if algorithm == "dqn" else URBAN_CONTINUOUS_ACTION_CONTRACT,
        "urban_dqn_actions": [list(action) for action in URBAN_DQN_ACTIONS] if algorithm == "dqn" else None,
        "urban_dqn_action_semantics": (
            {"steering_bins": [-1.0, -2.0 / 3.0, -1.0 / 3.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
             "longitudinal_commands": list(URBAN_DQN_LONGITUDINAL_COMMANDS),
             "longitudinal_mapping": "v2 preserved: 0=full brake, 0.1=half brake, 0.2=coast, 0.45=31.25% throttle, 0.7=62.5% throttle, 1=full throttle"}
            if algorithm == "dqn" else None
        ),
        "continuous_action_mapping": (
            {"steering": "action[0] in [-1,1]", "longitudinal": "action[1] in [-1,1]",
             "mapping": "throttle=max(action[1],0); brake=max(-action[1],0); zero coasts"}
            if algorithm != "dqn" else None
        ),
        "training_scenarios": training_scenarios,
        "model_selection_scenarios": list(MODEL_SELECTION_SCENARIOS),
        "best_model_selection": "validation destination success minus collision/off-road/red-light/overshoot rates; route completion tie-break",
        "resume_from": str(resume_path) if resume_path else None,
        "resume_checkpoint_sha256": sha256_file(resume_path) if resume_path else None,
    }


def write_fresh_training_config(path: Path, config: dict) -> None:
    """Create a new run config and fail if any file already occupies its path."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)


class RandomUrbanScenarios(gym.Wrapper):
    """Sample configurable training scenarios; validation and final test cases stay separate."""

    def __init__(self, env: UrbanDrivingEnv, seed: int, scenarios):
        super().__init__(env)
        self._rng = np.random.default_rng(seed)
        self.scenarios = tuple(dict(scenario) for scenario in scenarios)
        self.active_scenario = dict(self.scenarios[0]) if self.scenarios else {}
        if not self.scenarios:
            raise ValueError("At least one urban training scenario is required")

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        index = int(self._rng.integers(0, len(self.scenarios)))
        scenario = dict(self.scenarios[index])
        scenario["scenario"] = f"training_case_{index + 1}"
        self.active_scenario = dict(scenario)
        self.env.set_map(scenario["map_id"])
        self.env.num_vehicles = scenario["vehicles"]
        self.env.num_pedestrians = scenario["pedestrians"]
        self.env.num_obstacles = scenario["obstacles"]
        self.env.traffic_density = scenario["traffic"]
        self.env.set_sensor_degradation(scenario["gaussian_noise"], scenario["beam_dropout"])
        self.env.set_road_condition(scenario["road_condition"])
        obs, info = self.env.reset(seed=seed, options=options)
        info["training_scenario_index"] = index
        return obs, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        info["training_scenario"] = dict(self.active_scenario)
        return observation, reward, terminated, truncated, info


class TerminalProgressCallback(BaseCallback):
    """Compact live progress and Monitor episode statistics for one training run."""

    def __init__(self, algorithm: str, seed: int, total_timesteps: int,
                 refresh_seconds: float = 0.5):
        super().__init__(verbose=0)
        self.algorithm = algorithm.upper()
        self.seed = seed
        self.total_timesteps = max(1, int(total_timesteps))
        self.refresh_seconds = max(0.1, float(refresh_seconds))
        self.started_at = 0.0
        self.last_refresh = 0.0
        self.completed_episodes = 0
        self.initial_timesteps = 0
        self.bar_width = 20
        self.current_reward = 0.0
        self.current_route_progress = 0.0

    def _on_training_start(self) -> None:
        self.initial_timesteps = int(self.num_timesteps)
        self.started_at = self.last_refresh = time.monotonic()
        self._render(force=True)

    @property
    def completed_timesteps(self) -> int:
        return max(0, int(self.num_timesteps) - self.initial_timesteps)

    def _on_step(self) -> bool:
        # Monitor adds info['episode'] on completed episodes for all four SB3 algorithms.
        rewards = np.asarray(self.locals.get("rewards", ()), dtype=float).reshape(-1)
        infos = self.locals.get("infos", ())
        for index, info in enumerate(infos):
            if index < len(rewards):
                self.current_reward += float(rewards[index])
            if isinstance(info, dict):
                self.current_route_progress = float(info.get("route_progress", self.current_route_progress))
            episode = info.get("episode") if isinstance(info, dict) else None
            if episode:
                self.completed_episodes += 1
                self.current_reward = 0.0
        self._render()
        return True

    def _render(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last_refresh < self.refresh_seconds:
            return
        elapsed = max(now - self.started_at, 1e-9)
        completed = min(self.completed_timesteps, self.total_timesteps)
        fraction = completed / self.total_timesteps
        filled = int(self.bar_width * fraction)
        # Keep the live bar printable in Windows terminals using CP1252.
        bar = "=" * filled + "-" * (self.bar_width - filled)
        fps = self.completed_timesteps / elapsed
        line = (
            f"\r{self.algorithm} | Seed {self.seed} | [{bar}] {fraction * 100:3.0f}% | "
            f"{completed:,}/{self.total_timesteps:,} steps | {fps:,.0f} FPS | "
            f"Episodes: {self.completed_episodes} | Reward: {self.current_reward:.1f} | "
            f"Route: {self.current_route_progress * 100:.1f}% | Elapsed: {self._format_time(elapsed)}"
        )
        sys.stdout.write(line)
        sys.stdout.flush()
        self.last_refresh = now

    @staticmethod
    def _format_time(seconds: float) -> str:
        whole_seconds = int(seconds)
        hours, remainder = divmod(whole_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def _on_training_end(self) -> None:
        self._render(force=True)
        sys.stdout.write("\n")
        sys.stdout.flush()


class UrbanLiveMetricsCallback(BaseCallback):
    """Append and flush episode and rolling training metrics during learning."""

    def __init__(self, algorithm: str, seed: int, run_id: str, results_dir: Path,
                 flush_interval: int = 1000):
        super().__init__(verbose=0)
        self.algorithm = algorithm
        self.seed = int(seed)
        self.run_id = run_id
        self.results_dir = results_dir
        self.flush_interval = max(1, int(flush_interval))
        self.episode_index = 0
        self.episode_history: list[dict] = []
        self._reset_episode()

    def _reset_episode(self) -> None:
        self.reward = 0.0
        self.length = 0
        self.progress = 0.0
        self.destination = False
        self.collision = False
        self.offroad = False
        self.speed_sum = 0.0
        self.max_speed = 0.0
        self.accelerating = 0
        self.coasting = 0
        self.braking = 0
        self.safety_override_count = 0
        self.scenario = {}

    def _episode_row(self, terminal_reason: str = "") -> dict:
        total = max(1, self.length)
        scenario = self.scenario
        return {
            "algorithm": self.algorithm, "seed": self.seed, "run_id": self.run_id,
            "timestep": int(self.num_timesteps), "episode": self.episode_index + (1 if terminal_reason else 0),
            "episode_reward": self.reward, "episode_length": self.length,
            "route_progress": self.progress, "destination_completed": int(self.destination),
            "collision": int(self.collision), "off_road": int(self.offroad),
            "average_speed": self.speed_sum / total, "maximum_speed": self.max_speed,
            "acceleration_fraction": self.accelerating / total, "coast_fraction": self.coasting / total,
            "braking_fraction": self.braking / total, "safety_override_count": self.safety_override_count,
            "sensor_noise": scenario.get("gaussian_noise", ""), "beam_dropout": scenario.get("beam_dropout", ""),
            "scenario": scenario.get("scenario", scenario.get("training_scenario_index", "")),
            "map": scenario.get("map_id", ""), "terminal_reason": terminal_reason,
        }

    def _on_step(self) -> bool:
        rewards = np.asarray(self.locals.get("rewards", ()), dtype=float).reshape(-1)
        for index, info in enumerate(self.locals.get("infos", ())):
            if not isinstance(info, dict):
                continue
            reward = float(rewards[index]) if index < len(rewards) else float(info.get("reward", 0.0))
            self.reward += reward
            self.length += 1
            self.progress = max(self.progress, float(info.get("route_progress", 0.0)))
            self.destination = self.destination or bool(info.get("route_complete", False))
            self.collision = self.collision or bool(info.get("collision", False))
            self.offroad = self.offroad or bool(info.get("offroad", False))
            speed = float(info.get("speed", 0.0))
            self.speed_sum += speed
            self.max_speed = max(self.max_speed, speed)
            controls = info.get("applied_controls", ())
            if len(controls) >= 3:
                throttle, brake = float(controls[1]), float(controls[2])
            else:
                throttle = brake = 0.0
            if throttle > 1e-6:
                self.accelerating += 1
            elif brake > 1e-6:
                self.braking += 1
            else:
                self.coasting += 1
            overrides = info.get("safety_overrides", ())
            self.safety_override_count += int(bool(overrides))
            self.scenario = dict(info.get("training_scenario", {}))

            monitor_episode = info.get("episode")
            if monitor_episode:
                self.episode_index += 1
                row = self._episode_row("destination" if self.destination else "collision" if self.collision
                                        else "offroad" if self.offroad else "episode_limit")
                row["episode"] = self.episode_index
                append_csv_row(self.results_dir / "episode_metrics.csv", EPISODE_METRIC_FIELDS, row)
                self.episode_history.append(row)
                self._write_training_row()
                self._reset_episode()
        if self.num_timesteps % self.flush_interval == 0:
            self._write_training_row()
        return True

    def _write_training_row(self) -> None:
        append_csv_row(self.results_dir / "training_metrics.csv", TRAINING_METRIC_FIELDS,
                       self._episode_row())

    def _on_training_end(self) -> None:
        if self.length:
            self._write_training_row()


class UrbanCheckpointMetricsCallback(CheckpointCallback):
    """Save standard SB3 checkpoints and append a hash/statistics row after each save."""

    def __init__(self, *args, metrics_callback: UrbanLiveMetricsCallback,
                 metrics_path: Path, algorithm: str, seed: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.metrics_callback = metrics_callback
        self.metrics_path = metrics_path
        self.algorithm = algorithm
        self.seed = int(seed)

    def _on_step(self) -> bool:
        keep_training = super()._on_step()
        if self.n_calls % self.save_freq == 0:
            checkpoint = Path(self.save_path) / f"{self.name_prefix}_{self.num_timesteps}_steps.zip"
            if checkpoint.is_file():
                self._record(checkpoint)
        return keep_training

    def _record(self, checkpoint: Path) -> None:
        history = self.metrics_callback.episode_history
        count = len(history)
        mean = lambda field: float(np.mean([float(row[field]) for row in history])) if count else ""
        append_csv_row(self.metrics_path, CHECKPOINT_METRIC_FIELDS, {
            "algorithm": self.algorithm, "seed": self.seed, "timestep": int(self.num_timesteps),
            "checkpoint_path": str(checkpoint), "checkpoint_hash": sha256_file(checkpoint),
            "episode": count, "mean_reward": mean("episode_reward"),
            "completion_rate": mean("destination_completed"), "collision_rate": mean("collision"),
            "offroad_rate": mean("off_road"), "mean_route_progress": mean("route_progress"),
            "mean_episode_length": mean("episode_length"),
        })


class UrbanSuccessEvalCallback(BaseCallback):
    """Periodic deterministic evaluation; best model is selected by safe task completion."""

    def __init__(self, eval_freq: int, eval_episodes: int, output_dir: Path, *,
                 metrics_path: Path, algorithm: str, model_seed: int, run_id: str, verbose: int = 0):
        super().__init__(verbose)
        self.eval_freq = max(1, int(eval_freq))
        self.eval_episodes = int(eval_episodes)
        self.output_dir = output_dir
        self.metrics_path = metrics_path
        self.algorithm = algorithm
        self.model_seed = int(model_seed)
        self.run_id = run_id
        self.best_score = float("-inf")
        self.rows = []
        self.last_eval_timestep = -1

    def _on_training_start(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        history = self.output_dir / "evaluation.csv"
        if history.is_file():
            with history.open(newline="", encoding="utf-8") as handle:
                self.rows = list(csv.DictReader(handle))
        best_metrics = self.output_dir / "best_metrics.json"
        if best_metrics.is_file():
            self.best_score = float(json.loads(best_metrics.read_text(encoding="utf-8"))["selection_score"])
        if self.rows:
            self.last_eval_timestep = int(self.rows[-1]["timesteps"])

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq or self.num_timesteps == self.last_eval_timestep:
            return True
        self._evaluate()
        return True

    def evaluate_final(self) -> None:
        if self.num_timesteps != self.last_eval_timestep:
            self._evaluate()

    def _evaluate(self) -> None:
        results = []
        for eval_index in range(self.eval_episodes):
            scenario_index = eval_index % len(MODEL_SELECTION_SCENARIOS)
            eval_seed = SEEDS[(eval_index // len(MODEL_SELECTION_SCENARIOS)) % len(SEEDS)]
            scenario = MODEL_SELECTION_SCENARIOS[scenario_index]
            env = UrbanDrivingEnv(
                map_id=scenario["map_id"], algorithm=self.model.__class__.__name__.lower(),
                seed=eval_seed, num_vehicles=scenario["vehicles"], num_pedestrians=scenario["pedestrians"],
                num_obstacles=scenario["obstacles"], traffic_density=scenario["traffic"],
                gaussian_noise=scenario["gaussian_noise"], beam_dropout=scenario["beam_dropout"],
                road_condition=scenario["road_condition"],
            )
            try:
                obs, _ = env.reset(seed=eval_seed)
                reward_sum = 0.0
                reached = overshot = collision = offroad = False
                peak_progress = 0.0
                speeds = []
                acceleration_steps = coast_steps = braking_steps = override_steps = 0
                for _ in range(env.max_steps):
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    reward_sum += float(reward)
                    speeds.append(float(info.get("speed", 0.0)))
                    controls = info.get("applied_controls", ())
                    throttle, brake = (float(controls[1]), float(controls[2])) if len(controls) >= 3 else (0.0, 0.0)
                    if throttle > 1e-6:
                        acceleration_steps += 1
                    elif brake > 1e-6:
                        braking_steps += 1
                    else:
                        coast_steps += 1
                    override_steps += int(bool(info.get("safety_overrides", ())))
                    reached = reached or bool(info.get("route_complete"))
                    overshot = overshot or bool(info.get("destination_overshoot"))
                    collision = collision or bool(info.get("collision"))
                    offroad = offroad or bool(info.get("offroad"))
                    peak_progress = max(peak_progress, float(info.get("route_progress", 0.0)))
                    if terminated or truncated:
                        break
                result = {
                    "seed": eval_seed, "scenario": scenario_index,
                    "success": int(reached), "overshoot": int(overshot),
                    "collision": int(collision), "offroad": int(offroad),
                    "route_completion": peak_progress, "reward": reward_sum,
                    "traffic_light_violations": int(info.get("traffic_light_violation_count", 0)),
                    "safety_override_counts": dict(info.get("safety_override_counts", {})),
                    "duration_s": int(info.get("steps", env.episode_steps)) * 0.1,
                }
                results.append(result)
                steps = max(1, len(speeds))
                append_csv_row(self.metrics_path, EVALUATION_METRIC_FIELDS, {
                    "algorithm": self.algorithm, "model_seed": self.model_seed, "evaluation_seed": eval_seed,
                    "scenario": f"selection_combined_{scenario['map_id']}", "map": scenario["map_id"],
                    "sensor_noise": scenario["gaussian_noise"], "beam_dropout": scenario["beam_dropout"],
                    "episode": eval_index + 1, "reward": reward_sum, "episode_length": len(speeds),
                    "route_progress": peak_progress, "destination_completed": int(reached),
                    "collision": int(collision), "off_road": int(offroad),
                    "average_speed": float(np.mean(speeds)) if speeds else 0.0,
                    "maximum_speed": max(speeds, default=0.0), "safety_override_count": override_steps,
                    "braking_fraction": braking_steps / steps, "coast_fraction": coast_steps / steps,
                    "acceleration_fraction": acceleration_steps / steps,
                    "evaluation_phase": "model_selection", "run_id": self.run_id,
                    "timestep": int(self.num_timesteps),
                })
            finally:
                env.close()
        success_rate = float(np.mean([r["success"] for r in results]))
        collision_rate = float(np.mean([r["collision"] for r in results]))
        offroad_rate = float(np.mean([r["offroad"] for r in results]))
        overshoot_rate = float(np.mean([r["overshoot"] for r in results]))
        signal_violation_rate = float(np.mean([r["traffic_light_violations"] > 0 for r in results]))
        mean_progress = float(np.mean([r["route_completion"] for r in results]))
        score = (100 * success_rate - 100 * collision_rate - 100 * offroad_rate
                 - 50 * overshoot_rate - 50 * signal_violation_rate + mean_progress)
        row = {
            "timesteps": int(self.num_timesteps), "episodes": len(results),
            "success_rate": success_rate, "collision_rate": collision_rate,
            "offroad_rate": offroad_rate, "overshoot_rate": overshoot_rate,
            "traffic_light_violation_rate": signal_violation_rate,
            "mean_route_completion": mean_progress,
            "mean_duration_s": float(np.mean([r["duration_s"] for r in results])),
            "mean_reward": float(np.mean([r["reward"] for r in results])),
            "safety_override_counts": json.dumps({
                name: sum(r["safety_override_counts"].get(name, 0) for r in results)
                for name in ("obstacle_steering", "obstacle_braking", "traffic_signal_braking")
            }, sort_keys=True),
            "selection_score": score,
        }
        self.rows.append(row)
        self.last_eval_timestep = self.num_timesteps
        with (self.output_dir / "evaluation.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(self.rows)
        if score > self.best_score:
            self.best_score = score
            self.model.save(str(self.output_dir / "best_model"))
            if self.model.__class__.__name__.lower() in ("dqn", "sac", "ddpg"):
                self.model.save_replay_buffer(str(self.output_dir / "best_model_replay_buffer.pkl"))
            (self.output_dir / "best_metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        if self.verbose:
            print(f"urban eval at {self.num_timesteps}: {row}", flush=True)


def _checkpoint_metadata(checkpoint: Path) -> dict:
    metadata_path = checkpoint.parent / "training_config.json"
    if not metadata_path.is_file():
        raise ValueError(f"Cannot resume without run metadata: {metadata_path}")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _resume_replay_buffer_path(checkpoint: Path) -> Path:
    replay_path = checkpoint.with_name(checkpoint.stem + "_replay_buffer.pkl")
    if replay_path.is_file():
        return replay_path
    if checkpoint.name.startswith("checkpoint_") and checkpoint.name.endswith("_steps.zip"):
        callback_path = checkpoint.with_name(
            "checkpoint_replay_buffer_" + checkpoint.stem[len("checkpoint_"):] + ".pkl"
        )
        if callback_path.is_file():
            return callback_path
    return replay_path


def validate_resume_checkpoint(checkpoint: Path, algorithm: str, seed: int, env, device: str):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {checkpoint}")
    config = _checkpoint_metadata(checkpoint)
    if config.get("algorithm") != algorithm or int(config.get("seed", -1)) != seed:
        raise ValueError("Resume checkpoint algorithm/seed do not match the selected training run")
    if config.get("observation_contract_version") != URBAN_OBSERVATION_VERSION:
        raise ValueError("Resume checkpoint uses a different urban observation contract; start a fresh run")
    expected_action = URBAN_DQN_ACTION_CONTRACT if algorithm == "dqn" else URBAN_CONTINUOUS_ACTION_CONTRACT
    if config.get("action_contract") != expected_action:
        raise ValueError("Resume checkpoint uses a different action contract; start a fresh run")
    model = MODEL_CLASSES[algorithm].load(str(checkpoint), env=env, device=device)
    if model.__class__ is not MODEL_CLASSES[algorithm]:
        raise ValueError("Loaded resume checkpoint algorithm does not match the selected algorithm")
    if model.seed is None or int(model.seed) != seed:
        raise ValueError("Checkpoint seed does not match the selected seed")
    if model.observation_space != env.observation_space or model.action_space != env.action_space:
        raise ValueError("Resume checkpoint observation/action spaces do not match this urban environment")
    if algorithm in ("dqn", "sac", "ddpg"):
        replay_path = _resume_replay_buffer_path(checkpoint)
        if not replay_path.is_file():
            raise FileNotFoundError(f"Off-policy resume requires its replay buffer: {replay_path}")
        model.load_replay_buffer(str(replay_path))
    return model, config


def validate_resume_identity(checkpoint: Path, algorithm: str, seed: int) -> dict:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {checkpoint}")
    config = _checkpoint_metadata(checkpoint)
    if config.get("algorithm") != algorithm or int(config.get("seed", -1)) != seed:
        raise ValueError("Resume checkpoint algorithm/seed do not match the selected training run")
    if config.get("observation_contract_version") != URBAN_OBSERVATION_VERSION:
        raise ValueError("Resume checkpoint uses a different urban observation contract; start a fresh run")
    expected_action = URBAN_DQN_ACTION_CONTRACT if algorithm == "dqn" else URBAN_CONTINUOUS_ACTION_CONTRACT
    if config.get("action_contract") != expected_action:
        raise ValueError("Resume checkpoint uses a different action contract; start a fresh run")
    if algorithm in ("dqn", "sac", "ddpg"):
        replay_path = _resume_replay_buffer_path(checkpoint)
        if not replay_path.is_file():
            raise FileNotFoundError(f"Off-policy resume requires its replay buffer: {replay_path}")
    return config


def _copy_resume_selection_state(checkpoint: Path, output_dir: Path, resume_timesteps: int) -> None:
    source = checkpoint.parent
    source_selection = source / "selection_eval"
    target_selection = output_dir / "selection_eval"
    if source_selection.is_dir() and source_selection.resolve() != target_selection.resolve():
        target_selection.mkdir(parents=True, exist_ok=False)
        history = source_selection / "evaluation.csv"
        eligible_rows = []
        if history.is_file():
            with history.open(newline="", encoding="utf-8") as handle:
                eligible_rows = [row for row in csv.DictReader(handle)
                                 if int(row.get("timesteps", -1)) <= resume_timesteps]
            if eligible_rows:
                with (target_selection / "evaluation.csv").open("x", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(eligible_rows[0]))
                    writer.writeheader()
                    writer.writerows(eligible_rows)
        metrics_path = source_selection / "best_metrics.json"
        if metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if int(metrics.get("timesteps", resume_timesteps + 1)) <= resume_timesteps:
                shutil.copy2(metrics_path, target_selection / "best_metrics.json")
                for name in ("best_model.zip", "best_model_replay_buffer.pkl"):
                    source_artifact = source_selection / name
                    if source_artifact.is_file():
                        shutil.copy2(source_artifact, target_selection / name)
                for name in ("model_best.zip", "model_best_replay_buffer.pkl"):
                    source_artifact = source / name
                    if source_artifact.is_file():
                        shutil.copy2(source_artifact, output_dir / name)


def write_run_summary(path: Path, summary: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary.replace(path)


def train_one(algorithm: str, seed: int, args: argparse.Namespace, run_dir: Path,
              training_scenarios: list[dict]) -> dict:
    output_dir = run_dir / algorithm / f"seed_{seed}"
    if args.resume:
        if not output_dir.is_dir():
            raise FileNotFoundError(f"Resume output directory does not exist: {output_dir}")
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto" or algorithm == "ppo":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; use --device cpu or auto")
    device_label = f"CUDA ({torch.cuda.get_device_name(0)})" if device == "cuda" else "CPU"
    print(f"\n=== Starting {algorithm.upper()} | seed {seed} | device {device_label} | run {run_dir.name} ===",
          flush=True)

    base_env = UrbanDrivingEnv(
        map_id=training_scenarios[0]["map_id"], algorithm=algorithm, seed=seed, num_vehicles=1, num_pedestrians=0,
        num_obstacles=0, traffic_density="low",
    )
    env = Monitor(RandomUrbanScenarios(base_env, seed, training_scenarios))
    try:
        resume_path = None
        resume_config = None
        if args.resume:
            resume_path = Path(args.resume)
            if not resume_path.is_absolute():
                resume_path = ROOT / resume_path
            model, resume_config = validate_resume_checkpoint(resume_path, algorithm, seed, env, device)
            _copy_resume_selection_state(resume_path, output_dir, int(model.num_timesteps))
        else:
            model = build_model(algorithm, env, seed=seed, device=device)

        effective_timesteps = int(args.timesteps)
        if args.resume:
            remaining_timesteps = effective_timesteps - int(model.num_timesteps)
            if remaining_timesteps <= 0:
                raise ValueError(
                    f"Resume checkpoint already reached the requested {effective_timesteps:,}-step run"
                )
            effective_timesteps = remaining_timesteps
        if algorithm == "ppo":
            rollout = int(model.n_steps)
            effective_timesteps = max(rollout, ((effective_timesteps + rollout - 1) // rollout) * rollout)
        config = make_training_config(algorithm, seed, args, training_scenarios, device, resume_path)
        config["observation_width"] = int(env.observation_space.shape[0])
        config["effective_timesteps"] = effective_timesteps
        if not args.resume:
            write_fresh_training_config(output_dir / "training_config.json", config)

        live_metrics_callback = UrbanLiveMetricsCallback(
            algorithm, seed, run_dir.name, args.results_dir,
        )
        checkpoint_callback = UrbanCheckpointMetricsCallback(
            save_freq=max(1, args.checkpoint_interval), save_path=str(output_dir),
            name_prefix="checkpoint", save_replay_buffer=algorithm in ("dqn", "sac", "ddpg"),
            save_vecnormalize=False, metrics_callback=live_metrics_callback,
            metrics_path=args.results_dir / "checkpoint_metrics.csv", algorithm=algorithm, seed=seed,
        )
        evaluation_callback = UrbanSuccessEvalCallback(
            eval_freq=args.eval_interval, eval_episodes=args.eval_episodes,
            output_dir=output_dir / "selection_eval", verbose=0,
            metrics_path=args.results_dir / "evaluation_metrics.csv", algorithm=algorithm,
            model_seed=seed, run_id=run_dir.name,
        )
        progress_callback = TerminalProgressCallback(algorithm, seed, effective_timesteps)
        model.learn(
            total_timesteps=effective_timesteps,
            callback=CallbackList([progress_callback, live_metrics_callback, checkpoint_callback, evaluation_callback]),
            reset_num_timesteps=not args.resume,
            progress_bar=False,
        )
        evaluation_callback.evaluate_final()
        model.save(str(output_dir / "model_final"))
        if algorithm in ("dqn", "sac", "ddpg"):
            model.save_replay_buffer(str(output_dir / "model_final_replay_buffer.pkl"))
        checkpoint_callback._record(output_dir / "model_final.zip")
        best_checkpoint = evaluation_callback.output_dir / "best_model.zip"
        if best_checkpoint.is_file():
            shutil.copy2(best_checkpoint, output_dir / "model_best.zip")
            best_buffer = evaluation_callback.output_dir / "best_model_replay_buffer.pkl"
            if best_buffer.is_file():
                shutil.copy2(best_buffer, output_dir / "model_best_replay_buffer.pkl")
        print(
            f"Finished {algorithm.upper()} | Seed {seed} | "
            f"{min(progress_callback.completed_timesteps, effective_timesteps):,}/{effective_timesteps:,} steps | "
            f"Episodes: {progress_callback.completed_episodes} | "
            f"Elapsed: {TerminalProgressCallback._format_time(time.monotonic() - progress_callback.started_at)}",
            flush=True,
        )
        return {
            "algorithm": algorithm, "seed": seed, "status": "completed",
            "timesteps": int(model.num_timesteps), "checkpoint": str(output_dir / "model_final.zip"),
            "device": device_label,
        }
    finally:
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train urban-specific checkpoints without touching benchmark checkpoints.")
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--timesteps", type=int, default=200_704, help="Additional training steps per algorithm/seed.")
    parser.add_argument("--checkpoint-interval", type=int, default=10_000)
    parser.add_argument("--eval-interval", type=int, default=20_000)
    parser.add_argument("--eval-episodes", type=int, choices=(3, 6, 9), default=9)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--maps", nargs="+", choices=tuple(available_maps()), default=list(available_maps()))
    parser.add_argument("--include-sensor-degradation", action=argparse.BooleanOptionalAction, default=True,
                        help="Include mild sensor degradation and reduced-friction cases in training; held-out high-degradation evaluation remains separate.")
    parser.add_argument("--model-root", default="models/urban_v3/runs",
                        help="Base directory for unique urban run directories; benchmark paths are protected.")
    parser.add_argument("--results-root", default="results/urban_v3",
                        help="Base directory for live CSVs and run summaries; a unique run-id subdirectory is created.")
    parser.add_argument("--run-id", help="Optional new unique run-directory name; it must not already exist.")
    parser.add_argument("--resume", help="Resume one checkpoint in the existing --run-id; requires exactly one --algorithm and one --seed.")
    parser.add_argument("--continue-run", action="store_true",
                        help="Append new, not-yet-started algorithm/seed runs to an existing --run-id.")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Create unique run/config files and exit without initializing or training models.")
    return parser.parse_args()


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.timesteps <= 0 or parsed.checkpoint_interval <= 0 or parsed.eval_interval <= 0:
        raise SystemExit("timesteps and callback intervals must be positive")
    if len(set(parsed.algorithms)) != len(parsed.algorithms) or len(set(parsed.seeds)) != len(parsed.seeds):
        raise SystemExit("algorithms and seeds must not contain duplicates")
    if parsed.resume and (len(parsed.algorithms) != 1 or len(parsed.seeds) != 1):
        raise SystemExit("--resume requires exactly one algorithm and exactly one seed")
    if parsed.resume and parsed.continue_run:
        raise SystemExit("--resume and --continue-run cannot be combined")
    if (parsed.resume or parsed.continue_run) and not parsed.run_id:
        raise SystemExit("--resume and --continue-run require the existing --run-id")
    if (parsed.resume or parsed.continue_run) and parsed.prepare_only:
        raise SystemExit("--prepare-only cannot be combined with --resume or --continue-run")
    if not parsed.maps:
        raise SystemExit("Select at least one map")
    try:
        training_scenarios = make_training_scenarios(parsed.maps, parsed.include_sensor_degradation)
        if parsed.resume or parsed.continue_run:
            if parsed.resume:
                resume_path = Path(parsed.resume)
                if not resume_path.is_absolute():
                    resume_path = ROOT / resume_path
                validate_resume_identity(resume_path, parsed.algorithms[0], parsed.seeds[0])
            model_root = Path(parsed.model_root)
            if not model_root.is_absolute():
                model_root = ROOT / model_root
            run_dir = (model_root.resolve() / parsed.run_id).resolve()
            if not run_dir.is_dir():
                raise FileNotFoundError(f"Existing model run does not exist: {run_dir}")
            if parsed.resume:
                expected_output = (run_dir / parsed.algorithms[0] / f"seed_{parsed.seeds[0]}").resolve()
                if resume_path.resolve().parent != expected_output:
                    raise ValueError("Resume checkpoint must belong to the selected existing run and seed directory")
            results_root = Path(parsed.results_root)
            if not results_root.is_absolute():
                results_root = ROOT / results_root
            results_dir = (results_root.resolve() / parsed.run_id).resolve()
            experiment_config = json.loads((results_dir / "config.json").read_text(encoding="utf-8"))
            if (
                experiment_config.get("run_id") != parsed.run_id
                or experiment_config.get("environment_contract_version") != URBAN_OBSERVATION_VERSION
                or experiment_config.get("action_contract_version") != URBAN_ACTION_CONTRACT_VERSION
                or experiment_config.get("timesteps_per_run") != parsed.timesteps
                or experiment_config.get("map_ids") != parsed.maps
                or experiment_config.get("training_scenarios") != training_scenarios
            ):
                raise ValueError("Resume options do not match the existing urban_v3 experiment contract")
            for filename in ("training_metrics.csv", "episode_metrics.csv",
                             "checkpoint_metrics.csv", "evaluation_metrics.csv", "summary.json"):
                if not (results_dir / filename).is_file():
                    raise FileNotFoundError(f"Existing run is missing required resume data: {results_dir / filename}")
            parsed.results_dir = results_dir
            run_summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
            if run_summary.get("run_id") != parsed.run_id or int(run_summary.get("planned_runs", 0)) != 12:
                raise ValueError("Existing run summary does not match the requested 12-run experiment")
            for algorithm in parsed.algorithms:
                for seed in parsed.seeds:
                    output_dir = run_dir / algorithm / f"seed_{seed}"
                    completed = any(
                        item.get("algorithm") == algorithm and int(item.get("seed", -1)) == seed
                        and item.get("status") == "completed"
                        for item in run_summary.get("completed_runs", [])
                    )
                    if parsed.resume and algorithm == parsed.algorithms[0] and seed == parsed.seeds[0]:
                        if completed or (output_dir / "model_final.zip").exists():
                            raise ValueError("The selected algorithm/seed already has a final model; refusing duplicate training")
                    elif parsed.continue_run and (completed or output_dir.exists()):
                        raise ValueError(
                            f"{algorithm.upper()} seed {seed} already has run output or a completion record; refusing duplicate training"
                        )
            run_summary["status"] = "running"
            run_summary.pop("finished_utc", None)
            write_run_summary(results_dir / "summary.json", run_summary)
        else:
            run_dir = create_unique_run_dir(parsed.model_root, parsed.run_id)
        if parsed.prepare_only:
            for algorithm in parsed.algorithms:
                for seed in parsed.seeds:
                    output = run_dir / algorithm / f"seed_{seed}"
                    output.mkdir(parents=True, exist_ok=False)
                    config = make_training_config(algorithm, seed, parsed, training_scenarios,
                                                 parsed.device if parsed.device != "auto" else "auto")
                    write_fresh_training_config(output / "training_config.json", config)
            print(f"Prepared training configurations under {run_dir}; no models were initialized or trained.", flush=True)
            raise SystemExit(0)
        if not (parsed.resume or parsed.continue_run):
            results_root = Path(parsed.results_root)
            if not results_root.is_absolute():
                results_root = ROOT / results_root
            parsed.results_dir = results_root.resolve() / run_dir.name
            parsed.results_dir.mkdir(parents=True, exist_ok=False)
            for filename, fields in (
                ("training_metrics.csv", TRAINING_METRIC_FIELDS),
                ("episode_metrics.csv", EPISODE_METRIC_FIELDS),
                ("checkpoint_metrics.csv", CHECKPOINT_METRIC_FIELDS),
                ("evaluation_metrics.csv", EVALUATION_METRIC_FIELDS),
            ):
                initialize_csv(parsed.results_dir / filename, fields)
        config_document = {
            "run_id": run_dir.name, "created_utc": datetime.now(timezone.utc).isoformat(),
            "algorithms": parsed.algorithms, "seeds": parsed.seeds, "timesteps_per_run": parsed.timesteps,
            "device": parsed.device, "map_ids": parsed.maps, "training_scenarios": training_scenarios,
            "evaluation_policy": "common deterministic evaluations; held-out severe degradation evaluated after training",
            "environment_contract_version": URBAN_OBSERVATION_VERSION,
            "action_contract_version": URBAN_ACTION_CONTRACT_VERSION,
            "trainer_arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(parsed).items()},
        }
        if not (parsed.resume or parsed.continue_run):
            with (parsed.results_dir / "config.json").open("x", encoding="utf-8") as handle:
                json.dump(config_document, handle, indent=2)
            with (parsed.results_dir / "README.md").open("x", encoding="utf-8") as handle:
                handle.write(
                    f"# Urban v3 experiment `{run_dir.name}`\n\n"
                    "Training CSVs are append-only and flushed while each run is active. The original benchmark and "
                    "FINAL_EXPERIMENT_CONTRACT.md are not used as output paths.\n\n"
                    "Reproduce training with:\n\n"
                    f"```powershell\n.\\.venv-urban312\\Scripts\\python.exe scripts\\train_urban_models.py "
                    f"--algorithms dqn ppo sac ddpg --seeds 101 202 303 --timesteps 200704 --device auto "
                    f"--checkpoint-interval 10000 --eval-interval 200704 --eval-episodes 3 "
                    f"--run-id {run_dir.name}\n```\n\n"
                    "After training, the runner invokes `scripts/urban_v3_results.py` to evaluate the fixed held-out "
                    "matrix and create comparison tables and figures. New experiments must use unique run IDs; "
                    "use `--continue-run` only to add planned, not-yet-started seeds to this experiment, or "
                    "`--resume` to continue one seed from its checkpoint.\n"
                )
            run_summary = {
                "run_id": run_dir.name, "status": "running", "planned_runs": len(parsed.algorithms) * len(parsed.seeds),
                "completed_runs": [], "failed_runs": [], "model_directory": str(run_dir),
                "results_directory": str(parsed.results_dir),
            }
            write_run_summary(parsed.results_dir / "summary.json", run_summary)
        print(f"Urban training run output: {run_dir}", flush=True)
        print(f"Live experiment metrics: {parsed.results_dir}", flush=True)
        print("Validation scenarios select the best checkpoint; final held-out scenarios are reserved for post-training evaluation.", flush=True)
        for algorithm in parsed.algorithms:
            for seed in parsed.seeds:
                try:
                    result = train_one(algorithm, seed, parsed, run_dir, training_scenarios)
                    run_summary["completed_runs"] = [
                        item for item in run_summary["completed_runs"]
                        if not (item.get("algorithm") == algorithm and int(item.get("seed", -1)) == seed)
                    ]
                    run_summary["completed_runs"].append(result)
                    run_summary["failed_runs"] = [
                        item for item in run_summary["failed_runs"]
                        if not (item.get("algorithm") == algorithm and int(item.get("seed", -1)) == seed)
                    ]
                except Exception as run_error:
                    failure = {"algorithm": algorithm, "seed": seed,
                               "error": f"{type(run_error).__name__}: {run_error}"}
                    run_summary["failed_runs"].append(failure)
                    print(f"FAILED {algorithm.upper()} | seed {seed}: {failure['error']}", file=sys.stderr, flush=True)
                write_run_summary(parsed.results_dir / "summary.json", run_summary)
        run_summary["status"] = "completed" if not run_summary["failed_runs"] and len(run_summary["completed_runs"]) == run_summary["planned_runs"] else "incomplete"
        run_summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_run_summary(parsed.results_dir / "summary.json", run_summary)
        print(f"Run status: {run_summary['status']} | completed={len(run_summary['completed_runs'])} | failed={len(run_summary['failed_runs'])}", flush=True)
        completed_runs = {
            (item.get("algorithm"), int(item.get("seed", -1)))
            for item in run_summary["completed_runs"] if item.get("status") == "completed"
        }
        expected_runs = {(algo, seed) for algo in parsed.algorithms for seed in parsed.seeds}
        if run_summary["status"] == "completed" and completed_runs == expected_runs:
            print("Starting the fixed held-out robustness evaluation matrix.", flush=True)
            command = [
                sys.executable, str(ROOT / "scripts" / "urban_v3_results.py"),
                "--model-root", str(run_dir), "--results-dir", str(parsed.results_dir),
                "--run-id", run_dir.name,
            ]
            result = subprocess.run(command, cwd=ROOT, check=False)
            run_summary["postprocessing_exit_code"] = result.returncode
            if result.returncode:
                run_summary["status"] = "postprocessing_failed"
            write_run_summary(parsed.results_dir / "summary.json", run_summary)
            if result.returncode:
                raise RuntimeError(f"Held-out evaluation/analysis exited with {result.returncode}; see matrix_evaluation_status.json")
        if run_summary["failed_runs"]:
            raise RuntimeError(f"{len(run_summary['failed_runs'])} training runs failed; details are in {parsed.results_dir / 'summary.json'}")
    except Exception as error:
        print(f"\nERROR: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise
