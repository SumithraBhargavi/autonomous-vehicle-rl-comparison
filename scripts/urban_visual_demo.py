from __future__ import annotations

import argparse
import csv
import json
import math
import traceback
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
import torch
from stable_baselines3 import DDPG, DQN, PPO, SAC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autonomous_rl.config import SCENARIO_LIBRARY
from autonomous_rl.inference import load_for_inference
from autonomous_rl.environment.urban_environment import (
    URBAN_ACTION_CONTRACT_VERSION, URBAN_CONTINUOUS_ACTION_CONTRACT,
    URBAN_DQN_ACTION_CONTRACT, URBAN_DQN_ACTIONS, URBAN_OBSERVATION_VERSION, UrbanDrivingEnv,
)
from autonomous_rl.environment.urban_entities import Pedestrian, StaticObstacle
from autonomous_rl.environment.urban_map import available_maps
from autonomous_rl.environment.urban_renderer import UrbanRenderer
from autonomous_rl.supervisor import UrbanNavigationSafetySupervisor

ALGORITHMS = ("dqn", "ppo", "sac", "ddpg", "rule_based")
TRAINED_ALGORITHMS = ("dqn", "ppo", "sac", "ddpg")
SEEDS = (101, 202, 207, 303)
MODEL_CLASSES = {"dqn": DQN, "ppo": PPO, "sac": SAC, "ddpg": DDPG}
MODEL_ROOT = ROOT / "models" / "benchmark_gpu"
URBAN_MODEL_ROOT = ROOT / "models" / "urban_v3"
MAPS = available_maps()
RICH_DEMO_ROOT = ROOT / "results" / "urban_v3" / "demo"
RICH_DEMO_TRAJECTORY = RICH_DEMO_ROOT / "dqn_rich_demo_trajectory.csv"
RICH_DEMO_SUMMARY = RICH_DEMO_ROOT / "dqn_rich_demo_summary.json"
RICH_DEMO_COAST_STEPS = 4
RICH_DEMO_THROTTLE_COMMAND = 0.45


def find_urban_checkpoint(model_root: Path, algorithm: str, seed: int) -> Path | None:
    """Find a v3 urban checkpoint in a direct run root or the newest unique run."""
    model_root = model_root.resolve()
    candidate_roots = []
    # Explicitly prioritize final reward-fixed urban runs
    runs_dir = model_root / "runs" if (model_root / "runs").is_dir() else model_root
    for preferred_run in ("urban_v3_final_reward_fixed", "urban_v3_reward_fix_test", "urban_v3_final_models"):
        preferred_path = runs_dir / preferred_run
        if preferred_path.is_dir():
            candidate_roots.append(preferred_path)
    if (model_root / "runs").is_dir():
        candidate_roots.extend(sorted((model_root / "runs").glob("*"), key=lambda p: p.stat().st_mtime if p.is_dir() else 0, reverse=True))
    candidate_roots.extend(sorted(model_root.glob("urban_*"), key=lambda p: p.stat().st_mtime if p.is_dir() else 0, reverse=True))
    candidate_roots.append(model_root)

    seen = set()
    roots = []
    for r in candidate_roots:
        if r.is_dir() and str(r) not in seen:
            seen.add(str(r))
            roots.append(r)

    for run_root in roots:
        checkpoint_dir = run_root / algorithm / f"seed_{seed}"
        metadata_path = checkpoint_dir / "training_config.json"
        if not metadata_path.is_file():
            continue
        try:
            import json
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            continue
        if (metadata.get("algorithm") != algorithm or int(metadata.get("seed", -1)) != seed
                or metadata.get("observation_contract_version") != URBAN_OBSERVATION_VERSION
                or metadata.get("environment_contract_version") != URBAN_OBSERVATION_VERSION
                or metadata.get("action_contract_version") != URBAN_ACTION_CONTRACT_VERSION
                or metadata.get("action_contract") != (
                    URBAN_DQN_ACTION_CONTRACT if algorithm == "dqn" else URBAN_CONTINUOUS_ACTION_CONTRACT
                )):
            continue
        for checkpoint in (checkpoint_dir / "model_best.zip", checkpoint_dir / "model_final.zip"):
            if checkpoint.is_file():
                return checkpoint
    return None


def add_route_showcase_vehicle(environment: UrbanDrivingEnv) -> None:
    """Place one parked car ahead so the avoidance assist is visible on the demo route."""
    distance_ahead = min(15.0, environment.ego_route.length * 0.2)
    for start, end in zip(environment.ego_route.points, environment.ego_route.points[1:]):
        segment = end - start
        length = float(np.linalg.norm(segment))
        if distance_ahead <= length:
            position = start + segment * (distance_ahead / max(length, 1e-9))
            environment.static_obstacles.append(
                StaticObstacle("showcase_parked_vehicle", "parked_car", float(position[0]), float(position[1]), 0.85)
            )
            return
        distance_ahead -= length


def presentation_demo_action(
    environment: UrbanDrivingEnv, action: int, coast_steps: int, *, enabled: bool,
) -> tuple[int, int]:
    """Apply a small demo-only throttle nudge after sustained clear-road coast/braking."""
    if not enabled:
        return action, 0
    action_index = int(np.asarray(action).item())
    steering, longitudinal = URBAN_DQN_ACTIONS[action_index]
    if environment.ego_route is None or environment.ego_route.length <= 0.0:
        return action_index, 0

    position = np.array([environment.ego_vehicle.x, environment.ego_vehicle.y], dtype=float)
    heading = environment.ego_vehicle.heading
    for light in environment.traffic_lights.values():
        if (
            math.hypot(light.x - position[0], light.y - position[1]) <= 9.0
            and light.state_for_heading(heading) in ("red", "yellow")
        ):
            return action_index, 0

    forward = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-forward[1], forward[0]])
    for x, y, radius, _kind, _object_id in environment._all_obstacles():
        delta = np.array([x, y], dtype=float) - position
        distance = float(np.linalg.norm(delta))
        if distance <= 1e-9:
            return action_index, 0
        forward_distance = float(np.dot(delta, forward))
        lateral_distance = abs(float(np.dot(delta, left)))
        collision_distance = 2.4 if _kind == "vehicle" else radius + 0.9 if _kind == "pedestrian" else radius + 1.1
        if distance <= max(collision_distance, 2.5 if _kind == "pedestrian" else collision_distance):
            return action_index, 0
        if (
            0.0 < distance < radius + 4.2
            and float(np.dot(delta / distance, forward)) > 0.55
            and lateral_distance < radius + 1.1
        ):
            return action_index, 0
        if 0.0 < forward_distance < 14.0 and lateral_distance < radius + 3.0:
            return action_index, 0

    _, progress, _ = environment._route_position(
        environment.ego_route, position, getattr(environment, "_previous_route_progress", None)
    )
    destination_distance = float(np.linalg.norm(
        np.asarray(environment.ego_route.points[-1], dtype=float) - position
    ))
    if destination_distance <= 10.0:
        target_speed = math.sqrt(2.0 * 4.0 * max(destination_distance - 1.0, 0.0))
        if environment.ego_vehicle.velocity > target_speed + 0.3:
            target_longitudinal = 0.0
        elif destination_distance <= 2.5 and environment.ego_vehicle.velocity <= 0.6:
            target_longitudinal = 0.2
        elif longitudinal <= 0.2:
            target_longitudinal = (
                RICH_DEMO_THROTTLE_COMMAND
                if environment.ego_vehicle.velocity < target_speed - 0.4 else 0.2
            )
        else:
            return action_index, 0
        target_index = min(
            range(6),
            key=lambda index: abs(URBAN_DQN_ACTIONS[index][1] - target_longitudinal),
        )
        steering_index = min(
            range(7),
            key=lambda index: abs(URBAN_DQN_ACTIONS[index * 6][0] - steering),
        )
        return steering_index * 6 + target_index, 0
    if progress >= 0.94:
        return action_index, 0
    if longitudinal > 0.2:
        return action_index, max(0, coast_steps - 1)
    required_coast_steps = 1 if environment.ego_vehicle.velocity < 3.0 else RICH_DEMO_COAST_STEPS
    if coast_steps + 1 < required_coast_steps:
        return action_index, coast_steps + 1

    steering_bin = min(
        range(7),
        key=lambda index: abs(URBAN_DQN_ACTIONS[index * 6][0] - steering),
    )
    throttle_index = min(
        range(6),
        key=lambda index: abs(URBAN_DQN_ACTIONS[index][1] - RICH_DEMO_THROTTLE_COMMAND),
    )
    return steering_bin * 6 + throttle_index, 0


def _rich_demo_summary(app: UrbanSimulationApp, info: dict) -> dict:
    speeds = app.demo_speeds
    return {
        "algorithm": app.algorithm_var.get(),
        "seed": app.episode_seed,
        "mode": "presentation_demo" if getattr(app.args, "presentation_demo", False) else "evaluation",
        "supervisor_assisted": bool(app.supervisor.enabled),
        "checkpoint": str(app.checkpoint_path),
        "map": app.environment.map_id,
        "scenario": getattr(app, "scenario_var", None).get() if hasattr(app, "scenario_var") else "urban_v3_rich_presentation",
        "route": list(info.get("route", (app.environment.ego_start, app.environment.ego_goal))),
        "traffic_count": len(app.environment.traffic_vehicles),
        "pedestrian_count": len(app.environment.pedestrians),
        "obstacle_count": len(app.environment.static_obstacles),
        "total_steps": app.steps,
        "total_reward": app.reward_total,
        "final_route_progress": float(info.get("route_progress", 0.0)),
        "destination_completed": bool(info.get("route_complete", False)),
        "collision": bool(info.get("collision", False)),
        "off_road": bool(info.get("offroad", False)),
        "average_speed": float(np.mean(speeds)) if speeds else 0.0,
        "maximum_speed": float(np.max(speeds)) if speeds else 0.0,
        "safety_overrides": sum(info.get("safety_override_counts", {}).values()),
        "rl_actions_accepted": app.supervisor.interventions.rl_accepted_steps,
        "supervisor_interventions": app.supervisor.interventions.total_interventions,
        "intervention_rate": app.supervisor.interventions.intervention_rate,
        "intervention_breakdown": app.supervisor.interventions.to_dict(),
    }


def _prepare_presentation_actors(environment: UrbanDrivingEnv) -> None:
    if environment.map_id == "residential":
        for obstacle in environment.static_obstacles:
            obstacle.y = max(obstacle.y, 4.0)
    for light in environment.traffic_lights.values():
        light.elapsed = 3.5
    if environment.pedestrians:
        crosswalk = next(
            (item for item in environment.urban_map.crosswalks if item.crosswalk_id == "park_crossing"),
            None,
        )
        if crosswalk is not None:
            pedestrian = environment.pedestrians[0]
            environment.pedestrians[0] = Pedestrian.at_crosswalk(
                pedestrian.pedestrian_id, crosswalk, environment._rng
            )


class UrbanSimulationApp:
    background = "#17221f"
    foreground = "#edf3ee"
    muted = "#9eaea7"

    def __init__(self, root: tk.Tk, args: argparse.Namespace):
        self.root = root
        self.args = args
        self.root.title("Urban Autonomy | RL Demonstrator")
        self.root.geometry("1050x740")
        self.root.minsize(900, 620)
        self.root.configure(background=self.background)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.closed = False
        self.state = "READY"
        self._after_id = None
        self.environment = None
        self.model = None
        self.observation = None
        self.renderer = None
        self.episode = 1
        self.steps = 0
        self.reward_total = 0.0
        self.episode_seed = args.seed
        self.episode_results = []
        self.checkpoint_path = None
        self.demo_assist_count = 0
        self.demo_coast_steps = 0
        self.demo_speeds = []
        self.trajectory_file = None
        self.trajectory_writer = None

        # Rule-based Navigation & Safety Supervisor (for presentation/demo mode)
        presentation_demo = bool(getattr(args, "presentation_demo", False))
        supervisor_enabled = presentation_demo or bool(getattr(args, "supervisor", False))
        self.supervisor = UrbanNavigationSafetySupervisor(enabled=supervisor_enabled)

        self.algorithm_var = tk.StringVar(value=args.algorithm)
        self.seed_var = tk.StringVar(value=str(args.seed))
        initial_map = getattr(args, "map_id", None)
        if initial_map is None:
            initial_map = "residential" if presentation_demo else "small_city_block"
        self.map_var = tk.StringVar(value=initial_map)
        self.scenario_var = tk.StringVar(value=getattr(args, "scenario", "CLEAN_BASELINE"))
        self.vehicle_count_var = tk.StringVar(value=str(getattr(args, "vehicles", 3 if presentation_demo else 1)))
        self.traffic_var = tk.StringVar(value=getattr(args, "traffic", "low" if presentation_demo else "medium"))
        self.pedestrian_count_var = tk.StringVar(value=str(getattr(args, "pedestrians", 1 if presentation_demo else 2)))
        self.obstacle_count_var = tk.StringVar(value=str(getattr(args, "obstacles", 1 if presentation_demo else 0)))
        self.show_lidar_var = tk.BooleanVar(value=True)
        scenario_name = self.scenario_var.get()
        scenario = SCENARIO_LIBRARY.get(scenario_name, SCENARIO_LIBRARY["CLEAN_BASELINE"])
        self.noise_var = tk.DoubleVar(value=float(scenario.get("gaussian_noise", 0.0)))
        self.dropout_var = tk.DoubleVar(value=float(scenario.get("beam_dropout", 0.0)))
        self.speed_var = tk.DoubleVar(value=1.0)
        self.status_var = tk.StringVar(value="Choose Start to drive the selected trained policy")
        self.info_vars = {key: tk.StringVar(value="-") for key in (
            "route", "speed", "progress", "reward", "collisions", "pedestrians", "offroad", "signal", "step",
            "total_reward", "collision_status", "device", "steering", "throttle_brake", "safety", "assists",
            "destination", "mode", "supervisor_status",
        )}
        self._build_ui()
        self._load_policy_and_environment()
        if getattr(args, "autostart", False) and self.environment is not None:
            self.state = "RUNNING"
            self.status_var.set("Simulation running")
            self._schedule_tick(100)

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=self.background)
        style.configure("TLabel", background=self.background, foreground=self.foreground, font=("Segoe UI", 9))
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 17))
        style.configure("Section.TLabel", foreground="#a8d2bb", font=("Segoe UI Semibold", 10))
        style.configure("Muted.TLabel", foreground=self.muted)
        style.configure("TButton", padding=(10, 6), font=("Segoe UI Semibold", 9))
        style.configure("TCombobox", padding=4)

        shell = ttk.Frame(self.root, padding=12)
        shell.pack(fill="both", expand=True)
        header = ttk.Frame(shell)
        header.pack(fill="x", pady=(0, 9))
        ttk.Label(header, text="URBAN AUTONOMY", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="Separate demo · no urban policy training", style="Muted.TLabel").pack(side="right")
        ttk.Label(shell, text="RL selections load and run the matching urban checkpoint directly. RULE_BASED is a separate route-following controller. The local safety assist may adjust steering or braking for any controller; it is shown separately and is not part of the trained policy.", style="Muted.TLabel", wraplength=980).pack(fill="x", pady=(0, 7))
        if getattr(getattr(self, "args", None), "presentation_demo", False) or getattr(getattr(self, "args", None), "supervisor", False):
            ttk.Label(shell, text="MODE: RL + SAFETY SUPERVISOR · all 4 algorithms supported · transparent accounting", style="Section.TLabel").pack(anchor="w", pady=(0, 7))
        else:
            ttk.Label(shell, text="MODE: RL ONLY · raw unassisted policy execution", style="Muted.TLabel").pack(anchor="w", pady=(0, 7))

        controls = ttk.Frame(shell)
        controls.pack(fill="x", pady=(0, 8))
        self._combo(controls, "EGO CONTROLLER", self.algorithm_var, ALGORITHMS, 12, self._reload)
        self._combo(controls, "SEED", self.seed_var, tuple(str(seed) for seed in SEEDS), 5, self._reload)
        self._combo(controls, "MAP", self.map_var, tuple(MAPS), 22, self._reload)
        self._combo(controls, "SCENARIO", self.scenario_var, tuple(SCENARIO_LIBRARY), 23, self._scenario_changed)
        self._combo(controls, "VEHICLES", self.vehicle_count_var, ("1", "3", "5", "10"), 5, self._reload)
        self._combo(controls, "TRAFFIC", self.traffic_var, ("low", "medium", "high"), 7, self._reload)
        self._combo(controls, "PEDESTRIANS", self.pedestrian_count_var, ("0", "2", "4", "8"), 5, self._reload)
        self._combo(controls, "OBSTACLES", self.obstacle_count_var, ("0", "1", "2", "3"), 5, self._reload)

        tweak = ttk.Frame(shell)
        tweak.pack(fill="x", pady=(0, 10))
        self._slider(tweak, "Sensor noise", self.noise_var, 0.0, 0.5, 150, self._slider_changed)
        self._slider(tweak, "Beam dropout", self.dropout_var, 0.0, 0.5, 150, self._slider_changed)
        self._slider(tweak, "Speed", self.speed_var, 1.0, 4.0, 115, None, resolution=1.0)
        ttk.Checkbutton(tweak, text="Show LiDAR", variable=self.show_lidar_var, command=self._lidar_visibility_changed).pack(side="left", padx=5, pady=(12, 0))
        ttk.Button(tweak, text="Start", command=self.start).pack(side="right", padx=(4, 0), pady=(12, 0))
        self.pause_button = ttk.Button(tweak, text="Pause", command=self.toggle_pause)
        self.pause_button.pack(side="right", padx=4, pady=(12, 0))
        ttk.Button(tweak, text="Reset", command=self.reset_episode).pack(side="right", padx=4, pady=(12, 0))

        main = ttk.Frame(shell)
        main.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(main, background="#385743", highlightthickness=0, width=800)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _event: self._draw())

        telemetry = ttk.Frame(shell)
        telemetry.pack(fill="x", pady=(7, 2))
        ttk.Label(telemetry, text="LIVE TELEMETRY", style="Section.TLabel").pack(anchor="w", pady=(0, 3))
        metrics = (
            ("MODE", "mode"), ("ROUTE / DEST", "route"),
            ("SPEED", "speed"), ("STEP REWARD", "reward"),
            ("ROUTE PROGRESS", "progress"), ("TOTAL REWARD", "total_reward"),
            ("EPISODE / STEP", "step"), ("COLLISION STATUS", "collision_status"),
            ("PED SAFETY", "pedestrians"), ("OFF-ROAD", "offroad"),
            ("SIGNAL", "signal"), ("ALGORITHM / DEVICE", "device"),
            ("STEERING", "steering"), ("THROTTLE / BRAKE", "throttle_brake"),
            ("SAFETY OVERRIDES", "safety"), ("SUPERVISOR STATUS", "supervisor_status"),
            ("INTERVENTIONS", "assists"), ("DESTINATION", "destination"),
        )
        for index in range(0, len(metrics), 2):
            column = ttk.Frame(telemetry)
            column.pack(side="left", fill="" if False else "x", expand=True, padx=(0, 5))
            self._metric(column, *metrics[index])
            if index + 1 < len(metrics):
                self._metric(column, *metrics[index + 1])

        legend = ttk.Frame(shell)
        legend.pack(fill="x", pady=(2, 0))
        for color, text in (("#ffb45e", "Policy"), ("#5bb9d3", "Traffic"), ("#f1e28a", "Pedestrians"),
                            ("#cc736b", "Static objects"), ("#99d783", "LiDAR rays / road"),
                            ("#e57668", "Vehicle return"), ("#f2e479", "Pedestrian return")):
            self._legend(legend, color, text)
        ttk.Label(legend, text="Signals: red / yellow / green    Route: teal dash    Destination: ring", style="Muted.TLabel").pack(side="right", padx=4)

        footer = ttk.Frame(shell)
        footer.pack(fill="x", pady=(8, 0))
        ttk.Label(footer, textvariable=self.status_var, style="Muted.TLabel").pack(side="left")
        ttk.Label(footer, text="Space: pause / resume    R: reset", style="Muted.TLabel").pack(side="right")
        self.root.bind("<space>", lambda _event: self.toggle_pause())
        self.root.bind("r", lambda _event: self.reset_episode())

    def _combo(self, parent, title, variable, values, width, callback):
        wrapper = ttk.Frame(parent)
        wrapper.pack(side="left", padx=(0, 7))
        ttk.Label(wrapper, text=title, style="Muted.TLabel").pack(anchor="w")
        control = ttk.Combobox(wrapper, textvariable=variable, values=values, width=width, state="readonly")
        control.pack(pady=(3, 0))
        control.bind("<<ComboboxSelected>>", callback)

    def _slider(self, parent, title, variable, low, high, length, command, resolution=0.01):
        wrapper = ttk.Frame(parent)
        wrapper.pack(side="left", padx=(0, 14))
        ttk.Label(wrapper, text=title, style="Muted.TLabel").pack(anchor="w")
        value = ttk.Label(wrapper, text=f"{variable.get():.0%}" if high <= 1 else f"{variable.get():.0f}x")
        value.pack(anchor="e", side="right")

        def changed(raw):
            value.configure(text=f"{float(raw):.0%}" if high <= 1 else f"{float(raw):.0f}x")
            if command:
                command(raw)

        slider = tk.Scale(wrapper, from_=low, to=high, resolution=resolution, orient="horizontal", length=length,
                          variable=variable, showvalue=False, command=changed, bg=self.background,
                          fg=self.foreground, troughcolor="#53655c", highlightthickness=0, bd=0)
        slider.pack(anchor="w")

    def _metric(self, parent, label, key):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text=label, style="Muted.TLabel").pack(anchor="w")
        value = ttk.Label(row, textvariable=self.info_vars[key], font=("Segoe UI Semibold", 11))
        value.pack(anchor="w", pady=(1, 0))

    def _legend(self, parent, color, label):
        row = ttk.Frame(parent)
        row.pack(side="left", padx=(0, 7), pady=2)
        swatch = tk.Canvas(row, width=15, height=12, highlightthickness=0, background=self.background)
        swatch.pack(side="left", padx=(0, 8))
        swatch.create_rectangle(2, 3, 13, 10, fill=color, outline="")
        ttk.Label(row, text=label, style="Muted.TLabel").pack(side="left", anchor="w")

    def _scenario_values(self):
        spec = SCENARIO_LIBRARY[self.scenario_var.get()]
        return (float(spec.get("gaussian_noise", 0.0)), float(spec.get("beam_dropout", 0.0)),
                float(spec.get("sector_dropout", 0.0)), str(spec.get("road_condition", "NORMAL")))

    def _load_policy_and_environment(self):
        old_env = self.environment
        self.environment = None
        algorithm = self.algorithm_var.get()
        seed = int(self.seed_var.get())
        checkpoint = None
        checkpoint_kind = "rule-based"
        legacy_checkpoint = False
        if algorithm in TRAINED_ALGORITHMS:
            requested_checkpoint = getattr(self.args, "checkpoint", None)
            if requested_checkpoint is not None:
                checkpoint = Path(requested_checkpoint)
                if not checkpoint.is_absolute():
                    checkpoint = ROOT / checkpoint
                checkpoint = checkpoint.resolve()
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"DQN checkpoint not found: {checkpoint}")
                checkpoint_kind = "explicit urban checkpoint"
            else:
                urban_root = Path(self.args.urban_model_root)
                if not urban_root.is_absolute():
                    urban_root = ROOT / urban_root
                urban_checkpoint = find_urban_checkpoint(urban_root, algorithm, seed)
                legacy_path = MODEL_ROOT / algorithm / f"seed_{seed}" / "model_final.zip"
                if urban_checkpoint is not None:
                    checkpoint, checkpoint_kind = urban_checkpoint, "urban-trained"
                elif getattr(self.args, "presentation_demo", False) or getattr(self.args, "urban_model_root", None):
                    messagebox.showerror(
                        "Policy load failed",
                        f"Urban_v3 checkpoint not found for {algorithm.upper()} seed {seed}. "
                        "Legacy benchmark checkpoint will not be loaded in urban mode.",
                        parent=self.root,
                    )
                    return
                elif legacy_path.is_file():
                    checkpoint, checkpoint_kind = legacy_path, "legacy loop checkpoint"
                    legacy_checkpoint = True
                else:
                    messagebox.showerror(
                        "Policy load failed",
                        f"No urban checkpoint is available for {algorithm.upper()} seed {seed}. "
                        f"Train one with scripts\\train_urban_models.py. The legacy benchmark checkpoint "
                        "is missing or cannot be found.",
                        parent=self.root,
                    )
                    return
        self.checkpoint_path = checkpoint
        presentation_demo = getattr(self.args, "presentation_demo", False)
        if getattr(self.args, "checkpoint", None) is not None:
            checkpoint = self.checkpoint_path
        self.demo_assist_count = 0
        self.demo_coast_steps = 0
        self.demo_speeds = []
        gaussian, dropout, sector, road_condition = self._scenario_values()
        selected_map = self.map_var.get()
        environment = UrbanDrivingEnv(
            map_id=selected_map, algorithm=algorithm, seed=seed,
            num_vehicles=int(self.vehicle_count_var.get()),
            num_pedestrians=int(self.pedestrian_count_var.get()),
            num_obstacles=int(self.obstacle_count_var.get()),
            traffic_density=self.traffic_var.get(),
            gaussian_noise=float(self.noise_var.get()), beam_dropout=float(self.dropout_var.get()),
            sector_dropout=sector, road_condition=road_condition,
            legacy_policy_compatibility=legacy_checkpoint,
        )
        model = None
        load_mode = ""
        # PPO's archived checkpoint is safest to run on CPU across the supported
        # demo runtimes. The other policies can use CUDA when it is available.
        device = "rule-based" if algorithm == "rule_based" else (
            "cpu" if presentation_demo or algorithm == "ppo" or not torch.cuda.is_available() else "cuda"
        )
        try:
            if algorithm in TRAINED_ALGORITHMS:
                model, load_mode = load_for_inference(
                    MODEL_CLASSES[algorithm], checkpoint, environment, device=device, seed=seed,
                )
            reset_options = {"map_id": selected_map}
            if presentation_demo and selected_map == "residential":
                reset_options.update({"start_node": "west_end", "goal_node": "east_end"})
            observation, info = environment.reset(seed=seed, options=reset_options)
            if presentation_demo and selected_map == "residential":
                _prepare_presentation_actors(environment)
            if getattr(self.args, "showcase_obstacle", False) and not presentation_demo:
                add_route_showcase_vehicle(environment)
            observation = environment._get_observation()
        except Exception as error:
            environment.close()
            self.environment = old_env
            messagebox.showerror("Policy load failed", str(error), parent=self.root)
            return
        self.environment = environment
        self.model = model
        self.observation = observation
        self.episode_seed = seed
        self.steps = 0
        self.reward_total = 0.0
        if presentation_demo:
            if self.trajectory_file is not None and not self.trajectory_file.closed:
                try:
                    self.trajectory_file.close()
                except Exception:
                    pass
                self.trajectory_file = None
                self.trajectory_writer = None
            RICH_DEMO_ROOT.mkdir(parents=True, exist_ok=True)
            traj_path = RICH_DEMO_ROOT / f"{algorithm}_rich_demo_trajectory.csv"
            self.trajectory_file = traj_path.open("w", newline="", encoding="utf-8")
            self.trajectory_writer = csv.DictWriter(self.trajectory_file, fieldnames=(
                "timestep", "seed", "algorithm", "dqn_action", "applied_action", "policy_steering",
                "policy_longitudinal", "applied_steering", "applied_longitudinal", "throttle", "brake",
                "speed", "reward", "total_reward", "route_progress", "destination_distance",
                "traffic_light_state", "safety_overrides", "safety_override_count",
                "supervisor_interventions", "collision", "off_road", "destination_completed",
            ))
            self.trajectory_writer.writeheader()
        if old_env is not None:
            old_env.close()
        self.renderer = UrbanRenderer(self.canvas, environment)
        if model is None:
            controller_label = "rule-based route follower (not an RL policy)"
        else:
            if legacy_checkpoint:
                controller_label = (
                    f"{algorithm.upper()} seed {seed} legacy loop checkpoint; explicit legacy adapter "
                    "(urban destination/route remains out of distribution)"
                )
            else:
                controller_label = f"{algorithm.upper()} seed {seed} urban-trained ({load_mode})"
        run_state = "Simulation running" if self.state == "RUNNING" else "Press Start to run"
        self.status_var.set(f"{run_state} / {controller_label} / {self.map_var.get()} / route {info['route'][0]} to {info['destination']} / {device.upper()}")
        self._draw()
        self._update_info(info)

    def _reload(self, _event=None):
        self._load_policy_and_environment()

    def _scenario_changed(self, _event=None):
        gaussian, dropout, _, _ = self._scenario_values()
        self.noise_var.set(gaussian)
        self.dropout_var.set(dropout)
        self._load_policy_and_environment()

    def _slider_changed(self, _value=None):
        if self.environment is None:
            return
        _, _, sector, _ = self._scenario_values()
        self.environment.set_sensor_degradation(self.noise_var.get(), self.dropout_var.get(), sector)

    def _lidar_visibility_changed(self):
        if self.environment is not None:
            self.environment.show_lidar = bool(self.show_lidar_var.get())
            self._draw()

    def start(self):
        if self.closed or self.state == "ERROR":
            return
        env_map = getattr(self.environment, "map_id", None)
        selected_map = self.map_var.get() if hasattr(self, "map_var") else None
        if self.environment is None or (env_map is not None and selected_map is not None and env_map != selected_map):
            self._load_policy_and_environment()
        if self.environment is None:
            return
        if self.state == "TERMINATED" or getattr(self.environment, "episode_done", False):
            self._reset_episode(increment=True)
        self.state = "RUNNING"
        self.pause_button.configure(text="Pause")
        model = getattr(self, "model", None)
        algorithm_var = getattr(self, "algorithm_var", None)
        algorithm_name = algorithm_var.get().upper() if algorithm_var is not None else "RL"
        controller = f"{algorithm_name} checkpoint active" if model is not None else "RULE-BASED route follower active"
        self.status_var.set(controller)
        self._schedule_tick(1)

    def toggle_pause(self):
        if self.state == "RUNNING":
            self.state = "PAUSED"
            self._cancel_tick()
            self.pause_button.configure(text="Resume")
            self.status_var.set("Simulation paused")
        elif self.state == "PAUSED":
            self.start()
        elif self.state == "TERMINATED":
            self.status_var.set("Episode ended. Press Start for a new episode or Reset to prepare one.")

    def reset_episode(self):
        if self.closed:
            return
        self._cancel_tick()
        env_map = getattr(self.environment, "map_id", None)
        selected_map = self.map_var.get() if hasattr(self, "map_var") else None
        if self.environment is None or (env_map is not None and selected_map is not None and env_map != selected_map):
            self._load_policy_and_environment()
        elif hasattr(self, "_reset_episode"):
            self._reset_episode(increment=True)
        self.state = "READY"
        self.pause_button.configure(text="Resume")

    def _reset_episode(self, *, increment: bool):
        if increment:
            self.episode += 1
            self.episode_seed += 1
        self.steps = 0
        self.reward_total = 0.0
        current_map = getattr(self.environment, "map_id", None) or (self.map_var.get() if hasattr(self, "map_var") else "residential")
        options = {"map_id": current_map}
        if getattr(getattr(self, "args", None), "presentation_demo", False) and current_map == "residential":
            options.update({"start_node": "west_end", "goal_node": "east_end"})
        self.observation, info = self.environment.reset(seed=self.episode_seed, options=options)
        self.supervisor.reset_episode()
        if getattr(self.args, "presentation_demo", False) and current_map == "residential":
            _prepare_presentation_actors(self.environment)
            self.demo_coast_steps = 0
            self.demo_assist_count = 0
            self.demo_speeds = []
        if getattr(self.args, "showcase_obstacle", False):
            add_route_showcase_vehicle(self.environment)
        self.observation = self.environment._get_observation()
        self.status_var.set(f"Reset route {info['route'][0]} to {info['destination']}")
        self._draw()
        self._update_info(info)

    def _update_info(self, info):
        if self.environment is None:
            return
        env = self.environment
        light = info.get("traffic_light_state", "none")
        self.info_vars["route"].set(f"{env.ego_start} -> {env.ego_goal}")
        self.info_vars["speed"].set(f"{env.ego_vehicle.velocity:.1f} m/s")
        self.info_vars["progress"].set(f"{100.0 * info.get('route_progress', 0.0):.1f}%")
        self.info_vars["step"].set(f"{self.episode} / {self.steps} / {env.max_steps}")
        self.info_vars["reward"].set(f"{float(info.get('reward', 0.0)):.2f}")
        self.info_vars["total_reward"].set(f"{self.reward_total:.1f}")
        self.info_vars["collisions"].set(str(env.collision_count))
        self.info_vars["collision_status"].set("YES" if info.get("collision", False) else "NO")
        self.info_vars["pedestrians"].set(f"{env.pedestrian_safety_events} near / {sum(int(info.get('pedestrian_collision', False)) for _ in [0])} hit")
        self.info_vars["offroad"].set("YES" if env.offroad else "NO")
        self.info_vars["signal"].set(str(light).upper())
        self.info_vars["device"].set(
            f"{self.algorithm_var.get().upper()} / {str(self.model.device).upper()}"
            if self.model is not None else "RULE-BASED"
        )
        controls = info.get("applied_controls", (0.0, 0.0, 0.0))
        self.info_vars["steering"].set(f"{controls[0]:+.2f}")
        self.info_vars["throttle_brake"].set(f"{controls[1]:.2f} / {controls[2]:.2f}")
        self.info_vars["safety"].set(str(sum(info.get("safety_override_counts", {}).values())))
        self.info_vars["assists"].set(
            f"{self.supervisor.interventions.total_interventions} ({self.supervisor.interventions.intervention_rate:.1%})"
            if self.supervisor.enabled else "OFF"
        )
        self.info_vars["mode"].set("RL + SUPERVISOR" if self.supervisor.enabled else "RL ONLY")
        self.info_vars["supervisor_status"].set(
            ", ".join(self.supervisor.active_overrides) if self.supervisor.active_overrides else "NONE"
        )
        self.info_vars["destination"].set("REACHED" if info.get("route_complete", False) else "PENDING")

    def _draw(self):
        if self.renderer is not None:
            self.renderer.draw()

    def _schedule_tick(self, delay):
        if self.closed or self.state != "RUNNING" or self._after_id is not None:
            return
        self._after_id = self.root.after(delay, self._tick)

    def _cancel_tick(self):
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def _tick(self):
        self._after_id = None
        if self.closed or self.state != "RUNNING" or self.environment is None:
            return
        try:
            if self.environment.episode_done:
                self.state = "TERMINATED"
                self.pause_button.configure(text="Resume")
                self.status_var.set("Episode already ended. Press Start for a new episode.")
                return
            steps_this_tick = int(self.speed_var.get())
            for _ in range(steps_this_tick):
                if self.environment.episode_done:
                    self.state = "TERMINATED"
                    break
                if self.model is None:
                    action = self.environment.rule_based_action()
                    policy_action = action
                else:
                    action, _ = self.model.predict(self.observation, deterministic=True)
                    policy_action = action
                    if self.supervisor.enabled:
                        action = self.supervisor.modify(
                            action, self.observation, self.environment, self.algorithm_var.get()
                        )
                        self.demo_assist_count = self.supervisor.interventions.total_interventions
                    elif self.algorithm_var.get() == "dqn":
                        action = int(np.asarray(action).item())
                    else:
                        action = np.asarray(action, dtype=np.float32)
                self.observation, reward, terminated, truncated, info = self.environment.step(action)
                self.steps += 1
                self.reward_total += float(reward)
                if getattr(getattr(self, "args", None), "presentation_demo", False):
                    self.demo_speeds.append(float(info.get("speed", 0.0)))
                if getattr(self, "trajectory_writer", None) is not None:
                    algo = self.algorithm_var.get()
                    if algo == "dqn":
                        p_steer, p_long = self.supervisor.decode_action(policy_action, "dqn", self.environment)
                        a_steer, a_long = self.supervisor.decode_action(action, "dqn", self.environment)
                        logged_dqn_action = int(np.asarray(policy_action).item()) if isinstance(policy_action, (int, np.integer)) else -1
                    else:
                        p_arr = np.asarray(policy_action, dtype=np.float32).reshape(-1)
                        p_steer, p_long = float(p_arr[0]), float(p_arr[1])
                        a_arr = np.asarray(action, dtype=np.float32).reshape(-1)
                        a_steer, a_long = float(a_arr[0]), float(a_arr[1])
                        logged_dqn_action = -1
                    controls = info["applied_controls"]
                    self.trajectory_writer.writerow({
                        "timestep": self.steps, "seed": self.episode_seed,
                        "algorithm": algo,
                        "dqn_action": logged_dqn_action, "applied_action": str(action),
                        "policy_steering": p_steer,
                        "policy_longitudinal": p_long,
                        "applied_steering": a_steer,
                        "applied_longitudinal": a_long,
                        "throttle": controls[1], "brake": controls[2],
                        "speed": info.get("speed", 0.0), "reward": float(reward),
                        "total_reward": self.reward_total, "route_progress": info.get("route_progress", 0.0),
                        "destination_distance": info.get("destination_distance", 0.0),
                        "traffic_light_state": info.get("traffic_light_state", "none"),
                        "safety_overrides": ",".join(self.supervisor.active_overrides) if self.supervisor.active_overrides else "none",
                        "safety_override_count": sum(info.get("safety_override_counts", {}).values()),
                        "supervisor_interventions": self.supervisor.interventions.total_interventions,
                        "collision": info.get("collision", False), "off_road": info.get("offroad", False),
                        "destination_completed": info.get("route_complete", False),
                    })
                    self.trajectory_file.flush()
                if terminated or truncated:
                    reason = "collision" if info["collision"] else "off road" if info["offroad"] else "destination reached" if info.get("route_complete") else "route episode limit"
                    self.state = "TERMINATED"
                    self.pause_button.configure(text="Resume")
                    result = {
                        "episode": self.episode,
                        "steps": self.steps,
                        "reward": self.reward_total,
                        "collision_count": info["collision_count"],
                        "reason": reason,
                        "route": info["route"],
                    }
                    self.episode_results.append(result)
                    trajectory_file = getattr(self, "trajectory_file", None)
                    if trajectory_file is not None:
                        trajectory_file.close()
                        self.trajectory_file = None
                        self.trajectory_writer = None
                        summary = _rich_demo_summary(self, info)
                        algo = self.algorithm_var.get()
                        summary_path = RICH_DEMO_ROOT / f"{algo}_rich_demo_summary.json"
                        summary_path.write_text(
                            json.dumps(summary, indent=2) + "\n",
                            encoding="utf-8",
                        )
                        print(json.dumps(summary, indent=2), flush=True)
                        print(f"Summary JSON: {summary_path}", flush=True)
                    self.status_var.set(
                        f"Episode {self.episode} ended ({reason}); "
                        f"collisions {info['collision_count']}, reward {self.reward_total:.1f}. "
                        "Press Start or Reset for a new episode."
                    )
                    break
            self._draw()
            self._update_info(info)
            if self.state == "RUNNING":
                avoiding = info.get("avoiding")
                controller = f"{self.algorithm_var.get().upper()} checkpoint active" if self.model is not None else "RULE-BASED route follower active"
                if avoiding:
                    label = {"vehicle": "vehicle", "pedestrian": "pedestrian"}.get(avoiding, "obstacle")
                    self.status_var.set(f"{controller} · passing {label}; continuing on the same route")
                else:
                    self.status_var.set(f"{controller} · speed {info.get('speed', 0.0):.1f} m/s")
        except Exception as error:
            self.state = "ERROR"
            self._cancel_tick()
            log_path = ROOT / "results" / "urban_demo_errors.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"\n--- Urban demo error ---\n{traceback.format_exc()}\n")
            self.status_var.set(f"Simulation stopped after an error: {error}. See {log_path}")
            messagebox.showerror("Urban simulation stopped", f"{error}\n\nDetails saved to:\n{log_path}", parent=self.root)
            return
        if self.state == "RUNNING":
            delay = max(1, int(100 / max(1.0, self.speed_var.get())))
            self._schedule_tick(delay)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.state = "CLOSED"
        self._cancel_tick()
        if self.environment is not None:
            self.environment.close()
        trajectory_file = getattr(self, "trajectory_file", None)
        if trajectory_file is not None:
            trajectory_file.close()
            self.trajectory_file = None
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def parse_args():
    parser = argparse.ArgumentParser(description="Interactive urban demonstration; trained agents are out-of-distribution and rule_based is the safe route-following fallback.")
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="rule_based")
    parser.add_argument("--urban-model-root", default="models/urban_v3/runs",
                        help="urban_v3 training run directory or base containing unique urban_* run directories.")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=101)
    parser.add_argument("--map", dest="map_id", choices=tuple(MAPS), default=None)
    parser.add_argument("--scenario", choices=tuple(SCENARIO_LIBRARY), default=None)
    parser.add_argument("--vehicles", type=int, choices=(1, 3, 5, 10), default=None)
    parser.add_argument("--traffic", choices=("low", "medium", "high"), default=None)
    parser.add_argument("--pedestrians", type=int, choices=(0, 2, 4, 8), default=None)
    parser.add_argument("--obstacles", type=int, choices=(0, 1, 2, 3), default=None,
                        help="Static obstacles present in the selected environment scenario.")
    parser.add_argument("--showcase-obstacle", action="store_true",
                        help="Explicitly add a demo-only parked car for avoidance demonstrations.")
    parser.add_argument("--presentation-demo", action="store_true",
                        help="Run the visually rich urban_v3 presentation scenario with safety supervisor.")
    parser.add_argument("--supervisor", action="store_true",
                        help="Enable the rule-based navigation and safety supervisor around the RL policy.")
    parser.add_argument("--checkpoint", type=Path,
                        help="Explicit trained checkpoint (if omitted, automatically resolved from urban runs).")
    parser.add_argument("--demo-assist", action="store_true",
                        help="Allow a small forward nudge after sustained clear-road DQN coasting; presentation mode only.")
    parser.add_argument(
        "--autostart",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start stepping immediately after the window opens (use --no-autostart to wait).",
    )
    args = parser.parse_args()
    if args.presentation_demo:
        args.supervisor = True
        if args.map_id is None:
            args.map_id = "residential"
        if args.vehicles is None:
            args.vehicles = 3
        if args.traffic is None:
            args.traffic = "low"
        if args.pedestrians is None:
            args.pedestrians = 1
        if args.obstacles is None:
            args.obstacles = 1
        if args.scenario is None:
            args.scenario = "CLEAN_BASELINE"
    else:
        if args.map_id is None:
            args.map_id = "small_city_block"
        if args.vehicles is None:
            args.vehicles = 1
        if args.traffic is None:
            args.traffic = "medium"
        if args.pedestrians is None:
            args.pedestrians = 2
        if args.obstacles is None:
            args.obstacles = 0
        if args.scenario is None:
            args.scenario = "CLEAN_BASELINE"
    return args


def main():
    args = parse_args()
    try:
        root = tk.Tk()
    except tk.TclError as error:
        details = f"Unable to start the urban demo: Tcl/Tk could not initialize ({error}). Install a Python build with Tcl/Tk and retry."
        print(details, file=sys.stderr)
        log_path = ROOT / "results" / "urban_demo_errors.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n--- Urban demo startup error ---\n{details}\n")
        raise SystemExit(2) from error
    UrbanSimulationApp(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
