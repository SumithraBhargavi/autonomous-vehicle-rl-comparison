from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

TRACK_LIBRARY: dict[str, dict[str, Any]] = {
    "TRACK_01": {
        "track_set": "train",
        "track_type": "simple",
        "radius": 52.0,
        "amplitude": 8.0,
        "width": 10.0,
        "start_x": 0.0,
        "start_y": -1.0,
        "start_heading": 0.0,
    },
    "TRACK_02": {
        "track_set": "train",
        "track_type": "medium",
        "radius": 42.0,
        "amplitude": 14.0,
        "width": 8.5,
        "start_x": 0.0,
        "start_y": -1.0,
        "start_heading": 0.0,
    },
    "TRACK_03": {
        "track_set": "train",
        "track_type": "high_curvature",
        "radius": 30.0,
        "amplitude": 22.0,
        "width": 7.5,
        "start_x": 0.0,
        "start_y": -1.0,
        "start_heading": 0.0,
    },
    "TRACK_04": {
        "track_set": "validation",
        "track_type": "complex",
        "radius": 38.0,
        "amplitude": 16.0,
        "width": 8.0,
        "start_x": 0.0,
        "start_y": -1.0,
        "start_heading": 0.0,
    },
    "TRACK_05": {
        "track_set": "test",
        "track_type": "unseen",
        "radius": 48.0,
        "amplitude": 18.0,
        "width": 8.0,
        "start_x": 0.0,
        "start_y": -1.0,
        "start_heading": 0.0,
    },
}

ROAD_CONDITIONS: dict[str, float] = {
    "NORMAL": 1.0,
    "REDUCED_FRICTION": 0.55,
}

SCENARIO_LIBRARY: dict[str, dict[str, Any]] = {
    "CLEAN_BASELINE": {
        "gaussian_noise": 0.0,
        "beam_dropout": 0.0,
        "sector_dropout": 0.0,
        "traffic_density": "low",
        "road_condition": "NORMAL",
        "track_id": "TRACK_02",
    },
    "NOISE_10": {"gaussian_noise": 0.1, "beam_dropout": 0.0, "sector_dropout": 0.0, "traffic_density": "low", "road_condition": "NORMAL", "track_id": "TRACK_02"},
    "NOISE_25": {"gaussian_noise": 0.25, "beam_dropout": 0.0, "sector_dropout": 0.0, "traffic_density": "low", "road_condition": "NORMAL", "track_id": "TRACK_02"},
    "NOISE_50": {"gaussian_noise": 0.5, "beam_dropout": 0.0, "sector_dropout": 0.0, "traffic_density": "low", "road_condition": "NORMAL", "track_id": "TRACK_02"},
    "DROPOUT_10": {"gaussian_noise": 0.0, "beam_dropout": 0.1, "sector_dropout": 0.0, "traffic_density": "medium", "road_condition": "NORMAL", "track_id": "TRACK_02"},
    "DROPOUT_25": {"gaussian_noise": 0.0, "beam_dropout": 0.25, "sector_dropout": 0.0, "traffic_density": "medium", "road_condition": "NORMAL", "track_id": "TRACK_02"},
    "DROPOUT_50": {"gaussian_noise": 0.0, "beam_dropout": 0.5, "sector_dropout": 0.0, "traffic_density": "high", "road_condition": "NORMAL", "track_id": "TRACK_02"},
    "COMBINED_DEGRADATION": {"gaussian_noise": 0.25, "beam_dropout": 0.25, "sector_dropout": 0.05, "traffic_density": "medium", "road_condition": "REDUCED_FRICTION", "track_id": "TRACK_03"},
    "UNSEEN_TRACK": {"gaussian_noise": 0.0, "beam_dropout": 0.0, "sector_dropout": 0.0, "traffic_density": "low", "road_condition": "NORMAL", "track_id": "TRACK_05"},
    "TRAFFIC_LOW": {"gaussian_noise": 0.0, "beam_dropout": 0.0, "sector_dropout": 0.0, "traffic_density": "low", "road_condition": "NORMAL", "track_id": "TRACK_02"},
    "TRAFFIC_MEDIUM": {"gaussian_noise": 0.0, "beam_dropout": 0.0, "sector_dropout": 0.0, "traffic_density": "medium", "road_condition": "NORMAL", "track_id": "TRACK_03"},
    "TRAFFIC_HIGH": {"gaussian_noise": 0.0, "beam_dropout": 0.0, "sector_dropout": 0.0, "traffic_density": "high", "road_condition": "NORMAL", "track_id": "TRACK_04"},
    "LOW_FRICTION": {"gaussian_noise": 0.0, "beam_dropout": 0.0, "sector_dropout": 0.0, "traffic_density": "low", "road_condition": "REDUCED_FRICTION", "track_id": "TRACK_02"},
}


@dataclass
class VehicleConfig:
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    velocity: float = 0.0
    acceleration: float = 0.0
    steering_angle: float = 0.0
    wheelbase: float = 2.8
    max_steering_angle: float = 0.6
    max_speed: float = 24.0
    min_speed: float = 0.0
    max_acceleration: float = 4.0
    acceleration_limit: float = 4.0
    max_brake: float = 8.0
    braking_deceleration: float = 8.0
    drag_coefficient: float = 0.12
    rolling_resistance: float = 0.05
    friction: float = 1.0
    road_condition: str = "NORMAL"
    initial_velocity: float = 0.0
    state_noise_std: float = 0.0


@dataclass
class TrackConfig:
    width: float = 8.0
    track_id: str = "TRACK_02"
    track_set: str = "train"
    track_type: str = "medium"
    radius: float = 42.0
    amplitude: float = 14.0
    start_x: float = 0.0
    start_y: float = -1.0
    start_heading: float = 0.0
    points: int = 2200
    lane_offset: float = 0.0


@dataclass
class LidarConfig:
    num_beams: int = 32
    field_of_view: float = math.radians(270)
    max_range: float = 30.0
    sensor_noise: float = 0.0
    beam_dropout: float = 0.0
    obstacle_distance_scale: float = 1.0


@dataclass
class TrafficConfig:
    enabled: bool = False
    density: str = "low"
    behavior: str = "constant_speed"
    max_vehicles: int = 3
    speed_range: tuple[float, float] = (2.0, 7.0)
    random_seed: int = 0

    @property
    def vehicle_count(self) -> int:
        mapping = {"none": 0, "low": 2, "medium": 4, "high": 7}
        return mapping.get(self.density.lower(), 0)


@dataclass
class RewardConfig:
    center_weight: float = 1.5
    progress_weight: float = 2.0
    speed_weight: float = 0.6
    steering_weight: float = 0.1
    collision_penalty: float = -25.0
    offroad_penalty: float = -20.0
    lap_bonus: float = 40.0
    alive_weight: float = 0.02
    stability_weight: float = 0.05
    cte_weight: float = 0.5


@dataclass
class DegradationConfig:
    gaussian_noise: float = 0.0
    beam_dropout: float = 0.0
    sector_dropout: float = 0.0
    bias: float = 0.0
    outlier_rate: float = 0.0
    temporal_failure: float = 0.0
    aggregation: str = "none"


@dataclass
class TrainingConfig:
    total_timesteps: int = 20000
    eval_episodes: int = 10
    track_types: List[str] = field(default_factory=lambda: ["TRACK_01", "TRACK_02", "TRACK_03"])
    train_tracks: List[str] = field(default_factory=lambda: ["TRACK_01", "TRACK_02", "TRACK_03"])
    validation_tracks: List[str] = field(default_factory=lambda: ["TRACK_04"])
    test_tracks: List[str] = field(default_factory=lambda: ["TRACK_05"])
    random_seed: int = 42
    env_name: str = "autonomous-driving-v0"
    algorithm: str = "ppo"
    render: bool = False
    use_traffic: bool = True
    friction: float = 1.0
    scenario_name: str = "CLEAN_BASELINE"
    sensor_degradation: DegradationConfig = field(default_factory=DegradationConfig)
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    track: TrackConfig = field(default_factory=TrackConfig)
    lidar: LidarConfig = field(default_factory=LidarConfig)
    traffic: TrafficConfig = field(default_factory=TrafficConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    @classmethod
    def default(cls) -> "TrainingConfig":
        return cls()

    def scenario_library(self) -> Dict[str, Dict[str, Any]]:
        return SCENARIO_LIBRARY

    def generate_scenario(self, seed: int | None = None, track_set: str | None = None) -> Dict[str, Any]:
        rng = np.random.default_rng(seed if seed is not None else self.random_seed)
        if track_set is None:
            if self.test_tracks and np.random.default_rng(0).integers(0, 2) == 0:
                track_set = "test"
            else:
                track_set = "train"
        if track_set == "train":
            track_pool = list(self.train_tracks)
        elif track_set == "validation":
            track_pool = list(self.validation_tracks)
        elif track_set == "test":
            track_pool = list(self.test_tracks)
        else:
            track_pool = list(self.train_tracks)
        track_id = str(rng.choice(track_pool)) if track_pool else "TRACK_02"
        friction_mode = "NORMAL" if rng.random() > 0.2 else "REDUCED_FRICTION"
        traffic_density = str(rng.choice(["none", "low", "medium", "high"]))
        gaussian = float(rng.choice([0.0, 0.1, 0.25, 0.5]))
        dropout = float(rng.choice([0.0, 0.1, 0.25, 0.5]))
        return {
            "seed": int(rng.integers(0, 2**31 - 1)),
            "track_id": track_id,
            "track_set": track_set,
            "friction": friction_mode,
            "traffic_density": traffic_density,
            "gaussian_noise": gaussian,
            "beam_dropout": dropout,
            "sector_dropout": 0.0,
            "scenario_name": f"{track_id}_{friction_mode}_{traffic_density}",
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_timesteps": self.total_timesteps,
            "eval_episodes": self.eval_episodes,
            "track_types": self.track_types,
            "train_tracks": self.train_tracks,
            "validation_tracks": self.validation_tracks,
            "test_tracks": self.test_tracks,
            "random_seed": self.random_seed,
            "algorithm": self.algorithm,
            "render": self.render,
            "scenario_name": self.scenario_name,
        }


DEFAULT_CONFIG = TrainingConfig.default()
