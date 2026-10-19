from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from autonomous_rl.config import TrafficConfig
from autonomous_rl.environment.track import Track


@dataclass
class TrafficVehicle:
    progress: float
    lane_offset: float
    speed: float
    behavior: str = "constant_speed"
    radius: float = 1.2
    heading: float = 0.0
    x: float = 0.0
    y: float = 0.0
    acceleration: float = 0.0

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)


class TrafficManager:
    def __init__(self, track: Track, config: TrafficConfig, rng: np.random.Generator | None = None):
        self.track = track
        self.config = config
        self.rng = rng if rng is not None else np.random.default_rng(config.random_seed)
        self.vehicles: list[TrafficVehicle] = []
        self._spawn_vehicles()

    def _spawn_vehicles(self):
        if not self.config.enabled:
            self.vehicles = []
            return
        count = self.config.vehicle_count
        for _ in range(count):
            progress = self.rng.random()
            lane_offset = self.rng.uniform(-2.0, 2.0)
            speed = self.rng.uniform(*self.config.speed_range)
            behavior = self.rng.choice(["constant_speed", "variable_speed"])
            vehicle = TrafficVehicle(progress=progress, lane_offset=lane_offset, speed=speed, behavior=behavior)
            point = self.track.sample_point(progress)
            tangent = self.track.sample_tangent(progress)
            normal = np.array([-tangent[1], tangent[0]])
            vehicle.x = float(point[0] + normal[0] * lane_offset)
            vehicle.y = float(point[1] + normal[1] * lane_offset)
            vehicle.heading = math.atan2(tangent[1], tangent[0])
            self.vehicles.append(vehicle)

    def step(self, dt: float):
        for vehicle in self.vehicles:
            if vehicle.behavior == "variable_speed":
                vehicle.acceleration = self.rng.normal(0.0, 0.8)
                target_range = self.config.speed_range
                dynamic_speed = vehicle.speed + vehicle.acceleration * dt
                vehicle.speed = float(np.clip(dynamic_speed, target_range[0], target_range[1]))
            else:
                vehicle.acceleration = 0.0

            vehicle.progress = (vehicle.progress + (vehicle.speed * dt) / max(self.track.length, 1e-6)) % 1.0
            point = self.track.sample_point(vehicle.progress)
            tangent = self.track.sample_tangent(vehicle.progress)
            normal = np.array([-tangent[1], tangent[0]])
            vehicle.heading = math.atan2(tangent[1], tangent[0])
            vehicle.x = float(point[0] + normal[0] * vehicle.lane_offset)
            vehicle.y = float(point[1] + normal[1] * vehicle.lane_offset)

    def as_points(self) -> list[tuple[float, float, float]]:
        return [(float(vehicle.x), float(vehicle.y), float(vehicle.radius)) for vehicle in self.vehicles]
