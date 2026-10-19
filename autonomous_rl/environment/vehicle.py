from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from autonomous_rl.config import VehicleConfig


@dataclass
class VehicleState:
    x: float
    y: float
    heading: float
    velocity: float
    steering_angle: float
    acceleration: float


class Vehicle:
    def __init__(self, config: VehicleConfig, x: float = 0.0, y: float = 0.0, heading: float = 0.0):
        self.config = config
        self.state = VehicleState(
            x=x,
            y=y,
            heading=heading,
            velocity=config.initial_velocity,
            steering_angle=0.0,
            acceleration=0.0,
        )

    def reset(self, x: float, y: float, heading: float, velocity: float = 0.0):
        self.state = VehicleState(
            x=x,
            y=y,
            heading=heading,
            velocity=velocity,
            steering_angle=0.0,
            acceleration=0.0,
        )

    def step(self, steering: float, throttle: float, dt: float = 0.1, brake: float = 0.0) -> None:
        steering = float(np.clip(steering, -1.0, 1.0))
        throttle = float(np.clip(throttle, 0.0, 1.0))
        brake = float(np.clip(brake, 0.0, 1.0))

        steering_angle = steering * self.config.max_steering_angle
        self.state.steering_angle = steering_angle

        effective_friction = max(0.15, float(self.config.friction))
        acceleration_limit = max(0.0, float(self.config.max_acceleration))
        braking_limit = max(0.0, float(self.config.max_brake))

        desired_accel = throttle * acceleration_limit
        braking_accel = -brake * braking_limit
        drag = self.config.drag_coefficient * self.state.velocity
        rolling = self.config.rolling_resistance * self.state.velocity
        net_accel = desired_accel + braking_accel - drag - rolling
        self.state.acceleration = net_accel * effective_friction

        next_velocity = self.state.velocity + self.state.acceleration * dt
        self.state.velocity = max(self.config.min_speed, min(self.config.max_speed, next_velocity))

        if self.state.velocity > 1e-6:
            heading_rate = (self.state.velocity / max(self.config.wheelbase, 1e-6)) * math.tan(steering_angle)
            self.state.heading += heading_rate * dt
            self.state.x += self.state.velocity * math.cos(self.state.heading) * dt
            self.state.y += self.state.velocity * math.sin(self.state.heading) * dt

    @property
    def x(self) -> float:
        return self.state.x

    @property
    def y(self) -> float:
        return self.state.y

    @property
    def heading(self) -> float:
        return self.state.heading

    @property
    def velocity(self) -> float:
        return self.state.velocity

    @property
    def steering_angle(self) -> float:
        return self.state.steering_angle

    @property
    def acceleration(self) -> float:
        return self.state.acceleration
