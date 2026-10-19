from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from autonomous_rl.environment.urban_map import Crosswalk, StaticObstacleSpec


@dataclass
class StaticObstacle:
    obstacle_id: str
    kind: str
    x: float
    y: float
    radius: float

    @classmethod
    def from_spec(cls, spec: StaticObstacleSpec) -> StaticObstacle:
        return cls(spec.obstacle_id, spec.kind, spec.position[0], spec.position[1], spec.radius)

    def as_point(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.radius)


@dataclass
class TrafficLight:
    light_id: str
    x: float
    y: float
    elapsed: float = 0.0

    # Short cycles keep the interactive demo moving while retaining safe phases.
    cycle: float = 11.0
    green_duration: float = 4.0
    yellow_duration: float = 1.0
    all_red_duration: float = 0.5

    @property
    def phase(self) -> str:
        time_in_cycle = self.elapsed % self.cycle
        if time_in_cycle < self.green_duration:
            return "vertical_green"
        if time_in_cycle < self.green_duration + self.yellow_duration:
            return "vertical_yellow"
        if time_in_cycle < self.green_duration + self.yellow_duration + self.all_red_duration:
            return "all_red_walk"
        offset = time_in_cycle - self.green_duration - self.yellow_duration - self.all_red_duration
        if offset < self.green_duration:
            return "horizontal_green"
        if offset < self.green_duration + self.yellow_duration:
            return "horizontal_yellow"
        return "all_red_walk"

    @property
    def color(self) -> str:
        if "green" in self.phase:
            return "green"
        if "yellow" in self.phase:
            return "yellow"
        return "red"

    @property
    def walk_allowed(self) -> bool:
        return self.phase == "all_red_walk"

    def state_for_heading(self, heading: float) -> str:
        horizontal = abs(math.cos(heading)) >= abs(math.sin(heading))
        phase = self.phase
        if horizontal:
            return "green" if phase == "horizontal_green" else "yellow" if phase == "horizontal_yellow" else "red"
        return "green" if phase == "vertical_green" else "yellow" if phase == "vertical_yellow" else "red"

    def step(self, dt: float) -> None:
        self.elapsed = (self.elapsed + dt) % self.cycle


@dataclass
class Pedestrian:
    pedestrian_id: int
    crosswalk_id: str
    position: np.ndarray
    start: np.ndarray
    end: np.ndarray
    speed: float
    wait_remaining: float
    radius: float = 0.35
    crossing: bool = False
    safety_events: int = 0

    @classmethod
    def at_crosswalk(
        cls,
        pedestrian_id: int,
        crosswalk: Crosswalk,
        rng: np.random.Generator,
    ) -> Pedestrian:
        direction = np.array([math.cos(math.radians(crosswalk.angle)), math.sin(math.radians(crosswalk.angle))])
        center = np.asarray(crosswalk.center, dtype=float)
        half_length = crosswalk.width / 2.0 + 2.0
        first = center - direction * half_length
        second = center + direction * half_length
        if rng.random() < 0.5:
            first, second = second, first
        return cls(
            pedestrian_id=pedestrian_id,
            crosswalk_id=crosswalk.crosswalk_id,
            position=first.copy(),
            start=first,
            end=second,
            speed=float(rng.uniform(0.8, 1.6)),
            wait_remaining=float(rng.uniform(0.5, 3.0)),
        )

    def step(self, dt: float, walk_allowed: bool) -> None:
        if not self.crossing:
            self.wait_remaining = max(0.0, self.wait_remaining - dt)
            if self.wait_remaining > 0.0 or not walk_allowed:
                return
            self.crossing = True
        delta = self.end - self.position
        distance = float(np.linalg.norm(delta))
        movement = self.speed * dt
        if distance <= movement:
            self.position = self.end.copy()
            self.start, self.end = self.end, self.start
            self.crossing = False
            self.wait_remaining = 0.5
        elif distance > 1e-9:
            self.position += delta / distance * movement

    def as_point(self) -> tuple[float, float, float]:
        return (float(self.position[0]), float(self.position[1]), self.radius)
