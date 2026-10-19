from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np

from autonomous_rl.config import TRACK_LIBRARY, TrackConfig


@dataclass
class Track:
    config: TrackConfig
    centerline: np.ndarray
    tangents: np.ndarray
    normals: np.ndarray
    curvatures: np.ndarray
    length: float
    cumulative_lengths: np.ndarray = None
    tree: Any = None
    track_id: str = "TRACK_02"
    track_set: str = "train"

    @classmethod
    def from_config(cls, config: TrackConfig) -> "Track":
        track_id = str(config.track_id).upper()
        if track_id not in TRACK_LIBRARY:
            track_id = "TRACK_02"
        params = TRACK_LIBRARY[track_id]
        config.track_id = track_id
        config.track_set = params.get("track_set", config.track_set or "train")
        config.track_type = params.get("track_type", config.track_type)
        config.radius = float(params.get("radius", config.radius))
        config.amplitude = float(params.get("amplitude", config.amplitude))
        config.width = float(params.get("width", config.width))

        t = np.linspace(0.0, 2.0 * math.pi, config.points, endpoint=False)
        if track_id == "TRACK_01":
            x = (config.radius + config.amplitude * np.sin(2.0 * t + 0.5)) * np.cos(t)
            y = (config.radius + config.amplitude * np.sin(2.0 * t + 0.8)) * np.sin(t)
        elif track_id == "TRACK_02":
            x = (config.radius + config.amplitude * np.sin(3.0 * t + 0.3)) * np.cos(t)
            y = (config.radius + config.amplitude * np.sin(2.0 * t + 1.1)) * np.sin(t)
        elif track_id == "TRACK_03":
            x = (config.radius + config.amplitude * np.sin(4.0 * t + 0.9)) * np.cos(t)
            y = (config.radius + 0.65 * config.amplitude * np.sin(3.0 * t + 1.7)) * np.sin(t)
        elif track_id == "TRACK_04":
            x = (config.radius + config.amplitude * np.sin(2.0 * t + 1.2) + 0.5 * config.amplitude * np.sin(5.0 * t)) * np.cos(t)
            y = (config.radius + 0.85 * config.amplitude * np.sin(2.5 * t + 0.7)) * np.sin(t)
        else:
            x = (config.radius + config.amplitude * np.sin(3.0 * t + 1.5) + 0.6 * config.amplitude * np.cos(5.0 * t)) * np.cos(t)
            y = (config.radius + 0.8 * config.amplitude * np.sin(2.0 * t + 0.7) + 0.4 * config.amplitude * np.sin(6.0 * t)) * np.sin(t)

        centerline = np.column_stack([x, y]).astype(float)
        diff = np.roll(centerline, -1, axis=0) - centerline
        diff[-1] = diff[-2]
        lengths = np.linalg.norm(diff, axis=1)
        tangents = np.divide(diff, lengths[:, None], out=np.zeros_like(diff), where=lengths[:, None] > 1e-8)
        tangents[lengths < 1e-8] = np.array([1.0, 0.0])

        normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
        arc_lengths = np.linalg.norm(diff, axis=1)
        total_length = float(np.sum(arc_lengths))

        curvature = np.zeros_like(t)
        for i in range(len(t)):
            prev = centerline[(i - 1) % len(centerline)]
            nxt = centerline[(i + 1) % len(centerline)]
            v1 = prev - centerline[i]
            v2 = nxt - centerline[i]
            denom = np.linalg.norm(v1) * np.linalg.norm(v2)
            if denom < 1e-8:
                curvature[i] = 0.0
                continue
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            dot = float(np.dot(v1, v2))
            angle = np.arctan2(cross, dot)
            curvature[i] = angle / max(arc_lengths[i], 1e-6)

        cumulative = np.concatenate([[0.0], np.cumsum(arc_lengths)])
        
        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(centerline)
        except Exception:
            tree = None

        return cls(
            config=config,
            centerline=centerline,
            tangents=tangents,
            normals=normals,
            curvatures=curvature,
            length=total_length,
            cumulative_lengths=cumulative,
            tree=tree,
            track_id=track_id,
            track_set=config.track_set,
        )

    def nearest_point(self, position: np.ndarray) -> Tuple[int, float, np.ndarray, np.ndarray]:
        if self.tree is not None:
            dist, idx = self.tree.query(position)
            idx = int(idx)
            return idx, float(dist), self.tangents[idx], self.normals[idx]
        deltas = self.centerline - position
        distances_sq = np.sum(deltas * deltas, axis=1)
        idx = int(np.argmin(distances_sq))
        return idx, float(math.sqrt(distances_sq[idx])), self.tangents[idx], self.normals[idx]

    def progress(self, position: np.ndarray) -> float:
        idx, _, _, _ = self.nearest_point(position)
        if self.cumulative_lengths is not None and idx < len(self.cumulative_lengths):
            return float(self.cumulative_lengths[idx] / max(self.length, 1e-6))
        arc_lengths = np.linalg.norm(np.roll(self.centerline, -1, axis=0) - self.centerline, axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(arc_lengths)])
        return float(cumulative[idx] / max(self.length, 1e-6))

    def cross_track_error(self, position: np.ndarray) -> float:
        idx, _, _, normal = self.nearest_point(position)
        delta = position - self.centerline[idx]
        return float(np.dot(delta, normal))

    def boundary_distance(self, position: np.ndarray) -> float:
        _, dist, _, _ = self.nearest_point(position)
        return dist

    def distance_to_boundary(self, position: np.ndarray) -> float:
        return self.boundary_distance(position) - self.config.width / 2.0

    def is_off_track(self, position: np.ndarray) -> bool:
        return self.distance_to_boundary(position) > 0.2

    def sample_point(self, progress: float) -> np.ndarray:
        idx = int(round(progress * (len(self.centerline) - 1))) % len(self.centerline)
        return self.centerline[idx]

    def sample_tangent(self, progress: float) -> np.ndarray:
        idx = int(round(progress * (len(self.centerline) - 1))) % len(self.centerline)
        return self.tangents[idx]

    def lane_bounds(self, progress: float) -> tuple[float, float]:
        return (-self.config.width / 2.0, self.config.width / 2.0)
