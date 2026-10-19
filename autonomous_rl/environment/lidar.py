from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from autonomous_rl.config import LidarConfig
from autonomous_rl.environment.track import Track


class LidarSensor:
    def __init__(self, config: LidarConfig, track: Track):
        self.config = config
        self.track = track

    def scan(self, x: float, y: float, heading: float, obstacles: Iterable[tuple[float, float, float]] | None = None):
        if obstacles is None:
            obstacles = []
        obstacles = list(obstacles)
        angles = np.linspace(-self.config.field_of_view / 2.0, self.config.field_of_view / 2.0, self.config.num_beams)
        readings = np.empty(len(angles), dtype=np.float32)
        max_dist = float(self.config.max_range)
        sample_steps = max(16, min(32, self.config.num_beams))

        for idx, angle in enumerate(angles):
            ray_angle = heading + angle
            cos_a = math.cos(ray_angle)
            sin_a = math.sin(ray_angle)
            local = max_dist

            # 1. Analytical Ray-Circle intersection for obstacles (O(1))
            for ox, oy, radius in obstacles:
                r_eff = radius + 0.5
                vx = ox - x
                vy = oy - y
                t_proj = vx * cos_a + vy * sin_a
                d_perp_sq = (vx * vx + vy * vy) - (t_proj * t_proj)
                if d_perp_sq <= r_eff * r_eff:
                    h = math.sqrt(max(0.0, r_eff * r_eff - d_perp_sq))
                    t1 = t_proj - h
                    if t1 >= 0.0:
                        local = min(local, t1)
                    elif t_proj + h >= 0.0:
                        local = 0.0

            # 2. Boundary detection with coarse-to-fine stepping
            step_size = max_dist / float(sample_steps)
            curr_dist = 0.0
            prev_dist = 0.0
            found_boundary = False
            for step_idx in range(1, sample_steps + 1):
                curr_dist = min(max_dist, step_idx * step_size)
                if curr_dist >= local:
                    break
                px = x + cos_a * curr_dist
                py = y + sin_a * curr_dist
                if self.track.is_off_track((px, py)):
                    # Refine crossing point between prev_dist and curr_dist
                    low, high = prev_dist, curr_dist
                    for _ in range(4):
                        mid = 0.5 * (low + high)
                        mx = x + cos_a * mid
                        my = y + sin_a * mid
                        if self.track.is_off_track((mx, my)):
                            high = mid
                        else:
                            low = mid
                    local = min(local, high)
                    found_boundary = True
                    break
                prev_dist = curr_dist

            readings[idx] = np.clip(local / max_dist, 0.0, 1.0)
        return readings

    @property
    def shape(self):
        return (self.config.num_beams,)
