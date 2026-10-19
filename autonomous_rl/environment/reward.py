from __future__ import annotations

import numpy as np

from autonomous_rl.config import RewardConfig


def compute_reward(
    vehicle_state,
    track,
    prev_progress: float,
    current_progress: float,
    cross_track_error: float,
    collision: bool,
    off_track: bool,
    lap_completed: bool,
    config: RewardConfig,
    return_components: bool = False,
):
    d_progress = current_progress - prev_progress
    if d_progress < -0.5:
        d_progress += 1.0
    elif d_progress > 0.5:
        d_progress -= 1.0
    progress_gain = d_progress * 100.0
    center_term = max(0.0, 1.0 - abs(cross_track_error) / max(track.config.width / 2.0, 1e-6))
    speed_term = vehicle_state.velocity / max(1.0, 20.0)
    stability_penalty = abs(vehicle_state.velocity) * 0.02

    reward = 0.0
    reward += config.progress_weight * progress_gain
    reward += config.center_weight * center_term
    reward += config.speed_weight * speed_term
    reward += config.alive_weight
    reward += -config.stability_weight * stability_penalty
    reward += -config.cte_weight * abs(cross_track_error) / max(track.config.width / 2.0, 1e-6)

    if lap_completed:
        reward += config.lap_bonus
    if collision:
        reward += config.collision_penalty
    if off_track:
        reward += config.offroad_penalty

    components = {
        "progress_reward": float(config.progress_weight * progress_gain),
        "speed_reward": float(config.speed_weight * speed_term),
        "cte_penalty": float(-config.cte_weight * abs(cross_track_error) / max(track.config.width / 2.0, 1e-6)),
        "collision_penalty": float(config.collision_penalty if collision else 0.0),
        "offroad_penalty": float(config.offroad_penalty if off_track else 0.0),
        "stability_penalty": float(-config.stability_weight * stability_penalty),
        "total_reward": float(reward),
    }
    if return_components:
        return float(reward), components
    return float(reward)
