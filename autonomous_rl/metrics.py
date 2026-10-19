from __future__ import annotations

from typing import Iterable

import numpy as np


def lap_completion_rate(results: Iterable[dict]) -> float:
    result_list = list(results)
    if not result_list:
        return 0.0
    return float(sum(1 for item in result_list if item.get("lap_complete", False)) / len(result_list))


def mean_cross_track_error(results: Iterable[dict]) -> float:
    values = [float(item["cte"]) for item in results if "cte" in item]
    return float(np.mean(values)) if values else 0.0


def collision_rate(results: Iterable[dict]) -> float:
    values = list(results)
    if not values:
        return 0.0
    return float(sum(1 for item in values if item.get("collision", False)) / len(values))


def robustness_score(clean_metric: float, degraded_metric: float, lower_better: bool = False) -> float:
    if clean_metric == 0:
        return 1.0 if degraded_metric == 0 else 0.0
    base = 1.0 - abs(degraded_metric - clean_metric) / abs(clean_metric)
    if lower_better:
        base = 1.0 - abs(clean_metric - degraded_metric) / abs(clean_metric)
    return float(np.clip(base, 0.0, 1.0))


def summarize(results: Iterable[dict]) -> dict:
    result_list = list(results)
    if not result_list:
        return {
            "lap_completion_rate": 0.0,
            "mean_cross_track_error": 0.0,
            "collision_rate": 0.0,
            "mean_reward": 0.0,
        }
    rewards = [float(item["reward"]) for item in result_list if "reward" in item]
    return {
        "lap_completion_rate": lap_completion_rate(result_list),
        "mean_cross_track_error": mean_cross_track_error(result_list),
        "collision_rate": collision_rate(result_list),
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
    }
