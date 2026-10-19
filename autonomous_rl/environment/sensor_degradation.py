from __future__ import annotations

import numpy as np


def gaussian_noise(values: np.ndarray, noise_ratio: float, rng: np.random.Generator) -> np.ndarray:
    if noise_ratio <= 0.0:
        return values
    std = float(noise_ratio) * 0.35
    noise = rng.normal(0.0, std, size=values.shape)
    return np.clip(values + noise, 0.0, 1.0)


def random_dropout(values: np.ndarray, dropout_ratio: float, rng: np.random.Generator) -> np.ndarray:
    if dropout_ratio <= 0.0:
        return values
    mask = rng.random(values.shape) >= dropout_ratio
    output = values.copy()
    output[~mask] = 1.0
    return output


def sector_dropout(values: np.ndarray, dropout_ratio: float, rng: np.random.Generator) -> np.ndarray:
    if dropout_ratio <= 0.0:
        return values
    arr = values.copy()
    size = values.shape[0]
    start = int(rng.integers(0, max(1, size - max(1, int(size * dropout_ratio)) + 1)))
    width = max(1, int(round(size * dropout_ratio)))
    end = min(size, start + width)
    arr[start:end] = 1.0
    return arr


def add_bias(values: np.ndarray, bias: float, rng: np.random.Generator | None = None) -> np.ndarray:
    if bias <= 0.0:
        return values
    if rng is None:
        rng = np.random.default_rng(0)
    offset = rng.normal(0.0, bias, size=values.shape)
    return np.clip(values + offset, 0.0, 1.0)


def outlier_measurements(values: np.ndarray, outlier_rate: float, rng: np.random.Generator | None = None) -> np.ndarray:
    if outlier_rate <= 0.0:
        return values
    if rng is None:
        rng = np.random.default_rng(0)
    output = values.copy()
    mask = rng.random(values.shape) < outlier_rate
    output[mask] = 1.0 - output[mask]
    return np.clip(output, 0.0, 1.0)


def temporal_sensor_failure(values: np.ndarray, failure_rate: float, rng: np.random.Generator | None = None) -> np.ndarray:
    if failure_rate <= 0.0:
        return values
    if rng is None:
        rng = np.random.default_rng(0)
    output = values.copy()
    mask = rng.random(values.shape) < failure_rate
    output[mask] = 1.0
    return output


def apply_sensor_degradation(
    values: np.ndarray,
    gaussian: float = 0.0,
    dropout: float = 0.0,
    sector: float = 0.0,
    bias: float = 0.0,
    outlier_rate: float = 0.0,
    temporal_failure: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(0)
    result = values.copy()
    result = gaussian_noise(result, gaussian, rng)
    result = random_dropout(result, dropout, rng)
    if sector > 0.0:
        result = sector_dropout(result, sector, rng)
    result = add_bias(result, bias, rng)
    result = outlier_measurements(result, outlier_rate, rng)
    result = temporal_sensor_failure(result, temporal_failure, rng)
    return np.clip(result, 0.0, 1.0)
