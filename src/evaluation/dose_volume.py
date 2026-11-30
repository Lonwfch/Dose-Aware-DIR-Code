"""Hard dose-volume metrics for read-only evaluation."""

from __future__ import annotations

import numpy as np

__all__ = [
    "d_mean",
    "dose_at_volume_fraction",
    "dvh_curve_mae",
    "dvh_curve_rmse",
    "volume_receiving_at_least",
]


def _masked_doses(dose: np.ndarray, mask: np.ndarray) -> np.ndarray:
    dose_t = np.asarray(dose, dtype=np.float64).reshape(-1)
    mask_t = np.asarray(mask, dtype=np.float64).reshape(-1)
    if dose_t.shape != mask_t.shape:
        raise ValueError("dose and mask shapes must match")
    if not (np.isfinite(dose_t).all() and np.isfinite(mask_t).all()):
        raise ValueError("dose and mask must be finite")
    if np.any(mask_t < 0):
        raise ValueError("mask must be nonnegative")
    support = mask_t > 0
    if not np.any(support):
        raise ValueError("organ support is empty")
    return dose_t[support]


def d_mean(dose: np.ndarray, mask: np.ndarray) -> float:
    return float(_masked_doses(dose, mask).mean())


def dose_at_volume_fraction(dose: np.ndarray, mask: np.ndarray, volume_fraction: float) -> float:
    """Near-maximum style Dx: dose exceeded by the hottest volume_fraction of the organ."""
    if not (0.0 < float(volume_fraction) <= 1.0):
        raise ValueError("volume_fraction must be in (0, 1]")
    values = np.sort(_masked_doses(dose, mask))[::-1]
    index = min(len(values) - 1, max(0, int(np.ceil(float(volume_fraction) * len(values)) - 1)))
    return float(values[index])


def volume_receiving_at_least(dose: np.ndarray, mask: np.ndarray, threshold_gy: float) -> float:
    dose_t = np.asarray(dose, dtype=np.float64).reshape(-1)
    mask_t = np.asarray(mask, dtype=np.float64).reshape(-1)
    support = float(mask_t.sum())
    if support <= 0.0:
        raise ValueError("organ support is empty")
    return float((mask_t * (dose_t >= float(threshold_gy))).sum() / support)


def dvh_curve_mae(reference: np.ndarray, other: np.ndarray) -> float:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    cur = np.asarray(other, dtype=np.float64).reshape(-1)
    if ref.shape != cur.shape or ref.size == 0:
        raise ValueError("DVH curves must be non-empty and aligned")
    return float(np.mean(np.abs(ref - cur)))


def dvh_curve_rmse(reference: np.ndarray, other: np.ndarray) -> float:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    cur = np.asarray(other, dtype=np.float64).reshape(-1)
    if ref.shape != cur.shape or ref.size == 0:
        raise ValueError("DVH curves must be non-empty and aligned")
    return float(np.sqrt(np.mean((ref - cur) ** 2)))
