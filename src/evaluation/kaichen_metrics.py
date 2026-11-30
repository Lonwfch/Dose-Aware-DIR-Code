"""Dose metrics for spatial analysis: Dmean, D1, ECI, and full DUVH."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.evaluation.dose_volume import d_mean, dose_at_volume_fraction

__all__ = [
    "compare_subregion_dose",
    "compute_duvh",
    "error_cancellation_index",
    "safe_ratio",
]


def safe_ratio(numerator: float, denominator: float) -> float | None:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator == 0.0:
        return None
    return float(numerator / denominator)


def error_cancellation_index(*, whole_organ_error_gy: float, mean_abs_subregion_error_gy: float) -> dict[str, Any]:
    """ECI = 1 - |whole-organ mean dose error| / mean(|subregion errors|)."""
    denom = float(mean_abs_subregion_error_gy)
    numer = abs(float(whole_organ_error_gy))
    ratio = safe_ratio(numer, denom)
    if ratio is None:
        value = 0.0 if numer == 0.0 else None
        status = "zero_denominator" if denom == 0.0 and numer != 0.0 else "degenerate"
    else:
        value = float(1.0 - ratio)
        status = "ok"
    return {
        "error_cancellation_index": value,
        "formula": "1 - abs(whole_organ_mean_dose_error_gy) / mean_abs_subregion_error_gy",
        "numerator_abs_whole_organ_error_gy": numer,
        "denominator_mean_abs_subregion_error_gy": denom,
        "status": status,
    }


def compute_duvh(
    abs_errors: np.ndarray,
    *,
    n_thresholds: int = 100,
    duvh_threshold_gy: float = 2.0,
) -> dict[str, Any]:
    """Full DUVH curve and D_unc(5%) from valid subregion absolute dose errors."""
    errors = np.asarray(abs_errors, dtype=np.float64).reshape(-1)
    errors = errors[np.isfinite(errors)]
    n_valid = int(errors.size)
    if n_valid == 0:
        return {
            "thresholds_gy": [],
            "fraction_exceeding": [],
            "percentage_exceeding": [],
            "duvh_at_threshold_gy": 0.0,
            "duvh_threshold_gy": float(duvh_threshold_gy),
            "d_unc_5pct_gy": None,
            "d_unc_5pct_rule": (
                "linear interpolation on (threshold, fraction_exceeding); "
                "select smallest t with fraction_exceeding(t) < 0.05"
            ),
            "n_valid_subregions": 0,
        }
    max_error = float(errors.max())
    if max_error <= 0.0:
        thresholds = np.array([0.0], dtype=np.float64)
    else:
        thresholds = np.linspace(0.0, max_error, max(2, int(n_thresholds)))
    fraction = np.array([(errors >= t).mean() for t in thresholds], dtype=np.float64)
    percentage = 100.0 * fraction
    duvh_at = float((errors >= float(duvh_threshold_gy)).mean())
    d_unc = _d_unc_5pct(thresholds, fraction)
    return {
        "thresholds_gy": [float(v) for v in thresholds.tolist()],
        "fraction_exceeding": [float(v) for v in fraction.tolist()],
        "percentage_exceeding": [float(v) for v in percentage.tolist()],
        "duvh_at_threshold_gy": duvh_at,
        "duvh_threshold_gy": float(duvh_threshold_gy),
        "d_unc_5pct_gy": d_unc,
        "d_unc_5pct_rule": (
            "Scan thresholds in ascending order; when fraction_exceeding drops below 0.05, "
            "linearly interpolate threshold between bracketing samples. "
            "If all fractions are >= 0.05, return max threshold."
        ),
        "n_valid_subregions": n_valid,
    }


def _d_unc_5pct(thresholds: np.ndarray, fraction: np.ndarray) -> float | None:
    if thresholds.size == 0:
        return None
    for idx in range(1, thresholds.size):
        prev_f = float(fraction[idx - 1])
        cur_f = float(fraction[idx])
        if prev_f >= 0.05 and cur_f < 0.05:
            if prev_f == cur_f:
                return float(thresholds[idx])
            weight = (0.05 - cur_f) / (prev_f - cur_f)
            return float(thresholds[idx] * (1.0 - weight) + thresholds[idx - 1] * weight)
    if float(fraction[0]) < 0.05:
        return float(thresholds[0])
    return float(thresholds[-1])


def compare_subregion_dose(
    *,
    reference_dose: np.ndarray,
    mapped_dose: np.ndarray,
    reference_decomposition: dict[str, Any],
    mapped_decomposition: dict[str, Any],
    axial_levels: int,
    angular_sectors: int,
) -> dict[str, Any]:
    """Compare regional Dmean using independent reference/mapped decompositions."""
    ref = np.asarray(reference_dose, dtype=np.float64)
    mapped = np.asarray(mapped_dose, dtype=np.float64)
    ref_support = reference_decomposition["support"]
    mapped_support = mapped_decomposition["support"]
    if ref.shape != mapped.shape:
        raise ValueError("reference and mapped dose shapes must match")

    ref_flat = ref.reshape(-1)
    mapped_flat = mapped.reshape(-1)
    ref_regions = reference_decomposition["regions"]
    mapped_regions = mapped_decomposition["regions"]

    subregions: list[dict[str, Any]] = []
    signed_errors: list[float] = []
    for az in range(axial_levels):
        for ang in range(angular_sectors):
            key = (az, ang)
            ref_region = ref_regions.get(key)
            mapped_region = mapped_regions.get(key)
            if ref_region is None and mapped_region is None:
                continue
            ref_mean = None
            mapped_mean = None
            n_ref = 0
            n_mapped = 0
            if ref_region is not None:
                ref_vals = ref_flat[ref_region["flat_indices"]]
                n_ref = int(ref_vals.size)
                ref_mean = float(ref_vals.mean()) if n_ref else None
            if mapped_region is not None:
                mapped_vals = mapped_flat[mapped_region["flat_indices"]]
                n_mapped = int(mapped_vals.size)
                mapped_mean = float(mapped_vals.mean()) if n_mapped else None
            if ref_mean is None or mapped_mean is None:
                continue
            signed = mapped_mean - ref_mean
            signed_errors.append(signed)
            subregions.append(
                {
                    "axial_level": az,
                    "angular_sector": ang,
                    "n_voxels_reference": n_ref,
                    "n_voxels_mapped": n_mapped,
                    "n_voxels": min(n_ref, n_mapped),
                    "reference_dmean_gy": ref_mean,
                    "mapped_dmean_gy": mapped_mean,
                    "signed_error_gy": signed,
                    "abs_error_gy": abs(signed),
                }
            )

    abs_errors = np.asarray([row["abs_error_gy"] for row in subregions], dtype=np.float64)
    signed_arr = np.asarray(signed_errors, dtype=np.float64)
    n_configured = axial_levels * angular_sectors
    n_valid = len(subregions)
    mean_abs = float(abs_errors.mean()) if n_valid else 0.0
    max_abs = float(abs_errors.max()) if n_valid else 0.0
    max_loc = None
    if n_valid:
        worst = int(np.argmax(abs_errors))
        max_loc = {
            "axial_level": subregions[worst]["axial_level"],
            "angular_sector": subregions[worst]["angular_sector"],
        }

    ref_whole = d_mean(ref, reference_decomposition["support"].astype(np.float64))
    mapped_whole = d_mean(mapped, mapped_decomposition["support"].astype(np.float64))
    whole_error = mapped_whole - ref_whole
    ref_d1 = dose_at_volume_fraction(ref, reference_decomposition["support"].astype(np.float64), 0.01)
    mapped_d1 = dose_at_volume_fraction(mapped, mapped_decomposition["support"].astype(np.float64), 0.01)

    return {
        "subregions": subregions,
        "signed_errors_gy": [float(v) for v in signed_arr.tolist()],
        "n_configured_subregions": n_configured,
        "n_valid_subregions": n_valid,
        "valid_subregion_fraction": float(n_valid / n_configured) if n_configured else 0.0,
        "mean_abs_subregion_error_gy": mean_abs,
        "max_abs_subregion_error_gy": max_abs,
        "max_error_location": max_loc,
        "reference_whole_organ_dmean_gy": ref_whole,
        "mapped_whole_organ_dmean_gy": mapped_whole,
        "whole_organ_mean_dose_error_gy": whole_error,
        "reference_d1_gy": ref_d1,
        "mapped_d1_gy": mapped_d1,
        "d1_error_gy": mapped_d1 - ref_d1,
        "mean_abs_subregion_error": mean_abs,
        "max_abs_subregion_error": max_abs,
    }
