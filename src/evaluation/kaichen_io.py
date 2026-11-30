"""CSV/NPZ writers for spatial analysis artifacts."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

import numpy as np

__all__ = ["write_kaichen_organ_artifacts"]


def write_kaichen_organ_artifacts(
    output_dir: Path,
    organ: str,
    *,
    metrics: Mapping[str, Any],
    npz_payload: Mapping[str, Any],
) -> dict[str, str]:
    out = output_dir / organ
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "metrics.csv"
    npz_path = out / "data.npz"
    _write_metrics_csv(csv_path, organ, metrics)
    np.savez_compressed(npz_path, **npz_payload)
    return {"metrics_csv": str(csv_path.as_posix()), "data_npz": str(npz_path.as_posix())}


def _write_metrics_csv(path: Path, organ: str, metrics: Mapping[str, Any]) -> None:
    rows = [
        ("organ", organ),
        ("reference_whole_organ_dmean_gy", metrics.get("reference_whole_organ_dmean_gy")),
        ("mapped_whole_organ_dmean_gy", metrics.get("mapped_whole_organ_dmean_gy")),
        ("whole_organ_mean_dose_error_gy", metrics.get("whole_organ_mean_dose_error_gy")),
        ("reference_d1_gy", metrics.get("reference_d1_gy")),
        ("mapped_d1_gy", metrics.get("mapped_d1_gy")),
        ("d1_error_gy", metrics.get("d1_error_gy")),
        ("mean_abs_subregion_error_gy", metrics.get("mean_abs_subregion_error_gy")),
        ("max_abs_subregion_error_gy", metrics.get("max_abs_subregion_error_gy")),
        ("error_cancellation_index", metrics.get("error_cancellation_index")),
        ("duvh_at_threshold_gy", metrics.get("duvh_at_threshold_gy")),
        ("d_unc_5pct_gy", metrics.get("d_unc_5pct_gy")),
        ("containment_fraction", metrics.get("containment_fraction")),
        ("mean_abs_axial_displacement", metrics.get("mean_abs_axial_displacement")),
        ("mean_angular_displacement_over_pi", metrics.get("mean_angular_displacement_over_pi")),
        ("n_valid_subregions", metrics.get("n_valid_subregions")),
        ("valid_subregion_fraction", metrics.get("valid_subregion_fraction")),
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for name, value in rows:
            writer.writerow([name, value])
