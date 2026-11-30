"""Standardized Task-6 evaluation report and comparison rollup writers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = ["build_organ_summary", "write_comparison_rollup", "write_run_evaluation_report"]


def build_organ_summary(
    organ: str,
    *,
    dose_volume: Mapping[str, Any],
    organ_volume: Mapping[str, Any],
    kaichen: Mapping[str, Any],
) -> dict[str, Any]:
    """Compact per-organ rollup for reporting and slide generation."""
    return {
        "organ": organ,
        "c1_volume_cc": organ_volume.get("original_c1_volume_cc"),
        "c2_volume_cc": organ_volume.get("original_c2_volume_cc"),
        "stage1_warped_c1_volume_cc": organ_volume.get("stage1_warped_c1_volume_cc"),
        "stage2_warped_c1_volume_cc": organ_volume.get("stage2_warped_c1_volume_cc"),
        "delta_volume_stage1_to_stage2_pct": organ_volume.get("delta_volume_stage1_to_stage2_pct"),
        "delta_volume_stage2_vs_c2_pct": organ_volume.get("delta_volume_stage2_vs_c2_pct"),
        "delta_volume_stage1_vs_c2_pct": organ_volume.get("delta_volume_stage1_vs_c2_pct"),
        "dmean_original": dose_volume.get("dmean_original"),
        "dmean_stage1": dose_volume.get("dmean_stage1"),
        "dmean_stage2": dose_volume.get("dmean_stage2"),
        "dvh_mae_stage1_vs_original": dose_volume.get("dvh_mae_stage1_vs_original"),
        "dvh_mae_stage2_vs_original": dose_volume.get("dvh_mae_stage2_vs_original"),
        "dvh_mae_stage2_vs_stage1": dose_volume.get("dvh_mae_stage2_vs_stage1"),
        "dvh_rmse_stage1_vs_original": dose_volume.get("dvh_rmse_stage1_vs_original"),
        "dvh_rmse_stage2_vs_original": dose_volume.get("dvh_rmse_stage2_vs_original"),
        "kaichen_valid_subregion_fraction": kaichen.get("valid_subregion_fraction"),
        "kaichen_mean_abs_spatial_error": kaichen.get("mean_abs_subregion_error_gy", kaichen.get("mean_abs_subregion_error")),
        "kaichen_max_abs_spatial_error": kaichen.get("max_abs_subregion_error_gy", kaichen.get("max_abs_subregion_error")),
        "kaichen_error_cancellation_index": kaichen.get("error_cancellation_index"),
        "kaichen_duvh": kaichen.get("duvh_at_threshold_gy", kaichen.get("duvh")),
        "kaichen_d_unc_5pct_gy": kaichen.get("d_unc_5pct_gy"),
        "kaichen_containment_fraction": kaichen.get("containment_fraction"),
    }


def write_run_evaluation_report(
    *,
    output_dir: str | Path,
    case_id: str,
    mode: str,
    organs: Sequence[str],
    dose_volume: Mapping[str, Any] | None = None,
    dose_3d: Mapping[str, Any] | None = None,
    organ_volume: Mapping[str, Any] | None = None,
    organ_summary: Mapping[str, Any] | None = None,
    kaichen: Mapping[str, Any] | None = None,
    field_qa: Mapping[str, Any] | None = None,
    dvh_comparison: Mapping[str, Any] | None = None,
    evaluation_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write per-run ``evaluation/evaluation_summary.json``."""
    out = Path(output_dir) / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "case_id": str(case_id),
        "mode": str(mode),
        "organs": list(organs),
        "dose_volume": dict(dose_volume or {}),
        "dose_3d": dict(dose_3d or {}),
        "organ_volume": dict(organ_volume or {}),
        "organ_summary": dict(organ_summary or {}),
        "kaichen_spatial": dict(kaichen or {}),
        "field_qa": dict(field_qa or {}),
        "dvh_comparison": dict(dvh_comparison or {}),
        "evaluation_config": dict(evaluation_config or {}),
    }
    (out / "evaluation_summary.json").write_text(
        json.dumps(payload, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return payload


def _json_default(value: Any) -> Any:
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def write_comparison_rollup(
    *,
    output_dir: str | Path,
    case_id: str,
    runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Write cross-mode ``evaluation_manifest.json`` for a comparison folder."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    modes = [str(run.get("mode")) for run in runs]
    payload = {
        "case_id": str(case_id),
        "n_runs": len(runs),
        "modes": modes,
        "runs": [dict(run) for run in runs],
    }
    (out / "evaluation_manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
