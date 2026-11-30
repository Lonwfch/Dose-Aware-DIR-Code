"""Orchestrate Task-6 Slice-1 evaluation for one completed Stage-2 run."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch

from src.config.defaults import bins_from_spec, load_evaluation_defaults
from src.evaluation.context import build_evaluation_context
from src.evaluation.dose_3d import write_organ_dose_gallery
from src.evaluation.dose_volume import (
    d_mean,
    dose_at_volume_fraction,
    dvh_curve_mae,
    dvh_curve_rmse,
)
from src.evaluation.dvh_comparison import write_dvh_comparison
from src.evaluation.field_qa import load_field_qa_summary
from src.evaluation.hard_dvh import hard_dvh
from src.evaluation.kaichen_containment import load_phi_rs_for_case
from src.evaluation.kaichen_containment import require_phi_rs
from src.evaluation.kaichen_spatial import evaluate_kaichen_organ
from src.evaluation.kaichen_plots import resolve_visualization_scales
from src.evaluation.organ_volume import compute_organ_volume_metrics
from src.evaluation.reporting import build_organ_summary, write_run_evaluation_report

__all__ = ["evaluate_completed_run"]


def _evaluation_defaults() -> dict[str, Any]:
    return dict(load_evaluation_defaults())


def evaluate_completed_run(
    *,
    inputs: Any,
    result: Any,
    output_dir: str | Path,
    organs: Sequence[str] | None = None,
    dose_bins_gy: Sequence[float] | None = None,
    duvh_threshold_gy: float | None = None,
) -> dict[str, Any]:
    """Run DVH, 3D galleries, spatial analysis, and field-QA ingest for one run."""
    defaults = _evaluation_defaults()
    out = Path(output_dir)
    ctx = build_evaluation_context(inputs, result, organs=organs)
    bins = torch.as_tensor(
        bins_from_spec(defaults["dose_bins_gy"]) if dose_bins_gy is None else dose_bins_gy,
        dtype=torch.float64,
    )
    phi = torch.as_tensor(getattr(result, "final_delta_phi"))
    transform_validity = getattr(result, "final_transform_validity", None)
    validity_tensor = None if transform_validity is None else torch.as_tensor(transform_validity)
    phi_rs, _ = load_phi_rs_for_case(ctx.case_id, inputs=inputs)
    require_phi_rs(
        phi_rs,
        transform_mode="phi_rs_o_delta_phi",
        context=f"case_id={ctx.case_id}",
    )

    write_dvh_comparison(inputs, result, out, organs=ctx.organs, dose_bins_gy=bins)
    eval_config = dict(defaults)
    if duvh_threshold_gy is not None:
        eval_config["kaichen"] = {**dict(defaults["kaichen"]), "duvh_threshold_gy": float(duvh_threshold_gy)}
    visualization_scales = resolve_visualization_scales(eval_config)

    dose_volume: dict[str, Any] = {}
    dose_3d: dict[str, Any] = {}
    organ_volume: dict[str, Any] = {}
    organ_summary: dict[str, Any] = {}
    kaichen: dict[str, Any] = {}
    for organ in ctx.organs:
        mask_c1 = ctx.masks_c1[organ]
        mask_c2 = ctx.masks_c2[organ]
        mask_rs = ctx.masks_rs[organ]
        mask_stage2 = ctx.masks_stage2[organ]
        original_curve = hard_dvh(ctx.original_dose, mask_c1, bins).numpy()
        stage1_curve = hard_dvh(ctx.stage1_dose, mask_c2, bins).numpy()
        stage2_curve = hard_dvh(ctx.stage2_dose, mask_c2, bins).numpy()
        dose_volume[organ] = {
            "dmean_original": d_mean(ctx.original_dose, mask_c1),
            "dmean_stage1": d_mean(ctx.stage1_dose, mask_c2),
            "dmean_stage2": d_mean(ctx.stage2_dose, mask_c2),
            "d1_stage2": dose_at_volume_fraction(ctx.stage2_dose, mask_c2, 0.01),
            "dvh_mae_stage1_vs_original": dvh_curve_mae(original_curve, stage1_curve),
            "dvh_mae_stage2_vs_original": dvh_curve_mae(original_curve, stage2_curve),
            "dvh_mae_stage2_vs_stage1": dvh_curve_mae(stage1_curve, stage2_curve),
            "dvh_rmse_stage1_vs_original": dvh_curve_rmse(original_curve, stage1_curve),
            "dvh_rmse_stage2_vs_original": dvh_curve_rmse(original_curve, stage2_curve),
        }
        organ_volume[organ] = compute_organ_volume_metrics(
            mask_c1=mask_c1,
            mask_c2=mask_c2,
            mask_rs=mask_rs,
            mask_stage2=mask_stage2,
            geometry_c1=ctx.geometry_c1,
            geometry_c2=ctx.geometry_c2,
        )
        dose_3d[organ] = write_organ_dose_gallery(
            output_dir=out,
            organ=organ,
            original_dose=ctx.original_dose,
            stage1_dose=ctx.stage1_dose,
            stage2_dose=ctx.stage2_dose,
            mask_c1=mask_c1,
            mask_c2=mask_c2,
            geometry_c1=ctx.geometry_c1,
            geometry_c2=ctx.geometry_c2,
            case_id=ctx.case_id,
            mode=ctx.mode,
            absolute_dose_scale_gy=visualization_scales["absolute_dose_gy"],
        )
        # Spatial comparison on C2: Stage-1 as reference baseline vs Stage-2 mapped result.
        kaichen[organ] = evaluate_kaichen_organ(
            organ=organ,
            output_dir=out / "evaluation",
            reference_dose=ctx.stage1_dose,
            mapped_dose=ctx.stage2_dose,
            reference_mask=mask_c2,
            mapped_mask=mask_c2,
            geometry_c2=ctx.geometry_c2,
            geometry_c1=ctx.geometry_c1,
            target_mask_c1=mask_c1,
            phi_final_xyz_mm=phi,
            transform_validity=validity_tensor,
            config=eval_config,
            phi_rs=phi_rs,
        )
        organ_summary[organ] = build_organ_summary(
            organ,
            dose_volume=dose_volume[organ],
            organ_volume=organ_volume[organ],
            kaichen=kaichen[organ],
        )

    try:
        field_qa = load_field_qa_summary(out)
    except FileNotFoundError:
        field_qa = {"status": "missing", "failure_reason": "final_evaluation_summary.json not found"}

    return write_run_evaluation_report(
        output_dir=out,
        case_id=ctx.case_id,
        mode=ctx.mode,
        organs=ctx.organs,
        dose_volume=dose_volume,
        dose_3d=dose_3d,
        organ_volume=organ_volume,
        organ_summary=organ_summary,
        kaichen=kaichen,
        field_qa=field_qa,
        evaluation_config=load_evaluation_defaults().provenance(),
    )
from src.evaluation.pair_run_evaluation import evaluate_completed_run as _pair_evaluate_completed_run
evaluate_completed_run = _pair_evaluate_completed_run
