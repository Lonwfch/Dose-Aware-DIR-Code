"""Run pair-based spatial analysis for a completed registration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from src.config.defaults import bins_from_spec, load_evaluation_defaults
from src.evaluation.context import build_evaluation_context
from src.evaluation.dose_3d import write_organ_dose_gallery
from src.evaluation.dose_volume import d_mean, dose_at_volume_fraction, dvh_curve_mae, dvh_curve_rmse
from src.evaluation.dvh_comparison import write_dvh_comparison
from src.evaluation.field_qa import load_field_qa_summary
from src.evaluation.hard_dvh import hard_dvh
from src.evaluation.kaichen_containment import load_phi_rs_for_case, require_phi_rs
from src.evaluation.kaichen_geometry_evaluation import evaluate_pair_containment
from src.evaluation.kaichen_pair_evaluation import (
    evaluate_kaichen_pair,
    write_geometry_evaluation_artifacts,
)
from src.evaluation.kaichen_plots import resolve_visualization_scales
from src.evaluation.kaichen_pairs import build_kaichen_geometry_specs, build_kaichen_pair_specs
from src.evaluation.organ_volume import compute_organ_volume_metrics
from src.evaluation.reporting import build_organ_summary, write_run_evaluation_report
from src.stage2.coverage_reporting import coverage_metrics


def _array_or_none(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "data"):
        value = value.data
    return np.asarray(value, dtype=np.float64)


_PHI_RS_PAIR_IDS = frozenset({"c1_vs_stage1", "c1_vs_stage2"})


def _geometry_summary(value: dict[str, Any], artifacts: dict[str, str]) -> dict[str, Any]:
    excluded = {"query_xyz_mm", "mapped_xyz_mm", "target_xyz_mm", "contained_mask", "finite_mask", "inside_transform_mask"}
    return {
        **{key: item for key, item in value.items() if key not in excluded},
        "artifact_paths": artifacts,
    }


def evaluate_completed_run(
    *,
    inputs: Any,
    result: Any,
    output_dir: str | Path,
    organs: Sequence[str] | None = None,
    dose_bins_gy: Sequence[float] | None = None,
    duvh_threshold_gy: float | None = None,
    evaluation_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate all three dose pairs under both explicit anatomical mask views."""
    loaded = (
        load_evaluation_defaults()
        if evaluation_config_path is None
        else load_evaluation_defaults(config_path=evaluation_config_path)
    )
    defaults = dict(loaded)
    if evaluation_config_path is not None:
        configured_organs = tuple(defaults["organs"])
        if organs is not None:
            raise ValueError("explicit evaluation YAML cannot be combined with other organs")
        if dose_bins_gy is not None or duvh_threshold_gy is not None:
            raise ValueError("explicit evaluation YAML cannot be combined with numeric overrides")
        organs = configured_organs
    out = Path(output_dir)
    ctx = build_evaluation_context(inputs, result, organs=organs)
    bins = torch.as_tensor(
        bins_from_spec(defaults["dose_bins_gy"]) if dose_bins_gy is None else dose_bins_gy,
        dtype=torch.float64,
    )
    delta_phi = torch.as_tensor(getattr(result, "final_delta_phi"))
    validity = getattr(result, "final_transform_validity", None)
    validity_tensor = None if validity is None else torch.as_tensor(validity)
    pair_ids = tuple(defaults["kaichen"].get("comparison_pairs", ("c1_vs_stage1", "c1_vs_stage2", "stage1_vs_stage2")))
    mask_views = tuple(defaults["kaichen"].get("mask_views", ("target_roi", "warped_source_roi")))
    phi_rs = None
    phi_rs_source = None
    phi_rs_required = bool(_PHI_RS_PAIR_IDS.intersection(pair_ids))
    if phi_rs_required:
        try:
            phi_rs, phi_rs_source = load_phi_rs_for_case(ctx.case_id, inputs=inputs)
            require_phi_rs(
                phi_rs,
                transform_mode="phi_rs_o_delta_phi",
                context=f"case_id={ctx.case_id}",
            )
        except Exception as exc:
            raise ValueError(
                "phi_RS is required for the configured C1 containment comparisons "
                f"for case_id={ctx.case_id}; loading or validation failed: {exc}"
            ) from exc

    dvh_payload = write_dvh_comparison(inputs, result, out, organs=ctx.organs, dose_bins_gy=bins)

    support_stage1 = ctx.stage1_dose_support
    support_stage2 = ctx.stage2_dose_support
    dose_volume: dict[str, Any] = {}
    dose_3d: dict[str, Any] = {}
    organ_volume: dict[str, Any] = {}
    organ_summary: dict[str, Any] = {}
    kaichen: dict[str, Any] = {}
    geometry_results: dict[str, Any] = {}
    eval_config = dict(defaults)
    if duvh_threshold_gy is not None:
        eval_config["kaichen"] = {**dict(defaults["kaichen"]), "duvh_threshold_gy": float(duvh_threshold_gy)}
    visualization_scales = resolve_visualization_scales(eval_config)

    for organ in ctx.organs:
        mask_c1 = ctx.masks_c1[organ]
        mask_c2 = ctx.masks_c2[organ]
        mask_rs = ctx.masks_rs[organ]
        mask_final = ctx.masks_stage2[organ]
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
            mask_c1=mask_c1, mask_c2=mask_c2, mask_rs=mask_rs, mask_stage2=mask_final,
            geometry_c1=ctx.geometry_c1, geometry_c2=ctx.geometry_c2,
        )
        dose_3d[organ] = write_organ_dose_gallery(
            output_dir=out, organ=organ, original_dose=ctx.original_dose,
            stage1_dose=ctx.stage1_dose, stage2_dose=ctx.stage2_dose,
            mask_c1=mask_c1, mask_c2=mask_c2,
            geometry_c1=ctx.geometry_c1, geometry_c2=ctx.geometry_c2,
            case_id=ctx.case_id, mode=ctx.mode,
            absolute_dose_scale_gy=visualization_scales["absolute_dose_gy"],
        )

        specs = build_kaichen_pair_specs(
            organ=organ, original_dose=ctx.original_dose, stage1_dose=ctx.stage1_dose,
            stage2_dose=ctx.stage2_dose, mask_c1=mask_c1, mask_c2=mask_c2,
            mask_rs=mask_rs, mask_final=mask_final,
            geometry_c1=ctx.geometry_c1, geometry_c2=ctx.geometry_c2,
            support_original=None, support_stage1=support_stage1, support_stage2=support_stage2,
        )
        geometry_specs = build_kaichen_geometry_specs(
            organ=organ, mask_c1=mask_c1, mask_c2=mask_c2, mask_rs=mask_rs,
            mask_final=mask_final, geometry_c1=ctx.geometry_c1, geometry_c2=ctx.geometry_c2,
        )
        for pair_id in pair_ids:
            if pair_id not in specs or pair_id not in geometry_specs:
                raise ValueError(f"unknown comparison pair configured for spatial analysis: {pair_id}")
            kaichen.setdefault(pair_id, {})
            geometry_results.setdefault(pair_id, {})
            geometry_spec = geometry_specs[pair_id]
            geometry_value = evaluate_pair_containment(
                query_mask=geometry_spec.query_mask,
                target_mask=geometry_spec.target_mask,
                query_geometry=geometry_spec.query_geometry,
                target_geometry=geometry_spec.target_geometry,
                delta_phi_xyz_mm=delta_phi,
                transform_validity=validity_tensor,
                phi_rs=phi_rs,
                transform_mode=geometry_spec.transform_mode,
                axial_levels=int(defaults["kaichen"]["axial_levels"]),
                angular_sectors=int(defaults["kaichen"]["angular_sectors"]),
                occupancy_threshold=float(defaults["kaichen"]["mask_occupancy_threshold"]),
                tolerance_rule=str(defaults["kaichen"]["containment_tolerance_rule"]),
            )
            geometry_root = out / "evaluation" / "kaichen_spatial" / pair_id / "geometry"
            geometry_artifacts = write_geometry_evaluation_artifacts(geometry_root, organ, geometry_value)
            geometry_summary = _geometry_summary(geometry_value, geometry_artifacts)
            if geometry_spec.transform_mode in {"phi_rs", "phi_rs_o_delta_phi"}:
                geometry_summary["phi_rs_source"] = phi_rs_source
            geometry_results[pair_id][organ] = geometry_summary
            for mask_view in mask_views:
                if mask_view not in specs[pair_id]:
                    raise ValueError(f"unknown mask view configured for spatial analysis: {mask_view}")
                pair = specs[pair_id][mask_view]
                pair_root = out / "evaluation" / "kaichen_spatial" / pair_id / mask_view
                kaichen[pair_id].setdefault(mask_view, {})
                kaichen[pair_id][mask_view][organ] = evaluate_kaichen_pair(
                    pair=pair,
                    output_dir=pair_root,
                    config=eval_config,
                    geometry_spec=None,
                    delta_phi_xyz_mm=delta_phi,
                    transform_validity=validity_tensor,
                    phi_rs=phi_rs,
                )
                kaichen[pair_id][mask_view][organ]["geometry_evaluation"] = {
                    "pair_id": pair_id,
                    "artifact_paths": geometry_artifacts,
                    "composition": geometry_value["composition"],
                }

        primary = kaichen["c1_vs_stage2"]["target_roi"][organ]
        primary_summary = build_organ_summary(
            organ, dose_volume=dose_volume[organ], organ_volume=organ_volume[organ],
            kaichen={**primary, **geometry_results["c1_vs_stage2"][organ]},
        )
        primary_summary["kaichen_pairs"] = {
            pair_id: {view: kaichen[pair_id][view][organ] for view in kaichen[pair_id]}
            for pair_id in kaichen
        }
        organ_summary[organ] = primary_summary

    try:
        field_qa = load_field_qa_summary(out)
    except FileNotFoundError:
        field_qa = {"status": "missing", "failure_reason": "final_evaluation_summary.json not found"}
    if support_stage2 is not None:
        metric_validity = np.ones_like(support_stage2, dtype=bool) if validity is None else validity
        measured_coverage = coverage_metrics(support_stage2, metric_validity)
        field_qa = dict(field_qa)
        field_qa["coverage_valid_fraction"] = measured_coverage["coverage_valid_fraction"]
        field_qa["support_fraction"] = measured_coverage["support_fraction"]
        field_qa["coverage_metrics"] = measured_coverage

    payload = write_run_evaluation_report(
        output_dir=out, case_id=ctx.case_id, mode=ctx.mode, organs=ctx.organs,
        dose_volume=dose_volume, dose_3d=dose_3d, organ_volume=organ_volume,
        organ_summary=organ_summary, kaichen=kaichen, field_qa=field_qa,
        dvh_comparison={
            "all_organs_figure": dvh_payload.get("all_organs_figure"),
            "per_organ_figures": list(dvh_payload.get("figures", [])),
        },
        evaluation_config=loaded.provenance(),
    )
    payload["kaichen_geometry"] = geometry_results
    payload["phi_rs_provenance"] = {
        "required_for_configured_pairs": phi_rs_required,
        "used": bool(phi_rs_required),
        "source": phi_rs_source,
        "composition": "phi_RS o delta_phi for c1_vs_stage2; phi_RS for c1_vs_stage1",
    }
    summary_path = out / "evaluation" / "evaluation_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)), encoding="utf-8")
    return payload
