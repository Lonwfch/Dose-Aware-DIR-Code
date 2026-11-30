"""Pair-based spatial analysis of dose and its output artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.evaluation.kaichen_geometry import decompose_subregions
from src.evaluation.kaichen_geometry_evaluation import evaluate_pair_containment
from src.evaluation.kaichen_io import write_kaichen_organ_artifacts
from src.evaluation.kaichen_metrics import compute_duvh, error_cancellation_index
from src.evaluation.kaichen_pairs import KaichenGeometrySpec, KaichenPairSpec
from src.evaluation.kaichen_plots import (
    kaichen_visualization_metadata,
    resolve_visualization_scales,
    write_containment_3d_plot,
    write_duvh_plot,
    write_eci_waterfall_plot,
    write_subregion_3d_plot,
    write_subregion_plot,
)
from src.evaluation.organ_volume import MASK_OCCUPANCY_THRESHOLD


def _effective_mask(mask: np.ndarray, support: np.ndarray | None) -> np.ndarray:
    values = np.asarray(mask, dtype=np.float64)
    if support is None:
        return values
    support_values = np.asarray(support, dtype=np.float64)
    if support_values.shape != values.shape:
        raise ValueError("dose-validity support must match its anatomical mask grid")
    return np.where(support_values > 0.0, values, 0.0)


def compare_pair_subregion_dose(
    *,
    reference_dose: np.ndarray,
    mapped_dose: np.ndarray,
    reference_decomposition: dict[str, Any],
    mapped_decomposition: dict[str, Any],
    axial_levels: int,
    angular_sectors: int,
) -> dict[str, Any]:
    """Compare independent reference/mapped subregions, including different grids."""
    reference = np.asarray(reference_dose, dtype=np.float64)
    mapped = np.asarray(mapped_dose, dtype=np.float64)
    if reference.shape != tuple(reference_decomposition["support"].shape):
        raise ValueError("reference dose and decomposition grid do not match")
    if mapped.shape != tuple(mapped_decomposition["support"].shape):
        raise ValueError("mapped dose and decomposition grid do not match")
    if not (np.isfinite(reference).all() and np.isfinite(mapped).all()):
        raise ValueError("reference and mapped dose must be finite")

    reference_flat = reference.reshape(-1)
    mapped_flat = mapped.reshape(-1)
    subregions = []
    signed_errors = []
    for axial_level in range(axial_levels):
        for angular_sector in range(angular_sectors):
            key = (axial_level, angular_sector)
            ref_region = reference_decomposition["regions"].get(key)
            mapped_region = mapped_decomposition["regions"].get(key)
            if ref_region is None or mapped_region is None:
                continue
            ref_values = reference_flat[ref_region["flat_indices"]]
            mapped_values = mapped_flat[mapped_region["flat_indices"]]
            if not len(ref_values) or not len(mapped_values):
                continue
            ref_mean = float(ref_values.mean())
            mapped_mean = float(mapped_values.mean())
            signed = mapped_mean - ref_mean
            signed_errors.append(signed)
            subregions.append({
                "axial_level": axial_level,
                "angular_sector": angular_sector,
                "n_voxels_reference": int(len(ref_values)),
                "n_voxels_mapped": int(len(mapped_values)),
                "n_voxels": int(min(len(ref_values), len(mapped_values))),
                "reference_dmean_gy": ref_mean,
                "mapped_dmean_gy": mapped_mean,
                "signed_error_gy": signed,
                "abs_error_gy": abs(signed),
            })

    abs_errors = np.asarray([row["abs_error_gy"] for row in subregions], dtype=np.float64)
    n_configured = axial_levels * angular_sectors
    n_valid = len(subregions)
    ref_support = reference_decomposition["support"].astype(np.float64)
    mapped_support = mapped_decomposition["support"].astype(np.float64)
    ref_values = reference[ref_support > 0]
    mapped_values = mapped[mapped_support > 0]
    ref_d1_values = np.sort(ref_values)[::-1]
    mapped_d1_values = np.sort(mapped_values)[::-1]
    ref_d1 = float(ref_d1_values[min(len(ref_d1_values) - 1, max(0, int(np.ceil(0.01 * len(ref_d1_values)) - 1)))] )
    mapped_d1 = float(mapped_d1_values[min(len(mapped_d1_values) - 1, max(0, int(np.ceil(0.01 * len(mapped_d1_values)) - 1)))] )
    max_location = None
    if n_valid:
        worst = int(np.argmax(abs_errors))
        max_location = {"axial_level": subregions[worst]["axial_level"], "angular_sector": subregions[worst]["angular_sector"]}
    ref_mean = float(ref_values.mean())
    mapped_mean = float(mapped_values.mean())
    return {
        "subregions": subregions,
        "signed_errors_gy": [float(v) for v in signed_errors],
        "n_configured_subregions": n_configured,
        "n_valid_subregions": n_valid,
        "valid_subregion_fraction": float(n_valid / n_configured) if n_configured else 0.0,
        "mean_abs_subregion_error_gy": float(abs_errors.mean()) if n_valid else 0.0,
        "max_abs_subregion_error_gy": float(abs_errors.max()) if n_valid else 0.0,
        "max_error_location": max_location,
        "reference_whole_organ_dmean_gy": ref_mean,
        "mapped_whole_organ_dmean_gy": mapped_mean,
        "whole_organ_mean_dose_error_gy": mapped_mean - ref_mean,
        "reference_d1_gy": ref_d1,
        "mapped_d1_gy": mapped_d1,
        "d1_error_gy": mapped_d1 - ref_d1,
        "mean_abs_subregion_error": float(abs_errors.mean()) if n_valid else 0.0,
        "max_abs_subregion_error": float(abs_errors.max()) if n_valid else 0.0,
    }


def _public_decomposition(decomposition: dict[str, Any]) -> dict[str, Any]:
    return {
        "axial_levels": decomposition["axial_levels"],
        "angular_sectors": decomposition["angular_sectors"],
        "axial_min_mm": decomposition["axial_min_mm"],
        "axial_max_mm": decomposition["axial_max_mm"],
        "centroid_xyz_mm": [float(v) for v in np.asarray(decomposition["centroid_xyz_mm"]).tolist()],
        "n_regions": len(decomposition["regions"]),
    }


def _json_safe_geometry(geometry_result: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in geometry_result.items()
        if key not in {"query_xyz_mm", "mapped_xyz_mm", "target_xyz_mm", "contained_mask", "finite_mask", "inside_transform_mask"}
    }


def _write_geometry_artifacts(output_root: Path, organ: str, result: dict[str, Any]) -> dict[str, str]:
    out = output_root / organ
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "geometry.json"
    npz_path = out / "geometry.npz"
    json_path.write_text(json.dumps(_json_safe_geometry(result), indent=2, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)), encoding="utf-8")
    np.savez_compressed(
        npz_path,
        query_xyz_mm=np.asarray(result["query_xyz_mm"], dtype=np.float32),
        mapped_xyz_mm=np.asarray(result["mapped_xyz_mm"], dtype=np.float32),
        target_xyz_mm=np.asarray(result["target_xyz_mm"], dtype=np.float32),
        contained_mask=np.asarray(result["contained_mask"], dtype=np.uint8),
        finite_mask=np.asarray(result["finite_mask"], dtype=np.uint8),
        inside_transform_mask=np.asarray(result["inside_transform_mask"], dtype=np.uint8),
    )
    plot_path = write_containment_3d_plot(
        output_root,
        organ,
        mapped_xyz_mm=result["mapped_xyz_mm"],
        contained_mask=result["contained_mask"],
        finite_mask=result["finite_mask"],
        inside_mask=result["inside_transform_mask"],
    )
    return {"geometry_json": str(json_path.as_posix()), "geometry_npz": str(npz_path.as_posix()), "3d_containment_png": str(plot_path.as_posix())}


def evaluate_kaichen_pair(
    *,
    pair: KaichenPairSpec,
    output_dir: str | Path,
    config: Mapping[str, Any],
    geometry_spec: KaichenGeometrySpec | None,
    delta_phi_xyz_mm: Any,
    transform_validity: Any,
    phi_rs: Any,
) -> dict[str, Any]:
    """Run every dose metric/plot for one explicit pair and mask view."""
    kaichen_cfg = dict(config.get("kaichen", config))
    axial_levels = int(kaichen_cfg.get("axial_levels", 5))
    angular_sectors = int(kaichen_cfg.get("angular_sectors", 4))
    duvh_threshold_gy = float(kaichen_cfg.get("duvh_threshold_gy", 2.0))
    duvh_n_thresholds = int(kaichen_cfg.get("duvh_n_thresholds", 100))
    occupancy_threshold = float(kaichen_cfg.get("mask_occupancy_threshold", MASK_OCCUPANCY_THRESHOLD))
    visualization_scales = resolve_visualization_scales(config)
    absolute_dose_scale_gy = visualization_scales["absolute_dose_gy"]
    signed_error_scale_gy = visualization_scales["signed_error_gy"]
    reference_mask = _effective_mask(pair.reference_mask, pair.reference_dose_support)
    mapped_mask = _effective_mask(pair.mapped_mask, pair.mapped_dose_support)
    reference_decomposition = decompose_subregions(reference_mask, pair.reference_geometry, axial_levels=axial_levels, angular_sectors=angular_sectors, threshold=occupancy_threshold)
    mapped_decomposition = decompose_subregions(mapped_mask, pair.mapped_geometry, axial_levels=axial_levels, angular_sectors=angular_sectors, threshold=occupancy_threshold)
    dose_metrics = compare_pair_subregion_dose(
        reference_dose=pair.reference_dose,
        mapped_dose=pair.mapped_dose,
        reference_decomposition=reference_decomposition,
        mapped_decomposition=mapped_decomposition,
        axial_levels=axial_levels,
        angular_sectors=angular_sectors,
    )
    duvh = compute_duvh(np.asarray([row["abs_error_gy"] for row in dose_metrics["subregions"]]), n_thresholds=duvh_n_thresholds, duvh_threshold_gy=duvh_threshold_gy)
    eci = error_cancellation_index(whole_organ_error_gy=dose_metrics["whole_organ_mean_dose_error_gy"], mean_abs_subregion_error_gy=dose_metrics["mean_abs_subregion_error_gy"])
    visualization_metadata = kaichen_visualization_metadata(
        reference_dmean_gy=[row["reference_dmean_gy"] for row in dose_metrics["subregions"]],
        mapped_dmean_gy=[row["mapped_dmean_gy"] for row in dose_metrics["subregions"]],
        signed_errors_gy=dose_metrics["signed_errors_gy"],
        whole_organ_error_gy=dose_metrics["whole_organ_mean_dose_error_gy"],
        duvh_thresholds_gy=duvh["thresholds_gy"],
        absolute_dose_scale_gy=absolute_dose_scale_gy,
        signed_error_scale_gy=signed_error_scale_gy,
    )
    result = {
        "attribution": "Adapted from Kaichen prior group spatial dose-validation method",
        "pair_id": pair.pair_id,
        "mask_view": pair.mask_view,
        "organ": pair.organ,
        "reference_label": pair.reference_label,
        "mapped_label": pair.mapped_label,
        "reference_mask": pair.reference_mask_name,
        "mapped_mask": pair.mapped_mask_name,
        "reference_dose_support": "none" if pair.reference_dose_support is None else "separate_support_array",
        "mapped_dose_support": "none" if pair.mapped_dose_support is None else "separate_support_array",
        "configuration": {
            "axial_levels": axial_levels,
            "angular_sectors": angular_sectors,
            "duvh_threshold_gy": duvh_threshold_gy,
            "mask_occupancy_threshold": occupancy_threshold,
            "visualization_scales_gy": visualization_metadata["scales_gy"],
            "coordinate_system": "LPS physical mm",
            "subregion_convention": "normalized inferior-to-superior axial x angular sector about each axial slice centroid",
            "dose_validity_is_separate_from_anatomical_mask": True,
        },
        **dose_metrics,
        "duvh_full": duvh,
        "duvh_at_threshold_gy": duvh["duvh_at_threshold_gy"],
        "duvh": duvh["duvh_at_threshold_gy"],
        "d_unc_5pct_gy": duvh["d_unc_5pct_gy"],
        "error_cancellation_index": eci["error_cancellation_index"],
        "eci_definition": eci,
        "decompositions": {"reference": _public_decomposition(reference_decomposition), "mapped": _public_decomposition(mapped_decomposition)},
        "visualization_scales_gy": visualization_metadata["scales_gy"],
        "visualization_clipping": visualization_metadata["clipping"],
    }
    view_root = Path(output_dir)
    view_root.mkdir(parents=True, exist_ok=True)
    plot_paths = {
        "subregion_png": str(write_subregion_plot(view_root, pair.organ, subregions=result["subregions"], axial_levels=axial_levels, angular_sectors=angular_sectors, absolute_dose_scale_gy=absolute_dose_scale_gy, signed_error_scale_gy=signed_error_scale_gy).as_posix()),
        "eci_waterfall_png": str(write_eci_waterfall_plot(view_root, pair.organ, signed_errors_gy=result["signed_errors_gy"], whole_organ_error_gy=result["whole_organ_mean_dose_error_gy"], eci=result["error_cancellation_index"], signed_error_scale_gy=signed_error_scale_gy).as_posix()),
        "duvh_png": str(write_duvh_plot(view_root, pair.organ, duvh=result["duvh_full"], absolute_dose_scale_gy=absolute_dose_scale_gy).as_posix()),
        "3d_subregions_png": str(write_subregion_3d_plot(view_root, pair.organ, xyz_mm=reference_decomposition["xyz"], label_volume=reference_decomposition["label_volume"], support=reference_decomposition["support"]).as_posix()),
    }
    npz_payload = {
        "reference_dose_gy": np.asarray(pair.reference_dose, dtype=np.float32),
        "mapped_dose_gy": np.asarray(pair.mapped_dose, dtype=np.float32),
        "reference_anatomical_mask": np.asarray(pair.reference_mask, dtype=np.float32),
        "mapped_anatomical_mask": np.asarray(pair.mapped_mask, dtype=np.float32),
        "reference_mask": np.asarray(reference_mask, dtype=np.float32),
        "mapped_mask": np.asarray(mapped_mask, dtype=np.float32),
        "reference_xyz_mm": np.asarray(reference_decomposition["xyz"], dtype=np.float32),
        "mapped_xyz_mm": np.asarray(mapped_decomposition["xyz"], dtype=np.float32),
        "signed_errors_gy": np.asarray(result["signed_errors_gy"], dtype=np.float64),
        "abs_errors_gy": np.asarray([row["abs_error_gy"] for row in result["subregions"]], dtype=np.float64),
        "reference_subregion_dmean_gy": np.asarray([row["reference_dmean_gy"] for row in result["subregions"]], dtype=np.float64),
        "mapped_subregion_dmean_gy": np.asarray([row["mapped_dmean_gy"] for row in result["subregions"]], dtype=np.float64),
        "duvh_thresholds_gy": np.asarray(duvh["thresholds_gy"], dtype=np.float64),
        "duvh_fraction_exceeding": np.asarray(duvh["fraction_exceeding"], dtype=np.float64),
        "duvh_percentage_exceeding": np.asarray(duvh["percentage_exceeding"], dtype=np.float64),
        "subregion_axial_level": np.asarray([row["axial_level"] for row in result["subregions"]], dtype=np.int32),
        "subregion_angular_sector": np.asarray([row["angular_sector"] for row in result["subregions"]], dtype=np.int32),
    }
    if pair.reference_dose_support is not None:
        npz_payload["reference_dose_validity_support"] = np.asarray(pair.reference_dose_support, dtype=np.float32)
    if pair.mapped_dose_support is not None:
        npz_payload["mapped_dose_validity_support"] = np.asarray(pair.mapped_dose_support, dtype=np.float32)
    artifacts = write_kaichen_organ_artifacts(view_root, pair.organ, metrics=result, npz_payload=npz_payload)
    metrics_csv = Path(artifacts["metrics_csv"])
    with metrics_csv.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pair_id", pair.pair_id])
        writer.writerow(["mask_view", pair.mask_view])
        writer.writerow(["reference_mask", pair.reference_mask_name])
        writer.writerow(["mapped_mask", pair.mapped_mask_name])
        for row in result["subregions"]:
            label = f"sr_{int(row['axial_level'])}_{int(row['angular_sector'])}"
            writer.writerow([f"{label}_reference_dmean_gy", row["reference_dmean_gy"]])
            writer.writerow([f"{label}_mapped_dmean_gy", row["mapped_dmean_gy"]])
            writer.writerow([f"{label}_signed_error_gy", row["signed_error_gy"]])
            writer.writerow([f"{label}_abs_error_gy", row["abs_error_gy"]])
            writer.writerow([f"{label}_n_voxels_reference", row["n_voxels_reference"]])
            writer.writerow([f"{label}_n_voxels_mapped", row["n_voxels_mapped"]])
        writer.writerow(["visualization_scales_gy", json.dumps(result["visualization_scales_gy"], sort_keys=True)])
        for name, stats in result["visualization_clipping"].items():
            for stat_name, value in stats.items():
                writer.writerow([f"visualization_clipping_{name}_{stat_name}", value])
    result["plot_paths"] = plot_paths
    result["artifact_paths"] = {**plot_paths, **artifacts}
    if geometry_spec is not None:
        geometry_result = evaluate_pair_containment(
            query_mask=geometry_spec.query_mask,
            target_mask=geometry_spec.target_mask,
            query_geometry=geometry_spec.query_geometry,
            target_geometry=geometry_spec.target_geometry,
            delta_phi_xyz_mm=delta_phi_xyz_mm,
            transform_validity=transform_validity,
            phi_rs=phi_rs,
            transform_mode=geometry_spec.transform_mode,
            axial_levels=axial_levels,
            angular_sectors=angular_sectors,
            occupancy_threshold=occupancy_threshold,
            tolerance_rule=str(kaichen_cfg.get("containment_tolerance_rule", "kaichen_voxel_diagonal")),
        )
        result["geometry_evaluation"] = {
            "composition": geometry_result["composition"],
            "containment_fraction": geometry_result["containment_fraction"],
            "mean_abs_axial_displacement": geometry_result["mean_abs_axial_displacement"],
            "mean_angular_displacement_over_pi": geometry_result["mean_angular_displacement_over_pi"],
        }
    return result


def write_geometry_evaluation_artifacts(output_dir: str | Path, organ: str, geometry_result: dict[str, Any]) -> dict[str, str]:
    return _write_geometry_artifacts(Path(output_dir), organ, geometry_result)
