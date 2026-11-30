"""Organ-relative spatial analysis of dose and containment.

Attribution: Kaichen's spatial dose-validation method is prior group work.
This module adapts axial x angular subregion analysis, ECI, DUVH, and
transform-based containment into the production Task-6 evaluator boundary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from src.evaluation.kaichen_containment import evaluate_containment
from src.evaluation.kaichen_geometry import decompose_subregions
from src.evaluation.kaichen_io import write_kaichen_organ_artifacts
from src.evaluation.kaichen_metrics import compare_subregion_dose, compute_duvh, error_cancellation_index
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
from src.stage1.geometry import SpatialGeometry

__all__ = ["evaluate_kaichen_organ", "evaluate_kaichen_spatial"]


def evaluate_kaichen_spatial(
    *,
    reference_dose: np.ndarray,
    mapped_dose: np.ndarray,
    organ_mask: np.ndarray,
    geometry: SpatialGeometry | None = None,
    mapped_mask: np.ndarray | None = None,
    axial_levels: int = 5,
    angular_sectors: int = 4,
    duvh_threshold_gy: float = 2.0,
    duvh_n_thresholds: int = 100,
    occupancy_threshold: float = MASK_OCCUPANCY_THRESHOLD,
) -> dict[str, Any]:
    """Compare reference vs mapped dose with independent subregion decompositions."""
    if geometry is None:
        return _evaluate_index_space(
            reference_dose=reference_dose,
            mapped_dose=mapped_dose,
            organ_mask=organ_mask,
            mapped_mask=mapped_mask,
            axial_levels=axial_levels,
            angular_sectors=angular_sectors,
            duvh_threshold_gy=duvh_threshold_gy,
            duvh_n_thresholds=duvh_n_thresholds,
        )
    ref_mask = organ_mask
    map_mask = organ_mask if mapped_mask is None else mapped_mask
    ref_decomp = decompose_subregions(
        ref_mask,
        geometry,
        axial_levels=axial_levels,
        angular_sectors=angular_sectors,
        threshold=occupancy_threshold,
    )
    map_decomp = decompose_subregions(
        map_mask,
        geometry,
        axial_levels=axial_levels,
        angular_sectors=angular_sectors,
        threshold=occupancy_threshold,
    )
    dose_metrics = compare_subregion_dose(
        reference_dose=reference_dose,
        mapped_dose=mapped_dose,
        reference_decomposition=ref_decomp,
        mapped_decomposition=map_decomp,
        axial_levels=axial_levels,
        angular_sectors=angular_sectors,
    )
    duvh = compute_duvh(
        np.asarray([row["abs_error_gy"] for row in dose_metrics["subregions"]], dtype=np.float64),
        n_thresholds=duvh_n_thresholds,
        duvh_threshold_gy=duvh_threshold_gy,
    )
    eci = error_cancellation_index(
        whole_organ_error_gy=dose_metrics["whole_organ_mean_dose_error_gy"],
        mean_abs_subregion_error_gy=dose_metrics["mean_abs_subregion_error_gy"],
    )
    payload = _assemble_payload(
        dose_metrics=dose_metrics,
        duvh=duvh,
        eci=eci,
        axial_levels=axial_levels,
        angular_sectors=angular_sectors,
        duvh_threshold_gy=duvh_threshold_gy,
        occupancy_threshold=occupancy_threshold,
        reference_decomposition=ref_decomp,
        mapped_decomposition=map_decomp,
        containment=None,
        artifact_paths={},
    )
    payload["_reference_xyz_mm"] = ref_decomp["xyz"]
    payload["_reference_label_volume"] = ref_decomp["label_volume"]
    payload["_reference_support"] = ref_decomp["support"]
    return payload


def evaluate_kaichen_organ(
    *,
    organ: str,
    output_dir: str | Path,
    reference_dose: np.ndarray,
    mapped_dose: np.ndarray,
    reference_mask: np.ndarray,
    mapped_mask: np.ndarray,
    geometry_c2: SpatialGeometry,
    geometry_c1: SpatialGeometry,
    target_mask_c1: np.ndarray,
    phi_final_xyz_mm: torch.Tensor,
    transform_validity: torch.Tensor | None,
    config: Mapping[str, Any],
    phi_rs: Any = None,
) -> dict[str, Any]:
    """Run spatial analysis for one organ and write its artifacts."""
    kaichen_cfg = dict(config.get("kaichen", config))
    axial_levels = int(kaichen_cfg.get("axial_levels", 5))
    angular_sectors = int(kaichen_cfg.get("angular_sectors", 4))
    duvh_threshold_gy = float(kaichen_cfg.get("duvh_threshold_gy", 2.0))
    duvh_n_thresholds = int(kaichen_cfg.get("duvh_n_thresholds", 100))
    occupancy_threshold = float(
        kaichen_cfg.get(
            "mask_occupancy_threshold",
            config.get("organ_volume", {}).get("occupancy_threshold", MASK_OCCUPANCY_THRESHOLD),
        )
    )
    tolerance_rule = str(kaichen_cfg.get("containment_tolerance_rule", "kaichen_voxel_diagonal"))
    visualization_scales = resolve_visualization_scales(config)
    absolute_dose_scale_gy = visualization_scales["absolute_dose_gy"]
    signed_error_scale_gy = visualization_scales["signed_error_gy"]
    spatial = evaluate_kaichen_spatial(
        reference_dose=reference_dose,
        mapped_dose=mapped_dose,
        organ_mask=reference_mask,
        mapped_mask=mapped_mask,
        geometry=geometry_c2,
        axial_levels=axial_levels,
        angular_sectors=angular_sectors,
        duvh_threshold_gy=duvh_threshold_gy,
        duvh_n_thresholds=duvh_n_thresholds,
        occupancy_threshold=occupancy_threshold,
    )
    visualization_metadata = kaichen_visualization_metadata(
        reference_dmean_gy=[row["reference_dmean_gy"] for row in spatial["subregions"]],
        mapped_dmean_gy=[row["mapped_dmean_gy"] for row in spatial["subregions"]],
        signed_errors_gy=spatial["signed_errors_gy"],
        whole_organ_error_gy=spatial["whole_organ_mean_dose_error_gy"],
        duvh_thresholds_gy=spatial["duvh_full"]["thresholds_gy"],
        absolute_dose_scale_gy=absolute_dose_scale_gy,
        signed_error_scale_gy=signed_error_scale_gy,
    )
    spatial["configuration"]["visualization_scales_gy"] = visualization_metadata["scales_gy"]
    spatial["visualization_scales_gy"] = visualization_metadata["scales_gy"]
    spatial["visualization_clipping"] = visualization_metadata["clipping"]
    containment = evaluate_containment(
        query_mask_c2=reference_mask,
        target_mask_c1=target_mask_c1,
        geometry_c2=geometry_c2,
        geometry_c1=geometry_c1,
        phi_final_xyz_mm=phi_final_xyz_mm,
        transform_validity=transform_validity,
        axial_levels=axial_levels,
        angular_sectors=angular_sectors,
        occupancy_threshold=occupancy_threshold,
        tolerance_rule=tolerance_rule,
        phi_rs=phi_rs,
        stage="stage2",
    )
    spatial["containment"] = {
        key: value
        for key, value in containment.items()
        if key not in {"query_xyz_mm", "mapped_xyz_mm", "contained_mask", "finite_mask", "inside_transform_mask"}
    }
    spatial["mean_abs_axial_displacement"] = containment["mean_abs_axial_displacement"]
    spatial["mean_angular_displacement_over_pi"] = containment["mean_angular_displacement_over_pi"]
    spatial["containment_fraction"] = containment["containment_fraction"]

    kaichen_root = Path(output_dir) / "kaichen_spatial"
    plot_paths = {
        "subregion_png": str(
            write_subregion_plot(
                kaichen_root,
                organ,
                subregions=spatial["subregions"],
                axial_levels=axial_levels,
                angular_sectors=angular_sectors,
                absolute_dose_scale_gy=absolute_dose_scale_gy,
                signed_error_scale_gy=signed_error_scale_gy,
            ).as_posix()
        ),
        "eci_waterfall_png": str(
            write_eci_waterfall_plot(
                kaichen_root,
                organ,
                signed_errors_gy=spatial["signed_errors_gy"],
                whole_organ_error_gy=spatial["whole_organ_mean_dose_error_gy"],
                eci=spatial.get("error_cancellation_index"),
                signed_error_scale_gy=signed_error_scale_gy,
            ).as_posix()
        ),
        "duvh_png": str(write_duvh_plot(kaichen_root, organ, duvh=spatial["duvh_full"], absolute_dose_scale_gy=absolute_dose_scale_gy).as_posix()),
        "3d_subregions_png": str(
            write_subregion_3d_plot(
                kaichen_root,
                organ,
                xyz_mm=spatial["_reference_xyz_mm"],
                label_volume=spatial["_reference_label_volume"],
                support=spatial["_reference_support"],
            ).as_posix()
        ),
        "3d_containment_png": str(
            write_containment_3d_plot(
                kaichen_root,
                organ,
                mapped_xyz_mm=containment["mapped_xyz_mm"],
                contained_mask=containment["contained_mask"],
                finite_mask=containment["finite_mask"],
                inside_mask=containment["inside_transform_mask"],
            ).as_posix()
        ),
    }
    spatial["plot_paths"] = plot_paths
    npz_payload = {
        "signed_errors_gy": np.asarray(spatial["signed_errors_gy"], dtype=np.float64),
        "abs_errors_gy": np.asarray([row["abs_error_gy"] for row in spatial["subregions"]], dtype=np.float64),
        "duvh_thresholds_gy": np.asarray(spatial["duvh_full"]["thresholds_gy"], dtype=np.float64),
        "duvh_fraction_exceeding": np.asarray(spatial["duvh_full"]["fraction_exceeding"], dtype=np.float64),
        "duvh_percentage_exceeding": np.asarray(spatial["duvh_full"]["percentage_exceeding"], dtype=np.float64),
        "reference_xyz_mm": spatial["_reference_xyz_mm"],
        "mapped_query_xyz_mm": containment["query_xyz_mm"],
        "mapped_target_xyz_mm": containment["mapped_xyz_mm"],
        "contained_mask": containment["contained_mask"].astype(np.uint8),
        "subregion_axial_level": np.asarray([row["axial_level"] for row in spatial["subregions"]], dtype=np.int32),
        "subregion_angular_sector": np.asarray([row["angular_sector"] for row in spatial["subregions"]], dtype=np.int32),
    }
    artifact_paths = write_kaichen_organ_artifacts(
        kaichen_root,
        organ,
        metrics=spatial,
        npz_payload=npz_payload,
    )
    spatial["artifact_paths"] = {**plot_paths, **artifact_paths}
    spatial["organ"] = organ
    for key in ("_reference_xyz_mm", "_reference_label_volume", "_reference_support"):
        spatial.pop(key, None)
    return spatial


def _assemble_payload(
    *,
    dose_metrics: dict[str, Any],
    duvh: dict[str, Any],
    eci: dict[str, Any],
    axial_levels: int,
    angular_sectors: int,
    duvh_threshold_gy: float,
    occupancy_threshold: float,
    reference_decomposition: dict[str, Any] | None,
    mapped_decomposition: dict[str, Any] | None,
    containment: dict[str, Any] | None,
    artifact_paths: dict[str, str],
) -> dict[str, Any]:
    subregions = []
    for row in dose_metrics["subregions"]:
        subregions.append(
            {
                **row,
                "reference_dmean": row["reference_dmean_gy"],
                "mapped_dmean": row["mapped_dmean_gy"],
                "signed_error": row["signed_error_gy"],
                "abs_error": row["abs_error_gy"],
            }
        )
    return {
        "attribution": "Adapted from Kaichen prior group spatial dose-validation method",
        "configuration": {
            "axial_levels": int(axial_levels),
            "angular_sectors": int(angular_sectors),
            "duvh_threshold_gy": float(duvh_threshold_gy),
            "mask_occupancy_threshold": float(occupancy_threshold),
            "coordinate_system": "LPS physical mm",
            "subregion_convention": "normalized inferior-to-superior axial x angular sector about each axial slice centroid",
        },
        "axial_levels": int(axial_levels),
        "angular_sectors": int(angular_sectors),
        "duvh_threshold_gy": float(duvh_threshold_gy),
        "reference_whole_organ_dmean_gy": dose_metrics["reference_whole_organ_dmean_gy"],
        "mapped_whole_organ_dmean_gy": dose_metrics["mapped_whole_organ_dmean_gy"],
        "whole_organ_mean_dose_error_gy": dose_metrics["whole_organ_mean_dose_error_gy"],
        "reference_d1_gy": dose_metrics["reference_d1_gy"],
        "mapped_d1_gy": dose_metrics["mapped_d1_gy"],
        "d1_error_gy": dose_metrics["d1_error_gy"],
        "n_configured_subregions": dose_metrics["n_configured_subregions"],
        "n_valid_subregions": dose_metrics["n_valid_subregions"],
        "valid_subregion_fraction": dose_metrics["valid_subregion_fraction"],
        "mean_abs_subregion_error_gy": dose_metrics["mean_abs_subregion_error_gy"],
        "max_abs_subregion_error_gy": dose_metrics["max_abs_subregion_error_gy"],
        "mean_abs_subregion_error": dose_metrics["mean_abs_subregion_error_gy"],
        "max_abs_subregion_error": dose_metrics["max_abs_subregion_error_gy"],
        "max_error_location": dose_metrics["max_error_location"],
        "signed_errors_gy": dose_metrics["signed_errors_gy"],
        "subregions": subregions,
        "duvh_full": duvh,
        "duvh_at_threshold_gy": duvh["duvh_at_threshold_gy"],
        "duvh": duvh["duvh_at_threshold_gy"],
        "d_unc_5pct_gy": duvh["d_unc_5pct_gy"],
        "error_cancellation_index": eci["error_cancellation_index"],
        "eci_definition": eci,
        "decompositions": {
            "reference": _public_decomposition(reference_decomposition),
            "mapped": _public_decomposition(mapped_decomposition),
        },
        "containment": containment,
        "artifact_paths": artifact_paths,
    }


def _public_decomposition(decomposition: dict[str, Any] | None) -> dict[str, Any] | None:
    if decomposition is None:
        return None
    return {
        "axial_levels": decomposition.get("axial_levels"),
        "angular_sectors": decomposition.get("angular_sectors"),
        "axial_min_mm": decomposition.get("axial_min_mm"),
        "axial_max_mm": decomposition.get("axial_max_mm"),
        "centroid_xyz_mm": [float(v) for v in np.asarray(decomposition["centroid_xyz_mm"]).tolist()]
        if "centroid_xyz_mm" in decomposition
        else None,
        "n_regions": len(decomposition["regions"]),
    }


def _decompose_index_space(active_mask: np.ndarray, *, axial_levels: int, angular_sectors: int) -> dict[str, Any]:
    support = np.asarray(active_mask) > 0
    if not np.any(support):
        raise ValueError("organ support is empty")
    coords = np.argwhere(support)
    z_min, z_max = int(coords[:, 0].min()), int(coords[:, 0].max())
    zz, yy, xx = np.indices(support.shape)
    if z_max == z_min:
        axial_idx = np.zeros(support.shape, dtype=np.int64)
    else:
        axial_idx = np.floor((zz - z_min) * axial_levels / (z_max - z_min + 1e-12)).astype(np.int64)
        axial_idx = np.clip(axial_idx, 0, axial_levels - 1)
    slice_y = np.zeros(support.shape[0], dtype=np.float64)
    slice_x = np.zeros(support.shape[0], dtype=np.float64)
    for z in np.unique(coords[:, 0]):
        point_mask = coords[:, 0] == z
        slice_y[z] = coords[point_mask, 1].mean()
        slice_x[z] = coords[point_mask, 2].mean()
    angle = np.arctan2(yy - slice_y[zz], xx - slice_x[zz])
    angular_idx = np.floor((angle + np.pi) * angular_sectors / (2.0 * np.pi)).astype(np.int64)
    angular_idx = np.clip(angular_idx, 0, angular_sectors - 1)
    regions: dict[tuple[int, int], dict[str, Any]] = {}
    flat_indices = (coords[:, 0] * support.shape[1] * support.shape[2] + coords[:, 1] * support.shape[2] + coords[:, 2]).astype(np.int64)
    axial_on_support = axial_idx[support]
    angular_on_support = angular_idx[support]
    for az in range(axial_levels):
        for ang in range(angular_sectors):
            point_mask = (axial_on_support == az) & (angular_on_support == ang)
            if int(point_mask.sum()) == 0:
                continue
            regions[(az, ang)] = {"flat_indices": flat_indices[point_mask]}
    return {"support": support, "regions": regions}

def _evaluate_index_space(
    *,
    reference_dose: np.ndarray,
    mapped_dose: np.ndarray,
    organ_mask: np.ndarray,
    mapped_mask: np.ndarray | None,
    axial_levels: int,
    angular_sectors: int,
    duvh_threshold_gy: float,
    duvh_n_thresholds: int,
) -> dict[str, Any]:
    """Legacy index-space path for lightweight unit tests without geometry."""
    if axial_levels < 1 or angular_sectors < 1:
        raise ValueError("axial_levels and angular_sectors must be positive")
    ref = np.asarray(reference_dose, dtype=np.float64)
    mapped = np.asarray(mapped_dose, dtype=np.float64)
    mask = np.asarray(organ_mask, dtype=np.float64)
    map_mask = mask if mapped_mask is None else np.asarray(mapped_mask, dtype=np.float64)
    if ref.shape != mapped.shape or ref.shape != mask.shape:
        raise ValueError("dose and mask shapes must match")
    if not (np.isfinite(ref).all() and np.isfinite(mapped).all() and np.isfinite(mask).all()):
        raise ValueError("dose and mask must be finite")

    ref_decomp = _decompose_index_space(mask, axial_levels=axial_levels, angular_sectors=angular_sectors)
    map_decomp = _decompose_index_space(map_mask, axial_levels=axial_levels, angular_sectors=angular_sectors)
    dose_metrics = compare_subregion_dose(
        reference_dose=ref,
        mapped_dose=mapped,
        reference_decomposition=ref_decomp,
        mapped_decomposition=map_decomp,
        axial_levels=axial_levels,
        angular_sectors=angular_sectors,
    )
    duvh = compute_duvh(
        np.asarray([row["abs_error_gy"] for row in dose_metrics["subregions"]], dtype=np.float64),
        n_thresholds=duvh_n_thresholds,
        duvh_threshold_gy=duvh_threshold_gy,
    )
    eci = error_cancellation_index(
        whole_organ_error_gy=dose_metrics["whole_organ_mean_dose_error_gy"],
        mean_abs_subregion_error_gy=dose_metrics["mean_abs_subregion_error_gy"],
    )
    return _assemble_payload(
        dose_metrics=dose_metrics,
        duvh=duvh,
        eci=eci,
        axial_levels=axial_levels,
        angular_sectors=angular_sectors,
        duvh_threshold_gy=duvh_threshold_gy,
        occupancy_threshold=MASK_OCCUPANCY_THRESHOLD,
        reference_decomposition=ref_decomp,
        mapped_decomposition=map_decomp,
        containment=None,
        artifact_paths={},
    )
