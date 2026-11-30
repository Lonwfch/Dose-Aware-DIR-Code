"""Pair-specific containment and displacement evaluation.

This is deliberately separate from dose ROI metrics. Anatomical masks define
the query and target geometry here; dose-validity support is not substituted
for either mask.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.evaluation.kaichen_geometry import decompose_subregions, mask_occupancy_support, physical_axes
from src.evaluation.kaichen_containment import require_phi_rs
from src.evaluation.organ_volume import MASK_OCCUPANCY_THRESHOLD
from src.stage1.geometry import SpatialGeometry


def _voxel_centers_xyz(geometry: SpatialGeometry) -> np.ndarray:
    z, y, x = geometry.shape_zyx
    spacing = np.asarray(geometry.spacing_xyz_mm, dtype=np.float64)
    origin = np.asarray(geometry.origin_xyz_mm, dtype=np.float64)
    direction = np.asarray(geometry.direction_xyz, dtype=np.float64)
    zz, yy, xx = np.meshgrid(np.arange(z), np.arange(y), np.arange(x), indexing="ij")
    index_xyz = np.stack((xx, yy, zz), axis=-1).astype(np.float64)
    return (index_xyz * spacing) @ direction.T + origin


def _nearest_distance(query_xyz: np.ndarray, target_xyz: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(target_xyz, dtype=np.float64))
    query = np.asarray(query_xyz, dtype=np.float64)
    finite = np.isfinite(query).all(axis=1)
    distances = np.full(query.shape[0], np.inf, dtype=np.float64)
    if finite.any():
        distances[finite], _ = tree.query(query[finite], k=1, workers=-1)
    return distances


def _tolerance(geometry: SpatialGeometry, rule: str) -> dict[str, Any]:
    if rule != "kaichen_voxel_diagonal":
        raise ValueError(f"unknown containment tolerance rule: {rule}")
    spacing = np.asarray(geometry.spacing_xyz_mm, dtype=np.float64)
    return {
        "tolerance_mm": float(2.0 * np.linalg.norm(spacing)),
        "rule": rule,
        "geometry": "target_geometry",
        "spacing_xyz_mm": [float(v) for v in spacing.tolist()],
        "definition": "2 * sqrt(sx^2 + sy^2 + sz^2) using target support geometry spacing (mm)",
    }


def _delta_points(
    query_xyz: np.ndarray,
    query_zyx: np.ndarray,
    delta_phi_xyz_mm: torch.Tensor | None,
    transform_validity: torch.Tensor | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if delta_phi_xyz_mm is None:
        raise ValueError("delta_phi is required for a residual-composed containment evaluation")
    if delta_phi_xyz_mm.ndim != 5 or delta_phi_xyz_mm.shape[-1] != 3:
        raise ValueError("delta_phi must have shape N,Z,Y,X,3")
    field = delta_phi_xyz_mm[0].detach().cpu().numpy()
    intermediate = field[query_zyx[:, 0], query_zyx[:, 1], query_zyx[:, 2], :]
    finite = np.isfinite(intermediate).all(axis=1)
    if transform_validity is None:
        inside = np.ones(len(query_xyz), dtype=bool)
    else:
        valid = transform_validity.detach().cpu().numpy()[0].astype(bool)
        inside = valid[query_zyx[:, 0], query_zyx[:, 1], query_zyx[:, 2]]
    return intermediate, finite, inside, "delta_phi"


def evaluate_pair_containment(
    *,
    query_mask: np.ndarray,
    target_mask: np.ndarray,
    query_geometry: SpatialGeometry,
    target_geometry: SpatialGeometry,
    delta_phi_xyz_mm: torch.Tensor | None,
    transform_validity: torch.Tensor | None,
    phi_rs: Any,
    transform_mode: str,
    axial_levels: int,
    angular_sectors: int,
    occupancy_threshold: float = MASK_OCCUPANCY_THRESHOLD,
    tolerance_rule: str = "kaichen_voxel_diagonal",
) -> dict[str, Any]:
    """Evaluate containment with one explicit composition: phi_RS, phi_RS o delta_phi, or delta_phi."""
    if transform_mode in {"phi_rs", "phi_rs_o_delta_phi"}:
        phi_rs = require_phi_rs(phi_rs, transform_mode=transform_mode)
    query_support = mask_occupancy_support(query_mask, threshold=occupancy_threshold)
    target_support = mask_occupancy_support(target_mask, threshold=occupancy_threshold)
    if not np.any(query_support):
        raise ValueError("query organ support is empty")
    if not np.any(target_support):
        raise ValueError("target organ support is empty")

    query_zyx = np.argwhere(query_support)
    query_xyz = _voxel_centers_xyz(query_geometry)[query_support]
    target_xyz = _voxel_centers_xyz(target_geometry)[target_support]
    if transform_mode == "phi_rs":
        intermediate = query_xyz
        finite = np.ones(len(query_xyz), dtype=bool)
        inside = np.ones(len(query_xyz), dtype=bool)
        composition = "phi_RS"
    elif transform_mode in {"phi_rs_o_delta_phi", "delta_phi"}:
        intermediate, finite, inside, composition = _delta_points(
            query_xyz, query_zyx, delta_phi_xyz_mm, transform_validity
        )
        if transform_mode == "phi_rs_o_delta_phi":
            composition = "phi_RS o delta_phi"
        else:
            composition = "delta_phi"
    else:
        raise ValueError(f"unknown transform mode: {transform_mode}")

    used_phi_rs = False
    if transform_mode in {"phi_rs", "phi_rs_o_delta_phi"}:
        mappable = finite & inside
        mapped_xyz = np.full((len(intermediate), 3), np.nan, dtype=np.float64)
        phi_rs_valid = np.zeros(len(intermediate), dtype=bool)
        if np.any(mappable):
            mapped, mapped_valid = phi_rs.map_points_xyz(intermediate[mappable])
            mapped_xyz[mappable] = np.asarray(mapped, dtype=np.float64)
            phi_rs_valid[mappable] = np.asarray(mapped_valid, dtype=bool)
        inside = inside & phi_rs_valid
        used_phi_rs = True
    else:
        mapped_xyz = np.asarray(intermediate, dtype=np.float64)
    finite = finite & np.isfinite(mapped_xyz).all(axis=1)

    tolerance = _tolerance(target_geometry, tolerance_rule)
    distances = _nearest_distance(mapped_xyz, target_xyz)
    contained = finite & inside & (distances <= tolerance["tolerance_mm"])
    outside = finite & inside & ~contained

    left, post, superior = physical_axes(query_geometry)
    query_center = query_xyz.mean(axis=0)
    query_axial = (query_xyz - query_center) @ superior
    query_angle = np.arctan2((query_xyz - query_center) @ post, (query_xyz - query_center) @ left)
    mapped_axial = (mapped_xyz - query_center) @ superior
    mapped_angle = np.arctan2((mapped_xyz - query_center) @ post, (mapped_xyz - query_center) @ left)
    axial_disp = np.abs(mapped_axial - query_axial)
    angular_disp = np.abs(((mapped_angle - query_angle + np.pi) % (2.0 * np.pi)) - np.pi) / np.pi

    decomposition = decompose_subregions(
        query_mask, query_geometry, axial_levels=axial_levels,
        angular_sectors=angular_sectors, threshold=occupancy_threshold,
    )
    flat_indices = (
        query_zyx[:, 0] * query_support.shape[1] * query_support.shape[2]
        + query_zyx[:, 1] * query_support.shape[2]
        + query_zyx[:, 2]
    )
    per_subregion = []
    worst = None
    for (az, ang), region in decomposition["regions"].items():
        active = np.isin(flat_indices, region["flat_indices"])
        if not np.any(active):
            continue
        fraction = float(contained[active].sum() / active.sum())
        row = {
            "axial_level": az,
            "angular_sector": ang,
            "n_query_points": int(active.sum()),
            "n_inside_transform_support": int(inside[active].sum()),
            "n_contained": int(contained[active].sum()),
            "n_outside": int(outside[active].sum()),
            "containment_fraction": fraction,
            "mean_abs_axial_displacement": float(axial_disp[active].mean()),
            "mean_angular_displacement_over_pi": float(angular_disp[active].mean()),
        }
        per_subregion.append(row)
        if worst is None or fraction < worst["containment_fraction"]:
            worst = {"axial_level": az, "angular_sector": ang, "containment_fraction": fraction}

    finite_inside = finite & inside
    return {
        "tolerance": tolerance,
        "n_query_points": int(len(query_xyz)),
        "n_inside_transform_support": int(inside.sum()),
        "n_contained": int(contained.sum()),
        "n_outside": int(outside.sum()),
        "containment_fraction": float(contained.sum() / len(query_xyz)),
        "mean_abs_axial_displacement": float(axial_disp[finite_inside].mean()) if np.any(finite_inside) else 0.0,
        "mean_angular_displacement_over_pi": float(angular_disp[finite_inside].mean()) if np.any(finite_inside) else 0.0,
        "per_subregion": per_subregion,
        "worst_containment_subregion": worst,
        "composition": composition,
        "transform_mode": transform_mode,
        "used_phi_rs": used_phi_rs,
        "additive_dvf_shortcut": False,
        "query_xyz_mm": query_xyz,
        "mapped_xyz_mm": mapped_xyz,
        "target_xyz_mm": target_xyz,
        "contained_mask": contained,
        "finite_mask": finite,
        "inside_transform_mask": inside,
    }
