"""Organ mask volume metrics for Task-6 read-only evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.stage1.geometry import SpatialGeometry
from src.stage2.transform import warp_pull

# Matches Task-1C1b/1C3 QA mask-volume and reconstruction Dice contracts:
# occupied voxels satisfy mask > 0.5 on the corresponding geometry grid.
MASK_OCCUPANCY_THRESHOLD = 0.5

__all__ = [
    "MASK_OCCUPANCY_THRESHOLD",
    "compute_organ_volume_metrics",
    "mask_volume_cc",
    "stage2_warped_mask",
    "voxel_volume_cc",
]


def voxel_volume_cc(geometry: SpatialGeometry) -> float:
    """Physical voxel volume in cubic centimeters."""
    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")
    return float(np.prod(np.asarray(geometry.spacing_xyz_mm, dtype=np.float64)) / 1000.0)


def mask_volume_cc(
    mask: np.ndarray,
    geometry: SpatialGeometry,
    *,
    threshold: float = MASK_OCCUPANCY_THRESHOLD,
) -> dict[str, float | int]:
    """Return occupied organ volume using a documented occupancy threshold."""
    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")
    array = np.asarray(mask, dtype=np.float64)
    if tuple(array.shape) != tuple(geometry.shape_zyx):
        raise ValueError("mask must match geometry.shape_zyx")
    if not np.isfinite(array).all():
        raise ValueError("mask must be finite")
    if float(threshold) < 0.0:
        raise ValueError("threshold must be nonnegative")
    n_voxels = int(np.count_nonzero(array > float(threshold)))
    voxel_cc = voxel_volume_cc(geometry)
    return {
        "volume_cc": float(n_voxels * voxel_cc),
        "n_voxels": n_voxels,
        "voxel_volume_cc": voxel_cc,
        "occupancy_threshold": float(threshold),
    }


def stage2_warped_mask(
    mask_rs: np.ndarray,
    geometry: SpatialGeometry,
    phi: torch.Tensor,
    transform_validity: torch.Tensor | None,
) -> np.ndarray:
    """Warp RayStation baseline mask M_RS with the final Stage-2 residual transform."""
    if phi.ndim != 5 or phi.shape[-1] != 3:
        raise ValueError("final residual transform must have shape N,Z,Y,X,3")
    source = torch.as_tensor(mask_rs, dtype=torch.float64)
    phi_t = torch.as_tensor(phi)
    source = source.to(dtype=phi_t.dtype, device=phi_t.device).unsqueeze(0).unsqueeze(0)
    warped = warp_pull(source, phi_t, geometry, mode="linear", validity=transform_validity)
    if transform_validity is not None:
        validity = torch.as_tensor(transform_validity, dtype=torch.bool, device=warped.device)
        if validity.shape != warped.shape[0:1] + warped.shape[2:]:
            raise ValueError("transform validity must match warped mask grid")
        warped = warped.masked_fill(~validity.unsqueeze(1), 0.0)
    return warped.detach().cpu().to(dtype=torch.float64)[0, 0].numpy()


def _pct_delta(numerator: float, denominator: float) -> float | None:
    if denominator == 0.0:
        return None
    return float(100.0 * (numerator - denominator) / denominator)


def compute_organ_volume_metrics(
    *,
    mask_c1: np.ndarray,
    mask_c2: np.ndarray,
    mask_rs: np.ndarray,
    mask_stage2: np.ndarray,
    geometry_c1: SpatialGeometry,
    geometry_c2: SpatialGeometry,
) -> dict[str, Any]:
    """Compute native, fixed, and warped organ volumes plus relative changes."""
    v_c1 = mask_volume_cc(mask_c1, geometry_c1)
    v_c2 = mask_volume_cc(mask_c2, geometry_c2)
    v_s1 = mask_volume_cc(mask_rs, geometry_c2)
    v_s2 = mask_volume_cc(mask_stage2, geometry_c2)
    return {
        "original_c1_volume_cc": v_c1["volume_cc"],
        "original_c2_volume_cc": v_c2["volume_cc"],
        "stage1_warped_c1_volume_cc": v_s1["volume_cc"],
        "stage2_warped_c1_volume_cc": v_s2["volume_cc"],
        "delta_volume_stage1_to_stage2_pct": _pct_delta(v_s2["volume_cc"], v_s1["volume_cc"]),
        "delta_volume_stage2_vs_c2_pct": _pct_delta(v_s2["volume_cc"], v_c2["volume_cc"]),
        "delta_volume_stage1_vs_c2_pct": _pct_delta(v_s1["volume_cc"], v_c2["volume_cc"]),
        "n_voxels": {
            "original_c1": v_c1["n_voxels"],
            "original_c2": v_c2["n_voxels"],
            "stage1_warped_c1_on_c2": v_s1["n_voxels"],
            "stage2_warped_c1_on_c2": v_s2["n_voxels"],
        },
        "definitions": {
            "volume_unit": "cc",
            "occupancy_threshold": MASK_OCCUPANCY_THRESHOLD,
            "original_c1_volume_cc": "V_C1 = volume(M1,o) on native C1 geometry",
            "original_c2_volume_cc": "V_C2 = volume(M2,o) on fixed C2 geometry",
            "stage1_warped_c1_volume_cc": "V_S1 = volume(M_RS,o) on fixed C2 geometry",
            "stage2_warped_c1_volume_cc": (
                "V_S2 = volume(warp(M_RS,o, delta_phi_final), o) on fixed C2 geometry"
            ),
            "warped_mask_interpolation": "linear soft-mask warp; invalid transform support zeroed",
            "volume_from_mask": (
                "count voxels with mask > occupancy_threshold times physical voxel volume"
            ),
            "occupancy_contract": (
                "threshold 0.5 matches Task-1C1b mask_volume_cc and Task-1C3 reconstruction QA Dice"
            ),
        },
    }
