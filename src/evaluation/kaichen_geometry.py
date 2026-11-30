"""Physical-coordinate helpers for spatial analysis."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.evaluation.organ_volume import MASK_OCCUPANCY_THRESHOLD
from src.stage1.geometry import SpatialGeometry

__all__ = [
    "decompose_subregions",
    "mask_occupancy_support",
    "mask_physical_points",
    "physical_axes",
    "slice_centroids_xyz",
]


def physical_axes(geometry: SpatialGeometry) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit left, posterior, and superior axes from canonical LPS geometry."""
    direction = np.asarray(geometry.direction_xyz, dtype=np.float64)
    left = direction[:, 0].copy()
    post = direction[:, 1].copy()
    superior = direction[:, 2].copy()
    for axis in (left, post, superior):
        norm = float(np.linalg.norm(axis))
        if norm <= 0.0:
            raise ValueError("geometry direction must be orthonormal")
        axis /= norm
    return left, post, superior


def mask_occupancy_support(mask: np.ndarray, *, threshold: float = MASK_OCCUPANCY_THRESHOLD) -> np.ndarray:
    array = np.asarray(mask, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("mask must be finite")
    return array > float(threshold)


def mask_physical_points(
    mask: np.ndarray,
    geometry: SpatialGeometry,
    *,
    threshold: float = MASK_OCCUPANCY_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Return LPS xyz (mm) and boolean support for occupied mask voxels."""
    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")
    support = mask_occupancy_support(mask, threshold=threshold)
    if tuple(mask.shape) != tuple(geometry.shape_zyx):
        raise ValueError("mask must match geometry.shape_zyx")
    if not np.any(support):
        raise ValueError("organ support is empty")
    zyx = np.argwhere(support)
    index_xyz = np.column_stack((zyx[:, 2], zyx[:, 1], zyx[:, 0])).astype(np.float64)
    spacing = np.asarray(geometry.spacing_xyz_mm, dtype=np.float64)
    origin = np.asarray(geometry.origin_xyz_mm, dtype=np.float64)
    direction = np.asarray(geometry.direction_xyz, dtype=np.float64)
    xyz = (index_xyz * spacing) @ direction.T + origin
    return xyz, support


def slice_centroids_xyz(xyz: np.ndarray, slice_indices: np.ndarray) -> np.ndarray:
    """Return the centroid of each axial slice for every point in ``xyz``."""
    points = np.asarray(xyz, dtype=np.float64)
    indices = np.asarray(slice_indices)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("xyz must have shape (N, 3)")
    if indices.ndim != 1 or indices.shape[0] != points.shape[0]:
        raise ValueError("slice_indices must match xyz")
    centers = np.empty_like(points)
    for slice_index in np.unique(indices):
        point_mask = indices == slice_index
        centers[point_mask] = points[point_mask].mean(axis=0)
    return centers


def decompose_subregions(
    mask: np.ndarray,
    geometry: SpatialGeometry,
    *,
    axial_levels: int,
    angular_sectors: int,
    threshold: float = MASK_OCCUPANCY_THRESHOLD,
) -> dict[str, Any]:
    """Assign occupied voxels to organ-relative axial x angular subregions."""
    if axial_levels < 1 or angular_sectors < 1:
        raise ValueError("axial_levels and angular_sectors must be positive")
    xyz, support = mask_physical_points(mask, geometry, threshold=threshold)
    zyx = np.argwhere(support)
    flat_indices = (
        zyx[:, 0] * support.shape[1] * support.shape[2] + zyx[:, 1] * support.shape[2] + zyx[:, 2]
    ).astype(np.int64)
    left, post, superior = physical_axes(geometry)
    axial = xyz @ superior
    z_min = float(axial.min())
    z_max = float(axial.max())
    if z_max == z_min:
        axial_idx = np.zeros(xyz.shape[0], dtype=np.int64)
    else:
        normalized = (axial - z_min) / (z_max - z_min)
        axial_idx = np.floor(normalized * axial_levels).astype(np.int64)
        axial_idx = np.clip(axial_idx, 0, axial_levels - 1)
    slice_centers = slice_centroids_xyz(xyz, zyx[:, 0])
    # Retain the global centroid as descriptive metadata only. Angular sectors
    # are defined from the independently computed center of each axial slice.
    global_centroid = xyz.mean(axis=0)
    rel_left = (xyz - slice_centers) @ left
    rel_post = (xyz - slice_centers) @ post
    angle = np.arctan2(rel_post, rel_left)
    angular_idx = np.floor((angle + np.pi) * angular_sectors / (2.0 * np.pi)).astype(np.int64)
    angular_idx = np.clip(angular_idx, 0, angular_sectors - 1)

    labels = axial_idx * angular_sectors + angular_idx
    flat_support = support.reshape(-1)
    label_volume = np.full(flat_support.shape, -1, dtype=np.int64)
    occupied_indices = np.flatnonzero(flat_support)
    label_volume[occupied_indices] = labels

    region_map: dict[tuple[int, int], dict[str, Any]] = {}
    for az in range(axial_levels):
        for ang in range(angular_sectors):
            key = (az, ang)
            point_mask = (axial_idx == az) & (angular_idx == ang)
            n = int(point_mask.sum())
            if n == 0:
                continue
            region_map[key] = {
                "axial_level": az,
                "angular_sector": ang,
                "n_voxels": n,
                "flat_indices": flat_indices[point_mask],
                "axial_coord": axial[point_mask],
                "angular_coord": angle[point_mask],
            }

    return {
        "support": support,
        "xyz": xyz,
        "axial_levels": int(axial_levels),
        "angular_sectors": int(angular_sectors),
        "axial_min_mm": z_min,
        "axial_max_mm": z_max,
        "centroid_xyz_mm": global_centroid,
        "slice_centroids_xyz_mm": slice_centers,
        "label_volume": label_volume.reshape(support.shape),
        "regions": region_map,
        "left_axis": left,
        "post_axis": post,
        "superior_axis": superior,
    }
