"""Geometry-preserving physical pyramids for Task 5."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from src.stage1.geometry import SpatialGeometry
from src.stage2.transform import identity_pull_grid, warp_pull, physical_xyz_to_continuous_index_xyz


def _as_xyz(value) -> tuple[float, float, float]:
    return tuple(float(x) for x in value)


@dataclass(frozen=True)
class PyramidLevel:
    index: int
    factor: int
    geometry: SpatialGeometry


class GeometryPyramid:
    def __init__(self, levels: tuple[PyramidLevel, ...], original_geometry: SpatialGeometry):
        self.levels = levels
        self.original_geometry = original_geometry

    @classmethod
    def from_geometry(cls, geometry: SpatialGeometry, factors=(4, 2, 1)) -> "GeometryPyramid":
        levels: list[PyramidLevel] = []
        nxyz = tuple(reversed(geometry.shape_zyx))
        spacing = _as_xyz(geometry.spacing_xyz_mm)
        origin = _as_xyz(geometry.origin_xyz_mm)
        direction = geometry.direction_xyz
        import numpy as np
        direction_np = np.asarray(direction, dtype=float)
        for index, factor in enumerate(tuple(int(x) for x in factors)):
            if factor < 1:
                raise ValueError("pyramid factors must be positive")
            target_xyz = tuple(max(1, int(math.ceil(n / factor))) for n in nxyz)
            target_zyx = tuple(reversed(target_xyz))
            target_spacing = tuple(n * s / m for n, s, m in zip(nxyz, spacing, target_xyz))
            delta = np.asarray(target_spacing, dtype=float) - np.asarray(spacing, dtype=float)
            target_origin = tuple(np.asarray(origin) + direction_np @ (delta / 2.0))
            level_geometry = SpatialGeometry(
                shape_zyx=target_zyx,
                spacing_xyz_mm=target_spacing,
                origin_xyz_mm=target_origin,
                direction_xyz=direction,
                coordinate_system=geometry.coordinate_system,
            )
            levels.append(PyramidLevel(index=index, factor=factor, geometry=level_geometry))
        return cls(tuple(levels), geometry)

    def level(self, index: int) -> PyramidLevel:
        return self.levels[index]

    def __len__(self) -> int:
        return len(self.levels)


def _sample_channels(source: torch.Tensor, source_geometry: SpatialGeometry, target_geometry: SpatialGeometry, mode: str) -> torch.Tensor:
    if source.ndim == 3:
        source = source[None, None]
        squeeze = "scalar"
    elif source.ndim == 4:
        source = source[None]
        squeeze = "channel"
    elif source.ndim == 5:
        squeeze = False
    else:
        raise ValueError("source must have shape (Z,Y,X), (C,Z,Y,X), or (N,C,Z,Y,X)")
    grid = identity_pull_grid(target_geometry, batch_size=source.shape[0], dtype=source.dtype, device=source.device)
    sampled = warp_pull(source, grid, source_geometry, mode=mode)
    if squeeze == "scalar":
        return sampled[0, 0]
    if squeeze == "channel":
        return sampled[0]
    return sampled


def resample_scalar(source: torch.Tensor, source_geometry: SpatialGeometry, target_geometry: SpatialGeometry, *, mode: str = "linear") -> torch.Tensor:
    """Sample a scalar or channel-first array at physical target coordinates."""

    return _sample_channels(source, source_geometry, target_geometry, mode)


def transfer_velocity(source_velocity: torch.Tensor, source_geometry: SpatialGeometry, target_geometry: SpatialGeometry) -> torch.Tensor:
    """Physically resample velocity components without amplitude scaling."""

    # The centered-grid convention can place a target center just beyond a
    # source boundary. Border replication avoids artificial zero velocities.
    if source_velocity.ndim == 4:
        source_velocity = source_velocity[None]
        squeeze_batch = True
    else:
        squeeze_batch = False
    grid = identity_pull_grid(target_geometry, batch_size=source_velocity.shape[0], dtype=source_velocity.dtype, device=source_velocity.device)
    indices = physical_xyz_to_continuous_index_xyz(grid, source_geometry)
    limits = torch.as_tensor((source_geometry.shape_zyx[2]-1, source_geometry.shape_zyx[1]-1, source_geometry.shape_zyx[0]-1), dtype=indices.dtype, device=indices.device)
    clamped = torch.minimum(torch.maximum(indices, torch.zeros_like(indices)), limits)
    origin = torch.as_tensor(source_geometry.origin_xyz_mm, dtype=clamped.dtype, device=clamped.device)
    spacing = torch.as_tensor(source_geometry.spacing_xyz_mm, dtype=clamped.dtype, device=clamped.device)
    direction = torch.as_tensor(source_geometry.direction_xyz, dtype=clamped.dtype, device=clamped.device)
    physical = torch.matmul(clamped * spacing, direction.T) + origin
    result = warp_pull(source_velocity, physical, source_geometry, mode="linear")
    if squeeze_batch:
        result = result[0]
    if result.ndim == 4 and result.shape[0] == 3:
        return result
    if result.ndim == 5 and result.shape[1] == 3:
        return result
    raise ValueError("velocity must contain three xyz channels")


__all__ = ["PyramidLevel", "GeometryPyramid", "resample_scalar", "transfer_velocity"]
