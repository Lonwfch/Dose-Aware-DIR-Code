"""Physical FOV boundary anchoring for the residual Direct-SVF field."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from src.stage1.geometry import SpatialGeometry


@dataclass(frozen=True)
class BoundaryAnchorConfig:
    """Distance-to-FOV-boundary taper applied to the residual SVF.

    Distances are physical millimetres to the nearest fixed-image FOV face,
    measured on the voxel-center lattice along each array axis. Voxel count
    is not the scientific unit.
    """

    zero_band_mm: float = 10.0
    full_band_mm: float = 20.0
    taper: str = "cosine"
    reference: str = "fixed_c2_fov"

    def __post_init__(self) -> None:
        zero = float(self.zero_band_mm)
        full = float(self.full_band_mm)
        if not math.isfinite(zero) or zero < 0:
            raise ValueError("zero_band_mm must be finite and non-negative")
        if not math.isfinite(full) or full <= zero:
            raise ValueError("full_band_mm must be finite and greater than zero_band_mm")
        if str(self.taper) != "cosine":
            raise ValueError("boundary-anchor taper must be 'cosine'")
        if str(self.reference) != "fixed_c2_fov":
            raise ValueError("boundary-anchor reference must be 'fixed_c2_fov'")
        object.__setattr__(self, "zero_band_mm", zero)
        object.__setattr__(self, "full_band_mm", full)
        object.__setattr__(self, "taper", "cosine")
        object.__setattr__(self, "reference", "fixed_c2_fov")


def physical_distance_to_fov_boundary_mm(
    geometry: SpatialGeometry,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return ``(1, 1, Z, Y, X)`` millimetre distance to the nearest FOV face.

    Array axes remain ``Z, Y, X``. Spacing is physical ``x, y, z`` millimetres,
    so axis ``X`` uses ``spacing_xyz_mm[0]``. Origin and LPS direction do not
    change the result: the boundary is the image FOV, not a world-axis AABB.
    """

    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")
    nz, ny, nx = geometry.shape_zyx
    sx, sy, sz = geometry.spacing_xyz_mm
    z = torch.arange(nz, dtype=dtype, device=device)
    y = torch.arange(ny, dtype=dtype, device=device)
    x = torch.arange(nx, dtype=dtype, device=device)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    dx = torch.minimum(xx, (nx - 1) - xx) * sx
    dy = torch.minimum(yy, (ny - 1) - yy) * sy
    dz = torch.minimum(zz, (nz - 1) - zz) * sz
    distance = torch.minimum(torch.minimum(dx, dy), dz)
    return distance[None, None]


def boundary_weight(
    geometry: SpatialGeometry,
    config: BoundaryAnchorConfig,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Raised-cosine weight: 0 on 0–10 mm, 1 beyond 20 mm, smooth in between."""

    if not isinstance(config, BoundaryAnchorConfig):
        raise TypeError("config must be BoundaryAnchorConfig")
    distance = physical_distance_to_fov_boundary_mm(geometry, dtype=dtype, device=device)
    span = config.full_band_mm - config.zero_band_mm
    t = ((distance - config.zero_band_mm) / span).clamp(0.0, 1.0)
    return 0.5 * (1.0 - torch.cos(math.pi * t))


def apply_boundary_anchor(
    velocity_raw: torch.Tensor,
    geometry: SpatialGeometry,
    config: BoundaryAnchorConfig | None,
) -> torch.Tensor:
    """Return ``v_delta = w_boundary * v_raw`` without mutating ``v_raw``."""

    if config is None:
        return velocity_raw
    weight = boundary_weight(
        geometry, config, dtype=velocity_raw.dtype, device=velocity_raw.device
    )
    return velocity_raw * weight


__all__ = [
    "BoundaryAnchorConfig",
    "apply_boundary_anchor",
    "boundary_weight",
    "physical_distance_to_fov_boundary_mm",
]
