"""Opt-in sparse physical control-lattice parameterization of a residual SVF.

This module produces an effective dense *velocity*, never a displacement.
The control lattice is fixed to the native C2 image-domain faces so the same
trainable coefficients can be sampled independently at each pyramid level.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.stage1.geometry import SpatialGeometry


BACKEND_ID = "parameterized_svf"
BASIS_ID = "trilinear_control_lattice_v1"
MAX_CONTROL_SPACING_MM = 16.0
_MAX_GRID_VOXELS = 1_000_000


@dataclass(frozen=True)
class ParameterizedSVFConfig:
    basis_id: str = BASIS_ID
    control_spacing_mm: float = 16.0

    def __post_init__(self) -> None:
        if self.basis_id != BASIS_ID:
            raise ValueError(f"basis_id must be {BASIS_ID!r}")
        spacing = self.control_spacing_mm
        if isinstance(spacing, bool) or not isinstance(spacing, (float, int)):
            raise TypeError("control_spacing_mm must be a finite positive number")
        if not math.isfinite(float(spacing)) or float(spacing) <= 0:
            raise ValueError("control_spacing_mm must be finite and positive")
        if float(spacing) > MAX_CONTROL_SPACING_MM:
            raise ValueError("trilinear_control_lattice_v1 requires control_spacing_mm <= 16")
        object.__setattr__(self, "control_spacing_mm", float(spacing))


def native_face_control_geometry(
    native_geometry: SpatialGeometry, config: ParameterizedSVFConfig
) -> SpatialGeometry:
    """Place control endpoints on native C2 image faces in physical LPS mm."""

    if not isinstance(native_geometry, SpatialGeometry):
        raise TypeError("native_geometry must be SpatialGeometry")
    if not isinstance(config, ParameterizedSVFConfig):
        raise TypeError("config must be ParameterizedSVFConfig")
    native_counts_xyz = tuple(reversed(native_geometry.shape_zyx))
    native_spacing = np.asarray(native_geometry.spacing_xyz_mm, dtype=np.float64)
    extents = np.asarray(native_counts_xyz, dtype=np.float64) * native_spacing
    control_counts_xyz = tuple(
        max(2, int(math.ceil(float(extent) / config.control_spacing_mm)) + 1)
        for extent in extents
    )
    control_spacing = tuple(
        float(extent) / (count - 1)
        for extent, count in zip(extents, control_counts_xyz)
    )
    origin = np.asarray(native_geometry.origin_xyz_mm, dtype=np.float64)
    direction = np.asarray(native_geometry.direction_xyz, dtype=np.float64)
    face_origin = origin - direction @ (native_spacing / 2.0)
    return SpatialGeometry(
        shape_zyx=tuple(reversed(control_counts_xyz)),
        spacing_xyz_mm=control_spacing,
        origin_xyz_mm=tuple(float(value) for value in face_origin),
        direction_xyz=direction,
    )


class ParameterizedSVFParameterization(nn.Module):
    """Train physical-mm LPS SVF coefficients and sample a dense target field."""

    backend_id = BACKEND_ID

    def __init__(
        self,
        native_geometry: SpatialGeometry,
        target_geometry: SpatialGeometry,
        config: ParameterizedSVFConfig,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        coefficients: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(target_geometry, SpatialGeometry):
            raise TypeError("target_geometry must be SpatialGeometry")
        if not isinstance(config, ParameterizedSVFConfig):
            raise TypeError("config must be ParameterizedSVFConfig")
        self.native_geometry = native_geometry
        self.geometry = target_geometry
        self.config = config
        self.control_geometry = native_face_control_geometry(native_geometry, config)
        self.boundary_anchor = None
        self.image_boundary_constraint = None
        shape = (1, 3, *self.control_geometry.shape_zyx)
        if coefficients is None:
            initial = torch.zeros(shape, dtype=dtype, device=device)
        else:
            initial = torch.as_tensor(coefficients, dtype=dtype, device=device)
            if tuple(initial.shape) != shape:
                raise ValueError(f"coefficients must have shape {shape}, got {tuple(initial.shape)}")
            if not bool(torch.isfinite(initial).all()):
                raise ValueError("coefficients must be finite")
            initial = initial.detach().clone()
        self.coefficients = nn.Parameter(initial)

    def raw_velocity(self) -> nn.Parameter:
        """Return trainable LPS-mm control vectors (not the dense field)."""

        return self.coefficients

    def trainable_parameters(self) -> tuple[nn.Parameter, ...]:
        return (self.coefficients,)

    def _sampling_grid(
        self,
        target: SpatialGeometry,
        start_z: int,
        stop_z: int,
    ) -> torch.Tensor:
        device = self.coefficients.device
        dtype = self.coefficients.dtype
        z = torch.arange(start_z, stop_z, dtype=dtype, device=device)
        y = torch.arange(target.shape_zyx[1], dtype=dtype, device=device)
        x = torch.arange(target.shape_zyx[2], dtype=dtype, device=device)
        zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
        indices_xyz = torch.stack((xx, yy, zz), dim=-1)
        target_spacing = torch.as_tensor(target.spacing_xyz_mm, dtype=dtype, device=device)
        target_direction = torch.as_tensor(
            np.array(target.direction_xyz, copy=True), dtype=dtype, device=device
        )
        control_direction = torch.as_tensor(
            np.array(self.control_geometry.direction_xyz, copy=True),
            dtype=dtype,
            device=device,
        )
        origin_delta = torch.as_tensor(target.origin_xyz_mm, dtype=dtype, device=device) - torch.as_tensor(
            self.control_geometry.origin_xyz_mm, dtype=dtype, device=device
        )
        control_mm = (indices_xyz * target_spacing) @ target_direction.T
        control_mm = (control_mm + origin_delta) @ control_direction
        control_spacing = torch.as_tensor(
            self.control_geometry.spacing_xyz_mm, dtype=dtype, device=device
        )
        control_extent = control_spacing * torch.as_tensor(
            tuple(reversed(self.control_geometry.shape_zyx)), dtype=dtype, device=device
        ).sub(1)
        return (control_mm / control_extent * 2.0 - 1.0).unsqueeze(0)

    def velocity_at_geometry(self, geometry: SpatialGeometry) -> torch.Tensor:
        """Trilinearly sample physical LPS-mm controls at requested centers."""

        if not isinstance(geometry, SpatialGeometry):
            raise TypeError("geometry must be SpatialGeometry")
        z, y, x = geometry.shape_zyx
        slab_depth = max(1, min(z, _MAX_GRID_VOXELS // max(1, y * x)))
        slabs: list[torch.Tensor] = []
        for start in range(0, z, slab_depth):
            grid = self._sampling_grid(geometry, start, min(z, start + slab_depth))
            slabs.append(
                F.grid_sample(
                    self.coefficients,
                    grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=True,
                )
            )
        return slabs[0] if len(slabs) == 1 else torch.cat(slabs, dim=2)

    def velocity(self) -> torch.Tensor:
        return self.velocity_at_geometry(self.geometry)

    def with_target_geometry(self, geometry: SpatialGeometry) -> "ParameterizedSVFParameterization":
        return ParameterizedSVFParameterization(
            self.native_geometry,
            geometry,
            self.config,
            device=self.coefficients.device,
            dtype=self.coefficients.dtype,
            coefficients=self.coefficients.detach(),
        )

    def checkpoint_state(self) -> dict[str, object]:
        return {
            "backend": BACKEND_ID,
            "basis_id": self.config.basis_id,
            "control_spacing_mm": self.config.control_spacing_mm,
            "coefficients": self.coefficients.detach().cpu().clone(),
        }

    def identity(self) -> dict[str, object]:
        """Static representation identity for manifests and restart signatures."""

        geometry = self.control_geometry
        return {
            "backend": BACKEND_ID,
            "basis_id": self.config.basis_id,
            "control_spacing_mm": self.config.control_spacing_mm,
            "control_geometry": {
                "shape_zyx": list(geometry.shape_zyx),
                "spacing_xyz_mm": list(geometry.spacing_xyz_mm),
                "origin_xyz_mm": list(geometry.origin_xyz_mm),
                "direction_xyz": geometry.direction_xyz.tolist(),
                "coordinate_system": geometry.coordinate_system,
            },
            "coefficient_shape": list(self.coefficients.shape),
            "velocity_units": "physical_mm",
            "component_order": "LPS_xyz",
        }


__all__ = [
    "BACKEND_ID",
    "BASIS_ID",
    "ParameterizedSVFConfig",
    "ParameterizedSVFParameterization",
    "native_face_control_geometry",
]
