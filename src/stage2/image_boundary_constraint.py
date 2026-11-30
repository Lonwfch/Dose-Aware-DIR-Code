"""Differentiable image-domain normal constraint for residual SVFs.

The opt-in policy removes only the physical normal component of a residual
velocity on fixed-image faces.  It is intentionally not a distance taper or a
coordinate clamp: tangential components and all interior degrees of freedom
remain untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.stage1.geometry import SpatialGeometry


@dataclass(frozen=True)
class ImageBoundaryConstraintConfig:
    """Versioned identity for the image-face normal projection policy."""

    policy_id: str = "fixed_c2_image_faces_normal_v1"
    reference: str = "fixed_c2_image_domain"
    enabled: bool = True
    normal_definition: str = "physical_lps_image_axis_normals"

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not self.policy_id.strip():
            raise ValueError("policy_id must be a non-empty string")
        if self.reference != "fixed_c2_image_domain":
            raise ValueError(
                "image boundary constraint reference must be 'fixed_c2_image_domain'"
            )
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        if self.normal_definition != "physical_lps_image_axis_normals":
            raise ValueError(
                "normal_definition must be 'physical_lps_image_axis_normals'"
            )
        object.__setattr__(self, "policy_id", self.policy_id.strip())

    def as_dict(self) -> dict[str, object]:
        return {
            "policy_id": self.policy_id,
            "reference": self.reference,
            "enabled": self.enabled,
            "normal_definition": self.normal_definition,
        }


def _axis_face_mask(
    geometry: SpatialGeometry,
    axis: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Return a ``(1, 1, Z, Y, X)`` mask for both faces of one xyz axis."""

    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0 (x), 1 (y), or 2 (z)")
    nz, ny, nx = geometry.shape_zyx
    mask = torch.zeros((nz, ny, nx), dtype=dtype, device=device)
    if axis == 0:
        mask[:, :, 0] = 1
        mask[:, :, -1] = 1
    elif axis == 1:
        mask[:, 0, :] = 1
        mask[:, -1, :] = 1
    else:
        mask[0, :, :] = 1
        mask[-1, :, :] = 1
    return mask[None, None]


def image_face_normals(
    geometry: SpatialGeometry,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return outward physical-LPS normals for ``x-/x+/y-/y+/z-/z+`` faces.

    The result has shape ``(6, 3, Z, Y, X)``.  At edges and corners the
    corresponding face channels overlap, so callers can retain the complete
    incident-normal set rather than inventing an averaged corner normal.
    """

    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")
    direction = torch.tensor(
        geometry.direction_xyz, dtype=dtype, device=device
    )
    nz, ny, nx = geometry.shape_zyx
    normals = torch.zeros((6, 3, nz, ny, nx), dtype=dtype, device=device)
    normals[0, :, :, :, 0] = (-direction[:, 0]).view(3, 1, 1)
    normals[1, :, :, :, -1] = direction[:, 0].view(3, 1, 1)
    normals[2, :, :, 0, :] = (-direction[:, 1]).view(3, 1, 1)
    normals[3, :, :, -1, :] = direction[:, 1].view(3, 1, 1)
    normals[4, :, 0, :, :] = (-direction[:, 2]).view(3, 1, 1)
    normals[5, :, -1, :, :] = direction[:, 2].view(3, 1, 1)
    return normals


def constrain_image_boundary_normal(
    velocity_xyz_mm: torch.Tensor,
    geometry: SpatialGeometry,
    config: ImageBoundaryConstraintConfig | None,
) -> torch.Tensor:
    """Project face-normal velocity components to zero, preserving gradients.

    ``velocity_xyz_mm`` is ``(N, 3, Z, Y, X)`` in physical LPS millimetres.
    For each incident image-axis face normal ``n``, the operation is
    ``v <- v - (v dot n) n``.  The direction columns are orthonormal, so
    applying the three axis projections in sequence is the exact orthogonal
    projection at edges and corners as well as on individual faces.
    """

    if not isinstance(velocity_xyz_mm, torch.Tensor):
        raise TypeError("velocity_xyz_mm must be a torch.Tensor")
    if velocity_xyz_mm.ndim != 5 or velocity_xyz_mm.shape[1] != 3:
        raise ValueError("velocity_xyz_mm must have shape (N,3,Z,Y,X)")
    if tuple(velocity_xyz_mm.shape[2:]) != geometry.shape_zyx:
        raise ValueError("velocity_xyz_mm shape must match geometry")
    if velocity_xyz_mm.is_complex() or not velocity_xyz_mm.is_floating_point():
        raise TypeError("velocity_xyz_mm must be real floating point")
    if config is None:
        return velocity_xyz_mm
    if not isinstance(config, ImageBoundaryConstraintConfig):
        raise TypeError("config must be ImageBoundaryConstraintConfig or None")
    if not config.enabled:
        return velocity_xyz_mm

    direction = torch.tensor(
        geometry.direction_xyz,
        dtype=velocity_xyz_mm.dtype,
        device=velocity_xyz_mm.device,
    )
    constrained = velocity_xyz_mm
    for axis in range(3):
        normal = direction[:, axis].view(1, 3, 1, 1, 1)
        mask = _axis_face_mask(
            geometry,
            axis,
            dtype=velocity_xyz_mm.dtype,
            device=velocity_xyz_mm.device,
        )
        normal_component = (constrained * normal).sum(dim=1, keepdim=True)
        constrained = constrained - mask * normal_component * normal
    return constrained


__all__ = [
    "ImageBoundaryConstraintConfig",
    "constrain_image_boundary_normal",
    "image_face_normals",
]
