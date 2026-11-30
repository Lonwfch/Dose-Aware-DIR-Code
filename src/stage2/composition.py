from __future__ import annotations

import torch

from src.stage1.geometry import SpatialGeometry
from .transform import warp_pull


def compose_pull(
    outer_phi_xyz_mm: torch.Tensor,
    inner_phi_xyz_mm: torch.Tensor,
    outer_geometry: SpatialGeometry,
    *,
    outer_validity: torch.Tensor | None = None,
    inner_validity: torch.Tensor | None = None,
    return_validity: bool = False,
):
    """Compose absolute pull maps as ``outer(inner(x))``.

    The outer transform is sampled as a continuous 3-channel physical field
    using the same Task-2A sampler. Batch sizes must match exactly.
    """
    if outer_phi_xyz_mm.ndim != 5 or inner_phi_xyz_mm.ndim != 5 or outer_phi_xyz_mm.shape[-1] != 3 or inner_phi_xyz_mm.shape[-1] != 3:
        raise ValueError("pull transforms must have shape N,Z,Y,X,3")
    if outer_phi_xyz_mm.shape[0] != inner_phi_xyz_mm.shape[0]:
        raise ValueError("pull transform batch sizes must match exactly")
    if outer_validity is not None and outer_validity.shape != outer_phi_xyz_mm.shape[:-1]:
        raise ValueError("outer_validity shape mismatch")
    if inner_validity is not None and inner_validity.shape != inner_phi_xyz_mm.shape[:-1]:
        raise ValueError("inner_validity shape mismatch")
    outer_channels = outer_phi_xyz_mm.permute(0, 4, 1, 2, 3)
    sampled, support = warp_pull(
        outer_channels,
        inner_phi_xyz_mm,
        outer_geometry,
        validity=outer_validity,
        return_validity=True,
    )
    result = sampled.permute(0, 2, 3, 4, 1)
    if inner_validity is not None:
        support = support & (inner_validity > 0)
    finite = torch.isfinite(result).all(dim=-1)
    support = support & finite
    invalid_result = torch.full_like(result, float("nan")).detach()
    result = torch.where(support.unsqueeze(-1), result, invalid_result)
    return (result, support) if return_validity else result
