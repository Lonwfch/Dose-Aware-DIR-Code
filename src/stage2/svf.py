from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from src.stage1.geometry import SpatialGeometry
from .composition import compose_pull
from .transform import identity_pull_grid, physical_xyz_to_continuous_index_xyz


def exp_svf(velocity_xyz_mm: torch.Tensor, geometry: SpatialGeometry, *, squaring_steps: int):
    """Exponentiate a physical-mm stationary velocity with true composition."""
    if not isinstance(squaring_steps, int) or isinstance(squaring_steps, bool) or squaring_steps < 0:
        raise ValueError("squaring_steps must be a nonnegative integer")
    if velocity_xyz_mm.ndim != 5 or velocity_xyz_mm.shape[1] != 3 or tuple(velocity_xyz_mm.shape[2:]) != geometry.shape_zyx:
        raise ValueError("velocity_xyz_mm must have shape N,3,Z,Y,X matching geometry")
    identity = identity_pull_grid(geometry, batch_size=velocity_xyz_mm.shape[0], dtype=velocity_xyz_mm.dtype, device=velocity_xyz_mm.device)
    valid = torch.isfinite(velocity_xyz_mm).all(dim=1)
    displacement = velocity_xyz_mm.permute(0, 2, 3, 4, 1) / (2.0 ** squaring_steps)
    phi = identity + displacement
    safe_phi = torch.where(torch.isfinite(phi).all(dim=-1, keepdim=True), phi, torch.zeros_like(phi))
    index = physical_xyz_to_continuous_index_xyz(safe_phi, geometry)
    limits = torch.as_tensor((geometry.shape_zyx[2] - 1, geometry.shape_zyx[1] - 1, geometry.shape_zyx[0] - 1), dtype=index.dtype, device=index.device)
    valid = valid & torch.isfinite(phi).all(dim=-1) & ((index >= 0) & (index <= limits)).all(dim=-1)
    invalid_phi = torch.full_like(phi, float("nan")).detach()
    phi = torch.where(valid.unsqueeze(-1), phi, invalid_phi)
    del displacement, safe_phi, index, limits, identity

    def compose_step(field, validity_float):
        validity = validity_float > 0.5
        composed, composed_validity = compose_pull(
            field,
            field,
            geometry,
            outer_validity=validity,
            inner_validity=validity,
            return_validity=True,
        )
        return composed, composed_validity.to(field.dtype)

    for _ in range(squaring_steps):
        if phi.requires_grad:
            phi, valid_float = checkpoint(
                compose_step,
                phi,
                valid.to(phi.dtype),
                use_reentrant=False,
            )
            valid = valid_float > 0.5
        else:
            phi, valid = compose_pull(
                phi,
                phi,
                geometry,
                outer_validity=valid,
                inner_validity=valid,
                return_validity=True,
            )
    return phi, valid


