from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from src.stage1.types import CaseInputs
from .svf import exp_svf
from .transform import warp_pull


@dataclass(frozen=True)
class ResidualWarpResult:
    delta_phi_xyz_mm: torch.Tensor
    transform_validity: torch.Tensor
    I_RS: torch.Tensor
    D_RS: torch.Tensor
    M_RS: Mapping[str, torch.Tensor]
    C_I_RS: torch.Tensor
    C_D_RS: torch.Tensor
    support_I_RS: torch.Tensor
    support_D_RS: torch.Tensor


def warp_stage1_quantities(case: CaseInputs, velocity_xyz_mm: torch.Tensor, *, squaring_steps: int) -> ResidualWarpResult:
    """Run the common SVF and pull warp once for every moving Stage-1 quantity."""
    if not isinstance(case, CaseInputs):
        raise TypeError("case must be CaseInputs")
    geometry = case.I2.geometry
    phi, transform_validity = exp_svf(velocity_xyz_mm, geometry, squaring_steps=squaring_steps)
    def sample(volume, mode="linear"):
        return warp_pull(torch.tensor(volume.data, dtype=velocity_xyz_mm.dtype, device=velocity_xyz_mm.device)[None, None], phi, geometry, mode=mode, validity=transform_validity, return_validity=True)
    I, support_I = sample(case.I_RS)
    D, support_D = sample(case.D_RS)
    masks = {organ: sample(volume)[0][:, 0] for organ, volume in case.M_RS.items()}
    C_I, _ = sample(case.C_I_RS)
    C_D, _ = sample(case.C_D_RS)
    return ResidualWarpResult(phi, transform_validity, I, D, masks, C_I, C_D, support_I, support_D)


def zero_residual_bridge(case: CaseInputs, *, dtype: torch.dtype = torch.float64) -> ResidualWarpResult:
    """Execute the real exp_svf -> warp path with exactly zero residual velocity."""
    shape = case.I2.geometry.shape_zyx
    velocity = torch.zeros((1, 3, *shape), dtype=dtype)
    return warp_stage1_quantities(case, velocity, squaring_steps=0)

