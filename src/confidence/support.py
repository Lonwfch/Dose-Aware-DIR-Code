from __future__ import annotations
import torch
from src.stage1.geometry import SpatialGeometry


def _tensor(value):
    if isinstance(value, torch.Tensor):
        if torch.is_complex(value): raise ValueError("coverage maps must be real-valued")
        return value.to(dtype=torch.float64)
    tensor = torch.as_tensor(value)
    if torch.is_complex(tensor): raise ValueError("coverage maps must be real-valued")
    return tensor.to(dtype=torch.float64)


def combine_coverage(C_I_RS, C_D_RS, geometry: SpatialGeometry) -> torch.Tensor:
    a, b = _tensor(C_I_RS), _tensor(C_D_RS)
    if a.ndim != 3 or b.ndim != 3 or tuple(a.shape) != geometry.shape_zyx or tuple(b.shape) != geometry.shape_zyx:
        raise ValueError("coverage maps must match the exact C2 geometry")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all() or bool((a < 0).any()) or bool((a > 1).any()) or bool((b < 0).any()) or bool((b > 1).any()):
        raise ValueError("coverage maps must be finite and in [0,1]")
    return torch.minimum(a, b).detach().clone()
