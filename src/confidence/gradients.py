from __future__ import annotations
import math
import numpy as np
import torch
from src.stage1.geometry import SpatialGeometry
from .types import GradientResult


def _tensor(value):
    if isinstance(value, torch.Tensor):
        if torch.is_complex(value): raise ValueError("confidence arrays must be real-valued")
        return value.to(dtype=torch.float64)
    tensor = torch.as_tensor(value)
    if torch.is_complex(tensor): raise ValueError("confidence arrays must be real-valued")
    return tensor.to(dtype=torch.float64)


def _derivative(image: torch.Tensor, valid: torch.Tensor, axis: int, spacing: float):
    n = image.shape[axis]; d = torch.zeros_like(image); ok = torch.zeros_like(valid, dtype=torch.bool)
    if n < 2: return d, ok
    c = [slice(None)] * 3; c[axis] = slice(1, -1)
    l = [slice(None)] * 3; l[axis] = slice(0, -2)
    r = [slice(None)] * 3; r[axis] = slice(2, None)
    centered = valid[tuple(c)] & valid[tuple(l)] & valid[tuple(r)]
    right_only = valid[tuple(c)] & valid[tuple(r)] & ~centered
    left_only = valid[tuple(c)] & valid[tuple(l)] & ~centered & ~right_only
    d[tuple(c)] = torch.where(centered, (image[tuple(r)] - image[tuple(l)]) / (2 * spacing), torch.where(right_only, (image[tuple(r)] - image[tuple(c)]) / spacing, torch.where(left_only, (image[tuple(c)] - image[tuple(l)]) / spacing, torch.zeros_like(image[tuple(c)]))))
    ok[tuple(c)] = centered | right_only | left_only
    first = [slice(None)] * 3; first[axis] = 0; second = [slice(None)] * 3; second[axis] = 1
    first_ok = valid[tuple(first)] & valid[tuple(second)]
    d[tuple(first)] = torch.where(first_ok, (image[tuple(second)] - image[tuple(first)]) / spacing, torch.zeros_like(image[tuple(first)])); ok[tuple(first)] = first_ok
    last = [slice(None)] * 3; last[axis] = -1; penult = [slice(None)] * 3; penult[axis] = -2
    last_ok = valid[tuple(last)] & valid[tuple(penult)]
    d[tuple(last)] = torch.where(last_ok, (image[tuple(last)] - image[tuple(penult)]) / spacing, torch.zeros_like(image[tuple(last)])); ok[tuple(last)] = last_ok
    return d, ok


def physical_gradient(image, geometry: SpatialGeometry, valid=None) -> GradientResult:
    image = _tensor(image)
    if image.ndim != 3 or tuple(image.shape) != geometry.shape_zyx: raise ValueError("image must match geometry.shape_zyx")
    if not torch.isfinite(image).all(): raise ValueError("CT image must be finite")
    valid = torch.ones_like(image, dtype=torch.bool) if valid is None else _tensor(valid).bool()
    if tuple(valid.shape) != geometry.shape_zyx: raise ValueError("gradient validity must match geometry")
    dz, vz = _derivative(image, valid, 0, geometry.spacing_xyz_mm[2]); dy, vy = _derivative(image, valid, 1, geometry.spacing_xyz_mm[1]); dx, vx = _derivative(image, valid, 2, geometry.spacing_xyz_mm[0])
    D_index = torch.stack((dx*geometry.spacing_xyz_mm[0], dy*geometry.spacing_xyz_mm[1], dz*geometry.spacing_xyz_mm[2]), dim=-1)
    R = torch.tensor(geometry.direction_xyz, dtype=image.dtype, device=image.device); invS = torch.diag(1 / torch.tensor(geometry.spacing_xyz_mm, dtype=image.dtype, device=image.device))
    grad = torch.matmul(torch.matmul(D_index, invS), R.T); grad_valid = vx & vy & vz
    magnitude = torch.where(grad_valid, torch.linalg.vector_norm(grad, dim=-1), torch.zeros_like(image))
    return GradientResult(grad.detach().clone(), magnitude.detach().clone(), grad_valid.detach().clone())


def robust_normalize_gradient(magnitude, valid, percentile: float):
    magnitude, valid = _tensor(magnitude), _tensor(valid).bool()
    if not (0 < percentile <= 100): raise ValueError("percentile must be in (0,100]")
    samples = magnitude[valid & torch.isfinite(magnitude)]
    if samples.numel() == 0: return torch.zeros_like(magnitude), 0.0, 0
    q = float(np.percentile(samples.detach().cpu().numpy(), percentile))
    if not math.isfinite(q) or q <= torch.finfo(magnitude.dtype).eps: return torch.zeros_like(magnitude), q, int(samples.numel())
    return torch.where(valid, torch.clamp(magnitude/q, 0, 1), torch.zeros_like(magnitude)).detach().clone(), q, int(samples.numel())
