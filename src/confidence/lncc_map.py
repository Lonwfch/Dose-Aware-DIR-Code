from __future__ import annotations
import math
import torch
from scipy.ndimage import uniform_filter
from src.stage1.geometry import SpatialGeometry
from .types import ConfidenceConfig, LNCCResult


def _tensor(value):
    if isinstance(value, torch.Tensor):
        if torch.is_complex(value): raise ValueError("LNCC inputs must be real-valued")
        return value.to(dtype=torch.float64)
    tensor = torch.as_tensor(value)
    if torch.is_complex(tensor): raise ValueError("LNCC inputs must be real-valued")
    return tensor.to(dtype=torch.float64)


def local_lncc(A, B, support, geometry: SpatialGeometry, config: ConfidenceConfig) -> LNCCResult:
    A, B, support = _tensor(A), _tensor(B), _tensor(support)
    if A.ndim != 3 or tuple(A.shape) != geometry.shape_zyx or tuple(B.shape) != geometry.shape_zyx or tuple(support.shape) != geometry.shape_zyx:
        raise ValueError("LNCC inputs must match geometry")
    if not torch.isfinite(A).all() or not torch.isfinite(B).all() or not torch.isfinite(support).all() or bool((support < 0).any()) or bool((support > 1).any()):
        raise ValueError("LNCC inputs must be finite and support in [0,1]")
    radius = tuple(int(math.floor(config.confidence_lncc_radius_mm / s + .5)) for s in geometry.spacing_xyz_mm)
    kernel_xyz = tuple(2 * r + 1 for r in radius)
    kernel_zyx = (kernel_xyz[2], kernel_xyz[1], kernel_xyz[0])
    nominal = float(math.prod(kernel_zyx))

    def conv(x: torch.Tensor) -> torch.Tensor:
        array = x.detach().cpu().numpy()
        filtered = uniform_filter(array, size=kernel_zyx, mode="constant", cval=0.0)
        return torch.as_tensor(filtered * nominal, dtype=A.dtype, device=A.device)

    w = support
    sw = conv(w)
    sA = conv(w * A)
    sB = conv(w * B)
    sA2 = conv(w * A * A)
    sB2 = conv(w * B * B)
    sAB = conv(w * A * B)
    eps = config.lncc_epsilon
    muA = sA / (sw + eps)
    muB = sB / (sw + eps)
    varA = (sA2 / (sw + eps) - muA * muA).clamp_min(0)
    varB = (sB2 / (sw + eps) - muB * muB).clamp_min(0)
    cov = sAB / (sw + eps) - muA * muB
    frac = sw / nominal
    supported = (support > 0) & (frac >= config.lncc_min_support_fraction)
    nondeg = supported & (varA >= config.lncc_variance_epsilon) & (varB >= config.lncc_variance_epsilon)
    corr = torch.where(nondeg, cov / (torch.sqrt(varA * varB) + eps), torch.zeros_like(cov)).clamp(-1, 1)
    S = torch.where(supported, (1 + corr) / 2, torch.zeros_like(corr))
    return LNCCResult(corr.detach().clone(), supported.detach().clone(), frac.detach().clone(), S.detach().clone(), radius, kernel_zyx, tuple(float(r * s) for r, s in zip(radius, geometry.spacing_xyz_mm)))
