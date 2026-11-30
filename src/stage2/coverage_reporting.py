from __future__ import annotations

from typing import Any

import torch


__all__ = ["coverage_metrics"]


def _volume(value: Any, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if tensor.ndim == 5 and tuple(tensor.shape[:2]) == (1, 1):
        tensor = tensor[0, 0]
    elif tensor.ndim == 4 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 3:
        raise ValueError(f"{name} must have a single 3-D volume shape")
    return tensor


def coverage_metrics(c_d_rs: Any, transform_validity: Any) -> dict[str, float | int]:
    """Measure final-grid dose-support coverage without altering the loss."""
    support = _volume(c_d_rs, "C_D_RS").to(dtype=torch.float64)
    validity = _volume(transform_validity, "transform_validity").to(
        device=support.device, dtype=torch.bool
    )
    if support.shape != validity.shape:
        raise ValueError("C_D_RS and transform_validity shape mismatch")
    if not torch.isfinite(support).all():
        raise ValueError("C_D_RS must be finite")
    tolerance = 1e-5
    if bool((support < -tolerance).any()) or bool((support > 1.0 + tolerance).any()):
        raise ValueError("C_D_RS must be in [0,1]")
    support = support.clamp(0.0, 1.0)
    valid_support = validity & (support > 0.0)
    total_count = int(support.numel())
    transform_valid_count = int(validity.sum().item())
    support_count = int(valid_support.sum().item())
    denominator = float(total_count)
    return {
        # Counts and fractions use the complete final-grid volume as the
        # denominator.  This is also the native finalization definition and
        # lets reduced-level diagnostics be compared without a hidden change
        # from voxel fractions to fractions of valid voxels.
        "total_count": total_count,
        "transform_valid_count": transform_valid_count,
        "coverage_valid_count": support_count,
        "support_count": support_count,
        "transform_valid_fraction": float(transform_valid_count) / denominator,
        "coverage_valid_fraction": float(support_count) / denominator,
        "support_fraction": float(support_count) / denominator,
        "support_mean": float((support * validity.to(torch.float64)).sum().item() / denominator),
    }
