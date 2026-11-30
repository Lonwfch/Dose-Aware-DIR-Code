"""Legacy point-valued hard DVH helper for fully known dose arrays.

This function has no dose-support input. Historical callers passed zero-padded
arrays; their resulting curves must not be relabeled as observed whole-organ
DVHs when any organ dose is unknown. New support-explicit evaluation uses the
versioned whole-organ bounds API instead.
"""

from __future__ import annotations

import torch

__all__ = ["hard_dvh"]


def hard_dvh(dose: torch.Tensor, mask: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Return cumulative fractions assuming every masked dose value is known."""
    dose_t = torch.as_tensor(dose, dtype=torch.float64).reshape(-1)
    mask_t = torch.as_tensor(mask, dtype=torch.float64).reshape(-1)
    bins_t = torch.as_tensor(bins, dtype=torch.float64)
    if dose_t.shape != mask_t.shape:
        raise ValueError("dose and mask shapes must match")
    if bins_t.ndim != 1 or bins_t.numel() == 0:
        raise ValueError("bins must be a 1-D non-empty vector")
    if not (bool(torch.isfinite(dose_t).all()) and bool(torch.isfinite(mask_t).all()) and bool(torch.isfinite(bins_t).all())):
        raise ValueError("dose, mask, and bins must be finite")
    if bool((mask_t < 0).any()):
        raise ValueError("mask must be nonnegative")
    support = float(mask_t.sum().item())
    if support <= 0.0:
        raise ValueError("hard DVH organ support is empty")
    fractions = []
    mask_dev = mask_t.to(dtype=torch.float64)
    dose_dev = dose_t.to(dtype=torch.float64)
    for bin_value in bins_t:
        covered = mask_dev * (dose_dev >= float(bin_value)).to(dtype=torch.float64)
        fractions.append(covered.sum() / support)
    return torch.stack(fractions)
