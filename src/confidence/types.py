from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import torch


def _frozen_tensor(value: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    return value.detach().clone().contiguous()


@dataclass(frozen=True)
class ConfidenceConfig:
    gradient_scale_percentile: float
    hu_clip_low: float
    hu_clip_high: float
    high_hu_low: float
    high_hu_high: float
    confidence_lncc_radius_mm: float
    lncc_epsilon: float
    lncc_variance_epsilon: float
    lncc_min_support_fraction: float
    eta: float
    c_CT: float
    c_keep: float

    def __post_init__(self) -> None:
        numeric = ("gradient_scale_percentile", "hu_clip_low", "hu_clip_high", "high_hu_low", "high_hu_high", "confidence_lncc_radius_mm", "lncc_epsilon", "lncc_variance_epsilon", "lncc_min_support_fraction", "eta", "c_CT", "c_keep")
        for name in numeric:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite numeric value")
            if not torch.isfinite(torch.tensor(float(value))):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, float(value))
        if not (0 < self.gradient_scale_percentile <= 100): raise ValueError("gradient_scale_percentile must be in (0,100]")
        if not self.hu_clip_low < self.hu_clip_high: raise ValueError("hu_clip_low must be below hu_clip_high")
        if not (self.hu_clip_low <= self.high_hu_low < self.high_hu_high <= self.hu_clip_high): raise ValueError("HU ramp must lie inside HU clip range")
        if self.confidence_lncc_radius_mm <= 0: raise ValueError("confidence_lncc_radius_mm must be positive")
        if self.lncc_epsilon <= 0 or self.lncc_variance_epsilon <= 0: raise ValueError("LNCC epsilons must be positive")
        if not (0 < self.lncc_min_support_fraction <= 1): raise ValueError("lncc_min_support_fraction must be in (0,1]")
        if self.eta <= 0: raise ValueError("eta must be positive")
        if not (0 < self.c_CT <= 1) or not (0 < self.c_keep <= 1): raise ValueError("confidence floors must be in (0,1]")


@dataclass(frozen=True)
class GradientResult:
    components: torch.Tensor
    magnitude: torch.Tensor
    valid: torch.Tensor
    q_gradient: float = 0.0
    valid_count: int = 0


@dataclass(frozen=True)
class LNCCResult:
    LNCC_I: torch.Tensor
    C_LNCC: torch.Tensor
    support_fraction: torch.Tensor
    S_I: torch.Tensor
    radius_vox_xyz: tuple[int, int, int]
    kernel_size_zyx: tuple[int, int, int]
    effective_half_width_xyz_mm: tuple[float, float, float]


@dataclass(frozen=True)
class FrozenConfidenceMaps:
    C_safe: torch.Tensor
    G_RS: torch.Tensor
    G_2: torch.Tensor
    G_I: torch.Tensor
    C_grad_RS: torch.Tensor
    H_RS: torch.Tensor
    H_2: torch.Tensor
    H_I: torch.Tensor
    F_CT: torch.Tensor
    LNCC_I: torch.Tensor
    C_LNCC: torch.Tensor
    LNCC_support_fraction: torch.Tensor
    S_I: torch.Tensor
    C_A: torch.Tensor
    W_CT: torch.Tensor
    W_keep: torch.Tensor
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        names = ("C_safe", "G_RS", "G_2", "G_I", "C_grad_RS", "H_RS", "H_2", "H_I", "F_CT", "LNCC_I", "C_LNCC", "LNCC_support_fraction", "S_I", "C_A", "W_CT", "W_keep")
        tensors = {}
        for name in names:
            tensor = _frozen_tensor(getattr(self, name))
            if tensor.requires_grad or tensor.grad_fn is not None: raise ValueError(f"{name} must be detached")
            if not torch.isfinite(tensor).all(): raise ValueError(f"{name} contains nonfinite values")
            tensors[name] = tensor
            object.__setattr__(self, name, tensor)
        shape = tensors["C_A"].shape
        if any(tensors[name].shape != shape for name in names): raise ValueError("all confidence maps must share one grid")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
