from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any
import torch
from torch import nn
from src.stage2.lazy_context import Stage2FieldRequirements

@dataclass
class DoseLossResult:
    loss: torch.Tensor
    reference_curves: Mapping[str, torch.Tensor] = field(default_factory=dict)
    prediction_curves: Mapping[str, torch.Tensor] = field(default_factory=dict)
    per_organ_losses: Mapping[str, torch.Tensor] = field(default_factory=dict)
    active_organs: tuple[str, ...] = ()
    inactive_organs: tuple[str, ...] = ()
    inactive_reasons: Mapping[str, str] = field(default_factory=dict)
    reference_support_sizes: Mapping[str, float] = field(default_factory=dict)
    prediction_support_sizes: Mapping[str, float] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

class DoseLoss(nn.Module):
    """Generic dose-loss boundary for Stage-2 objective orchestration."""

    def stage2_requirements(self) -> Stage2FieldRequirements:
        raise NotImplementedError

    def stage2_inputs(self, provider: Any) -> Mapping[str, Any]:
        raise NotImplementedError
    def forward(self, *, native_c1_dose, native_c1_organs, warped_c1_dose_on_c2, fixed_c2_organs, valid_coverage, native_c1_geometry, fixed_c2_geometry, metadata):
        raise NotImplementedError
