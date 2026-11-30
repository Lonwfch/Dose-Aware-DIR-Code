from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from src.stage2.lazy_context import Stage2FieldRequirements
from src.stage2.transform import warp_pull
from .objective import LossResult

@dataclass(frozen=True)
class CoverageLossConfig:
    epsilon: float
    def __post_init__(self):
        if not math.isfinite(float(self.epsilon)) or self.epsilon <= 0: raise ValueError("coverage epsilon must be positive and finite")

class CoverageLoss(torch.nn.Module):
    def __init__(self, config): super().__init__(); self.config = config
    def stage2_requirements(self):
        return Stage2FieldRequirements(confidence_fields=frozenset({"C_safe"}))

    def stage2_inputs(self, provider):
        _, validity = provider.transform()
        return {"C0": provider.confidence("C_safe"), "delta_phi": provider.safe_delta_phi(), "geometry": provider.geometry, "transform_validity": validity}
    def forward(self, C0, delta_phi, geometry, transform_validity=None):
        if C0.ndim == 3: C0 = C0[None]
        if delta_phi.ndim != 5 or delta_phi.shape[-1] != 3 or C0.shape != delta_phi.shape[:-1]: raise ValueError("coverage input shape mismatch")
        if not torch.isfinite(C0).all() or bool((C0 < 0).any()) or bool((C0 > 1).any()): raise ValueError("C0 must be finite and in [0,1]")
        C0 = C0.detach(); denominator = C0.sum()
        if bool(denominator <= self.config.epsilon): raise ValueError("C_safe has no coverage support")
        sampled, support = warp_pull(C0[:, None], delta_phi, geometry, mode="linear", validity=transform_validity, return_validity=True); final = sampled[:, 0] * support.to(sampled.dtype); loss = torch.relu(C0 - final).sum() / (denominator + self.config.epsilon)
        return LossResult(loss, {"baseline_coverage_sum": float(denominator.detach().item()), "final_coverage_sum": float(final.detach().sum().item())})
