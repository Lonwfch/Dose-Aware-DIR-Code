from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from src.stage2.lazy_context import Stage2FieldRequirements
from src.stage2.transform import _identity_pull_planes
from .objective import LossResult


class _BaselineResidualSquares(torch.autograd.Function):
    """Retain the scalar residual field; replay vector work in bounded planes."""
    @staticmethod
    def forward(ctx, delta_phi, geometry):
        ctx.geometry = geometry
        ctx.save_for_backward(delta_phi)
        result = delta_phi.new_empty(delta_phi.shape[:-1])
        for index, identity in _identity_pull_planes(geometry, dtype=delta_phi.dtype, device=delta_phi.device):
            result[:, index].copy_((delta_phi[:, index] - identity).square().sum(dim=-1))
        return result

    @staticmethod
    def backward(ctx, grad_output):
        delta_phi, = ctx.saved_tensors
        gradient = torch.empty_like(delta_phi)
        for index, identity in _identity_pull_planes(ctx.geometry, dtype=delta_phi.dtype, device=delta_phi.device):
            derivative = (delta_phi[:, index] - identity) * 2
            gradient[:, index].copy_(grad_output[:, index].unsqueeze(-1) * derivative)
        return gradient, None

@dataclass(frozen=True)
class BaselineKeepConfig:
    epsilon: float
    def __post_init__(self):
        if not math.isfinite(float(self.epsilon)) or self.epsilon <= 0: raise ValueError("baseline keep epsilon must be positive and finite")

class BaselineKeepLoss(torch.nn.Module):
    def __init__(self, config, *, release_owned_idle_after_identity=False, resource_check=None):
        super().__init__(); self.config = config
        if type(release_owned_idle_after_identity) is not bool:
            raise TypeError("owned identity cache policy must be boolean")
        if release_owned_idle_after_identity and not callable(resource_check):
            raise ValueError("owned identity cache release requires the existing resource check")
        self.release_owned_idle_after_identity = release_owned_idle_after_identity
        self.resource_check = resource_check
        self.last_identity_idle_release = None
    def stage2_requirements(self):
        return Stage2FieldRequirements(confidence_fields=frozenset({"W_keep"}))

    def stage2_inputs(self, provider):
        _, validity = provider.transform()
        return {"delta_phi": provider.safe_delta_phi(), "W_keep": provider.confidence("W_keep") * validity.to(provider.velocity.dtype), "geometry": provider.geometry}
    def forward(self, delta_phi, W_keep, geometry):
        if delta_phi.ndim != 5 or delta_phi.shape[-1] != 3 or tuple(delta_phi.shape[1:4]) != geometry.shape_zyx: raise ValueError("delta_phi must have shape N,Z,Y,X,3")
        if W_keep.ndim == 3: W_keep = W_keep[None]
        if W_keep.shape != delta_phi.shape[:-1]: raise ValueError("W_keep shape mismatch")
        for index in range(geometry.shape_zyx[0]):
            if (not torch.isfinite(delta_phi[:, index]).all()
                    or not torch.isfinite(W_keep[:, index]).all()
                    or bool((W_keep[:, index] < 0).any())):
                raise ValueError("baseline keep inputs must be finite and non-negative")
        W_keep = W_keep.detach()
        self.last_identity_idle_release = None
        if self.release_owned_idle_after_identity and delta_phi.device.type == "cuda":
            self.last_identity_idle_release = {}
            self._release_owned_idle(delta_phi.device, boundary="entry")
        residual_sq = _BaselineResidualSquares.apply(delta_phi, geometry)
        if self.release_owned_idle_after_identity and delta_phi.device.type == "cuda":
            self._release_owned_idle(delta_phi.device, boundary="identity")
        denominator = W_keep.sum()
        if bool(denominator <= self.config.epsilon): raise ValueError("W_keep has no baseline-protection support")
        return LossResult((W_keep * residual_sq).sum() / (denominator + self.config.epsilon), {"support_sum": float(denominator.detach().item()), "units": "mm^2"})

    def _release_owned_idle(self, device, *, boundary):
        torch.cuda.synchronize(device)
        before = {"allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device))}
        target = self.last_identity_idle_release
        if boundary == "entry":
            target["entry"] = {}
            target = target["entry"]
        target.update(before=before, scope="current_process_unoccupied_allocator_blocks_only")
        self.resource_check()
        torch.cuda.empty_cache()
        target["after"] = {"allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device))}
        self.resource_check()
