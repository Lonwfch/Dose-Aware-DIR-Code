from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch.utils.checkpoint import checkpoint
from src.stage2.lazy_context import Stage2FieldRequirements
from src.stage2.jacobian import _axis_derivative
from .objective import LossResult

class SVFSmoothnessLoss(torch.nn.Module):
    def __init__(self, geometry): super().__init__(); self.geometry = geometry
    def bind_stage2_geometry(self, geometry):
        self.geometry = geometry
    def stage2_requirements(self):
        return Stage2FieldRequirements(needs_transform=False)

    def stage2_inputs(self, provider):
        return {"v_delta": provider.velocity}
    def forward(self, v_delta):
        if v_delta.ndim != 5 or v_delta.shape[1] != 3 or tuple(v_delta.shape[2:]) != self.geometry.shape_zyx: raise ValueError("v_delta must have shape N,3,Z,Y,X")
        field = v_delta.permute(0, 2, 3, 4, 1)
        # Direction is orthonormal, so its right multiplication preserves the
        # Frobenius norm. Checkpoint each axis/component scalar on a view so
        # derivative/square scratch has one component, not a full xyz field.
        # Stencils and normalization are unchanged; reduction order may differ.
        total = v_delta.sum() * 0.0
        for axis, spacing in ((3, self.geometry.spacing_xyz_mm[0]), (2, self.geometry.spacing_xyz_mm[1]), (1, self.geometry.spacing_xyz_mm[2])):
            def axis_energy(value, _axis=axis, _spacing=float(spacing)):
                derivative, _valid = _axis_derivative(value, _axis, 1.0)
                return derivative.square().sum() / (_spacing * _spacing)
            for component in range(field.shape[-1]):
                component_field = field[..., component:component + 1]
                if component_field.requires_grad:
                    total = total + checkpoint(axis_energy, component_field, use_reentrant=False)
                else:
                    total = total + axis_energy(component_field)
        denominator = v_delta.shape[0] * self.geometry.shape_zyx[0] * self.geometry.shape_zyx[1] * self.geometry.shape_zyx[2]
        return LossResult(total / denominator, {"units": "dimensionless"})

@dataclass(frozen=True)
class JacobianLossConfig:
    jacobian_floor: float
    jacobian_loss_epsilon: float
    def __post_init__(self):
        if not math.isfinite(float(self.jacobian_floor)) or not 0 < self.jacobian_floor <= 1: raise ValueError("jacobian_floor must be in (0,1]")
        if not math.isfinite(float(self.jacobian_loss_epsilon)) or self.jacobian_loss_epsilon <= 0: raise ValueError("jacobian_loss_epsilon must be positive")

# Reporting-only workspace is bounded independently of the native field size.
_JACOBIAN_DIAGNOSTIC_BLOCK_VOXELS = 262144


def _jacobian_diagnostic_blocks(values, valid):
    if values.numel() <= _JACOBIAN_DIAGNOSTIC_BLOCK_VOXELS:
        yield values, valid
        return
    # Narrowed views also cover noncontiguous inputs without a full flatten copy.
    axis = next(index for index, size in enumerate(values.shape) if size > 1)
    plane = values.numel() // values.shape[axis]
    width = max(1, _JACOBIAN_DIAGNOSTIC_BLOCK_VOXELS // plane)
    for start in range(0, values.shape[axis], width):
        count = min(width, values.shape[axis] - start)
        yield from _jacobian_diagnostic_blocks(
            values.narrow(axis, start, count), valid.narrow(axis, start, count))


def _jacobian_diagnostics(detJ_pull, valid):
    # Detach only reporting reductions; the loss and weighted C_J graph stay intact.
    valid_count = fold_count = 0
    minimum = math.inf
    for values, support in _jacobian_diagnostic_blocks(detJ_pull.detach(), valid.detach()):
        count = int(torch.count_nonzero(support).item())
        if not count:
            continue
        valid_count += count
        minimum = min(minimum, float(torch.where(support, values, math.inf).min().item()))
        fold_count += int(torch.count_nonzero((values <= 0) & support).item())
    # Integer counts give the original binary64 fractions without field-sized F64 casts.
    return {"valid_fraction": valid_count / valid.numel(),
            "minimum_determinant": minimum, "fold_count": fold_count,
            "fold_fraction": fold_count / valid_count}

class JacobianLoss(torch.nn.Module):
    def __init__(self, config): super().__init__(); self.config = config
    def stage2_requirements(self):
        return Stage2FieldRequirements(needs_jacobian=True)

    def stage2_inputs(self, provider):
        det, validity = provider.jacobian()
        return {"detJ_pull": torch.where(validity, det, torch.ones_like(det)), "C_J": validity}
    def forward(self, detJ_pull, C_J):
        if detJ_pull.shape != C_J.shape: raise ValueError("detJ_pull and C_J must have matching shapes")
        valid = C_J.to(torch.bool) & torch.isfinite(detJ_pull)
        if not bool(valid.any()): raise ValueError("C_J has no valid Jacobian support")
        c = C_J.to(detJ_pull.dtype); safe_det = detJ_pull.masked_fill(~valid, self.config.jacobian_floor); hinge = torch.relu(self.config.jacobian_floor - safe_det).square(); loss = (hinge * c).sum() / (c.sum() + self.config.jacobian_loss_epsilon)
        diagnostics = _jacobian_diagnostics(detJ_pull, valid)
        return LossResult(loss, diagnostics)
