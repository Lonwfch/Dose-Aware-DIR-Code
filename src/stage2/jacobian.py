from __future__ import annotations

import torch

from src.stage1.geometry import SpatialGeometry
from .transform import identity_pull_grid

JACOBIAN_QUANTILE_SAMPLE_LIMIT = 1_000_000


def bounded_sample_stride(
    population_count: int,
    sample_cap: int = JACOBIAN_QUANTILE_SAMPLE_LIMIT,
) -> int:
    """Return a stride whose slice contains at most ``sample_cap`` values."""

    population_count = int(population_count)
    sample_cap = int(sample_cap)
    if population_count < 0:
        raise ValueError("population_count must be non-negative")
    if sample_cap <= 0:
        raise ValueError("sample_cap must be positive")
    if population_count == 0:
        return 1
    return max(1, (population_count + sample_cap - 1) // sample_cap)


def _axis_derivative(field: torch.Tensor, axis: int, spacing: float) -> tuple[torch.Tensor, torch.Tensor]:
    """First/central finite difference along zyx axis with stencil validity."""
    n = field.shape[axis]
    if n < 2:
        return torch.zeros_like(field), torch.zeros(field.shape[:-1], dtype=torch.bool, device=field.device)
    derivative = torch.empty_like(field)
    valid = torch.ones(field.shape[:-1], dtype=torch.bool, device=field.device)
    sl0 = [slice(None)] * field.ndim; sl1 = [slice(None)] * field.ndim
    sl0[axis] = 0; sl1[axis] = 1
    derivative[tuple(sl0)] = (field[tuple(sl1)] - field[tuple(sl0)]) / spacing
    sl0[axis] = -1; sl1[axis] = -2
    derivative[tuple(sl0)] = (field[tuple(sl0)] - field[tuple(sl1)]) / spacing
    if n > 2:
        mid = [slice(None)] * field.ndim; prev = [slice(None)] * field.ndim; nxt = [slice(None)] * field.ndim
        mid[axis] = slice(1, -1); prev[axis] = slice(0, -2); nxt[axis] = slice(2, None)
        derivative[tuple(mid)] = (field[tuple(nxt)] - field[tuple(prev)]) / (2.0 * spacing)
    return derivative, valid


def physical_pull_jacobian(phi_xyz_mm: torch.Tensor, geometry: SpatialGeometry, *, validity: torch.Tensor | None = None, return_full: bool = False):
    """Compute physical pull Jacobian, determinant, and conservative stencil validity."""
    if phi_xyz_mm.ndim != 5 or phi_xyz_mm.shape[-1] != 3 or tuple(phi_xyz_mm.shape[1:4]) != geometry.shape_zyx:
        raise ValueError("phi_xyz_mm must have shape N,Z,Y,X,3 matching geometry")
    finite = torch.isfinite(phi_xyz_mm).all(dim=-1)
    if validity is None:
        base_valid = finite
    else:
        if validity.shape != finite.shape:
            raise ValueError("validity shape mismatch")
        base_valid = finite & (validity > 0)
    derivatives = []
    stencil = base_valid.clone()
    for array_axis, physical_axis, spacing in ((1, 2, geometry.spacing_xyz_mm[2]), (2, 1, geometry.spacing_xyz_mm[1]), (3, 0, geometry.spacing_xyz_mm[0])):
        d, derivative_valid = _axis_derivative(phi_xyz_mm, array_axis, 1.0)
        derivatives.append(d)
        stencil &= derivative_valid
        n = phi_xyz_mm.shape[array_axis]
        if n >= 2:
            center = [slice(None)] * 4; center[array_axis] = 0
            neighbor = [slice(None)] * 4; neighbor[array_axis] = 1
            stencil[tuple(center)] &= base_valid[tuple(center)] & base_valid[tuple(neighbor)]
            center[array_axis] = -1; neighbor[array_axis] = -2
            stencil[tuple(center)] &= base_valid[tuple(center)] & base_valid[tuple(neighbor)]
        if n > 2:
            center[array_axis] = slice(1, -1); left = [slice(None)] * 4; right = [slice(None)] * 4
            left[array_axis] = slice(0, -2); right[array_axis] = slice(2, None)
            stencil[tuple(center)] &= base_valid[tuple(center)] & base_valid[tuple(left)] & base_valid[tuple(right)]
    R = torch.tensor(geometry.direction_xyz, dtype=phi_xyz_mm.dtype, device=phi_xyz_mm.device)
    inv_spacing = torch.diag(1.0 / torch.as_tensor(geometry.spacing_xyz_mm, dtype=phi_xyz_mm.dtype, device=phi_xyz_mm.device))
    # Derivatives are z,y,x.  The default path computes the determinant from
    # three physical Jacobian columns directly, avoiding a full (...,3,3)
    # allocation at full resolution.  return_full retains the diagnostic matrix.
    R = torch.tensor(geometry.direction_xyz, dtype=phi_xyz_mm.dtype, device=phi_xyz_mm.device)
    inv_spacing = torch.diag(1.0 / torch.as_tensor(geometry.spacing_xyz_mm, dtype=phi_xyz_mm.dtype, device=phi_xyz_mm.device))
    # Invalid support may contain NaN/Inf coordinates.  Sanitize those
    # derivative entries before determinant arithmetic so masking the final
    # determinant preserves finite gradients on valid support.
    safe_stencil = stencil.unsqueeze(-1)
    if not bool(stencil.all().item()) or any(not bool(torch.isfinite(d).all().item()) for d in derivatives):
        derivatives = [torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0) for d in derivatives]
        derivatives = [torch.where(safe_stencil, d, torch.zeros_like(d)) for d in derivatives]
    d_x, d_y, d_z = derivatives[2], derivatives[1], derivatives[0]
    basis = inv_spacing @ R.T
    if return_full:
        d_xyz = torch.stack((d_x, d_y, d_z), dim=-1)
        grad = torch.matmul(torch.matmul(d_xyz, inv_spacing), R.T)
        eye = torch.eye(3, dtype=phi_xyz_mm.dtype, device=phi_xyz_mm.device)
        full = grad
        safe_full = torch.where(stencil.unsqueeze(-1).unsqueeze(-1), full, eye)
        det = torch.linalg.det(safe_full)
    else:
        def column(index: int) -> torch.Tensor:
            return d_x * basis[0, index] + d_y * basis[1, index] + d_z * basis[2, index]
        c0, c1, c2 = column(0), column(1), column(2)
        m0 = c1[..., 1] * c2[..., 2] - c1[..., 2] * c2[..., 1]
        m1 = c1[..., 0] * c2[..., 2] - c1[..., 2] * c2[..., 0]
        m2 = c1[..., 0] * c2[..., 1] - c1[..., 1] * c2[..., 0]
        det = c0[..., 0] * m0 - c0[..., 1] * m1 + c0[..., 2] * m2
        full = None
    invalid_det = torch.full_like(det, float("nan")).detach()
    det = torch.where(stencil, det, invalid_det)
    return (det, stencil, full) if return_full else (det, stencil)


def jacobian_metrics(det_j: torch.Tensor, validity: torch.Tensor) -> dict[str, float | int]:
    values = det_j[validity & torch.isfinite(det_j)]
    if values.numel() == 0:
        return {"valid_count": 0, "valid_fraction": 0.0, "fold_count": 0, "fold_fraction": 0.0}
    folds = values <= 0
    quantile_values = values[
        ::bounded_sample_stride(int(values.numel()), JACOBIAN_QUANTILE_SAMPLE_LIMIT)
    ]
    return {
        "valid_count": int(values.numel()),
        "valid_fraction": float(validity.float().mean().item()),
        "min": float(values.min().item()), "max": float(values.max().item()), "mean": float(values.mean().item()),
        "median": float(torch.quantile(quantile_values, .5).item()), "p01": float(torch.quantile(quantile_values, .01).item()), "p05": float(torch.quantile(quantile_values, .05).item()),
        "p95": float(torch.quantile(quantile_values, .95).item()), "p99": float(torch.quantile(quantile_values, .99).item()),
        "fold_count": int(folds.sum().item()), "fold_fraction": float(folds.float().mean().item()),
        "near_singular_count": int((values.abs() < 1e-6).sum().item()),
    }


RUN_FAILURE_FOLD_FRACTION = 1.0e-4


def folding_is_substantial(
    det_j: torch.Tensor,
    validity: torch.Tensor,
    *,
    limit: float = RUN_FAILURE_FOLD_FRACTION,
) -> bool:
    """Return whether folding is large enough to invalidate a finished run.

    Isolated non-positive voxels remain reportable through ``jacobian_metrics``.
    This is not ``fold_count > 0``.
    """

    metrics = jacobian_metrics(det_j, validity)
    if int(metrics["valid_count"]) <= 0:
        return False
    return float(metrics["fold_fraction"]) > float(limit)




