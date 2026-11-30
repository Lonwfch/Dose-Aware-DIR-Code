"""Exact slab evaluation for opt-in native candidate safety.

Every output voxel uses the complete previous SVF field as its sampling source.
Only independent destination slabs and Jacobian stencil halos are bounded.
The ordinary differentiable/full-grid path remains unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.confidence.memory_bounded import trim_own_working_set
from src.stage1.geometry import SpatialGeometry
from src.stage2.anatomy_fov import _compose_pull_clamped, pull_centers_in_fov
from src.stage2.composition import compose_pull
from src.stage2.jacobian import physical_pull_jacobian
from src.stage2.transform import physical_xyz_to_continuous_index_xyz


PARAMETERIZED_NATIVE_JACOBIAN_CHUNK_DEPTH = 4


@dataclass(frozen=True)
class NativeJacobianCounts:
    valid_count: int
    fold_count: int
    finite_on_valid: bool


def _check(velocity: torch.Tensor, geometry: SpatialGeometry, squaring_steps: int, chunk_depth: int) -> None:
    if velocity.ndim != 5 or velocity.shape[1] != 3 or tuple(velocity.shape[2:]) != geometry.shape_zyx:
        raise ValueError("velocity must be N,3,Z,Y,X on the native geometry")
    if type(squaring_steps) is not int or squaring_steps < 0:
        raise ValueError("squaring_steps must be a nonnegative integer")
    if type(chunk_depth) is not int or chunk_depth < 1:
        raise ValueError("chunk_depth must be positive")


def _slabs(z_size: int, depth: int):
    for start in range(0, z_size, depth):
        yield slice(start, min(z_size, start + depth))


def _identity_slab(geometry: SpatialGeometry, core: slice, *, dtype: torch.dtype, device: torch.device, batch: int) -> torch.Tensor:
    z_size, y_size, x_size = geometry.shape_zyx
    z = torch.arange(core.start, core.stop, dtype=dtype, device=device)
    y = torch.arange(y_size, dtype=dtype, device=device)
    x = torch.arange(x_size, dtype=dtype, device=device)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    local = torch.stack(
        (xx * geometry.spacing_xyz_mm[0],
         yy * geometry.spacing_xyz_mm[1],
         zz * geometry.spacing_xyz_mm[2]), dim=-1,
    )
    direction = torch.tensor(geometry.direction_xyz, dtype=dtype, device=device)
    origin = torch.as_tensor(geometry.origin_xyz_mm, dtype=dtype, device=device)
    physical = torch.matmul(local, direction.T) + origin
    return physical.unsqueeze(0).expand(batch, -1, -1, -1, -1)


def _initial_field(velocity: torch.Tensor, geometry: SpatialGeometry, squaring_steps: int, chunk_depth: int, *, invalid_to_nan: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch, _, z_size, y_size, x_size = velocity.shape
    phi = torch.empty((batch, z_size, y_size, x_size, 3), dtype=velocity.dtype, device=velocity.device)
    validity = torch.empty((batch, z_size, y_size, x_size), dtype=torch.bool, device=velocity.device) if invalid_to_nan else None
    for core in _slabs(z_size, chunk_depth):
        identity = _identity_slab(geometry, core, dtype=velocity.dtype, device=velocity.device, batch=batch)
        displacement = velocity[:, :, core].permute(0, 2, 3, 4, 1) / (2.0 ** squaring_steps)
        part = identity + displacement
        if invalid_to_nan:
            assert validity is not None
            finite = torch.isfinite(velocity[:, :, core]).all(dim=1) & torch.isfinite(part).all(dim=-1)
            safe_part = torch.where(torch.isfinite(part).all(dim=-1, keepdim=True), part, torch.zeros_like(part))
            indices = physical_xyz_to_continuous_index_xyz(safe_part, geometry)
            limits = torch.as_tensor((x_size - 1, y_size - 1, z_size - 1), dtype=indices.dtype, device=velocity.device)
            part_valid = finite & ((indices >= 0) & (indices <= limits)).all(dim=-1)
            validity[:, core] = part_valid
            part = torch.where(part_valid.unsqueeze(-1), part, torch.full_like(part, float("nan")))
        phi[:, core] = part
    return phi, validity


def exp_svf_chunked_cpu(velocity: torch.Tensor, geometry: SpatialGeometry, *, squaring_steps: int, chunk_depth: int, trim_after_step: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the complete native `exp_svf` pull and validity via exact output slabs."""
    _check(velocity, geometry, squaring_steps, chunk_depth)
    if type(trim_after_step) is not bool:
        raise TypeError("trim_after_step must be a bool")
    with torch.inference_mode():
        phi, valid = _initial_field(velocity, geometry, squaring_steps, chunk_depth, invalid_to_nan=True)
        assert valid is not None
        if trim_after_step and velocity.device.type == "cpu":
            trim_own_working_set()
        for _ in range(squaring_steps):
            next_phi = torch.empty_like(phi)
            next_valid = torch.empty_like(valid)
            for core in _slabs(geometry.shape_zyx[0], chunk_depth):
                part, part_valid = compose_pull(
                    phi, phi[:, core], geometry,
                    outer_validity=valid, inner_validity=valid[:, core],
                    return_validity=True,
                )
                next_phi[:, core] = part
                next_valid[:, core] = part_valid
            phi, valid = next_phi, next_valid
            if trim_after_step and velocity.device.type == "cpu":
                trim_own_working_set()
        return phi, valid


def jacobian_fold_counts_chunked(phi: torch.Tensor, validity: torch.Tensor, geometry: SpatialGeometry, *, chunk_depth: int) -> NativeJacobianCounts:
    """Count all native-grid stencil-valid determinants with a one-z halo."""
    if tuple(phi.shape[1:4]) != geometry.shape_zyx or phi.shape[-1] != 3:
        raise ValueError("phi must be a native-grid physical pull")
    if validity.shape != phi.shape[:-1] or type(chunk_depth) is not int or chunk_depth < 1:
        raise ValueError("validity or chunk_depth is invalid")
    z_size, y_size, x_size = geometry.shape_zyx
    valid_count = fold_count = 0
    finite_on_valid = True
    with torch.inference_mode():
        for core in _slabs(z_size, chunk_depth):
            lo, hi = max(0, core.start - 1), min(z_size, core.stop + 1)
            slab_geometry = SpatialGeometry(
                (hi - lo, y_size, x_size), geometry.spacing_xyz_mm,
                geometry.origin_xyz_mm, geometry.direction_xyz,
            )
            det, stencil = physical_pull_jacobian(
                phi[:, lo:hi], slab_geometry, validity=validity[:, lo:hi]
            )
            offset = slice(core.start - lo, core.stop - lo)
            det, stencil = det[:, offset], stencil[:, offset]
            valid_count += int(stencil.sum().item())
            finite_on_valid &= bool(torch.isfinite(det[stencil]).all().item())
            fold_count += int((det[stencil] <= 0).sum().item())
    return NativeJacobianCounts(valid_count, fold_count, finite_on_valid)


def physical_pull_jacobian_chunked(
    phi: torch.Tensor,
    geometry: SpatialGeometry,
    *,
    validity: torch.Tensor | None = None,
    chunk_depth: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return full native determinant and stencil maps using z slabs.

    Each output slab includes the one-z source halo required by the existing
    physical Jacobian stencil.  The returned maps cover the complete native
    grid and preserve the input device and dtype; only intermediate Jacobian
    work is bounded by ``chunk_depth + 2`` z planes.
    """
    if (
        phi.ndim != 5
        or tuple(phi.shape[1:4]) != geometry.shape_zyx
        or phi.shape[-1] != 3
    ):
        raise ValueError("phi must be N,Z,Y,X,3 on the native geometry")
    if validity is not None and validity.shape != phi.shape[:-1]:
        raise ValueError("validity shape mismatch")
    if type(chunk_depth) is not int or chunk_depth < 1:
        raise ValueError("chunk_depth must be positive")

    batch, z_size, y_size, x_size, _ = phi.shape
    determinant = torch.empty(
        (batch, z_size, y_size, x_size), dtype=phi.dtype, device=phi.device
    )
    stencil_validity = torch.empty(
        (batch, z_size, y_size, x_size), dtype=torch.bool, device=phi.device
    )
    with torch.inference_mode():
        for core in _slabs(z_size, chunk_depth):
            lo, hi = max(0, core.start - 1), min(z_size, core.stop + 1)
            slab_geometry = SpatialGeometry(
                (hi - lo, y_size, x_size),
                geometry.spacing_xyz_mm,
                geometry.origin_xyz_mm,
                geometry.direction_xyz,
            )
            slab_det, slab_stencil = physical_pull_jacobian(
                phi[:, lo:hi],
                slab_geometry,
                validity=None if validity is None else validity[:, lo:hi],
            )
            offset = slice(core.start - lo, core.stop - lo)
            determinant[:, core] = slab_det[:, offset]
            stencil_validity[:, core] = slab_stencil[:, offset]
            del slab_det, slab_stencil
    return determinant, stencil_validity


def residual_pull_centers_in_fov_chunked_cpu(velocity: torch.Tensor, geometry: SpatialGeometry, *, squaring_steps: int, chunk_depth: int) -> torch.Tensor:
    """Preserve the separate clamped anatomy-FOV composition in output slabs."""
    _check(velocity, geometry, squaring_steps, chunk_depth)
    if velocity.is_complex() or not bool(torch.isfinite(velocity).all()):
        raise FloatingPointError("residual velocity contains nonfinite or complex values")
    with torch.inference_mode():
        phi, _ = _initial_field(velocity, geometry, squaring_steps, chunk_depth, invalid_to_nan=False)
        for _ in range(squaring_steps):
            next_phi = torch.empty_like(phi)
            for core in _slabs(geometry.shape_zyx[0], chunk_depth):
                next_phi[:, core] = _compose_pull_clamped(phi, phi[:, core], geometry)
            phi = next_phi
        if not bool(torch.isfinite(phi).all()):
            raise FloatingPointError("residual pull coordinates contain nonfinite values")
        candidate = torch.empty(phi.shape[:-1], dtype=torch.bool, device=velocity.device)
        for core in _slabs(geometry.shape_zyx[0], chunk_depth):
            candidate[:, core] = pull_centers_in_fov(phi[:, core], geometry)
        return candidate


def identity_residual_validity_chunked(
    geometry: SpatialGeometry, *, chunk_depth: int,
    dtype: torch.dtype = torch.float32, device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Exact identity-grid FOV validity without a complete physical grid."""
    if type(chunk_depth) is not int or chunk_depth < 1:
        raise ValueError("chunk_depth must be positive")
    placement = torch.device(device)
    result = torch.empty((1, *geometry.shape_zyx), dtype=torch.bool, device=placement)
    with torch.inference_mode():
        for core in _slabs(geometry.shape_zyx[0], chunk_depth):
            identity = _identity_slab(
                geometry, core, dtype=dtype, device=placement, batch=1
            )
            result[:, core] = pull_centers_in_fov(identity, geometry)
    return result
