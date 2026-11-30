from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F

from src.stage1.geometry import SpatialGeometry


ALIGN_CORNERS = False
PADDING_MODE = "zeros"


def _check_geometry(geometry: SpatialGeometry) -> None:
    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")


def residual_displacement_indices_xyz(displacement_xyz_mm: torch.Tensor, geometry: SpatialGeometry,
                                      *, flat_start: int = 0,
                                      source_geometry: SpatialGeometry | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return residual sampling indices and strict center validity without a world round trip.

    The input is N,...,3 on a contiguous flat range of the target geometry.
    Bounds compare physical displacement in index units with the remaining
    distance to each face BEFORE adding the base index. Thus even a tiny true
    outward displacement is rejected when FP32 addition would round it away.
    No epsilon, clipping, dtype promotion or modification of physical phi is used.
    """
    _check_geometry(geometry)
    if displacement_xyz_mm.ndim < 3 or displacement_xyz_mm.shape[0] < 1 or displacement_xyz_mm.shape[-1] != 3:
        raise ValueError("displacement must have shape N,...,3")
    if not displacement_xyz_mm.is_floating_point():
        raise TypeError("displacement must use a floating dtype")
    count = displacement_xyz_mm[0].numel() // 3
    z_size, y_size, x_size = geometry.shape_zyx
    if type(flat_start) is not int or flat_start < 0 or flat_start + count > z_size*y_size*x_size:
        raise ValueError("displacement flat range is outside the geometry")
    flat = torch.arange(flat_start, flat_start + count, dtype=torch.int64, device=displacement_xyz_mm.device)
    z = torch.div(flat, y_size*x_size, rounding_mode="floor")
    remainder = flat - z*(y_size*x_size)
    y = torch.div(remainder, x_size, rounding_mode="floor")
    x = remainder - y*x_size
    base = torch.stack((x, y, z), dim=-1).to(displacement_xyz_mm.dtype)
    base = base.reshape(1, *displacement_xyz_mm.shape[1:])
    finite = torch.isfinite(displacement_xyz_mm).all(dim=-1)
    safe = torch.where(finite.unsqueeze(-1), displacement_xyz_mm,
                       torch.zeros_like(displacement_xyz_mm).detach())
    source_geometry = geometry if source_geometry is None else source_geometry
    _check_geometry(source_geometry)
    direction = torch.tensor(source_geometry.direction_xyz, dtype=safe.dtype, device=safe.device)
    spacing = torch.as_tensor(source_geometry.spacing_xyz_mm, dtype=safe.dtype, device=safe.device)
    same_grid = (source_geometry.shape_zyx == geometry.shape_zyx
                 and source_geometry.spacing_xyz_mm == geometry.spacing_xyz_mm
                 and source_geometry.origin_xyz_mm == geometry.origin_xyz_mm
                 and bool((source_geometry.direction_xyz == geometry.direction_xyz).all()))
    if not same_grid:
        # Convert relative geometry metadata, avoiding subtraction of separately
        # quantized large world origins. Tensor arithmetic remains in u.dtype.
        target_direction = torch.tensor(geometry.direction_xyz, dtype=safe.dtype, device=safe.device)
        target_spacing = torch.as_tensor(geometry.spacing_xyz_mm, dtype=safe.dtype, device=safe.device)
        origin_difference = torch.as_tensor(tuple(a-b for a,b in zip(
            geometry.origin_xyz_mm, source_geometry.origin_xyz_mm)), dtype=safe.dtype, device=safe.device)
        base = (torch.matmul(torch.matmul(base*target_spacing, target_direction.T)
                             + origin_difference, direction) / spacing)
    delta = torch.matmul(safe, direction) / spacing
    source_z, source_y, source_x = source_geometry.shape_zyx
    limits = torch.as_tensor((source_x-1, source_y-1, source_z-1), dtype=safe.dtype, device=safe.device)
    valid = finite & torch.isfinite(delta).all(dim=-1)
    valid = valid & ((delta >= -base) & (delta <= limits-base)).all(dim=-1)
    return base + delta, valid


def physical_xyz_to_continuous_index_xyz(points_xyz_mm: torch.Tensor, geometry: SpatialGeometry) -> torch.Tensor:
    """Convert physical LPS xyz points to continuous voxel-center xyz indices."""
    _check_geometry(geometry)
    if points_xyz_mm.shape[-1] != 3:
        raise ValueError("points_xyz_mm must have final dimension 3")
    origin = torch.as_tensor(geometry.origin_xyz_mm, dtype=points_xyz_mm.dtype, device=points_xyz_mm.device)
    spacing = torch.as_tensor(geometry.spacing_xyz_mm, dtype=points_xyz_mm.dtype, device=points_xyz_mm.device)
    direction = torch.tensor(geometry.direction_xyz, dtype=points_xyz_mm.dtype, device=points_xyz_mm.device)
    return torch.matmul(points_xyz_mm - origin, direction) / spacing


def continuous_index_xyz_to_normalized_grid_xyz(indices_xyz: torch.Tensor, shape_zyx: tuple[int, int, int]) -> torch.Tensor:
    """Convert xyz continuous voxel-center indices to grid_sample coordinates."""
    if indices_xyz.shape[-1] != 3:
        raise ValueError("indices_xyz must have final dimension 3")
    sizes_xyz = torch.as_tensor((shape_zyx[2], shape_zyx[1], shape_zyx[0]), dtype=indices_xyz.dtype, device=indices_xyz.device)
    return 2.0 * (indices_xyz + 0.5) / sizes_xyz - 1.0


def _identity_pull_planes(geometry, *, dtype, device):
    """Yield the original physical-coordinate expression one z plane at a time."""
    _check_geometry(geometry)
    z, y, x = [torch.arange(n, dtype=dtype, device=device) for n in geometry.shape_zyx]
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    direction = torch.tensor(geometry.direction_xyz, dtype=dtype, device=device)
    origin = torch.as_tensor(geometry.origin_xyz_mm, dtype=dtype, device=device)
    for index, zz in enumerate(z):
        local = torch.stack((xx * geometry.spacing_xyz_mm[0],
            yy * geometry.spacing_xyz_mm[1],
            zz.expand_as(xx) * geometry.spacing_xyz_mm[2]), dim=-1)
        plane = torch.matmul(local, direction.T)
        del local
        plane.add_(origin)
        yield index, plane


def identity_pull_grid(geometry: SpatialGeometry, *, batch_size: int = 1, dtype: torch.dtype = torch.float32, device: torch.device | str | None = None) -> torch.Tensor:
    """Return absolute physical xyz coordinates at every z,y,x voxel center."""
    _check_geometry(geometry)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    physical = torch.empty((*geometry.shape_zyx, 3), dtype=dtype, device=device)
    for index, plane in _identity_pull_planes(geometry, dtype=dtype, device=device):
        physical[index].copy_(plane)
    return physical.unsqueeze(0).expand(batch_size, -1, -1, -1, -1)


def _interpolation_support(indices_xyz: torch.Tensor, validity: torch.Tensor | None, shape_zyx: tuple[int, int, int], mode: str) -> torch.Tensor:
    """Return conservative support for a source validity field."""
    limits = torch.as_tensor((shape_zyx[2] - 1, shape_zyx[1] - 1, shape_zyx[0] - 1), dtype=indices_xyz.dtype, device=indices_xyz.device)
    inside = ((indices_xyz >= 0.0) & (indices_xyz <= limits)).all(dim=-1)
    if validity is None:
        return inside
    if validity.shape != (indices_xyz.shape[0], *shape_zyx):
        raise ValueError("validity must match source grid shape N,Z,Y,X")
    if mode == "nearest":
        nearest = torch.floor(indices_xyz + 0.5).to(torch.long)
        nearest = torch.clamp(nearest, min=0)
        nearest[..., 0].clamp_(max=shape_zyx[2] - 1)
        nearest[..., 1].clamp_(max=shape_zyx[1] - 1)
        nearest[..., 2].clamp_(max=shape_zyx[0] - 1)
        gathered = validity[torch.arange(validity.shape[0], device=validity.device)[:, None, None, None], nearest[..., 2], nearest[..., 1], nearest[..., 0]]
        return inside & (gathered > 0)
    lower = torch.floor(indices_xyz).to(torch.long)
    upper = lower + 1
    weights = indices_xyz - lower.to(indices_xyz.dtype)
    lower[..., 0].clamp_(0, shape_zyx[2] - 1); upper[..., 0].clamp_(0, shape_zyx[2] - 1)
    lower[..., 1].clamp_(0, shape_zyx[1] - 1); upper[..., 1].clamp_(0, shape_zyx[1] - 1)
    lower[..., 2].clamp_(0, shape_zyx[0] - 1); upper[..., 2].clamp_(0, shape_zyx[0] - 1)
    support = torch.ones_like(inside)
    batch = torch.arange(validity.shape[0], device=validity.device)[:, None, None, None]
    for bx in (0, 1):
        for by in (0, 1):
            for bz in (0, 1):
                weight = ((1.0 - weights[..., 0]) if bx == 0 else weights[..., 0]) * ((1.0 - weights[..., 1]) if by == 0 else weights[..., 1]) * ((1.0 - weights[..., 2]) if bz == 0 else weights[..., 2])
                node = validity[batch, (lower[..., 2] if bz == 0 else upper[..., 2]), (lower[..., 1] if by == 0 else upper[..., 1]), (lower[..., 0] if bx == 0 else upper[..., 0])] > 0
                support = support & ((weight <= 0) | node)
    return inside & support


def _warp_pull_from_indices(source, indices, finite, source_geometry, *, mode, validity, return_validity):
    """Internal common sampler; indices come only from the coordinate producers."""
    limits = torch.as_tensor((source_geometry.shape_zyx[2] - 1, source_geometry.shape_zyx[1] - 1, source_geometry.shape_zyx[0] - 1), dtype=indices.dtype, device=indices.device)
    inside = ((indices >= 0) & (indices <= limits)).all(dim=-1)
    if validity is not None and validity.shape != (indices.shape[0], *source_geometry.shape_zyx):
        raise ValueError("validity must match source grid shape N,Z,Y,X")
    if validity is None or bool(torch.all(validity).item()):
        support = finite & inside
    else:
        support = finite & _interpolation_support(indices, validity, source_geometry.shape_zyx, mode)
    normalized = continuous_index_xyz_to_normalized_grid_xyz(indices, source_geometry.shape_zyx)
    all_support = bool(torch.all(support).item())
    if all_support:
        normalized_safe = normalized
    else:
        # Keep gradients only on supported samples without indexed assignment;
        # the latter produces shape-invalid IndexPutBackward graphs when a
        # chunked source slab has a different z-depth than the output chunk.
        normalized_safe = torch.where(
            support.unsqueeze(-1), normalized, normalized.detach()
        )
    sample_mode = "bilinear" if mode == "linear" else mode
    safe_source = source
    if validity is not None and not bool(torch.all(validity).item()):
        safe_source = source.masked_fill(~validity.unsqueeze(1), 0.0)
    output = F.grid_sample(safe_source, normalized_safe, mode=sample_mode, padding_mode=PADDING_MODE, align_corners=ALIGN_CORNERS)
    output = output.masked_fill(~support.unsqueeze(1), 0.0)
    return (output, support) if return_validity else output


def warp_pull(
    source: torch.Tensor,
    phi_xyz_mm: torch.Tensor,
    source_geometry: SpatialGeometry,
    *,
    mode: Literal["linear", "nearest"] = "linear",
    validity: torch.Tensor | None = None,
    return_validity: bool = False,
):
    """Sample a source tensor using an absolute physical pull mapping."""
    _check_geometry(source_geometry)
    if source.ndim != 5 or phi_xyz_mm.ndim != 5 or phi_xyz_mm.shape[-1] != 3:
        raise ValueError("source must be N,C,Z,Y,X and phi_xyz_mm must be N,Zo,Yo,Xo,3")
    if source.shape[0] != phi_xyz_mm.shape[0]:
        raise ValueError("source and phi batch sizes must match")
    if mode not in {"linear", "nearest"}:
        raise ValueError("mode must be linear or nearest")
    finite = torch.isfinite(phi_xyz_mm).all(dim=-1)
    safe_phi = torch.where(finite.unsqueeze(-1), phi_xyz_mm, torch.zeros_like(phi_xyz_mm).detach())
    indices = physical_xyz_to_continuous_index_xyz(safe_phi, source_geometry)
    return _warp_pull_from_indices(source, indices, finite, source_geometry,
        mode=mode, validity=validity, return_validity=return_validity)


def warp_displacement(source: torch.Tensor, displacement_xyz_mm: torch.Tensor,
                      target_geometry: SpatialGeometry, *, source_geometry: SpatialGeometry | None = None,
                      flat_start: int = 0, mode: Literal["linear", "nearest"] = "linear",
                      validity: torch.Tensor | None = None, return_validity: bool = False):
    """Sample using authenticated geometries and physical u, never caller-supplied indices.

    Source and target may differ. flat_start identifies a contiguous output slab
    in the full target grid; it changes no source origin or physical convention.
    """
    source_geometry = target_geometry if source_geometry is None else source_geometry
    _check_geometry(source_geometry)
    if (source.ndim != 5 or displacement_xyz_mm.ndim != 5 or displacement_xyz_mm.shape[1] != 3
            or source.shape[0] != displacement_xyz_mm.shape[0]
            or tuple(source.shape[-3:]) != source_geometry.shape_zyx):
        raise ValueError("residual source/displacement must match their batch and source geometry")
    if mode not in {"linear", "nearest"}:
        raise ValueError("mode must be linear or nearest")
    indices, finite = residual_displacement_indices_xyz(displacement_xyz_mm.movedim(1, -1),
        target_geometry, flat_start=flat_start, source_geometry=source_geometry)
    return _warp_pull_from_indices(source, indices, finite, source_geometry,
        mode=mode, validity=validity, return_validity=return_validity)
