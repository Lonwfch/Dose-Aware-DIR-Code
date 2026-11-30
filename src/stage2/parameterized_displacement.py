"""Direct physical-LPS-mm displacement on a native-face trilinear lattice.

This is a separate representation from a stationary velocity field: coefficients
are displacements in millimetres and the residual pull map is exactly
``delta_phi(x) = x + u(x)``. No velocity exponentiation or squaring is performed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from src.stage1.geometry import SpatialGeometry
from src.stage2.composition import compose_pull
from src.stage2.transform import physical_xyz_to_continuous_index_xyz, residual_displacement_indices_xyz


BACKEND_ID = "parameterized_displacement"
BASIS_ID = "trilinear_displacement_lattice_v1"
FIELD_KIND = "displacement"
CONTROL_SPACING_MM = 16.0
MAX_SAMPLE_VOXELS = 262_144


@dataclass(frozen=True)
class ParameterizedDisplacementConfig:
    """Fixed arm definition; the control spacing is not a tunable override."""

    basis_id: str = BASIS_ID
    control_spacing_mm: float = CONTROL_SPACING_MM

    def __post_init__(self) -> None:
        if self.basis_id != BASIS_ID:
            raise ValueError(f"basis_id must be {BASIS_ID!r}")
        value = self.control_spacing_mm
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("control_spacing_mm must be a real number equal to 16 mm")
        if not math.isfinite(float(value)) or float(value) != CONTROL_SPACING_MM:
            raise ValueError("direct-displacement control_spacing_mm is fixed at 16 mm")
        object.__setattr__(self, "control_spacing_mm", CONTROL_SPACING_MM)


def native_face_control_geometry(
    native_geometry: SpatialGeometry,
    config: ParameterizedDisplacementConfig,
) -> SpatialGeometry:
    """Match the original 16-mm lattice endpoints on native image faces."""

    if not isinstance(native_geometry, SpatialGeometry):
        raise TypeError("native_geometry must be SpatialGeometry")
    if not isinstance(config, ParameterizedDisplacementConfig):
        raise TypeError("config must be ParameterizedDisplacementConfig")
    counts_xyz = tuple(reversed(native_geometry.shape_zyx))
    spacing = np.asarray(native_geometry.spacing_xyz_mm, dtype=np.float64)
    extents = np.asarray(counts_xyz, dtype=np.float64) * spacing
    control_counts_xyz = tuple(
        max(2, int(math.ceil(float(extent) / CONTROL_SPACING_MM)) + 1)
        for extent in extents
    )
    control_spacing = tuple(
        float(extent) / (count - 1)
        for extent, count in zip(extents, control_counts_xyz)
    )
    direction = np.asarray(native_geometry.direction_xyz, dtype=np.float64)
    face_origin = np.asarray(native_geometry.origin_xyz_mm, dtype=np.float64) - direction @ (spacing / 2.0)
    return SpatialGeometry(
        shape_zyx=tuple(reversed(control_counts_xyz)),
        spacing_xyz_mm=control_spacing,
        origin_xyz_mm=tuple(float(v) for v in face_origin),
        direction_xyz=direction,
    )


def _geometry_payload(geometry: SpatialGeometry) -> dict[str, object]:
    return {
        "shape_zyx": list(geometry.shape_zyx),
        "spacing_xyz_mm": list(geometry.spacing_xyz_mm),
        "origin_xyz_mm": list(geometry.origin_xyz_mm),
        "direction_xyz": geometry.direction_xyz.tolist(),
        "coordinate_system": geometry.coordinate_system,
    }


def _same_typed_tree(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return actual.keys() == expected.keys() and all(
            _same_typed_tree(actual[key], expected[key]) for key in expected
        )
    if type(expected) is list:
        return len(actual) == len(expected) and all(
            _same_typed_tree(left, right) for left, right in zip(actual, expected)
        )
    return actual == expected


def _positive_chunk(value: int, name: str) -> int:
    if type(value) is not int or value <= 0 or value > MAX_SAMPLE_VOXELS:
        raise ValueError(f"{name} must be an integer in [1, {MAX_SAMPLE_VOXELS}]")
    return value


def _mask_pull_centers(
    phi_xyz_mm: torch.Tensor,
    geometry: SpatialGeometry,
) -> tuple[torch.Tensor, torch.Tensor]:
    finite = torch.isfinite(phi_xyz_mm).all(dim=-1)
    safe_phi = torch.where(
        finite.unsqueeze(-1), phi_xyz_mm, torch.zeros_like(phi_xyz_mm).detach()
    )
    indices = physical_xyz_to_continuous_index_xyz(safe_phi, geometry)
    limits = torch.as_tensor(
        (geometry.shape_zyx[2] - 1, geometry.shape_zyx[1] - 1, geometry.shape_zyx[0] - 1),
        dtype=indices.dtype,
        device=indices.device,
    )
    valid = finite & torch.isfinite(indices).all(dim=-1) & ((indices >= 0) & (indices <= limits)).all(dim=-1)
    invalid = torch.full_like(phi_xyz_mm, float("nan")).detach()
    return torch.where(valid.unsqueeze(-1), phi_xyz_mm, invalid), valid


def _physical_points_for_range(
    geometry: SpatialGeometry,
    start: int,
    stop: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    z_size, y_size, x_size = geometry.shape_zyx
    total = z_size * y_size * x_size
    if start < 0 or stop < start or stop > total:
        raise ValueError("flat geometry range is invalid")
    flat = torch.arange(start, stop, dtype=torch.int64, device=device)
    plane = y_size * x_size
    z = torch.div(flat, plane, rounding_mode="floor")
    in_plane = flat - z * plane
    y = torch.div(in_plane, x_size, rounding_mode="floor")
    x = in_plane - y * x_size
    spacing = torch.as_tensor(geometry.spacing_xyz_mm, dtype=dtype, device=device)
    local = torch.stack(
        (x.to(dtype) * spacing[0], y.to(dtype) * spacing[1], z.to(dtype) * spacing[2]),
        dim=-1,
    )
    direction = torch.as_tensor(
        np.array(geometry.direction_xyz, copy=True), dtype=dtype, device=device
    )
    origin = torch.as_tensor(geometry.origin_xyz_mm, dtype=dtype, device=device)
    return local @ direction.T + origin


def _displacement_range_to_pull(raw: torch.Tensor, geometry: SpatialGeometry, start: int):
    count = raw.shape[1]
    identity = _physical_points_for_range(geometry, start, start + count,
                                         dtype=raw.dtype, device=raw.device)
    _, valid = residual_displacement_indices_xyz(raw, geometry, flat_start=start)
    phi = identity.unsqueeze(0) + raw
    valid = valid & torch.isfinite(phi).all(dim=-1)
    return torch.where(valid.unsqueeze(-1), phi, torch.full_like(phi, float("nan")).detach()), valid


def _displacement_to_pull_forward(
    displacement_xyz_mm: torch.Tensor,
    geometry: SpatialGeometry,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``delta_phi = identity + u`` and legacy S=0 center-FOV validity.

    This accepts a detached dense leaf as well as a differentiable field. It
    intentionally performs no integration and keeps Torch's analytic VJP.
    """

    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")
    if not isinstance(displacement_xyz_mm, torch.Tensor):
        raise TypeError("displacement_xyz_mm must be a torch.Tensor")
    if displacement_xyz_mm.ndim != 5 or displacement_xyz_mm.shape[1] != 3:
        raise ValueError("displacement must have shape N,3,Z,Y,X")
    if tuple(displacement_xyz_mm.shape[2:]) != geometry.shape_zyx:
        raise ValueError("displacement spatial shape must match geometry.shape_zyx")
    if displacement_xyz_mm.shape[0] <= 0 or displacement_xyz_mm.is_complex():
        raise ValueError("displacement must have a positive batch and real values")
    if not displacement_xyz_mm.is_floating_point():
        raise TypeError("displacement must use a floating dtype")
    batch = displacement_xyz_mm.shape[0]
    z_size, y_size, x_size = geometry.shape_zyx
    plane = y_size * x_size
    slab_depth = max(1, MAX_SAMPLE_VOXELS // max(1, plane))
    # Each completed chunk is copied into its sole final output, rather than
    # retaining a full volume of chunks alongside torch.cat's second volume.
    phi = displacement_xyz_mm.new_empty((batch, z_size, y_size, x_size, 3))
    validity = torch.empty((batch, z_size, y_size, x_size), dtype=torch.bool,
                           device=displacement_xyz_mm.device)
    flat_phi = phi.reshape(batch, -1, 3)
    flat_validity = validity.reshape(batch, -1)
    for start_z in range(0, z_size, slab_depth):
        stop_z = min(z_size, start_z + slab_depth)
        slab_start = start_z * plane
        slab_stop = stop_z * plane
        for start in range(slab_start, slab_stop, MAX_SAMPLE_VOXELS):
            stop = min(slab_stop, start + MAX_SAMPLE_VOXELS)
            # A view/slice has no full-volume int64 advanced-index tape.
            raw = displacement_xyz_mm.reshape(batch, 3, -1)[:, :, start:stop].permute(0, 2, 1)
            chunk_phi, chunk_validity = _displacement_range_to_pull(raw, geometry, start)
            flat_phi[:, start:stop].copy_(chunk_phi)
            flat_validity[:, start:stop].copy_(chunk_validity)
            del chunk_phi, chunk_validity
    return phi, validity


class _DisplacementPullAdjoint(torch.autograd.Function):
    """First-order pull-map VJP with one contiguous channel-first adjoint."""

    @staticmethod
    def forward(ctx, displacement_xyz_mm, geometry):
        phi, validity = _displacement_to_pull_forward(displacement_xyz_mm, geometry)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(validity)
        ctx.mark_non_differentiable(validity)
        return phi, validity

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_phi, _grad_validity):
        if grad_phi is None:
            return None, None
        validity, = ctx.saved_tensors
        # Channel movement is a view. Write directly into the sole contiguous
        # N,3,Z,Y,X buffer; where(...).contiguous() could allocate two buffers.
        gradient = grad_phi.new_empty((grad_phi.shape[0], 3, *grad_phi.shape[1:-1]))
        torch.where(validity.unsqueeze(1), grad_phi.movedim(-1, 1), grad_phi.new_zeros(()), out=gradient)
        return gradient, None


def displacement_to_pull(
    displacement_xyz_mm: torch.Tensor,
    geometry: SpatialGeometry,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the unchanged pull map with a validity-masked first-order VJP.

    Forward arithmetic and S=0 center-FOV validity are the original chunked
    implementation. Its analytic derivative is identity at original valid
    points and zero otherwise; where suppresses invalid NaN cotangents.
    """
    return _DisplacementPullAdjoint.apply(displacement_xyz_mm, geometry)


def identity_pull_validity(geometry, *, dtype=torch.float32, device="cpu"):
    """Exact numeric identity-center availability, without a dense zero field."""
    count = math.prod(geometry.shape_zyx)
    chunks = []
    for start in range(0, count, MAX_SAMPLE_VOXELS):
        stop = min(count, start + MAX_SAMPLE_VOXELS)
        zero = torch.zeros((1, stop-start, 3), dtype=dtype, device=device)
        _, valid = residual_displacement_indices_xyz(zero, geometry, flat_start=start)
        points = _physical_points_for_range(geometry, start, stop, dtype=dtype, device=device)
        valid = valid & torch.isfinite(points).all(dim=-1).unsqueeze(0)
        chunks.append(valid)
    return torch.cat(chunks, dim=1).reshape(1, *geometry.shape_zyx)


def compose_phi_final(
    phi_rs_xyz_mm: torch.Tensor,
    delta_phi_xyz_mm: torch.Tensor,
    c2_geometry: SpatialGeometry,
    *,
    phi_rs_validity: torch.Tensor | None = None,
    delta_validity: torch.Tensor | None = None,
    return_validity: bool = False,
):
    """Compose the approved order ``phi_final(x) = phi_RS(delta_phi(x))``."""

    if not isinstance(c2_geometry, SpatialGeometry):
        raise TypeError("c2_geometry must be SpatialGeometry")
    return compose_pull(
        phi_rs_xyz_mm,
        delta_phi_xyz_mm,
        c2_geometry,
        outer_validity=phi_rs_validity,
        inner_validity=delta_validity,
        return_validity=return_validity,
    )


class ParameterizedDisplacementParameterization(nn.Module):
    """Zero-initialized trainable physical-mm LPS displacement coefficients."""

    backend_id = BACKEND_ID
    field_kind = FIELD_KIND

    def __init__(
        self,
        native_geometry: SpatialGeometry,
        target_geometry: SpatialGeometry,
        config: ParameterizedDisplacementConfig | None = None,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        coefficients: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(native_geometry, SpatialGeometry):
            raise TypeError("native_geometry must be SpatialGeometry")
        if not isinstance(target_geometry, SpatialGeometry):
            raise TypeError("target_geometry must be SpatialGeometry")
        if config is None:
            config = ParameterizedDisplacementConfig()
        if not isinstance(config, ParameterizedDisplacementConfig):
            raise TypeError("config must be ParameterizedDisplacementConfig")
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("displacement coefficients require float32 or float64")
        self.native_geometry = native_geometry
        self.geometry = target_geometry
        self.config = config
        self.control_geometry = native_face_control_geometry(native_geometry, config)
        shape = (1, 3, *self.control_geometry.shape_zyx)
        if coefficients is None:
            initial = torch.zeros(shape, dtype=dtype, device=device)
        else:
            if not isinstance(coefficients, torch.Tensor):
                raise TypeError("coefficients must be a torch.Tensor")
            initial = torch.as_tensor(coefficients, dtype=dtype, device=device)
            if tuple(initial.shape) != shape:
                raise ValueError(f"coefficients must have shape {shape}, got {tuple(initial.shape)}")
            if not bool(torch.isfinite(initial).all()):
                raise ValueError("displacement coefficients must be finite")
            initial = initial.detach().clone()
        self.coefficients = nn.Parameter(initial)

    def raw_displacement(self) -> nn.Parameter:
        """Return the trainable physical-mm LPS control vectors."""

        return self.coefficients

    def trainable_parameters(self) -> tuple[nn.Parameter, ...]:
        return (self.coefficients,)

    def _sampling_grid(self, points_xyz_mm: torch.Tensor) -> torch.Tensor:
        indices = physical_xyz_to_continuous_index_xyz(points_xyz_mm, self.control_geometry)
        sizes = torch.as_tensor(
            tuple(reversed(self.control_geometry.shape_zyx)),
            dtype=indices.dtype,
            device=indices.device,
        )
        grid = 2.0 * indices / (sizes - 1.0) - 1.0
        return grid.reshape(1, 1, 1, -1, 3)

    def _sample_points_impl(
        self,
        coefficients: torch.Tensor,
        points_xyz_mm: torch.Tensor,
    ) -> torch.Tensor:
        grid = self._sampling_grid(points_xyz_mm)
        sampled = F.grid_sample(
            coefficients,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled[0, :, 0, 0, :].transpose(0, 1)

    def sample_points(
        self,
        points_xyz_mm: torch.Tensor,
        *,
        chunk_points: int = MAX_SAMPLE_VOXELS,
    ) -> torch.Tensor:
        """Trilinearly sample displacement at arbitrary LPS-mm points.

        Output has the input shape and physical LPS xyz components on its last
        axis. Chunk checkpointing bounds temporary sampling grids and preserves
        autograd gradients with respect to both points and coefficients.
        """

        if not isinstance(points_xyz_mm, torch.Tensor):
            raise TypeError("points_xyz_mm must be a torch.Tensor")
        if points_xyz_mm.ndim < 1 or points_xyz_mm.shape[-1] != 3:
            raise ValueError("points_xyz_mm must have final dimension 3")
        if not points_xyz_mm.is_floating_point() or points_xyz_mm.is_complex():
            raise TypeError("points_xyz_mm must use a real floating dtype")
        if points_xyz_mm.device != self.coefficients.device or points_xyz_mm.dtype != self.coefficients.dtype:
            raise ValueError("points_xyz_mm must match coefficient device and dtype")
        if not bool(torch.isfinite(points_xyz_mm).all()):
            raise ValueError("points_xyz_mm must be finite")
        chunk_points = _positive_chunk(chunk_points, "chunk_points")
        original_shape = tuple(points_xyz_mm.shape)
        flat = points_xyz_mm.reshape(-1, 3)
        if flat.shape[0] == 0:
            return points_xyz_mm.new_empty(original_shape)
        chunks = []
        for start in range(0, flat.shape[0], chunk_points):
            points = flat[start : start + chunk_points]
            if torch.is_grad_enabled() and (self.coefficients.requires_grad or points.requires_grad):
                sampled = checkpoint(
                    lambda coefficients, query: self._sample_points_impl(coefficients, query),
                    self.coefficients,
                    points,
                    use_reentrant=False,
                )
            else:
                sampled = self._sample_points_impl(self.coefficients, points)
            chunks.append(sampled)
        return torch.cat(chunks, dim=0).reshape(original_shape)

    def _sample_geometry_range(
        self,
        coefficients: torch.Tensor,
        geometry: SpatialGeometry,
        start: int,
        stop: int,
        *,
        include_identity: bool,
    ) -> torch.Tensor:
        points = _physical_points_for_range(
            geometry,
            start,
            stop,
            dtype=coefficients.dtype,
            device=coefficients.device,
        )
        displacement = self._sample_points_impl(coefficients, points)
        return points + displacement if include_identity else displacement

    def _geometry_ranges(self, geometry: SpatialGeometry, slab_voxels: int):
        slab_voxels = _positive_chunk(slab_voxels, "slab_voxels")
        z, y, x = geometry.shape_zyx
        plane = y * x
        slab_depth = max(1, min(z, slab_voxels // max(1, plane)))
        for start_z in range(0, z, slab_depth):
            stop_z = min(z, start_z + slab_depth)
            slab_start = start_z * plane
            slab_stop = stop_z * plane
            for start in range(slab_start, slab_stop, slab_voxels):
                yield start, min(slab_stop, start + slab_voxels)

    def _evaluate_geometry(
        self,
        geometry: SpatialGeometry,
        *,
        slab_voxels: int,
        include_identity: bool,
    ) -> torch.Tensor:
        if not isinstance(geometry, SpatialGeometry):
            raise TypeError("geometry must be SpatialGeometry")
        track_gradient = torch.is_grad_enabled() and self.coefficients.requires_grad
        chunks = []
        z, y, x = geometry.shape_zyx
        if not track_gradient:
            result = self.coefficients.new_empty((1, z, y, x, 3))
            flat_result = result.reshape(-1, 3)
        for start, stop in self._geometry_ranges(geometry, slab_voxels):
            fn = lambda coefficients, lo=start, hi=stop: self._sample_geometry_range(
                coefficients, geometry, lo, hi, include_identity=include_identity
            )
            if track_gradient:
                values = checkpoint(fn, self.coefficients, use_reentrant=False)
            else:
                values = fn(self.coefficients)
            if track_gradient:
                chunks.append(values)
            else:
                flat_result[start:stop].copy_(values)
                del values
        return (torch.cat(chunks, dim=0).reshape(z, y, x, 3).unsqueeze(0)
                if track_gradient else result)

    def field_at_geometry(
        self,
        geometry: SpatialGeometry,
        *,
        slab_voxels: int = MAX_SAMPLE_VOXELS,
    ) -> torch.Tensor:
        """Return dense displacement as ``[1,3,Z,Y,X]`` in LPS millimetres."""

        field_xyz = self._evaluate_geometry(
            geometry, slab_voxels=slab_voxels, include_identity=False
        )
        return field_xyz.permute(0, 4, 1, 2, 3)

    def delta_phi_at_geometry(
        self,
        geometry: SpatialGeometry,
        *,
        slab_voxels: int = MAX_SAMPLE_VOXELS,
    ) -> torch.Tensor:
        """Return raw absolute pull map ``identity + u`` as ``[1,Z,Y,X,3]``."""

        return self._evaluate_geometry(
            geometry, slab_voxels=slab_voxels, include_identity=True
        )

    def residual_transform_at_geometry(
        self,
        geometry: SpatialGeometry,
        *,
        slab_voxels: int = MAX_SAMPLE_VOXELS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return direct map and legacy S=0 finite/center-FOV validity."""

        maps, flags = [], []
        for start, stop in self._geometry_ranges(geometry, slab_voxels):
            fn = lambda coefficients, lo=start, hi=stop: self._sample_geometry_range(
                coefficients, geometry, lo, hi, include_identity=False)
            raw = (checkpoint(fn, self.coefficients, use_reentrant=False)
                   if torch.is_grad_enabled() and self.coefficients.requires_grad else fn(self.coefficients))
            phi, valid = _displacement_range_to_pull(raw.unsqueeze(0), geometry, start)
            maps.append(phi)
            flags.append(valid)
        return (torch.cat(maps, dim=1).reshape(1, *geometry.shape_zyx, 3),
                torch.cat(flags, dim=1).reshape(1, *geometry.shape_zyx))

    def checkpoint_state(self) -> dict[str, object]:
        return {
            "backend": BACKEND_ID,
            "basis_id": self.config.basis_id,
            "control_spacing_mm": CONTROL_SPACING_MM,
            "field_kind": FIELD_KIND,
            "mapping": "delta_phi=identity+u",
            "representation": "direct_displacement",
            "units": "physical_mm",
            "component_order": "LPS_xyz",
            "native_geometry": _geometry_payload(self.native_geometry),
            "control_geometry": _geometry_payload(self.control_geometry),
            "coefficient_shape": list(self.coefficients.shape),
            "coefficients": self.coefficients.detach().cpu().clone(),
        }

    def identity(self) -> dict[str, object]:
        return {
            "backend": BACKEND_ID,
            "basis_id": self.config.basis_id,
            "control_spacing_mm": CONTROL_SPACING_MM,
            "field_kind": FIELD_KIND,
            "mapping": "delta_phi=identity+u",
            "representation": "direct_displacement",
            "units": "physical_mm",
            "component_order": "LPS_xyz",
            "native_geometry": _geometry_payload(self.native_geometry),
            "control_geometry": _geometry_payload(self.control_geometry),
            "coefficient_shape": list(self.coefficients.shape),
        }

    @classmethod
    def from_checkpoint_state(
        cls,
        native_geometry: SpatialGeometry,
        target_geometry: SpatialGeometry,
        state: Mapping[str, object],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "ParameterizedDisplacementParameterization":
        if type(state) is not dict:
            raise TypeError("checkpoint state must be a dict")
        expected_keys = {
            "backend", "basis_id", "control_spacing_mm", "field_kind", "mapping",
            "representation", "units", "component_order", "native_geometry",
            "control_geometry", "coefficient_shape", "coefficients",
        }
        if set(state) != expected_keys:
            raise ValueError("checkpoint keys do not match the displacement schema")
        if state.get("backend") != BACKEND_ID:
            raise ValueError("checkpoint backend is not parameterized displacement; velocity checkpoints are refused")
        if state.get("field_kind") != FIELD_KIND:
            raise ValueError("checkpoint field_kind must be displacement; velocity checkpoints are refused")
        if state.get("mapping") != "delta_phi=identity+u":
            raise ValueError("checkpoint mapping is not direct displacement")
        if state.get("representation") != "direct_displacement":
            raise ValueError("checkpoint representation is not direct displacement")
        if state.get("basis_id") != BASIS_ID:
            raise ValueError("checkpoint basis_id does not match direct displacement")
        if type(state.get("control_spacing_mm")) is not float or state.get("control_spacing_mm") != CONTROL_SPACING_MM:
            raise ValueError("checkpoint control spacing must be 16 mm")
        if state.get("units") != "physical_mm" or state.get("component_order") != "LPS_xyz":
            raise ValueError("checkpoint displacement units/component order do not match")
        config = ParameterizedDisplacementConfig()
        if not _same_typed_tree(state.get("native_geometry"), _geometry_payload(native_geometry)):
            raise ValueError("checkpoint native geometry does not match the requested native geometry")
        expected_geometry = _geometry_payload(native_face_control_geometry(native_geometry, config))
        if not _same_typed_tree(state.get("control_geometry"), expected_geometry):
            raise ValueError("checkpoint control geometry does not match native geometry")
        coefficients = state.get("coefficients")
        if not isinstance(coefficients, torch.Tensor):
            raise TypeError("checkpoint coefficients must be a torch.Tensor")
        expected_shape = (1, 3, *native_face_control_geometry(native_geometry, config).shape_zyx)
        coefficient_shape = state.get("coefficient_shape")
        if (
            type(coefficient_shape) is not list
            or any(type(value) is not int for value in coefficient_shape)
            or tuple(coefficient_shape) != expected_shape
            or tuple(coefficients.shape) != expected_shape
        ):
            raise ValueError("checkpoint coefficient shape does not match native geometry")
        return cls(
            native_geometry,
            target_geometry,
            config,
            device=device,
            dtype=dtype,
            coefficients=coefficients,
        )


__all__ = [
    "BACKEND_ID",
    "BASIS_ID",
    "CONTROL_SPACING_MM",
    "FIELD_KIND",
    "MAX_SAMPLE_VOXELS",
    "ParameterizedDisplacementConfig",
    "ParameterizedDisplacementParameterization",
    "compose_phi_final",
    "displacement_to_pull",
    "native_face_control_geometry",
]
