"""Generic lazy field contracts and transform context for Stage-2 loss components."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping

import torch
from torch.utils.checkpoint import checkpoint

from src.stage1.geometry import SpatialGeometry, same_grid
from src.stage2.pyramid import resample_scalar
from src.stage2.jacobian import physical_pull_jacobian
from src.stage2.svf import exp_svf
from src.stage2.transform import (
    identity_pull_grid,
    physical_xyz_to_continuous_index_xyz,
    warp_pull,
)
from src.stage2.chunking import plan_spatial_chunks


@dataclass(frozen=True)
class Stage2FieldRequirements:
    """Loss-declared data dependencies, independent of loss mathematics."""

    fixed_fields: frozenset[str] = frozenset()
    moving_fields: frozenset[str] = frozenset()
    native_fields: frozenset[str] = frozenset()
    mask_groups: frozenset[str] = frozenset()
    confidence_fields: frozenset[str] = frozenset()
    host_fixed_fields: frozenset[str] = frozenset()
    host_moving_fields: frozenset[str] = frozenset()
    host_native_fields: frozenset[str] = frozenset()
    host_mask_groups: frozenset[str] = frozenset()
    host_confidence_fields: frozenset[str] = frozenset()
    needs_transform: bool = True
    needs_jacobian: bool = False

    def merged(self, other: "Stage2FieldRequirements") -> "Stage2FieldRequirements":
        return Stage2FieldRequirements(
            fixed_fields=self.fixed_fields | other.fixed_fields,
            moving_fields=self.moving_fields | other.moving_fields,
            native_fields=self.native_fields | other.native_fields,
            mask_groups=self.mask_groups | other.mask_groups,
            host_fixed_fields=self.host_fixed_fields | other.host_fixed_fields,
            host_moving_fields=self.host_moving_fields | other.host_moving_fields,
            host_native_fields=self.host_native_fields | other.host_native_fields,
            host_mask_groups=self.host_mask_groups | other.host_mask_groups,
            host_confidence_fields=self.host_confidence_fields | other.host_confidence_fields,
            confidence_fields=self.confidence_fields | other.confidence_fields,
            needs_transform=self.needs_transform or other.needs_transform,
            needs_jacobian=self.needs_jacobian or other.needs_jacobian,
        )


def _tensor_volume(
    value: Any, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if hasattr(value, "data"):
        value = value.data
    return torch.as_tensor(value, dtype=dtype, device=device)


def _resample_scalar_field(
    value: Any,
    source_geometry: SpatialGeometry,
    target_geometry: SpatialGeometry,
    dtype: torch.dtype,
    device: torch.device,
    *,
    mode: str = "linear",
) -> torch.Tensor:
    tensor = _tensor_volume(value, dtype, device)
    if same_grid(source_geometry, target_geometry):
        return tensor
    return resample_scalar(tensor, source_geometry, target_geometry, mode=mode)


class FrozenConfidenceCache:
    """Level-scoped detached FP32 confidence fields, cached by placement."""

    def __init__(
        self,
        frozen_confidence: Any,
        source_geometry: SpatialGeometry,
        target_geometry: SpatialGeometry,
        device: torch.device,
        *,
        resample_scalar_field: Callable[..., torch.Tensor] = _resample_scalar_field,
    ) -> None:
        if frozen_confidence is None:
            raise ValueError("frozen confidence is required")
        if not isinstance(source_geometry, SpatialGeometry) or not isinstance(
            target_geometry, SpatialGeometry
        ):
            raise TypeError("confidence cache geometries must be SpatialGeometry")
        self._source = frozen_confidence
        self.source_geometry = source_geometry
        self.target_geometry = target_geometry
        self.device = torch.device(device)
        self._resample_scalar_field = resample_scalar_field
        self._values: dict[tuple[str, torch.device], torch.Tensor] = {}

    def validate_context(
        self,
        frozen_confidence: Any,
        source_geometry: SpatialGeometry,
        target_geometry: SpatialGeometry,
        device: torch.device,
    ) -> None:
        if self._source is not frozen_confidence:
            raise ValueError("frozen confidence cache source mismatch")
        if not same_grid(self.source_geometry, source_geometry) or not same_grid(
            self.target_geometry, target_geometry
        ):
            raise ValueError("frozen confidence cache geometry mismatch")
        if self.device != torch.device(device):
            raise ValueError("frozen confidence cache device mismatch")

    def for_requirements(
        self,
        requirements: Stage2FieldRequirements,
        *,
        after_materialized_field: Callable[[], None] | None = None,
    ) -> Mapping[str, torch.Tensor]:
        if not isinstance(requirements, Stage2FieldRequirements):
            raise TypeError("requirements must be Stage2FieldRequirements")
        if after_materialized_field is not None and not callable(after_materialized_field):
            raise TypeError("after_materialized_field must be callable or None")
        selected: dict[str, torch.Tensor] = {}
        for name in requirements.confidence_fields:
            materialize_device = (
                torch.device("cpu")
                if name in requirements.host_confidence_fields
                else self.device
            )
            key = (name, materialize_device)
            if key not in self._values:
                value = (
                    self._source[name]
                    if isinstance(self._source, Mapping)
                    else getattr(self._source, name)
                )
                if isinstance(value, torch.Tensor) and (
                    value.requires_grad or value.grad_fn is not None
                ):
                    raise ValueError(
                        f"frozen confidence field {name!r} must be detached"
                    )
                tensor = self._resample_scalar_field(
                    value,
                    self.source_geometry,
                    self.target_geometry,
                    torch.float32,
                    materialize_device,
                    mode="nearest",
                )
                if tensor.dtype is not torch.float32:
                    raise RuntimeError("cached confidence must be FP32")
                if tensor.requires_grad or tensor.grad_fn is not None:
                    raise ValueError(
                        f"frozen confidence field {name!r} must be detached"
                    )
                self._values[key] = tensor
                if after_materialized_field is not None:
                    after_materialized_field()
            selected[name] = self._values[key]
        return MappingProxyType(selected)

    def release(self) -> None:
        """Drop all level-scoped materialized confidence tensors."""
        self._values.clear()


def materialize_stage2_bundle(
    inputs: Any,
    frozen_confidence: Any,
    source_geometry: SpatialGeometry,
    target_geometry: SpatialGeometry,
    dtype: torch.dtype,
    device: torch.device,
    requirements: Stage2FieldRequirements,
    *,
    resample_scalar_field: Callable[..., torch.Tensor] = _resample_scalar_field,
    frozen_confidence_cache: FrozenConfidenceCache | None = None,
    after_materialized_field: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Materialize one loss-declared bundle without loss-specific policy."""
    if not isinstance(requirements, Stage2FieldRequirements):
        raise TypeError("requirements must be Stage2FieldRequirements")

    def get(name: str) -> Any:
        return inputs.get(name) if isinstance(inputs, Mapping) else getattr(inputs, name, None)

    bundle: dict[str, Any] = {}
    for name in requirements.fixed_fields | requirements.moving_fields:
        value = get(name)
        if value is None:
            raise ValueError(f"required Stage-2 field {name!r} is unavailable")
        use_host = name in requirements.host_fixed_fields or name in requirements.host_moving_fields
        bundle[name] = resample_scalar_field(
            value, source_geometry, target_geometry, dtype,
            torch.device("cpu") if use_host else device,
        )
        if after_materialized_field is not None:
            after_materialized_field()
    for name in requirements.native_fields:
        value = get(name)
        if value is None:
            raise ValueError(f"required native Stage-2 field {name!r} is unavailable")
        materialize_device = (
            torch.device("cpu") if name in requirements.host_native_fields else device
        )
        bundle[name] = _tensor_volume(value, dtype, materialize_device)
        if after_materialized_field is not None:
            after_materialized_field()
    for group in requirements.mask_groups:
        masks = get(group)
        if masks is None:
            raise ValueError(f"required mask group {group!r} is unavailable")
        materialize_device = (
            torch.device("cpu") if group in requirements.host_mask_groups else device
        )
        bundle[group] = {}
        for key, value in masks.items():
            if group == "M1":
                bundled = _tensor_volume(value, dtype, materialize_device)
            else:
                interpolation = "nearest" if group == "M2" else "linear"
                bundled = resample_scalar_field(
                    value, source_geometry, target_geometry, dtype,
                    materialize_device, mode=interpolation,
                )
            bundle[group][key] = bundled
            if after_materialized_field is not None:
                after_materialized_field()
    if requirements.confidence_fields:
        if frozen_confidence_cache is not None:
            frozen_confidence_cache.validate_context(
                frozen_confidence, source_geometry, target_geometry, device
            )
            if after_materialized_field is None:
                bundle["confidence"] = frozen_confidence_cache.for_requirements(
                    requirements
                )
            else:
                bundle["confidence"] = frozen_confidence_cache.for_requirements(
                    requirements,
                    after_materialized_field=after_materialized_field,
                )
        else:
            if frozen_confidence is None:
                raise ValueError("loss requirements need frozen confidence")
            bundle["confidence"] = {}
            for name in requirements.confidence_fields:
                value = (
                    frozen_confidence[name]
                    if isinstance(frozen_confidence, Mapping)
                    else getattr(frozen_confidence, name)
                )
                materialize_device = (
                    torch.device("cpu")
                    if name in requirements.host_confidence_fields
                    else device
                )
                bundle["confidence"][name] = resample_scalar_field(
                    value,
                    source_geometry,
                    target_geometry,
                    dtype,
                    materialize_device,
                    mode="nearest",
                )
                if after_materialized_field is not None:
                    after_materialized_field()
    bundle["geometry"] = target_geometry
    native_value = get("D1") if "D1" in requirements.native_fields else None
    bundle["native_geometry"] = getattr(native_value, "geometry", source_geometry)
    source_provenance = getattr(inputs, "provenance", None)
    if source_provenance is None and isinstance(inputs, Mapping):
        source_provenance = inputs.get("provenance")
    if source_provenance is not None:
        bundle["source_provenance"] = source_provenance
    return bundle


class LazyStage2FieldContext:
    """Materialize only a loss component's declared transformed fields.

    This class deliberately contains no loss-specific mathematical policy.  Loss
    modules request generic fixed, moving, native, mask, confidence, transform,
    or Jacobian fields through their own input contracts.
    """

    def __init__(self, bundle: Mapping[str, Any], velocity: torch.Tensor, geometry: SpatialGeometry,
                 squaring_steps: int, requirements: Stage2FieldRequirements,
                 chunk_depth: int | None = None,
                 planning_available_bytes: int | None = None,
                 planning_optimizer_state_bytes: int = 0,
                 precomputed_transform: tuple[torch.Tensor, torch.Tensor] | None = None):
        self.bundle = bundle
        self.velocity = velocity
        self.geometry = geometry
        self.squaring_steps = squaring_steps
        self.requirements = requirements
        if chunk_depth is not None:
            if type(chunk_depth) is not int:
                raise TypeError("chunk_depth must be an integer or None")
            if chunk_depth <= 0:
                raise ValueError("chunk_depth must be positive or None")
        self.chunk_depth = chunk_depth
        self.planning_available_bytes = planning_available_bytes
        self.planning_optimizer_state_bytes = int(planning_optimizer_state_bytes)
        if self.planning_optimizer_state_bytes < 0:
            raise ValueError("planning_optimizer_state_bytes must be nonnegative")
        self._phi = None if precomputed_transform is None else precomputed_transform[0]
        self._validity = None if precomputed_transform is None else precomputed_transform[1].to(torch.bool)
        self._det: torch.Tensor | None = None
        self._jacobian_validity: torch.Tensor | None = None
        self._moving: dict[str, torch.Tensor] = {}
        self._budget_checked = precomputed_transform is not None


    def _effective_available_bytes(self) -> int | None:
        available = self.planning_available_bytes
        if self.velocity.device.type == "cuda" and torch.cuda.is_available():
            free_bytes, _total_bytes = torch.cuda.mem_get_info(self.velocity.device)
            reclaimable = max(
                0,
                int(torch.cuda.memory_reserved(self.velocity.device))
                - int(torch.cuda.memory_allocated(self.velocity.device)),
            )
            current = int(free_bytes) + reclaimable
            available = current if available is None else min(int(available), current)
        return None if available is None else int(available)

    def _minimum_transform_bytes(self) -> int:
        z, y, x = self.geometry.shape_zyx
        element_bytes = torch.empty((), dtype=self.velocity.dtype).element_size()
        volume = int(z * y * x)
        # Conservative admission estimate for the checkpointed SVF forward and
        # backward. Scaling-and-squaring retains composition inputs while each
        # step creates physical/index/normalized grids and sampled maps.
        float_fields = 18 + 4 * int(self.squaring_steps)
        boolean_fields = 6
        working_set = volume * (float_fields * element_bytes + boolean_fields)
        return int(working_set * 1.15)

    def _ensure_transform_budget(self) -> None:
        if self._budget_checked:
            return
        if self.velocity.device.type != "cuda":
            self._budget_checked = True
            return
        available = self._effective_available_bytes()
        required = self._minimum_transform_bytes()
        if available is not None and required > available:
            raise MemoryError(
                "Stage-2 SVF transform cannot fit its conservative working set: "
                f"estimated_bytes={required}, available_bytes={available}, "
                f"shape_zyx={self.geometry.shape_zyx}, dtype={self.velocity.dtype}, "
                f"squaring_steps={self.squaring_steps}"
            )
        self._budget_checked = True

    def _transform(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_transform_budget()
        if self._phi is None or self._validity is None:
            # exp_svf checkpoints every scaling-and-squaring composition step.
            # An additional whole-transform checkpoint nests recomputation and
            # raises the full-resolution backward peak without changing values.
            self._phi, self._validity = exp_svf(
                self.velocity, self.geometry, squaring_steps=self.squaring_steps
            )
        return self._phi, self._validity

    def fixed(self, name: str) -> torch.Tensor:
        if name not in self.requirements.fixed_fields:
            raise KeyError(f"fixed field {name!r} was not declared")
        return self.bundle[name]

    def native(self, name: str) -> torch.Tensor:
        if name not in self.requirements.native_fields:
            raise KeyError(f"native field {name!r} was not declared")
        return self.bundle[name]

    def masks(self, group: str) -> Mapping[str, torch.Tensor]:
        if group not in self.requirements.mask_groups:
            raise KeyError(f"mask group {group!r} was not declared")
        return self.bundle[group]

    def confidence(self, name: str) -> torch.Tensor:
        if name not in self.requirements.confidence_fields:
            raise KeyError(f"confidence field {name!r} was not declared")
        return self.bundle["confidence"][name]

    def _sampling_indices(self, start_z: int, stop_z: int, displacement=None):
        """Optional exact-index path; ordinary SVF contexts use physical phi."""
        return None

    def _warp_moving(self, source, phi, source_geometry, *, start_z, stop_z,
                     displacement=None, source_z_offset=0):
        return warp_pull(source, phi, source_geometry, mode="linear")

    def moving(self, name: str) -> torch.Tensor:
        if name not in self.requirements.moving_fields:
            raise KeyError(f"moving field {name!r} was not declared")
        if name not in self._moving:
            phi, validity = self._transform()
            value = self.bundle[name]
            source = value[None, None] if value.ndim == 3 else value
            def warp_fn(value):
                return self._warp_moving(value, phi, self.geometry,
                    start_z=0, stop_z=self.geometry.shape_zyx[0])
            if phi.requires_grad:
                sampled = checkpoint(warp_fn, source, use_reentrant=False)
            else:
                sampled = warp_fn(source)
            self._moving[name] = torch.where(
                validity[:, None], sampled, torch.zeros_like(sampled)
            )[0, 0]
        return self._moving[name]

    def transform(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._transform()

    def safe_delta_phi(self) -> torch.Tensor:
        phi, validity = self._transform()
        identity = identity_pull_grid(self.geometry, batch_size=phi.shape[0], dtype=phi.dtype, device=phi.device)
        return torch.where(validity.unsqueeze(-1), phi, identity)

    def jacobian(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.requirements.needs_jacobian:
            raise KeyError("Jacobian was not declared")
        if self._det is None or self._jacobian_validity is None:
            phi, validity = self._transform()
            if phi.requires_grad:
                def jacobian_fn(value):
                    det, jac_validity = physical_pull_jacobian(
                        value, self.geometry, validity=validity
                    )
                    return det, jac_validity.to(value.dtype)
                self._det, jac_validity_float = checkpoint(
                    jacobian_fn, phi, use_reentrant=True
                )
                self._jacobian_validity = jac_validity_float.to(torch.bool)
            else:
                self._det, self._jacobian_validity = physical_pull_jacobian(
                    phi, self.geometry, validity=validity
                )
        return self._det, self._jacobian_validity

    def moving_chunks(self, names: tuple[str, ...] | list[str], *, chunk_z: int | None = None, halo_z: int = 0, crop_to_core: bool = True, working_fields: int | None = None):
        """Return a re-iterable exact stream with optional interpolation halo."""
        effective_chunk_z = self.chunk_depth if chunk_z is None else chunk_z
        return _MovingChunkStream(self, tuple(names), chunk_z=effective_chunk_z, halo_z=halo_z, crop_to_core=crop_to_core, working_fields=working_fields)
    def valid_coverage(self, name: str) -> torch.Tensor:
        return self.moving(name) * self._transform()[1][0].to(self.velocity.dtype)

    def release(self) -> None:
        self._moving.clear()
        self._phi = self._validity = self._det = self._jacobian_validity = None
        self._budget_checked = False
class _MovingChunkStream:
    def __init__(self, context: LazyStage2FieldContext, names: tuple[str, ...], *, chunk_z: int | None, halo_z: int, crop_to_core: bool, working_fields: int | None):
        self.context = context
        self.names = names
        self.chunk_z = chunk_z
        self.halo_z = halo_z
        self.crop_to_core = bool(crop_to_core)
        self.working_fields = max(len(names), int(working_fields or len(names)))
        self.device = context.velocity.device
        self._plan = None

    def __iter__(self):
        context = self.context
        phi, validity = context._transform()
        if self._plan is None:
            self._plan = plan_spatial_chunks(
                context.geometry.shape_zyx,
                dtype=context.velocity.dtype,
                device=context.velocity.device,
                fields=max(1, self.working_fields),
                halo_z=self.halo_z,
                max_chunk_z=self.chunk_z,
                available_bytes=context._effective_available_bytes(),
                resident_bytes=0,
            )
        plan = self._plan
        z_size = context.geometry.shape_zyx[0]
        for start in range(0, z_size, plan.chunk_z):
            end = min(z_size, start + plan.chunk_z)
            lo = max(0, start - plan.halo_z)
            hi = min(z_size, end + plan.halo_z)
            phi_chunk = phi[:, lo:hi]
            validity_chunk = validity[:, lo:hi]
            with torch.no_grad():
                sampling_indices = context._sampling_indices(lo, hi)
                source_lo, source_hi = self._source_z_bounds(phi_chunk, validity_chunk, sampling_indices)
            has_residual_indices = sampling_indices is not None
            del sampling_indices
            source_geometry = self._source_geometry(source_lo, source_hi)
            fields = {}
            for name in self.names:
                if name not in context.requirements.moving_fields:
                    raise KeyError(f"moving field {name!r} was not declared")
                source = context.bundle[name]
                source_5d = source[None, None] if source.ndim == 3 else source
                if tuple(source_5d.shape[-3:]) != context.geometry.shape_zyx:
                    raise ValueError(f"moving field {name!r} must match context geometry")
                # Stage only the source slab touched by this output chunk. The
                # bounds come from physical pull coordinates; a large
                # deformation may legitimately require the full source grid.
                source_5d = source_5d[..., source_lo:source_hi, :, :]
                if source_5d.device != phi.device:
                    source_5d = source_5d.to(
                        phi.device,
                        non_blocking=bool(source_5d.device.type == "cpu" and source_5d.is_pinned()),
                    )
                def warp_chunk(
                    source_value,
                    phi_value,
                    _source_geometry=source_geometry,
                ):
                    return warp_pull(
                        source_value,
                        phi_value,
                        _source_geometry,
                        mode="linear",
                        return_validity=False,
                    )
                if has_residual_indices:
                    # Recompute bounded indices inside the checkpoint, retaining
                    # only a view of the existing u field, not a dense index tape.
                    def residual_warp(source_value, phi_value, u_value, *,
                                      _lo=lo, _hi=hi, _source_lo=source_lo,
                                      _source_geometry=source_geometry):
                        return context._warp_moving(source_value, phi_value, _source_geometry,
                            start_z=_lo, stop_z=_hi, displacement=u_value, source_z_offset=_source_lo)
                    u_chunk = context.velocity[:, :, lo:hi]
                    sampled = (checkpoint(residual_warp, source_5d, phi_chunk, u_chunk, use_reentrant=False)
                               if u_chunk.requires_grad else residual_warp(source_5d, phi_chunk, u_chunk))
                elif phi_chunk.requires_grad:
                    sampled = checkpoint(warp_chunk, source_5d, phi_chunk, use_reentrant=False)
                else:
                    sampled = warp_chunk(source_5d, phi_chunk)
                sampled = sampled.masked_fill(~validity_chunk[:, None], 0.0)[0, 0]
                if self.crop_to_core:
                    core_offset = start - lo
                    fields[name] = sampled[core_offset:core_offset + (end - start)]
                else:
                    fields[name] = sampled
            core_validity = validity_chunk[0, start - lo:start - lo + (end - start)]
            yield slice(start, end), slice(lo, hi), fields, core_validity

    def _source_z_bounds(self, phi_chunk: torch.Tensor, validity_chunk: torch.Tensor, sampling_indices=None) -> tuple[int, int]:
        z_size = int(self.context.geometry.shape_zyx[0])
        finite = torch.isfinite(phi_chunk).all(dim=-1) & validity_chunk
        if not bool(finite.any()):
            return 0, 1
        safe_phi = torch.where(torch.isfinite(phi_chunk), phi_chunk, torch.zeros_like(phi_chunk)).detach()
        indices = (physical_xyz_to_continuous_index_xyz(safe_phi, self.context.geometry)
                   if sampling_indices is None else sampling_indices)[..., 2]
        selected = indices[finite]
        lower = max(0, int(torch.floor(selected.min()).item()) - 1)
        upper = min(z_size, int(torch.ceil(selected.max()).item()) + 2)
        return lower, max(lower + 1, upper)

    def _source_geometry(self, source_lo: int, source_hi: int) -> SpatialGeometry:
        geometry = self.context.geometry
        direction = geometry.direction_xyz
        shifted = tuple(
            float(value)
            for value in (
                torch.as_tensor(geometry.origin_xyz_mm)
                + torch.tensor(direction[:, 2]) * float(source_lo * geometry.spacing_xyz_mm[2])
            ).tolist()
        )
        return SpatialGeometry(
            shape_zyx=(source_hi - source_lo, geometry.shape_zyx[1], geometry.shape_zyx[2]),
            spacing_xyz_mm=geometry.spacing_xyz_mm,
            origin_xyz_mm=shifted,
            direction_xyz=direction,
        )
