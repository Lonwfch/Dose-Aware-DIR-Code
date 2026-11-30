"""Mandatory frozen-support safety checks for Soft-DVH schema v2.

The loss owns the zero-proxy dose curve.  This module owns only the associated
mapping/support safety contract and its level-scoped, streamed inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import torch

from src.stage1.geometry import SpatialGeometry
from src.stage2.lazy_context import (
    LazyStage2FieldContext,
    Stage2FieldRequirements,
    materialize_stage2_bundle,
)
from src.stage2.svf import exp_svf
from src.stage2.native_memory import exp_svf_chunked_cpu
from src.confidence.memory_bounded import trim_own_working_set
from src.stage2.transform import physical_xyz_to_continuous_index_xyz


ZERO_PROXY_SUPPORT_POLICY_ID = (
    "frozen_stage1_support_mapping_v3_identity_calibrated_retryable_ood"
)
ZERO_PROXY_SUPPORT_TOLERANCE = 1e-5
ZERO_PROXY_INVALID_MAPPING_CLASSIFICATION = (
    "retryable_failed_zero_proxy_support_on_fixed_canal"
)
ZERO_PROXY_NONFINITE_VELOCITY_CLASSIFICATION = (
    "terminal_failed_nonfinite_if_any_velocity_component_nonfinite"
)
ZERO_PROXY_NONFINITE_VALID_TRANSFORM_CLASSIFICATION = (
    "terminal_failed_nonfinite_where_transform_validity_true"
)
ZERO_PROXY_DOSE_GRADIENT_PROJECTION = (
    "dose_term_velocity_gradient_only_at_frozen_unsupported_canal_nodes"
)
# This is the emitted event-name vocabulary; level_completion is the level-exit check.
ZERO_PROXY_MAPPING_GUARD_STAGES = (
    "level_entry",
    "candidate",
    "level_completion",
    "native_finalization",
)
IDENTITY_SUPPORT_BASELINE = (
    "same_level_zero_velocity_exp_svf_then_production_linear_pull_sampler"
)
IDENTITY_RETENTION_FLOOR = "min_frozen_C0_and_identity_Q0"
SMOOTH_ZERO_RAW_SUPPORT_TOLERANCE_MM = 1e-5


@dataclass(frozen=True)
class RawSupportRetentionResult:
    failure_mask: torch.Tensor
    failed_count: int
    invalid_registration_count: int
    maximum_outside_mm: float


def direct_raw_support_failure_mask(
    *,
    runtime: Any,
    candidate_phi: torch.Tensor,
    baseline_raw_supported: torch.Tensor,
    identity_distance_mm: torch.Tensor,
    tolerance_mm: float = SMOOTH_ZERO_RAW_SUPPORT_TOLERANCE_MM,
) -> RawSupportRetentionResult:
    """Check phi_RS o delta_phi on frozen genuinely supported canal nodes.

    The only numerical allowance is the same point's zero-SVF integration
    distance plus a 1e-5-mm roundoff band. This does not redefine raw support
    or relax the historical C_D_RS guard.
    """
    if not math.isfinite(float(tolerance_mm)) or float(tolerance_mm) < 0:
        raise ValueError("raw support tolerance_mm must be finite and nonnegative")
    phi = torch.as_tensor(candidate_phi).detach().to(device="cpu")
    baseline = torch.as_tensor(baseline_raw_supported).detach().to(
        device="cpu", dtype=torch.bool
    )
    identity = torch.as_tensor(identity_distance_mm).detach().to(
        device="cpu", dtype=torch.float64
    )
    if phi.ndim != 4 or tuple(phi.shape) != (*baseline.shape, 3) or (
        tuple(identity.shape) != tuple(baseline.shape)
        and tuple(identity.shape) != (int(baseline.sum().item()),)
    ):
        raise ValueError("raw support guard fields must share ZYX and ZYX3 shapes")
    selected_identity = identity[baseline] if identity.ndim == 3 else identity
    if not bool(torch.isfinite(selected_identity).all()) or bool(
        (selected_identity < 0).any()
    ):
        raise ValueError("zero-SVF raw support distance must be finite and nonnegative")
    failures = torch.zeros_like(baseline)
    count = int(baseline.sum().item())
    if count == 0:
        return RawSupportRetentionResult(failures, 0, 0, 0.0)
    selected = phi[baseline]
    finite = torch.isfinite(selected).all(dim=-1)
    if not bool(finite.all()):
        failures[baseline] = ~finite
    mapped_valid = np.zeros(count, dtype=bool)
    distance = np.full(count, np.nan, dtype=np.float64)
    if bool(finite.any()):
        _mapped, valid, sampled_distance = runtime.raw_distance_at_fixed_points(
            selected[finite].numpy().astype(np.float64, copy=False)
        )
        mapped_valid[np.asarray(finite)] = np.asarray(valid, dtype=bool)
        distance[np.asarray(finite)] = np.asarray(sampled_distance, dtype=np.float64)
    allowed = np.asarray(selected_identity, dtype=np.float64) + float(tolerance_mm)
    invalid = ~mapped_valid | ~np.isfinite(distance)
    failed_flat = invalid | (distance > allowed)
    failures[baseline] = torch.as_tensor(failed_flat, dtype=torch.bool)
    observed = distance[np.isfinite(distance)]
    return RawSupportRetentionResult(
        failures,
        int(failed_flat.sum()),
        int(invalid.sum()),
        float(observed.max()) if observed.size else 0.0,
    )


@dataclass(frozen=True)
class ZeroProxySupportResult:
    status: str
    reason: str | None
    retryable: bool
    diagnostics: Mapping[str, int | float]
    failure_masks: Mapping[str, torch.Tensor] | None = None

    @property
    def passed(self) -> bool:
        return self.status == "passed"


@dataclass(frozen=True)
class ZeroProxyLevelInputs:
    """Detached level-grid inputs reused by projection and safety checks."""

    geometry: SpatialGeometry
    bundle: Mapping[str, Any]
    canal_mask: torch.Tensor
    frozen_support: torch.Tensor
    frozen_binary_support: torch.Tensor
    dose_gradient_zero_mask: torch.Tensor
    identity_support: torch.Tensor
    identity_retention_floor: torch.Tensor
    identity_calibration_diagnostics: Mapping[str, int | float]
    raw_support_runtime: Any | None = None
    raw_supported_mask: torch.Tensor | None = None
    raw_identity_distance_mm: torch.Tensor | None = None


def objective_uses_zero_proxy_schema(objective: Any) -> bool:
    """Return whether the active Soft-DVH component declares schema v2."""

    components = getattr(objective, "components", None)
    dose = (
        components["dose"]
        if components is not None and "dose" in components
        else None
    )
    config = getattr(dose, "config", None)
    return bool(
        getattr(dose, "_uses_zero_proxy", False)
        and getattr(config, "mode_schema_version", None) == 2
    )


def _get(inputs: Any, name: str) -> Any:
    return inputs.get(name) if isinstance(inputs, Mapping) else getattr(inputs, name, None)


def _single_volume(value: Any, name: str) -> torch.Tensor:
    if hasattr(value, "data"):
        value = value.data
    tensor = torch.as_tensor(value)
    if tensor.ndim == 5:
        if tensor.shape[0] != 1 or tensor.shape[1] != 1:
            raise ValueError(f"{name} must contain one scalar volume")
        tensor = tensor[0, 0]
    elif tensor.ndim == 4:
        if tensor.shape[0] != 1:
            raise ValueError(f"{name} must contain one scalar volume")
        tensor = tensor[0]
    if tensor.ndim != 3:
        raise ValueError(f"{name} must have a single 3-D volume shape")
    return tensor


def _fixed_canal_failure_masks(
    *,
    values: Mapping[str, torch.Tensor],
    transform: torch.Tensor,
    geometry: SpatialGeometry,
    tolerance: float,
) -> Mapping[str, torch.Tensor]:
    """Return independently checkable support-guard failures on CPU in ZYX."""

    canal = values["canal_mask"]
    roi = canal > 0
    validity = values["residual_mapping_validity"].to(dtype=torch.bool)
    transform = transform.to(device=canal.device)
    finite_transform = torch.isfinite(transform).all(dim=-1)
    valid_finite_mapping = validity & finite_transform
    indices = physical_xyz_to_continuous_index_xyz(transform, geometry)
    limits = torch.as_tensor(
        (
            geometry.shape_zyx[2] - 1,
            geometry.shape_zyx[1] - 1,
            geometry.shape_zyx[0] - 1,
        ),
        device=indices.device,
        dtype=indices.dtype,
    )
    outside = ((indices < 0) | (indices > limits)).any(dim=-1)
    out_of_domain = roi & valid_finite_mapping & outside
    in_domain_mapping = valid_finite_mapping & ~outside

    image_support = values["candidate_image_support"]
    finite_image_support = torch.isfinite(image_support)
    missing_image_support = (
        roi & in_domain_mapping & finite_image_support & (image_support <= 0)
    )

    frozen_support = values["frozen_support"]
    candidate_support = values["candidate_support"]
    retention_floor = values.get("identity_retention_floor", frozen_support)
    frozen_supported = roi & torch.isfinite(frozen_support) & (frozen_support > 0)
    frozen_supported_regression = (
        frozen_supported
        & in_domain_mapping
        & torch.isfinite(candidate_support)
        & torch.isfinite(retention_floor)
        & (candidate_support < retention_floor - float(tolerance))
    )

    masks = {
        "invalid_residual_mapping": roi & ~validity,
        "residual_out_of_domain": out_of_domain,
        "missing_c1_image_support": missing_image_support,
        "frozen_supported_cd_regression": frozen_supported_regression,
    }
    return MappingProxyType(
        {
            name: mask.detach().to(device="cpu", dtype=torch.bool)
            for name, mask in masks.items()
        }
    )


def prepare_zero_proxy_level_inputs(
    *,
    inputs: Any,
    source_geometry: SpatialGeometry,
    target_geometry: SpatialGeometry,
    projection_device: torch.device | str = "cpu",
    squaring_steps: int = 6,
    velocity_dtype: torch.dtype = torch.float32,
    memory_chunk_depth: int | None = None,
) -> ZeroProxyLevelInputs:
    """Bind the exact linearly sampled frozen support and nearest M2 canal ROI.

    Moving fields stay on CPU; residual warps are streamed by
    :class:`LazyStage2FieldContext`, including the transform's core-validity
    mask.  This uses the same generic resampler and interpolation modes as the
    production loss provider.
    """

    if not isinstance(source_geometry, SpatialGeometry) or not isinstance(
        target_geometry, SpatialGeometry
    ):
        raise TypeError("zero-proxy support geometries must be SpatialGeometry")
    if memory_chunk_depth is not None and (
        type(memory_chunk_depth) is not int or memory_chunk_depth < 1
    ):
        raise ValueError("memory_chunk_depth must be positive or None")
    requirements = Stage2FieldRequirements(
        moving_fields=frozenset({"D_RS", "C_D_RS", "C_I_RS"}),
        host_moving_fields=frozenset({"D_RS", "C_D_RS", "C_I_RS"}),
        mask_groups=frozenset({"M2"}),
        host_mask_groups=frozenset({"M2"}),
        needs_transform=False,
    )
    raw_runtime = _get(inputs, "dose_extension_runtime")
    bounded_preparation = memory_chunk_depth is not None or raw_runtime is not None
    materialize_inputs = inputs
    if bounded_preparation:
        # Native and opt-in active zero-proxy safety use only fixed canal.
        # The full five-organ M2 set remains in CaseInputs for the objective
        # and FOV check; copying unused masks adds no safety information.
        m2 = _get(inputs, "M2")
        if not isinstance(m2, Mapping) or "SpinalCanal" not in m2:
            raise ValueError("schema-v2 safety requires fixed M2 SpinalCanal")
        materialize_inputs = {
            name: _get(inputs, name) for name in ("D_RS", "C_D_RS", "C_I_RS")
        }
        materialize_inputs["M2"] = {"SpinalCanal": m2["SpinalCanal"]}
        materialize_inputs["provenance"] = _get(inputs, "provenance")
    bundle = materialize_stage2_bundle(
        materialize_inputs,
        None,
        source_geometry,
        target_geometry,
        torch.float32,
        torch.device("cpu"),
        requirements,
        after_materialized_field=(
            trim_own_working_set if raw_runtime is not None else None
        ),
    )
    if bounded_preparation:
        # Native materialization pages several large frozen fields. The next
        # phase integrates a zero SVF and does not read those fields yet.
        trim_own_working_set()
    masks = bundle.get("M2")
    if not isinstance(masks, Mapping) or "SpinalCanal" not in masks:
        raise ValueError("schema-v2 safety requires fixed M2 SpinalCanal")
    canal = _single_volume(masks["SpinalCanal"], "M2.SpinalCanal").detach().to(
        device="cpu", dtype=torch.float32
    )
    frozen_support = _single_volume(bundle["C_D_RS"], "C_D_RS").detach().to(
        device="cpu", dtype=torch.float32
    )
    if tuple(canal.shape) != target_geometry.shape_zyx or tuple(
        frozen_support.shape
    ) != target_geometry.shape_zyx:
        raise ValueError("level support inputs must match target geometry")
    if not torch.isfinite(canal).all() or bool((canal < 0).any()) or bool((canal > 1).any()):
        raise ValueError("fixed M2 SpinalCanal must be finite and in [0,1]")
    if not bool((canal > 0).any()):
        raise ValueError("fixed M2 SpinalCanal is empty at pyramid level")
    if not torch.isfinite(frozen_support).all() or bool((frozen_support < 0).any()) or bool(
        (frozen_support > 1.00001).any()
    ):
        raise ValueError("frozen C_D_RS support must be finite and in [0,1]")
    binary = (frozen_support > 0).detach()
    projection_mask = ((canal > 0) & ~binary).detach().to(device=projection_device)
    baseline_device = torch.device(projection_device)
    if memory_chunk_depth is None:
        zero_velocity = torch.zeros(
            (1, 3, *target_geometry.shape_zyx),
            dtype=velocity_dtype,
            device=baseline_device,
        )
    else:
        # The precomputed transform consumes identical zero values, while an
        # expanded scalar seed avoids retaining a full native 3-vector volume.
        zero_velocity = torch.zeros(
            (1, 3, 1, 1, 1), dtype=velocity_dtype, device=baseline_device,
        ).expand(1, 3, *target_geometry.shape_zyx)
    with torch.inference_mode():
        if memory_chunk_depth is None:
            zero_phi, zero_validity = exp_svf(
                zero_velocity, target_geometry, squaring_steps=squaring_steps,
            )
        else:
            zero_phi, zero_validity = exp_svf_chunked_cpu(
            zero_velocity, target_geometry, squaring_steps=squaring_steps,
                chunk_depth=memory_chunk_depth, trim_after_step=True,
            )
    if bounded_preparation:
        trim_own_working_set()
    baseline_requirements = Stage2FieldRequirements(
        moving_fields=frozenset({"D_RS", "C_D_RS", "C_I_RS"}),
        host_moving_fields=frozenset({"D_RS", "C_D_RS", "C_I_RS"}),
        needs_transform=True,
    )
    baseline_provider = LazyStage2FieldContext(
        bundle,
        zero_velocity,
        target_geometry,
        squaring_steps,
        baseline_requirements,
        chunk_depth=memory_chunk_depth,
        precomputed_transform=(zero_phi, zero_validity),
    )
    identity_support = torch.zeros_like(frozen_support, device="cpu")
    try:
        # Keep the same three-field stream footprint and sampler path used by
        # candidate validation, while retaining only the scalar support field.
        for core, _halo, fields, _core_validity in baseline_provider.moving_chunks(
            ("D_RS", "C_D_RS", "C_I_RS"), chunk_z=memory_chunk_depth
        ):
            identity_support[core] = fields["C_D_RS"].detach().to(
                device="cpu", dtype=identity_support.dtype
            )
    finally:
        baseline_provider.release()
    if bounded_preparation:
        trim_own_working_set()
    raw_supported = None
    raw_identity_distance = None
    raw_diagnostics: dict[str, int | float] = {}
    if raw_runtime is not None:
        roi_for_raw = (canal > 0) & binary
        indices_zyx = torch.nonzero(roi_for_raw, as_tuple=False).to(
            device="cpu", dtype=torch.float64
        )
        indices_xyz = indices_zyx[:, (2, 1, 0)].numpy()
        spacing = np.asarray(target_geometry.spacing_xyz_mm, dtype=np.float64)
        direction = np.asarray(target_geometry.direction_xyz, dtype=np.float64)
        origin = np.asarray(target_geometry.origin_xyz_mm, dtype=np.float64)
        centers = (indices_xyz * spacing) @ direction.T + origin
        _mapped, valid_center, center_distance = (
            raw_runtime.raw_distance_at_fixed_points(centers)
        )
        if not np.all(valid_center) or not np.isfinite(center_distance).all():
            raise ValueError("invalid authoritative REG in fixed supported canal")
        raw_at_center = center_distance <= 1e-10
        raw_supported = torch.zeros_like(roi_for_raw)
        raw_supported[roi_for_raw] = torch.as_tensor(raw_at_center, dtype=torch.bool)
        projection_mask = ((canal > 0) & ~raw_supported).detach().to(
            device=projection_device
        )
        zero_points = zero_phi[0][raw_supported.to(zero_phi.device)]
        if not bool(torch.isfinite(zero_points).all()):
            raise ValueError("zero-SVF full-composition canal points are nonfinite")
        _zero_mapped, zero_valid, zero_distance = (
            raw_runtime.raw_distance_at_fixed_points(
                zero_points.detach().to(device="cpu").numpy().astype(
                    np.float64, copy=False
                )
            )
        )
        if not np.all(zero_valid) or not np.isfinite(zero_distance).all():
            raise ValueError("zero-SVF authoritative REG invalid in raw-supported canal")
        raw_identity_distance = torch.as_tensor(
            zero_distance, dtype=torch.float64, device="cpu"
        )
        raw_diagnostics = {
            "raw_source_supported_center_voxel_count": int(raw_supported.sum().item()),
            "historical_supported_but_raw_unsupported_voxel_count": int(
                (roi_for_raw & ~raw_supported).sum().item()
            ),
            "raw_identity_max_outside_mm": float(
                zero_distance.max() if zero_distance.size else 0.0
            ),
        }
        # Only the compact distance vector and final raw mask are retained.
        # The full-grid temporary intersection is no longer needed while
        # subsequent native support/FOV arrays are being allocated.
        del roi_for_raw, indices_zyx, indices_xyz, centers, zero_points
        del valid_center, center_distance, raw_at_center, zero_valid, zero_distance
        if bounded_preparation:
            trim_own_working_set()
    del zero_phi, zero_validity, zero_velocity, baseline_provider
    if bounded_preparation:
        trim_own_working_set()

    roi = canal > 0
    if not bool(torch.isfinite(identity_support[roi]).all()):
        raise ValueError("identity-warped frozen C_D_RS must be finite in fixed canal")
    if bool(
        (identity_support[roi] < 0).any()
        or (identity_support[roi] > 1.00001).any()
    ):
        raise ValueError("identity-warped frozen C_D_RS must be in [0,1] in fixed canal")
    binary_loss = roi & binary & (identity_support <= 0)
    if bool(binary_loss.any()):
        raise ValueError(
            "identity-warped frozen dose support loses binary support in fixed canal"
        )
    identity_delta = (frozen_support - identity_support).clamp_min(0.0)
    positive_identity_delta = roi & (identity_delta > 0)
    voxel_cc = float(
        target_geometry.spacing_xyz_mm[0]
        * target_geometry.spacing_xyz_mm[1]
        * target_geometry.spacing_xyz_mm[2]
        / 1000.0
    )
    identity_diagnostics: Mapping[str, int | float] = MappingProxyType(
        {
            "identity_Q0_binary_loss_voxel_count": int(binary_loss.sum().item()),
            "identity_C0_minus_Q0_positive_max": float(
                identity_delta[roi].max().item()
                if bool(roi.any())
                else 0.0
            ),
            "identity_C0_minus_Q0_positive_voxel_count": int(
                positive_identity_delta.sum().item()
            ),
            "identity_C0_minus_Q0_positive_weighted_cc": float(
                (identity_delta[roi] * canal[roi]).sum().item() * voxel_cc
            ),
            **raw_diagnostics,
        }
    )
    identity_retention_floor = torch.minimum(
        frozen_support, identity_support
    ).detach()
    if bounded_preparation:
        trim_own_working_set()
    return ZeroProxyLevelInputs(
        geometry=target_geometry,
        bundle=MappingProxyType(bundle),
        canal_mask=canal,
        frozen_support=frozen_support,
        frozen_binary_support=binary,
        dose_gradient_zero_mask=projection_mask,
        identity_support=identity_support.detach(),
        identity_retention_floor=identity_retention_floor,
        identity_calibration_diagnostics=identity_diagnostics,
        raw_support_runtime=raw_runtime,
        raw_supported_mask=raw_supported,
        raw_identity_distance_mm=raw_identity_distance,
    )


def project_dose_gradient(
    dose_gradient: torch.Tensor, zero_mask: torch.Tensor
) -> torch.Tensor:
    """Zero only dose-term velocity gradients on unsupported fixed canal nodes."""

    if not isinstance(dose_gradient, torch.Tensor) or dose_gradient.ndim != 5:
        raise ValueError("dose_gradient must have shape N,3,Z,Y,X")
    if dose_gradient.shape[1] != 3:
        raise ValueError("dose_gradient must have three xyz channels")
    mask = torch.as_tensor(zero_mask, dtype=torch.bool, device=dose_gradient.device)
    if mask.ndim == 3:
        mask = mask[None, None]
    elif mask.ndim == 4:
        mask = mask[:, None]
    if mask.ndim != 5 or tuple(mask.shape[-3:]) != tuple(dose_gradient.shape[-3:]):
        raise ValueError("zero_mask must match the velocity spatial shape")
    if mask.shape[0] not in {1, dose_gradient.shape[0]} or mask.shape[1] != 1:
        raise ValueError("zero_mask batch dimensions must broadcast to the gradient")
    projected = dose_gradient.clone()
    projected.masked_fill_(mask, 0.0)
    return projected


def validate_zero_proxy_support(
    *,
    canal_mask: torch.Tensor,
    frozen_support: torch.Tensor,
    warped_dose: torch.Tensor,
    candidate_support: torch.Tensor,
    candidate_image_support: torch.Tensor,
    residual_mapping_validity: torch.Tensor,
    residual_transform: torch.Tensor,
    geometry: SpatialGeometry,
    identity_retention_floor: torch.Tensor | None = None,
    tolerance: float = ZERO_PROXY_SUPPORT_TOLERANCE,
    include_failure_masks: bool = False,
) -> ZeroProxySupportResult:
    """Validate one full-volume or streamed chunk of the fixed-canal contract.

    When requested, ``failure_masks`` contains CPU boolean arrays in ZYX order.
    Each mask identifies its independently checkable local guard failure;
    residual support checks exclude invalid or out-of-domain mappings.
    """

    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")
    if not torch.isfinite(torch.as_tensor(tolerance)) or float(tolerance) < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    arrays = {
        "canal_mask": _single_volume(canal_mask, "canal_mask"),
        "frozen_support": _single_volume(frozen_support, "frozen_support"),
        "warped_dose": _single_volume(warped_dose, "warped_dose"),
        "candidate_support": _single_volume(candidate_support, "candidate_support"),
        "candidate_image_support": _single_volume(
            candidate_image_support, "candidate_image_support"
        ),
        "residual_mapping_validity": _single_volume(
            residual_mapping_validity, "residual_mapping_validity"
        ),
    }
    if identity_retention_floor is not None:
        arrays["identity_retention_floor"] = _single_volume(
            identity_retention_floor, "identity_retention_floor"
        )
    shape = tuple(arrays["canal_mask"].shape)
    if any(tuple(value.shape) != shape for value in arrays.values()):
        raise ValueError("zero-proxy support arrays must share one 3-D shape")
    transform = torch.as_tensor(residual_transform)
    if transform.ndim == 5:
        if transform.shape[0] != 1:
            raise ValueError("residual_transform must have one batch")
        transform = transform[0]
    if tuple(transform.shape) != (*shape, 3):
        raise ValueError("residual_transform must have shape Z,Y,X,3")
    device = arrays["warped_dose"].device
    values = {name: value.to(device=device) for name, value in arrays.items()}
    failure_masks = (
        _fixed_canal_failure_masks(
            values=values,
            transform=transform,
            geometry=geometry,
            tolerance=float(tolerance),
        )
        if include_failure_masks
        else None
    )
    canal = values["canal_mask"]
    roi = canal > 0
    zero_diagnostics: dict[str, int | float] = {
        "fixed_canal_voxel_count": int(roi.sum().item()),
        "frozen_supported_voxel_count": int(
            (roi & (values["frozen_support"] > 0)).sum().item()
        ),
        "invalid_mapping_voxel_count": 0,
        "out_of_domain_voxel_count": 0,
        "missing_image_support_voxel_count": 0,
        "support_regression_voxel_count": 0,
        "dynamic_support_gain_voxel_count": 0,
        "max_support_deficit": 0.0,
        "max_candidate_deficit_below_identity_floor": 0.0,
    }

    if not bool(roi.any()):
        return ZeroProxySupportResult(
            "failed_zero_proxy_support",
            "fixed M2 SpinalCanal is empty",
            False,
            MappingProxyType(zero_diagnostics),
            failure_masks,
        )
    for name in ("canal_mask", "frozen_support"):
        value = values[name]
        if not torch.isfinite(value[roi]).all():
            return ZeroProxySupportResult(
                "failed_nonfinite",
                f"{name}_must_be_finite_in_fixed_canal",
                False,
                MappingProxyType(zero_diagnostics),
                failure_masks,
            )
    validity = values["residual_mapping_validity"].to(torch.bool)
    invalid_mapping = roi & ~validity
    zero_diagnostics["invalid_mapping_voxel_count"] = int(invalid_mapping.sum().item())
    finite_transform = torch.isfinite(transform).all(dim=-1)
    nonfinite_valid_transform = roi & validity & ~finite_transform
    if bool(nonfinite_valid_transform.any()):
        return ZeroProxySupportResult(
            "failed_nonfinite",
            "residual_transform_must_be_finite_where_mapping_valid",
            False,
            MappingProxyType(zero_diagnostics),
            failure_masks,
        )
    mapped_roi = roi & validity
    for name in ("warped_dose", "candidate_support", "candidate_image_support"):
        if not torch.isfinite(values[name][mapped_roi]).all():
            return ZeroProxySupportResult(
                "failed_nonfinite",
                f"{name}_must_be_finite_at_valid_fixed_canal_mappings",
                False,
                MappingProxyType(zero_diagnostics),
                failure_masks,
            )
    if bool((values["warped_dose"][mapped_roi] < 0).any()):
        return ZeroProxySupportResult(
            "failed_nonfinite",
            "warped_dose_must_be_nonnegative_in_fixed_canal",
            False,
            MappingProxyType(zero_diagnostics),
            failure_masks,
        )
    for name in ("canal_mask", "frozen_support"):
        value = values[name]
        if bool((value[roi] < 0).any()) or bool((value[roi] > 1.00001).any()):
            return ZeroProxySupportResult(
                "failed_nonfinite",
                f"{name}_must_be_in_[0,1]_in_fixed_canal",
                False,
                MappingProxyType(zero_diagnostics),
                failure_masks,
            )
    for name in ("candidate_support", "candidate_image_support"):
        value = values[name]
        if bool((value[mapped_roi] < 0).any()) or bool(
            (value[mapped_roi] > 1.00001).any()
        ):
            return ZeroProxySupportResult(
                "failed_nonfinite",
                f"{name}_must_be_in_[0,1]_in_fixed_canal",
                False,
                MappingProxyType(zero_diagnostics),
                failure_masks,
            )

    if bool(invalid_mapping.any()):
        return ZeroProxySupportResult(
            "failed_zero_proxy_support",
            "invalid_residual_mapping_in_fixed_canal",
            True,
            MappingProxyType(zero_diagnostics),
            failure_masks,
        )

    indices = physical_xyz_to_continuous_index_xyz(transform, geometry)
    limits = torch.as_tensor(
        (geometry.shape_zyx[2] - 1, geometry.shape_zyx[1] - 1, geometry.shape_zyx[0] - 1),
        device=indices.device,
        dtype=indices.dtype,
    )
    out_of_domain = roi & ((indices < 0) | (indices > limits)).any(dim=-1)
    zero_diagnostics["out_of_domain_voxel_count"] = int(out_of_domain.sum().item())
    if bool(out_of_domain.any()):
        return ZeroProxySupportResult(
            "failed_zero_proxy_support",
            "residual_coordinates_outside_fixed_grid_in_canal",
            True,
            MappingProxyType(zero_diagnostics),
            failure_masks,
        )

    missing_image = roi & (values["candidate_image_support"] <= 0)
    zero_diagnostics["missing_image_support_voxel_count"] = int(missing_image.sum().item())
    if bool(missing_image.any()):
        return ZeroProxySupportResult(
            "failed_zero_proxy_support",
            "missing_c1_image_support_in_fixed_canal",
            True,
            MappingProxyType(zero_diagnostics),
            failure_masks,
        )

    frozen = values["frozen_support"]
    candidate = values["candidate_support"]
    retention_floor = values.get("identity_retention_floor", frozen)
    supported = roi & (frozen > 0)
    deficit = (retention_floor - candidate).clamp_min(0.0)
    regression = supported & (candidate < retention_floor - float(tolerance))
    gain = roi & ~supported & (candidate > 0)
    zero_diagnostics["support_regression_voxel_count"] = int(regression.sum().item())
    zero_diagnostics["dynamic_support_gain_voxel_count"] = int(gain.sum().item())
    max_candidate_deficit = float(
        deficit[supported].max().item() if bool(supported.any()) else 0.0
    )
    zero_diagnostics["max_support_deficit"] = max_candidate_deficit
    zero_diagnostics["max_candidate_deficit_below_identity_floor"] = (
        max_candidate_deficit
    )
    if bool(regression.any()):
        return ZeroProxySupportResult(
            "failed_zero_proxy_support",
            "frozen_supported_dose_support_regressed",
            True,
            MappingProxyType(zero_diagnostics),
            failure_masks,
        )
    return ZeroProxySupportResult(
        "passed", None, False, MappingProxyType(zero_diagnostics), failure_masks
    )


def validate_zero_proxy_level_state(
    *,
    level_inputs: ZeroProxyLevelInputs,
    velocity: torch.Tensor,
    phi: torch.Tensor,
    transform_validity: torch.Tensor,
    chunk_depth: int | None = None,
    include_failure_masks: bool = False,
) -> ZeroProxySupportResult:
    """Stream all fixed-canal checks for one already-integrated level state.

    On the opt-in path, local support failures are assembled into full-grid
    CPU boolean arrays in native ZYX voxel order. Numerical failures detected
    before sampling return no masks because support checks were not evaluated.
    """

    fixed_canal = level_inputs.canal_mask > 0
    fixed_canal_count = int(fixed_canal.sum().item())
    frozen_supported_count = int(
        (fixed_canal & (level_inputs.frozen_support > 0)).sum().item()
    )

    nonfinite_velocity_components = int((~torch.isfinite(velocity)).sum().item())
    if nonfinite_velocity_components:
        diagnostics: dict[str, int | float] = {
            "fixed_canal_voxel_count": fixed_canal_count,
            "frozen_supported_voxel_count": frozen_supported_count,
            "invalid_mapping_voxel_count": 0,
            "out_of_domain_voxel_count": 0,
            "missing_image_support_voxel_count": 0,
            "support_regression_voxel_count": 0,
            "dynamic_support_gain_voxel_count": 0,
            "max_support_deficit": 0.0,
            "max_candidate_deficit_below_identity_floor": 0.0,
            "nonfinite_velocity_component_count": nonfinite_velocity_components,
            **dict(level_inputs.identity_calibration_diagnostics),
        }
        return ZeroProxySupportResult(
            "failed_nonfinite",
            "candidate_velocity_must_be_finite_globally",
            False,
            MappingProxyType(diagnostics),
        )

    finite_phi = torch.isfinite(phi).all(dim=-1)
    validity = torch.as_tensor(
        transform_validity, device=finite_phi.device, dtype=torch.bool
    )
    if tuple(validity.shape) == tuple(finite_phi.shape):
        nonfinite_valid_transform = validity & ~finite_phi
        nonfinite_valid_transform_count = int(
            nonfinite_valid_transform.sum().item()
        )
        if nonfinite_valid_transform_count:
            invalid_mapping_count = int(
                (fixed_canal.to(device=validity.device) & ~validity).sum().item()
            )
            diagnostics = {
                "fixed_canal_voxel_count": fixed_canal_count,
                "frozen_supported_voxel_count": frozen_supported_count,
                "invalid_mapping_voxel_count": invalid_mapping_count,
                "out_of_domain_voxel_count": 0,
                "missing_image_support_voxel_count": 0,
                "support_regression_voxel_count": 0,
                "dynamic_support_gain_voxel_count": 0,
                "max_support_deficit": 0.0,
                "max_candidate_deficit_below_identity_floor": 0.0,
                "nonfinite_valid_transform_voxel_count": (
                    nonfinite_valid_transform_count
                ),
                **dict(level_inputs.identity_calibration_diagnostics),
            }
            return ZeroProxySupportResult(
                "failed_nonfinite",
                "residual_transform_must_be_finite_where_mapping_valid",
                False,
                MappingProxyType(diagnostics),
            )

    requirements = Stage2FieldRequirements(
        moving_fields=frozenset({"D_RS", "C_D_RS", "C_I_RS"}),
        host_moving_fields=frozenset({"D_RS", "C_D_RS", "C_I_RS"}),
        needs_transform=True,
    )
    provider = LazyStage2FieldContext(
        level_inputs.bundle,
        velocity,
        level_inputs.geometry,
        0,
        requirements,
        chunk_depth=chunk_depth,
        precomputed_transform=(phi, transform_validity),
    )
    mask_names = (
        "invalid_residual_mapping",
        "residual_out_of_domain",
        "missing_c1_image_support",
        "frozen_supported_cd_regression",
    ) + (("raw_supported_left_source_grid",) if level_inputs.raw_support_runtime is not None else ())
    failure_masks: dict[str, torch.Tensor] | None = (
        {
            name: torch.zeros(
                level_inputs.geometry.shape_zyx, dtype=torch.bool, device="cpu"
            )
            for name in mask_names
        }
        if include_failure_masks
        else None
    )
    totals: dict[str, int | float] = {
        "fixed_canal_voxel_count": 0,
        "frozen_supported_voxel_count": 0,
        "invalid_mapping_voxel_count": 0,
        "out_of_domain_voxel_count": 0,
        "missing_image_support_voxel_count": 0,
        "support_regression_voxel_count": 0,
        "dynamic_support_gain_voxel_count": 0,
        "max_support_deficit": 0.0,
        "max_candidate_deficit_below_identity_floor": 0.0,
        **dict(level_inputs.identity_calibration_diagnostics),
    }
    if level_inputs.raw_support_runtime is not None:
        if level_inputs.raw_supported_mask is None or level_inputs.raw_identity_distance_mm is None:
            raise ValueError("raw source support contract is incomplete")
        totals.update({
            "raw_supported_left_source_grid_count": 0,
            "raw_source_invalid_registration_count": 0,
            "raw_source_max_outside_mm": 0.0,
        })
    priority = {
        "passed": 0,
        "failed_zero_proxy_support": 1,
        "failed_nonfinite": 2,
    }
    status = "passed"
    reason = None
    raw_cursor = 0
    try:
        saw_chunk = False
        for core, _halo, fields, core_validity in provider.moving_chunks(
            ("D_RS", "C_D_RS", "C_I_RS"), chunk_z=chunk_depth
        ):
            saw_chunk = True
            if not bool((level_inputs.canal_mask[core] > 0).any()):
                continue
            part = validate_zero_proxy_support(
                canal_mask=level_inputs.canal_mask[core],
                frozen_support=level_inputs.frozen_support[core],
                warped_dose=fields["D_RS"],
                candidate_support=fields["C_D_RS"],
                candidate_image_support=fields["C_I_RS"],
                residual_mapping_validity=core_validity,
                residual_transform=phi[0, core],
                geometry=level_inputs.geometry,
                identity_retention_floor=level_inputs.identity_retention_floor[core],
                include_failure_masks=include_failure_masks,
            )
            if failure_masks is not None and part.failure_masks is not None:
                for name, mask in part.failure_masks.items():
                    failure_masks[name][core] = mask
            raw_part = None
            if level_inputs.raw_support_runtime is not None:
                raw_baseline = level_inputs.raw_supported_mask[core]
                count = int(raw_baseline.sum().item())
                distance = level_inputs.raw_identity_distance_mm[
                    raw_cursor:raw_cursor + count
                ]
                raw_cursor += count
                raw_part = direct_raw_support_failure_mask(
                    runtime=level_inputs.raw_support_runtime,
                    candidate_phi=phi[0, core],
                    baseline_raw_supported=raw_baseline,
                    identity_distance_mm=distance,
                )
                totals["raw_supported_left_source_grid_count"] += raw_part.failed_count
                totals["raw_source_invalid_registration_count"] += (
                    raw_part.invalid_registration_count
                )
                totals["raw_source_max_outside_mm"] = max(
                    float(totals["raw_source_max_outside_mm"]),
                    raw_part.maximum_outside_mm,
                )
                if failure_masks is not None:
                    failure_masks["raw_supported_left_source_grid"][core] = (
                        raw_part.failure_mask
                    )
            for key, value in part.diagnostics.items():
                if key in {
                    "max_support_deficit",
                    "max_candidate_deficit_below_identity_floor",
                }:
                    totals[key] = max(float(totals[key]), float(value))
                else:
                    totals[key] = int(totals[key]) + int(value)
            if priority[part.status] > priority[status]:
                status, reason = part.status, part.reason
            if raw_part is not None and raw_part.failed_count and priority[
                "failed_zero_proxy_support"
            ] > priority[status]:
                status, reason = (
                    "failed_zero_proxy_support",
                    "raw_supported_source_dose_support_regressed",
                )
        if not saw_chunk:
            return ZeroProxySupportResult(
                "failed_zero_proxy_support",
                "zero-proxy residual stream was empty",
                False,
                MappingProxyType(totals),
                MappingProxyType(failure_masks) if failure_masks is not None else None,
            )
        if totals["fixed_canal_voxel_count"] == 0:
            return ZeroProxySupportResult(
                "failed_zero_proxy_support",
                "fixed M2 SpinalCanal is empty across streamed level",
                False,
                MappingProxyType(totals),
                MappingProxyType(failure_masks) if failure_masks is not None else None,
            )
        if level_inputs.raw_support_runtime is not None and raw_cursor != int(
            level_inputs.raw_identity_distance_mm.numel()
        ):
            raise ValueError("raw support calibration did not cover all canal nodes")
    finally:
        provider.release()
    return ZeroProxySupportResult(
        status,
        reason,
        status == "failed_zero_proxy_support",
        MappingProxyType(totals),
        MappingProxyType(failure_masks) if failure_masks is not None else None,
    )


__all__ = [
    "ZERO_PROXY_SUPPORT_POLICY_ID",
    "ZERO_PROXY_SUPPORT_TOLERANCE",
    "ZERO_PROXY_INVALID_MAPPING_CLASSIFICATION",
    "ZERO_PROXY_NONFINITE_VELOCITY_CLASSIFICATION",
    "ZERO_PROXY_NONFINITE_VALID_TRANSFORM_CLASSIFICATION",
    "ZERO_PROXY_DOSE_GRADIENT_PROJECTION",
    "ZERO_PROXY_MAPPING_GUARD_STAGES",
    "ZeroProxyLevelInputs",
    "ZeroProxySupportResult",
    "objective_uses_zero_proxy_schema",
    "prepare_zero_proxy_level_inputs",
    "project_dose_gradient",
    "validate_zero_proxy_level_state",
    "validate_zero_proxy_support",
]
