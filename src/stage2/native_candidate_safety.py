"""Exact, graph-free native-grid pre-acceptance safety checks.

The immutable frozen-support and FOV inputs are prepared once per run. Each
candidate still takes the production physical velocity transfer and full-grid
SVF integration/Jacobian path; no native transform is cropped or approximated.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import torch

from src.stage1.geometry import SpatialGeometry, same_grid
from src.stage2.anatomy_fov import (
    anatomy_fov_assessment,
    anatomy_fov_metrics,
    identity_residual_validity,
    residual_pull_centers_in_fov,
    resolve_clinical_roi_masks,
)
from src.stage2.jacobian import physical_pull_jacobian
from src.confidence.memory_bounded import trim_own_working_set
from src.stage2.native_memory import (
    exp_svf_chunked_cpu,
    identity_residual_validity_chunked,
    jacobian_fold_counts_chunked,
    residual_pull_centers_in_fov_chunked_cpu,
)
from src.stage2.pyramid import resample_scalar, transfer_velocity
from src.stage2.svf import exp_svf
from src.stage2.zero_proxy_safety import (
    ZeroProxyLevelInputs,
    ZeroProxySupportResult,
    prepare_zero_proxy_level_inputs,
    validate_zero_proxy_level_state,
)


@dataclass(frozen=True)
class NativeCandidateContext:
    """Run-static, native-grid inputs reused across candidate checks."""

    source_geometry: SpatialGeometry
    native_geometry: SpatialGeometry
    run_config: Any
    zero_proxy_inputs: ZeroProxyLevelInputs | None
    zero_proxy_preparation_error: str | None
    clinical_rois_native: Mapping[str, torch.Tensor] | None
    clinical_union_native: torch.Tensor | None
    identity_fov_validity: torch.Tensor | None
    anatomy_fov_preparation_error: str | None
    memory_chunk_depth: int | None = None


@dataclass(frozen=True)
class NativeCandidateSafetyResult:
    status: str
    reason: str | None
    retryable: bool
    diagnostics: Mapping[str, Any]
    failure_masks: Mapping[str, torch.Tensor] | None = None

    @property
    def passed(self) -> bool:
        return self.status == "passed"


def _field(inputs: Any, name: str) -> Any:
    return inputs.get(name) if isinstance(inputs, Mapping) else getattr(inputs, name, None)


def _failure(
    status: str,
    reason: str,
    *,
    retryable: bool = False,
    diagnostics: Mapping[str, Any] | None = None,
) -> NativeCandidateSafetyResult:
    return NativeCandidateSafetyResult(
        status=status,
        reason=reason,
        retryable=retryable,
        diagnostics=MappingProxyType(dict(diagnostics or {})),
    )


def _fov_source_geometry(inputs: Any) -> SpatialGeometry | None:
    candidate = (
        _field(inputs, "fixed_geometry")
        or _field(inputs, "geometry")
        or getattr(_field(inputs, "I2"), "geometry", None)
    )
    return candidate if isinstance(candidate, SpatialGeometry) else None


def _prepare_native_fov(
    *,
    inputs: Any,
    source_geometry: SpatialGeometry,
    native_geometry: SpatialGeometry,
    run_config: Any,
    memory_chunk_depth: int | None = None,
) -> tuple[Mapping[str, torch.Tensor] | None, torch.Tensor | None, torch.Tensor | None, str | None]:
    config = getattr(run_config, "anatomy_fov", None)
    if config is None:
        return None, None, None, None
    try:
        names = getattr(run_config, "anatomy_fov_clinical_rois", None)
        source_rois, _used = resolve_clinical_roi_masks(
            _field(inputs, "M2"),
            names,
            occupancy_threshold=config.occupancy_threshold,
        )
        roi_source_geometry = _fov_source_geometry(inputs)
        native_rois: dict[str, torch.Tensor] = {}
        same_native_grid = roi_source_geometry is None or same_grid(
            roi_source_geometry, native_geometry
        )
        for name, mask in source_rois.items():
            if same_native_grid:
                native_rois[str(name)] = mask.detach()
            else:
                value = mask.to(dtype=torch.float32, device="cpu")
                value = resample_scalar(
                    value,
                    roi_source_geometry,
                    native_geometry,
                    mode="nearest",
                )
                native_rois[str(name)] = (value >= config.occupancy_threshold).detach()
        if not native_rois or not any(bool(mask.any()) for mask in native_rois.values()):
            raise ValueError("configured C2 clinical ROI union is empty at native resolution")
        union = torch.zeros_like(next(iter(native_rois.values())), dtype=torch.bool)
        for mask in native_rois.values():
            union.logical_or_(mask)
        if memory_chunk_depth is not None:
            # All per-ROI masks and the exact union are now materialized.
            # Identity-FOV validity does not read their source pages.
            trim_own_working_set()
        if memory_chunk_depth is None:
            identity = identity_residual_validity(
                native_geometry, dtype=torch.float32, device="cpu"
            )[0].detach()
        else:
            identity = identity_residual_validity_chunked(
                native_geometry, chunk_depth=memory_chunk_depth,
                dtype=torch.float32, device="cpu",
            )[0].detach()
        return MappingProxyType(native_rois), union.detach(), identity, None
    except (AttributeError, TypeError, ValueError, RuntimeError, KeyError) as exc:
        return None, None, None, str(exc)


def prepare_native_candidate_context(
    *,
    inputs: Any,
    source_geometry: SpatialGeometry,
    native_geometry: SpatialGeometry,
    run_config: Any,
) -> NativeCandidateContext:
    """Cache immutable native support/FOV inputs for repeated candidate checks.

    Preparation is read-only. Static dose/support inputs are bound with the
    same native-grid calibration helper used by finalization and then retained
    on CPU for streamed checks. Invalid mandatory inputs are recorded so each
    candidate fails closed with the corresponding safety status.
    """

    if not isinstance(source_geometry, SpatialGeometry) or not isinstance(
        native_geometry, SpatialGeometry
    ):
        raise TypeError("source_geometry and native_geometry must be SpatialGeometry")
    squaring_steps = getattr(run_config, "squaring_steps", None)
    if (
        run_config is None
        or not isinstance(squaring_steps, int)
        or isinstance(squaring_steps, bool)
        or squaring_steps < 0
    ):
        raise TypeError("run_config must provide integer squaring_steps")
    if (
        getattr(run_config, "image_boundary_constraint_provenance", None) is not None
        or getattr(run_config, "image_boundary_constraint", None) is not None
    ):
        raise ValueError(
            "native candidate validation does not support image-boundary constraints; "
            "native parameterization parity cannot be guaranteed"
        )
    memory_chunk_depth = (
        8 if getattr(run_config, "local_safe_update_policy", None) is not None
        else None
    )
    zero_inputs = None
    zero_error = None
    try:
        zero_inputs = prepare_zero_proxy_level_inputs(
            inputs=inputs,
            source_geometry=source_geometry,
            target_geometry=native_geometry,
            projection_device="cpu",
            squaring_steps=int(run_config.squaring_steps),
            velocity_dtype=torch.float32,
            memory_chunk_depth=memory_chunk_depth,
        )
    except Exception as exc:  # Fail closed like native finalization.
        zero_error = str(exc)
    if memory_chunk_depth is not None:
        trim_own_working_set()
    rois, union, identity, fov_error = _prepare_native_fov(
        inputs=inputs,
        source_geometry=source_geometry,
        native_geometry=native_geometry,
        run_config=run_config,
        memory_chunk_depth=memory_chunk_depth,
    )
    if memory_chunk_depth is not None:
        trim_own_working_set()
    return NativeCandidateContext(
        source_geometry=source_geometry,
        native_geometry=native_geometry,
        run_config=run_config,
        zero_proxy_inputs=zero_inputs,
        zero_proxy_preparation_error=zero_error,
        clinical_rois_native=rois,
        clinical_union_native=union,
        identity_fov_validity=identity,
        anatomy_fov_preparation_error=fov_error,
        memory_chunk_depth=memory_chunk_depth,
    )


def _fov_report(
    *, context: NativeCandidateContext, native_velocity: torch.Tensor
) -> tuple[str | None, str | None, Mapping[str, Any] | None]:
    config = getattr(context.run_config, "anatomy_fov", None)
    if config is None:
        return None, None, None
    if context.anatomy_fov_preparation_error is not None:
        return (
            "failed_anatomy_fov",
            context.anatomy_fov_preparation_error,
            None,
        )
    if (
        context.clinical_rois_native is None
        or context.clinical_union_native is None
        or context.identity_fov_validity is None
    ):
        return "failed_anatomy_fov", "native clinical FOV inputs were not prepared", None
    try:
        if context.memory_chunk_depth is None:
            candidate_valid = residual_pull_centers_in_fov(
                native_velocity,
                context.native_geometry,
                squaring_steps=int(context.run_config.squaring_steps),
            )[0].to(device="cpu")
        else:
            candidate_valid = residual_pull_centers_in_fov_chunked_cpu(
                native_velocity, context.native_geometry,
                squaring_steps=int(context.run_config.squaring_steps),
                chunk_depth=context.memory_chunk_depth,
            )[0].to(device="cpu")
        metrics = anatomy_fov_metrics(
            context.clinical_union_native,
            context.identity_fov_validity,
            candidate_valid,
            occupancy_threshold=config.occupancy_threshold,
        )
        metrics["per_roi"] = {
            name: anatomy_fov_metrics(
                mask,
                context.identity_fov_validity,
                candidate_valid,
                occupancy_threshold=config.occupancy_threshold,
            )
            for name, mask in context.clinical_rois_native.items()
        }
        status, reason, would_violate, strict_reason = anatomy_fov_assessment(
            metrics, config
        )
        report = dict(metrics)
        report.update(
            {
                "enforcement_mode": config.enforcement_mode,
                "status": "failed" if status is not None else (
                    "monitored_exceedance"
                    if would_violate
                    else "within_strict_policy_thresholds"
                ),
                "would_violate_strict_policy": bool(would_violate),
                "strict_policy_reason": strict_reason,
            }
        )
        return status, reason, MappingProxyType(report)
    except FloatingPointError as exc:
        return "failed_nonfinite", f"native anatomy-FOV transform validation: {exc}", None
    except (AttributeError, TypeError, ValueError, RuntimeError, KeyError) as exc:
        return "failed_anatomy_fov", f"native anatomy-FOV metrics invalid: {exc}", None


def validate_native_candidate(
    *,
    context: NativeCandidateContext,
    active_velocity: torch.Tensor,
    active_geometry: SpatialGeometry,
    include_failure_masks: bool = False,
) -> NativeCandidateSafetyResult:
    """Validate one active-grid candidate at exact native resolution.

    The check is inference-only and returns scalar/mapping diagnostics, never
    candidate-sized tensors. Jacobian and zero-proxy checks use the full native
    volume. Anatomy-FOV uses the existing separately composed, report-only
    semantics and fails closed on malformed inputs/metrics.
    """

    if not isinstance(context, NativeCandidateContext):
        raise TypeError("context must be NativeCandidateContext")
    if not isinstance(active_geometry, SpatialGeometry):
        raise TypeError("active_geometry must be SpatialGeometry")
    if type(include_failure_masks) is not bool:
        raise TypeError("include_failure_masks must be a bool")
    if context.zero_proxy_preparation_error is not None:
        return _failure(
            "failed_zero_proxy_support",
            context.zero_proxy_preparation_error,
        )
    if context.zero_proxy_inputs is None:
        return _failure("failed_zero_proxy_support", "native zero-proxy inputs are unavailable")

    try:
        velocity = torch.as_tensor(active_velocity)
        if velocity.ndim == 4:
            velocity = velocity.unsqueeze(0)
        if (
            velocity.ndim != 5
            or velocity.shape[0] != 1
            or velocity.shape[1] != 3
            or tuple(velocity.shape[2:]) != active_geometry.shape_zyx
            or velocity.is_complex()
            or not velocity.is_floating_point()
        ):
            return _failure(
                "failed_nonfinite",
                "candidate velocity must be one real floating N,3,Z,Y,X field on active_geometry",
            )
        with torch.inference_mode():
            velocity = velocity.detach()
            if not bool(torch.isfinite(velocity).all()):
                return _failure(
                    "failed_nonfinite", "candidate velocity contains nonfinite components"
                )
            native_geometry = context.native_geometry
            if same_grid(active_geometry, native_geometry):
                native_velocity = velocity
            else:
                native_velocity = transfer_velocity(
                    velocity, active_geometry, native_geometry
                )
            if tuple(native_velocity.shape) != (1, 3, *native_geometry.shape_zyx):
                return _failure(
                    "failed_nonfinite", "transferred native velocity has an invalid shape"
                )
            native_velocity = native_velocity.detach().to(dtype=torch.float32)
            if not bool(torch.isfinite(native_velocity).all()):
                return _failure(
                    "failed_nonfinite", "transferred native velocity contains nonfinite components"
                )

            if context.memory_chunk_depth is None:
                phi, transform_validity = exp_svf(
                    native_velocity, native_geometry,
                    squaring_steps=int(context.run_config.squaring_steps),
                )
            else:
                phi, transform_validity = exp_svf_chunked_cpu(
                    native_velocity, native_geometry,
                    squaring_steps=int(context.run_config.squaring_steps),
                    chunk_depth=context.memory_chunk_depth,
                )
            if not bool(transform_validity.any()) or not bool(
                torch.isfinite(phi[transform_validity]).all()
            ):
                del phi, transform_validity, native_velocity
                return _failure(
                    "failed_nonfinite", "native SVF transform is empty or nonfinite on valid support"
                )
            if context.memory_chunk_depth is None:
                det, jacobian_validity = physical_pull_jacobian(
                    phi, native_geometry, validity=transform_validity
                )
                jacobian_valid_count = int(jacobian_validity.sum().item())
                jacobian_finite = bool(torch.isfinite(det[jacobian_validity]).all())
                fold_count = int((det[jacobian_validity] <= 0).sum().item())
                del det, jacobian_validity
            else:
                counts = jacobian_fold_counts_chunked(
                    phi, transform_validity, native_geometry,
                    chunk_depth=context.memory_chunk_depth,
                )
                jacobian_valid_count = counts.valid_count
                jacobian_finite = counts.finite_on_valid
                fold_count = counts.fold_count
            if not jacobian_valid_count or not jacobian_finite:
                del phi, transform_validity, native_velocity
                return _failure(
                    "failed_nonfinite", "native Jacobian support is empty or nonfinite"
                )
            if fold_count:
                del phi, transform_validity, native_velocity
                return _failure(
                    "failed_folding",
                    "non-positive native Jacobian determinant",
                    diagnostics={
                        "native_jacobian_valid_count": jacobian_valid_count,
                        "native_jacobian_fold_count": fold_count,
                    },
                )

            zero_report: ZeroProxySupportResult = validate_zero_proxy_level_state(
                level_inputs=context.zero_proxy_inputs,
                velocity=native_velocity,
                phi=phi,
                transform_validity=transform_validity,
                chunk_depth=context.memory_chunk_depth,
                include_failure_masks=include_failure_masks,
            )
            del phi, transform_validity
            diagnostics: dict[str, Any] = {
                "native_jacobian_valid_count": jacobian_valid_count,
                "native_jacobian_fold_count": fold_count,
                "zero_proxy_status": zero_report.status,
                "zero_proxy_reason": zero_report.reason,
                "zero_proxy_retryable": bool(zero_report.retryable),
                "zero_proxy_diagnostics": dict(zero_report.diagnostics),
            }
            if context.anatomy_fov_preparation_error is not None:
                del native_velocity
                return _failure(
                    "failed_anatomy_fov",
                    context.anatomy_fov_preparation_error,
                    diagnostics=diagnostics,
                )
            if not zero_report.passed:
                del native_velocity
                return NativeCandidateSafetyResult(
                    status=zero_report.status,
                    reason=zero_report.reason,
                    retryable=bool(zero_report.retryable),
                    diagnostics=MappingProxyType(diagnostics),
                    failure_masks=zero_report.failure_masks,
                )
            fov_status, fov_reason, fov_report = _fov_report(
                context=context, native_velocity=native_velocity
            )
            del native_velocity
            if fov_report is not None:
                diagnostics["anatomy_fov"] = dict(fov_report)
            if fov_status is not None:
                return NativeCandidateSafetyResult(
                    status=fov_status,
                    reason=fov_reason,
                    retryable=False,
                    diagnostics=MappingProxyType(diagnostics),
                    failure_masks=zero_report.failure_masks,
                )
            return NativeCandidateSafetyResult(
                status="passed",
                reason=None,
                retryable=False,
                diagnostics=MappingProxyType(diagnostics),
                failure_masks=zero_report.failure_masks,
            )
    except FloatingPointError as exc:
        return _failure("failed_nonfinite", str(exc))
    except (TypeError, ValueError, RuntimeError, KeyError) as exc:
        return _failure("failed_nonfinite", f"native candidate validation failed: {exc}")


__all__ = [
    "NativeCandidateContext",
    "NativeCandidateSafetyResult",
    "prepare_native_candidate_context",
    "validate_native_candidate",
]
