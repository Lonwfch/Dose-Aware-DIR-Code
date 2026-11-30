"""Native-capable objective bridge for the separate displacement experiment.

Shared loss components retain their mathematics and fixed support convention.
Their historical `velocity` provider attribute carries u only in this explicit
adapter, so inherited physical smoothness is applied to displacement. No SVF
integration is invoked. Dense scientific gradients are bridged to the small
coefficient graph once after sequential term backward.
"""
from __future__ import annotations

import gc
import time
from typing import Any
import torch

from src.losses.objective import _detach_diagnostic, _extract_loss
from src.stage1.geometry import SpatialGeometry
from src.losses.ct_similarity import CTLossConfig, ConfidenceWeightedCTLoss
from src.stage2.lazy_context import (
    FrozenConfidenceCache,
    LazyStage2FieldContext,
    materialize_stage2_bundle,
)
from src.stage2.parameterized_resampler import make_bounded_parameterized_scalar_resampler
from src.stage2.parameterized_displacement import displacement_to_pull, identity_pull_validity
from src.stage2.anatomy_fov import (
    CLINICAL_FOV_BOUNDARY_POLICY_IMAGE_FACE_REPORT_ONLY_V1,
    CLINICAL_FOV_BOUNDARY_POLICY_MONITOR_REPORT_ONLY_V1,
    CLINICAL_FOV_BOUNDARY_POLICY_STRICT_V1,
    anatomy_fov_assessment,
    anatomy_fov_metrics,
)
from src.stage2.displacement_jacobian import DisplacementFieldContext, chunked_displacement_jacobian


def displacement_objective_gradient(*, parameterization, geometry: SpatialGeometry,
    inputs: Any, frozen_confidence: Any, objective: Any,
    confidence_cache: FrozenConfidenceCache, chunk_depth: int = 8, resample_scalar_field=None,
    ct_backward_policy: str = "original", phase_callback=None,
    dose_sampling_policy: str = "original", resource_check=None,
    residual_boundary_policy: str = "strict_v1",
    boundary_policy_context=None,
) -> tuple[float, torch.Tensor, dict]:
    """Evaluate unchanged losses and analytic control gradients.

    ``stream_replay_v1`` changes only the first-order backward for the exact
    original streamed CT component. All other objective factories retain their
    ordinary path. The default remains the original autograd implementation.
    """
    if type(ct_backward_policy) is not str or ct_backward_policy not in {
        "original", "stream_replay_v1"
    }:
        raise ValueError("ct_backward_policy must be 'original' or 'stream_replay_v1'")
    if phase_callback is not None and not callable(phase_callback):
        raise TypeError("phase_callback must be callable or None")
    if dose_sampling_policy not in {"original", "full_geometry_source_v1"}:
        raise ValueError("unsupported displacement dose sampling policy")
    if resource_check is not None and not callable(resource_check):
        raise TypeError("resource_check must be callable or None")
    if type(residual_boundary_policy) is not str or residual_boundary_policy not in {
        "strict_v1", "image_face_report_only_v1"
    }:
        raise ValueError("unsupported residual boundary policy")
    if residual_boundary_policy == "image_face_report_only_v1" and not callable(resource_check):
        raise ValueError("image-face report policy requires the original resource check")
    if residual_boundary_policy == "strict_v1" and boundary_policy_context is not None:
        raise ValueError("strict residual policy does not accept a boundary-policy context")
    ct_replay = None
    if ct_backward_policy == "stream_replay_v1":
        if "ct" not in objective.components:
            raise ValueError("stream_replay_v1 requires an active original CT component")
        ct_component = objective.components["ct"]
        if (type(ct_component) is not ConfidenceWeightedCTLoss
                or type(ct_component.config) is not CTLossConfig
                or float(objective.weights.lambda_CT) <= 0):
            raise TypeError("stream_replay_v1 requires the exact active original CT loss")
        from tools.parameterized_displacement_v1 import ct_replay_v1 as ct_replay

    started = time.perf_counter()
    def phase(name: str, event: str) -> None:
        if phase_callback is not None:
            phase_callback(name, event)

    parameterization.coefficients.grad = None
    phase("field_sampling", "start")
    field_graph = parameterization.field_at_geometry(geometry)
    field_leaf = field_graph.detach().requires_grad_(True)
    phase("field_sampling", "complete")
    objective.bind_stage2_geometry(geometry)
    if resample_scalar_field is None:
        resample_scalar_field = make_bounded_parameterized_scalar_resampler(after_slab=lambda: None)
    source_geometry = getattr(inputs, "fixed_geometry", None)
    if source_geometry is None:
        source_geometry = inputs.get("geometry") if isinstance(inputs, dict) else inputs.I2.geometry

    active_factory = None

    def provider(requirements, value=None):
        u = field_leaf if value is None else value
        phase("provider", "create_start")
        bundle = materialize_stage2_bundle(inputs, frozen_confidence, source_geometry,
            geometry, torch.float32, u.device, requirements,
            frozen_confidence_cache=confidence_cache,
            resample_scalar_field=resample_scalar_field)
        phase("materialize", "complete")
        transform = displacement_to_pull(u, geometry) if requirements.needs_transform else None
        if requirements.needs_transform:
            phase("transform", "complete")
        context_type = (
            LazyStage2FieldContext
            if ct_backward_policy == "stream_replay_v1" and active_factory is not None
            and active_factory.term_name == "ct"
            else DisplacementFieldContext
        )
        context_options = ({"dose_sampling_policy": dose_sampling_policy, "resource_check": resource_check}
                           if context_type is DisplacementFieldContext else {})
        if (context_type is DisplacementFieldContext
                and residual_boundary_policy == "image_face_report_only_v1"):
            from src.stage2.image_face_boundary_policy_v1 import ImageFaceBoundaryPolicyContextV1
            policy_context = boundary_policy_context
            if policy_context is None:
                policy_context = ImageFaceBoundaryPolicyContextV1(
                    parameterization, geometry, resource_check
                )
            elif type(policy_context) is not ImageFaceBoundaryPolicyContextV1:
                raise TypeError("image-face report objective requires its original typed context")
            policy_context.assert_bound_v1(parameterization, geometry)
            if policy_context.resource_check is not resource_check:
                raise ValueError("image-face report objective resource binding differs")
            context_options["boundary_policy_context"] = policy_context
        context = context_type(bundle, u, geometry, 0, requirements,
            chunk_depth=chunk_depth, planning_optimizer_state_bytes=0,
            precomputed_transform=transform, **context_options)
        if phase_callback is not None:
            original_release = context.release
            current_factory = active_factory
            current_name = current_factory.term_name if current_factory is not None else "provider"

            def tracked_release():
                try:
                    if (current_factory is not None
                            and current_factory.state.get("last_weighted") is not None):
                        phase(current_name, "forward")
                finally:
                    try:
                        original_release()
                    finally:
                        try:
                            phase(current_name, "provider_release")
                        finally:
                            # Break the temporary instance-method cycle after
                            # the real release has run.
                            del context.release

            context.release = tracked_release
        try:
            phase("provider", "created")
        except BaseException:
            context.release()
            raise
        return context

    factories = objective.active_term_factories(provider, velocity=field_leaf, checkpoint_terms=False)
    if not factories: raise ValueError("no active displacement objective")
    total = 0.0; raw = {}; weighted = {}; diagnostics = {}; term_seconds = {}
    with torch.autocast(device_type=field_leaf.device.type, enabled=False):
        for factory in factories:
            active_factory = factory
            name = factory.term_name
            term_start = time.perf_counter()
            phase(name, "forward_start")
            if ct_backward_policy == "stream_replay_v1" and name == "ct":
                if factory.requirements.needs_transform is not True:
                    raise TypeError("stream_replay_v1 requires the original CT transform dependency")
                context = provider(factory.requirements, field_leaf)
                try:
                    component = objective.components["ct"]
                    arguments = component.stage2_inputs(context)
                    if (type(arguments) is not dict
                            or set(arguments) != {
                                "I_final_chunks", "I2", "W_CT", "C_safe", "geometry"
                            }):
                        raise TypeError("stream_replay_v1 CT input contract differs")
                    result = ct_replay.ct_loss_with_rematerialized_backward(
                        component,
                        arguments["I_final_chunks"],
                        arguments["I2"],
                        arguments["W_CT"],
                        arguments["C_safe"],
                        arguments["geometry"],
                    )
                    raw_loss, extra = _extract_loss(result)
                    if raw_loss.ndim != 0:
                        raise ValueError("loss term must be scalar")
                    weighted_loss = raw_loss * float(objective.weights.lambda_CT)
                    factory.state["last_raw"] = raw_loss.detach()
                    factory.state["last_weighted"] = weighted_loss.detach()
                    factory.state["diagnostics"] = _detach_diagnostic(extra)
                    value = weighted_loss
                finally:
                    context.release()
                del context
            else:
                value = factory()
            if value.ndim or not bool(torch.isfinite(value)) or not value.requires_grad:
                raise FloatingPointError("nonfinite or disconnected displacement objective")
            phase(name, "backward_start")
            value.backward()
            phase(name, "backward")
            total += float(value.detach())
            raw[name] = float(factory.state["last_raw"])
            weighted[name] = float(factory.state["last_weighted"])
            diagnostics[name] = factory.state["diagnostics"]
            term_seconds[name] = time.perf_counter() - term_start
            if ct_backward_policy == "stream_replay_v1" and name == "ct":
                # The state/report now owns only detached scalars and copied
                # diagnostics. Drop the streamed inputs and one-term graph
                # before constructing the next objective term's provider.
                del arguments, result, raw_loss, weighted_loss, extra, component
            del value
        if field_leaf.grad is None or not bool(torch.isfinite(field_leaf.grad).all()):
            raise FloatingPointError("nonfinite displacement field gradient")
        phase("control_vjp", "start")
        field_graph.backward(field_leaf.grad)
        phase("control_vjp", "complete")
    gradient = parameterization.coefficients.grad
    if gradient is None or not bool(torch.isfinite(gradient).all()):
        raise FloatingPointError("nonfinite displacement coefficient gradient")
    result_gradient = gradient.detach().clone()
    field_device_type = field_leaf.device.type
    # The last factory closes over the provider, and the provider closes over
    # active_factory and the dense field leaf. Drop every external cycle root
    # before collection so the returned update does not carry a previous
    # objective's full-resolution field and gradient into the next call.
    del field_leaf, field_graph, gradient, factories, factory, active_factory, provider
    gc.collect()
    if ct_backward_policy == "stream_replay_v1" and field_device_type == "cuda":
        # Only release unoccupied allocator blocks at this completed objective
        # boundary. Live confidence/input tensors remain caller-owned.
        torch.cuda.empty_cache()
    phase("objective", "owned_idle_release_complete")
    return total, result_gradient, {"raw": raw, "weighted": weighted, "terms": diagnostics,
        "term_seconds": term_seconds, "gradient_seconds": time.perf_counter() - started,
        "training_formulation": getattr(objective, "p021_training_formulation", "legacy_relative_v1"),
        "regularized_field": "displacement_u_mm", "dose_sampling_policy": dose_sampling_policy,
        "residual_boundary_policy": residual_boundary_policy}


def _residual_domain_failure_examples(u, geometry, loss_mask, validity):
    """Record at most six scalar examples; never serialize patient fields."""
    examples = []
    _, y_size, x_size = geometry.shape_zyx
    direction = u.new_tensor(geometry.direction_xyz)
    spacing = u.new_tensor(geometry.spacing_xyz_mm)
    limits = u.new_tensor((x_size - 1, y_size - 1, geometry.shape_zyx[0] - 1))
    for z in range(geometry.shape_zyx[0]):
        bad = (loss_mask[z] & ~validity[0, z]).reshape(-1)
        for start in range(0, bad.numel(), 65536):
            found = torch.nonzero(bad[start:start + 65536], as_tuple=False).flatten()
            for offset in found[:6 - len(examples)].tolist():
                y, x = divmod(start + offset, x_size)
                raw = u[0, :, z, y, x]
                base = u.new_tensor((x, y, z))
                delta = raw @ direction / spacing
                examples.append({
                    "voxel_zyx": [z, y, x],
                    "u_lps_mm": raw.tolist(),
                    "index_displacement_xyz": delta.tolist(),
                    "continuous_index_xyz": (base + delta).tolist(),
                    "strict_outside_xyz": ((delta < -base) | (delta > limits - base)).tolist(),
                })
                if len(examples) == 6:
                    return examples
    return examples


@torch.no_grad()
def displacement_candidate_safety(*, parameterization, geometry: SpatialGeometry,
    clinical_masks: dict[str, torch.Tensor], anatomy_config,
    folding_policy: str = "reject",
    loss_domain_mask: torch.Tensor | None = None,
    residual_boundary_policy: str = "strict_v1",
    boundary_policy_context=None,
    clinical_fov_boundary_policy: str = CLINICAL_FOV_BOUNDARY_POLICY_STRICT_V1,
    require_exact_residual_validity: bool = False,
) -> tuple[bool, dict]:
    """Check finite mapping/Jacobian and configured anatomy-FOV safety.

    The default preserves the historical strict residual-domain and Jacobian
    checks. Folding ``report_only`` only changes determinant rejection.
    Residual image-face reporting is an independent opt-in. Clinical anatomy
    image-face reporting only waives per-ROI all-face breaches; monitor-report
    mode reports all finite union and per-ROI threshold breaches.
    """
    if type(folding_policy) is not str or folding_policy not in {"reject", "report_only"}:
        raise ValueError("folding_policy must be 'reject' or 'report_only'")
    if type(require_exact_residual_validity) is not bool:
        raise TypeError("require_exact_residual_validity must be boolean")
    if type(residual_boundary_policy) is not str or residual_boundary_policy not in {
        "strict_v1", "image_face_report_only_v1"
    }:
        raise ValueError("unsupported residual boundary policy")
    if type(clinical_fov_boundary_policy) is not str or clinical_fov_boundary_policy not in {
        CLINICAL_FOV_BOUNDARY_POLICY_STRICT_V1,
        CLINICAL_FOV_BOUNDARY_POLICY_IMAGE_FACE_REPORT_ONLY_V1,
        CLINICAL_FOV_BOUNDARY_POLICY_MONITOR_REPORT_ONLY_V1,
    }:
        raise ValueError("unsupported clinical anatomy-FOV boundary policy")
    report_boundary = residual_boundary_policy == "image_face_report_only_v1"
    if report_boundary:
        from src.stage2.image_face_boundary_policy_v1 import ImageFaceBoundaryPolicyContextV1
        if type(boundary_policy_context) is not ImageFaceBoundaryPolicyContextV1:
            raise TypeError("image-face report policy requires its original typed context")
        boundary_policy_context.assert_bound_v1(parameterization, geometry)
    elif boundary_policy_context is not None:
        raise ValueError("strict residual policy does not accept a boundary-policy context")
    expected = {"Heart", "Lung_L", "Lung_R", "SpinalCanal", "esophagus"}
    if set(clinical_masks) != expected:
        raise ValueError("candidate safety requires all five full clinical ROI masks")
    if any(tuple(mask.shape) != geometry.shape_zyx for mask in clinical_masks.values()):
        raise ValueError("clinical masks must match active geometry")
    if loss_domain_mask is not None and (
        not isinstance(loss_domain_mask, torch.Tensor)
        or loss_domain_mask.dtype != torch.bool
        or tuple(loss_domain_mask.shape) != geometry.shape_zyx
    ):
        raise ValueError("full-organ loss domain must be a boolean active-geometry mask")
    u = parameterization.field_at_geometry(geometry)
    finite_field = bool(torch.isfinite(u).all())
    if not finite_field and not report_boundary:
        return False, {"status": "failed_nonfinite", "folding_policy": folding_policy,
            "nonfinite_displacement_present": True,
            "mapping_valid_count": None, "mapping_invalid_count": None,
            "jacobian_valid_count": None, "jacobian_invalid_count": None,
            "jacobian_finite_count": None, "jacobian_nonfinite_count": None,
            "fold_count": None, "negative_determinant_count": None,
            "zero_determinant_count": None, "positive_determinant_count": None,
            "detJ_min": None}
    phi, validity = displacement_to_pull(u, geometry)
    dtype, device = u.dtype, u.device
    mapping_valid_count = int(validity.sum())
    mapping_invalid_count = int(validity.numel() - mapping_valid_count)
    invalid_count = 0
    boundary_audit = None
    if loss_domain_mask is not None:
        if loss_domain_mask.device != device:
            raise ValueError("full-organ loss domain must share the candidate device")
        for z0 in range(0, geometry.shape_zyx[0], 8):
            slab = slice(z0, min(z0 + 8, geometry.shape_zyx[0]))
            invalid_count += int((loss_domain_mask[slab] & ~validity[0, slab]).sum())
        if invalid_count and not report_boundary:
            examples = _residual_domain_failure_examples(u, geometry, loss_domain_mask, validity)
            del u
            return False, {"status": "failed_full_organ_residual_domain",
                "folding_policy": folding_policy,
                "loss_domain_invalid_count": invalid_count,
                "loss_domain_invalid_examples": examples,
                "loss_domain_invalid_examples_truncated": invalid_count > len(examples),
                "loss_domain_invalid_examples_units": "voxel-center xyz indices and physical LPS mm",
                "mapping_valid_count": mapping_valid_count,
                "mapping_invalid_count": mapping_invalid_count,
                "jacobian_valid_count": None, "jacobian_invalid_count": None,
                "jacobian_finite_count": None, "jacobian_nonfinite_count": None,
                "fold_count": None, "negative_determinant_count": None,
                "zero_determinant_count": None, "positive_determinant_count": None,
                "detJ_min": None}
    if report_boundary:
        audit_mask = loss_domain_mask if loss_domain_mask is not None else torch.zeros(
            geometry.shape_zyx, dtype=torch.bool, device=device
        )
        boundary_audit = boundary_policy_context.audit_volume_v1(validity[0], audit_mask)
        if boundary_audit["invalid_residual_voxel_count"] != mapping_invalid_count:
            raise RuntimeError("boundary audit total differs from original full-map validity")
        if boundary_audit["organ_invalid_residual_voxel_count"] != invalid_count:
            raise RuntimeError("boundary audit organ count differs from original strict validity")
    if not finite_field:
        report = {"status": "failed_nonfinite", "folding_policy": folding_policy,
            "nonfinite_displacement_present": True, "mapping_valid_count": mapping_valid_count,
            "mapping_invalid_count": mapping_invalid_count,
            "jacobian_valid_count": None, "jacobian_invalid_count": None,
            "jacobian_finite_count": None, "jacobian_nonfinite_count": None,
            "fold_count": None, "negative_determinant_count": None,
            "zero_determinant_count": None, "positive_determinant_count": None,
            "detJ_min": None,
            "loss_domain_invalid_count": invalid_count if loss_domain_mask is not None else None}
        if report_boundary:
            report.update({"residual_boundary_policy": residual_boundary_policy,
                           "residual_boundary_audit": boundary_audit})
        return False, report
    if require_exact_residual_validity and invalid_count:
        examples = _residual_domain_failure_examples(u, geometry, loss_domain_mask, validity)
        del u
        return False, {
            "status": "failed_full_organ_residual_domain",
            "folding_policy": folding_policy,
            "loss_domain_invalid_count": invalid_count,
            "loss_domain_invalid_examples": examples,
            "loss_domain_invalid_examples_truncated": invalid_count > len(examples),
            "loss_domain_invalid_examples_units": "voxel-center xyz indices and physical LPS mm",
            "mapping_valid_count": mapping_valid_count,
            "mapping_invalid_count": mapping_invalid_count,
            "jacobian_valid_count": None, "jacobian_invalid_count": None,
            "jacobian_finite_count": None, "jacobian_nonfinite_count": None,
            "fold_count": None, "negative_determinant_count": None,
            "zero_determinant_count": None, "positive_determinant_count": None,
            "detJ_min": None, "residual_boundary_policy": residual_boundary_policy,
            "residual_boundary_audit": boundary_audit,
        }
    nonface_organ_invalid = 0 if boundary_audit is None else (
        boundary_audit["organ_interior_crossing_count"] + boundary_audit["organ_nonfinite_count"]
    )
    if nonface_organ_invalid:
        examples = _residual_domain_failure_examples(u, geometry, loss_domain_mask, validity)
        del u
        return False, {"status": "failed_full_organ_residual_domain",
            "folding_policy": folding_policy,
            "loss_domain_invalid_count": invalid_count,
            "loss_domain_invalid_examples": examples,
            "loss_domain_invalid_examples_truncated": invalid_count > len(examples),
            "loss_domain_invalid_examples_units": "voxel-center xyz indices and physical LPS mm",
            "mapping_valid_count": mapping_valid_count,
            "mapping_invalid_count": mapping_invalid_count,
            "jacobian_valid_count": None, "jacobian_invalid_count": None,
            "jacobian_finite_count": None, "jacobian_nonfinite_count": None,
            "fold_count": None, "negative_determinant_count": None,
            "zero_determinant_count": None, "positive_determinant_count": None,
            "detJ_min": None, "residual_boundary_policy": residual_boundary_policy,
            "residual_boundary_audit": boundary_audit}
    del u
    if device.type == "cuda":
        # The dense-field/pull-map operators are complete. Release only this
        # process's unused blocks before the next independent safety operator.
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    det, jac_valid = chunked_displacement_jacobian(phi, geometry, validity=validity)
    values = det[jac_valid]
    jacobian_valid_count = int(jac_valid.sum())
    jacobian_invalid_count = int(jac_valid.numel() - jacobian_valid_count)
    report = {"folding_policy": folding_policy,
        "loss_domain_invalid_count": invalid_count if loss_domain_mask is not None else None,
        "mapping_valid_count": mapping_valid_count,
        "mapping_invalid_count": mapping_invalid_count,
        "jacobian_valid_count": jacobian_valid_count,
        "jacobian_invalid_count": jacobian_invalid_count,
        "jacobian_finite_count": 0, "jacobian_nonfinite_count": 0,
        "fold_count": None, "negative_determinant_count": None,
        "zero_determinant_count": None, "positive_determinant_count": None,
        "detJ_min": None}
    if report_boundary:
        report.update({"residual_boundary_policy": residual_boundary_policy,
                       "residual_boundary_audit": boundary_audit})
    if values.numel() == 0:
        return False, {**report, "status": "failed_nonfinite_jacobian"}
    if not bool(torch.isfinite(values).all()):
        finite_values = values[torch.isfinite(values)]
        nonfinite_count = int(values.numel() - finite_values.numel())
        if finite_values.numel():
            fold_count = int((finite_values <= 0).sum())
            negative_count = int((finite_values < 0).sum())
            report.update({"jacobian_finite_count": int(finite_values.numel()),
                "finite_sample_fold_count": fold_count,
                "finite_sample_negative_determinant_count": negative_count,
                "finite_sample_zero_determinant_count": fold_count - negative_count,
                "finite_sample_positive_determinant_count": int(finite_values.numel() - fold_count),
                "finite_sample_detJ_min": float(finite_values.min())})
        report["jacobian_nonfinite_count"] = nonfinite_count
        return False, {**report, "status": "failed_nonfinite_jacobian"}
    folds = int((values <= 0).sum())
    negative_count = int((values < 0).sum())
    report.update({"jacobian_finite_count": int(values.numel()),
        "fold_count": folds, "negative_determinant_count": negative_count,
        "zero_determinant_count": folds - negative_count,
        "positive_determinant_count": int(values.numel() - folds),
        "detJ_min": float(values.min())})
    if folds and folding_policy == "reject":
        return False, {**report, "status": "failed_candidate_fold"}
    del det, jac_valid, values, phi
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    # Identity availability uses the same numeric physical-center conversion;
    # no dose-support masking is allowed in the anatomy safety calculation.
    identity_valid = identity_pull_validity(geometry, dtype=dtype, device=device)
    union = torch.zeros(geometry.shape_zyx, dtype=torch.bool, device=device)
    per_roi = {}
    for name, mask in clinical_masks.items():
        mask = mask.to(device=device)
        union |= mask >= anatomy_config.occupancy_threshold
        per_roi[name] = anatomy_fov_metrics(mask, identity_valid, validity,
            occupancy_threshold=anatomy_config.occupancy_threshold)
    anatomy = anatomy_fov_metrics(union, identity_valid, validity,
        occupancy_threshold=anatomy_config.occupancy_threshold)
    anatomy["per_roi"] = per_roi
    status, reason, would_violate, strict_reason = anatomy_fov_assessment(
        anatomy,
        anatomy_config,
        clinical_fov_boundary_policy=clinical_fov_boundary_policy,
    )
    final_status = status or ("fold_reported_only" if folds else "safe")
    report.update({"status": final_status, "anatomy": anatomy,
        "anatomy_reason": reason, "would_violate_strict_policy": would_violate,
        "strict_policy_reason": strict_reason,
        "clinical_fov_boundary_policy": clinical_fov_boundary_policy})
    return status is None, report
