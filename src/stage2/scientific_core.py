"""Backend-neutral FP32 Stage-2 objective and velocity-gradient core."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
from contextlib import nullcontext
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping

import torch

from src.stage1.geometry import SpatialGeometry
from src.stage2.lazy_context import (
    FrozenConfidenceCache,
    LazyStage2FieldContext,
    Stage2FieldRequirements,
    materialize_stage2_bundle,
)
from src.stage2.svf import exp_svf
from src.stage2.zero_proxy_safety import (
    ZeroProxyLevelInputs,
    objective_uses_zero_proxy_schema,
    project_dose_gradient,
)
from src.stage1.geometry import same_grid

if TYPE_CHECKING:
    from src.losses.objective import Stage2Objective


SavedTensorPolicy = Literal["cpu", "device"]


def _saved_tensor_context(policy: SavedTensorPolicy):
    if policy == "cpu":
        return torch.autograd.graph.save_on_cpu(pin_memory=False)
    if policy == "device":
        return nullcontext()
    raise ValueError("saved_tensor_policy must be 'cpu' or 'device'")


@dataclass(frozen=True)
class VelocityObjectiveResult:
    total_loss: float
    raw_terms: Mapping[str, float | None]
    weighted_terms: Mapping[str, float]
    active_terms: Mapping[str, bool]
    velocity_gradient: torch.Tensor
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


def _input_geometry(inputs: Any) -> SpatialGeometry:
    if isinstance(inputs, Mapping):
        geometry = inputs.get("fixed_geometry") or inputs.get("geometry")
    else:
        geometry = getattr(inputs, "fixed_geometry", None) or getattr(
            inputs, "geometry", None
        )
        if geometry is None and hasattr(inputs, "I2"):
            geometry = getattr(inputs.I2, "geometry", None)
    if not isinstance(geometry, SpatialGeometry):
        raise ValueError("inputs must provide their source SpatialGeometry")
    return geometry


def _confidence_value(frozen_confidence: Any, name: str) -> Any:
    if isinstance(frozen_confidence, Mapping):
        return frozen_confidence[name]
    return getattr(frozen_confidence, name)


def _validate_frozen_confidence(
    frozen_confidence: Any, requirements: Stage2FieldRequirements
) -> None:
    if not requirements.confidence_fields:
        return
    if frozen_confidence is None:
        raise ValueError("active objective terms require frozen confidence")
    for name in requirements.confidence_fields:
        value = _confidence_value(frozen_confidence, name)
        if isinstance(value, torch.Tensor) and (
            value.requires_grad or value.grad_fn is not None
        ):
            raise ValueError(f"frozen confidence field {name!r} must be detached")


def _sequential_accumulate(
    term_factories,
    parameters,
    *,
    pre_step=None,
    term_gradient_hook=None,
    saved_tensor_policy: SavedTensorPolicy = "cpu",
) -> torch.Tensor:
    """Accumulate ordered scalar terms while retaining only one term graph."""
    total = None
    gradients = tuple(parameters)
    cuda_parameters = any(parameter.device.type == "cuda" for parameter in gradients)
    if term_gradient_hook is not None:
        accumulated = [None for _ in gradients]
        for factory in term_factories:
            for parameter in gradients:
                parameter.grad = None
            with _saved_tensor_context(saved_tensor_policy):
                value = factory()
                if not isinstance(value, torch.Tensor) or value.ndim != 0:
                    raise ValueError("active loss term must return a scalar tensor")
                if not torch.isfinite(value):
                    raise ValueError("active loss term is nonfinite")
                if not value.requires_grad:
                    raise ValueError("active loss term does not require gradients")
                value.backward()
            total = value.detach() if total is None else total + value.detach()
            term_gradients = tuple(
                torch.zeros_like(parameter)
                if parameter.grad is None
                else parameter.grad.detach().clone()
                for parameter in gradients
            )
            transformed = term_gradient_hook(factory, term_gradients)
            if not isinstance(transformed, tuple) or len(transformed) != len(gradients):
                raise ValueError("term gradient hook must return one tensor per parameter")
            for index, (parameter, term_gradient) in enumerate(
                zip(gradients, transformed, strict=True)
            ):
                if not isinstance(term_gradient, torch.Tensor) or term_gradient.shape != parameter.shape:
                    raise ValueError("term gradient hook returned an incompatible gradient")
                if not torch.isfinite(term_gradient).all():
                    raise ValueError("term gradient hook returned a nonfinite gradient")
                if accumulated[index] is None:
                    accumulated[index] = term_gradient.detach().clone()
                else:
                    accumulated[index].add_(term_gradient.detach())
            del value, term_gradients, transformed
            if cuda_parameters:
                gc.collect()
                torch.cuda.empty_cache()
        if total is None:
            raise ValueError("no active loss terms")
        for parameter, gradient in zip(gradients, accumulated, strict=True):
            parameter.grad = gradient
    else:
        # Keep the schema-v1 path unchanged: its shared-tape/gradient summation
        # order is part of the established numerical and parity contract.
        for factory in term_factories:
            with _saved_tensor_context(saved_tensor_policy):
                value = factory()
                if not isinstance(value, torch.Tensor) or value.ndim != 0:
                    raise ValueError("active loss term must return a scalar tensor")
                if not torch.isfinite(value):
                    raise ValueError("active loss term is nonfinite")
                if not value.requires_grad:
                    raise ValueError("active loss term does not require gradients")
                value.backward()
            total = value.detach() if total is None else total + value.detach()
            del value
            if cuda_parameters:
                gc.collect()
                torch.cuda.empty_cache()
    if total is None:
        raise ValueError("no active loss terms")
    if pre_step is not None:
        pre_step()
    if any(
        parameter.grad is None or not torch.isfinite(parameter.grad).all()
        for parameter in gradients
    ):
        raise ValueError("nonfinite gradient")
    return total


def sequential_backward(
    term_factories,
    parameters,
    optimizer,
    *,
    pre_step=None,
    perform_step: bool = True,
    saved_tensor_policy: SavedTensorPolicy = "cpu",
) -> torch.Tensor:
    """Compatibility boundary: accumulate terms, validate, then step once."""
    if saved_tensor_policy not in ("cpu", "device"):
        raise ValueError("saved_tensor_policy must be 'cpu' or 'device'")
    if saved_tensor_policy == "device":
        raise ValueError(
            "device saved-tensor policy is supported only by the production objective core"
        )
    total = _sequential_accumulate(
        term_factories,
        parameters,
        pre_step=pre_step,
        saved_tensor_policy=saved_tensor_policy,
    )
    if perform_step:
        optimizer.step()
    return total


def compute_velocity_objective_gradient(
    *,
    velocity: torch.Tensor,
    inputs: Any,
    frozen_confidence: Any,
    objective: Stage2Objective,
    geometry: SpatialGeometry,
    squaring_steps: int,
    chunk_depth: int | None,
    frozen_confidence_cache: FrozenConfidenceCache | None = None,
    zero_proxy_level_inputs: ZeroProxyLevelInputs | None = None,
    after_materialized_field: Callable[[], None] | None = None,
    resample_scalar_field: Callable[..., torch.Tensor] | None = None,
    saved_tensor_policy: SavedTensorPolicy = "cpu",
) -> VelocityObjectiveResult:
    """Evaluate the production objective and return its FP32 ``dL/dv``.

    The supplied velocity may remain connected to a Direct or learned backend.
    Scientific work is deliberately performed on a detached FP32 leaf; callers
    bridge the returned gradient through their own velocity graph.
    """
    if not isinstance(velocity, torch.Tensor) or velocity.ndim != 5:
        raise ValueError("velocity must be an N,3,Z,Y,X tensor")
    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")
    if velocity.shape[1] != 3 or tuple(velocity.shape[2:]) != geometry.shape_zyx:
        raise ValueError("velocity must match geometry with three xyz channels")
    if velocity.is_complex() or not velocity.is_floating_point():
        raise TypeError("velocity must be a real floating-point tensor")
    if not torch.isfinite(velocity).all():
        raise ValueError("velocity must be finite")
    if saved_tensor_policy not in ("cpu", "device"):
        raise ValueError("saved_tensor_policy must be 'cpu' or 'device'")
    if saved_tensor_policy == "device" and (
        velocity.device.type != "cuda" or not torch.cuda.is_available()
    ):
        raise ValueError(
            "device saved-tensor policy requires CUDA; refusing fallback"
        )
    from src.losses.objective import Stage2Objective as _Stage2Objective

    if not isinstance(objective, _Stage2Objective):
        raise TypeError("objective must be Stage2Objective")
    uses_zero_proxy = objective_uses_zero_proxy_schema(objective)
    zero_proxy_dose_active = uses_zero_proxy and float(objective.weights.lambda_dose) > 0
    if zero_proxy_dose_active:
        if not isinstance(zero_proxy_level_inputs, ZeroProxyLevelInputs):
            raise ValueError(
                "schema-v2 dose gradients require prepared frozen-support level inputs"
            )
    if zero_proxy_level_inputs is not None:
        if not uses_zero_proxy:
            raise ValueError("zero-proxy level inputs are only valid for schema v2")
        if not same_grid(zero_proxy_level_inputs.geometry, geometry):
            raise ValueError("zero-proxy level inputs must match the active geometry")
    if type(squaring_steps) is not int:
        raise TypeError("squaring_steps must be an integer")
    if squaring_steps < 0:
        raise ValueError("squaring_steps must be nonnegative")
    if chunk_depth is not None:
        if type(chunk_depth) is not int:
            raise TypeError("chunk_depth must be an integer or None")
        if chunk_depth <= 0:
            raise ValueError("chunk_depth must be positive or None")
    if after_materialized_field is not None and not callable(after_materialized_field):
        raise TypeError("after_materialized_field must be callable or None")
    if resample_scalar_field is not None and not callable(resample_scalar_field):
        raise TypeError("resample_scalar_field must be callable or None")

    scientific_velocity = (
        velocity.detach().to(dtype=torch.float32).requires_grad_(True)
    )
    source_geometry = _input_geometry(inputs)
    objective.bind_stage2_geometry(geometry)
    active_requirements = objective.active_requirements()
    _validate_frozen_confidence(frozen_confidence, active_requirements)
    if active_requirements.confidence_fields:
        if frozen_confidence_cache is None:
            cache_kwargs = {}
            if resample_scalar_field is not None:
                cache_kwargs["resample_scalar_field"] = resample_scalar_field
            frozen_confidence_cache = FrozenConfidenceCache(
                frozen_confidence,
                source_geometry,
                geometry,
                scientific_velocity.device,
                **cache_kwargs,
            )
        else:
            frozen_confidence_cache.validate_context(
                frozen_confidence,
                source_geometry,
                geometry,
                scientific_velocity.device,
            )

    # Autocast is disabled across exponentiation, warping, all objective terms,
    # and velocity-gradient accumulation. Network AMP therefore stops exactly
    # at this boundary.
    with torch.autocast(device_type=scientific_velocity.device.type, enabled=False):
        shared_phi_graph = shared_phi_leaf = shared_validity = None
        use_shared_tape = scientific_velocity.device.type != "cuda" and not uses_zero_proxy
        if use_shared_tape and active_requirements.needs_transform:
            with _saved_tensor_context(saved_tensor_policy):
                shared_phi_graph, shared_validity = exp_svf(
                    scientific_velocity,
                    geometry,
                    squaring_steps=squaring_steps,
                )
            shared_phi_leaf = shared_phi_graph.detach().requires_grad_(True)

        planning_available_bytes = None
        if scientific_velocity.device.type == "cuda":
            planning_available_bytes = int(
                torch.cuda.mem_get_info(scientific_velocity.device)[0]
            )

        def provider_factory(
            requirements: Stage2FieldRequirements,
            factory_velocity: torch.Tensor | None = None,
        ) -> LazyStage2FieldContext:
            value = scientific_velocity if factory_velocity is None else factory_velocity
            bundle_kwargs = {}
            if resample_scalar_field is not None:
                bundle_kwargs["resample_scalar_field"] = resample_scalar_field
            term_bundle = materialize_stage2_bundle(
                inputs,
                frozen_confidence,
                source_geometry,
                geometry,
                torch.float32,
                value.device,
                requirements,
                frozen_confidence_cache=frozen_confidence_cache,
                after_materialized_field=after_materialized_field,
                **bundle_kwargs,
            )
            return LazyStage2FieldContext(
                term_bundle,
                value,
                geometry,
                squaring_steps,
                requirements,
                chunk_depth=chunk_depth,
                planning_available_bytes=planning_available_bytes,
                planning_optimizer_state_bytes=(
                    2 * value.numel() * value.element_size()
                ),
                precomputed_transform=(
                    None
                    if (not use_shared_tape or shared_phi_leaf is None)
                    else (shared_phi_leaf, shared_validity)
                ),
            )

        factories = objective.active_term_factories(
            provider_factory,
            velocity=scientific_velocity,
            checkpoint_terms=False,
        )
        if not factories:
            raise ValueError("Stage2 objective has no active loss terms")

        def propagate_shared_transform() -> None:
            if shared_phi_leaf is not None and shared_phi_leaf.grad is not None:
                shared_phi_graph.backward(shared_phi_leaf.grad)
                shared_phi_leaf.grad = None

        term_gradient_hook = None
        if uses_zero_proxy and float(objective.weights.lambda_dose) > 0:
            projection_mask = zero_proxy_level_inputs.dose_gradient_zero_mask

            def term_gradient_hook(factory, term_gradients):
                if getattr(factory, "term_name", None) != "dose":
                    return term_gradients
                return (
                    project_dose_gradient(term_gradients[0], projection_mask),
                )

        total = _sequential_accumulate(
            factories,
            (scientific_velocity,),
            pre_step=propagate_shared_transform,
            term_gradient_hook=term_gradient_hook,
            saved_tensor_policy=saved_tensor_policy,
        )

    raw_terms: dict[str, float | None] = {
        name: None for name in objective._names
    }
    weighted_terms: dict[str, float] = {
        name: 0.0 for name in objective._names
    }
    active_terms: dict[str, bool] = {
        name: False for name in objective._names
    }
    term_diagnostics: dict[str, Any] = {}
    for factory in factories:
        raw = factory.state["last_raw"]
        weighted = factory.state["last_weighted"]
        if raw is None or weighted is None:
            raise RuntimeError(f"term {factory.term_name!r} produced no diagnostics")
        raw_terms[factory.term_name] = float(raw.detach().cpu())
        weighted_terms[factory.term_name] = float(weighted.detach().cpu())
        active_terms[factory.term_name] = True
        term_diagnostics[factory.term_name] = factory.state.get("diagnostics", {})
    if "cov" in objective.components and float(objective.weights.lambda_cov) == 0:
        with torch.no_grad():
            extra = objective.evaluate_diagnostic_terms(
                provider_factory, velocity=scientific_velocity.detach()
            )
        if "cov" in extra:
            raw_terms["cov"] = float(extra["cov"]["raw"].detach().cpu())
            weighted_terms["cov"] = 0.0
            active_terms["cov"] = False

    gradient = scientific_velocity.grad
    if gradient is None or gradient.dtype is not torch.float32:
        raise RuntimeError("scientific velocity gradient was not accumulated in FP32")
    if not torch.isfinite(gradient).all():
        raise ValueError("scientific velocity gradient is nonfinite")
    result = VelocityObjectiveResult(
        total_loss=float(total.detach().cpu()),
        raw_terms=MappingProxyType(raw_terms),
        weighted_terms=MappingProxyType(weighted_terms),
        active_terms=MappingProxyType(active_terms),
        velocity_gradient=gradient.detach().clone(),
        diagnostics=MappingProxyType(term_diagnostics),
    )
    factories = None
    shared_phi_graph = shared_phi_leaf = shared_validity = None
    gc.collect()
    if scientific_velocity.device.type == "cuda":
        torch.cuda.empty_cache()
    return result


__all__ = [
    "VelocityObjectiveResult",
    "compute_velocity_objective_gradient",
    "sequential_backward",
]
