from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
import math
from typing import Any
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from src.stage2.lazy_context import Stage2FieldRequirements


EXPERIMENTAL_KEEP_DOSE_NOCT_MODE = "A2_KEEP_DOSE_NOCT"

@dataclass(frozen=True)
class LossWeights:
    lambda_CT: float; lambda_dose: float; lambda_keep: float; lambda_smooth: float; lambda_jac: float; lambda_cov: float
    def __post_init__(self):
        for name in ("lambda_CT", "lambda_dose", "lambda_keep", "lambda_smooth", "lambda_jac", "lambda_cov"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0: raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, float(value))

@dataclass(frozen=True)
class Stage2ExperimentConfig:
    """Objective-owned scientific run metadata for provenance and validation."""

    mode: str
    confidence_enabled: bool
    dose_enabled: bool
    weights: LossWeights
    moving_dose_ids: tuple[str, ...] = ("plan_1",)
    scientific_config_id: str = "default"
    stage2_config_path: str | None = None
    stage2_config_sha256: str | None = None

    def __post_init__(self):
        allowed_modes = {"A1", "A2", "A3", EXPERIMENTAL_KEEP_DOSE_NOCT_MODE}
        if self.mode not in allowed_modes:
            raise ValueError(
                "mode must be A1, A2, A3, or A2_KEEP_DOSE_NOCT"
            )
        if self.mode in {"A1", "A2", EXPERIMENTAL_KEEP_DOSE_NOCT_MODE} and not self.confidence_enabled:
            raise ValueError("A1/A2/A2_KEEP_DOSE_NOCT require frozen confidence enabled")
        if self.mode == "A1" and self.dose_enabled:
            raise ValueError("A1 is anatomy-only")
        if self.mode in {"A2", "A3", EXPERIMENTAL_KEEP_DOSE_NOCT_MODE} and not self.dose_enabled:
            raise ValueError("A2/A3/A2_KEEP_DOSE_NOCT require dose enabled")
        if self.mode == "A3" and self.confidence_enabled:
            raise ValueError("A3 requires confidence disabled")
        if self.mode == EXPERIMENTAL_KEEP_DOSE_NOCT_MODE and self.weights.lambda_CT != 0.0:
            raise ValueError("A2_KEEP_DOSE_NOCT requires lambda_CT=0")
        if not self.moving_dose_ids:
            raise ValueError("at least one explicit moving dose id is required")

    @property
    def run_selection_id(self) -> str:
        """Generic immutable provenance identity supplied to the executor."""
        return ",".join(self.moving_dose_ids)

@dataclass
class LossResult:
    loss: torch.Tensor
    diagnostics: Mapping[str, Any] | None = None

@dataclass
class ObjectiveResult:
    total_loss: torch.Tensor
    raw: dict[str, torch.Tensor | None]
    weighted: dict[str, torch.Tensor]
    active: dict[str, bool]
    diagnostics: dict[str, Any]

def _provenance_value(value: Any) -> Any:
    if is_dataclass(value):
        return {item.name: _provenance_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _provenance_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_provenance_value(item) for item in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)

def _extract_loss(value):
    if isinstance(value, torch.Tensor): return value, {}
    if isinstance(value, LossResult): return value.loss, value.diagnostics or {}
    if isinstance(value, Mapping) and "loss" in value: return value["loss"], {key: item for key, item in value.items() if key != "loss"}
    if hasattr(value, "loss"): return value.loss, getattr(value, "diagnostics", {}) or {}
    raise TypeError("loss components must return a tensor, LossResult, mapping with loss, or object with loss")

def _detach_diagnostic(value):
    """Copy report-only diagnostics out of autograd/device state."""
    if isinstance(value, torch.Tensor):
        detached = value.detach().cpu()
        return detached.item() if detached.numel() == 1 else detached.tolist()
    if isinstance(value, Mapping):
        return {str(key): _detach_diagnostic(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_detach_diagnostic(item) for item in value]
    if isinstance(value, list):
        return [_detach_diagnostic(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)

def _find_tensor(value):
    if isinstance(value, torch.Tensor): return value
    if isinstance(value, Mapping):
        for item in value.values():
            found = _find_tensor(item)
            if found is not None: return found
    if isinstance(value, (tuple, list)):
        for item in value:
            found = _find_tensor(item)
            if found is not None: return found
    return None

class Stage2Objective(nn.Module):
    _names = ("ct", "dose", "keep", "smooth", "jac", "cov")
    _weight_names = ("lambda_CT", "lambda_dose", "lambda_keep", "lambda_smooth", "lambda_jac", "lambda_cov")
    def __init__(self, weights, *, ct_loss=None, dose_loss=None, keep_loss=None, smooth_loss=None, jac_loss=None, cov_loss=None):
        super().__init__()
        if not isinstance(weights, LossWeights): raise TypeError("weights must be LossWeights")
        self.weights = weights; self.components = nn.ModuleDict({name: component for name, component in (("ct", ct_loss), ("dose", dose_loss), ("keep", keep_loss), ("smooth", smooth_loss), ("jac", jac_loss), ("cov", cov_loss)) if isinstance(component, nn.Module)})
    def stage2_provenance(self) -> Mapping[str, Any]:
        """Immutable, generic scientific identity for safe checkpoint reuse."""
        return {
            "weights": _provenance_value(self.weights),
            "components": {
                name: {
                    "type": f"{type(component).__module__}.{type(component).__qualname__}",
                    "configuration": _provenance_value(getattr(component, "config", None)),
                }
                for name, component in self.components.items()
            },
        }
    def active_requirements(self) -> Stage2FieldRequirements:
        requirements = Stage2FieldRequirements(needs_transform=False)
        for name, weight_name in zip(self._names, self._weight_names):
            component = self.components[name] if name in self.components else None
            if float(getattr(self.weights, weight_name)) > 0 and component is not None:
                current = component.stage2_requirements()
                if not isinstance(current, Stage2FieldRequirements):
                    raise TypeError(f"{name} loss must return Stage2FieldRequirements")
                requirements = requirements.merged(current)
        return requirements

    def bind_stage2_geometry(self, geometry) -> None:
        """Offer the current pyramid geometry to capable loss components."""
        for component in self.components.values():
            bind = getattr(component, "bind_stage2_geometry", None)
            if bind is not None:
                bind(geometry)
    def active_term_factories(self, provider_factory, *, velocity=None, checkpoint_terms=True):
        """Return weighted lazy term callables without engine knowledge of loss math.

        When a differentiable velocity is supplied, each complete term is
        checkpointed as one unit. The loss module still owns its field
        requests and mathematics; checkpointing only controls graph lifetime.
        """
        factories = []
        for name, weight_name in zip(self._names, self._weight_names):
            weight = float(getattr(self.weights, weight_name))
            component = self.components[name] if name in self.components else None
            if weight <= 0 or component is None:
                continue
            requirements = component.stage2_requirements()
            if not isinstance(requirements, Stage2FieldRequirements):
                raise TypeError(f"{name} loss must return Stage2FieldRequirements")
            state = {"last_raw": None, "last_weighted": None, "diagnostics": {}}
            def evaluate(value=None, component=component, requirements=requirements, weight=weight, state=state):
                provider = (provider_factory(requirements, value)
                            if value is not None else provider_factory(requirements))
                try:
                    raw, extra = _extract_loss(component(**component.stage2_inputs(provider)))
                    if raw.ndim != 0:
                        raise ValueError("loss term must be scalar")
                    weighted = raw * weight
                    state["last_raw"] = raw.detach()
                    state["last_weighted"] = weighted.detach()
                    state["diagnostics"] = _detach_diagnostic(extra)
                    return weighted
                finally:
                    release = getattr(provider, "release", None)
                    if release is not None:
                        release()
            def factory(evaluate=evaluate, velocity=velocity):
                if velocity is None:
                    return evaluate()
                if checkpoint_terms:
                    return checkpoint(evaluate, velocity, use_reentrant=False)
                return evaluate(velocity)
            factory.term_name = name
            factory.state = state
            factory.requirements = requirements
            factories.append(factory)
        return factories
    def active_term_factories_from_mapping(self, inputs: Mapping[str, Mapping[str, Any]]):
        """Compatibility adapter for synthetic mapping inputs."""
        factories = []
        for name, weight_name in zip(self._names, self._weight_names):
            weight = float(getattr(self.weights, weight_name))
            component = self.components[name] if name in self.components else None
            if weight <= 0 or component is None:
                continue
            kwargs = dict(inputs.get(name, {}))
            state = {"last_raw": None, "last_weighted": None, "diagnostics": {}}
            def factory(component=component, kwargs=kwargs, weight=weight, state=state):
                raw, extra = _extract_loss(component(**kwargs))
                if raw.ndim != 0:
                    raise ValueError("loss term must be scalar")
                weighted = raw * weight
                state["last_raw"] = raw.detach()
                state["last_weighted"] = weighted.detach()
                state["diagnostics"] = _detach_diagnostic(extra)
                return weighted
            factory.term_name = name
            factory.state = state
            factories.append(factory)
        return factories

    def evaluate_diagnostic_terms(self, provider_factory, *, velocity=None):
        """Evaluate inactive diagnostic terms without adding them to the objective.

        Coverage remains defined when ``lambda_cov=0`` so raw ``L_cov`` can be
        logged. It is not an optimization term and is not back-propagated.
        """
        diagnostics: dict[str, dict[str, Any]] = {}
        for name, weight_name in zip(self._names, self._weight_names):
            if name != "cov":
                continue
            weight = float(getattr(self.weights, weight_name))
            component = self.components[name] if name in self.components else None
            if weight > 0 or component is None:
                continue
            requirements = component.stage2_requirements()
            if not isinstance(requirements, Stage2FieldRequirements):
                raise TypeError(f"{name} loss must return Stage2FieldRequirements")
            provider = (
                provider_factory(requirements, velocity)
                if velocity is not None
                else provider_factory(requirements)
            )
            try:
                raw, extra = _extract_loss(component(**component.stage2_inputs(provider)))
                if raw.ndim != 0:
                    raise ValueError("diagnostic loss term must be scalar")
                diagnostics[name] = {"raw": raw.detach(), "diagnostics": extra}
            finally:
                release = getattr(provider, "release", None)
                if release is not None:
                    release()
        return diagnostics

    def forward(self, *, zero_reference=None, ct=None, dose=None, keep=None, smooth=None, jac=None, cov=None):
        inputs = {"ct": ct or {}, "dose": dose or {}, "keep": keep or {}, "smooth": smooth or {}, "jac": jac or {}, "cov": cov or {}}; raw = {}; weighted = {}; active = {}; diagnostics = {}
        reference = zero_reference if zero_reference is not None else next((tensor for tensor in (_find_tensor(value) for value in inputs.values()) if tensor is not None), None)
        if reference is None: reference = torch.tensor(0.0)
        total = reference.detach().sum() * 0.0
        for name, weight_name in zip(self._names, self._weight_names):
            weight = getattr(self.weights, weight_name); enabled = weight > 0; active[name] = enabled
            diagnostic_cov = (
                name == "cov"
                and not enabled
                and name in self.components
                and bool(inputs[name])
            )
            if not enabled and not diagnostic_cov:
                raw[name] = None; weighted[name] = torch.zeros((), dtype=reference.dtype, device=reference.device); continue
            if name not in self.components: raise ValueError(f"active loss component {name!r} has not been supplied")
            loss, component_diagnostics = _extract_loss(self.components[name](**inputs[name]))
            if loss.ndim != 0: raise ValueError(f"{name} loss must be scalar")
            if diagnostic_cov:
                raw[name] = loss.detach()
                weighted[name] = torch.zeros((), dtype=loss.dtype, device=loss.device)
                diagnostics[name] = _detach_diagnostic(component_diagnostics)
                continue
            raw[name] = loss; weighted[name] = loss * weight; diagnostics[name] = _detach_diagnostic(component_diagnostics); total = total + weighted[name]
        return ObjectiveResult(total, raw, weighted, active, diagnostics)
