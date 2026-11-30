"""Common, parameterization-independent Direct-SVF optimization engine."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import copy
import hashlib
import json
import csv
import gc
import time
from typing import Any, Callable, Literal, Mapping, Protocol
from contextlib import nullcontext

import numpy as np
import torch

from src.stage1.geometry import SpatialGeometry, same_grid
from src.stage2.boundary_anchor import apply_boundary_anchor
from src.stage2.image_boundary_constraint import constrain_image_boundary_normal
from src.stage2.boundary_pilot_diagnostics import (
    build_snapshot,
    initialize_diagnostics,
    set_snapshot,
)
from src.stage2.pyramid import GeometryPyramid, transfer_velocity, resample_scalar
from src.stage2.svf import exp_svf
from src.stage2.transform import identity_pull_grid, warp_pull
from src.stage2.jacobian import physical_pull_jacobian, jacobian_metrics
from src.stage2.lazy_context import (
    FrozenConfidenceCache,
    LazyStage2FieldContext,
    Stage2FieldRequirements,
    materialize_stage2_bundle,
)
from src.stage2.optimizer import CPUStagedAdam
from src.stage2.scientific_core import (
    compute_velocity_objective_gradient,
    sequential_backward,
)
from src.stage2.result_artifacts import (
    COORDINATE_CONVENTION,
    TRANSFORM_COMPOSITION,
    Stage2RunResult,
    _ensure_not_completed,
    _field_stats,
    _stream_final_field_diagnostics,
    _validate_warped_fields,
    _validate_native_anatomy_fov_runtime,
    finalize_stage2_velocity,
    geometry_payload,
)
from src.stage2.anatomy_fov import (
    AnatomyFOVConfig,
    anatomy_fov_assessment,
    anatomy_fov_metrics,
    identity_residual_validity,
    residual_pull_coordinates_in_fov,
    residual_pull_centers_in_fov,
    prepare_clinical_roi_masks,
    resolve_clinical_roi_masks,
    resolve_fixed_body_mask,
)
from src.stage2.jacobian_safety import JacobianSafetyBacktrackingConfig
import src.stage2.local_safe_update as local_safe_update
import src.stage2.native_candidate_safety as native_candidate_safety
from src.stage2.local_safe_update import LocalSafeUpdatePolicy
from src.stage2.scheduler import AdaptiveScheduler, AdaptiveSchedulerConfig
from src.stage2.zero_proxy_safety import (
    IDENTITY_RETENTION_FLOOR,
    IDENTITY_SUPPORT_BASELINE,
    ZERO_PROXY_DOSE_GRADIENT_PROJECTION,
    ZERO_PROXY_INVALID_MAPPING_CLASSIFICATION,
    ZERO_PROXY_MAPPING_GUARD_STAGES,
    ZERO_PROXY_NONFINITE_VALID_TRANSFORM_CLASSIFICATION,
    ZERO_PROXY_NONFINITE_VELOCITY_CLASSIFICATION,
    ZERO_PROXY_SUPPORT_POLICY_ID,
    ZERO_PROXY_SUPPORT_TOLERANCE,
    ZeroProxyLevelInputs,
    ZeroProxySupportResult,
    objective_uses_zero_proxy_schema,
    prepare_zero_proxy_level_inputs,
    validate_zero_proxy_level_state,
)


class VelocityParameterization(Protocol):
    """Generic producer of a physical-mm residual velocity field."""

    geometry: SpatialGeometry

    def velocity(self) -> torch.Tensor: ...

    def trainable_parameters(self) -> list[torch.nn.Parameter]: ...


_LOCAL_SAFE_UPDATE_FAILURE_MASKS = (
    "invalid_residual_mapping",
    "residual_out_of_domain",
    "missing_c1_image_support",
    "frozen_supported_cd_regression",
)
_SMOOTH_ZERO_RAW_SUPPORT_FAILURE_MASK = "raw_supported_left_source_grid"


def _failure_mask_centers_lps(
    failure_masks: Any,
    geometry: SpatialGeometry,
) -> np.ndarray | None:
    """Convert exact ZYX support-failure masks to physical LPS centers."""

    allowed_names = set(_LOCAL_SAFE_UPDATE_FAILURE_MASKS)
    if not isinstance(failure_masks, Mapping) or set(failure_masks) not in (
        allowed_names,
        allowed_names | {_SMOOTH_ZERO_RAW_SUPPORT_FAILURE_MASK},
    ):
        return None
    centers: list[np.ndarray] = []
    spacing_xyz = torch.as_tensor(
        geometry.spacing_xyz_mm, dtype=torch.float64, device="cpu"
    )
    origin_xyz = torch.as_tensor(
        geometry.origin_xyz_mm, dtype=torch.float64, device="cpu"
    )
    direction_xyz = torch.as_tensor(
        np.array(geometry.direction_xyz, dtype=np.float64, copy=True),
        dtype=torch.float64,
        device="cpu",
    )
    for name in failure_masks:
        mask = torch.as_tensor(failure_masks[name], device="cpu")
        if mask.dtype != torch.bool or tuple(mask.shape) != geometry.shape_zyx:
            return None
        indices_zyx = torch.nonzero(mask, as_tuple=False)
        if indices_zyx.numel() == 0:
            continue
        indices_xyz = indices_zyx[:, (2, 1, 0)].to(dtype=torch.float64)
        centers_xyz = (
            indices_xyz * spacing_xyz
        ) @ direction_xyz.T + origin_xyz
        centers.append(centers_xyz.numpy())
    if not centers:
        return None
    return np.concatenate(centers, axis=0)


def _local_safe_update_eligible_centers(
    report: Any,
    geometry: SpatialGeometry,
) -> np.ndarray | None:
    """Return seeds only for retryable, mask-backed zero-proxy failures."""

    if (
        getattr(report, "status", None) != "failed_zero_proxy_support"
        or not bool(getattr(report, "retryable", False))
    ):
        return None
    return _failure_mask_centers_lps(
        getattr(report, "failure_masks", None), geometry
    )


def _attenuate_adam_first_moment(
    optimizer: Any,
    parameter: torch.Tensor,
    taper_weights: np.ndarray,
) -> None:
    """Apply the accepted spatial projection to exp_avg, never exp_avg_sq."""

    state = optimizer.state.get(parameter)
    if not isinstance(state, Mapping):
        raise RuntimeError("accepted local update has no Adam state")
    first_moment = state.get("exp_avg")
    second_moment = state.get("exp_avg_sq")
    if (
        not isinstance(first_moment, torch.Tensor)
        or not isinstance(second_moment, torch.Tensor)
        or tuple(first_moment.shape) != tuple(parameter.shape)
        or tuple(second_moment.shape) != tuple(parameter.shape)
        or first_moment.ndim < 4
        or first_moment.shape[-4] != 3
        or tuple(first_moment.shape[-3:]) != tuple(taper_weights.shape)
    ):
        raise RuntimeError("accepted local update has malformed Adam moments")
    weights = torch.as_tensor(
        taper_weights, dtype=first_moment.dtype, device=first_moment.device
    )
    broadcast_shape = (1,) * (first_moment.ndim - 3) + tuple(weights.shape)
    with torch.no_grad():
        first_moment.mul_(weights.reshape(broadcast_shape))


def _validate_native_candidate(
    context: Any,
    velocity: torch.Tensor,
    geometry: SpatialGeometry,
    *,
    include_failure_masks: bool = False,
) -> Any:
    """Run the exact native guard, failing closed on validator exceptions."""

    try:
        return native_candidate_safety.validate_native_candidate(
            context=context,
            active_velocity=velocity.detach(),
            active_geometry=geometry,
            include_failure_masks=include_failure_masks,
        )
    except Exception as exc:
        return native_candidate_safety.NativeCandidateSafetyResult(
            status="failed_nonfinite",
            reason=f"native candidate validator exception: {type(exc).__name__}: {exc}",
            retryable=False,
            diagnostics={
                "validation_error_type": type(exc).__name__,
                "validation_error_message": str(exc)[:500],
            },
        )


def _raw_velocity(parameterization: VelocityParameterization) -> torch.Tensor:
    """Return the trainable unconstrained velocity, not the masked residual."""

    raw = getattr(parameterization, "raw_velocity", None)
    if raw is not None:
        return raw()
    parameters = parameterization.trainable_parameters()
    return parameters[0]


def _effective_velocity(
    parameterization: VelocityParameterization,
    geometry: SpatialGeometry | None = None,
) -> torch.Tensor:
    """Return the scientifically defined residual SVF ``v_delta``."""

    target_geometry = parameterization.geometry if geometry is None else geometry
    sample_at_geometry = getattr(parameterization, "velocity_at_geometry", None)
    if sample_at_geometry is not None:
        return sample_at_geometry(target_geometry)
    raw = _raw_velocity(parameterization)
    if not same_grid(parameterization.geometry, target_geometry):
        raw = transfer_velocity(raw.detach(), parameterization.geometry, target_geometry)
    effective = apply_boundary_anchor(
        raw, target_geometry, getattr(parameterization, "boundary_anchor", None)
    )
    return constrain_image_boundary_normal(
        effective,
        target_geometry,
        getattr(parameterization, "image_boundary_constraint", None),
    )


@dataclass(frozen=True)
class Stage2OptimizationConfig:
    level_factors: tuple[int, ...] = (4, 2, 1)
    steps_per_level: tuple[int, ...] = (150, 100, 50)
    learning_rates: tuple[float, ...] = (0.05, 0.02, 0.01)
    betas: tuple[float, float] = (0.9, 0.999)
    adam_epsilon: float = 1e-8
    weight_decay: float = 0.0
    squaring_steps: int = 6
    device: str = "cpu"
    dtype: torch.dtype = torch.float32
    logging_every: int = 1
    checkpoint_dir: str | None = None
    gradient_clip: float | None = None
    retry_on_nonfinite: bool = False
    allow_incomplete_full_resolution: bool = False
    optimization_resolution_reason: str | None = None
    scheduler_mode: str = "fixed"
    scheduler_config: AdaptiveSchedulerConfig | None = None
    scheduler_config_path: str | None = None
    scheduler_config_sha256: str | None = None
    jacobian_safety_backtracking: JacobianSafetyBacktrackingConfig | None = None
    jacobian_safety_config_path: str | None = None
    jacobian_safety_config_sha256: str | None = None
    anatomy_fov: AnatomyFOVConfig | None = None
    anatomy_fov_config_path: str | None = None
    anatomy_fov_config_sha256: str | None = None
    anatomy_fov_clinical_rois: tuple[str, ...] | None = None
    image_boundary_constraint_provenance: Mapping[str, Any] | None = None
    local_safe_update_policy: LocalSafeUpdatePolicy | None = None
    local_safe_update_config_path: str | None = None
    local_safe_update_config_sha256: str | None = None

    def __post_init__(self):
        if not (len(self.level_factors) == len(self.steps_per_level) == len(self.learning_rates)):
            raise ValueError("level_factors, steps_per_level, and learning_rates must have equal length")
        if any(int(x) < 1 for x in self.level_factors): raise ValueError("pyramid factors must be positive")
        if any(int(x) < 0 for x in self.steps_per_level): raise ValueError("steps_per_level cannot be negative")
        if any(float(x) <= 0 for x in self.learning_rates): raise ValueError("learning rates must be positive")
        if self.weight_decay != 0: raise ValueError("Task 5 fixes Adam weight_decay at zero")
        if self.gradient_clip is not None or self.retry_on_nonfinite: raise ValueError("clipping/retry are not permitted")
        if int(self.squaring_steps) < 0: raise ValueError("squaring_steps must be nonnegative")
        if self.scheduler_mode not in {"fixed", "adaptive"}:
            raise ValueError("scheduler_mode must be 'fixed' or 'adaptive'")
        if self.scheduler_config is not None and not isinstance(self.scheduler_config, AdaptiveSchedulerConfig):
            raise TypeError("scheduler_config must be AdaptiveSchedulerConfig or None")
        if self.scheduler_config_path is not None and not str(self.scheduler_config_path).strip():
            raise ValueError("scheduler_config_path cannot be empty")
        if self.scheduler_config_sha256 is not None and not str(self.scheduler_config_sha256).strip():
            raise ValueError("scheduler_config_sha256 cannot be empty")
        if self.scheduler_mode == "fixed":
            if any(value is not None for value in (self.scheduler_config, self.scheduler_config_path, self.scheduler_config_sha256)):
                raise ValueError("fixed scheduler mode cannot carry adaptive scheduler configuration")
        if self.scheduler_mode == "adaptive":
            if self.scheduler_config is None:
                raise ValueError("adaptive scheduler mode requires scheduler_config")
            scheduler_config = self.scheduler_config
            configured_factors = tuple(level.factor for level in scheduler_config.levels)
            run_factors = tuple(int(factor) for factor in self.level_factors)
            if configured_factors != run_factors:
                if len(configured_factors) != len(run_factors):
                    raise ValueError(
                        "adaptive scheduler levels must exactly match the run levels in count"
                    )
                raise ValueError(
                    "adaptive scheduler level order must exactly match the run level order"
                )
            for factor, learning_rate in zip(self.level_factors, self.learning_rates, strict=True):
                expected_rate = scheduler_config.level(int(factor)).base_lr
                if float(learning_rate) != float(expected_rate):
                    raise ValueError(
                        f"adaptive learning rate for factor {factor} must match scheduler base_lr"
                    )
        if (
            self.jacobian_safety_backtracking is not None
            and not isinstance(self.jacobian_safety_backtracking, JacobianSafetyBacktrackingConfig)
        ):
            raise TypeError(
                "jacobian_safety_backtracking must be JacobianSafetyBacktrackingConfig or None"
            )
        if self.jacobian_safety_config_path is not None and not str(self.jacobian_safety_config_path).strip():
            raise ValueError("jacobian_safety_config_path cannot be empty")
        if self.jacobian_safety_config_sha256 is not None and not str(self.jacobian_safety_config_sha256).strip():
            raise ValueError("jacobian_safety_config_sha256 cannot be empty")
        if self.jacobian_safety_backtracking is None:
            if any(value is not None for value in (self.jacobian_safety_config_path, self.jacobian_safety_config_sha256)):
                raise ValueError(
                    "jacobian safety path/sha256 require jacobian_safety_backtracking"
                )
        if self.anatomy_fov is not None and not isinstance(self.anatomy_fov, AnatomyFOVConfig):
            raise TypeError("anatomy_fov must be AnatomyFOVConfig or None")
        if self.anatomy_fov_config_path is not None and not str(self.anatomy_fov_config_path).strip():
            raise ValueError("anatomy_fov_config_path cannot be empty")
        if self.anatomy_fov_config_sha256 is not None and not str(self.anatomy_fov_config_sha256).strip():
            raise ValueError("anatomy_fov_config_sha256 cannot be empty")
        if self.anatomy_fov is None:
            if any(value is not None for value in (self.anatomy_fov_config_path, self.anatomy_fov_config_sha256)):
                raise ValueError("anatomy FOV path/sha256 require anatomy_fov")
            if self.anatomy_fov_clinical_rois:
                raise ValueError("anatomy_fov_clinical_rois require anatomy_fov")
        elif self.anatomy_fov_clinical_rois is not None:
            names = tuple(str(name) for name in self.anatomy_fov_clinical_rois)
            if not names or any(not name.strip() for name in names):
                raise ValueError("anatomy_fov_clinical_rois cannot contain empty names")
            object.__setattr__(self, "anatomy_fov_clinical_rois", names)
        if self.image_boundary_constraint_provenance is not None:
            if not isinstance(self.image_boundary_constraint_provenance, Mapping):
                raise TypeError("image_boundary_constraint_provenance must be a mapping or None")
            object.__setattr__(
                self,
                "image_boundary_constraint_provenance",
                dict(self.image_boundary_constraint_provenance),
            )
        if self.local_safe_update_policy is not None and not isinstance(
            self.local_safe_update_policy, LocalSafeUpdatePolicy
        ):
            raise TypeError(
                "local_safe_update_policy must be LocalSafeUpdatePolicy or None"
            )
        local_config_path = self.local_safe_update_config_path
        local_config_sha256 = self.local_safe_update_config_sha256
        if local_config_path is not None and (
            not isinstance(local_config_path, str) or not local_config_path.strip()
        ):
            raise ValueError("local_safe_update_config_path cannot be empty")
        if local_config_sha256 is not None:
            if not isinstance(local_config_sha256, str) or not local_config_sha256.strip():
                raise ValueError("local_safe_update_config_sha256 cannot be empty")
            if len(local_config_sha256) != 64 or any(
                character not in "0123456789abcdef"
                for character in local_config_sha256.lower()
            ):
                raise ValueError(
                    "local_safe_update_config_sha256 must be a 64-character hex digest"
                )
        has_local_policy = self.local_safe_update_policy is not None
        has_local_binding = local_config_path is not None and local_config_sha256 is not None
        if has_local_policy != has_local_binding:
            raise ValueError(
                "local safe-update policy and its config path/SHA-256 must be bound together"
            )
        if not has_local_policy and any(
            value is not None for value in (local_config_path, local_config_sha256)
        ):
            raise ValueError(
                "local safe-update config path/SHA-256 require local_safe_update_policy"
            )


def _geometry(inputs: Any) -> SpatialGeometry:
    if isinstance(inputs, Mapping):
        value = inputs.get("geometry")
    else:
        value = getattr(inputs, "fixed_geometry", None) or getattr(inputs, "geometry", None)
        if value is None and hasattr(inputs, "I2"): value = inputs.I2.geometry
    if not isinstance(value, SpatialGeometry): raise ValueError("inputs must provide SpatialGeometry")
    return value


def _tensor_volume(value: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Create a read-only view when possible; transfer only when the target requires it."""
    if hasattr(value, "data"):
        value = value.data
    return torch.as_tensor(value, dtype=dtype, device=device)

def _resample_scalar_field(value: Any, source_geometry: SpatialGeometry, target_geometry: SpatialGeometry, dtype: torch.dtype, device: torch.device, *, mode: str = "linear") -> torch.Tensor:
    tensor = _tensor_volume(value, dtype, device)
    if same_grid(source_geometry, target_geometry):
        return tensor
    return resample_scalar(tensor, source_geometry, target_geometry, mode=mode)

def _resample_bundle(inputs: Any, confidence: Any, source_geometry: SpatialGeometry, target_geometry: SpatialGeometry, dtype: torch.dtype, device: torch.device, *, requirements: Stage2FieldRequirements | None = None, include_dose: bool = True, include_masks: bool = True, resample_scalar_field: Callable[..., torch.Tensor] | None = None) -> dict[str, Any]:
    """Materialize only generic loss-declared fields at one physical grid."""
    def get(name):
        return inputs.get(name) if isinstance(inputs, Mapping) else getattr(inputs, name, None)
    if requirements is None:
        # Generic/callable objectives have no declared field contract.  Keep
        # their historic velocity-only behavior while materializing available
        # fields for transform validation only.
        def available(name):
            return get(name) is not None
        names = {"I_RS"}
        if include_dose:
            names.update({"D_RS", "C_I_RS", "C_D_RS"})
        moving = {name for name in names if available(name)}
        masks = {name for name in {"M1", "M2", "M_RS"} if available(name)}
        requirements = Stage2FieldRequirements(
            fixed_fields=frozenset({"I2"} if available("I2") else ()),
            moving_fields=frozenset(moving),
            native_fields=frozenset({"D1"} if include_dose and available("D1") else ()),
            mask_groups=frozenset(masks if include_masks else ()),
            confidence_fields=frozenset({"C_safe", "W_CT", "W_keep"}) if confidence is not None else frozenset(),
        )
    scalar_resampler = (
        _resample_scalar_field
        if resample_scalar_field is None
        else resample_scalar_field
    )
    return materialize_stage2_bundle(
        inputs,
        confidence,
        source_geometry,
        target_geometry,
        dtype,
        device,
        requirements,
        resample_scalar_field=scalar_resampler,
    )


def _warp(bundle: Mapping[str, Any], velocity: torch.Tensor, geometry: SpatialGeometry, squaring_steps: int, *, phi: torch.Tensor | None = None, transform_validity: torch.Tensor | None = None, retain_support: bool = True) -> dict[str, Any]:
    if phi is None or transform_validity is None:
        phi, transform_validity = exp_svf(velocity, geometry, squaring_steps=squaring_steps)
    def sample(value: torch.Tensor, mode: str = "linear"):
        if value.ndim == 3: value = value[None, None]
        elif value.ndim == 4: value = value[None]
        phi_for_warp = phi
        validity_for_warp = transform_validity
        if value.device != phi.device:
            phi_for_warp = phi.to(value.device)
            validity_for_warp = transform_validity.to(value.device)
        if retain_support:
            sampled, source_support = warp_pull(
                value,
                phi_for_warp,
                geometry,
                mode=mode,
                return_validity=True,
            )
            support = source_support & validity_for_warp
            sampled = sampled.masked_fill(~support[:, None], 0.0)
        else:
            sampled = warp_pull(
                value,
                phi_for_warp,
                geometry,
                mode=mode,
                return_validity=False,
            )
            support = None
            sampled = sampled.masked_fill(~validity_for_warp[:, None], 0.0)
        if sampled.device != phi.device:
            sampled = sampled.to(phi.device)
            if support is not None:
                support = support.to(phi.device)
        return (sampled, support) if retain_support else (sampled, None)
    out = {"delta_phi": phi, "transform_validity": transform_validity}
    for name, mode in (("I_RS", "linear"), ("D_RS", "linear"), ("C_I_RS", "linear"), ("C_D_RS", "linear")):
        if name not in bundle:
            continue
        value, support = sample(bundle[name], mode)
        out[name] = value
        out[name + "_support"] = support
    if "M_RS" in bundle:
        out["M_RS"] = {k: sample(v, "linear")[0][0, 0] for k, v in bundle["M_RS"].items()}
    if "D1" in bundle:
        out["D1"] = bundle["D1"]
    if "M1" in bundle:
        out["M1"] = bundle["M1"]
    if "M2" in bundle:
        out["M2"] = bundle["M2"]
    return out

def _extract_loss(value: Any, context: dict[str, Any]) -> torch.Tensor:
    if hasattr(value, "total_loss"): value = value.total_loss
    elif isinstance(value, Mapping): value = value.get("total", value.get("loss"))
    if not isinstance(value, torch.Tensor): value = torch.as_tensor(value, dtype=context["velocity"].dtype, device=context["velocity"].device)
    return value.mean() if value.ndim else value


def _loss(objective: Any, context: dict[str, Any]) -> torch.Tensor:
    if objective is None: return context["velocity"].sum() * 0.0 if context["mode"] == "Z0" else (context["velocity"] ** 2).mean()
    if hasattr(objective, "forward") and hasattr(objective, "weights"):
        if context.get("skip_monolithic_objective"):
            return context["velocity"].sum() * 0.0
        with torch.no_grad():
            invoke = objective if callable(objective) else objective.forward
            result = invoke(**context.get("objective_inputs", {"zero_reference": context["velocity"].sum() * 0.0}))
        context["objective_result"] = result
        return _extract_loss(result, context)
    if callable(objective): return _extract_loss(objective(context), context)
    raise TypeError("objective must be callable or Stage2Objective")

def _signature(case_id: str, experiment_id: str, dose_selection: str, level: int, config: Stage2OptimizationConfig, experiment: Any, objective_provenance: Any, geometry: SpatialGeometry) -> dict[str, Any]:
    def stable(value: Any) -> Any:
        if hasattr(value, "__dataclass_fields__"):
            return {key: stable(item) for key, item in asdict(value).items()}
        if isinstance(value, Mapping):
            return {str(key): stable(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [stable(item) for item in value]
        if isinstance(value, torch.dtype):
            return str(value)
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)
    optimizer_config = stable(config)
    if config.local_safe_update_policy is None:
        for name in (
            "local_safe_update_policy",
            "local_safe_update_config_path",
            "local_safe_update_config_sha256",
        ):
            optimizer_config.pop(name, None)
    return {
        "case_id": case_id,
        "experiment_id": experiment_id,
        "dose_selection": dose_selection,
        "level": int(level),
        "optimizer_config": optimizer_config,
        "scientific_config": stable(experiment) if experiment is not None else None,
        "objective_provenance": stable(objective_provenance),
        "geometry": {
            "shape_zyx": list(geometry.shape_zyx),
            "spacing_xyz_mm": list(geometry.spacing_xyz_mm),
            "origin_xyz_mm": list(geometry.origin_xyz_mm),
            "direction_xyz": geometry.direction_xyz.tolist(),
        },
    }

def _save_checkpoint(path: Path, velocity: torch.Tensor, signature: dict[str, Any], completed_steps: int, status: str, parameterization_state: Mapping[str, Any] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"velocity": velocity.detach().cpu(), "signature": signature, "completed_steps": completed_steps, "status": status}
    if parameterization_state is not None:
        payload["parameterization_state"] = dict(parameterization_state)
    torch.save(payload, path)


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> str:
    """Atomically replace a bounded checkpoint and return its SHA-256."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


ROI_DVH_DIAGNOSTICS_SCHEMA_VERSION = 1
_POLICY_COLUMNS = ["run_id", "case_id", "experiment_id", "level", "level_factor", "step_in_level", "global_step", "learning_rate", "ct_active", "dose_active", "keep_active", "smooth_active", "jac_active", "cov_active", "raw_L_CT", "raw_L_dose", "raw_L_keep", "raw_L_smooth", "raw_L_jac", "raw_L_cov", "weighted_L_CT", "weighted_L_dose", "weighted_L_keep", "weighted_L_smooth", "weighted_L_jac", "weighted_L_cov", "velocity_mean", "velocity_p50", "velocity_p95", "velocity_p99", "velocity_max", "displacement_mean", "displacement_p50", "displacement_p95", "displacement_p99", "displacement_max", "jacobian_min", "jacobian_p01", "jacobian_p05", "jacobian_median", "jacobian_p95", "jacobian_p99", "fold_count", "fold_fraction", "coverage_loss", "loss_total", "detJ_min", "detJ_max", "coverage_valid_fraction", "support_fraction", "gradient_norm", "accepted_step", "roi_dvh_diagnostics_schema_version", "roi_dvh_diagnostics_json"]


def _scalar(value: Any, default: float = 0.0) -> float:
    if value is None: return default
    if isinstance(value, torch.Tensor): return float(value.detach().mean().cpu())
    try: return float(value)
    except (TypeError, ValueError): return default


def _roi_dvh_history_payload(objective_result: Any) -> dict[str, Any] | None:
    """Normalize detached Soft-DVH diagnostics for accepted history records."""
    diagnostics = getattr(objective_result, "diagnostics", None)
    if not isinstance(diagnostics, Mapping):
        return None
    dose = diagnostics.get("dose")
    if not isinstance(dose, Mapping):
        return None
    per_roi = dose.get("per_roi")
    representation = dose.get("dose_representation")
    if not isinstance(per_roi, Mapping) or not isinstance(representation, Mapping):
        return None
    return {
        "schema_version": ROI_DVH_DIAGNOSTICS_SCHEMA_VERSION,
        "dose_representation": dict(representation),
        "rois": {str(name): dict(values) for name, values in per_roi.items()},
    }

def _memory_diagnostics(device: torch.device) -> dict[str, Any]:
    """Capture bounded allocator diagnostics without retaining scientific tensors."""
    result: dict[str, Any] = {"device": str(device)}
    if device.type == "cuda" and torch.cuda.is_available():
        result.update({
            "cuda_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "cuda_reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        })
    try:
        import resource
        result["max_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (ImportError, AttributeError, OSError):
        result["max_rss_bytes"] = None
    return result


def _set_optimizer_learning_rate(optimizer: Any, learning_rate: float) -> None:
    """Set the rate used by the next optimizer update."""

    if optimizer is None:
        return
    for group in optimizer.param_groups:
        group["lr"] = float(learning_rate)


def _clone_optimizer_state(optimizer: Any) -> dict[str, Any]:
    """Snapshot Adam moments and param-group hyperparameters."""

    return copy.deepcopy(optimizer.state_dict())


def _restore_optimizer_state(optimizer: Any, payload: dict[str, Any]) -> None:
    """Restore a previously cloned optimizer state exactly."""

    if isinstance(optimizer, CPUStagedAdam):
        optimizer.load_state_dict(payload)
        return
    optimizer.state.clear()
    optimizer.load_state_dict(payload)


def _restore_velocity(parameterization: VelocityParameterization, snapshot: torch.Tensor) -> None:
    with torch.no_grad():
        _raw_velocity(parameterization).copy_(snapshot)


def _jacobian_safety_failure(
    *,
    det: torch.Tensor,
    jac_valid: torch.Tensor,
    phi: torch.Tensor,
    transform_validity: torch.Tensor,
    warped: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    """Return a fail-closed status using the same det <= 0 criterion as the loop."""

    if transform_validity.any() and not torch.isfinite(phi[transform_validity]).all():
        return "failed_nonfinite", "nonfinite SVF transform on valid support"
    if not jac_valid.any() or not torch.isfinite(det[jac_valid]).all():
        return "failed_nonfinite", "nonfinite Jacobian determinant"
    if (det[jac_valid] <= 0).any():
        return "failed_folding", "non-positive Jacobian determinant"
    valid_fields, field_failure = _validate_warped_fields(warped)
    if not valid_fields:
        return "failed_nonfinite", field_failure
    return None, None


def _m2_masks(inputs: Any) -> Mapping[str, Any] | None:
    value = inputs.get("M2") if isinstance(inputs, Mapping) else getattr(inputs, "M2", None)
    return value if isinstance(value, Mapping) else None


def _anatomy_event_metrics(clinical: Mapping[str, Any], external: Mapping[str, Any] | None) -> dict[str, Any]:
    payload = {
        "clinical_new_oob_count": clinical["new_oob_count"],
        "clinical_identity_valid_count": clinical["identity_valid_count"],
        "clinical_new_oob_fraction": clinical["new_oob_fraction"],
        "clinical_new_oob_faces": dict(clinical["new_oob_faces"]),
        "clinical_new_oob_face_count": clinical["new_oob_face_count"],
        "clinical_new_oob_interior_count": clinical["new_oob_interior_count"],
        "clinical_per_roi": {
            str(name): dict(metrics)
            for name, metrics in clinical.get("per_roi", {}).items()
        },
    }
    if external is not None:
        payload.update(
            {
                "external_new_oob_count": external["new_oob_count"],
                "external_identity_valid_count": external["identity_valid_count"],
                "external_new_oob_fraction": external["new_oob_fraction"],
                "external_new_oob_faces": dict(external["new_oob_faces"]),
            }
        )
    return payload


def _anatomy_fov_candidate_failure(
    clinical: torch.Tensor | None,
    identity_valid: torch.Tensor | None,
    velocity: torch.Tensor,
    geometry: SpatialGeometry,
    squaring_steps: int,
    config: AnatomyFOVConfig,
    *,
    external: torch.Tensor | None = None,
    clinical_rois: Mapping[str, torch.Tensor] | None = None,
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    if clinical is None or identity_valid is None:
        return "failed_anatomy_fov", "configured C2 clinical ROIs are required for anatomy-FOV safety", None
    try:
        candidate_valid = residual_pull_centers_in_fov(
            velocity,
            geometry,
            squaring_steps=squaring_steps,
        )
        clinical_metrics = anatomy_fov_metrics(
            clinical,
            identity_valid,
            candidate_valid,
            occupancy_threshold=config.occupancy_threshold,
        )
        clinical_metrics["per_roi"] = {
            str(name): anatomy_fov_metrics(
                mask,
                identity_valid,
                candidate_valid,
                occupancy_threshold=config.occupancy_threshold,
            )
            for name, mask in (clinical_rois or {}).items()
        }
        external_metrics = None
        if external is not None:
            external_metrics = anatomy_fov_metrics(
                external,
                identity_valid,
                candidate_valid,
                occupancy_threshold=config.occupancy_threshold,
            )
    except FloatingPointError as exc:
        return "failed_nonfinite", f"anatomy-FOV transform validation: {exc}", None
    except (TypeError, ValueError, RuntimeError) as exc:
        return "failed_anatomy_fov", f"anatomy-FOV metrics invalid: {exc}", None
    status, reason, would_violate, strict_reason = anatomy_fov_assessment(
        clinical_metrics, config
    )
    payload = _anatomy_event_metrics(clinical_metrics, external_metrics)
    payload.update(
        {
            "enforcement_mode": config.enforcement_mode,
            "would_violate_strict_policy": bool(would_violate),
            "strict_policy_reason": strict_reason,
        }
    )
    return status, reason, payload


def _policy_row(record: dict[str, Any], global_step: int, *, run_id: str = "", case_id: str = "", experiment_id: str = "", level_factor: int = 0, learning_rate: float = 0.0) -> dict[str, Any]:
    raw = record.get("raw", {}); weighted = record.get("weighted", {}); active = record.get("active", {}); jac = record.get("jacobian", {})
    row = {name: 0.0 for name in _POLICY_COLUMNS}
    row["coverage_valid_fraction"] = ""
    row["support_fraction"] = ""
    row["roi_dvh_diagnostics_schema_version"] = ""
    row["roi_dvh_diagnostics_json"] = ""
    row.update({"run_id": run_id, "case_id": case_id, "experiment_id": experiment_id, "level_factor": level_factor, "learning_rate": learning_rate, "global_step": global_step, "level": record["level"], "step_in_level": record["step"] + 1, "loss_total": record["loss"], "detJ_min": jac.get("min", 1.0), "detJ_max": jac.get("max", 1.0), "jacobian_p01": jac.get("p01", 1.0), "jacobian_p05": jac.get("p05", 1.0), "jacobian_median": jac.get("median", 1.0), "jacobian_p95": jac.get("p95", 1.0), "jacobian_p99": jac.get("p99", 1.0), "fold_count": jac.get("fold_count", 0), "fold_fraction": jac.get("fold_fraction", 0.0), "coverage_valid_fraction": record.get("coverage_valid_fraction", ""), "support_fraction": record.get("support_fraction", ""), "coverage_loss": _scalar(weighted.get("cov")), "gradient_norm": record.get("gradient_norm", 0.0), "velocity_mean": record.get("velocity_stats", {}).get("mean", 0.0), "velocity_p50": record.get("velocity_stats", {}).get("p50", 0.0), "velocity_p95": record.get("velocity_stats", {}).get("p95", 0.0), "velocity_p99": record.get("velocity_stats", {}).get("p99", 0.0), "velocity_max": record.get("velocity_stats", {}).get("max", 0.0), "displacement_mean": record.get("displacement_stats", {}).get("mean", 0.0), "displacement_p50": record.get("displacement_stats", {}).get("p50", 0.0), "displacement_p95": record.get("displacement_stats", {}).get("p95", 0.0), "displacement_p99": record.get("displacement_stats", {}).get("p99", 0.0), "displacement_max": record.get("displacement_stats", {}).get("max", 0.0)})
    for source, prefix in ((raw, "raw_L_"), (weighted, "weighted_L_")):
        for name, suffix in (("ct", "CT"), ("dose", "dose"), ("keep", "keep"), ("smooth", "smooth"), ("jac", "jac"), ("cov", "cov")):
            value = source.get(name); row[prefix + suffix] = ("" if value is None and prefix == "raw_L_" else (0.0 if value is None else float(value)))
    for name in ("ct", "dose", "keep", "smooth", "jac", "cov"):
        row[name + "_active"] = bool(active.get(name, False))
    payload = record.get("roi_dvh_diagnostics")
    row["accepted_step"] = record.get("accepted_step", record.get("step", ""))
    if isinstance(payload, Mapping):
        row["roi_dvh_diagnostics_schema_version"] = payload.get("schema_version", "")
        row["roi_dvh_diagnostics_json"] = json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        )
    return row
def _write_level_summary(path: Path, level: dict[str, Any], rows: list[dict[str, Any]], signature: dict[str, Any], checkpoint_ref: str, run_id: str) -> None:
    last = rows[-1] if rows else {}
    initial = level.get("initial_state")
    selected = level.get("best_state_metrics") or last
    jac = selected.get("jacobian", {})
    configured_rates = signature.get("optimizer_config", {}).get("learning_rates", [None])
    fallback_rate = configured_rates[level["level"]] if level["level"] < len(configured_rates) else None
    payload = {"run_id": run_id, "case_id": signature.get("case_id"), "experiment_id": signature.get("experiment_id"), "level": level["level"], "level_factor": level["factor"], "learning_rate": level.get("learning_rate", fallback_rate), "configured_steps": level["configured_steps"], "requested_steps": level.get("requested_steps"), "min_steps": level.get("min_steps"), "max_steps": level.get("max_steps"), "optimizer_steps": level["optimizer_steps"], "status": level["status"], "termination_reason": level.get("termination_reason"), "scheduler_events": level.get("scheduler_events", []), "duration_seconds": level.get("duration_seconds"), "start_loss": (initial.get("loss") if initial is not None else (rows[0]["loss"] if rows else None)), "end_loss": last.get("loss"), "final_total_loss": selected.get("loss"), "raw_losses": selected.get("raw", {}), "weighted_losses": selected.get("weighted", {}), "velocity_stats": selected.get("velocity_stats", {}), "displacement_stats": selected.get("displacement_stats", {}), "jacobian": jac, "coverage_valid_fraction": selected.get("coverage_valid_fraction"), "support_fraction": selected.get("support_fraction"), "coverage_loss": _scalar(selected.get("weighted", {}).get("cov")), "roi_dvh_diagnostics": selected.get("roi_dvh_diagnostics"), "memory": level.get("memory", {}), "geometry": signature.get("geometry"), "checkpoint": checkpoint_ref, "initial_state": initial, "terminal_state": level.get("terminal_state"), "best_state": level.get("best_state"), "selected_state": level.get("selected_state"), "best_state_restored": bool(level.get("best_state_restored", False)), "best_state_revalidation": level.get("best_state_revalidation"), "boundary_pilot_diagnostics": level.get("boundary_pilot_diagnostics")}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

def _forward_transform(bundle: Mapping[str, Any], velocity: torch.Tensor, geometry: SpatialGeometry, squaring_steps: int, *, inference: bool, compute_jacobian: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
    context = torch.inference_mode() if inference else nullcontext()
    with context:
        phi, transform_validity = exp_svf(velocity, geometry, squaring_steps=squaring_steps)
        if compute_jacobian:
            det, jac_valid = physical_pull_jacobian(phi, geometry, validity=transform_validity)
        else:
            det = jac_valid = None
        if any(name in bundle for name in ("I_RS", "D_RS", "C_I_RS", "C_D_RS", "M_RS")):
            warped = _warp(bundle, velocity, geometry, squaring_steps, phi=phi, transform_validity=transform_validity, retain_support=False)
        else:
            warped = {"delta_phi": phi, "transform_validity": transform_validity}
    if compute_jacobian:
        warped["detJ"] = det
        warped["jacobian_validity"] = jac_valid
    return phi, transform_validity, det, jac_valid, warped


def run_stage2(*, inputs: Any, frozen_confidence: Any, parameterization: VelocityParameterization, objective: Any, run_config: Stage2OptimizationConfig, output_dir: str | Path | None = None, mode: str = "A1", experiment: Any = None, case_id: str | None = None, experiment_id: str | None = None, dose_selection: str | None = None, restart_from: str | Path | None = None, parameterization_factory: Any = None, run_id: str | None = None, parameterized_input_identity: Mapping[str, str] | None = None, after_materialized_field: Any = None, after_anatomy_roi_materialized: Any = None, resample_scalar_field: Callable[..., torch.Tensor] | None = None, native_jacobian_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None, native_integrator_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None, native_integrator_runtime: Mapping[str, Any] | None = None, after_final_field_release: Callable[[], None] | None = None, native_anatomy_fov_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None, native_anatomy_fov_runtime: Mapping[str, Any] | None = None, after_native_anatomy_roi: Callable[[], None] | None = None, saved_tensor_policy: Literal["cpu", "device"] = "cpu") -> Stage2RunResult:
    if isinstance(inputs, Mapping) and (inputs.get("has_c2_dose") or inputs.get("fixed_dose") is not None or inputs.get("C2_dose") is not None): raise ValueError("fixed/C2 dose must never enter Stage2")
    backend_id = getattr(parameterization, "backend_id", "direct_svf")
    if backend_id not in {"direct_svf", "parameterized_svf"}:
        raise ValueError(f"unsupported Stage-2 parameterization backend: {backend_id!r}")
    if resample_scalar_field is not None and not callable(resample_scalar_field):
        raise TypeError("resample_scalar_field must be callable or None")
    if resample_scalar_field is not None and backend_id != "parameterized_svf":
        raise ValueError(
            "custom scalar resampling is restricted to Parameterized-SVF"
        )
    if native_jacobian_fn is not None and not callable(native_jacobian_fn):
        raise TypeError("native_jacobian_fn must be callable or None")
    if native_jacobian_fn is not None and backend_id != "parameterized_svf":
        raise ValueError(
            "custom native Jacobian calculation is restricted to Parameterized-SVF"
        )
    if native_integrator_fn is not None and not callable(native_integrator_fn):
        raise TypeError("native_integrator_fn must be callable or None")
    if native_integrator_fn is not None and backend_id != "parameterized_svf":
        raise ValueError(
            "custom native integration is restricted to Parameterized-SVF"
        )
    if native_integrator_runtime is not None and not isinstance(
        native_integrator_runtime, Mapping
    ):
        raise TypeError("native_integrator_runtime must be a mapping or None")
    if native_integrator_runtime is not None and native_integrator_fn is None:
        raise ValueError(
            "native_integrator_runtime requires native_integrator_fn"
        )
    if native_integrator_runtime is not None and backend_id != "parameterized_svf":
        raise ValueError(
            "native integration runtime metadata is restricted to Parameterized-SVF"
        )
    if after_final_field_release is not None and not callable(after_final_field_release):
        raise TypeError("after_final_field_release must be callable or None")
    if after_final_field_release is not None and backend_id != "parameterized_svf":
        raise ValueError("final-field release hook is restricted to Parameterized-SVF")
    if native_anatomy_fov_fn is not None and not callable(native_anatomy_fov_fn):
        raise TypeError("native_anatomy_fov_fn must be callable or None")
    _validate_native_anatomy_fov_runtime(native_anatomy_fov_fn, native_anatomy_fov_runtime)
    if after_native_anatomy_roi is not None and not callable(after_native_anatomy_roi):
        raise TypeError("after_native_anatomy_roi must be callable or None")
    if any(item is not None for item in (
        native_anatomy_fov_fn, native_anatomy_fov_runtime, after_native_anatomy_roi
    )) and backend_id != "parameterized_svf":
        raise ValueError("native anatomy-FOV runtime is restricted to Parameterized-SVF")
    if saved_tensor_policy not in {"cpu", "device"}:
        raise ValueError("saved_tensor_policy must be 'cpu' or 'device'")
    if backend_id != "parameterized_svf" and saved_tensor_policy != "cpu":
        raise ValueError(
            "device saved-tensor policy is restricted to Parameterized-SVF"
        )
    if (
        backend_id == "parameterized_svf"
        and saved_tensor_policy == "device"
        and mode != "Z0"
        and (
            isinstance(inputs, Mapping)
            or not hasattr(objective, "active_requirements")
            or not hasattr(objective, "active_term_factories")
        )
    ):
        raise ValueError(
            "device saved-tensor policy requires the production Stage-2 objective path"
        )
    if backend_id == "parameterized_svf":
        if run_config.scheduler_mode != "fixed" or run_config.local_safe_update_policy is not None:
            raise ValueError("parameterized_svf v1 requires fixed scheduling without local safe-update")
        expected_identity_keys = {
            "stage1_manifest_sha256", "case_manifest_sha256",
            "native_dose_cache_manifest_sha256",
        }
        if (
            not isinstance(parameterized_input_identity, Mapping)
            or set(parameterized_input_identity) != expected_identity_keys
            or any(
                not isinstance(value, str)
                or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
                for value in parameterized_input_identity.values()
            )
        ):
            raise ValueError(
                "parameterized_svf v1 requires pinned Stage-1, case-manifest, and native-dose-cache SHA-256 identities"
            )
        if (
            getattr(parameterization, "boundary_anchor", None) is not None
            or getattr(parameterization, "image_boundary_constraint", None) is not None
            or run_config.image_boundary_constraint_provenance is not None
        ):
            raise ValueError("parameterized_svf v1 does not support boundary combinations")
    if after_materialized_field is not None and not callable(after_materialized_field):
        raise TypeError("after_materialized_field must be callable or None")
    if after_anatomy_roi_materialized is not None and not callable(
        after_anatomy_roi_materialized
    ):
        raise TypeError("after_anatomy_roi_materialized must be callable or None")
    if (
        run_config.level_factors[-1] != 1
        and run_config.allow_incomplete_full_resolution
        and not str(run_config.optimization_resolution_reason or "").strip()
    ):
        raise ValueError(
            "authorized reduced-resolution execution requires an explicit reason"
        )
    _ensure_not_completed(output_dir)
    geometry = _geometry(inputs)
    case_id = case_id or getattr(inputs, "case_id", "synthetic")
    experiment_id = experiment_id or mode
    if dose_selection is None:
        dose_selection = str(getattr(experiment, "run_selection_id", "plan_1"))
    run_id = run_id or experiment_id
    adaptive_enabled = bool(
        run_config.scheduler_mode == "adaptive" and mode != "Z0"
    )
    adaptive_config = (
        run_config.scheduler_config or AdaptiveSchedulerConfig()
        if adaptive_enabled
        else None
    )
    scheduler = (
        AdaptiveScheduler(adaptive_config)
        if adaptive_config is not None
        else None
    )
    scheduler_stop_requested = False
    objective_identity = getattr(objective, "stage2_provenance", None)
    objective_provenance = objective_identity() if objective_identity is not None else {
        "type": f"{type(objective).__module__}.{type(objective).__qualname__}"
    }
    parameterization_identity = None
    if backend_id == "parameterized_svf":
        parameterization_identity = parameterization.identity()
        objective_provenance = dict(objective_provenance)
        objective_provenance["parameterization"] = parameterization_identity
        objective_provenance["input_manifests"] = dict(parameterized_input_identity)
        objective_provenance["saved_tensor_policy"] = saved_tensor_policy
    use_zero_proxy_safety = objective_uses_zero_proxy_schema(objective)
    local_safe_update_policy = run_config.local_safe_update_policy
    use_local_safe_update = local_safe_update_policy is not None and mode != "Z0"
    native_candidate_context = None
    if local_safe_update_policy is not None:
        if mode == "Z0":
            raise ValueError("local safe-update policy is not compatible with Z0 mode")
        if not use_zero_proxy_safety:
            raise ValueError(
                "local safe-update policy requires schema-v2 zero-proxy safety"
            )
        if run_config.jacobian_safety_backtracking is None:
            raise ValueError(
                "local safe-update policy requires Jacobian candidate safety"
            )
        if run_config.anatomy_fov is None or len(
            run_config.anatomy_fov_clinical_rois or ()
        ) != 5:
            raise ValueError(
                "local safe-update policy requires the configured five-ROI C2 union"
            )
        if (
            run_config.image_boundary_constraint_provenance is not None
            or getattr(parameterization, "image_boundary_constraint", None) is not None
        ):
            raise ValueError(
                "local safe-update policy is incompatible with image-boundary constraints"
            )
        if getattr(parameterization, "boundary_anchor", None) is not None:
            raise ValueError(
                "local safe-update policy is incompatible with boundary_anchor"
            )
        if not local_safe_update_policy.native_preacceptance:
            raise ValueError(
                "local safe-update policy requires native preacceptance"
            )
        native_candidate_context = (
            native_candidate_safety.prepare_native_candidate_context(
                inputs=inputs,
                source_geometry=geometry,
                native_geometry=geometry,
                run_config=run_config,
            )
        )
    zero_proxy_policy = None
    if use_zero_proxy_safety:
        zero_proxy_policy = {
            "policy_id": ZERO_PROXY_SUPPORT_POLICY_ID,
            "support_regression_tolerance": ZERO_PROXY_SUPPORT_TOLERANCE,
            "dose_gradient_projection": ZERO_PROXY_DOSE_GRADIENT_PROJECTION,
            "identity_support_baseline": IDENTITY_SUPPORT_BASELINE,
            "identity_retention_floor": IDENTITY_RETENTION_FLOOR,
            "invalid_mapping_classification": (
                ZERO_PROXY_INVALID_MAPPING_CLASSIFICATION
            ),
            "nonfinite_velocity_classification": (
                ZERO_PROXY_NONFINITE_VELOCITY_CLASSIFICATION
            ),
            "nonfinite_valid_transform_classification": (
                ZERO_PROXY_NONFINITE_VALID_TRANSFORM_CLASSIFICATION
            ),
            "identity_baseline_squaring_steps": int(run_config.squaring_steps),
            "required_checks": list(ZERO_PROXY_MAPPING_GUARD_STAGES),
        }
        objective_provenance = dict(objective_provenance)
        objective_provenance["derived_zero_proxy_safety_policy"] = dict(
            zero_proxy_policy
        )
    pyramid = GeometryPyramid.from_geometry(geometry, run_config.level_factors)
    current = parameterization
    required_boundary_snapshots = ["native.finalization"]
    for factor in (4, 2):
        if int(factor) in {int(value) for value in run_config.level_factors}:
            required_boundary_snapshots.extend(
                (f"factor{factor}.entry", f"factor{factor}.completion")
            )
    boundary_pilot_diagnostics = initialize_diagnostics(
        getattr(parameterization, "image_boundary_constraint", None),
        required_snapshot_names=required_boundary_snapshots,
    )
    history: list[dict[str, Any]] = []; levels: list[dict[str, Any]] = []; status = "completed"; failure = None; last_warped: Mapping[str, Any] | None = None; restart_level = 0
    restart_source: dict[str, Any] | None = None
    jacobian_safety_events: list[dict[str, Any]] = []
    anatomy_fov_events: list[dict[str, Any]] = []
    zero_proxy_safety_events: list[dict[str, Any]] = []
    local_safe_update_events: list[dict[str, Any]] = []
    local_safe_update_level_configs: list[dict[str, Any]] = []
    safety = run_config.jacobian_safety_backtracking
    anatomy_cfg = run_config.anatomy_fov
    use_jacobian_safety = safety is not None and mode != "Z0"
    use_anatomy_fov = anatomy_cfg is not None and mode != "Z0"
    use_candidate_safety = (
        use_jacobian_safety or use_anatomy_fov or use_zero_proxy_safety
    )
    run_started = time.perf_counter()
    level_runtime_records: list[dict[str, Any]] = []
    history_file = None; history_writer = None; log_file = None
    if output_dir is not None:
        out_path = Path(output_dir); out_path.mkdir(parents=True, exist_ok=True)
        history_file = (out_path / "optimization_history.csv").open("w", newline="", encoding="utf-8")
        history_writer = csv.DictWriter(history_file, fieldnames=_POLICY_COLUMNS); history_writer.writeheader(); history_file.flush()
        log_file = (out_path / "run.log").open("a", encoding="utf-8", buffering=1); log_file.write(f"run start mode={mode} case_id={case_id} device={run_config.device} dtype={run_config.dtype} factors={run_config.level_factors} steps={run_config.steps_per_level} squaring_steps={run_config.squaring_steps} scheduler_mode={run_config.scheduler_mode}\n"); log_file.flush()
    if restart_from is not None:
        payload = torch.load(Path(restart_from), map_location="cpu", weights_only=False)
        checkpoint_status = payload.get("status")
        if checkpoint_status != "completed":
            if adaptive_enabled:
                raise ValueError(
                    "exact adaptive mid-level progress restart is not supported; "
                    "restart must reference a completed level checkpoint"
                )
            raise ValueError("restart must reference a completed level checkpoint")
        level_saved = int(payload["signature"]["level"])
        if level_saved < 0 or level_saved >= len(run_config.level_factors):
            raise ValueError("restart checkpoint level is outside the current pyramid")
        completed_steps = int(payload.get("completed_steps", -1))
        if mode == "Z0":
            valid_checkpoint = completed_steps == 0
        elif adaptive_enabled:
            scheduler_level = run_config.scheduler_config.level(
                int(run_config.level_factors[level_saved])
            )
            valid_checkpoint = 1 <= completed_steps <= int(scheduler_level.max_steps)
        else:
            valid_checkpoint = completed_steps == int(run_config.steps_per_level[level_saved])
        if not valid_checkpoint:
            raise ValueError("restart must reference a completed level checkpoint")
        expected = _signature(case_id, experiment_id, dose_selection, level_saved, run_config, experiment, objective_provenance, pyramid.level(level_saved).geometry)
        if payload.get("signature") != expected: raise ValueError("restart checkpoint provenance/configuration/geometry mismatch")
        if parameterization_factory is None: raise TypeError("parameterization_factory is required for restart")
        if backend_id == "parameterized_svf":
            saved_state = payload.get("parameterization_state")
            if not isinstance(saved_state, Mapping) or saved_state.get("backend") != backend_id:
                raise ValueError("restart checkpoint parameterization backend mismatch")
            if (
                saved_state.get("basis_id") != parameterization_identity["basis_id"]
                or saved_state.get("control_spacing_mm")
                != parameterization_identity["control_spacing_mm"]
            ):
                raise ValueError("restart checkpoint parameterization configuration mismatch")
            current = parameterization_factory(pyramid.level(level_saved).geometry, saved_state)
            restored_identity = getattr(current, "identity", lambda: None)()
            if (
                restored_identity != parameterization_identity
                or not same_grid(current.geometry, pyramid.level(level_saved).geometry)
            ):
                raise ValueError("restart checkpoint parameterization identity mismatch")
            restored_state = getattr(current, "checkpoint_state", lambda: None)()
            saved_coefficients = saved_state.get("coefficients")
            restored_coefficients = (
                restored_state.get("coefficients")
                if isinstance(restored_state, Mapping) else None
            )
            if (
                not isinstance(restored_state, Mapping)
                or any(
                    restored_state.get(key) != saved_state.get(key)
                    for key in ("backend", "basis_id", "control_spacing_mm")
                )
                or not isinstance(saved_coefficients, torch.Tensor)
                or not isinstance(restored_coefficients, torch.Tensor)
                or saved_coefficients.dtype != restored_coefficients.dtype
                or not torch.equal(saved_coefficients, restored_coefficients)
            ):
                raise ValueError("restart checkpoint parameterization coefficient state mismatch")
        else:
            current = parameterization_factory(pyramid.level(level_saved).geometry, payload["velocity"].to(dtype=run_config.dtype, device=run_config.device))
        restart_level = level_saved + 1
        restart_source = {
            "checkpoint": str(Path(restart_from).resolve()),
            "level": level_saved,
            "completed_steps": completed_steps,
        }
        # Preserve the completed source levels and their scheduler events in
        # the resumed run's audit trail.  The resumed history file contains
        # only new updates, while level identity and prior decisions remain
        # attributable to the immutable source checkpoint.
        source_dir = Path(restart_from).resolve().parent
        for prior_index in range(level_saved + 1):
            summary_path = source_dir / f"level_{prior_index:02d}_summary.json"
            if summary_path.is_file():
                try:
                    prior_summary = json.loads(summary_path.read_text(encoding="utf-8"))
                except (OSError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"restart source level summary is unreadable: {summary_path}"
                    ) from exc
                if not isinstance(prior_summary, dict):
                    raise ValueError(
                        f"restart source level summary must be a mapping: {summary_path}"
                    )
                levels.append(prior_summary)
                prior_boundary_diagnostics = prior_summary.get(
                    "boundary_pilot_diagnostics"
                )
                if isinstance(prior_boundary_diagnostics, Mapping):
                    prior_snapshots = prior_boundary_diagnostics.get("snapshots", {})
                    if isinstance(prior_snapshots, Mapping):
                        for snapshot_name, snapshot in prior_snapshots.items():
                            if snapshot_name in boundary_pilot_diagnostics["snapshots"]:
                                boundary_pilot_diagnostics["snapshots"][snapshot_name] = snapshot
                if scheduler is not None:
                    prior_events = prior_summary.get("scheduler_events", [])
                    if not isinstance(prior_events, list) or any(
                        not isinstance(event, dict) for event in prior_events
                    ):
                        raise ValueError(
                            f"restart source scheduler events must be a list of mappings: {summary_path}"
                        )
                    scheduler.events.extend(dict(event) for event in prior_events)
            else:
                levels.append({
                    "level": prior_index,
                    "factor": int(run_config.level_factors[prior_index]),
                    "status": "restarted_source",
                    "termination_reason": None,
                    "scheduler_events": [],
                })
    for level_index, level in enumerate(pyramid.levels):
        if level_index < restart_level: continue
        level_started = time.perf_counter()
        # Release prior-level GPU tensors before allocating the next grid.
        last_warped = None
        bundle = None
        warped = None
        zero_proxy_level_inputs: ZeroProxyLevelInputs | None = None
        phi = transform_validity = det = jac_valid = identity = None
        context = {}
        level_confidence_cache = None
        level_event_start = len(scheduler.events) if scheduler is not None else 0
        if scheduler is not None:
            scheduler.start_level(level.factor)
        requested_steps = int(run_config.steps_per_level[level_index])
        if scheduler is not None:
            scheduler_level = scheduler.level_config
            steps = int(scheduler_level.max_steps)
            configured_steps = int(scheduler_level.max_steps)
            initial_learning_rate = scheduler.current_learning_rate
        else:
            scheduler_level = None
            steps = requested_steps
            configured_steps = requested_steps
            initial_learning_rate = float(run_config.learning_rates[level_index])
        if log_file is not None: log_file.write(f"level={level_index} start factor={level.factor} configured_steps={configured_steps} requested_steps={requested_steps} scheduler_mode={run_config.scheduler_mode}\n"); log_file.flush()
        if not same_grid(current.geometry, level.geometry):
            if backend_id == "parameterized_svf":
                current = current.with_target_geometry(level.geometry)
            else:
                transferred = transfer_velocity(_effective_velocity(current).detach(), current.geometry, level.geometry)
                if parameterization_factory is None: raise TypeError("parameterization_factory is required for pyramid transfer")
                current = parameterization_factory(level.geometry, transferred)
        if use_local_safe_update and getattr(current, "boundary_anchor", None) is not None:
            raise ValueError(
                "local safe-update policy is incompatible with boundary_anchor"
            )
        local_safe_update_configs = ()
        if use_local_safe_update:
            max_spacing_mm = max(float(value) for value in level.geometry.spacing_xyz_mm)
            local_safe_update_configs = (
                local_safe_update_policy.configs_for_level(max_spacing_mm)
            )
            local_safe_update_level_configs.append(
                {
                    "level_index": int(level_index),
                    "factor": int(level.factor),
                    "max_active_spacing_mm": max_spacing_mm,
                    "attempts": [asdict(config) for config in local_safe_update_configs],
                }
            )
        production_objective = bool(not isinstance(inputs, Mapping) and hasattr(objective, "active_requirements") and hasattr(objective, "active_term_factories"))
        scalar_resampler = (
            _resample_scalar_field
            if resample_scalar_field is None
            else resample_scalar_field
        )
        if production_objective and mode != "Z0":
            active_requirements = objective.active_requirements()
            if active_requirements.confidence_fields:
                level_confidence_cache = FrozenConfidenceCache(
                    frozen_confidence,
                    geometry,
                    level.geometry,
                    current.velocity().device,
                    resample_scalar_field=scalar_resampler,
                )
        if mode == "Z0":
            def has_scalar(name):
                return (inputs.get(name) if isinstance(inputs, Mapping) else getattr(inputs, name, None)) is not None
            requirements = Stage2FieldRequirements(
                fixed_fields=frozenset({"I2"} if has_scalar("I2") else ()),
                moving_fields=frozenset(name for name in ("I_RS", "D_RS", "C_I_RS", "C_D_RS") if has_scalar(name)),
                mask_groups=frozenset({"M_RS"} if has_scalar("M_RS") else ()),
            )
        elif production_objective:
            # The safety forward validates only the generic deformation and
            # Jacobian.  Each active loss obtains its declared fields through
            # a short-lived lazy context instead of retaining their union.
            requirements = Stage2FieldRequirements(needs_jacobian=True)
        else:
            requirements = None
        bundle = _resample_bundle(
            inputs,
            frozen_confidence,
            geometry,
            level.geometry,
            current.velocity().dtype,
            current.velocity().device,
            requirements=requirements,
            resample_scalar_field=scalar_resampler,
        )
        if use_zero_proxy_safety:
            try:
                zero_proxy_level_inputs = prepare_zero_proxy_level_inputs(
                    inputs=inputs,
                    source_geometry=geometry,
                    target_geometry=level.geometry,
                    projection_device=current.velocity().device,
                    squaring_steps=run_config.squaring_steps,
                    velocity_dtype=current.velocity().dtype,
                )
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                status = "failed_zero_proxy_support"
                failure = f"zero-proxy level support preparation: {exc}"
                zero_proxy_safety_events.append(
                    {
                        "event": "zero_proxy_safety_level_input_preparation",
                        "policy_id": ZERO_PROXY_SUPPORT_POLICY_ID,
                        "identity_baseline_squaring_steps": int(
                            run_config.squaring_steps
                        ),
                        "level_index": int(level_index),
                        "factor": int(level.factor),
                        "status": "failed",
                        "criterion": "frozen_support_and_fixed_canal_required",
                        "failure_reason": str(exc),
                    }
                )

        def record_zero_proxy_check(
            phase: str,
            checked_velocity: torch.Tensor,
            checked_phi: torch.Tensor,
            checked_validity: torch.Tensor,
            *,
            include_failure_masks: bool = False,
        ):
            if not use_zero_proxy_safety:
                return None
            if zero_proxy_level_inputs is None:
                raise RuntimeError("schema-v2 level support was not prepared")
            def validate(*, with_failure_masks: bool):
                try:
                    return (
                        validate_zero_proxy_level_state(
                            level_inputs=zero_proxy_level_inputs,
                            velocity=checked_velocity,
                            phi=checked_phi,
                            transform_validity=checked_validity,
                            chunk_depth=None,
                            include_failure_masks=with_failure_masks,
                        ),
                        None,
                    )
                except Exception as exc:
                    return (
                        ZeroProxySupportResult(
                            status="failed_zero_proxy_support",
                            reason="zero_proxy_validator_exception",
                            retryable=True,
                            diagnostics={},
                        ),
                        exc,
                    )

            # Mask materialization is a separate full-grid pass. Run it only
            # after an ordinary support check has localized a retryable failure.
            report, validation_exception = validate(with_failure_masks=False)
            if (
                include_failure_masks
                and report.status == "failed_zero_proxy_support"
                and report.retryable
                and report.reason != "zero_proxy_validator_exception"
            ):
                localized_report, localization_exception = validate(
                    with_failure_masks=True
                )
                zero_proxy_safety_events.append(
                    {
                        "event": f"zero_proxy_safety_{phase}_failure_mask_diagnostic",
                        "policy_id": ZERO_PROXY_SUPPORT_POLICY_ID,
                        "level_index": int(level_index),
                        "factor": int(level.factor),
                        "status": (
                            "passed"
                            if localization_exception is None
                            and localized_report.status == report.status
                            and localized_report.retryable
                            and localized_report.failure_masks is not None
                            else "failed"
                        ),
                        "failure_reason": (
                            None
                            if localization_exception is None
                            else str(localization_exception)[:500]
                        ),
                    }
                )
                if (
                    localization_exception is None
                    and localized_report.status == report.status
                    and localized_report.retryable
                ):
                    report = localized_report
            zero_proxy_safety_events.append(
                {
                    "event": f"zero_proxy_safety_{phase}",
                    "policy_id": ZERO_PROXY_SUPPORT_POLICY_ID,
                    "identity_baseline_squaring_steps": int(
                        run_config.squaring_steps
                    ),
                    "level_index": int(level_index),
                    "factor": int(level.factor),
                    "status": "passed" if report.passed else "failed",
                    "criterion": report.reason or "fixed_canal_mapping_and_support_contract",
                    "retryable": bool(report.retryable),
                    "failure_reason": report.reason,
                    **(
                        {
                            "validation_error_type": type(validation_exception).__name__,
                            "validation_error_message": str(validation_exception)[:500],
                        }
                        if validation_exception is not None
                        else {}
                    ),
                    **dict(report.diagnostics),
                }
            )
            return report

        anatomy_clinical_level = None
        anatomy_clinical_rois_level = None
        anatomy_external_level = None
        anatomy_identity_valid = None
        local_safe_update_union = None
        if use_anatomy_fov and status == "completed":
            try:
                names = run_config.anatomy_fov_clinical_rois
                if not names:
                    raise ValueError("configured C2 clinical ROIs are required for anatomy-FOV safety")
                if after_anatomy_roi_materialized is None:
                    anatomy_clinical_rois, _used = resolve_clinical_roi_masks(
                        _m2_masks(inputs),
                        names,
                        occupancy_threshold=anatomy_cfg.occupancy_threshold,
                    )
                    anatomy_clinical_rois_level = {
                        name: _resample_scalar_field(
                            mask.to(dtype=current.velocity().dtype),
                            geometry,
                            level.geometry,
                            current.velocity().dtype,
                            current.velocity().device,
                            mode="nearest",
                        )
                        for name, mask in anatomy_clinical_rois.items()
                    }
                    anatomy_clinical_level = None
                    for mask in anatomy_clinical_rois_level.values():
                        occupied = mask >= anatomy_cfg.occupancy_threshold
                        anatomy_clinical_level = (
                            occupied if anatomy_clinical_level is None else anatomy_clinical_level | occupied
                        )
                else:
                    level_velocity = current.velocity()
                    mask_dtype = level_velocity.dtype
                    mask_device = level_velocity.device
                    del level_velocity
                    (
                        anatomy_clinical_rois_level,
                        anatomy_clinical_level,
                        _used,
                    ) = prepare_clinical_roi_masks(
                        _m2_masks(inputs),
                        names,
                        geometry,
                        level.geometry,
                        occupancy_threshold=anatomy_cfg.occupancy_threshold,
                        dtype=mask_dtype,
                        device=mask_device,
                        after_roi=after_anatomy_roi_materialized,
                    )
                    anatomy_clinical_rois = None
                if anatomy_clinical_level is None or not bool(anatomy_clinical_level.any()):
                    raise ValueError("configured C2 clinical ROI union is empty at pyramid level")
                try:
                    anatomy_external, _ext_name = resolve_fixed_body_mask(_m2_masks(inputs))
                    anatomy_external_level = _resample_scalar_field(
                        anatomy_external,
                        geometry,
                        level.geometry,
                        current.velocity().dtype,
                        current.velocity().device,
                        mode="nearest",
                    )
                    del anatomy_external, _ext_name
                except (TypeError, ValueError):
                    anatomy_external_level = None
                anatomy_identity_valid = identity_residual_validity(
                    level.geometry,
                    dtype=current.velocity().dtype,
                    device=current.velocity().device,
                )
                del anatomy_clinical_rois, _used, names
            except (TypeError, ValueError) as exc:
                status, failure = "failed_anatomy_fov", str(exc)
        if (
            use_local_safe_update
            and anatomy_clinical_level is not None
            and anatomy_identity_valid is not None
        ):
            local_safe_update_union = (
                anatomy_clinical_level.to(dtype=torch.bool)
                & anatomy_identity_valid[0].to(dtype=torch.bool)
            ).detach()
        level_boundary_snapshots: dict[str, Any] = {}
        zero_proxy_entry_checked = False

        def capture_boundary_snapshot(
            snapshot_name: str,
            accepted_updates: int,
            termination: Mapping[str, Any] | None,
        ) -> dict[str, Any] | None:
            """Capture detached diagnostics without entering optimization."""

            nonlocal status, failure, zero_proxy_entry_checked
            should_capture = bool(
                boundary_pilot_diagnostics["enabled"]
                and int(level.factor) in (4, 2)
            )
            should_check_zero_proxy_entry = bool(
                use_zero_proxy_safety
                and not zero_proxy_entry_checked
                and snapshot_name.endswith(".entry")
            )
            if status != "completed" or not (
                should_capture or should_check_zero_proxy_entry
            ):
                return None
            try:
                effective = _effective_velocity(current).detach()
                with torch.inference_mode():
                    (
                        snapshot_phi,
                        snapshot_validity,
                        snapshot_det,
                        snapshot_jacobian_validity,
                        snapshot_warped,
                    ) = _forward_transform(
                        bundle if isinstance(bundle, Mapping) else {},
                        effective,
                        level.geometry,
                        run_config.squaring_steps,
                        inference=True,
                    )
                    if should_check_zero_proxy_entry:
                        entry_report = record_zero_proxy_check(
                            "level_entry", effective, snapshot_phi, snapshot_validity
                        )
                        zero_proxy_entry_checked = True
                        if entry_report is not None and not entry_report.passed:
                            status, failure = entry_report.status, entry_report.reason
                            return None
                    if not should_capture:
                        return None
                    snapshot_identity = identity_pull_grid(
                        level.geometry,
                        batch_size=effective.shape[0],
                        dtype=effective.dtype,
                        device=effective.device,
                    )
                    snapshot_anatomy_validity = None
                    if anatomy_clinical_rois_level is not None:
                        _residual_coordinates, snapshot_anatomy_validity = (
                            residual_pull_coordinates_in_fov(
                                effective,
                                level.geometry,
                                squaring_steps=run_config.squaring_steps,
                            )
                        )
                    snapshot = build_snapshot(
                        name=snapshot_name,
                        level_factor=int(level.factor),
                        geometry=level.geometry,
                        velocity=effective,
                        phi=snapshot_phi,
                        transform_validity=snapshot_validity,
                        displacement=snapshot_phi - snapshot_identity,
                        det=snapshot_det,
                        jacobian_validity=snapshot_jacobian_validity,
                        accepted_updates=int(accepted_updates),
                        termination=termination,
                        anatomy_rois=anatomy_clinical_rois_level,
                        anatomy_candidate_valid=(
                            snapshot_anatomy_validity
                            if anatomy_clinical_rois_level is not None
                            else None
                        ),
                        anatomy_occupancy_threshold=(
                            0.5 if anatomy_cfg is None else anatomy_cfg.occupancy_threshold
                        ),
                        dose_support=(
                            snapshot_warped.get("C_D_RS")
                            if isinstance(snapshot_warped, Mapping)
                            else None
                        ),
                    )
                    set_snapshot(boundary_pilot_diagnostics, snapshot)
                    level_boundary_snapshots[snapshot_name] = snapshot
            except Exception as exc:
                if should_capture:
                    error = {
                        "snapshot": str(snapshot_name),
                        "error": str(exc),
                        "phase": "engine",
                    }
                    boundary_pilot_diagnostics.setdefault("errors", []).append(error)
                    status = "failed_boundary_diagnostics"
                    failure = f"boundary pilot diagnostics: {exc}"
                else:
                    status = "failed_zero_proxy_support"
                    failure = f"zero-proxy level entry: {exc}"
                return None
            return snapshot

        capture_boundary_snapshot(
            f"factor{int(level.factor)}.entry",
            0,
            {"status": "in_progress", "phase": "level_entry"},
        )
        bind_geometry = getattr(objective, "bind_stage2_geometry", None)
        if bind_geometry is not None:
            bind_geometry(level.geometry)
        parameters = current.trainable_parameters()
        if mode == "Z0":
            optimizer = None
        elif current.velocity().device.type == "cuda":
            optimizer = CPUStagedAdam(
                parameters, lr=initial_learning_rate,
                betas=run_config.betas, eps=run_config.adam_epsilon,
                weight_decay=0.0,
            )
        else:
            optimizer = torch.optim.Adam(
                parameters, lr=initial_learning_rate,
                betas=run_config.betas, eps=run_config.adam_epsilon,
                weight_decay=0.0,
            )
        level_scheduler_decision = None
        scheduler_break_requested = False
        level_initial: dict[str, Any] | None = None
        level_best: dict[str, Any] | None = None
        level_terminal: dict[str, Any] | None = None
        best_checkpoint_path = (
            None if output_dir is None else Path(output_dir) / f"level_{level_index:02d}_best.pt"
        )
        level_signature = _signature(
            case_id,
            experiment_id,
            dose_selection,
            level_index,
            run_config,
            experiment,
            objective_provenance,
            level.geometry,
        )
        best_checkpoint_state_index: int | None = None

        def persist_level_best() -> None:
            nonlocal best_checkpoint_state_index
            if level_best is None or best_checkpoint_path is None:
                return
            payload = {
                "velocity": level_best["velocity"],
                "signature": level_signature,
                "status": "best_safe_state",
                "state_index": level_best["state_index"],
                "completed_optimizer_updates": level_best["completed_optimizer_updates"],
                "loss_total": level_best["loss_total"],
                "metrics": level_best["metrics"],
                "selection": {
                    "authority": "loss_total",
                    "best_relative_tolerance": float(adaptive_config.best_relative_tolerance),
                    "tie_break": "earliest_safe_state",
                },
            }
            digest = _atomic_torch_save(best_checkpoint_path, payload)
            level_best["checkpoint"] = best_checkpoint_path.name
            level_best["checkpoint_sha256"] = digest
            best_checkpoint_state_index = int(level_best["state_index"])
            level_best["event"]["checkpoint"] = best_checkpoint_path.name
            level_best["event"]["checkpoint_sha256"] = digest
        # Adaptive mode evaluates state zero and every state produced by an
        # optimizer update. This adds one state evaluation per level while
        # ensuring the final applied update is eligible and safety checked.
        loop_states = 1 if mode == "Z0" else steps + (1 if scheduler is not None else 0)
        loop_bound = loop_states
        step = 0
        retries_this_step = 0
        jacobian_retry_exhausted = False
        level_learning_rate = float(initial_learning_rate)
        level_safety_event_start = len(jacobian_safety_events)
        level_anatomy_event_start = len(anatomy_fov_events)
        level_zero_proxy_event_start = len(zero_proxy_safety_events)
        level_local_safe_update_event_start = len(local_safe_update_events)
        if use_candidate_safety and optimizer is not None:
            _set_optimizer_learning_rate(optimizer, level_learning_rate)
        while step < loop_bound and status == "completed":
            def record_local_update_event(event: str, **details: Any) -> None:
                local_safe_update_events.append(
                    {
                        "event": event,
                        "policy_id": local_safe_update_policy.policy_id,
                        "version": local_safe_update_policy.version,
                        "level_index": int(level_index),
                        "factor": int(level.factor),
                        "accepted_step": int(step),
                        **details,
                    }
                )

            learning_rate_used = (
                float(level_learning_rate)
                if use_candidate_safety and retries_this_step > 0
                else (
                    scheduler.current_learning_rate
                    if scheduler is not None
                    else (
                        float(level_learning_rate)
                        if use_candidate_safety
                        else float(run_config.learning_rates[level_index])
                    )
                )
            )
            if scheduler is not None and retries_this_step == 0:
                level_learning_rate = float(learning_rate_used)
            step_started = time.perf_counter()
            if current.velocity().device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(current.velocity().device)
            if mode != "Z0": optimizer.zero_grad(set_to_none=True)
            velocity = current.velocity()
            if not torch.isfinite(velocity).all(): status, failure = "failed_nonfinite", "nonfinite velocity"; break
            identity = identity_pull_grid(level.geometry, batch_size=velocity.shape[0], dtype=velocity.dtype, device=velocity.device)
            sequential_objective = bool(mode != "Z0" and hasattr(objective, "components") and hasattr(objective, "weights"))
            # The validation forward is graph-free when the production objective
            # will recompute each active term sequentially for backward.
            # This releases the full-resolution validation graph before the
            # first per-term recomputation while preserving the real transform.
            phi, transform_validity, det, jac_valid, warped = _forward_transform(
                bundle, velocity, level.geometry, run_config.squaring_steps,
                inference=(mode == "Z0" or sequential_objective))
            if use_zero_proxy_safety and not zero_proxy_entry_checked:
                entry_report = record_zero_proxy_check(
                    "level_entry", velocity, phi, transform_validity
                )
                zero_proxy_entry_checked = True
                if entry_report is not None and not entry_report.passed:
                    status, failure = entry_report.status, entry_report.reason
                    break
            if transform_validity.any() and not torch.isfinite(phi[transform_validity]).all(): status, failure = "failed_nonfinite", "nonfinite SVF transform on valid support"; break
            last_warped = warped
            valid_det = jac_valid
            if not valid_det.any() or not torch.isfinite(det[valid_det]).all():
                status, failure = "failed_nonfinite", "nonfinite Jacobian determinant"
                break
            if (det[valid_det] <= 0).any():
                status, failure = "failed_folding", "non-positive Jacobian determinant"
                break
            valid_fields, field_failure = _validate_warped_fields(warped)
            if not valid_fields:
                status, failure = "failed_nonfinite", field_failure
                break
            validation_jacobian = jacobian_metrics(det, jac_valid)
            validation_velocity_stats = _field_stats(velocity, vector_axis=1)
            validation_displacement_stats = _field_stats(
                warped["delta_phi"] - identity, vector_axis=-1
            )
            context = {"inputs": inputs, "bundle": bundle, "warped": warped, "velocity": velocity, "geometry": level.geometry, "mode": mode, "step": step, "level": level_index}
            if production_objective and mode != "Z0":
                # Validation tensors are no longer needed. Active terms share
                # one differentiable transform tape and provision private
                # fields sequentially through short-lived providers.
                warped = phi = transform_validity = det = jac_valid = identity = None
                context["warped"] = None
                last_warped = None
                # Return only unreachable validation allocations to the
                # allocator before the adaptive loss-owned chunk planner
                # measures the device working set. This is lifecycle cleanup,
                # not a scientific fallback or resolution change.
                gc.collect()
                if velocity.device.type == "cuda":
                    torch.cuda.empty_cache()
                last_warped = None

            if production_objective and mode != "Z0":
                core_kwargs = {
                    "velocity": velocity,
                    "inputs": inputs,
                    "frozen_confidence": frozen_confidence,
                    "objective": objective,
                    "geometry": level.geometry,
                    "squaring_steps": run_config.squaring_steps,
                    "chunk_depth": None,
                    "frozen_confidence_cache": level_confidence_cache,
                    "zero_proxy_level_inputs": zero_proxy_level_inputs,
                    "saved_tensor_policy": saved_tensor_policy,
                }
                if after_materialized_field is not None:
                    core_kwargs["after_materialized_field"] = after_materialized_field
                if resample_scalar_field is not None:
                    core_kwargs["resample_scalar_field"] = resample_scalar_field
                core_result = compute_velocity_objective_gradient(**core_kwargs)
                velocity.backward(core_result.velocity_gradient.to(velocity.dtype))
                grads = [parameter.grad for parameter in current.trainable_parameters()]
                if any(
                    gradient is None or not torch.isfinite(gradient).all()
                    for gradient in grads
                ):
                    raise ValueError("nonfinite gradient")
                raw_values = {
                    name: (
                        None
                        if value is None
                        else torch.as_tensor(value, dtype=velocity.dtype, device=velocity.device)
                    )
                    for name, value in core_result.raw_terms.items()
                }
                weighted_values = {
                    name: torch.as_tensor(value, dtype=velocity.dtype, device=velocity.device)
                    for name, value in core_result.weighted_terms.items()
                }
                active_values = dict(core_result.active_terms)
                context["objective_result"] = type("SequentialObjectiveResult", (), {"raw": raw_values, "weighted": weighted_values, "active": active_values, "diagnostics": core_result.diagnostics})()
                loss = torch.as_tensor(
                    core_result.total_loss, dtype=velocity.dtype, device=velocity.device
                )
                backward_total = loss
                factories = provider_factory = active_requirements = None
            else:
                if isinstance(inputs, Mapping) and "objective_inputs" in inputs:
                    context["objective_inputs"] = inputs["objective_inputs"]
                if hasattr(objective, "active_term_factories_from_mapping") and mode != "Z0" and context.get("objective_inputs"):
                    factories = objective.active_term_factories_from_mapping(context["objective_inputs"])
                    if not factories:
                        raise ValueError("Stage2 objective has no active loss terms")
                    loss = sequential_backward(
                        factories,
                        current.trainable_parameters(),
                        optimizer,
                        perform_step=False,
                    )
                    raw_values = {name: None for name in objective._names}
                    weighted_values = {name: torch.zeros((), dtype=velocity.dtype, device=velocity.device) for name in objective._names}
                    active_values = {name: False for name in objective._names}
                    for factory in factories:
                        raw_values[factory.term_name] = torch.as_tensor(factory.state["last_raw"], dtype=velocity.dtype, device=velocity.device)
                        weighted_values[factory.term_name] = torch.as_tensor(factory.state["last_weighted"], dtype=velocity.dtype, device=velocity.device)
                        active_values[factory.term_name] = True
                    diagnostics = {
                        factory.term_name: factory.state.get("diagnostics", {})
                        for factory in factories
                    }
                    context["objective_result"] = type("SequentialObjectiveResult", (), {"raw": raw_values, "weighted": weighted_values, "active": active_values, "diagnostics": diagnostics})()
                    grads = [p.grad for p in current.trainable_parameters()]
                else:
                    loss = _loss(objective, context)
                    if not torch.isfinite(loss):
                        status, failure = "failed_nonfinite", "nonfinite loss"
                        break
                    if mode != "Z0" and steps > 0:
                        if not loss.requires_grad:
                            raise ValueError("optimization loss does not require gradients")
                        loss.backward()
                        grads = [p.grad for p in current.trainable_parameters()]
                    else:
                        grads = []
            if any(g is None or not torch.isfinite(g).all() for g in grads): status, failure = "failed_nonfinite", "nonfinite gradient"; break
            gradient_norm = float(torch.sqrt(sum((g.detach() ** 2).sum() for g in grads)).detach().cpu()) if grads else 0.0
            retrying_same_logical_step = retries_this_step > 0
            adaptive_initial_state = bool(
                scheduler is not None and step == 0 and not retrying_same_logical_step
            )
            record_step = step - 1 if scheduler is not None else step
            record = {"level": level_index, "step": record_step, "loss": float(loss.detach().cpu()), "learning_rate": learning_rate_used, "gradient_norm": gradient_norm, "jacobian": (validation_jacobian if production_objective and mode != "Z0" else jacobian_metrics(det, jac_valid))}
            record["accepted_step"] = int(record_step)
            if scheduler is not None:
                record["state_index"] = int(step)
                record["completed_optimizer_updates"] = int(step)
            record["wall_time_seconds"] = float(time.perf_counter() - step_started)
            record["memory"] = _memory_diagnostics(current.velocity().device)
            record["velocity_stats"] = validation_velocity_stats if production_objective and mode != "Z0" else _field_stats(velocity, vector_axis=1)
            record["displacement_stats"] = validation_displacement_stats if production_objective and mode != "Z0" else _field_stats(warped["delta_phi"] - identity_pull_grid(level.geometry, batch_size=velocity.shape[0], dtype=velocity.dtype, device=velocity.device), vector_axis=-1)
            objective_result = context.get("objective_result")
            if objective_result is not None and hasattr(objective_result, "raw"): record["raw"] = {k: (None if v is None else float(v.detach().cpu())) for k,v in objective_result.raw.items()}
            if objective_result is not None and hasattr(objective_result, "weighted"): record["weighted"] = {k: float(v.detach().cpu()) for k,v in objective_result.weighted.items()}
            if objective_result is not None and hasattr(objective_result, "active"): record["active"] = dict(objective_result.active)
            record["roi_dvh_diagnostics"] = _roi_dvh_history_payload(objective_result)
            if scheduler is not None:
                if adaptive_initial_state:
                    level_initial = {
                        key: value for key, value in record.items() if key != "memory"
                    }
                candidate_loss = float(record["loss"])
                previous_best = None if level_best is None else float(level_best["loss_total"])
                threshold = 0.0 if previous_best is None else float(adaptive_config.best_relative_tolerance) * max(abs(previous_best), float(adaptive_config.epsilon))
                if previous_best is None or candidate_loss < previous_best - threshold:
                    relative_gain = None if previous_best is None else (previous_best - candidate_loss) / max(abs(previous_best), float(adaptive_config.epsilon))
                    best_event = {
                        "event": "best_state_updated",
                        "level_index": int(level_index),
                        "factor": int(level.factor),
                        "state_index": int(record["state_index"]),
                        "completed_optimizer_updates": int(record["completed_optimizer_updates"]),
                        "loss_total": candidate_loss,
                        "previous_best_loss_total": previous_best,
                        "relative_improvement": relative_gain,
                        "tie_break": "earliest_safe_state",
                    }
                    scheduler.events.append(best_event)
                    level_best = {
                        "velocity": _effective_velocity(current).detach().cpu().clone(),
                        "state_index": int(record["state_index"]),
                        "completed_optimizer_updates": int(record["completed_optimizer_updates"]),
                        "loss_total": candidate_loss,
                        "metrics": {key: value for key, value in record.items() if key not in {"memory"}},
                        "event": best_event,
                    }
                    if previous_best is None or (relative_gain is not None and relative_gain >= float(scheduler.level_config.plateau_threshold)):
                        persist_level_best()
            if scheduler is not None:
                level_terminal = {
                    "state_index": int(record["state_index"]),
                    "completed_optimizer_updates": int(record["completed_optimizer_updates"]),
                    "loss_total": float(record["loss"]),
                    "jacobian": dict(record.get("jacobian", {})),
                }
            if not use_candidate_safety:
                if mode != "Z0" and not adaptive_initial_state:
                    history.append(record)
                if history_writer is not None and history and not adaptive_initial_state:
                    history_writer.writerow(_policy_row(history[-1], len(history), run_id=run_id, case_id=case_id, experiment_id=experiment_id, level_factor=level.factor, learning_rate=learning_rate_used)); history_file.flush()
                if log_file is not None and scheduler is None:
                    log_file.write(f"level={level_index} step={step} optimizer_step={mode != 'Z0'} loss={record['loss']} wall_time_seconds={record['wall_time_seconds']:.6f} peak_allocated_bytes={record['memory'].get('cuda_peak_allocated_bytes')} peak_reserved_bytes={record['memory'].get('cuda_peak_reserved_bytes')}\n")
                    log_file.flush()
            if scheduler is not None and not adaptive_initial_state and not retrying_same_logical_step:
                scheduler_decision = scheduler.observe(
                    step,
                    loss_total=record["loss"],
                    raw_l_dose=record.get("raw", {}).get("dose"),
                )
                if scheduler_decision.event is not None and log_file is not None:
                    log_file.write(f"scheduler_event={json.dumps(scheduler_decision.event, sort_keys=True)}\n"); log_file.flush()
                if scheduler_decision.action == "continue":
                    _set_optimizer_learning_rate(
                        optimizer, scheduler_decision.next_learning_rate
                    )
                elif scheduler_decision.action in {"advance_level", "stop"}:
                    level_scheduler_decision = scheduler_decision
                    if scheduler_decision.action == "stop":
                        scheduler_stop_requested = True
                    scheduler_break_requested = True
                if scheduler_decision.event is not None and best_checkpoint_state_index != level_best["state_index"]:
                    persist_level_best()
            apply_update = bool(
                mode != "Z0"
                and not scheduler_break_requested
                and (scheduler is None or step < steps)
            )
            candidate_rejected = False
            candidate_accepted = False
            if optimizer is not None and apply_update:
                if use_candidate_safety:
                    velocity_snapshot = _raw_velocity(current).detach().clone()
                    optimizer_snapshot = _clone_optimizer_state(optimizer)
                optimizer.step()
                if use_candidate_safety:
                    (
                        candidate_phi,
                        candidate_validity,
                        candidate_det,
                        candidate_jac_valid,
                        candidate_warped,
                    ) = _forward_transform(
                        bundle,
                        current.velocity(),
                        level.geometry,
                        run_config.squaring_steps,
                        inference=True,
                    )
                    candidate_status, candidate_failure = (None, None)
                    anatomy_metrics = None
                    anatomy_fov_nonfinite_failure = False
                    if use_jacobian_safety:
                        candidate_status, candidate_failure = _jacobian_safety_failure(
                            det=candidate_det,
                            jac_valid=candidate_jac_valid,
                            phi=candidate_phi,
                            transform_validity=candidate_validity,
                            warped=candidate_warped,
                        )
                    if candidate_status is None and use_anatomy_fov:
                        candidate_status, candidate_failure, anatomy_metrics = _anatomy_fov_candidate_failure(
                            anatomy_clinical_level,
                            anatomy_identity_valid,
                            current.velocity(),
                            level.geometry,
                            run_config.squaring_steps,
                            anatomy_cfg,
                            external=anatomy_external_level,
                            clinical_rois=anatomy_clinical_rois_level,
                        )
                        anatomy_fov_nonfinite_failure = candidate_status == "failed_nonfinite"
                    if (
                        candidate_status is None
                        and anatomy_metrics is not None
                        and int(anatomy_metrics["clinical_new_oob_count"]) > 0
                    ):
                        monitored_exceedance = bool(
                            anatomy_metrics.get("would_violate_strict_policy", False)
                        )
                        anatomy_fov_events.append(
                            {
                                "event": (
                                    "anatomy_fov_monitored_exceedance_candidate"
                                    if monitored_exceedance
                                    else "anatomy_fov_reportable_candidate"
                                ),
                                "level_index": int(level_index),
                                "factor": int(level.factor),
                                "accepted_step": int(step),
                                "learning_rate": float(learning_rate_used),
                                "status": (
                                    "monitored_exceedance"
                                    if monitored_exceedance
                                    else "within_strict_policy_thresholds"
                                ),
                                "criterion": (
                                    "strict_policy_would_reject"
                                    if monitored_exceedance
                                    else "strict_policy_thresholds_satisfied"
                                ),
                                **dict(anatomy_metrics),
                            }
                        )
                    zero_proxy_candidate_report = None
                    if use_zero_proxy_safety:
                        zero_proxy_candidate_report = record_zero_proxy_check(
                            "candidate",
                            current.velocity(),
                            candidate_phi,
                            candidate_validity,
                            include_failure_masks=(
                                use_local_safe_update and candidate_status is None
                            ),
                        )
                        if (
                            candidate_status is None
                            and zero_proxy_candidate_report is not None
                            and not zero_proxy_candidate_report.passed
                        ):
                            candidate_status = zero_proxy_candidate_report.status
                            candidate_failure = zero_proxy_candidate_report.reason
                    local_safe_update_terminal = False
                    native_candidate_report = None
                    native_failure_mask_report = None
                    native_failure_centers = None
                    local_failure_centers = None
                    local_failure_source = None
                    if use_local_safe_update:
                        if candidate_status is None:
                            # The active-grid checks have passed. Drop their
                            # dense QA tensors and pass-only failure masks
                            # before the exact full-native preacceptance work.
                            candidate_phi = candidate_validity = candidate_det = None
                            candidate_jac_valid = candidate_warped = None
                            last_warped = None
                            zero_proxy_candidate_report = None
                            gc.collect()
                            if current.velocity().device.type == "cuda":
                                torch.cuda.empty_cache()
                            native_candidate_report = _validate_native_candidate(
                                native_candidate_context,
                                current.velocity(),
                                level.geometry,
                            )
                            if (
                                native_candidate_report.status
                                == "failed_zero_proxy_support"
                                and native_candidate_report.retryable
                            ):
                                native_failure_mask_report = (
                                    _validate_native_candidate(
                                        native_candidate_context,
                                        current.velocity(),
                                        level.geometry,
                                        include_failure_masks=True,
                                    )
                                )
                                native_failure_centers = (
                                    _local_safe_update_eligible_centers(
                                        native_failure_mask_report,
                                        native_candidate_context.native_geometry,
                                    )
                                )
                                record_local_update_event(
                                    "local_safe_update_native_failure_mask_diagnostic",
                                    status=(
                                        "passed"
                                        if native_failure_centers is not None
                                        else "failed"
                                    ),
                                    native_status=native_failure_mask_report.status,
                                    native_reason=native_failure_mask_report.reason,
                                    native_diagnostics=dict(
                                        native_failure_mask_report.diagnostics
                                    ),
                                )
                            record_local_update_event(
                                "local_safe_update_native_preacceptance",
                                proposal="adam",
                                status=("passed" if native_candidate_report.passed else "failed"),
                                active_status="passed",
                                native_status=native_candidate_report.status,
                                native_reason=native_candidate_report.reason,
                                native_retryable=bool(native_candidate_report.retryable),
                                native_diagnostics=dict(native_candidate_report.diagnostics),
                            )
                            if not native_candidate_report.passed:
                                candidate_status = native_candidate_report.status
                                candidate_failure = native_candidate_report.reason

                        if candidate_status == "failed_zero_proxy_support":
                            local_failure_centers = (
                                _local_safe_update_eligible_centers(
                                    zero_proxy_candidate_report,
                                    level.geometry,
                                )
                            )
                            if local_failure_centers is not None:
                                local_failure_source = "active"
                            elif native_failure_mask_report is not None:
                                local_failure_centers = native_failure_centers
                                if local_failure_centers is not None:
                                    local_failure_source = "native"
                            # Exact masks have already become physical centers;
                            # do not keep dense per-component maps alive through tapering.
                            zero_proxy_candidate_report = None
                            native_failure_mask_report = None

                        if local_failure_centers is not None:
                            # Keep the original Adam proposal immutable. Every
                            # core-radius attempt starts from the same
                            # last-safe -> Adam increment, never from a prior
                            # tapered trial.
                            proposed_velocity = _raw_velocity(current).detach().clone()
                            seed_centers: list[tuple[str, np.ndarray]] = [
                                (local_failure_source, local_failure_centers)
                            ]
                            last_local_reason = candidate_failure or (
                                "localized_fixed_canal_support_failure"
                            )
                            local_hard_failure = False
                            local_safe_update_accepted = False

                            def validate_local_trial(trial_velocity):
                                trial_phi = trial_validity = trial_det = None
                                trial_jac_valid = trial_warped = None
                                trial_status = trial_failure = None
                                trial_anatomy_metrics = None
                                trial_anatomy_nonfinite = False
                                trial_zero_proxy_report = None
                                try:
                                    (
                                        trial_phi,
                                        trial_validity,
                                        trial_det,
                                        trial_jac_valid,
                                        trial_warped,
                                    ) = _forward_transform(
                                        bundle,
                                        trial_velocity,
                                        level.geometry,
                                        run_config.squaring_steps,
                                        inference=True,
                                    )
                                    if use_jacobian_safety:
                                        trial_status, trial_failure = (
                                            _jacobian_safety_failure(
                                                det=trial_det,
                                                jac_valid=trial_jac_valid,
                                                phi=trial_phi,
                                                transform_validity=trial_validity,
                                                warped=trial_warped,
                                            )
                                        )
                                    if trial_status is None and use_anatomy_fov:
                                        (
                                            trial_status,
                                            trial_failure,
                                            trial_anatomy_metrics,
                                        ) = _anatomy_fov_candidate_failure(
                                            anatomy_clinical_level,
                                            anatomy_identity_valid,
                                            trial_velocity,
                                            level.geometry,
                                            run_config.squaring_steps,
                                            anatomy_cfg,
                                            external=anatomy_external_level,
                                            clinical_rois=anatomy_clinical_rois_level,
                                        )
                                        trial_anatomy_nonfinite = (
                                            trial_status == "failed_nonfinite"
                                        )
                                    if (
                                        trial_status is None
                                        and trial_anatomy_metrics is not None
                                        and int(
                                            trial_anatomy_metrics[
                                                "clinical_new_oob_count"
                                            ]
                                        )
                                        > 0
                                    ):
                                        monitored = bool(
                                            trial_anatomy_metrics.get(
                                                "would_violate_strict_policy", False
                                            )
                                        )
                                        anatomy_fov_events.append(
                                            {
                                                "event": (
                                                    "anatomy_fov_monitored_exceedance_candidate"
                                                    if monitored
                                                    else "anatomy_fov_reportable_candidate"
                                                ),
                                                "level_index": int(level_index),
                                                "factor": int(level.factor),
                                                "accepted_step": int(step),
                                                "learning_rate": float(learning_rate_used),
                                                "local_safe_update_attempt": True,
                                                "status": (
                                                    "monitored_exceedance"
                                                    if monitored
                                                    else "within_strict_policy_thresholds"
                                                ),
                                                "criterion": (
                                                    "strict_policy_would_reject"
                                                    if monitored
                                                    else "strict_policy_thresholds_satisfied"
                                                ),
                                                **dict(trial_anatomy_metrics),
                                            }
                                        )
                                    if use_zero_proxy_safety:
                                        trial_zero_proxy_report = (
                                            record_zero_proxy_check(
                                                "candidate",
                                                trial_velocity,
                                                trial_phi,
                                                trial_validity,
                                                include_failure_masks=(
                                                    use_local_safe_update
                                                    and trial_status is None
                                                ),
                                            )
                                        )
                                        if (
                                            trial_status is None
                                            and trial_zero_proxy_report is not None
                                            and not trial_zero_proxy_report.passed
                                        ):
                                            trial_status = (
                                                trial_zero_proxy_report.status
                                            )
                                            trial_failure = (
                                                trial_zero_proxy_report.reason
                                            )
                                except Exception as exc:
                                    trial_status = "failed_nonfinite"
                                    trial_failure = (
                                        "local candidate active validation exception: "
                                        f"{type(exc).__name__}: {exc}"
                                    )
                                finally:
                                    trial_phi = trial_validity = trial_det = None
                                    trial_jac_valid = trial_warped = None
                                    gc.collect()
                                    if current.velocity().device.type == "cuda":
                                        torch.cuda.empty_cache()
                                return (
                                    trial_status,
                                    trial_failure,
                                    trial_zero_proxy_report,
                                    trial_anatomy_metrics,
                                    trial_anatomy_nonfinite,
                                )

                            local_attempt_count = 0
                            for local_attempt_count, local_config in enumerate(
                                local_safe_update_configs, start=1
                            ):
                                combined_centers = np.concatenate(
                                    [centers for _source, centers in seed_centers],
                                    axis=0,
                                )
                                attempt_event = {
                                    "attempt": int(local_attempt_count),
                                    "source_grid": local_failure_source,
                                    "seed_source_grids": sorted(
                                        {source for source, _ in seed_centers}
                                    ),
                                    "violation_center_count": int(
                                        combined_centers.shape[0]
                                    ),
                                    "max_active_spacing_mm": float(
                                        max(level.geometry.spacing_xyz_mm)
                                    ),
                                }
                                try:
                                    attenuation = (
                                        local_safe_update.attenuate_svf_increment(
                                            velocity_snapshot.detach()
                                            .cpu()
                                            .numpy(),
                                            proposed_velocity.detach()
                                            .cpu()
                                            .numpy(),
                                            violation_centers_lps_mm=combined_centers,
                                            identity_valid_roi_union_mask=(
                                                local_safe_update_union.detach()
                                                .cpu()
                                                .numpy()
                                            ),
                                            geometry=level.geometry,
                                            config=local_config,
                                        )
                                    )
                                except Exception as exc:
                                    local_hard_failure = True
                                    local_safe_update_terminal = True
                                    candidate_status = "failed_nonfinite"
                                    candidate_failure = (
                                        "local safe-update taper failed after "
                                        f"{last_local_reason}: {type(exc).__name__}: {exc}"
                                    )
                                    last_local_reason = "taper_primitive_error"
                                    attempt_event.update(
                                        {
                                            "status": "rejected",
                                            "reason": "taper_primitive_error",
                                            "error_type": type(exc).__name__,
                                            "error_message": str(exc)[:500],
                                        }
                                    )
                                    record_local_update_event(
                                        "local_safe_update_attempt", **attempt_event
                                    )
                                    break
                                diagnostics = asdict(attenuation.diagnostics)
                                attempt_event["diagnostics"] = diagnostics
                                if attenuation.candidate_velocity_xyz_mm is None:
                                    attempt_event.update(
                                        {
                                            "status": "rejected",
                                            "reason": diagnostics["reason"],
                                        }
                                    )
                                    record_local_update_event(
                                        "local_safe_update_attempt", **attempt_event
                                    )
                                    last_local_reason = diagnostics["reason"]
                                    continue

                                trial_velocity = torch.as_tensor(
                                    attenuation.candidate_velocity_xyz_mm,
                                    dtype=proposed_velocity.dtype,
                                    device=proposed_velocity.device,
                                )
                                with torch.no_grad():
                                    _raw_velocity(current).copy_(trial_velocity)
                                (
                                    trial_status,
                                    trial_failure,
                                    trial_zero_proxy_report,
                                    trial_anatomy_metrics,
                                    trial_anatomy_nonfinite,
                                ) = validate_local_trial(trial_velocity)
                                attempt_event["active_revalidation_status"] = (
                                    "passed" if trial_status is None else trial_status
                                )
                                attempt_event["active_revalidation_reason"] = (
                                    trial_failure
                                )
                                if trial_anatomy_metrics is not None:
                                    attempt_event["active_anatomy_fov"] = dict(
                                        trial_anatomy_metrics
                                    )
                                if trial_status is not None:
                                    active_failure_diagnostics = (
                                        dict(trial_zero_proxy_report.diagnostics)
                                        if trial_zero_proxy_report is not None
                                        else None
                                    )
                                    trial_seed = (
                                        _local_safe_update_eligible_centers(
                                            trial_zero_proxy_report, level.geometry
                                        )
                                        if trial_status
                                        == "failed_zero_proxy_support"
                                        else None
                                    )
                                    trial_zero_proxy_report = None
                                    if active_failure_diagnostics is not None:
                                        attempt_event[
                                            "active_zero_proxy_diagnostics"
                                        ] = active_failure_diagnostics
                                    if trial_seed is not None:
                                        seed_centers.append(("active", trial_seed))
                                        last_local_reason = trial_failure or (
                                            "localized_active_support_failure"
                                        )
                                        attempt_event.update(
                                            {
                                                "status": "rejected",
                                                "reason": "active_revalidation_failed",
                                                "native_revalidation_status": "not_run",
                                            }
                                        )
                                        record_local_update_event(
                                            "local_safe_update_attempt", **attempt_event
                                        )
                                        continue
                                    candidate_status = trial_status
                                    candidate_failure = trial_failure
                                    local_hard_failure = True
                                    local_safe_update_terminal = True
                                    last_local_reason = trial_failure or trial_status
                                    attempt_event.update(
                                        {
                                            "status": "rejected",
                                            "reason": "active_hard_failure",
                                            "native_revalidation_status": "not_run",
                                        }
                                    )
                                    record_local_update_event(
                                        "local_safe_update_attempt", **attempt_event
                                    )
                                    break

                                trial_native_report = _validate_native_candidate(
                                    native_candidate_context,
                                    trial_velocity,
                                    level.geometry,
                                )
                                trial_native_mask_report = None
                                trial_native_seed = None
                                if (
                                    trial_native_report.status
                                    == "failed_zero_proxy_support"
                                    and trial_native_report.retryable
                                ):
                                    trial_native_mask_report = (
                                        _validate_native_candidate(
                                            native_candidate_context,
                                            trial_velocity,
                                            level.geometry,
                                            include_failure_masks=True,
                                        )
                                    )
                                    trial_native_seed = (
                                        _local_safe_update_eligible_centers(
                                            trial_native_mask_report,
                                            native_candidate_context.native_geometry,
                                        )
                                    )
                                    record_local_update_event(
                                        "local_safe_update_native_failure_mask_diagnostic",
                                        attempt=int(local_attempt_count),
                                        status=(
                                            "passed"
                                            if trial_native_seed is not None
                                            else "failed"
                                        ),
                                        native_status=trial_native_mask_report.status,
                                        native_reason=trial_native_mask_report.reason,
                                        native_diagnostics=dict(
                                            trial_native_mask_report.diagnostics
                                        ),
                                    )
                                attempt_event["native_revalidation_status"] = (
                                    trial_native_report.status
                                )
                                attempt_event["native_revalidation_reason"] = (
                                    trial_native_report.reason
                                )
                                attempt_event["native_diagnostics"] = dict(
                                    trial_native_report.diagnostics
                                )
                                if trial_native_report.passed:
                                    try:
                                        _attenuate_adam_first_moment(
                                            optimizer,
                                            _raw_velocity(current),
                                            attenuation.taper_weights,
                                        )
                                    except (RuntimeError, TypeError, ValueError) as exc:
                                        candidate_status = "failed_nonfinite"
                                        candidate_failure = (
                                            "local safe-update Adam state damping: "
                                            f"{type(exc).__name__}: {exc}"
                                        )
                                        local_hard_failure = True
                                        local_safe_update_terminal = True
                                        attempt_event.update(
                                            {
                                                "status": "rejected",
                                                "reason": "adam_moment_damp_failed",
                                            }
                                        )
                                        record_local_update_event(
                                            "local_safe_update_attempt", **attempt_event
                                        )
                                        break
                                    attempt_event.update(
                                        {
                                            "status": "accepted",
                                            "native_preacceptance": True,
                                            "active_revalidation_status": "passed",
                                            "native_revalidation_status": "passed",
                                            "exp_avg_attenuated": True,
                                            "exp_avg_sq_retained": True,
                                        }
                                    )
                                    record_local_update_event(
                                        "local_safe_update_accepted", **attempt_event
                                    )
                                    local_safe_update_terminal = False
                                    local_safe_update_accepted = True
                                    candidate_status = None
                                    candidate_failure = None
                                    zero_proxy_candidate_report = trial_zero_proxy_report
                                    local_failure_centers = None
                                    last_warped = None
                                    break

                                trial_seed = trial_native_seed
                                trial_native_mask_report = None
                                if trial_seed is not None:
                                    seed_centers.append(("native", trial_seed))
                                    last_local_reason = (
                                        trial_native_report.reason
                                        or "localized_native_support_failure"
                                    )
                                    attempt_event.update(
                                        {
                                            "status": "rejected",
                                            "reason": "native_revalidation_failed",
                                        }
                                    )
                                    record_local_update_event(
                                        "local_safe_update_attempt", **attempt_event
                                    )
                                    continue
                                if (
                                    trial_native_report.status
                                    == "failed_zero_proxy_support"
                                    and trial_native_report.retryable
                                ):
                                    local_safe_update_terminal = True
                                    last_local_reason = (
                                        "exact_native_failure_masks_unavailable"
                                    )
                                    candidate_status = trial_native_report.status
                                    candidate_failure = (
                                        "local_safe_update_ineligible: exact native "
                                        "failure masks unavailable; "
                                        f"{trial_native_report.reason}"
                                    )
                                    record_local_update_event(
                                        "local_safe_update_ineligible",
                                        attempt=int(local_attempt_count),
                                        status="not_projected",
                                        reason=last_local_reason,
                                        failure_reason=trial_native_report.reason,
                                        last_safe_state_restored=True,
                                        optimizer_state_restored=True,
                                    )
                                    break
                                candidate_status = trial_native_report.status
                                candidate_failure = trial_native_report.reason
                                local_hard_failure = True
                                local_safe_update_terminal = True
                                last_local_reason = (
                                    trial_native_report.reason
                                    or trial_native_report.status
                                )
                                attempt_event.update(
                                    {
                                        "status": "rejected",
                                        "reason": "native_hard_failure",
                                    }
                                )
                                record_local_update_event(
                                    "local_safe_update_attempt", **attempt_event
                                )
                                break

                            if (
                                not local_safe_update_accepted
                                and not local_safe_update_terminal
                                and not local_hard_failure
                            ):
                                local_safe_update_terminal = True
                                candidate_status = "failed_zero_proxy_support"
                                candidate_failure = (
                                    "local_safe_update_stalled: "
                                    f"{last_local_reason}"
                                )
                            if local_safe_update_terminal and local_hard_failure:
                                record_local_update_event(
                                    "local_safe_update_failed",
                                    attempts=int(local_attempt_count),
                                    reason=last_local_reason,
                                    failure_reason=candidate_failure,
                                    last_safe_state_restored=True,
                                    optimizer_state_restored=True,
                                )
                            elif local_safe_update_terminal:
                                record_local_update_event(
                                    "local_safe_update_stalled",
                                    attempts=int(local_attempt_count),
                                    reason=last_local_reason,
                                    failure_reason=candidate_failure,
                                    last_safe_state_restored=True,
                                    optimizer_state_restored=True,
                                )
                        elif candidate_status == "failed_zero_proxy_support":
                            local_safe_update_terminal = True
                            candidate_failure = (
                                "local_safe_update_ineligible: exact local failure "
                                f"masks unavailable; {candidate_failure}"
                            )
                            record_local_update_event(
                                "local_safe_update_ineligible",
                                status="not_projected",
                                reason="exact_local_failure_masks_unavailable",
                                failure_reason=candidate_failure,
                                last_safe_state_restored=True,
                                optimizer_state_restored=True,
                            )
                    retryable = candidate_status in {
                        "failed_folding",
                        "failed_anatomy_fov",
                        "failed_zero_proxy_support",
                    } and not local_safe_update_terminal
                    if retryable:
                        _restore_velocity(current, velocity_snapshot)
                        _restore_optimizer_state(optimizer, optimizer_snapshot)
                        retries_this_step += 1
                        prefix = (
                            "jacobian_safety"
                            if candidate_status == "failed_folding"
                            else "anatomy_fov"
                            if candidate_status == "failed_anatomy_fov"
                            else "zero_proxy_safety"
                        )
                        criterion = (
                            "det_le_0"
                            if candidate_status == "failed_folding"
                            else zero_proxy_candidate_report.reason
                            if prefix == "zero_proxy_safety"
                            else "strict_policy_would_reject"
                            if anatomy_metrics is not None
                            and anatomy_metrics.get("would_violate_strict_policy")
                            else "structural_validation"
                        )
                        event_sink = (
                            jacobian_safety_events
                            if candidate_status == "failed_folding"
                            else anatomy_fov_events
                            if candidate_status == "failed_anatomy_fov"
                            else zero_proxy_safety_events
                        )
                        event_sink.append(
                            {
                                "event": f"{prefix}_rejected_candidate",
                                "level_index": int(level_index),
                                "factor": int(level.factor),
                                "accepted_step": int(step),
                                "attempt": int(retries_this_step),
                                "learning_rate": float(learning_rate_used),
                                "status": "rejected",
                                "criterion": criterion,
                                **(
                                    {"failure_reason": candidate_failure}
                                    if candidate_failure is not None
                                    else {}
                                ),
                                **(
                                    {"enforcement_mode": anatomy_cfg.enforcement_mode}
                                    if prefix == "anatomy_fov"
                                    else {}
                                ),
                                **(
                                    dict(anatomy_metrics)
                                    if prefix == "anatomy_fov" and anatomy_metrics is not None
                                    else {}
                                ),
                                **(
                                    dict(zero_proxy_candidate_report.diagnostics)
                                    if prefix == "zero_proxy_safety"
                                    and zero_proxy_candidate_report is not None
                                    else {}
                                ),
                            }
                        )
                        max_retries = (
                            int(safety.max_retries_per_accepted_step)
                            if safety is not None
                            else 0
                        )
                        if retries_this_step > max_retries:
                            event_sink.append(
                                {
                                    "event": f"{prefix}_exhausted",
                                    "level_index": int(level_index),
                                    "factor": int(level.factor),
                                    "accepted_step": int(step),
                                    "attempts": int(retries_this_step),
                                    "max_retries_per_accepted_step": int(max_retries),
                                    "learning_rate": float(level_learning_rate),
                                }
                            )
                            # The rejected candidate is never part of the
                            # returned state.  Clear its full-resolution QA
                            # tensors before leaving the retry loop so the
                            # post-level check and native finalizer can work
                            # from the restored last-safe velocity alone.
                            exhausted_status = candidate_status
                            exhausted_failure = candidate_failure
                            candidate_phi = candidate_validity = candidate_det = None
                            candidate_jac_valid = candidate_warped = None
                            velocity_snapshot = optimizer_snapshot = None
                            candidate_status = candidate_failure = anatomy_metrics = None
                            if exhausted_status == "failed_folding":
                                # Last-safe state is already restored. Isolated
                                # folds are a reported outcome, not a run kill.
                                jacobian_retry_exhausted = True
                                status, failure = "completed", None
                            else:
                                status, failure = exhausted_status, exhausted_failure
                            break
                        if safety is not None:
                            level_learning_rate = float(level_learning_rate) * float(
                                safety.learning_rate_decay
                            )
                            _set_optimizer_learning_rate(optimizer, level_learning_rate)
                            event_sink.append(
                                {
                                    "event": f"{prefix}_retry",
                                    "level_index": int(level_index),
                                    "factor": int(level.factor),
                                    "accepted_step": int(step),
                                    "attempt": int(retries_this_step),
                                    "learning_rate": float(level_learning_rate),
                                    "learning_rate_decay": float(safety.learning_rate_decay),
                                }
                            )
                        candidate_rejected = True
                    elif candidate_status is not None:
                        _restore_velocity(current, velocity_snapshot)
                        _restore_optimizer_state(optimizer, optimizer_snapshot)
                        if anatomy_fov_nonfinite_failure:
                            anatomy_fov_events.append(
                                {
                                    "event": "anatomy_fov_rejected_candidate",
                                    "level_index": int(level_index),
                                    "factor": int(level.factor),
                                    "accepted_step": int(step),
                                    "attempt": int(retries_this_step),
                                    "learning_rate": float(learning_rate_used),
                                    "status": "rejected",
                                    "criterion": "nonfinite_transform_validation",
                                    "failure_reason": candidate_failure,
                                    "enforcement_mode": anatomy_cfg.enforcement_mode,
                                }
                            )
                        if (
                            zero_proxy_candidate_report is not None
                            and zero_proxy_candidate_report.status == "failed_nonfinite"
                        ):
                            zero_proxy_safety_events.append(
                                {
                                    "event": "zero_proxy_safety_rejected_nonfinite_candidate",
                                    "policy_id": ZERO_PROXY_SUPPORT_POLICY_ID,
                                    "identity_baseline_squaring_steps": int(
                                        run_config.squaring_steps
                                    ),
                                    "level_index": int(level_index),
                                    "factor": int(level.factor),
                                    "accepted_step": int(step),
                                    "status": "rejected",
                                    "criterion": zero_proxy_candidate_report.reason,
                                    "failure_reason": candidate_failure,
                                    **dict(zero_proxy_candidate_report.diagnostics),
                                }
                            )
                        status, failure = candidate_status, candidate_failure
                        break
                    else:
                        last_warped = candidate_warped
                        candidate_accepted = True
            if candidate_rejected:
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    factories = None
                    provider_factory = None
                    active_requirements = None
                    raw_values = None
                    weighted_values = None
                    active_values = None
                    objective_result = None
                    core_result = None
                    loss = None
                    backward_total = None
                    grads = None
                    context = {}
                    gc.collect()
                    if current.velocity().device.type == "cuda":
                        torch.cuda.empty_cache()
                continue
            if use_candidate_safety and mode != "Z0":
                history.append(record)
                if history_writer is not None:
                    history_writer.writerow(_policy_row(history[-1], len(history), run_id=run_id, case_id=case_id, experiment_id=experiment_id, level_factor=level.factor, learning_rate=learning_rate_used)); history_file.flush()
                if log_file is not None and scheduler is None:
                    log_file.write(f"level={level_index} step={step} optimizer_step={True} loss={record['loss']} wall_time_seconds={record['wall_time_seconds']:.6f} peak_allocated_bytes={record['memory'].get('cuda_peak_allocated_bytes')} peak_reserved_bytes={record['memory'].get('cuda_peak_reserved_bytes')}\n")
                    log_file.flush()
                if safety is not None and safety.decay_scope == "same_logical_step":
                    level_learning_rate = (
                        float(scheduler.current_learning_rate)
                        if scheduler is not None
                        else float(initial_learning_rate)
                    )
                    _set_optimizer_learning_rate(optimizer, level_learning_rate)
                retries_this_step = 0
            if (
                use_local_safe_update
                and candidate_accepted
            ):
                # Native preacceptance makes the next objective's memory peak
                # larger; release rollback state after accepted-step bookkeeping.
                velocity_snapshot = optimizer_snapshot = None
            if log_file is not None and scheduler is not None:
                log_file.write(f"level={level_index} state_index={record['state_index']} completed_optimizer_updates={record['completed_optimizer_updates']} optimizer_step_applied={apply_update} loss={record['loss']} wall_time_seconds={record['wall_time_seconds']:.6f} peak_allocated_bytes={record['memory'].get('cuda_peak_allocated_bytes')} peak_reserved_bytes={record['memory'].get('cuda_peak_reserved_bytes')}\n")
                log_file.flush()
            if optimizer is not None:
                # The update and diagnostics are complete. Release the full
                # velocity gradient before final QA or the next iteration.
                optimizer.zero_grad(set_to_none=True)
                # Term factories close over their provider and per-term
                # detached diagnostics. Clear every iteration-local reference
                # before the next full-resolution forward so Python/CUDA
                # allocators can reclaim disposable graphs and staged fields.
                factories = None
                provider_factory = None
                active_requirements = None
                raw_values = None
                weighted_values = None
                active_values = None
                objective_result = None
                core_result = None
                loss = None
                backward_total = None
                grads = None
                context = {}
                gc.collect()
                if current.velocity().device.type == "cuda":
                    torch.cuda.empty_cache()
            # Intermediate validation/warp tensors are disposable; retain only
            # the final-step fields needed for the returned QA/result object.
            if mode != "Z0" and step + 1 < steps:
                last_warped = None
                warped = None
                phi = transform_validity = det = jac_valid = identity = None
                context = {}
            if scheduler_break_requested:
                break
            step += 1
        if (
            use_zero_proxy_safety
            and not zero_proxy_entry_checked
            and status == "completed"
        ):
            entry_velocity = current.velocity()
            (
                entry_phi,
                entry_validity,
                _entry_det,
                _entry_jac_valid,
                _entry_warped,
            ) = _forward_transform(
                bundle,
                entry_velocity,
                level.geometry,
                run_config.squaring_steps,
                inference=True,
            )
            entry_report = record_zero_proxy_check(
                "level_entry", entry_velocity, entry_phi, entry_validity
            )
            zero_proxy_entry_checked = True
            if entry_report is not None and not entry_report.passed:
                status, failure = entry_report.status, entry_report.reason
        post_phi = post_validity = post_det = post_jac_valid = post_warped = None
        if (
            use_candidate_safety
            and status == "completed"
            and (
                (use_jacobian_safety and safety.post_level_jacobian_check)
                or use_anatomy_fov
                or use_zero_proxy_safety
            )
        ):
            (
                post_phi,
                post_validity,
                post_det,
                post_jac_valid,
                post_warped,
            ) = _forward_transform(
                bundle,
                current.velocity(),
                level.geometry,
                run_config.squaring_steps,
                inference=True,
            )
            post_status = post_failure = None
            if use_jacobian_safety and safety.post_level_jacobian_check:
                post_status, post_failure = _jacobian_safety_failure(
                    det=post_det,
                    jac_valid=post_jac_valid,
                    phi=post_phi,
                    transform_validity=post_validity,
                    warped=post_warped,
                )
                jacobian_safety_events.append(
                    {
                        "event": "jacobian_safety_post_level_check",
                        "level_index": int(level_index),
                        "factor": int(level.factor),
                        "accepted_updates": int(step),
                        "status": "failed" if post_status is not None else "passed",
                        "criterion": "det_le_0",
                        "failure_reason": post_failure,
                    }
                )
            if post_status is None and use_anatomy_fov:
                post_status, post_failure, post_anatomy_metrics = _anatomy_fov_candidate_failure(
                    anatomy_clinical_level,
                    anatomy_identity_valid,
                    current.velocity(),
                    level.geometry,
                    run_config.squaring_steps,
                    anatomy_cfg,
                    external=anatomy_external_level,
                    clinical_rois=anatomy_clinical_rois_level,
                )
                anatomy_fov_events.append(
                    {
                        "event": "anatomy_fov_post_level_check",
                        "level_index": int(level_index),
                        "factor": int(level.factor),
                        "accepted_updates": int(step),
                        "status": (
                            "failed"
                            if post_status is not None
                            else "monitored_exceedance"
                            if post_anatomy_metrics is not None
                                and post_anatomy_metrics.get("would_violate_strict_policy")
                            else "passed"
                        ),
                        "enforcement_mode": anatomy_cfg.enforcement_mode,
                        "criterion": (
                            "strict_policy_would_reject"
                            if post_anatomy_metrics is not None
                            and post_anatomy_metrics.get("would_violate_strict_policy")
                            else "nonfinite_transform_validation"
                            if post_status == "failed_nonfinite"
                            else "structural_validation"
                            if post_status is not None
                            else "strict_policy_thresholds_satisfied"
                        ),
                        "failure_reason": post_failure,
                        **(dict(post_anatomy_metrics) if post_anatomy_metrics is not None else {}),
                    }
                )
            if use_zero_proxy_safety:
                zero_proxy_report = record_zero_proxy_check(
                    "level_completion",
                    current.velocity(),
                    post_phi,
                    post_validity,
                )
                if (
                    post_status is None
                    and zero_proxy_report is not None
                    and not zero_proxy_report.passed
                ):
                    post_status = zero_proxy_report.status
                    post_failure = zero_proxy_report.reason
            if post_status is not None:
                status, failure = post_status, post_failure
            else:
                last_warped = post_warped
        # Post-level diagnostics are report-only and are recomputed by the
        # common finalizer on the selected native state.  Do not retain them
        # while transferring the safe velocity to the final grid.
        post_phi = post_validity = post_det = post_jac_valid = post_warped = None
        level_confidence_cache = None
        if scheduler is not None and status != "completed" and scheduler.terminal_reason is None:
            failed_update = int(step) if "step" in locals() else 0
            last_observed = int(scheduler.last_observed_update)
            if last_observed and failed_update <= last_observed:
                # observe() already consumed this index for the pre-step
                # loss. The unsafe candidate or post-level check is the
                # next attempted update, not a second sample of the same one.
                failed_update = last_observed + 1
            scheduler.observe(
                failed_update,
                loss_total=float("nan"),
                safety_failure=failure or "failed_stage2_update",
            )
        best_state_metadata = None
        selected_state_metadata = None
        best_state_restored = False
        best_state_revalidation = None
        if scheduler is not None and status == "completed" and level_best is not None:
            persist_level_best()
            best_state_metadata = {
                key: value
                for key, value in level_best.items()
                if key not in {"velocity", "metrics", "event"}
            }
            selected_state_metadata = dict(best_state_metadata)
            if parameterization_factory is None:
                raise TypeError("parameterization_factory is required for best-state restoration")
            current = parameterization_factory(
                level.geometry,
                level_best["velocity"].to(dtype=run_config.dtype, device=run_config.device),
            )
            best_state_restored = True
            restored_velocity = current.velocity()
            (
                restored_phi,
                restored_transform_validity,
                restored_det,
                restored_jacobian_validity,
                restored_warped,
            ) = _forward_transform(
                bundle,
                restored_velocity,
                level.geometry,
                run_config.squaring_steps,
                inference=True,
            )
            restored_valid_det = restored_jacobian_validity
            restored_fields_valid, restored_field_failure = _validate_warped_fields(
                restored_warped
            )
            restore_failure = None
            restored_zero_proxy_report = None
            if not torch.isfinite(restored_velocity).all():
                restore_failure = "nonfinite restored best velocity"
            elif (
                restored_transform_validity.any()
                and not torch.isfinite(restored_phi[restored_transform_validity]).all()
            ):
                restore_failure = "nonfinite restored best SVF transform on valid support"
            elif (
                not restored_valid_det.any()
                or not torch.isfinite(restored_det[restored_valid_det]).all()
            ):
                restore_failure = "nonfinite restored best Jacobian determinant"
            elif (restored_det[restored_valid_det] <= 0).any():
                restore_failure = "non-positive restored best Jacobian determinant"
            elif not restored_fields_valid:
                restore_failure = restored_field_failure
            if use_zero_proxy_safety:
                restored_zero_proxy_report = record_zero_proxy_check(
                    "restored_best_state",
                    restored_velocity,
                    restored_phi,
                    restored_transform_validity,
                )
                if (
                    restore_failure is None
                    and restored_zero_proxy_report is not None
                    and not restored_zero_proxy_report.passed
                ):
                    restore_failure = restored_zero_proxy_report.reason
            best_state_revalidation = {
                "status": "passed" if restore_failure is None else "failed",
                "state_index": int(level_best["state_index"]),
                "completed_optimizer_updates": int(level_best["completed_optimizer_updates"]),
                "jacobian": jacobian_metrics(
                    restored_det, restored_jacobian_validity
                ),
                "failure_reason": restore_failure,
                "zero_proxy_safety": None
                if restored_zero_proxy_report is None
                else {
                    "status": restored_zero_proxy_report.status,
                    "reason": restored_zero_proxy_report.reason,
                    **dict(restored_zero_proxy_report.diagnostics),
                },
            }
            if not use_zero_proxy_safety:
                best_state_revalidation.pop("zero_proxy_safety", None)
            if restore_failure is not None:
                status = (
                    restored_zero_proxy_report.status
                    if restored_zero_proxy_report is not None
                    and not restored_zero_proxy_report.passed
                    else
                    "failed_nonfinite"
                    if restore_failure.startswith("nonfinite")
                    else "failed_folding"
                    if "Jacobian" in restore_failure
                    else "failed_nonfinite"
                )
                failure = restore_failure
            else:
                last_warped = restored_warped
            restore_event = {
                "event": "best_state_restored",
                "level_index": int(level_index),
                "factor": int(level.factor),
                "state_index": int(level_best["state_index"]),
                "completed_optimizer_updates": int(level_best["completed_optimizer_updates"]),
                "loss_total": float(level_best["loss_total"]),
                "terminal_state_index": None if level_terminal is None else int(level_terminal["state_index"]),
                "terminal_loss_total": None if level_terminal is None else float(level_terminal["loss_total"]),
                "checkpoint": best_checkpoint_path.name if best_checkpoint_path is not None else None,
                "checkpoint_sha256": level_best.get("checkpoint_sha256"),
                "revalidation": dict(best_state_revalidation),
            }
            scheduler.events.append(restore_event)
        level_duration_seconds = max(0.0, time.perf_counter() - level_started)
        level_runtime_records.append(
            {
                "level": int(level_index),
                "factor": int(level.factor),
                "duration_seconds": float(level_duration_seconds),
            }
        )
        level_rows = [r for r in history if r["level"] == level_index]
        if mode == "Z0":
            level_updates = 0
        elif scheduler is not None and status != "completed":
            level_updates = max(len(level_rows), int(step))
        else:
            level_updates = len(level_rows)
        level_events = (
            [dict(event) for event in scheduler.events[level_event_start:]]
            if scheduler is not None
            else []
        )
        level_termination_reason = (
            "jacobian_retry_budget_exhausted"
            if jacobian_retry_exhausted
            else (
                None if level_scheduler_decision is None else level_scheduler_decision.reason
            )
        )
        level_status = status
        if status == "completed" and level_scheduler_decision is not None:
            level_status = (
                "advanced" if level_scheduler_decision.action == "advance_level" else "stopped_early"
            )
        if int(level.factor) in (4, 2):
            capture_boundary_snapshot(
                f"factor{int(level.factor)}.completion",
                level_updates,
                {
                    "status": level_status,
                    "phase": "level_completion",
                    "termination_reason": level_termination_reason
                    or (failure if status != "completed" else None),
                },
            )
        level_boundary_summary = {
            "schema_version": boundary_pilot_diagnostics["schema_version"],
            "enabled": boundary_pilot_diagnostics["enabled"],
            "factor": int(level.factor),
            "snapshots": dict(level_boundary_snapshots),
        }
        levels.append({"level": level_index, "factor": level.factor, "configured_steps": configured_steps, "requested_steps": requested_steps, "min_steps": None if scheduler_level is None else scheduler_level.min_steps, "max_steps": None if scheduler_level is None else scheduler_level.max_steps, "steps": level_updates, "optimizer_steps": level_updates, "status": level_status, "termination_reason": level_termination_reason or (failure if status != "completed" else None), "learning_rate": initial_learning_rate, "final_learning_rate": (None if scheduler is None else scheduler.current_learning_rate) if not use_candidate_safety else float(level_learning_rate), "scheduler_events": level_events, "jacobian_safety_events": [dict(event) for event in jacobian_safety_events[level_safety_event_start:]], "anatomy_fov_events": [dict(event) for event in anatomy_fov_events[level_anatomy_event_start:]], "zero_proxy_safety_events": [dict(event) for event in zero_proxy_safety_events[level_zero_proxy_event_start:]], "duration_seconds": level_duration_seconds, "memory": _memory_diagnostics(current.velocity().device), "initial_state": level_initial, "terminal_state": level_terminal, "best_state": best_state_metadata, "best_state_metrics": None if level_best is None else level_best.get("metrics"), "selected_state": selected_state_metadata, "best_state_restored": best_state_restored, "best_state_revalidation": best_state_revalidation, "boundary_pilot_diagnostics": level_boundary_summary})
        if not use_zero_proxy_safety:
            levels[-1].pop("zero_proxy_safety_events", None)
        if use_local_safe_update:
            levels[-1]["local_safe_update_events"] = [
                dict(event)
                for event in local_safe_update_events[
                    level_local_safe_update_event_start:
                ]
            ]
        if output_dir is not None and status == "completed":
            sig = _signature(case_id, experiment_id, dose_selection, level_index, run_config, experiment, objective_provenance, level.geometry)
            checkpoint_path = Path(output_dir) / f"level_{level_index:02d}_complete.pt"
            parameterization_state = (
                current.checkpoint_state() if backend_id == "parameterized_svf" else None
            )
            _save_checkpoint(
                checkpoint_path, _effective_velocity(current), sig, level_updates,
                status, parameterization_state,
            )
            rows = [record] if mode == "Z0" else level_rows
            _write_level_summary(Path(output_dir) / f"level_{level_index:02d}_summary.json", levels[-1], rows, sig, checkpoint_path.name, run_id)
            if log_file is not None: log_file.write(f"level={level_index} completed checkpoint={checkpoint_path.name} summary=level_{level_index:02d}_summary.json\n"); log_file.flush()
        if status != "completed" or scheduler_stop_requested: break
    reduced_resolution = run_config.level_factors[-1] != 1
    reduced_resolution_authorized = (
        reduced_resolution and run_config.allow_incomplete_full_resolution
    )
    if (
        status == "completed"
        and mode != "Z0"
        and reduced_resolution
        and not reduced_resolution_authorized
    ):
        status, failure = "incomplete_full_resolution", "factor 1 was not executed"
    if history_file is not None: history_file.flush(); history_file.close()
    optimization_geometry = current.geometry
    optimization_device = current.velocity().device
    # Finalization needs only the selected velocity, the immutable inputs, and
    # the run configuration.  All level-local fields below are disposable;
    # in particular, the rejected candidate on a retry-budget stop and the
    # last-level bundle can otherwise keep enough CUDA storage live to make
    # native QA fail with an operational OOM.  This release does not alter the
    # selected state, retry policy, grid, or scientific computations.
    bundle = None
    context = {}
    last_warped = None
    warped = phi = transform_validity = det = jac_valid = identity = None
    post_phi = post_validity = post_det = post_jac_valid = post_warped = None
    restored_phi = restored_transform_validity = restored_det = None
    restored_jacobian_validity = restored_warped = None
    candidate_phi = candidate_validity = candidate_det = None
    candidate_jac_valid = candidate_warped = None
    velocity_snapshot = optimizer_snapshot = None
    core_result = loss = backward_total = grads = None
    objective_result = raw_values = weighted_values = active_values = None
    factories = provider_factory = active_requirements = None
    anatomy_clinical_level = anatomy_clinical_rois_level = None
    anatomy_external_level = anatomy_identity_valid = None
    level_confidence_cache = None
    parameters = None
    optimizer = None
    parameterization = None
    objective = None
    pyramid = None
    gc.collect()
    if optimization_device.type == "cuda":
        torch.cuda.empty_cache()
    image_boundary_constraint = getattr(current, "image_boundary_constraint", None)
    if (
        backend_id == "parameterized_svf"
        and reduced_resolution_authorized
        and not same_grid(optimization_geometry, geometry)
    ):
        with torch.no_grad():
            velocity = _effective_velocity(current, geometry).detach()
    else:
        velocity = _effective_velocity(current).detach()
        if reduced_resolution_authorized and not same_grid(optimization_geometry, geometry):
            velocity = transfer_velocity(velocity, optimization_geometry, geometry)
            velocity = constrain_image_boundary_normal(
                velocity, geometry, image_boundary_constraint
            ).detach()
    # ``velocity`` owns the selected tensor storage from this point onward;
    # releasing the parameter wrapper and optimizer references is safe.
    current = None
    gc.collect()
    if velocity.device.type == "cuda":
        torch.cuda.empty_cache()
    final_geometry = geometry if reduced_resolution_authorized else optimization_geometry
    if reduced_resolution_authorized and not same_grid(optimization_geometry, geometry):
        phi = transform_validity = det = jac_valid = None
        last_warped = None
        gc.collect()
        if velocity.device.type == "cuda":
            torch.cuda.empty_cache()
    provenance = _signature(
        case_id,
        experiment_id,
        dose_selection,
        int(levels[-1]["level"]) if levels else max(restart_level - 1, 0),
        run_config,
        experiment,
        objective_provenance,
        optimization_geometry,
    ) | {
        "backend": backend_id,
        "coordinate_convention": COORDINATE_CONVENTION,
        "transform_composition": TRANSFORM_COMPOSITION,
        "training_case_ids": [case_id],
        "inference_case_id": case_id,
        "training_case_overlap": True,
        "c2_dose_loaded": False,
        "experiment_id": experiment_id,
        "mode": mode,
        "run_id": run_id,
        "optimization_geometry": geometry_payload(optimization_geometry),
        "final_evaluation_geometry": geometry_payload(final_geometry),
        "velocity_units": "physical_mm",
        "native_evaluation_resampled": not same_grid(optimization_geometry, final_geometry),
        "status": status,
        "failure_reason": failure,
        "history": history,
        "level_results": levels,
        "boundary_pilot_diagnostics": boundary_pilot_diagnostics,
        "restart": restart_source,
        "scheduler": {
            "mode": run_config.scheduler_mode,
            "config": None if adaptive_config is None else adaptive_config.as_dict(),
            "config_path": run_config.scheduler_config_path,
            "config_sha256": run_config.scheduler_config_sha256,
            "events": [] if scheduler is None else [dict(event) for event in scheduler.events],
            "termination_reasons": [] if scheduler is None else [
                event["reason"] for event in scheduler.events
                if event.get("event") == "termination"
            ],
            "level_local": bool(scheduler is not None),
            "plateau_loss_source": "loss_total",
            "dose_grace_source": "raw_L_dose",
        },
        "jacobian_safety_backtracking": None if safety is None else {
            **safety.as_dict(),
            "config_path": run_config.jacobian_safety_config_path,
            "config_sha256": run_config.jacobian_safety_config_sha256,
            "events": [dict(event) for event in jacobian_safety_events],
        },
        "image_boundary_constraint": (
            run_config.image_boundary_constraint_provenance
            if run_config.image_boundary_constraint_provenance is not None
            else None if image_boundary_constraint is None
            else image_boundary_constraint.as_dict()
        ),
        "anatomy_fov": None if anatomy_cfg is None else {
            **anatomy_cfg.as_dict(),
            "clinical_rois": list(run_config.anatomy_fov_clinical_rois or ()),
            "config_path": run_config.anatomy_fov_config_path,
            "config_sha256": run_config.anatomy_fov_config_sha256,
            "events": [dict(event) for event in anatomy_fov_events],
        },
        "zero_proxy_safety": None
        if not use_zero_proxy_safety
        else {
            **dict(zero_proxy_policy),
            "events": [dict(event) for event in zero_proxy_safety_events],
        },
        "runtime": {
            "clock": "time.perf_counter",
            # Level timing includes adaptive best-checkpoint durability and
            # restored-best safety revalidation, but excludes the completed-level
            # checkpoint/summary written after the timer. Total timing extends
            # through native finalization/QA and excludes later DVH reporting.
            "scope": {
                "level_duration": (
                    "level execution including adaptive best-checkpoint writes and "
                    "restored-best safety revalidation; excluding completed-level "
                    "checkpoint/summary serialization"
                ),
                "total_runtime": "run start through finalization/QA excluding later DVH-report generation",
            },
            "total_runtime_seconds": float(max(0.0, time.perf_counter() - run_started)),
            "level_durations_seconds": [
                float(item["duration_seconds"]) for item in level_runtime_records
            ],
            "level_runtime_records": [dict(item) for item in level_runtime_records],
        },
    }
    if not use_zero_proxy_safety:
        provenance.pop("zero_proxy_safety", None)
    if use_local_safe_update:
        provenance["local_safe_update"] = {
            **asdict(local_safe_update_policy),
            "config_path": run_config.local_safe_update_config_path,
            "config_sha256": run_config.local_safe_update_config_sha256,
            "attempts_by_level": [
                dict(item) for item in local_safe_update_level_configs
            ],
            "events": [dict(event) for event in local_safe_update_events],
            "accepted_update_semantics": {
                "proposal_source": "raw Adam proposal from last-safe velocity",
                "projection": "total three-component SVF increment",
                "acceptance_order": ["active_grid", "native_grid"],
                "adam_exp_avg": "attenuated by accepted taper weights",
                "adam_exp_avg_sq": "retained unchanged",
            },
        }
    result = finalize_stage2_velocity(
        native_velocity=velocity,
        native_geometry=final_geometry,
        inputs=inputs,
        frozen_confidence=frozen_confidence,
        run_config=run_config,
        output_dir=None if output_dir is None else Path(output_dir),
        provenance=provenance,
        native_jacobian_fn=native_jacobian_fn,
        native_integrator_fn=native_integrator_fn,
        native_integrator_runtime=native_integrator_runtime,
        after_field_release=after_final_field_release,
        native_anatomy_fov_fn=native_anatomy_fov_fn,
        native_anatomy_fov_runtime=native_anatomy_fov_runtime,
        after_native_anatomy_roi=after_native_anatomy_roi,
    )
    # `finalize_stage2_velocity` writes the completed-run summary before
    # returning. Update the monotonic total once more so it includes native
    # finalization/QA while preserving the already persisted level timings.
    total_runtime_seconds = float(max(0.0, time.perf_counter() - run_started))
    result.provenance.setdefault("runtime", {})["total_runtime_seconds"] = total_runtime_seconds
    status, failure = result.status, result.failure_reason
    if status.startswith("failed_") and levels:
        levels[-1]["status"] = status
        if output_dir is not None:
            (Path(output_dir) / f"level_{len(levels)-1:02d}_complete.pt").unlink(missing_ok=True)
            (Path(output_dir) / f"level_{len(levels)-1:02d}_summary.json").unlink(missing_ok=True)
    if log_file is not None:
        log_file.write(
            f"final_evaluation factor={run_config.level_factors[-1]} "
            f"geometry={final_geometry.shape_zyx} "
            f"native_resampled={not same_grid(optimization_geometry, final_geometry)}\n"
            f"result_location={output_dir}\n"
            f"run end status={status} failure={failure} total_runtime_seconds={total_runtime_seconds:.6f}\n"
        )
        log_file.flush()
        log_file.close()
    if output_dir is not None:
        summary_path = Path(output_dir) / "run_summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["provenance"] = result.provenance
            summary["runtime"] = result.provenance.get("runtime")
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return result


__all__ = ["VelocityParameterization", "Stage2OptimizationConfig", "Stage2RunResult", "sequential_backward", "run_stage2"]
