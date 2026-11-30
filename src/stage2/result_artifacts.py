"""Backend-neutral native-grid Stage-2 finalization and common artifacts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import gc
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping

import torch

from src.stage1.geometry import SpatialGeometry, same_grid
from src.stage2.jacobian import jacobian_metrics, physical_pull_jacobian, folding_is_substantial, RUN_FAILURE_FOLD_FRACTION
from src.stage2.anatomy_fov import (
    anatomy_fov_assessment,
    anatomy_fov_metrics,
    identity_residual_validity,
    residual_pull_coordinates_in_fov,
    residual_pull_centers_in_fov,
    resolve_clinical_roi_masks,
    prepare_clinical_roi_masks,
)
from src.stage2.coverage_reporting import coverage_metrics
from src.stage2.lazy_context import LazyStage2FieldContext, Stage2FieldRequirements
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
    objective_uses_zero_proxy_schema,
    prepare_zero_proxy_level_inputs,
    validate_zero_proxy_level_state,
)
from src.stage2.pyramid import resample_scalar
from src.stage2.svf import exp_svf
from src.stage2.transform import identity_pull_grid
from src.stage2.boundary_pilot_diagnostics import (
    build_snapshot,
    initialize_diagnostics,
    set_snapshot,
)

if TYPE_CHECKING:
    from src.stage2.engine import Stage2OptimizationConfig


def _run_failure_fold_fraction(run_config: Stage2OptimizationConfig | None) -> float:
    safety = None if run_config is None else getattr(
        run_config, "jacobian_safety_backtracking", None
    )
    if safety is None:
        return RUN_FAILURE_FOLD_FRACTION
    limit = getattr(safety, "run_failure_fold_fraction", RUN_FAILURE_FOLD_FRACTION)
    return float(limit)


COORDINATE_CONVENTION = "absolute_physical_lps_xyz_pull"
TRANSFORM_COMPOSITION = "phi_final = phi_RS o delta_phi"
PHYSICAL_VECTOR_STATISTICS_DEFINITION = "physical_vector_magnitude_l2"
PHYSICAL_VECTOR_STATISTICS_UNITS = "mm"


@dataclass
class Stage2RunResult:
    status: str
    mode: str
    final_velocity: torch.Tensor
    final_delta_phi: torch.Tensor | None = None
    final_displacement: torch.Tensor | None = None
    final_jacobian: torch.Tensor | None = None
    final_jacobian_validity: torch.Tensor | None = None
    final_fields: Mapping[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    level_results: list[dict[str, Any]] = field(default_factory=list)
    failure_reason: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)


def geometry_payload(value: SpatialGeometry) -> dict[str, Any]:
    return {
        "shape_zyx": list(value.shape_zyx),
        "spacing_xyz_mm": list(value.spacing_xyz_mm),
        "origin_xyz_mm": list(value.origin_xyz_mm),
        "direction_xyz": value.direction_xyz.tolist(),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _infer_vector_axis(value: torch.Tensor) -> int | None:
    """Infer the repository's two supported vector-field layouts."""
    if value.ndim != 5:
        return None
    candidates: list[int] = []
    if value.shape[1] == 3:
        candidates.append(1)
    if value.shape[-1] == 3:
        candidates.append(-1)
    return candidates[0] if len(candidates) == 1 else None


def _field_stats(
    value: torch.Tensor,
    *,
    vector_axis: int | None = None,
) -> dict[str, Any]:
    """Summarize a scalar field or per-voxel physical vector magnitude.

    Vector fields are reduced to one Euclidean magnitude per voxel before
    summary statistics are computed.  The explicit axis is used by production
    callers; inference keeps the helper safe for the two native layouts.
    """
    if not isinstance(value, torch.Tensor):
        raise TypeError("field statistics require a torch.Tensor")
    axis = _infer_vector_axis(value) if vector_axis is None else vector_axis
    metadata: dict[str, Any] = {}
    if axis is not None:
        if axis < -value.ndim or axis >= value.ndim:
            raise ValueError(f"vector_axis {axis} is invalid for shape {tuple(value.shape)}")
        normalized_axis = axis % value.ndim
        if value.shape[normalized_axis] != 3:
            raise ValueError(
                f"vector_axis {axis} must address a 3-component field, got shape {tuple(value.shape)}"
            )
        flat = torch.linalg.vector_norm(
            value.detach().float(), dim=normalized_axis
        ).reshape(-1)
        metadata = {
            "definition": PHYSICAL_VECTOR_STATISTICS_DEFINITION,
            "units": PHYSICAL_VECTOR_STATISTICS_UNITS,
            "component_axis": int(axis),
        }
    else:
        flat = value.detach().abs().reshape(-1).float()
    finite = torch.isfinite(flat)
    valid = flat[finite]
    if valid.numel() == 0:
        stats: dict[str, Any] = {
            name: None for name in ("mean", "p50", "p95", "p99", "max")
        }
        stats.update(metadata)
        return stats
    stride = max(1, (int(valid.numel()) + 1_000_000 - 1) // 1_000_000)
    quantile_values = valid[::stride]
    stats = {
        "mean": float(valid.mean()),
        "p50": float(torch.quantile(quantile_values, 0.50)),
        "p95": float(torch.quantile(quantile_values, 0.95)),
        "p99": float(torch.quantile(quantile_values, 0.99)),
        "max": float(valid.max()),
    }
    stats.update(metadata)
    return stats


def _validate_warped_fields(
    warped: Mapping[str, Any],
) -> tuple[bool, str | None]:
    """Recursively validate finite scientific outputs and coverage ranges."""

    def visit(value: Any, name: str) -> tuple[bool, str | None]:
        if isinstance(value, Mapping):
            for key, item in value.items():
                ok, reason = visit(item, f"{name}.{key}")
                if not ok:
                    return False, reason
            return True, None
        if isinstance(value, torch.Tensor):
            if name.endswith("delta_phi") or name.endswith("detJ"):
                return True, None
            if not torch.isfinite(value).all():
                return False, f"nonfinite warped field {name}"
            if name.endswith("C_D_RS"):
                tolerance = 1e-5
                if (value < -tolerance).any() or (value > 1.0 + tolerance).any():
                    return False, "warped coverage outside [0,1]"
        return True, None

    return visit(warped, "warped")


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
    return resample_scalar(
        tensor, source_geometry, target_geometry, mode=mode
    )


def _input_field(inputs: Any, name: str) -> Any:
    return inputs.get(name) if isinstance(inputs, Mapping) else getattr(inputs, name, None)


def _validate_native_anatomy_fov_runtime(
    callback: Callable[..., Any] | None, runtime: Mapping[str, Any] | None,
) -> None:
    if runtime is not None and not isinstance(runtime, Mapping):
        raise TypeError("native_anatomy_fov_runtime must be a mapping or None")
    if callback is None:
        if runtime is not None:
            raise ValueError("native_anatomy_fov_runtime requires native_anatomy_fov_fn")
        return
    if (
        runtime is None
        or runtime.get("schema") != "native_anatomy_fov_runtime_v1"
        or runtime.get("execution_scope") != "native_finalization_only"
        or any(
            not isinstance(runtime.get(key), str) or not runtime[key].strip()
            for key in ("identity_operator", "candidate_operator")
        )
        or type(runtime.get("chunk_depth")) is not int
        or runtime["chunk_depth"] <= 0
    ):
        raise ValueError("native_anatomy_fov_runtime requires complete operator and chunk identity")


def _anatomy_fov_native_failure(
    *,
    inputs: Any,
    native_geometry: SpatialGeometry,
    velocity: torch.Tensor,
    run_config: Any,
    candidate_validity: torch.Tensor | None = None,
    identity_validity: torch.Tensor | None = None,
    after_roi: Callable[[], None] | None = None,
    native_validity_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    config = getattr(run_config, "anatomy_fov", None)
    if config is None:
        return None, None, None
    try:
        if candidate_validity is not None:
            if not isinstance(candidate_validity, torch.Tensor):
                raise TypeError("precomputed anatomy-FOV candidate validity must be a tensor")
            if candidate_validity.dtype is not torch.bool:
                raise TypeError("precomputed anatomy-FOV candidate validity must be boolean")
            if tuple(candidate_validity.shape) != (1, *native_geometry.shape_zyx):
                raise ValueError(
                    "precomputed anatomy-FOV candidate validity must match the native batch shape"
                )
            if candidate_validity.device != velocity.device:
                raise ValueError(
                    "precomputed anatomy-FOV candidate validity must share the velocity device"
                )
        if identity_validity is not None:
            if not isinstance(identity_validity, torch.Tensor) or identity_validity.dtype is not torch.bool:
                raise TypeError("precomputed anatomy-FOV identity validity must be boolean")
            if tuple(identity_validity.shape) != (1, *native_geometry.shape_zyx):
                raise ValueError("precomputed anatomy-FOV identity validity must match the native batch shape")
            if identity_validity.device != velocity.device:
                raise ValueError("precomputed anatomy-FOV identity validity must share the velocity device")
        if after_roi is not None and not callable(after_roi):
            raise TypeError("after_roi must be callable or None")
        names = getattr(run_config, "anatomy_fov_clinical_rois", None)
        if not names:
            return "failed_anatomy_fov", "configured C2 clinical ROIs are required for anatomy-FOV safety", None
        if after_roi is None:
            clinical_rois, _used = resolve_clinical_roi_masks(
                _input_field(inputs, "M2"),
                names,
                occupancy_threshold=config.occupancy_threshold,
            )
    except (TypeError, ValueError) as exc:
        return "failed_anatomy_fov", str(exc), None
    source_geometry = (
        _input_field(inputs, "fixed_geometry")
        or _input_field(inputs, "geometry")
        or getattr(_input_field(inputs, "I2"), "geometry", None)
    )
    dtype = velocity.dtype if velocity.is_floating_point() else torch.float32
    if after_roi is not None:
        callback_error = None

        def release_roi() -> None:
            nonlocal callback_error
            try:
                after_roi()
            except BaseException as exc:
                callback_error = exc
                raise

        try:
            clinical_rois_native, clinical_native, _used = prepare_clinical_roi_masks(
                _input_field(inputs, "M2"),
                names,
                source_geometry if isinstance(source_geometry, SpatialGeometry) else native_geometry,
                native_geometry,
                occupancy_threshold=config.occupancy_threshold,
                dtype=dtype,
                device=velocity.device,
                after_roi=release_roi,
            )
        except (TypeError, ValueError) as exc:
            if exc is callback_error:
                raise
            return "failed_anatomy_fov", str(exc), None
    else:
        clinical_rois_native = {
            name: mask.to(dtype=dtype, device=velocity.device)
            for name, mask in clinical_rois.items()
        }
        if isinstance(source_geometry, SpatialGeometry):
            clinical_rois_native = {
                name: _resample_scalar_field(
                    mask,
                    source_geometry,
                    native_geometry,
                    dtype,
                    velocity.device,
                    mode="nearest",
                )
                for name, mask in clinical_rois_native.items()
            }
        clinical_native = None
        for mask in clinical_rois_native.values():
            occupied = mask >= config.occupancy_threshold
            clinical_native = occupied if clinical_native is None else clinical_native | occupied
    if clinical_native is None or not bool(clinical_native.any()):
        return "failed_anatomy_fov", "configured C2 clinical ROI union is empty at native resolution", None
    if native_validity_fn is not None:
        # Keep callback failures outside the metric-error conversion below.
        identity_validity, candidate_validity = native_validity_fn()
    identity_valid = identity_validity
    if identity_valid is None:
        identity_valid = identity_residual_validity(
            native_geometry,
            dtype=velocity.dtype if velocity.is_floating_point() else torch.float32,
            device=velocity.device,
        )
    try:
        if candidate_validity is None:
            candidate_valid = residual_pull_centers_in_fov(
                velocity,
                native_geometry,
                squaring_steps=int(run_config.squaring_steps),
            )
        else:
            candidate_valid = candidate_validity
        metrics = anatomy_fov_metrics(
            clinical_native,
            identity_valid,
            candidate_valid,
            occupancy_threshold=config.occupancy_threshold,
        )
        metrics["per_roi"] = {
            str(name): anatomy_fov_metrics(
                mask,
                identity_valid,
                candidate_valid,
                occupancy_threshold=config.occupancy_threshold,
            )
            for name, mask in clinical_rois_native.items()
        }
    except FloatingPointError as exc:
        return "failed_nonfinite", f"final native anatomy-FOV transform validation: {exc}", None
    except (TypeError, ValueError, RuntimeError) as exc:
        return "failed_anatomy_fov", f"final native anatomy-FOV metrics invalid: {exc}", None
    status, reason, would_violate, strict_reason = anatomy_fov_assessment(metrics, config)
    metrics.update(
        {
            "enforcement_mode": config.enforcement_mode,
            "status": (
                "failed"
                if status is not None
                else "monitored_exceedance"
                if would_violate
                else "within_strict_policy_thresholds"
            ),
            "would_violate_strict_policy": bool(would_violate),
            "strict_policy_reason": strict_reason,
        }
    )
    return status, reason, metrics


def _native_clinical_roi_masks(
    *,
    inputs: Any,
    native_geometry: SpatialGeometry,
    velocity: torch.Tensor,
    run_config: Any,
) -> dict[str, torch.Tensor] | None:
    """Resolve native clinical masks for report-only integrated-coordinate QA."""

    config = getattr(run_config, "anatomy_fov", None)
    names = getattr(run_config, "anatomy_fov_clinical_rois", None)
    if config is None or not names:
        return None
    try:
        clinical_rois, _used = resolve_clinical_roi_masks(
            _input_field(inputs, "M2"),
            names,
            occupancy_threshold=config.occupancy_threshold,
        )
    except (TypeError, ValueError):
        return None
    source_geometry = (
        _input_field(inputs, "fixed_geometry")
        or _input_field(inputs, "geometry")
        or getattr(_input_field(inputs, "I2"), "geometry", None)
    )
    dtype = velocity.dtype if velocity.is_floating_point() else torch.float32
    native_masks = {
        str(name): mask.to(dtype=dtype, device=velocity.device)
        for name, mask in clinical_rois.items()
    }
    if isinstance(source_geometry, SpatialGeometry):
        native_masks = {
            name: _resample_scalar_field(
                mask,
                source_geometry,
                native_geometry,
                dtype,
                velocity.device,
                mode="nearest",
            )
            for name, mask in native_masks.items()
        }
    return native_masks


def _stream_final_field_diagnostics(
    *,
    inputs: Any,
    source_geometry: SpatialGeometry,
    final_geometry: SpatialGeometry,
    velocity: torch.Tensor,
    phi: torch.Tensor,
    transform_validity: torch.Tensor,
    squaring_steps: int,
    after_field_release: Callable[[], None] | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Warp final fields; an opt-in hook releases residency between fields."""
    if after_field_release is not None and not callable(after_field_release):
        raise TypeError("after_field_release must be callable or None")
    diagnostics: dict[str, Any] = {}

    def get(name: str) -> Any:
        return (
            inputs.get(name)
            if isinstance(inputs, Mapping)
            else getattr(inputs, name, None)
        )

    def record(name: str, value: torch.Tensor) -> str | None:
        ok, reason = _validate_warped_fields({name: value})
        if not ok:
            return reason
        diagnostics[name] = {
            "shape": list(value.shape),
            "stats": _field_stats(value),
        }
        if name == "C_D_RS":
            diagnostics[name]["coverage_metrics"] = coverage_metrics(value, transform_validity)
        return None

    def stream_field(name: str, source: Any) -> str | None:
        requirements = Stage2FieldRequirements(
            moving_fields=frozenset({name}),
            host_moving_fields=frozenset({name}),
        )
        source_tensor = _resample_scalar_field(
            source,
            source_geometry,
            final_geometry,
            velocity.dtype,
            torch.device("cpu"),
            mode="linear",
        )
        provider = LazyStage2FieldContext(
            {name: source_tensor},
            velocity,
            final_geometry,
            squaring_steps,
            requirements,
            precomputed_transform=(phi, transform_validity),
        )
        chunks = [
            fields[name].detach().cpu()
            for _core, _halo, fields, _validity in provider.moving_chunks((name,))
        ]
        provider.release()
        warped = torch.cat(chunks, dim=0)[None, None]
        reason = record(name, warped)
        del warped, chunks, source_tensor, provider
        gc.collect()
        if velocity.device.type == "cuda":
            torch.cuda.empty_cache()
        if reason is None and after_field_release is not None:
            after_field_release()
        return reason

    for name in ("I_RS", "D_RS", "C_I_RS", "C_D_RS"):
        source = get(name)
        if source is None:
            continue
        reason = stream_field(name, source)
        if reason is not None:
            return diagnostics, reason

    masks = get("M_RS")
    if masks is not None:
        for organ, mask in masks.items():
            reason = stream_field(f"M_RS.{organ}", mask)
            if reason is not None:
                return diagnostics, reason
    return diagnostics, None


def _ensure_not_completed(output_dir: str | Path | None) -> None:
    if output_dir is None:
        return
    summary_path = Path(output_dir) / "run_summary.json"
    if not summary_path.exists():
        return
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return
    if summary.get("status") == "completed":
        raise FileExistsError(
            f"completed Stage-2 run is immutable: {Path(output_dir)}"
        )


def _normalized_provenance(
    provenance: Mapping[str, Any],
    *,
    inputs: Any,
    native_geometry: SpatialGeometry,
) -> dict[str, Any]:
    value = dict(provenance)
    case_id = str(
        value.get("case_id") or getattr(inputs, "case_id", "synthetic")
    )
    backend = value.get("backend", "direct_svf")
    if backend not in {"direct_svf", "parameterized_svf", "learned_svf"}:
        raise ValueError("backend must be 'direct_svf', 'parameterized_svf', or 'learned_svf'")
    convention = value.get("coordinate_convention", COORDINATE_CONVENTION)
    if convention != COORDINATE_CONVENTION:
        raise ValueError(
            f"coordinate_convention must be {COORDINATE_CONVENTION!r}"
        )
    inference_case_id = str(value.get("inference_case_id") or case_id)
    if "training_case_ids" in value:
        raw_training_case_ids = value["training_case_ids"]
        if isinstance(raw_training_case_ids, (str, bytes, bytearray)) or not isinstance(
            raw_training_case_ids, Sequence
        ):
            raise TypeError("training_case_ids must be a sequence of strings")
        training_case_ids = list(raw_training_case_ids)
    elif backend in {"direct_svf", "parameterized_svf"}:
        training_case_ids = [inference_case_id]
    else:
        raise ValueError("learned_svf provenance requires training_case_ids")
    if not training_case_ids or any(
        not isinstance(item, str) or not item.strip() for item in training_case_ids
    ):
        raise ValueError("training_case_ids must contain non-empty strings")
    derived_training_case_overlap = inference_case_id in training_case_ids
    if "training_case_overlap" in value:
        training_case_overlap = value["training_case_overlap"]
        if type(training_case_overlap) is not bool:
            raise TypeError("training_case_overlap must be bool")
        if training_case_overlap != derived_training_case_overlap:
            raise ValueError(
                "training_case_overlap contradicts training_case_ids and "
                "inference_case_id"
            )
    training_case_overlap = derived_training_case_overlap
    value.update(
        {
            "backend": backend,
            "coordinate_convention": convention,
            "transform_composition": TRANSFORM_COMPOSITION,
            "scientific_config": value.get("scientific_config"),
            "training_case_ids": training_case_ids,
            "inference_case_id": inference_case_id,
            "training_case_overlap": training_case_overlap,
            "case_id": case_id,
            "c2_dose_loaded": False,
            "final_evaluation_geometry": geometry_payload(native_geometry),
            "velocity_units": "physical_mm",
        }
    )
    return value


def _provenance_uses_zero_proxy_schema_v2(provenance: Mapping[str, Any]) -> bool:
    objective = provenance.get("objective_provenance")
    if not isinstance(objective, Mapping):
        return False
    components = objective.get("components")
    if not isinstance(components, Mapping):
        return False
    dose = components.get("dose")
    if not isinstance(dose, Mapping):
        return False
    configuration = dose.get("configuration")
    return bool(
        isinstance(configuration, Mapping)
        and configuration.get("mode_schema_version") == 2
    )


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def finalize_stage2_velocity(
    *,
    native_velocity: torch.Tensor,
    native_geometry: SpatialGeometry,
    inputs: Any,
    frozen_confidence: Any,
    run_config: Stage2OptimizationConfig,
    output_dir: Path | None,
    provenance: Mapping[str, Any],
    native_jacobian_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    native_integrator_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    native_integrator_runtime: Mapping[str, Any] | None = None,
    after_field_release: Callable[[], None] | None = None,
    native_anatomy_fov_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    native_anatomy_fov_runtime: Mapping[str, Any] | None = None,
    after_native_anatomy_roi: Callable[[], None] | None = None,
) -> Stage2RunResult:
    """Finalize one fixed native-grid residual SVF through the common path.

    ``final_native_transform.pt`` deliberately stores ``delta_phi``.  The
    baseline ``phi_RS`` remains authoritative in the Stage-1 registration
    source; evaluation/export reconstruct ``phi_final = phi_RS o delta_phi``.
    """
    del frozen_confidence
    if not isinstance(native_geometry, SpatialGeometry):
        raise TypeError("native_geometry must be SpatialGeometry")
    if not isinstance(native_velocity, torch.Tensor):
        raise TypeError("native_velocity must be a torch.Tensor")
    if native_velocity.ndim != 5 or native_velocity.shape[1] != 3:
        raise ValueError("native_velocity must have shape N,3,Z,Y,X")
    if tuple(native_velocity.shape[2:]) != native_geometry.shape_zyx:
        raise ValueError("native_velocity must occupy native_geometry")
    if native_velocity.is_complex() or not native_velocity.is_floating_point():
        raise TypeError("native_velocity must be real floating point")
    if native_jacobian_fn is not None and not callable(native_jacobian_fn):
        raise TypeError("native_jacobian_fn must be callable or None")
    if native_integrator_fn is not None and not callable(native_integrator_fn):
        raise TypeError("native_integrator_fn must be callable or None")
    if native_integrator_runtime is not None:
        if not isinstance(native_integrator_runtime, Mapping):
            raise TypeError("native_integrator_runtime must be a mapping or None")
        if native_integrator_fn is None:
            raise ValueError(
                "native_integrator_runtime requires native_integrator_fn"
            )
    if (
        native_integrator_fn is not None
        and provenance.get("backend", "direct_svf") != "parameterized_svf"
    ):
        raise ValueError(
            "custom native integration is restricted to Parameterized-SVF"
        )
    if after_field_release is not None and not callable(after_field_release):
        raise TypeError("after_field_release must be callable or None")
    if native_anatomy_fov_fn is not None and not callable(native_anatomy_fov_fn):
        raise TypeError("native_anatomy_fov_fn must be callable or None")
    _validate_native_anatomy_fov_runtime(native_anatomy_fov_fn, native_anatomy_fov_runtime)
    if after_native_anatomy_roi is not None and not callable(after_native_anatomy_roi):
        raise TypeError("after_native_anatomy_roi must be callable or None")
    if any(item is not None for item in (
        native_anatomy_fov_fn, native_anatomy_fov_runtime, after_native_anatomy_roi
    )) and provenance.get("backend", "direct_svf") != "parameterized_svf":
        raise ValueError("native anatomy-FOV runtime is restricted to Parameterized-SVF")
    _ensure_not_completed(output_dir)
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    result_provenance = _normalized_provenance(
        provenance, inputs=inputs, native_geometry=native_geometry
    )
    history = list(result_provenance.pop("history", []))
    level_results = [
        dict(item) for item in result_provenance.pop("level_results", [])
    ]
    status = str(result_provenance.pop("status", "completed"))
    failure = result_provenance.pop("failure_reason", None)
    mode = str(result_provenance.get("mode", "A1"))
    velocity = native_velocity.detach().to(dtype=torch.float32)

    with torch.autocast(device_type=velocity.device.type, enabled=False):
        if native_integrator_fn is None:
            phi, transform_validity = exp_svf(
                velocity,
                native_geometry,
                squaring_steps=run_config.squaring_steps,
            )
        else:
            phi, transform_validity = native_integrator_fn(
                velocity,
                native_geometry,
                squaring_steps=run_config.squaring_steps,
            )
            if native_integrator_runtime is not None:
                integration_runtime = dict(native_integrator_runtime)
                integration_runtime.update(
                    squaring_steps=int(run_config.squaring_steps),
                    device=str(velocity.device),
                    dtype=str(velocity.dtype),
                    execution_status="returned",
                )
                result_provenance["native_integration_runtime_v1"] = (
                    integration_runtime
                )
        jacobian_fn = (
            physical_pull_jacobian
            if native_jacobian_fn is None
            else native_jacobian_fn
        )
        det, jac_valid = jacobian_fn(
            phi, native_geometry, validity=transform_validity
        )
        identity = identity_pull_grid(
            native_geometry,
            batch_size=velocity.shape[0],
            dtype=velocity.dtype,
            device=velocity.device,
        )
        displacement = phi - identity

    final_field_diagnostics: dict[str, Any] = {}
    final_native_anatomy_fov: dict[str, Any] | None = None
    zero_proxy_safety_payload = result_provenance.get("zero_proxy_safety")
    zero_proxy_enabled = _provenance_uses_zero_proxy_schema_v2(result_provenance)
    if isinstance(zero_proxy_safety_payload, Mapping):
        zero_proxy_enabled = zero_proxy_enabled or (
            zero_proxy_safety_payload.get("policy_id") == ZERO_PROXY_SUPPORT_POLICY_ID
        )
        zero_proxy_safety_payload = dict(zero_proxy_safety_payload)
        zero_proxy_safety_payload["events"] = list(
            zero_proxy_safety_payload.get("events", [])
        )
    elif zero_proxy_enabled:
        zero_proxy_safety_payload = {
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
            "events": [],
        }
    if zero_proxy_enabled and zero_proxy_safety_payload.get("policy_id") != ZERO_PROXY_SUPPORT_POLICY_ID:
        status = "failed_zero_proxy_support"
        failure = "schema-v2 safety policy provenance is missing or inconsistent"
    if zero_proxy_enabled:
        try:
            source_geometry = (
                inputs.get("fixed_geometry") or inputs.get("geometry")
                if isinstance(inputs, Mapping)
                else getattr(inputs, "fixed_geometry", None)
                or getattr(inputs, "geometry", None)
                or getattr(getattr(inputs, "I2", None), "geometry", None)
            )
            if not isinstance(source_geometry, SpatialGeometry):
                raise ValueError("source geometry is required for schema-v2 native safety")
            native_level_inputs = prepare_zero_proxy_level_inputs(
                inputs=inputs,
                source_geometry=source_geometry,
                target_geometry=native_geometry,
                projection_device=velocity.device,
                squaring_steps=run_config.squaring_steps,
                velocity_dtype=velocity.dtype,
            )
            native_zero_proxy_report = validate_zero_proxy_level_state(
                level_inputs=native_level_inputs,
                velocity=velocity,
                phi=phi,
                transform_validity=transform_validity,
                chunk_depth=None,
            )
            native_zero_proxy_event = {
                "event": "zero_proxy_safety_native_finalization",
                "policy_id": ZERO_PROXY_SUPPORT_POLICY_ID,
                "identity_baseline_squaring_steps": int(run_config.squaring_steps),
                "status": "passed" if native_zero_proxy_report.passed else "failed",
                "criterion": native_zero_proxy_report.reason
                or "fixed_canal_mapping_and_support_contract",
                "retryable": bool(native_zero_proxy_report.retryable),
                "failure_reason": native_zero_proxy_report.reason,
                **dict(native_zero_proxy_report.diagnostics),
            }
            zero_proxy_safety_payload["events"].append(native_zero_proxy_event)
            zero_proxy_safety_payload["native_finalization"] = {
                "policy_id": ZERO_PROXY_SUPPORT_POLICY_ID,
                "identity_baseline_squaring_steps": int(run_config.squaring_steps),
                "status": native_zero_proxy_report.status,
                "reason": native_zero_proxy_report.reason,
                **dict(native_zero_proxy_report.diagnostics),
            }
            if not native_zero_proxy_report.passed and status == "completed":
                status = native_zero_proxy_report.status
                failure = f"final native zero-proxy safety: {native_zero_proxy_report.reason}"
        except Exception as exc:
            zero_proxy_safety_payload["events"].append(
                {
                    "event": "zero_proxy_safety_native_finalization",
                    "policy_id": ZERO_PROXY_SUPPORT_POLICY_ID,
                    "identity_baseline_squaring_steps": int(run_config.squaring_steps),
                    "status": "failed",
                    "criterion": "frozen_support_and_fixed_canal_required",
                    "retryable": False,
                    "failure_reason": str(exc),
                    "validation_error_type": type(exc).__name__,
                }
            )
            zero_proxy_safety_payload["native_finalization"] = {
                "policy_id": ZERO_PROXY_SUPPORT_POLICY_ID,
                "identity_baseline_squaring_steps": int(run_config.squaring_steps),
                "status": "failed_zero_proxy_support",
                "reason": str(exc),
                "validation_error_type": type(exc).__name__,
            }
            if status == "completed":
                status = "failed_zero_proxy_support"
                failure = f"final native zero-proxy safety: {exc}"
        result_provenance["zero_proxy_safety"] = zero_proxy_safety_payload

    if status == "completed":
        if (
            not transform_validity.any()
            or not torch.isfinite(phi[transform_validity]).all()
        ):
            status = "failed_nonfinite"
            failure = "final native transform is empty or nonfinite"
        elif not jac_valid.any() or not torch.isfinite(det[jac_valid]).all():
            status = "failed_nonfinite"
            failure = "final native Jacobian is empty or nonfinite"
        elif folding_is_substantial(
            det,
            jac_valid,
            limit=_run_failure_fold_fraction(run_config),
        ):
            status = "failed_folding"
            failure = "final native Jacobian folding is substantial"
        else:
            def native_fov_validity() -> tuple[torch.Tensor, torch.Tensor]:
                maps = native_anatomy_fov_fn(
                    velocity, native_geometry, squaring_steps=int(run_config.squaring_steps)
                )
                if not isinstance(maps, (tuple, list)) or len(maps) != 2:
                    raise TypeError("native anatomy-FOV callback must return identity and candidate maps")
                for name, validity in zip(("identity", "candidate"), maps):
                    if not isinstance(validity, torch.Tensor) or validity.dtype is not torch.bool:
                        raise TypeError(f"native anatomy-FOV callback {name} map must be boolean")
                    if tuple(validity.shape) != (1, *native_geometry.shape_zyx):
                        raise ValueError(f"native anatomy-FOV callback {name} map must match native shape")
                    if validity.device != velocity.device:
                        raise ValueError(f"native anatomy-FOV callback {name} map must share velocity device")
                runtime = dict(native_anatomy_fov_runtime)
                runtime.update(
                    squaring_steps=int(run_config.squaring_steps),
                    device=str(velocity.device),
                    dtype=str(velocity.dtype),
                    execution_status="returned",
                )
                result_provenance["native_anatomy_fov_runtime_v1"] = runtime
                return maps[0], maps[1]

            anatomy_status, anatomy_failure, final_native_anatomy_fov = _anatomy_fov_native_failure(
                inputs=inputs,
                native_geometry=native_geometry,
                velocity=velocity,
                run_config=run_config,
                after_roi=after_native_anatomy_roi,
                native_validity_fn=native_fov_validity if native_anatomy_fov_fn is not None else None,
            )
            if anatomy_status is not None:
                status = anatomy_status
                failure = (
                    None
                    if anatomy_failure is None
                    else f"final native anatomy FOV: {anatomy_failure}"
                )
            else:
                final_field_diagnostics, field_failure = (
                    _stream_final_field_diagnostics(
                        inputs=inputs,
                        source_geometry=(
                            inputs.get("geometry")
                            if isinstance(inputs, Mapping)
                            else getattr(inputs, "fixed_geometry", None)
                            or getattr(inputs, "geometry", None)
                            or getattr(getattr(inputs, "I2", None), "geometry", None)
                        ),
                        final_geometry=native_geometry,
                        velocity=velocity,
                        phi=phi,
                        transform_validity=transform_validity,
                        squaring_steps=run_config.squaring_steps,
                        after_field_release=after_field_release,
                    )
                )
                if field_failure is not None:
                    status = "failed_invalid_fields"
                    failure = f"final native QA: {field_failure}"

    existing_boundary_diagnostics = result_provenance.get(
        "boundary_pilot_diagnostics"
    )
    if isinstance(existing_boundary_diagnostics, Mapping):
        boundary_diagnostics = dict(existing_boundary_diagnostics)
        boundary_diagnostics["snapshots"] = dict(
            existing_boundary_diagnostics.get("snapshots", {})
        )
    else:
        boundary_diagnostics = initialize_diagnostics(
            result_provenance.get("image_boundary_constraint")
        )
    if bool(boundary_diagnostics.get("enabled", False)):
        try:
            native_rois = _native_clinical_roi_masks(
                inputs=inputs,
                native_geometry=native_geometry,
                velocity=velocity,
                run_config=run_config,
            )
            native_anatomy_validity = None
            if native_rois is not None:
                _residual_coordinates, native_anatomy_validity = (
                    residual_pull_coordinates_in_fov(
                        velocity,
                        native_geometry,
                        squaring_steps=int(run_config.squaring_steps),
                    )
                )
            native_snapshot = build_snapshot(
                name="native.finalization",
                level_factor=None,
                geometry=native_geometry,
                velocity=velocity,
                phi=phi,
                transform_validity=transform_validity,
                displacement=displacement,
                det=det,
                jacobian_validity=jac_valid,
                accepted_updates=sum(
                    int(item.get("optimizer_steps", 0))
                    for item in level_results
                    if isinstance(item, Mapping)
                ),
                termination={"status": status, "failure_reason": failure},
                anatomy_rois=native_rois,
                anatomy_candidate_valid=(
                    native_anatomy_validity if native_rois is not None else None
                ),
                anatomy_occupancy_threshold=(
                    0.5
                    if getattr(run_config, "anatomy_fov", None) is None
                    else run_config.anatomy_fov.occupancy_threshold
                ),
                dose_support=(
                    None
                    if final_field_diagnostics.get("C_D_RS") is None
                    else final_field_diagnostics["C_D_RS"].get("coverage_metrics")
                ),
            )
            set_snapshot(boundary_diagnostics, native_snapshot)
        except Exception as exc:
            boundary_diagnostics.setdefault("errors", []).append(
                {
                    "snapshot": "native.finalization",
                    "error": str(exc),
                    "phase": "native_finalization",
                }
            )
            if status == "completed":
                status = "failed_boundary_diagnostics"
                failure = f"boundary pilot diagnostics: {exc}"

        required = boundary_diagnostics.get("required_snapshots")
        if not isinstance(required, list):
            required = ["native.finalization"]
            for factor in (4, 2):
                if factor in {
                    int(value) for value in getattr(run_config, "level_factors", ())
                }:
                    required.extend(
                        (f"factor{factor}.entry", f"factor{factor}.completion")
                    )
            boundary_diagnostics["required_snapshots"] = required
        missing = [
            str(name)
            for name in required
            if boundary_diagnostics.get("snapshots", {}).get(str(name)) is None
        ]
        if missing:
            boundary_diagnostics["missing_required_snapshots"] = missing
            if status == "completed":
                status = "failed_boundary_diagnostics"
                failure = (
                    "boundary pilot diagnostics missing required snapshots: "
                    + ", ".join(missing)
                )

    if status.startswith("failed_") and level_results:
        level_results[-1]["status"] = status
    result_provenance.update(
        {
            "final_field_diagnostics": final_field_diagnostics,
            "final_native_anatomy_fov": final_native_anatomy_fov,
            "boundary_pilot_diagnostics": boundary_diagnostics,
            "status": status,
            "failure_reason": failure,
        }
    )
    final_evaluation: dict[str, Any] = {
        "status": status,
        "failure_reason": failure,
        "geometry": geometry_payload(native_geometry),
        "optimization_geometry": result_provenance.get(
            "optimization_geometry", geometry_payload(native_geometry)
        ),
        "velocity_units": "physical_mm",
        "native_evaluation_resampled": bool(
            result_provenance.get("native_evaluation_resampled", False)
        ),
        "velocity_stats": _field_stats(velocity, vector_axis=1),
        "displacement_stats": _field_stats(displacement, vector_axis=-1),
        "field_statistics_definition": PHYSICAL_VECTOR_STATISTICS_DEFINITION,
        "field_statistics_units": PHYSICAL_VECTOR_STATISTICS_UNITS,
        "jacobian": jacobian_metrics(det, jac_valid),
        "coverage_valid_fraction": (
            None
            if final_field_diagnostics.get("C_D_RS") is None
            else final_field_diagnostics["C_D_RS"]["coverage_metrics"]["coverage_valid_fraction"]
        ),
        "support_fraction": (
            None
            if final_field_diagnostics.get("C_D_RS") is None
            else final_field_diagnostics["C_D_RS"]["coverage_metrics"]["support_fraction"]
        ),
        "coverage_metrics": (
            None
            if final_field_diagnostics.get("C_D_RS") is None
            else final_field_diagnostics["C_D_RS"]["coverage_metrics"]
        ),
        "warped_fields": sorted(final_field_diagnostics),
        "field_diagnostics": final_field_diagnostics,
        "anatomy_fov": final_native_anatomy_fov,
        "boundary_pilot_diagnostics": boundary_diagnostics,
        "coordinate_convention": COORDINATE_CONVENTION,
        "transform_composition": TRANSFORM_COMPOSITION,
    }

    host_velocity = velocity.detach().cpu()
    host_phi = phi.detach().cpu()
    host_displacement = displacement.detach().cpu()
    host_det = det.detach().cpu()
    host_jac_valid = jac_valid.detach().cpu()
    host_transform_validity = transform_validity.detach().cpu()
    if output_dir is not None:
        output_path = Path(output_dir)
        if status == "completed":
            case_id = result_provenance["case_id"]
            experiment_id = result_provenance.get("experiment_id", mode)
            run_id = result_provenance.get("run_id", experiment_id)
            velocity_artifact_path = output_path / "final_native_velocity.pt"
            torch.save(
                {
                    "velocity_xyz_mm": host_velocity,
                    "velocity_units": "physical_mm",
                    "geometry": geometry_payload(native_geometry),
                    "case_id": case_id,
                    "experiment_id": experiment_id,
                    "mode": mode,
                    "run_id": run_id,
                },
                velocity_artifact_path,
            )
            velocity_artifact = {
                "path": velocity_artifact_path.name,
                "sha256": _sha256_file(velocity_artifact_path),
                "contents": "native-grid residual SVF velocity_xyz_mm",
                "geometry": geometry_payload(native_geometry),
                "velocity_units": "physical_mm",
            }
            transform_artifact_path = output_path / "final_native_transform.pt"
            torch.save(
                {
                    "phi_xyz_mm": host_phi,
                    "transform_validity": host_transform_validity,
                    "coordinate_convention": COORDINATE_CONVENTION,
                    "transform_composition": TRANSFORM_COMPOSITION,
                    "geometry": geometry_payload(native_geometry),
                    "case_id": case_id,
                    "experiment_id": experiment_id,
                    "mode": mode,
                    "run_id": run_id,
                },
                transform_artifact_path,
            )
            transform_artifact = {
                "path": transform_artifact_path.name,
                "sha256": _sha256_file(transform_artifact_path),
                "contents": "native-grid absolute physical-LPS pull transform and validity",
                "geometry": geometry_payload(native_geometry),
                "coordinate_convention": COORDINATE_CONVENTION,
                "transform_composition": TRANSFORM_COMPOSITION,
            }
            result_provenance["final_native_velocity_artifact"] = velocity_artifact
            result_provenance["final_native_transform_artifact"] = transform_artifact
            final_evaluation["final_native_velocity_artifact"] = velocity_artifact
            final_evaluation["final_native_transform_artifact"] = transform_artifact
        _write_json(output_path / "final_evaluation_summary.json", final_evaluation)

    result = Stage2RunResult(
        status=status,
        mode=mode,
        final_velocity=host_velocity,
        final_delta_phi=host_phi,
        final_displacement=host_displacement,
        final_jacobian=host_det,
        final_jacobian_validity=host_jac_valid,
        final_fields=None,
        history=history,
        level_results=level_results,
        failure_reason=failure,
        provenance=result_provenance,
    )
    if output_dir is not None:
        # This status-bearing summary is the completed-run marker and is
        # deliberately written only after transform/field QA and artifacts.
        _write_json(
            Path(output_dir) / "run_summary.json",
            {
                "status": status,
                "failure_reason": failure,
                "mode": mode,
                "history": history,
                "provenance": result.provenance,
                "final_evaluation": final_evaluation,
            },
        )
    final_device = velocity.device
    velocity = phi = displacement = det = jac_valid = transform_validity = None
    gc.collect()
    if final_device.type == "cuda":
        torch.cuda.empty_cache()
    return result


__all__ = [
    "COORDINATE_CONVENTION",
    "PHYSICAL_VECTOR_STATISTICS_DEFINITION",
    "PHYSICAL_VECTOR_STATISTICS_UNITS",
    "Stage2RunResult",
    "TRANSFORM_COMPOSITION",
    "finalize_stage2_velocity",
]
