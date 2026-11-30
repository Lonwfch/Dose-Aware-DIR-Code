"""Deterministic factor-4/factor-2 Learned-SVF training orchestration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter
from typing import Any, Callable
import warnings

import numpy as np
import torch
from torch import nn

from src.config.learned_svf import LearnedSVFTrainingConfig
from src.stage1.geometry import SpatialGeometry, same_grid
from src.stage2.lazy_context import FrozenConfidenceCache
from src.stage2.learned_svf.checkpoint import (
    TrainingCursor,
    config_digest,
    load_training_checkpoint,
    next_training_position,
    save_training_checkpoint,
)
from src.stage2.scientific_core import (
    VelocityObjectiveResult,
    compute_velocity_objective_gradient,
)


A2_TERM_NAMES = ("ct", "dose", "keep", "smooth", "jac", "cov")
_KNOWN_NONDETERMINISTIC_OPERATION = "grid_sampler_3d_backward_cuda"
_DETERMINISM_EXCEPTION_POLICY = (
    "scoped_warn_only_known_cuda_grid_sampler_3d_backward"
)
_MEMORY_STRATEGY = {
    "detached_velocity_gradient_bridge": "two_pass_recompute",
    "level_state_release": "explicit_cache_and_parameter_gradient_release",
}
_NONDETERMINISTIC_WARNING_MARKERS = (
    "does not have a deterministic implementation",
    "nondeterministic",
    "non-deterministic",
)
_DIAGNOSTIC_DEFINITION = (
    "median(last 10 factor-2 total losses) < "
    "median(first 10 factor-2 total losses)"
)


@dataclass(frozen=True)
class LearnedSVFStepResult:
    objective: VelocityObjectiveResult
    gradient_norm: float
    max_velocity_norm: float
    elapsed_seconds: float
    cuda_peak_allocated_bytes: int
    cuda_peak_reserved_bytes: int
    head_was_zero: bool
    head_gradient_nonzero: bool
    non_head_gradient_nonzero: bool


@dataclass(frozen=True)
class LearnedSVFTrainingResult:
    history: tuple[dict[str, Any], ...]
    overfit_diagnostic: dict[str, Any]
    final_checkpoint_path: Path
    latest_checkpoint_path: Path
    training_summary_path: Path
    config_digests: Mapping[str, str]


def _configure_determinism(seed: int, *, seed_rng: bool) -> None:
    if type(seed) is not int:
        raise TypeError("deterministic seed must be an integer")
    if type(seed_rng) is not bool:
        raise TypeError("seed_rng must be bool")
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if seed_rng:
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _warn_only_determinism_enabled() -> bool:
    getter = getattr(torch, "is_deterministic_algorithms_warn_only_enabled", None)
    return bool(getter()) if callable(getter) else False


def _restore_determinism_state(enabled: bool, warn_only: bool) -> None:
    """Restore the exact process-wide deterministic-algorithm state."""
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@contextmanager
def _scoped_known_cuda_determinism_exception(device: torch.device | str):
    """Allow only the known CUDA grid-sample backward warning in one scope.

    Supported operations remain under strict deterministic enforcement.  The
    scope is intentionally narrow: it temporarily requests PyTorch''s
    ``warn_only`` behavior while the scientific backward and network bridge
    execute, captures nondeterminism warnings, and fails closed on any warning
    that is not the approved 3-D CUDA grid-sample exception.
    """
    target = torch.device(device)
    previous_enabled = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = _warn_only_determinism_enabled()
    if target.type != "cuda" or not previous_enabled:
        yield
        return

    records: list[warnings.WarningMessage] = []
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            yield
            records.extend(caught)
    finally:
        _restore_determinism_state(previous_enabled, previous_warn_only)

    unexpected: list[str] = []
    known = _KNOWN_NONDETERMINISTIC_OPERATION.casefold()
    for record in records:
        message = str(record.message)
        lowered = message.casefold()
        if any(marker in lowered for marker in _NONDETERMINISTIC_WARNING_MARKERS):
            if known not in lowered:
                unexpected.append(message)
    if unexpected:
        details = " | ".join(unexpected)
        raise RuntimeError(
            "unexpected nondeterministic operation warning under the scoped "
            f"CUDA policy: {details}"
        )


def reproducibility_provenance(
    config: LearnedSVFTrainingConfig, device: torch.device | str
) -> dict[str, Any]:
    """Return explicit runtime controls and the approved CUDA exception."""
    if not isinstance(config.seed, int) or isinstance(config.seed, bool):
        raise TypeError("training seed must be an integer")
    target = torch.device(device)
    gpu = None
    if target.type == "cuda":
        gpu = torch.cuda.get_device_name(target)
    return {
        "device": str(target),
        "gpu": gpu,
        "pytorch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "seed": int(config.seed),
        "seed_controls": ["python", "numpy", "torch_cpu", "torch_cuda"],
        "network_amp_terminal_output": "fp32",
        "deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "deterministic_algorithms_warn_only": _warn_only_determinism_enabled(),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "known_nondeterministic_operations": [
            _KNOWN_NONDETERMINISTIC_OPERATION
        ],
        "memory_strategy": {
            **_MEMORY_STRATEGY,
            "activation_checkpointing": bool(
                config.model.activation_checkpointing
            ),
        },
        "determinism_exception_policy": (
            _DETERMINISM_EXCEPTION_POLICY
            if target.type == "cuda"
            else "strict_deterministic_supported_operations"
        ),
    }


def _build_model(model_factory: Callable[[], nn.Module]) -> nn.Module:
    if not callable(model_factory):
        raise TypeError("model_factory must be callable")
    model = model_factory()
    if not isinstance(model, nn.Module):
        raise TypeError("model_factory must return torch.nn.Module")
    return model


def _zero_output_head(model: nn.Module) -> bool:
    head = getattr(model, "output_head", None)
    return isinstance(head, nn.Module) and all(
        torch.count_nonzero(parameter.detach()) == 0 for parameter in head.parameters()
    )


def _validate_a2_result(result: VelocityObjectiveResult) -> None:
    if not isinstance(result, VelocityObjectiveResult):
        raise TypeError("scientific core must return VelocityObjectiveResult")
    expected = A2_TERM_NAMES
    if (
        tuple(result.raw_terms) != expected
        or tuple(result.weighted_terms) != expected
        or tuple(result.active_terms) != expected
    ):
        raise ValueError(
            "A2 objective terms must be exactly ct,dose,keep,smooth,jac,cov"
        )
    if not all(result.active_terms.values()):
        raise ValueError("all exact A2 objective terms must be active")
    if any(value is None for value in result.raw_terms.values()):
        raise ValueError("active A2 raw diagnostics must be present")
    scalar_values = [result.total_loss, *result.weighted_terms.values()]
    scalar_values.extend(value for value in result.raw_terms.values() if value is not None)
    if any(not math.isfinite(float(value)) for value in scalar_values):
        raise ValueError("scientific objective diagnostics must be finite")
    gradient = result.velocity_gradient
    if not isinstance(gradient, torch.Tensor) or gradient.dtype is not torch.float32:
        raise ValueError("scientific velocity_gradient must be FP32")
    if not torch.isfinite(gradient).all():
        raise ValueError("scientific velocity_gradient must be finite")


def _parameter_gradient_metrics(
    model: nn.Module,
) -> tuple[float, bool, bool, bool]:
    head = getattr(model, "output_head", None)
    if not isinstance(head, nn.Module):
        raise TypeError("Learned-SVF model must expose output_head")
    head_ids = {id(parameter) for parameter in head.parameters()}
    head_was_zero = all(
        torch.count_nonzero(parameter.detach()) == 0 for parameter in head.parameters()
    )
    squared_norm = 0.0
    head_nonzero = False
    non_head_nonzero = False
    for parameter in model.parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        if not torch.isfinite(gradient).all():
            raise ValueError("network parameter gradient is nonfinite")
        squared_norm += float(gradient.detach().float().square().sum().cpu())
        is_nonzero = bool(torch.count_nonzero(gradient.detach()))
        if id(parameter) in head_ids:
            head_nonzero = head_nonzero or is_nonzero
        else:
            non_head_nonzero = non_head_nonzero or is_nonzero
    if not math.isfinite(squared_norm):
        raise ValueError("network gradient norm is nonfinite")
    if head_was_zero:
        if not head_nonzero:
            raise ValueError("first zero-head update requires finite nonzero head gradients")
        if non_head_nonzero:
            raise ValueError("zero head must block earlier-layer gradients on first update")
    return math.sqrt(squared_norm), head_was_zero, head_nonzero, non_head_nonzero


def learned_svf_training_step(
    *,
    model: nn.Module,
    sample: Any,
    optimizer: torch.optim.Adam,
    scientific_args: Mapping[str, Any],
    use_network_amp: bool,
) -> LearnedSVFStepResult:
    """Run one two-pass network/science-gradient/Adam update.

    The first network forward is detached so the scientific objective never
    retains U-Net activations.  After the scientific graph has been released,
    the network is recomputed with autograd and bridged with the saved FP32
    ``dL/dv``.  This changes only the memory lifecycle; the scientific
    objective and velocity representation are unchanged.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be torch.nn.Module")
    if not isinstance(optimizer, torch.optim.Adam):
        raise TypeError("optimizer must be Adam")
    if type(use_network_amp) is not bool:
        raise TypeError("use_network_amp must be bool")
    network_input = getattr(sample, "network_input", None)
    if not isinstance(network_input, torch.Tensor):
        raise TypeError("sample must provide network_input")
    if use_network_amp and network_input.device.type != "cuda":
        raise ValueError("network AMP may be enabled only for CUDA input")
    device = network_input.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    started = perf_counter()

    # Pass 1: no network activation graph is retained while the scientific
    # objective constructs and backpropagates its FP32 velocity graph.
    with torch.no_grad():
        with torch.autocast(device_type="cuda", enabled=use_network_amp):
            velocity_value = model(sample.network_input)
    if not isinstance(velocity_value, torch.Tensor):
        raise TypeError("model must return a velocity tensor")
    velocity_leaf = velocity_value.float().detach().requires_grad_(True)
    velocity_norm = torch.linalg.vector_norm(velocity_value.detach().float(), dim=1)
    max_velocity_norm = float(velocity_norm.max().cpu())
    with _scoped_known_cuda_determinism_exception(device):
        result = compute_velocity_objective_gradient(
            velocity=velocity_leaf, **scientific_args
        )
        _validate_a2_result(result)
        if result.velocity_gradient.shape != velocity_value.shape:
            raise ValueError("scientific velocity_gradient shape mismatch")
        # A production core already returns a detached clone, but enforce the
        # boundary here as well so a compatible test/backend cannot retain the
        # scientific graph after this pass.
        result = VelocityObjectiveResult(
            total_loss=result.total_loss,
            raw_terms=result.raw_terms,
            weighted_terms=result.weighted_terms,
            active_terms=result.active_terms,
            velocity_gradient=result.velocity_gradient.detach().clone(),
        )
    del velocity_leaf, velocity_value, velocity_norm
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    # Pass 2: recompute the same deterministic network output with autograd,
    # then bridge the saved scientific dL/dv through this fresh graph.
    with _scoped_known_cuda_determinism_exception(device):
        with torch.autocast(device_type="cuda", enabled=use_network_amp):
            v_graph = model(sample.network_input)
        if not isinstance(v_graph, torch.Tensor):
            raise TypeError("model must return a velocity tensor")
        if v_graph.shape != result.velocity_gradient.shape:
            raise ValueError("network velocity shape mismatch")
        v_graph.backward(result.velocity_gradient.to(v_graph.dtype))
    gradient_norm, head_zero, head_gradient, non_head_gradient = (
        _parameter_gradient_metrics(model)
    )
    optimizer.step()

    elapsed = perf_counter() - started
    if not math.isfinite(max_velocity_norm) or not math.isfinite(elapsed):
        raise ValueError("training step produced nonfinite diagnostics")
    allocated = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    return LearnedSVFStepResult(
        objective=result,
        gradient_norm=gradient_norm,
        max_velocity_norm=max_velocity_norm,
        elapsed_seconds=float(elapsed),
        cuda_peak_allocated_bytes=int(allocated),
        cuda_peak_reserved_bytes=int(reserved),
        head_was_zero=head_zero,
        head_gradient_nonzero=head_gradient,
        non_head_gradient_nonzero=non_head_gradient,
    )


def _release_factor_state(
    *, optimizer: torch.optim.Optimizer,
    scientific_args: Mapping[str, Any],
) -> None:
    """Release level-scoped GPU tensors before entering the next pyramid level."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be an optimizer")
    if not isinstance(scientific_args, Mapping):
        raise TypeError("scientific_args must be a mapping")
    cache = scientific_args.get("frozen_confidence_cache")
    if isinstance(cache, FrozenConfidenceCache):
        cache.release()
    # Parameter gradients are no longer needed after the completed checkpoint;
    # clearing them removes the last per-step references before factor 2.
    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    parameter_devices = {
        parameter.device
        for group in optimizer.param_groups
        for parameter in group["params"]
        if isinstance(parameter, torch.Tensor)
    }
    if any(device.type == "cuda" for device in parameter_devices):
        torch.cuda.empty_cache()


def compute_overfit_diagnostic(
    history: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate the prespecified factor-2 diagnostic without selecting state."""
    losses = [
        float(item["total_loss"])
        for item in history
        if item.get("factor") == 2
    ]
    base = {"definition": _DIAGNOSTIC_DEFINITION, "factor": 2}
    if len(losses) < 20:
        return {
            **base,
            "first_10_median": None,
            "last_10_median": None,
            "passed": None,
            "reason": "requires at least 20 completed factor-2 updates",
        }
    if any(not math.isfinite(value) for value in losses):
        raise ValueError("factor-2 diagnostic losses must be finite")
    first = float(median(losses[:10]))
    last = float(median(losses[-10:]))
    return {
        **base,
        "first_10_median": first,
        "last_10_median": last,
        "passed": last < first,
    }


def _validate_training_config(config: LearnedSVFTrainingConfig) -> None:
    if not isinstance(config, LearnedSVFTrainingConfig):
        raise TypeError("training_config must be LearnedSVFTrainingConfig")
    if config.backend != "learned_svf" or config.mode != "A2":
        raise ValueError("trainer requires the Learned-SVF A2 contract")
    if tuple(level.factor for level in config.levels) != (4, 2):
        raise ValueError("Learned-SVF training factors must be 4 then 2")
    if any(level.updates <= 0 for level in config.levels):
        raise ValueError("each Learned-SVF factor requires positive updates")
    if (
        config.optimizer != "adam"
        or config.weight_decay != 0.0
        or config.batch_size != 1
        or config.augmentation
    ):
        raise ValueError("trainer requires Adam/zero-decay, batch one, no augmentation")
    if not config.deterministic or not config.scientific_core_fp32:
        raise ValueError("trainer requires deterministic execution and FP32 science")
    if config.checkpoint_selection != "final_factor2":
        raise ValueError("trainer checkpoint selection must be final_factor2")


def _source_geometry(inputs: Any) -> SpatialGeometry:
    if isinstance(inputs, Mapping):
        geometry = inputs.get("fixed_geometry") or inputs.get("geometry")
    else:
        geometry = getattr(inputs, "fixed_geometry", None) or getattr(
            inputs, "geometry", None
        )
        if geometry is None:
            geometry = getattr(getattr(inputs, "I2", None), "geometry", None)
    if not isinstance(geometry, SpatialGeometry):
        raise ValueError("scientific inputs must provide source SpatialGeometry")
    return geometry


def _qualified_type(value: Any) -> str:
    value_type = type(value)
    return f"{value_type.__module__}.{value_type.__qualname__}"


def _geometry_identity(geometry: SpatialGeometry) -> dict[str, Any]:
    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("runtime scientific geometry must be SpatialGeometry")
    return {
        "shape_zyx": list(geometry.shape_zyx),
        "spacing_xyz_mm": list(geometry.spacing_xyz_mm),
        "origin_xyz_mm": list(geometry.origin_xyz_mm),
        "direction_xyz": geometry.direction_xyz.tolist(),
        "coordinate_system": geometry.coordinate_system,
    }


def _input_identity(inputs: Any) -> dict[str, Any]:
    identity: dict[str, Any] = {
        "type": _qualified_type(inputs),
        "source_geometry": _geometry_identity(_source_geometry(inputs)),
    }
    for name in ("case_id", "subject_id", "source_type"):
        value = inputs.get(name) if isinstance(inputs, Mapping) else getattr(inputs, name, None)
        if value is not None:
            identity[name] = str(value)
    provenance = (
        inputs.get("provenance")
        if isinstance(inputs, Mapping)
        else getattr(inputs, "provenance", None)
    )
    if provenance is not None:
        identity["provenance_digest"] = config_digest(provenance)
    return identity


def _numeric_fingerprint(value: Any, *, field_name: str) -> dict[str, Any]:
    if hasattr(value, "data") and not isinstance(value, (torch.Tensor, np.ndarray)):
        value = value.data
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        if tensor.requires_grad or tensor.grad_fn is not None:
            raise ValueError(f"confidence field {field_name!r} must be detached")
        raw = tensor.view(torch.uint8).numpy().tobytes(order="C")
        return {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"confidence field {field_name!r} must be numeric")
    contiguous = np.ascontiguousarray(array)
    return {
        "shape": list(contiguous.shape),
        "dtype": str(contiguous.dtype),
        "sha256": hashlib.sha256(contiguous.tobytes(order="C")).hexdigest(),
    }


def _confidence_identity(frozen_confidence: Any) -> dict[str, Any]:
    if frozen_confidence is None:
        raise ValueError("frozen confidence is required")
    fingerprints = {}
    for name in ("C_safe", "W_CT", "W_keep"):
        try:
            value = (
                frozen_confidence[name]
                if isinstance(frozen_confidence, Mapping)
                else getattr(frozen_confidence, name)
            )
        except (KeyError, AttributeError) as exc:
            raise ValueError(
                f"frozen confidence is missing required A2 field {name!r}"
            ) from exc
        fingerprints[name] = _numeric_fingerprint(value, field_name=name)
    identity: dict[str, Any] = {
        "type": _qualified_type(frozen_confidence),
        "fields": fingerprints,
    }
    metadata = (
        frozen_confidence.get("metadata")
        if isinstance(frozen_confidence, Mapping)
        else getattr(frozen_confidence, "metadata", None)
    )
    if metadata is not None:
        identity["metadata_digest"] = config_digest(metadata)
    return identity


def _objective_identity(objective: Any) -> dict[str, Any]:
    identity: dict[str, Any] = {"type": _qualified_type(objective)}
    provenance_factory = getattr(objective, "stage2_provenance", None)
    if callable(provenance_factory):
        identity["stage2_provenance"] = provenance_factory()
    return identity


def _effective_scientific_config(
    declared: Any,
    factors: Sequence[int],
    scientific_args_by_factor: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    required = {
        "inputs", "frozen_confidence", "objective", "geometry",
        "squaring_steps", "chunk_depth",
    }
    levels = []
    for factor in factors:
        supplied = scientific_args_by_factor[factor]
        if not isinstance(supplied, Mapping) or set(supplied) != required:
            raise ValueError(
                "scientific arguments must match compute_velocity_objective_gradient"
            )
        levels.append(
            {
                "factor": factor,
                "objective": _objective_identity(supplied["objective"]),
                "squaring_steps": supplied["squaring_steps"],
                "chunk_depth": supplied["chunk_depth"],
                "input": _input_identity(supplied["inputs"]),
                "confidence": _confidence_identity(supplied["frozen_confidence"]),
                "target_geometry": _geometry_identity(supplied["geometry"]),
            }
        )
    return {
        "declared": declared,
        "runtime": {
            "a2_terms": list(A2_TERM_NAMES),
            "levels": levels,
        },
    }


def _level_scientific_args(
    supplied: Mapping[str, Any], sample: Any
) -> dict[str, Any]:
    if not isinstance(supplied, Mapping):
        raise TypeError("scientific_args_by_factor values must be mappings")
    required = {
        "inputs", "frozen_confidence", "objective", "geometry",
        "squaring_steps", "chunk_depth",
    }
    if set(supplied) != required:
        raise ValueError(
            "scientific arguments must match compute_velocity_objective_gradient"
        )
    geometry = supplied["geometry"]
    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("scientific geometry must be SpatialGeometry")
    if not same_grid(geometry, sample.geometry):
        raise ValueError("sample and scientific geometries must match at each factor")
    source_geometry = _source_geometry(supplied["inputs"])
    result = dict(supplied)
    result["frozen_confidence_cache"] = FrozenConfidenceCache(
        supplied["frozen_confidence"],
        source_geometry,
        geometry,
        sample.network_input.device,
    )
    return result


def _engineering_provenance(config: LearnedSVFTrainingConfig, level: Any) -> dict[str, str]:
    return {
        "widths": config.model.widths_choice_class,
        "learning_rate": level.learning_rate_choice_class,
        "updates": level.updates_choice_class,
    }


def _write_training_summary(
    path: Path,
    *,
    history: Sequence[Mapping[str, Any]],
    diagnostic: Mapping[str, Any],
    final_checkpoint_path: Path,
    config: LearnedSVFTrainingConfig,
    reproducibility: Mapping[str, Any],
) -> None:
    payload = {
        "status": "completed",
        "checkpoint_selection": "final_factor2",
        "final_checkpoint": str(final_checkpoint_path.relative_to(path.parent)),
        "seed": config.seed,
        "deterministic": config.deterministic,
        "network_amp": config.network_amp,
        "scientific_core_fp32": config.scientific_core_fp32,
        "reproducibility": dict(reproducibility),
        "history": list(history),
        "overfit_diagnostic": dict(diagnostic),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train_learned_svf(
    *,
    model_factory: Callable[[], nn.Module],
    samples_by_factor: Mapping[int, Any],
    scientific_args_by_factor: Mapping[int, Mapping[str, Any]],
    training_config: LearnedSVFTrainingConfig,
    scientific_config: Any,
    normalization_contract: Any,
    coordinate_convention: str,
    training_case_ids: Sequence[str],
    output_dir: str | Path,
    resume_from: str | Path | None = None,
) -> LearnedSVFTrainingResult:
    """Train the locked two-level POC and persist the predetermined last state."""
    _validate_training_config(training_config)
    factors = tuple(level.factor for level in training_config.levels)
    if set(samples_by_factor) != set(factors) or set(scientific_args_by_factor) != set(factors):
        raise ValueError("samples and scientific arguments must exist for factors 4 and 2")
    destination = Path(output_dir)
    checkpoint_dir = destination / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    latest_path = checkpoint_dir / "latest.pt"
    final_path = checkpoint_dir / "final_factor2.pt"
    checkpoint_scientific_config = _effective_scientific_config(
        scientific_config, factors, scientific_args_by_factor
    )

    _configure_determinism(
        training_config.seed, seed_rng=resume_from is None
    )
    model = _build_model(model_factory)
    if resume_from is None and not _zero_output_head(model):
        raise ValueError("fresh Learned-SVF model must have an exactly zero output head")
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config.levels[0].learning_rate,
        weight_decay=training_config.weight_decay,
    )
    if resume_from is None:
        cursor = TrainingCursor(0, training_config.levels[0].factor, 0)
        history: list[dict[str, Any]] = []
        awaiting_earlier_gradient = False
    else:
        resume_path = final_path if final_path.is_file() else Path(resume_from)
        loaded = load_training_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            model_config=training_config.model,
            training_config=training_config,
            scientific_config=checkpoint_scientific_config,
            normalization_contract=normalization_contract,
            coordinate_convention=coordinate_convention,
            training_case_ids=training_case_ids,
            restore_rng=True,
        )
        cursor = loaded.cursor
        history = [dict(item) for item in loaded.history]
        awaiting_earlier_gradient = loaded.requires_earlier_gradient

    position = next_training_position(cursor, training_config.levels)
    if position.complete:
        if awaiting_earlier_gradient:
            raise ValueError(
                "completed checkpoint still requires an earlier-layer gradient"
            )
        save_training_checkpoint(
            final_path,
            model=model,
            optimizer=optimizer,
            cursor=cursor,
            model_config=training_config.model,
            training_config=training_config,
            scientific_config=checkpoint_scientific_config,
            normalization_contract=normalization_contract,
            coordinate_convention=coordinate_convention,
            training_case_ids=training_case_ids,
            history=history,
            is_final=True,
            requires_earlier_gradient=False,
        )
    model.train()
    for factor_index in range(position.factor_index, len(training_config.levels)):
        level = training_config.levels[factor_index]
        sample = samples_by_factor[level.factor]
        network_input = getattr(sample, "network_input", None)
        if not isinstance(network_input, torch.Tensor):
            raise TypeError("factor sample must provide tensor network_input")
        if any(parameter.device != network_input.device for parameter in model.parameters()):
            raise ValueError("model and factor sample must occupy the same device")
        level_args = _level_scientific_args(
            scientific_args_by_factor[level.factor], sample
        )
        for group in optimizer.param_groups:
            group["lr"] = level.learning_rate
        first_update = position.next_update if factor_index == position.factor_index else 0
        for update_index in range(first_update, level.updates):
            use_network_amp = bool(
                training_config.network_amp and network_input.device.type == "cuda"
            )
            step = learned_svf_training_step(
                model=model,
                sample=sample,
                optimizer=optimizer,
                scientific_args=level_args,
                use_network_amp=use_network_amp,
            )
            if awaiting_earlier_gradient:
                if not step.non_head_gradient_nonzero:
                    raise ValueError(
                        "earlier-layer gradients are required after the head becomes nonzero"
                    )
                awaiting_earlier_gradient = False
            if step.head_was_zero:
                awaiting_earlier_gradient = True
            completed_updates = update_index + 1
            update_record = {
                "factor": level.factor,
                "update": completed_updates,
                "learning_rate": float(level.learning_rate),
                "raw_terms": dict(step.objective.raw_terms),
                "weighted_terms": dict(step.objective.weighted_terms),
                "active_terms": dict(step.objective.active_terms),
                "total_loss": float(step.objective.total_loss),
                "gradient_norm": step.gradient_norm,
                "max_velocity_norm": step.max_velocity_norm,
                "elapsed_seconds": step.elapsed_seconds,
                "cuda_peak_allocated_bytes": step.cuda_peak_allocated_bytes,
                "cuda_peak_reserved_bytes": step.cuda_peak_reserved_bytes,
                "engineering_default_provenance": _engineering_provenance(
                    training_config, level
                ),
            }
            history.append(update_record)
            durable_cursor = TrainingCursor(
                factor_index, level.factor, completed_updates
            )
            is_final = (
                factor_index == len(training_config.levels) - 1
                and completed_updates == level.updates
            )
            checkpoint_kwargs = {
                "model": model,
                "optimizer": optimizer,
                "cursor": durable_cursor,
                "model_config": training_config.model,
                "training_config": training_config,
                "scientific_config": checkpoint_scientific_config,
                "normalization_contract": normalization_contract,
                "coordinate_convention": coordinate_convention,
                "training_case_ids": training_case_ids,
                "history": history,
                "requires_earlier_gradient": awaiting_earlier_gradient,
            }
            if is_final:
                save_training_checkpoint(
                    final_path, **checkpoint_kwargs, is_final=True
                )
                save_training_checkpoint(
                    latest_path, **checkpoint_kwargs, is_final=False
                )
            else:
                save_training_checkpoint(
                    latest_path, **checkpoint_kwargs, is_final=False
                )
                if completed_updates == level.updates:
                    save_training_checkpoint(
                        checkpoint_dir / f"factor{level.factor}_complete.pt",
                        **checkpoint_kwargs,
                        is_final=False,
                    )
            # The result owns a detached full-resolution dL/dv tensor. Drop it
            # before the next update so the next scientific working set cannot
            # inherit the previous update's velocity-gradient allocation.
            del step
        position = next_training_position(
            TrainingCursor(factor_index, level.factor, level.updates),
            training_config.levels,
        )
        if factor_index < len(training_config.levels) - 1:
            _release_factor_state(optimizer=optimizer, scientific_args=level_args)
            # Do not leave the completed level's sample/argument references
            # live while the next (larger) factor is admitted.
            del level_args, sample, network_input

    if awaiting_earlier_gradient:
        raise ValueError("training ended before earlier-layer gradients were verified")
    if not final_path.is_file():
        raise RuntimeError("predetermined final factor-2 checkpoint was not saved")
    diagnostic = compute_overfit_diagnostic(history)
    summary_path = destination / "training_summary.json"
    reproducibility = reproducibility_provenance(
        training_config, samples_by_factor[factors[0]].network_input.device
    )
    _write_training_summary(
        summary_path,
        history=history,
        diagnostic=diagnostic,
        final_checkpoint_path=final_path,
        config=training_config,
        reproducibility=reproducibility,
    )
    return LearnedSVFTrainingResult(
        history=tuple(history),
        overfit_diagnostic=diagnostic,
        final_checkpoint_path=final_path,
        latest_checkpoint_path=latest_path,
        training_summary_path=summary_path,
        config_digests={
            "model": config_digest(training_config.model),
            "training": config_digest(training_config),
            "scientific": config_digest(checkpoint_scientific_config),
        },
    )


__all__ = [
    "A2_TERM_NAMES",
    "LearnedSVFStepResult",
    "LearnedSVFTrainingResult",
    "compute_overfit_diagnostic",
    "learned_svf_training_step",
    "reproducibility_provenance",
    "train_learned_svf",
]
