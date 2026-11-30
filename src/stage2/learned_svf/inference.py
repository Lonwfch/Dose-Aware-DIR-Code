"""Checkpoint-only Learned-SVF inference through the common finalizer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
import warnings

import numpy as np
import torch
from torch import nn

from src.config.learned_svf import LearnedSVFTrainingConfig
from src.stage1.geometry import SpatialGeometry, same_grid
from src.stage1.types import SpatialVolume
from src.stage2.engine import Stage2OptimizationConfig
from src.stage2.learned_svf.checkpoint import load_training_checkpoint
from src.stage2.learned_svf.sample import build_learned_svf_sample
from src.stage2.learned_svf.trainer import _confidence_identity, _input_identity
from src.stage2.pyramid import GeometryPyramid, resample_scalar, transfer_velocity
from src.stage2.result_artifacts import (
    COORDINATE_CONVENTION,
    Stage2RunResult,
    finalize_stage2_velocity,
    geometry_payload,
)


def _source_geometry(inputs: Any) -> SpatialGeometry:
    if isinstance(inputs, Mapping):
        geometry = inputs.get("fixed_geometry") or inputs.get("geometry")
        if geometry is None:
            geometry = getattr(inputs.get("I2"), "geometry", None)
    else:
        geometry = getattr(inputs, "fixed_geometry", None) or getattr(
            inputs, "geometry", None
        )
        if geometry is None:
            geometry = getattr(getattr(inputs, "I2", None), "geometry", None)
    if not isinstance(geometry, SpatialGeometry):
        raise ValueError("inference inputs must provide a native SpatialGeometry")
    return geometry


def _input_value(inputs: Any, name: str) -> Any:
    return inputs.get(name) if isinstance(inputs, Mapping) else getattr(inputs, name, None)


def _identity_value(inputs: Any, name: str) -> str:
    value = _input_value(inputs, name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"inference inputs must provide non-empty {name}")
    return value


def _raw_ct_tensor(
    inputs: Any,
    name: str,
    *,
    geometry: SpatialGeometry,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    value = _input_value(inputs, name)
    if isinstance(value, SpatialVolume):
        if not same_grid(value.geometry, geometry):
            raise ValueError(f"inputs.{name} geometry must match native geometry")
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="The given NumPy array is not writable"
            )
            tensor = torch.as_tensor(value.data).clone()
    else:
        if hasattr(value, "data") and not isinstance(value, (torch.Tensor, np.ndarray)):
            value = value.data
        tensor = torch.as_tensor(value) if value is not None else None
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"inputs.{name} must be tensor-like CT data")
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4 or tensor.shape[0] != 1:
        raise ValueError(f"inputs.{name} must have shape (1,Z,Y,X)")
    if tuple(tensor.shape[-3:]) != geometry.shape_zyx:
        raise ValueError(f"inputs.{name} must occupy native geometry")
    if tensor.is_complex() or not tensor.is_floating_point():
        tensor = tensor.float()
    tensor = tensor.to(device=device, dtype=dtype)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"inputs.{name} must be finite")
    return tensor


def _factor2_sample(
    inputs: Any,
    native_geometry: SpatialGeometry,
    *,
    device: torch.device,
    dtype: torch.dtype,
):
    factor2_geometry = GeometryPyramid.from_geometry(
        native_geometry, factors=(2,)
    ).level(0).geometry
    factor2_inputs = SimpleNamespace(
        I_RS=resample_scalar(
            _raw_ct_tensor(
                inputs,
                "I_RS",
                geometry=native_geometry,
                device=device,
                dtype=dtype,
            ),
            native_geometry,
            factor2_geometry,
            mode="linear",
        ),
        I2=resample_scalar(
            _raw_ct_tensor(
                inputs,
                "I2",
                geometry=native_geometry,
                device=device,
                dtype=dtype,
            ),
            native_geometry,
            factor2_geometry,
            mode="linear",
        ),
    )
    return build_learned_svf_sample(factor2_inputs, factor2_geometry)


def _factor2_runtime_contract(
    scientific_config: Any,
    factor2_geometry: SpatialGeometry,
    run_config: Stage2OptimizationConfig,
) -> None:
    if not isinstance(scientific_config, Mapping):
        raise ValueError("scientific configuration must include runtime levels")
    runtime = scientific_config.get("runtime")
    levels = runtime.get("levels") if isinstance(runtime, Mapping) else None
    if isinstance(levels, (str, bytes, bytearray)) or not isinstance(levels, Sequence):
        raise ValueError("scientific configuration must include runtime levels")
    matches = [level for level in levels if isinstance(level, Mapping) and level.get("factor") == 2]
    if len(matches) != 1:
        raise ValueError("scientific configuration must identify exactly one factor-2 level")
    factor2 = matches[0]
    if factor2.get("squaring_steps") != run_config.squaring_steps:
        raise ValueError("factor-2 squaring_steps mismatch finalizer run configuration")
    expected_geometry = {
        **geometry_payload(factor2_geometry),
        "coordinate_system": factor2_geometry.coordinate_system,
    }
    if factor2.get("target_geometry") != expected_geometry:
        raise ValueError("factor-2 checkpoint geometry does not match rebuilt sample")


def _validate_runtime_identities(
    scientific_config: Any,
    training_config: LearnedSVFTrainingConfig,
    inputs: Any,
    frozen_confidence: Any,
) -> None:
    if not isinstance(scientific_config, Mapping):
        raise ValueError("scientific configuration must include runtime levels")
    runtime = scientific_config.get("runtime")
    levels = runtime.get("levels") if isinstance(runtime, Mapping) else None
    if isinstance(levels, (str, bytes, bytearray)) or not isinstance(levels, Sequence):
        raise ValueError("scientific configuration must include runtime levels")
    live_input = _input_identity(inputs)
    live_confidence = _confidence_identity(frozen_confidence)
    for configured_level in training_config.levels:
        matches = [
            level
            for level in levels
            if isinstance(level, Mapping)
            and level.get("factor") == configured_level.factor
        ]
        if len(matches) != 1:
            raise ValueError(
                f"scientific configuration must identify factor-{configured_level.factor} exactly once"
            )
        stored = matches[0]
        if stored.get("input") != live_input:
            raise ValueError(
                f"factor-{configured_level.factor} runtime input identity mismatch"
            )
        if stored.get("confidence") != live_confidence:
            raise ValueError(
                f"factor-{configured_level.factor} runtime confidence identity mismatch"
            )


def _model_device_and_dtype(model: nn.Module) -> tuple[torch.device, torch.dtype]:
    parameters = tuple(model.parameters())
    if not parameters:
        raise ValueError("Learned-SVF inference model must have parameters")
    devices = {parameter.device for parameter in parameters}
    if len(devices) != 1:
        raise ValueError("Learned-SVF inference model parameters must share one device")
    floating = [parameter for parameter in parameters if parameter.is_floating_point()]
    if not floating:
        raise ValueError("Learned-SVF inference model must have floating parameters")
    dtypes = {parameter.dtype for parameter in floating}
    if len(dtypes) != 1:
        raise ValueError("Learned-SVF inference model parameters must share one dtype")
    return next(iter(devices)), next(iter(dtypes))


def _validate_training_config(config: LearnedSVFTrainingConfig) -> None:
    if not isinstance(config, LearnedSVFTrainingConfig):
        raise TypeError("training_config must be LearnedSVFTrainingConfig")
    if tuple(level.factor for level in config.levels) != (4, 2):
        raise ValueError("Learned-SVF inference requires factors 4 then 2")
    if config.checkpoint_selection != "final_factor2":
        raise ValueError("Learned-SVF inference requires final_factor2 selection")
    if config.optimizer != "adam" or config.weight_decay != 0.0:
        raise ValueError("Learned-SVF inference checkpoint requires Adam with zero decay")


def _validate_completion(loaded: Any, config: LearnedSVFTrainingConfig) -> None:
    final_index = len(config.levels) - 1
    final_level = config.levels[final_index]
    expected_cursor = (final_index, final_level.factor, final_level.updates)
    actual_cursor = (
        loaded.cursor.factor_index,
        loaded.cursor.factor,
        loaded.cursor.completed_updates,
    )
    if not loaded.is_final:
        raise ValueError("inference requires a final checkpoint")
    if actual_cursor != expected_cursor or loaded.requires_earlier_gradient:
        raise ValueError("checkpoint is missing factor-2 completion")
    if not loaded.history:
        raise ValueError("checkpoint is missing factor-2 completion history marker")
    last = loaded.history[-1]
    if last.get("factor") != final_level.factor or last.get("update") != final_level.updates:
        raise ValueError("checkpoint is missing factor-2 completion history marker")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _protected_provenance(
    supplied: Mapping[str, Any], expected: Mapping[str, Any]
) -> dict[str, Any]:
    result = dict(supplied)
    for key, value in expected.items():
        if key in result and result[key] != value:
            raise ValueError(f"inference provenance {key} contradicts checkpoint/input identity")
        result[key] = value
    return result


def run_learned_svf_inference(
    *,
    model_factory: Callable[[], nn.Module],
    checkpoint_path: str | Path,
    inputs: Any,
    frozen_confidence: Any,
    training_config: LearnedSVFTrainingConfig,
    scientific_config: Any,
    normalization_contract: Any,
    coordinate_convention: str,
    training_case_ids: Sequence[str],
    run_config: Stage2OptimizationConfig,
    output_dir: str | Path,
    provenance: Mapping[str, Any],
) -> Stage2RunResult:
    """Predict once from canonical final factor-2 state and finalize natively."""
    _validate_training_config(training_config)
    if not isinstance(run_config, Stage2OptimizationConfig):
        raise TypeError("run_config must be Stage2OptimizationConfig")
    checkpoint = Path(checkpoint_path)
    if checkpoint.name != "final_factor2.pt":
        raise ValueError("inference accepts only canonical final_factor2.pt")
    if not callable(model_factory):
        raise TypeError("model_factory must be callable")
    model = model_factory()
    if not isinstance(model, nn.Module):
        raise TypeError("model_factory must return torch.nn.Module")
    device, model_dtype = _model_device_and_dtype(model)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config.levels[0].learning_rate,
        weight_decay=training_config.weight_decay,
    )
    loaded = load_training_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        model_config=training_config.model,
        training_config=training_config,
        scientific_config=scientific_config,
        normalization_contract=normalization_contract,
        coordinate_convention=coordinate_convention,
        training_case_ids=training_case_ids,
        restore_rng=False,
        map_location=device,
    )
    _validate_completion(loaded, training_config)

    case_id = _identity_value(inputs, "case_id")
    subject_id = _identity_value(inputs, "subject_id")
    if case_id not in loaded.training_case_ids:
        raise ValueError("inference case does not match final checkpoint training case")
    if coordinate_convention != COORDINATE_CONVENTION:
        raise ValueError("coordinate convention is not the physical-LPS pull convention")
    _validate_runtime_identities(
        scientific_config,
        training_config,
        inputs,
        frozen_confidence,
    )

    native_geometry = _source_geometry(inputs)
    sample = _factor2_sample(
        inputs,
        native_geometry,
        device=device,
        dtype=model_dtype,
    )
    _factor2_runtime_contract(scientific_config, sample.geometry, run_config)
    model.eval()
    use_amp = bool(training_config.network_amp and device.type == "cuda")
    with torch.no_grad():
        with torch.autocast(device_type="cuda", enabled=use_amp):
            factor2_velocity = model(sample.network_input)
        factor2_velocity = factor2_velocity.float()
        expected_shape = (1, 3, *sample.geometry.shape_zyx)
        if tuple(factor2_velocity.shape) != expected_shape:
            raise ValueError(
                f"network velocity must have shape {expected_shape}, got {tuple(factor2_velocity.shape)}"
            )
        if not torch.isfinite(factor2_velocity).all():
            raise ValueError("network velocity must be finite")
        native_velocity = transfer_velocity(
            factor2_velocity, sample.geometry, native_geometry
        ).float()
        if not torch.isfinite(native_velocity).all():
            raise ValueError("transferred native velocity must be finite")

    checkpoint_reference = {
        "path": str(checkpoint.resolve()),
        "sha256": _sha256(checkpoint),
        "selection": "final_factor2",
        "schema": 2,
        "cursor": {
            "factor_index": loaded.cursor.factor_index,
            "factor": loaded.cursor.factor,
            "completed_updates": loaded.cursor.completed_updates,
        },
        "config_digests": dict(loaded.config_digests),
    }
    result_provenance = _protected_provenance(
        provenance,
        {
            "backend": "learned_svf",
            "coordinate_convention": COORDINATE_CONVENTION,
            "scientific_config": scientific_config,
            "training_case_ids": list(loaded.training_case_ids),
            "inference_case_id": case_id,
            "training_case_overlap": True,
            "subject_id": subject_id,
            "case_id": case_id,
            "optimization_geometry": geometry_payload(sample.geometry),
            "native_evaluation_resampled": True,
            "learned_svf_checkpoint": checkpoint_reference,
            "history": [dict(item) for item in loaded.history],
        },
    )
    return finalize_stage2_velocity(
        native_velocity=native_velocity,
        native_geometry=native_geometry,
        inputs=inputs,
        frozen_confidence=frozen_confidence,
        run_config=run_config,
        output_dir=Path(output_dir),
        provenance=result_provenance,
    )


__all__ = ["run_learned_svf_inference"]
