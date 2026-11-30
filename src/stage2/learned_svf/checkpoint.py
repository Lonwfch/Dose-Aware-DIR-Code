"""Deterministic, compatibility-checked Learned-SVF training checkpoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, is_dataclass
import hashlib
import json
from pathlib import Path
import random
from types import MappingProxyType
from typing import Any
from uuid import uuid4

import numpy as np
import torch
from torch import nn


CHECKPOINT_SCHEMA_VERSION = 2


class CheckpointCompatibilityError(ValueError):
    """Raised before resume when a durable training contract has changed."""


@dataclass(frozen=True)
class TrainingCursor:
    """Durable cursor; ``completed_updates`` is the next zero-based update."""

    factor_index: int
    factor: int
    completed_updates: int

    def __post_init__(self) -> None:
        for name, value in (
            ("factor_index", self.factor_index),
            ("factor", self.factor),
            ("completed_updates", self.completed_updates),
        ):
            if type(value) is not int:
                raise TypeError(f"cursor {name} must be an integer")
        if self.factor_index < 0 or self.factor <= 0 or self.completed_updates < 0:
            raise ValueError("cursor fields must be nonnegative and factor must be positive")


@dataclass(frozen=True)
class TrainingPosition:
    factor_index: int
    factor: int | None
    next_update: int
    complete: bool


@dataclass(frozen=True)
class LoadedTrainingCheckpoint:
    path: Path
    cursor: TrainingCursor
    history: tuple[dict[str, Any], ...]
    config_digests: Mapping[str, str]
    normalization_contract: Any
    coordinate_convention: str
    training_case_ids: tuple[str, ...]
    is_final: bool
    requires_earlier_gradient: bool


def _canonical(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _canonical(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {
            str(key): _canonical(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical(item) for item in value), key=repr)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.dtype):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"configuration contains unsupported value {type(value).__name__}")


def config_digest(value: Any) -> str:
    """Return a deterministic SHA-256 digest of JSON-canonical configuration."""
    encoded = json.dumps(
        _canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and every available CUDA generator."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else [],
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    if not isinstance(state, Mapping) or set(state) != required:
        raise CheckpointCompatibilityError("checkpoint RNG state is incomplete")
    cuda_states = state["torch_cuda"]
    if not isinstance(cuda_states, list):
        raise CheckpointCompatibilityError("checkpoint CUDA RNG state is malformed")
    if cuda_states and not torch.cuda.is_available():
        raise CheckpointCompatibilityError(
            "checkpoint contains CUDA RNG state but CUDA is unavailable"
        )
    if cuda_states and len(cuda_states) != torch.cuda.device_count():
        raise CheckpointCompatibilityError("checkpoint CUDA RNG device count changed")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if cuda_states:
        torch.cuda.set_rng_state_all(cuda_states)


def _training_case_ids(value: Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError("training_case_ids must be a sequence of strings")
    result = tuple(value)
    if not result or any(not isinstance(item, str) or not item.strip() for item in result):
        raise ValueError("training_case_ids must contain non-empty strings")
    return result


def save_training_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Adam,
    cursor: TrainingCursor,
    model_config: Any,
    training_config: Any,
    scientific_config: Any,
    normalization_contract: Any,
    coordinate_convention: str,
    training_case_ids: Sequence[str],
    history: Sequence[Mapping[str, Any]],
    is_final: bool,
    requires_earlier_gradient: bool,
) -> Path:
    """Atomically save all state needed for deterministic compatible resume."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be torch.nn.Module")
    if not isinstance(optimizer, torch.optim.Adam):
        raise TypeError("optimizer must be Adam")
    if not isinstance(cursor, TrainingCursor):
        raise TypeError("cursor must be TrainingCursor")
    if type(is_final) is not bool:
        raise TypeError("is_final must be bool")
    if type(requires_earlier_gradient) is not bool:
        raise TypeError("requires_earlier_gradient must be bool")
    if not isinstance(coordinate_convention, str) or not coordinate_convention:
        raise ValueError("coordinate_convention must be a non-empty string")
    cases = _training_case_ids(training_case_ids)
    canonical_configs = {
        "model": _canonical(model_config),
        "training": _canonical(training_config),
        "scientific": _canonical(scientific_config),
    }
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "cursor": asdict(cursor),
        "rng_state": capture_rng_state(),
        "configs": canonical_configs,
        "config_digests": {
            name: config_digest(value) for name, value in canonical_configs.items()
        },
        "normalization_contract": _canonical(normalization_contract),
        "coordinate_convention": coordinate_convention,
        "training_case_ids": list(cases),
        "history": [deepcopy(dict(item)) for item in history],
        "is_final": is_final,
        "requires_earlier_gradient": requires_earlier_gradient,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def _load_payload(path: Path, map_location: Any) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except (OSError, RuntimeError, EOFError) as exc:
        raise CheckpointCompatibilityError(f"could not load checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CheckpointCompatibilityError("checkpoint root must be a mapping")
    if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointCompatibilityError("checkpoint schema version mismatch")
    required = {
        "schema_version", "model_state_dict", "optimizer_state_dict", "cursor",
        "rng_state", "configs", "config_digests", "normalization_contract",
        "coordinate_convention", "training_case_ids", "history", "is_final",
        "requires_earlier_gradient",
    }
    if set(payload) != required:
        raise CheckpointCompatibilityError("checkpoint schema fields mismatch")
    for marker in ("is_final", "requires_earlier_gradient"):
        if type(payload[marker]) is not bool:
            raise CheckpointCompatibilityError(
                f"checkpoint {marker} must be bool"
            )
    return payload


def _validate_compatibility(
    payload: Mapping[str, Any],
    *,
    model_config: Any,
    training_config: Any,
    scientific_config: Any,
    normalization_contract: Any,
    coordinate_convention: str,
    training_case_ids: Sequence[str],
) -> None:
    expected_configs = {
        "model": model_config,
        "training": training_config,
        "scientific": scientific_config,
    }
    messages = {
        "model": "model configuration digest mismatch",
        "training": "training configuration digest mismatch",
        "scientific": "scientific configuration digest mismatch",
    }
    stored_digests = payload["config_digests"]
    if not isinstance(stored_digests, Mapping):
        raise CheckpointCompatibilityError("checkpoint config digests are malformed")
    stored_configs = payload["configs"]
    if not isinstance(stored_configs, Mapping) or set(stored_configs) != set(expected_configs):
        raise CheckpointCompatibilityError("checkpoint configs are malformed")
    if any(
        stored_digests.get(name) != config_digest(stored_configs[name])
        for name in expected_configs
    ):
        raise CheckpointCompatibilityError("checkpoint config digest integrity mismatch")
    for name, value in expected_configs.items():
        if stored_digests.get(name) != config_digest(value):
            raise CheckpointCompatibilityError(messages[name])
    if payload["normalization_contract"] != _canonical(normalization_contract):
        raise CheckpointCompatibilityError("normalization contract mismatch")
    if payload["coordinate_convention"] != coordinate_convention:
        raise CheckpointCompatibilityError("coordinate convention mismatch")
    if tuple(payload["training_case_ids"]) != _training_case_ids(training_case_ids):
        raise CheckpointCompatibilityError("training-case identity mismatch")


def load_training_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Adam,
    model_config: Any,
    training_config: Any,
    scientific_config: Any,
    normalization_contract: Any,
    coordinate_convention: str,
    training_case_ids: Sequence[str],
    restore_rng: bool = True,
    map_location: Any = "cpu",
) -> LoadedTrainingCheckpoint:
    """Validate compatibility, then restore model, Adam, cursor, and RNG."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be torch.nn.Module")
    if not isinstance(optimizer, torch.optim.Adam):
        raise TypeError("optimizer must be Adam")
    if type(restore_rng) is not bool:
        raise TypeError("restore_rng must be bool")
    checkpoint_path = Path(path)
    payload = _load_payload(checkpoint_path, map_location)
    _validate_compatibility(
        payload,
        model_config=model_config,
        training_config=training_config,
        scientific_config=scientific_config,
        normalization_contract=normalization_contract,
        coordinate_convention=coordinate_convention,
        training_case_ids=training_case_ids,
    )
    try:
        cursor = TrainingCursor(**payload["cursor"])
    except (TypeError, ValueError) as exc:
        raise CheckpointCompatibilityError(f"checkpoint cursor is malformed: {exc}") from exc
    model.load_state_dict(payload["model_state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if restore_rng:
        restore_rng_state(payload["rng_state"])
    return LoadedTrainingCheckpoint(
        path=checkpoint_path,
        cursor=cursor,
        history=tuple(deepcopy(payload["history"])),
        config_digests=MappingProxyType(dict(payload["config_digests"])),
        normalization_contract=deepcopy(payload["normalization_contract"]),
        coordinate_convention=str(payload["coordinate_convention"]),
        training_case_ids=tuple(payload["training_case_ids"]),
        is_final=payload["is_final"],
        requires_earlier_gradient=payload["requires_earlier_gradient"],
    )


def _level_value(level: Any, name: str) -> Any:
    return level[name] if isinstance(level, Mapping) else getattr(level, name)


def next_training_position(
    cursor: TrainingCursor, levels: Sequence[Any]
) -> TrainingPosition:
    """Resolve the next unfinished update, advancing completed factors once."""
    if not isinstance(cursor, TrainingCursor):
        raise TypeError("cursor must be TrainingCursor")
    if isinstance(levels, (str, bytes, bytearray)) or not isinstance(levels, Sequence):
        raise TypeError("levels must be a sequence")
    if not levels:
        raise ValueError("levels must not be empty")
    if cursor.factor_index >= len(levels):
        raise CheckpointCompatibilityError("checkpoint factor index is out of range")
    index = cursor.factor_index
    factor = _level_value(levels[index], "factor")
    updates = _level_value(levels[index], "updates")
    if type(factor) is not int or type(updates) is not int or factor <= 0 or updates <= 0:
        raise ValueError("level factor and updates must be positive integers")
    if cursor.factor != factor:
        raise CheckpointCompatibilityError("checkpoint factor cursor mismatch")
    if cursor.completed_updates > updates:
        raise CheckpointCompatibilityError("checkpoint update cursor exceeds factor")
    if cursor.completed_updates < updates:
        return TrainingPosition(index, factor, cursor.completed_updates, False)
    index += 1
    if index == len(levels):
        return TrainingPosition(index, None, 0, True)
    next_factor = _level_value(levels[index], "factor")
    next_updates = _level_value(levels[index], "updates")
    if (
        type(next_factor) is not int
        or type(next_updates) is not int
        or next_factor <= 0
        or next_updates <= 0
    ):
        raise ValueError("level factor and updates must be positive integers")
    return TrainingPosition(index, next_factor, 0, False)


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "CheckpointCompatibilityError",
    "LoadedTrainingCheckpoint",
    "TrainingCursor",
    "TrainingPosition",
    "capture_rng_state",
    "config_digest",
    "load_training_checkpoint",
    "next_training_position",
    "restore_rng_state",
    "save_training_checkpoint",
]
