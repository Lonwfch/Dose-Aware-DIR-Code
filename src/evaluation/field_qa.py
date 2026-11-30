"""Ingest Stage-2 final field-safety summaries for Task-6 reporting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.stage2.result_artifacts import (
    PHYSICAL_VECTOR_STATISTICS_DEFINITION,
    PHYSICAL_VECTOR_STATISTICS_UNITS,
)

__all__ = ["load_field_qa_summary"]

_FIELD_STATISTICS_SOURCE_FILES = frozenset(
    {"final_native_velocity.pt", "final_native_transform.pt"}
)
_FIELD_STATISTICS_KEYS = ("velocity_stats", "displacement_stats")
_STATISTIC_KEYS = frozenset({"mean", "p50", "p95", "p99", "max"})


def _is_authoritative_vector_stats(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and value.get("definition") == PHYSICAL_VECTOR_STATISTICS_DEFINITION
        and value.get("units") == PHYSICAL_VECTOR_STATISTICS_UNITS
        and _STATISTIC_KEYS.issubset(value)
    )


def _legacy_stats(value: Any) -> tuple[dict[str, Any], bool, str]:
    stats = dict(value) if isinstance(value, dict) else {}
    if _is_authoritative_vector_stats(stats):
        return stats, True, str(stats["definition"])
    return stats, False, "legacy_componentwise_abs_unlabelled"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_sidecar_sources(
    run_root: Path,
    payload: dict[str, Any],
) -> str | None:
    if payload.get("definition") != PHYSICAL_VECTOR_STATISTICS_DEFINITION:
        return "field-statistics sidecar has no authoritative definition"
    if payload.get("units") != PHYSICAL_VECTOR_STATISTICS_UNITS:
        return "field-statistics sidecar has no authoritative units"
    source_sha256 = payload.get("source_sha256")
    if not isinstance(source_sha256, dict) or not source_sha256:
        return "field-statistics sidecar has no source hashes"
    if set(source_sha256) != _FIELD_STATISTICS_SOURCE_FILES:
        return (
            "field-statistics sidecar must hash exactly the native velocity and "
            "transform artifacts"
        )
    for name, expected in source_sha256.items():
        if not isinstance(name, str) or not isinstance(expected, str):
            return "field-statistics sidecar source hashes are malformed"
        relative = Path(name)
        if relative.is_absolute() or relative.name != name:
            return f"field-statistics sidecar source path is unsafe: {name!r}"
        source_path = run_root / relative
        if not source_path.is_file():
            return f"field-statistics sidecar source artifact is missing: {name}"
        if _sha256_file(source_path) != expected:
            return f"field-statistics sidecar source hash mismatch: {name}"
    return None


def _load_statistics_sidecar(
    run_root: Path,
) -> tuple[dict[str, Any] | None, Path | None, str | None]:
    path = run_root / "evaluation" / "field_statistics.json"
    if not path.is_file():
        return None, None, None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, path, f"could not read field-statistics sidecar: {exc}"
    if not isinstance(payload, dict):
        return None, path, "field-statistics sidecar must contain a JSON object"
    if payload.get("status") != "completed":
        return None, path, "field-statistics sidecar is not completed"
    statistics = payload.get("statistics")
    if not isinstance(statistics, dict):
        return None, path, "field-statistics sidecar has no statistics object"
    if any(not isinstance(statistics.get(key), dict) for key in _FIELD_STATISTICS_KEYS):
        return None, path, "field-statistics sidecar must contain both statistic blocks"
    if not all(_is_authoritative_vector_stats(statistics[key]) for key in _FIELD_STATISTICS_KEYS):
        return None, path, "field-statistics sidecar statistic blocks are not authoritative"
    if payload.get("authoritative") is not True:
        return None, path, "field-statistics sidecar is not authoritative"
    source_failure = _validate_sidecar_sources(run_root, payload)
    if source_failure is not None:
        return None, path, source_failure
    return statistics, path, None


def load_field_qa_summary(run_dir: str | Path) -> dict[str, Any]:
    """Load ``final_evaluation_summary.json`` from a completed Stage-2 run directory."""
    root = Path(run_dir)
    path = root / "final_evaluation_summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"final_evaluation_summary.json not found under {run_dir}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("final_evaluation_summary.json must contain a JSON object")
    metrics = payload.get("coverage_metrics") or {}
    raw_displacement = payload.get("displacement_stats")
    raw_velocity = payload.get("velocity_stats") or {}
    if raw_displacement is None:
        displacement_stats = dict(raw_velocity) if isinstance(raw_velocity, dict) else {}
        displacement_authoritative = False
        displacement_definition = "legacy_velocity_reused_as_displacement_unlabelled"
    else:
        displacement_stats, displacement_authoritative, displacement_definition = _legacy_stats(raw_displacement)
    velocity_stats, velocity_authoritative, velocity_definition = _legacy_stats(raw_velocity)
    sidecar_statistics, sidecar_path, sidecar_failure = _load_statistics_sidecar(root)
    statistics_source = path
    if sidecar_statistics is not None:
        sidecar_displacement = sidecar_statistics["displacement_stats"]
        sidecar_velocity = sidecar_statistics["velocity_stats"]
        displacement_stats, displacement_authoritative, displacement_definition = _legacy_stats(
            sidecar_displacement
        )
        velocity_stats, velocity_authoritative, velocity_definition = _legacy_stats(
            sidecar_velocity
        )
        statistics_source = sidecar_path or path
    elif sidecar_path is not None:
        statistics_source = sidecar_path
    return {
        "status": payload.get("status"),
        "velocity_stats": velocity_stats,
        "velocity_stats_authoritative": velocity_authoritative,
        "velocity_stats_definition": velocity_definition,
        "displacement_stats": displacement_stats,
        "displacement_stats_authoritative": displacement_authoritative,
        "displacement_stats_definition": displacement_definition,
        "jacobian": payload.get("jacobian") or {},
        "coverage_valid_fraction": payload.get("coverage_valid_fraction", metrics.get("coverage_valid_fraction")),
        "support_fraction": payload.get("support_fraction", metrics.get("support_fraction")),
        "coverage_metrics": metrics,
        "source_path": str(path.as_posix()),
        "field_statistics_source": str(statistics_source.as_posix()),
        "field_statistics_failure": sidecar_failure,
        "raw": payload,
    }
