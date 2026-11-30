"""Backfill Task-6 Slice-1 evaluation onto completed Stage-2 run directories."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import torch

from src.config.defaults import load_evaluation_defaults
from src.config.learned_svf import default_learned_svf_cohort_path, load_learned_svf_cohort
from src.evaluation.run_evaluation import evaluate_completed_run
from src.evaluation.reporting import write_comparison_rollup
from src.intake.case_source import ResolvedCaseSource
from src.stage1.artifact_loader import load_stage1_artifacts
from src.stage1.dose import DoseSelectionSpec
from src.stage1.geometry import SpatialGeometry
from src.stage2.result_artifacts import (
    COORDINATE_CONVENTION,
    PHYSICAL_VECTOR_STATISTICS_DEFINITION,
    PHYSICAL_VECTOR_STATISTICS_UNITS,
    TRANSFORM_COMPOSITION,
    _field_stats,
)
from src.stage2.transform import identity_pull_grid

__all__ = [
    "GATEE_ORGANS",
    "backfill_completed_run",
    "backfill_field_statistics",
    "backfill_gatee_comparison",
    "load_completed_run_result",
]

GATEE_ORGANS = tuple(load_evaluation_defaults()["organs"])
SUPPORTED_BACKENDS = frozenset({"direct_svf", "learned_svf"})
FIELD_STATISTICS_FILENAME = "field_statistics.json"
_NATIVE_VELOCITY_CONTENTS = "native-grid residual SVF velocity_xyz_mm"
_NATIVE_TRANSFORM_CONTENTS = "native-grid absolute physical-LPS pull transform and validity"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_tensor_artifact(path: Path, key: str) -> tuple[dict[str, Any], torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} missing under {path.parent}")
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path.name} must contain a mapping")
    if key not in payload:
        raise ValueError(f"{path.name} does not contain {key}")
    value = torch.as_tensor(payload[key])
    if value.is_complex() or not value.is_floating_point():
        raise TypeError(f"{key} in {path.name} must be real floating point")
    return dict(payload), value


def _geometry_from_payload(payload: Mapping[str, Any], *, label: str) -> SpatialGeometry:
    geometry = payload.get("geometry")
    if not isinstance(geometry, Mapping):
        raise ValueError(f"{label} does not contain a geometry payload")
    try:
        return SpatialGeometry(
            tuple(geometry["shape_zyx"]),
            tuple(geometry["spacing_xyz_mm"]),
            tuple(geometry["origin_xyz_mm"]),
            np.asarray(geometry["direction_xyz"], dtype=np.float64),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} geometry is invalid") from exc


def _same_geometry(first: SpatialGeometry, second: SpatialGeometry) -> bool:
    return (
        first.shape_zyx == second.shape_zyx
        and np.array_equal(first.spacing_xyz_mm, second.spacing_xyz_mm)
        and np.array_equal(first.origin_xyz_mm, second.origin_xyz_mm)
        and np.array_equal(first.direction_xyz, second.direction_xyz)
    )


def _geometry_from_artifacts(
    velocity_payload: Mapping[str, Any],
    transform_payload: Mapping[str, Any],
) -> SpatialGeometry:
    velocity_geometry = _geometry_from_payload(velocity_payload, label="velocity artifact")
    transform_geometry = _geometry_from_payload(transform_payload, label="transform artifact")
    if not _same_geometry(velocity_geometry, transform_geometry):
        raise ValueError("native velocity and transform geometries differ")
    return velocity_geometry


def _load_optional_summary(root: Path) -> dict[str, Any] | None:
    path = root / "final_evaluation_summary.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("final_evaluation_summary.json must contain a JSON object")
    return payload


def _validate_recorded_artifact_hashes(
    summary: Mapping[str, Any] | None,
    *,
    velocity_path: Path,
    transform_path: Path,
    velocity_sha256: str,
    transform_sha256: str,
) -> None:
    if summary is None:
        return
    for key, path, actual in (
        ("final_native_velocity_artifact", velocity_path, velocity_sha256),
        ("final_native_transform_artifact", transform_path, transform_sha256),
    ):
        artifact = summary.get(key)
        if artifact is None:
            continue
        if not isinstance(artifact, Mapping):
            raise ValueError(f"{key} metadata is invalid")
        if artifact.get("path") != path.name:
            raise ValueError(f"{key} path does not match the native artifact")
        if artifact.get("sha256") != actual:
            raise ValueError(f"{key} hash does not match the native artifact")


def _validate_physical_metadata(
    velocity_payload: Mapping[str, Any],
    transform_payload: Mapping[str, Any],
    summary: Mapping[str, Any] | None,
) -> dict[str, str]:
    velocity_artifact = summary.get("final_native_velocity_artifact") if summary else None
    transform_artifact = summary.get("final_native_transform_artifact") if summary else None
    if velocity_artifact is not None and not isinstance(velocity_artifact, Mapping):
        raise ValueError("final native velocity metadata is invalid")
    if transform_artifact is not None and not isinstance(transform_artifact, Mapping):
        raise ValueError("final native transform metadata is invalid")
    if isinstance(velocity_artifact, Mapping) and velocity_artifact.get("contents") != _NATIVE_VELOCITY_CONTENTS:
        raise ValueError("final native velocity metadata has an unexpected contents marker")
    if isinstance(transform_artifact, Mapping) and transform_artifact.get("contents") != _NATIVE_TRANSFORM_CONTENTS:
        raise ValueError("final native transform metadata has an unexpected contents marker")

    velocity_units = velocity_payload.get("velocity_units")
    if velocity_units is None and isinstance(velocity_artifact, Mapping):
        velocity_units = velocity_artifact.get("velocity_units")
    if velocity_units != "physical_mm":
        raise ValueError("native velocity artifact must declare velocity_units=physical_mm")

    coordinate_convention = transform_payload.get("coordinate_convention")
    if coordinate_convention is None and isinstance(transform_artifact, Mapping):
        coordinate_convention = transform_artifact.get("coordinate_convention")
    if coordinate_convention != COORDINATE_CONVENTION:
        raise ValueError(
            "native transform artifact must declare the physical-LPS pull coordinate convention"
        )

    transform_composition = transform_payload.get("transform_composition")
    composition_source = "native_transform_payload"
    if transform_composition is None and isinstance(transform_artifact, Mapping):
        transform_composition = transform_artifact.get("transform_composition")
        composition_source = "final_summary_artifact"
    if transform_composition is None:
        legacy_contents = (
            transform_artifact.get("contents")
            if isinstance(transform_artifact, Mapping)
            else None
        )
        if legacy_contents != _NATIVE_TRANSFORM_CONTENTS:
            raise ValueError(
                "native transform artifact is missing transform_composition and its "
                "legacy physical-LPS contents marker"
            )
        transform_composition = TRANSFORM_COMPOSITION
        composition_source = "legacy_contents_contract"
    if transform_composition != TRANSFORM_COMPOSITION:
        raise ValueError("native transform artifact has an unexpected transform_composition")
    return {
        "velocity_units": str(velocity_units),
        "coordinate_convention": str(coordinate_convention),
        "transform_composition": str(transform_composition),
        "composition_source": composition_source,
    }


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _write_unavailable_field_statistics(
    root: Path,
    *,
    velocity_path: Path,
    transform_path: Path,
    reason: str,
) -> dict[str, Any]:
    source_artifacts: dict[str, Any] = {}
    for path in (velocity_path, transform_path):
        source_artifacts[path.stem.removeprefix("final_native_")] = {
            "path": path.name,
            "available": path.is_file(),
        }
        if path.is_file():
            source_artifacts[path.stem.removeprefix("final_native_")]["sha256"] = _sha256_file(path)
    artifact = {
        "schema_version": 1,
        "status": "unavailable",
        "authoritative": False,
        "definition": "unavailable",
        "units": None,
        "reason": reason,
        "source_artifacts": source_artifacts,
    }
    output_path = root / "evaluation" / FIELD_STATISTICS_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output_path, artifact)
    return {
        "status": "unavailable",
        "authoritative": False,
        "path": str(output_path.as_posix()),
        "reason": reason,
    }


def backfill_field_statistics(run_dir: str | Path) -> dict[str, Any]:
    """Write corrected physical vector statistics without changing core artifacts."""
    root = Path(run_dir)
    velocity_path = root / "final_native_velocity.pt"
    transform_path = root / "final_native_transform.pt"
    try:
        velocity_payload, velocity = _load_tensor_artifact(
            velocity_path, "velocity_xyz_mm"
        )
        transform_payload, phi = _load_tensor_artifact(transform_path, "phi_xyz_mm")
        summary = _load_optional_summary(root)
        velocity_sha256 = _sha256_file(velocity_path)
        transform_sha256 = _sha256_file(transform_path)
        _validate_recorded_artifact_hashes(
            summary,
            velocity_path=velocity_path,
            transform_path=transform_path,
            velocity_sha256=velocity_sha256,
            transform_sha256=transform_sha256,
        )
        metadata = _validate_physical_metadata(velocity_payload, transform_payload, summary)
        geometry = _geometry_from_artifacts(velocity_payload, transform_payload)
        if velocity.ndim != 5 or velocity.shape[1] != 3:
            raise ValueError("velocity_xyz_mm must have shape N,3,Z,Y,X")
        if tuple(velocity.shape[2:]) != geometry.shape_zyx:
            raise ValueError("velocity_xyz_mm does not match its native geometry")
        if phi.ndim != 5 or phi.shape[-1] != 3:
            raise ValueError("phi_xyz_mm must have shape N,Z,Y,X,3")
        if tuple(phi.shape[1:4]) != geometry.shape_zyx:
            raise ValueError("phi_xyz_mm does not match its native geometry")
        if phi.shape[0] != velocity.shape[0]:
            raise ValueError("velocity and transform batch sizes differ")
        identity = identity_pull_grid(
            geometry, batch_size=phi.shape[0], dtype=phi.dtype, device=phi.device
        )
        statistics = {
            "velocity_stats": _field_stats(velocity, vector_axis=1),
            "displacement_stats": _field_stats(phi - identity, vector_axis=-1),
        }
    except Exception as exc:
        return _write_unavailable_field_statistics(
            root,
            velocity_path=velocity_path,
            transform_path=transform_path,
            reason=f"corrected field statistics unavailable: {exc}",
        )
    artifact = {
        "schema_version": 1,
        "status": "completed",
        "authoritative": True,
        "definition": PHYSICAL_VECTOR_STATISTICS_DEFINITION,
        "units": PHYSICAL_VECTOR_STATISTICS_UNITS,
        **metadata,
        "statistics": statistics,
        "source_artifacts": {
            "velocity": {
                "path": velocity_path.name,
                "sha256": velocity_sha256,
            },
            "transform": {
                "path": transform_path.name,
                "sha256": transform_sha256,
            },
        },
        "source_sha256": {
            velocity_path.name: velocity_sha256,
            transform_path.name: transform_sha256,
        },
    }
    for key in ("case_id", "experiment_id", "mode", "run_id"):
        value = velocity_payload.get(key) or transform_payload.get(key)
        if value is not None:
            artifact[key] = value
    output_path = root / "evaluation" / FIELD_STATISTICS_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output_path, artifact)
    return {
        "status": "completed",
        "authoritative": True,
        "path": str(output_path.as_posix()),
        "statistics": statistics,
    }


def _validated_backend(value: str) -> str:
    if not isinstance(value, str) or value not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"backend must be one of {sorted(SUPPORTED_BACKENDS)}, got {value!r}"
        )
    return value


def load_completed_run_result(run_dir: str | Path) -> Any:
    """Load durable native transform artifacts into a Stage2-like result object."""
    root = Path(run_dir)
    summary_path = root / "run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"run_summary.json missing under {root}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "completed":
        raise ValueError(f"run status is {summary.get('status')!r}, expected completed")
    transform_path = root / "final_native_transform.pt"
    if not transform_path.is_file():
        raise FileNotFoundError(f"final_native_transform.pt missing under {root}")
    payload = torch.load(transform_path, map_location="cpu")
    return SimpleNamespace(
        status="completed",
        mode=str(payload.get("mode") or summary.get("mode") or "unknown"),
        final_delta_phi=payload["phi_xyz_mm"],
        final_transform_validity=payload.get("transform_validity"),
        provenance={
            "case_id": payload.get("case_id"),
            "run_id": payload.get("run_id"),
            "final_native_transform_artifact": {"path": transform_path.name},
        },
        failure_reason=None,
    )


def _stage1_manifest_from_run(run_dir: Path) -> Path:
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"run_manifest.json missing under {run_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stage1 = ((manifest.get("stage1_artifact_manifest") or {}).get("path"))
    if not stage1:
        raise ValueError("run_manifest.json does not record stage1_artifact_manifest.path")
    path = Path(stage1)
    if not path.is_file():
        raise FileNotFoundError(f"Stage-1 manifest not found: {path}")
    return path


def _load_inputs(run_dir: Path) -> Any:
    stage1_manifest = _stage1_manifest_from_run(run_dir)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    case_id = str(manifest.get("case_id") or "unknown")
    subject_id = str(manifest.get("subject_id") or case_id)
    source = ResolvedCaseSource(
        case_id,
        subject_id,
        "stage1_artifacts",
        stage1_manifest,
        stage1_manifest.parent,
        {"stage1_manifest": stage1_manifest},
        manifest_resolution_source="evaluation_backfill",
    )
    return load_stage1_artifacts(source, DoseSelectionSpec("single", ("plan_1",)))


def backfill_completed_run(
    run_dir: str | Path,
    *,
    organs: Sequence[str] | None = None,
    evaluation_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate one completed Stage-2 run directory in place."""
    root = Path(run_dir)
    if evaluation_config_path is not None:
        configured = load_evaluation_defaults(config_path=evaluation_config_path)
        selected = tuple(configured["organs"])
        if organs is not None:
            raise ValueError("explicit evaluation YAML cannot be combined with other organs")
    else:
        selected = tuple(organs) if organs is not None else GATEE_ORGANS
    inputs = _load_inputs(root)
    result = load_completed_run_result(root)
    backfill_field_statistics(root)
    kwargs = {} if evaluation_config_path is None else {
        "evaluation_config_path": evaluation_config_path
    }
    return evaluate_completed_run(inputs=inputs, result=result, output_dir=root, organs=selected if evaluation_config_path is None else None, **kwargs)


def backfill_gatee_comparison(
    *,
    results_root: str | Path,
    case_id: str | None = None,
    runs: Sequence[tuple[str, str]],
    comparison_id: str = "gatee_reduced_20260816",
    organs: Sequence[str] | None = None,
    backend: str = "direct_svf",
) -> dict[str, Any]:
    """Backfill listed formal runs and write a comparison rollup."""
    backend = _validated_backend(backend)
    if case_id is None:
        case_id = load_learned_svf_cohort(
            default_learned_svf_cohort_path()
        ).case_id
    root = Path(results_root) / case_id / "stage2" / backend
    completed: list[dict[str, Any]] = []
    for mode, run_id in runs:
        run_dir = root / mode / run_id
        report = backfill_completed_run(run_dir, organs=organs)
        completed.append(
            {
                "mode": mode,
                "run_id": run_id,
                "evaluation_dir": str((run_dir / "evaluation").as_posix()),
                "status": "completed",
                "organs": list(report.get("organs", [])),
            }
        )
    rollup_dir = root / "comparison" / comparison_id
    return write_comparison_rollup(output_dir=rollup_dir, case_id=case_id, runs=completed)
