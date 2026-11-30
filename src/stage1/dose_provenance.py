"""Manifest-level provenance for explicit Course-1 dose selection."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from datetime import datetime
import json
import math
from numbers import Integral, Real
import re
from typing import Any

from .dose import DoseSelectionError, DoseSelectionSpec
from .geometry import GeometryError, SpatialGeometry


class DoseSelectionProvenanceError(ValueError):
    """Raised when a Stage-1 dose-selection attestation is not fail-closed."""


_SHA256 = re.compile(r"[0-9a-f]{64}")
_PROVENANCE_KEYS = frozenset(
    {
        "schema_version",
        "aggregation",
        "dose_ids",
        "source_manifest_hash",
        "c1_identity",
        "investigator_attestation",
        "checks",
        "components",
    }
)
_CANONICALIZED_PROVENANCE_KEYS = _PROVENANCE_KEYS | {"canonicalization"}
_C1_IDENTITY_KEYS = frozenset(
    {"course_id", "patient_id", "study_instance_uid", "frame_of_reference_uid"}
)
_ATTESTATION_KEYS = frozenset(
    {"attested_by", "attested_utc", "intended_course", "basis"}
)
_CHECK_KEYS = frozenset(
    {"same_patient", "same_study", "course1", "same_course", "nonduplicate", "compatible_grid"}
)
_COMPONENT_KEYS = frozenset(
    {
        "dose_id",
        "source_sha256",
        "dose_identity",
        "dose_provenance",
        "investigator_attestation",
        "artifact_sha256",
    }
)
_DOSE_IDENTITY_KEYS = frozenset(
    {
        "patient_id",
        "study_instance_uid",
        "series_instance_uid",
        "sop_instance_uid",
        "frame_of_reference_uid",
        "dose_units",
        "dose_type",
        "dose_summation_type",
        "referenced_rtplan_uids",
        "grid",
    }
)
_GRID_KEYS = frozenset(
    {
        "shape_zyx",
        "image_position_patient_xyz_mm",
        "image_orientation_patient",
        "pixel_spacing_yx_mm",
        "frame_positions_mm",
    }
)
_CANONICAL_GRID_KEYS = frozenset(
    {"shape_zyx", "spacing_xyz_mm", "origin_xyz_mm", "direction_xyz", "coordinate_system"}
)
_CANONICALIZATION_KEYS = frozenset(
    {"method", "target_grid", "support_rule", "physical_overlap", "components"}
)
_CANONICAL_COMPONENT_KEYS = frozenset(
    {"dose_id", "canonical_grid", "physical_overlap", "finite_nonnegative"}
)
_DOSE_PROVENANCE_KEYS = frozenset(
    {
        "course_id",
        "relationship",
        "evidence",
        "grid_compatible",
        "duplicate_check",
        "alternative_check",
    }
)
_ARTIFACT_FIELDS = ("D1", "D_RS", "C_D_RS")


def _fail(message: str) -> DoseSelectionProvenanceError:
    return DoseSelectionProvenanceError(message)


def _strict_keys(value: Mapping[str, Any], expected: frozenset[str], label: str) -> None:
    unknown = set(value).difference(expected)
    missing = expected.difference(value)
    if unknown:
        raise _fail(f"{label} has unknown fields: {sorted(unknown)}")
    if missing:
        raise _fail(f"{label} is missing fields: {sorted(missing)}")


def _nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"{label} must be a non-empty string")
    return value


def _digest(value: Any, label: str) -> str:
    result = _nonempty_string(value, label)
    if _SHA256.fullmatch(result) is None:
        raise _fail(f"{label} must be a lowercase SHA-256 digest")
    return result


def _sequence(value: Any, label: str, *, nonempty: bool = True) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise _fail(f"{label} must be an ordered list")
    result = tuple(value)
    if nonempty and not result:
        raise _fail(f"{label} must be non-empty")
    return result


def _canonical_json(value: Any, label: str) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise _fail(f"{label} must contain finite JSON-compatible values") from exc


def _identity(value: Any, label: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise _fail(f"{label} must be a mapping")
    _strict_keys(value, _C1_IDENTITY_KEYS, label)
    result = {key: _nonempty_string(value[key], f"{label}.{key}") for key in _C1_IDENTITY_KEYS}
    if result["course_id"] != "C1":
        raise _fail(f"{label}.course_id must be C1")
    return result


def _attestation(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(f"{label} must be a mapping")
    _strict_keys(value, _ATTESTATION_KEYS, label)
    result = dict(value)
    _nonempty_string(result["attested_by"], f"{label}.attested_by")
    timestamp = _nonempty_string(result["attested_utc"], f"{label}.attested_utc")
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise _fail(f"{label}.attested_utc must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise _fail(f"{label}.attested_utc must include a timezone")
    if result["intended_course"] != "C1":
        raise _fail(f"{label}.intended_course must be C1")
    _nonempty_string(result["basis"], f"{label}.basis")
    return result


def _checks(value: Any, *, canonicalized: bool) -> dict[str, bool]:
    if not isinstance(value, Mapping):
        raise _fail("dose-selection checks must be a mapping")
    _strict_keys(value, _CHECK_KEYS, "dose-selection checks")
    if any(type(value[key]) is not bool for key in _CHECK_KEYS):
        raise _fail("dose-selection checks must contain literal booleans")
    required_true = (
        ("same_patient", "course1", "same_course", "nonduplicate")
        if canonicalized
        else tuple(_CHECK_KEYS)
    )
    if any(value[key] is not True for key in required_true):
        raise _fail("dose-selection checks must all be literal true for the selected provenance mode")
    return {key: bool(value[key]) for key in _CHECK_KEYS}


def _grid(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(f"{label} must be a mapping")
    _strict_keys(value, _GRID_KEYS, label)
    result = deepcopy(dict(value))
    _canonical_json(result, label)
    return result


def _canonical_grid(value: Any, label: str) -> dict[str, Any]:
    """Normalize one selected C1 CT grid using the repository geometry contract."""
    if isinstance(value, SpatialGeometry):
        result = {
            "shape_zyx": list(value.shape_zyx),
            "spacing_xyz_mm": list(value.spacing_xyz_mm),
            "origin_xyz_mm": list(value.origin_xyz_mm),
            "direction_xyz": value.direction_xyz.tolist(),
            "coordinate_system": value.coordinate_system,
        }
    else:
        if not isinstance(value, Mapping):
            raise _fail(f"{label} must be a mapping")
        _strict_keys(value, _CANONICAL_GRID_KEYS, label)
        result = deepcopy(dict(value))
    shape = result["shape_zyx"]
    if isinstance(shape, (str, bytes)) or not isinstance(shape, (list, tuple)) or len(shape) != 3:
        raise _fail(f"{label}.shape_zyx must contain exactly three positive integers")
    if any(isinstance(item, bool) or not isinstance(item, Integral) or item <= 0 for item in shape):
        raise _fail(f"{label}.shape_zyx must contain exactly three positive integers")
    result["shape_zyx"] = [int(item) for item in shape]
    for field in ("spacing_xyz_mm", "origin_xyz_mm"):
        values = result[field]
        if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)) or len(values) != 3:
            raise _fail(f"{label}.{field} must contain exactly three finite numeric values")
        if any(isinstance(item, bool) or not isinstance(item, Real) or not math.isfinite(float(item)) for item in values):
            raise _fail(f"{label}.{field} must contain exactly three finite numeric values")
        if field == "spacing_xyz_mm" and any(float(item) <= 0 for item in values):
            raise _fail(f"{label}.spacing_xyz_mm must be finite and positive")
        result[field] = [float(item) for item in values]
    direction = result["direction_xyz"]
    if (
        isinstance(direction, (str, bytes))
        or not isinstance(direction, (list, tuple))
        or len(direction) != 3
        or any(
            isinstance(row, (str, bytes))
            or not isinstance(row, (list, tuple))
            or len(row) != 3
            or any(isinstance(item, bool) or not isinstance(item, Real) or not math.isfinite(float(item)) for item in row)
            for row in direction
        )
    ):
        raise _fail(f"{label}.direction_xyz must be a finite 3x3 matrix")
    direction = [[float(item) for item in row] for row in direction]
    for column_a in range(3):
        for column_b in range(3):
            dot = sum(direction[row][column_a] * direction[row][column_b] for row in range(3))
            expected = 1.0 if column_a == column_b else 0.0
            if abs(dot - expected) > 1e-6:
                raise _fail(f"{label}.direction_xyz must be orthonormal")
    determinant = (
        direction[0][0] * (direction[1][1] * direction[2][2] - direction[1][2] * direction[2][1])
        - direction[0][1] * (direction[1][0] * direction[2][2] - direction[1][2] * direction[2][0])
        + direction[0][2] * (direction[1][0] * direction[2][1] - direction[1][1] * direction[2][0])
    )
    if abs(abs(determinant) - 1.0) > 1e-6:
        raise _fail(f"{label}.direction_xyz must represent a valid orientation")
    result["direction_xyz"] = direction
    if result["coordinate_system"] != "LPS":
        raise _fail(f"{label}.coordinate_system must be canonical LPS")
    _canonical_json(result, label)
    return result


def _raw_grid_matches_canonical_target(raw_grid: Mapping[str, Any], target_grid: Mapping[str, Any]) -> bool:
    """Check whether one DICOM-native grid already equals the selected CT grid."""
    if raw_grid["shape_zyx"] != target_grid["shape_zyx"]:
        return False
    if any(
        not math.isclose(float(raw_grid["pixel_spacing_yx_mm"][index]), float(target_grid["spacing_xyz_mm"][1 - index]), abs_tol=1e-6, rel_tol=0.0)
        for index in range(2)
    ):
        return False
    direction = target_grid["direction_xyz"]
    expected_iop = [direction[row][column] for column in (0, 1) for row in range(3)]
    if any(
        not math.isclose(float(raw_grid["image_orientation_patient"][index]), float(expected_iop[index]), abs_tol=1e-6, rel_tol=0.0)
        for index in range(6)
    ):
        return False
    if any(
        not math.isclose(float(raw_grid["image_position_patient_xyz_mm"][index]), float(target_grid["origin_xyz_mm"][index]), abs_tol=1e-6, rel_tol=0.0)
        for index in range(3)
    ):
        return False
    frame_positions = raw_grid["frame_positions_mm"]
    spacing_z = float(target_grid["spacing_xyz_mm"][2])
    if len(frame_positions) != target_grid["shape_zyx"][0]:
        return False
    if math.isclose(float(frame_positions[0]), 0.0, abs_tol=1e-6, rel_tol=0.0):
        expected_frames = [index * spacing_z for index in range(len(frame_positions))]
    elif all(
        math.isclose(float(direction[row][column]), float(1.0 if row == column else 0.0), abs_tol=1e-6, rel_tol=0.0)
        for row in range(3)
        for column in range(3)
    ) and math.isclose(float(frame_positions[0]), float(target_grid["origin_xyz_mm"][2]), abs_tol=1e-6, rel_tol=0.0):
        expected_frames = [float(target_grid["origin_xyz_mm"][2]) + index * spacing_z for index in range(len(frame_positions))]
    else:
        return False
    return all(
        math.isclose(float(actual), float(expected), abs_tol=1e-6, rel_tol=0.0)
        for actual, expected in zip(frame_positions, expected_frames)
    )


def _canonicalization(
    value: Any,
    label: str,
    dose_ids: tuple[str, ...],
    *,
    canonical_target_geometry: Any,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(f"{label} must be a mapping")
    _strict_keys(value, _CANONICALIZATION_KEYS, label)
    if value["method"] != "physical_linear_to_selected_c1_ct":
        raise _fail(f"{label}.method must be physical_linear_to_selected_c1_ct")
    if value["support_rule"] != "zero_outside_native_support":
        raise _fail(f"{label}.support_rule must be zero_outside_native_support")
    if value["physical_overlap"] is not True:
        raise _fail(f"{label}.physical_overlap must be literal true")
    target_grid = _canonical_grid(value["target_grid"], f"{label}.target_grid")
    if canonical_target_geometry is None:
        raise _fail(
            "canonicalized dose-selection provenance requires the selected C1 CT target geometry"
        )
    expected_target = _canonical_grid(canonical_target_geometry, "selected C1 CT target geometry")
    if target_grid != expected_target:
        raise _fail(
            f"{label}.target_grid does not match the selected C1 CT target geometry"
        )
    raw_components = _sequence(value["components"], f"{label}.components")
    if len(raw_components) != len(dose_ids):
        raise _fail(f"{label}.components must match dose_ids exactly")
    components: list[dict[str, Any]] = []
    for index, (dose_id, raw_component) in enumerate(zip(dose_ids, raw_components)):
        component_label = f"{label}.components[{index}]"
        if not isinstance(raw_component, Mapping):
            raise _fail(f"{component_label} must be a mapping")
        _strict_keys(raw_component, _CANONICAL_COMPONENT_KEYS, component_label)
        if raw_component["dose_id"] != dose_id:
            raise _fail(f"{component_label}.dose_id does not preserve the authorized order")
        if raw_component["physical_overlap"] is not True:
            raise _fail(f"{component_label}.physical_overlap must be literal true")
        if raw_component["finite_nonnegative"] is not True:
            raise _fail(f"{component_label}.finite_nonnegative must be literal true")
        component_grid = _canonical_grid(
            raw_component["canonical_grid"], f"{component_label}.canonical_grid"
        )
        if component_grid != target_grid:
            raise _fail(
                f"{component_label}.canonical_grid is incompatible with the selected C1 target grid"
            )
        components.append(
            {
                "dose_id": dose_id,
                "canonical_grid": component_grid,
                "physical_overlap": True,
                "finite_nonnegative": True,
            }
        )
    return {
        "method": "physical_linear_to_selected_c1_ct",
        "target_grid": target_grid,
        "support_rule": "zero_outside_native_support",
        "physical_overlap": True,
        "components": components,
    }


def _dose_identity(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(f"{label} must be a mapping")
    _strict_keys(value, _DOSE_IDENTITY_KEYS, label)
    result = deepcopy(dict(value))
    for key in _DOSE_IDENTITY_KEYS - {"referenced_rtplan_uids", "grid"}:
        _nonempty_string(result[key], f"{label}.{key}")
    plans = _sequence(result["referenced_rtplan_uids"], f"{label}.referenced_rtplan_uids", nonempty=False)
    if any(not isinstance(plan, str) or not plan.strip() for plan in plans):
        raise _fail(f"{label}.referenced_rtplan_uids must contain strings")
    if len(set(plans)) != len(plans):
        raise _fail(f"{label}.referenced_rtplan_uids must not contain duplicates")
    result["referenced_rtplan_uids"] = list(plans)
    result["grid"] = _grid(result["grid"], f"{label}.grid")
    return result


def _dose_provenance(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(f"{label} must be a mapping")
    _strict_keys(value, _DOSE_PROVENANCE_KEYS, label)
    result = deepcopy(dict(value))
    if result["course_id"] != "C1" or result["relationship"] not in {
        "same_course_components",
        "single_course_dose",
    }:
        raise _fail(f"{label} must identify an approved same-course C1 dose relationship")
    _nonempty_string(result["evidence"], f"{label}.evidence")
    for key in ("grid_compatible", "duplicate_check", "alternative_check"):
        if result[key] is not True:
            raise _fail(f"{label}.{key} must be literal true")
    return result


def _artifact_sha256(value: Any, label: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise _fail(f"{label} must be a mapping")
    _strict_keys(value, frozenset(_ARTIFACT_FIELDS), label)
    return {field: _digest(value[field], f"{label}.{field}") for field in _ARTIFACT_FIELDS}


def _reference_sha256(reference: Any, label: str) -> str:
    if isinstance(reference, Mapping):
        value = reference.get("sha256")
    else:
        value = getattr(reference, "sha256", None)
    return _digest(value, f"{label}.sha256")


def _reference_for_field(references: Any, field: str, label: str) -> Any:
    if isinstance(references, Mapping):
        try:
            return references[field]
        except KeyError as exc:
            raise _fail(f"{label} is missing {field}") from exc
    reference = getattr(references, field, None)
    if reference is None:
        raise _fail(f"{label} is missing {field}")
    return reference


def bind_artifact_hashes(
    value: Mapping[str, Any], artifact_references: Mapping[str, Any]
) -> dict[str, Any]:
    """Attach the generated Stage-1 `.npy` hashes to source selection evidence."""
    if not isinstance(value, Mapping):
        raise _fail("dose-selection provenance must be a mapping")
    result = deepcopy(dict(value))
    components = result.get("components")
    if not isinstance(components, list):
        raise _fail("dose-selection components must be a list")
    for component in components:
        if not isinstance(component, Mapping):
            raise _fail("dose-selection component must be a mapping")
        # The source-side record may carry an explicit null placeholder before
        # Task 1C4 has generated its canonical arrays.  Bind that placeholder
        # to the generated artifacts; any non-null supplied digest remains
        # subject to exact validation below.
        if "artifact_sha256" not in component or component["artifact_sha256"] is None:
            dose_id = component.get("dose_id")
            refs = artifact_references.get(dose_id) if isinstance(dose_id, str) else None
            if refs is None:
                raise _fail(f"no artifact references for dose-selection component {dose_id!r}")
            component["artifact_sha256"] = {
                field: _reference_sha256(
                    _reference_for_field(refs, field, f"doses.{dose_id}"),
                    f"doses.{dose_id}.{field}",
                )
                for field in _ARTIFACT_FIELDS
            }
    return result


def validate_dose_selection_provenance(
    value: Any,
    *,
    manifest_dose_ids: Iterable[str],
    artifact_references: Mapping[str, Any] | None = None,
    canonical_target_geometry: Any | None = None,
) -> Mapping[str, Any]:
    """Validate one immutable source-attested dose selection record.

    The record preserves the selected dose identity and source attestation
    fields.  It is strict so that a Stage-1 bundle cannot turn an arbitrary
    multi-dose collection into a summed dose merely because a caller requested
    ``aggregation='sum'``.
    """
    if not isinstance(value, Mapping):
        raise _fail("dose-selection provenance must be a mapping")
    schema_version = value.get("schema_version")
    if type(schema_version) is not int or schema_version not in {1, 2}:
        raise _fail("dose-selection provenance schema_version must be 1 or 2")
    canonicalized = schema_version == 2
    _strict_keys(
        value,
        _CANONICALIZED_PROVENANCE_KEYS if canonicalized else _PROVENANCE_KEYS,
        "dose-selection provenance",
    )
    aggregation = value["aggregation"]
    if aggregation not in {"single", "sum"}:
        raise _fail("dose-selection provenance aggregation must be single or sum")
    try:
        selection = DoseSelectionSpec(aggregation, tuple(_sequence(value["dose_ids"], "dose-selection dose_ids")))
    except (DoseSelectionError, TypeError, ValueError) as exc:
        raise _fail(f"dose-selection provenance has an invalid dose selection: {exc}") from exc
    available = tuple(manifest_dose_ids)
    if any(dose_id not in available for dose_id in selection.dose_ids):
        raise _fail("dose-selection provenance names a dose absent from the Stage-1 manifest")
    source_manifest_hash = _digest(value["source_manifest_hash"], "dose-selection source_manifest_hash")
    c1_identity = _identity(value["c1_identity"], "dose-selection c1_identity")
    investigator_attestation = _attestation(
        value["investigator_attestation"], "dose-selection investigator_attestation"
    )
    checks = _checks(value["checks"], canonicalized=canonicalized)
    canonicalization = None
    if canonicalized:
        canonicalization = _canonicalization(
            value["canonicalization"],
            "dose-selection canonicalization",
            selection.dose_ids,
            canonical_target_geometry=canonical_target_geometry,
        )
    components = _sequence(value["components"], "dose-selection components")
    if len(components) != len(selection.dose_ids):
        raise _fail("dose-selection components must match dose_ids exactly")

    source_hashes: list[str] = []
    sop_uids: list[str] = []
    study_uids: list[str] = []
    compatibility_values: list[str] = []
    normalized_components: list[dict[str, Any]] = []
    for index, (dose_id, raw_component) in enumerate(zip(selection.dose_ids, components)):
        label = f"dose-selection components[{index}]"
        if not isinstance(raw_component, Mapping):
            raise _fail(f"{label} must be a mapping")
        _strict_keys(raw_component, _COMPONENT_KEYS, label)
        if raw_component["dose_id"] != dose_id:
            raise _fail(f"{label}.dose_id does not preserve the authorized order")
        component = deepcopy(dict(raw_component))
        source_hashes.append(_digest(component["source_sha256"], f"{label}.source_sha256"))
        dose_identity = _dose_identity(component["dose_identity"], f"{label}.dose_identity")
        if dose_identity["patient_id"] != c1_identity["patient_id"]:
            raise _fail(f"{label}.dose_identity is not bound to the expected C1 patient/study/frame")
        if not canonicalized and any(
            dose_identity[key] != c1_identity[identity_key]
            for key, identity_key in (
                ("study_instance_uid", "study_instance_uid"),
                ("frame_of_reference_uid", "frame_of_reference_uid"),
            )
        ):
            raise _fail(f"{label}.dose_identity is not bound to the expected C1 study/frame")
        sop_uids.append(dose_identity["sop_instance_uid"])
        study_uids.append(dose_identity["study_instance_uid"])
        dose_provenance = _dose_provenance(component["dose_provenance"], f"{label}.dose_provenance")
        expected_relationship = (
            "single_course_dose"
            if canonicalized and aggregation == "single"
            else "same_course_components"
        )
        if dose_provenance["relationship"] != expected_relationship:
            raise _fail(
                f"{label}.dose_provenance must identify {expected_relationship} for the selected aggregation"
            )
        component_attestation = _attestation(
            component["investigator_attestation"], f"{label}.investigator_attestation"
        )
        if component_attestation != investigator_attestation:
            raise _fail(f"{label}.investigator_attestation differs from the approved attestation")
        if dose_provenance["course_id"] != c1_identity["course_id"]:
            raise _fail(f"{label}.dose_provenance is not bound to C1")
        compatibility_values.append(
            _canonical_json(
                {
                    key: dose_identity[key]
                    for key in (
                        "patient_id",
                        "study_instance_uid",
                        "frame_of_reference_uid",
                        "dose_units",
                        "dose_type",
                        "dose_summation_type",
                        "referenced_rtplan_uids",
                        "grid",
                    )
                },
                f"{label}.compatibility",
            )
        )
        artifact_hashes = _artifact_sha256(component["artifact_sha256"], f"{label}.artifact_sha256")
        if artifact_references is not None:
            refs = artifact_references.get(dose_id)
            if refs is None:
                raise _fail(f"dose-selection artifact references lack {dose_id!r}")
            expected_hashes = {
                field: _reference_sha256(
                    _reference_for_field(refs, field, f"doses.{dose_id}"),
                    f"doses.{dose_id}.{field}",
                )
                for field in _ARTIFACT_FIELDS
            }
            if artifact_hashes != expected_hashes:
                raise _fail(f"{label}.artifact_sha256 does not match the Stage-1 manifest references")
        component["source_sha256"] = source_hashes[-1]
        component["dose_identity"] = dose_identity
        component["dose_provenance"] = dose_provenance
        component["investigator_attestation"] = component_attestation
        component["artifact_sha256"] = artifact_hashes
        normalized_components.append(component)

    if len(set(source_hashes)) != len(source_hashes):
        raise _fail("dose-selection source hashes must be non-duplicated")
    if len(set(sop_uids)) != len(sop_uids):
        raise _fail("dose-selection SOP Instance UIDs must be non-duplicated")
    raw_same_study = len({c1_identity["study_instance_uid"], *study_uids}) == 1
    raw_compatible = len(set(compatibility_values)) == 1
    if canonicalized:
        if aggregation == "single":
            raw_compatible = raw_compatible and _raw_grid_matches_canonical_target(
                normalized_components[0]["dose_identity"]["grid"],
                canonicalization["target_grid"],
            )
        if checks["same_study"] is not raw_same_study:
            raise _fail("dose-selection same_study check does not describe the raw component studies")
        if checks["compatible_grid"] is not raw_compatible:
            raise _fail("dose-selection compatible_grid check does not describe the raw component grids")
    elif not raw_compatible:
        raise _fail("dose-selection components do not share one compatible same-course grid")
    normalized = {
        "schema_version": schema_version,
        "aggregation": selection.aggregation,
        "dose_ids": list(selection.dose_ids),
        "source_manifest_hash": source_manifest_hash,
        "c1_identity": c1_identity,
        "investigator_attestation": investigator_attestation,
        "checks": checks,
        "components": normalized_components,
    }
    if canonicalization is not None:
        normalized["canonicalization"] = canonicalization
    _canonical_json(normalized, "dose-selection provenance")
    return normalized


def validate_requested_selection_against_manifest(
    manifest_provenance: Mapping[str, Any],
    selection: DoseSelectionSpec,
    *,
    manifest_dose_ids: Iterable[str],
    artifact_references: Mapping[str, Any] | None = None,
    canonical_target_geometry: Any | None = None,
) -> Mapping[str, Any] | None:
    """Require manifest evidence for sums and match any explicit proof exactly."""
    if not isinstance(selection, DoseSelectionSpec):
        raise _fail("selection must be a DoseSelectionSpec")
    if not isinstance(manifest_provenance, Mapping):
        raise _fail("Stage-1 manifest provenance is not a mapping")
    record = manifest_provenance.get("dose_selection")
    validate_record = selection.aggregation == "sum" or (
        selection.aggregation == "single"
        and isinstance(record, Mapping)
        and record.get("schema_version") == 2
        and record.get("aggregation") == "single"
    )
    if not validate_record:
        return None
    if record is None:
        raise _fail("sum selection requires manifest dose-selection provenance and attestation")
    normalized = validate_dose_selection_provenance(
        record,
        manifest_dose_ids=manifest_dose_ids,
        artifact_references=artifact_references,
        canonical_target_geometry=canonical_target_geometry,
    )
    requested = DoseSelectionSpec(normalized["aggregation"], tuple(normalized["dose_ids"]))
    if requested != selection:
        raise _fail(
            "manifest dose-selection provenance does not match the requested ordered selection: "
            f"manifest={requested.aggregation}:{requested.dose_ids}, "
            f"requested={selection.aggregation}:{selection.dose_ids}"
        )
    return normalized
