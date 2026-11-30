"""Create and validate one moving/fixed case.yaml from a patient export inventory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from src.config.case_spec import CaseSpecError, load_case_spec
from src.intake.case_selection import CaseSelectionError, select_case
from src.intake.case_source import CaseSourceError, resolve_case_source
from src.intake.dicom_inventory import (
    CourseInventory,
    DicomObjectRecord,
    PatientInventory,
    inventory_as_dict,
    inventory_patient,
)

__all__ = ["CaseInitError", "init_case", "validate_case", "write_discovery_report"]


class CaseInitError(ValueError):
    """Raised when a case cannot be created without guessing."""


def _course(inventory: PatientInventory, course_id: str) -> CourseInventory:
    try:
        return inventory.courses[course_id]
    except KeyError as exc:
        raise CaseInitError(
            f"course {course_id!r} was not found; available: {list(inventory.course_ids)}"
        ) from exc


def _unique_ct_series(course: CourseInventory, slot: str) -> dict[str, Any]:
    if len(course.ct_series) != 1:
        raise CaseInitError(
            f"{slot} is ambiguous: course {course.course_id!r} has "
            f"{len(course.ct_series)} CT series; isolate a single-series directory"
        )
    series = course.ct_series[0]
    if not series.get("unique_directory"):
        raise CaseInitError(f"{slot} CT series files span multiple directories")
    directory = series["directory"]
    if not isinstance(directory, str):
        raise CaseInitError(f"{slot} CT series directory is not unique")
    frame = series.get("frame_of_reference_uid")
    if not isinstance(frame, str) or not frame:
        raise CaseInitError(f"{slot} CT series is missing FrameOfReferenceUID")
    return series


def _unique_ct_directory(course: CourseInventory, slot: str) -> str:
    directory = _unique_ct_series(course, slot)["directory"]
    if not isinstance(directory, str):
        raise CaseInitError(f"{slot} CT series directory is not unique")
    return directory


def _unique_course_frame(course: CourseInventory, slot: str) -> str:
    frame = _unique_ct_series(course, slot)["frame_of_reference_uid"]
    if not isinstance(frame, str) or not frame:
        raise CaseInitError(f"{slot} CT series is missing FrameOfReferenceUID")
    return frame


def _deformable_regs(inventory: PatientInventory) -> list[tuple[str, DicomObjectRecord]]:
    return [
        (course_id, record)
        for course_id, course in inventory.courses.items()
        for record in course.deformable_registrations
    ]


def _regs_matching_pair(
    inventory: PatientInventory,
    moving_course: str,
    fixed_course: str,
) -> list[DicomObjectRecord]:
    moving_frame = _unique_course_frame(_course(inventory, moving_course), "moving_ct")
    fixed_frame = _unique_course_frame(_course(inventory, fixed_course), "fixed_ct")
    matches = []
    for _, record in _deformable_regs(inventory):
        if (
            record.source_frame_of_reference_uid == moving_frame
            and record.frame_of_reference_uid == fixed_frame
        ):
            matches.append(record)
    return matches


def _unique_structure(course: CourseInventory, slot: str) -> str:
    if len(course.rtstruct) != 1:
        raise CaseInitError(
            f"{slot} is ambiguous: course {course.course_id!r} has "
            f"{len(course.rtstruct)} RTSTRUCT objects"
        )
    return course.rtstruct[0].relative_path


def _moving_doses(course: CourseInventory) -> dict[str, str]:
    if not course.rtdose:
        raise CaseInitError(
            f"moving_doses is empty: course {course.course_id!r} has no RTDOSE objects"
        )
    if any(not item.sop_instance_uid for item in course.rtdose):
        raise CaseInitError(
            "moving RTDOSE objects are missing SOP Instance UID; provide explicit dose-id mapping"
        )
    ordered = sorted(course.rtdose, key=lambda item: item.sop_instance_uid)
    return {f"plan_{index}": item.relative_path for index, item in enumerate(ordered, start=1)}


def _select_pair(
    inventory: PatientInventory,
    moving_course: str | None,
    fixed_course: str | None,
) -> tuple[str, str]:
    if (moving_course is None) != (fixed_course is None):
        raise CaseInitError("provide both --moving-course and --fixed-course, or neither")
    if moving_course is not None and fixed_course is not None:
        if moving_course == fixed_course:
            raise CaseInitError("moving_course and fixed_course must be different")
        return moving_course, fixed_course
    if len(inventory.course_ids) < 2:
        raise CaseInitError(
            f"patient has {len(inventory.course_ids)} course(s); a case pair requires at least two"
        )
    if len(inventory.course_ids) != 2:
        raise CaseInitError(
            "patient has more than two courses; select a pair with "
            "--moving-course and --fixed-course. "
            f"available courses: {list(inventory.course_ids)}"
        )
    deformable = _deformable_regs(inventory)
    if len(deformable) != 1:
        raise CaseInitError(
            "automatic pair resolution requires exactly one deformable registration; "
            f"found {len(deformable)}. Select --moving-course and --fixed-course."
        )
    record = deformable[0][1]
    if not record.source_frame_of_reference_uid or not record.frame_of_reference_uid:
        raise CaseInitError(
            "deformable REG is missing FrameOfReferenceUID or SourceFrameOfReferenceUID"
        )
    moving_ids: list[str] = []
    fixed_ids: list[str] = []
    for course_id in inventory.course_ids:
        frame = _unique_course_frame(_course(inventory, course_id), f"course {course_id} CT")
        if frame == record.source_frame_of_reference_uid:
            moving_ids.append(course_id)
        if frame == record.frame_of_reference_uid:
            fixed_ids.append(course_id)
    if len(moving_ids) != 1 or len(fixed_ids) != 1 or moving_ids[0] == fixed_ids[0]:
        raise CaseInitError(
            "REG + FrameOfReferenceUID does not uniquely identify a moving/fixed pair; "
            "select --moving-course and --fixed-course"
        )
    return moving_ids[0], fixed_ids[0]


def _select_registration(
    inventory: PatientInventory,
    moving_course: str,
    fixed_course: str,
) -> str:
    matches = _regs_matching_pair(inventory, moving_course, fixed_course)
    if len(matches) != 1:
        raise CaseInitError(
            f"registration is ambiguous for {moving_course}->{fixed_course}: "
            f"found {len(matches)} deformable REG objects whose FrameOfReferenceUID "
            "relationship matches the selected pair"
        )
    return matches[0].relative_path


def _discovery_payload(
    inventory: PatientInventory,
    *,
    unresolved: list[str],
    pair: tuple[str, str] | None = None,
) -> dict[str, Any]:
    payload = inventory_as_dict(inventory)
    payload["selected_pair"] = None if pair is None else {"moving_course": pair[0], "fixed_course": pair[1]}
    payload["unresolved"] = unresolved
    return payload


def write_discovery_report(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def init_case(
    *,
    patient_root: Path,
    data_root: Path,
    case_id: str,
    subject_id: str | None = None,
    moving_course: str | None = None,
    fixed_course: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Inventory a patient export and write one pair case.yaml when unique."""
    if subject_id is None:
        subject_id = Path(patient_root).name
        if not subject_id:
            raise CaseInitError(
                "subject_id could not be derived from the patient folder name"
            )
    inventory = inventory_patient(patient_root, data_root=data_root)
    case_dir = Path(data_root) / "cases" / case_id
    manifest_path = case_dir / "case.yaml"
    report_path = case_dir / "discovery_report.json"
    unresolved: list[str] = []
    pair: tuple[str, str] | None = None
    try:
        pair = _select_pair(inventory, moving_course, fixed_course)
        moving, fixed = pair
        inputs = {
            "moving_ct": _unique_ct_directory(_course(inventory, moving), "moving_ct"),
            "fixed_ct": _unique_ct_directory(_course(inventory, fixed), "fixed_ct"),
            "moving_doses": _moving_doses(_course(inventory, moving)),
            "moving_structures": _unique_structure(_course(inventory, moving), "moving_structures"),
            "fixed_structures": _unique_structure(_course(inventory, fixed), "fixed_structures"),
            "registration": _select_registration(inventory, moving, fixed),
        }
    except CaseInitError as exc:
        unresolved.append(str(exc))
        write_discovery_report(report_path, _discovery_payload(inventory, unresolved=unresolved, pair=pair))
        raise

    write_discovery_report(report_path, _discovery_payload(inventory, unresolved=[], pair=pair))
    if manifest_path.is_file() and not force:
        raise CaseInitError(f"case.yaml already exists; pass --force to overwrite: {manifest_path}")
    document = {
        "case_id": case_id,
        "subject_id": subject_id,
        "moving_course": pair[0],
        "fixed_course": pair[1],
        "source_type": "dicom_raystation",
        "inputs": inputs,
        "metadata": {
            "patient_root": inventory.relative_patient_root,
            "moving_dose_id_assignment": (
                "neutral IDs assigned from stable DICOM SOP Instance UID order, not filename order"
            ),
            "fixed_course_doses_excluded": True,
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(document, handle, sort_keys=False, allow_unicode=True)
    load_case_spec(manifest_path)
    return {
        "manifest_path": str(manifest_path),
        "discovery_report": str(report_path),
        "case_id": case_id,
        "subject_id": subject_id,
        "moving_course": pair[0],
        "fixed_course": pair[1],
        "moving_doses": dict(inputs["moving_doses"]),
    }


def validate_case(*, data_root: Path, case_id: str) -> dict[str, Any]:
    """Validate CaseSpec schema and source resolution without running Stage 1."""
    try:
        selected = select_case(data_root=data_root, case_id=case_id)
        resolved = resolve_case_source(selected.spec, Path(data_root), selected.manifest_path)
    except (CaseSpecError, CaseSelectionError, CaseSourceError) as exc:
        raise CaseInitError(str(exc)) from exc
    return {
        "ok": True,
        "case_id": selected.spec.case_id,
        "subject_id": selected.spec.subject_id,
        "moving_course": selected.spec.moving_course,
        "fixed_course": selected.spec.fixed_course,
        "source_type": selected.spec.source_type,
        "manifest_path": str(selected.manifest_path),
        "resolved_inputs": {
            name: (
                {dose_id: str(path) for dose_id, path in value.items()}
                if name == "moving_doses"
                else str(value)
            )
            for name, value in resolved.inputs.items()
        },
    }


