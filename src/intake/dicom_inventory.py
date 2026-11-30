"""Read-only DICOM inventory for course-based patient export trees."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pydicom
from pydicom.uid import CTImageStorage, RTDoseStorage, RTStructureSetStorage

DEFORMABLE_REG_SOP = "1.2.840.10008.5.1.4.1.1.66.3"
RIGID_REG_SOP = "1.2.840.10008.5.1.4.1.1.66.1"

__all__ = [
    "CourseInventory",
    "DicomObjectRecord",
    "InventoryError",
    "PatientInventory",
    "inventory_as_dict",
    "inventory_patient",
]


class InventoryError(ValueError):
    """Raised when a patient folder cannot be inventoried safely."""


@dataclass(frozen=True)
class DicomObjectRecord:
    path: Path
    relative_path: str
    modality: str
    sop_class_uid: str
    sop_instance_uid: str
    series_instance_uid: str
    frame_of_reference_uid: str
    source_frame_of_reference_uid: str | None = None
    kind: str = "unknown"


@dataclass
class CourseInventory:
    course_id: str
    ct_series: list[dict[str, Any]] = field(default_factory=list)
    rtstruct: list[DicomObjectRecord] = field(default_factory=list)
    rtdose: list[DicomObjectRecord] = field(default_factory=list)
    deformable_registrations: list[DicomObjectRecord] = field(default_factory=list)
    rigid_registrations: list[DicomObjectRecord] = field(default_factory=list)


@dataclass(frozen=True)
class PatientInventory:
    patient_root: Path
    relative_patient_root: str
    courses: dict[str, CourseInventory]
    unassigned: tuple[DicomObjectRecord, ...] = ()

    @property
    def course_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.courses))


def _relative_posix(path: Path, data_root: Path) -> str:
    return path.resolve().relative_to(data_root.resolve()).as_posix()


def _classify(path: Path, data_root: Path) -> DicomObjectRecord | None:
    try:
        dataset = pydicom.dcmread(path, stop_before_pixels=True, force=False)
    except Exception:
        return None
    modality = str(getattr(dataset, "Modality", "") or "")
    sop_class = str(getattr(dataset, "SOPClassUID", "") or "")
    if sop_class == CTImageStorage and modality == "CT":
        kind = "ct"
    elif sop_class == RTStructureSetStorage and modality == "RTSTRUCT":
        kind = "rtstruct"
    elif sop_class == RTDoseStorage and modality == "RTDOSE":
        kind = "rtdose"
    elif sop_class == DEFORMABLE_REG_SOP:
        kind = "deformable_reg"
    elif sop_class == RIGID_REG_SOP:
        kind = "rigid_reg"
    else:
        return None
    source_uid = None
    if kind == "deformable_reg":
        sequence = getattr(dataset, "DeformableRegistrationSequence", None) or ()
        for item in sequence:
            if getattr(item, "DeformableRegistrationGridSequence", None):
                source_uid = str(getattr(item, "SourceFrameOfReferenceUID", "") or "") or None
                break
    return DicomObjectRecord(
        path=path.resolve(),
        relative_path=_relative_posix(path, data_root),
        modality=modality or "REG",
        sop_class_uid=sop_class,
        sop_instance_uid=str(getattr(dataset, "SOPInstanceUID", "") or ""),
        series_instance_uid=str(getattr(dataset, "SeriesInstanceUID", "") or ""),
        frame_of_reference_uid=str(getattr(dataset, "FrameOfReferenceUID", "") or ""),
        source_frame_of_reference_uid=source_uid,
        kind=kind,
    )


def _course_id_for(record: DicomObjectRecord, patient_rel: Path) -> str | None:
    try:
        inner = Path(record.relative_path).relative_to(patient_rel)
    except ValueError:
        return None
    if not inner.parts:
        return None
    return inner.parts[0]


def _courses_containing_frame(inventory: PatientInventory, frame_uid: str | None) -> list[str]:
    if not frame_uid:
        return []
    matches = []
    for course_id, course in inventory.courses.items():
        if any(series.get("frame_of_reference_uid") == frame_uid for series in course.ct_series):
            matches.append(course_id)
    return matches


def _registration_relationships(inventory: PatientInventory) -> list[dict[str, Any]]:
    relationships = []
    for course_id, course in inventory.courses.items():
        for item in course.deformable_registrations:
            source_courses = _courses_containing_frame(inventory, item.source_frame_of_reference_uid)
            registered_courses = _courses_containing_frame(inventory, item.frame_of_reference_uid)
            relationships.append(
                {
                    "path": item.relative_path,
                    "host_course": course_id,
                    "source_frame_of_reference_uid": item.source_frame_of_reference_uid,
                    "registered_frame_of_reference_uid": item.frame_of_reference_uid,
                    "source_course": source_courses[0] if len(source_courses) == 1 else None,
                    "registered_course": registered_courses[0] if len(registered_courses) == 1 else None,
                    "source_course_candidates": source_courses,
                    "registered_course_candidates": registered_courses,
                    "kind": "deformable",
                }
            )
    return relationships


def inventory_patient(patient_root: Path, *, data_root: Path) -> PatientInventory:
    root = Path(patient_root).resolve()
    data = Path(data_root).resolve()
    if not root.is_dir():
        raise InventoryError(f"patient-root is not a directory: {root}")
    try:
        root.relative_to(data)
    except ValueError as exc:
        raise InventoryError(f"patient-root must be inside data_root: {root}") from exc

    courses: dict[str, CourseInventory] = {}
    unassigned: list[DicomObjectRecord] = []
    ct_groups: dict[str, dict[str, list[DicomObjectRecord]]] = defaultdict(lambda: defaultdict(list))
    patient_rel = root.relative_to(data)

    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        record = _classify(path, data)
        if record is None:
            continue
        course_id = _course_id_for(record, patient_rel)
        if course_id is None:
            unassigned.append(record)
            continue
        courses.setdefault(course_id, CourseInventory(course_id=course_id))
        course = courses[course_id]
        if record.kind == "rtstruct":
            course.rtstruct.append(record)
        elif record.kind == "rtdose":
            course.rtdose.append(record)
        elif record.kind == "deformable_reg":
            course.deformable_registrations.append(record)
        elif record.kind == "rigid_reg":
            course.rigid_registrations.append(record)
        elif record.kind == "ct":
            series_key = record.series_instance_uid or record.sop_instance_uid
            ct_groups[course_id][series_key].append(record)

    for course_id, series_map in ct_groups.items():
        for series_uid, files in series_map.items():
            directories = sorted({file.path.parent.as_posix() for file in files})
            relative_dirs = sorted({str(Path(file.relative_path).parent.as_posix()) for file in files})
            courses[course_id].ct_series.append(
                {
                    "series_instance_uid": series_uid,
                    "frame_of_reference_uid": files[0].frame_of_reference_uid,
                    "n_files": len(files),
                    "directory": relative_dirs[0] if len(relative_dirs) == 1 else relative_dirs,
                    "unique_directory": len(relative_dirs) == 1 and len(directories) == 1,
                }
            )

    return PatientInventory(
        patient_root=root,
        relative_patient_root=_relative_posix(root, data),
        courses=courses,
        unassigned=tuple(unassigned),
    )


def _object_summary(item: DicomObjectRecord) -> dict[str, Any]:
    payload = {
        "path": item.relative_path,
        "sop_instance_uid": item.sop_instance_uid,
        "frame_of_reference_uid": item.frame_of_reference_uid,
    }
    if item.source_frame_of_reference_uid:
        payload["source_frame_of_reference_uid"] = item.source_frame_of_reference_uid
    return payload


def inventory_as_dict(inventory: PatientInventory) -> dict[str, Any]:
    courses = {}
    for course_id, course in inventory.courses.items():
        courses[course_id] = {
            "ct_series": course.ct_series,
            "rtstruct": [_object_summary(item) for item in course.rtstruct],
            "rtdose": [_object_summary(item) for item in course.rtdose],
            "deformable_registrations": [_object_summary(item) for item in course.deformable_registrations],
            "rigid_registrations": [_object_summary(item) for item in course.rigid_registrations],
        }
    return {
        "patient_root": inventory.relative_patient_root,
        "course_ids": list(inventory.course_ids),
        "courses": courses,
        "registration_relationships": _registration_relationships(inventory),
        "unassigned": [item.relative_path for item in inventory.unassigned],
    }
