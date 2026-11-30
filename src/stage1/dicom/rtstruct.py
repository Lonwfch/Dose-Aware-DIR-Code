from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom

from .errors import DicomIntakeError
from .types import NativeContour, NativeROI, NativeStructureSet


def _fail(path: Path, field: str, detail: str) -> DicomIntakeError:
    return DicomIntakeError("RTSTRUCT", path, field, detail)


def read_rt_structure_set(path: Path) -> NativeStructureSet:
    """Read native RTSTRUCT ROI metadata and physical contour points."""
    source = Path(path)
    if not source.is_file():
        raise _fail(source, "path", "expected one RTSTRUCT file")
    try:
        dataset = pydicom.dcmread(source, force=False)
    except Exception as exc:
        raise _fail(source, "DICOM", "could not read file") from exc
    if getattr(dataset, "SOPClassUID", None) != pydicom.uid.RTStructureSetStorage:
        raise _fail(source, "SOPClassUID", "must be RT Structure Set Storage")
    if str(getattr(dataset, "Modality", "")) != "RTSTRUCT":
        raise _fail(source, "Modality", "must be RTSTRUCT")
    for field in ("StructureSetROISequence", "ROIContourSequence"):
        if not hasattr(dataset, field):
            raise _fail(source, field, "required sequence missing")
    definitions: dict[int, tuple[str, str | None]] = {}
    for item in dataset.StructureSetROISequence:
        try:
            number = int(item.ROINumber)
            name = str(item.ROIName)
        except (AttributeError, TypeError, ValueError) as exc:
            raise _fail(source, "StructureSetROISequence", "ROI number and name are required") from exc
        if number in definitions:
            raise _fail(source, "ROINumber", "duplicate ROI number")
        frame_uid = getattr(item, "ReferencedFrameOfReferenceUID", None)
        definitions[number] = (name, str(frame_uid) if frame_uid is not None else None)
    if not definitions:
        raise _fail(source, "StructureSetROISequence", "must contain at least one ROI")
    contour_map: dict[int, list[NativeContour]] = {number: [] for number in definitions}
    for roi_item in dataset.ROIContourSequence:
        try:
            number = int(roi_item.ReferencedROINumber)
        except (AttributeError, TypeError, ValueError) as exc:
            raise _fail(source, "ReferencedROINumber", "required for every ROIContour item") from exc
        if number not in definitions:
            raise _fail(source, "ReferencedROINumber", f"unknown ROI number {number}")
        for contour_item in getattr(roi_item, "ContourSequence", ()):
            try:
                geometric_type = str(contour_item.ContourGeometricType)
                expected_points = int(contour_item.NumberOfContourPoints)
                raw_points = np.asarray(contour_item.ContourData, dtype=float)
            except (AttributeError, TypeError, ValueError) as exc:
                raise _fail(source, "ContourSequence", "geometric type, point count, and data are required") from exc
            if raw_points.ndim != 1 or raw_points.size != expected_points * 3 or not np.all(np.isfinite(raw_points)):
                raise _fail(source, "ContourData", "must contain finite xyz points matching NumberOfContourPoints")
            referenced_uids: list[str] = []
            for image_item in getattr(contour_item, "ContourImageSequence", ()):
                try:
                    referenced_uids.append(str(image_item.ReferencedSOPInstanceUID))
                except AttributeError as exc:
                    raise _fail(source, "ContourImageSequence", "ReferencedSOPInstanceUID is required") from exc
            contour_map[number].append(
                NativeContour(
                    points_xyz_mm=raw_points.reshape(expected_points, 3),
                    geometric_type=geometric_type,
                    referenced_sop_instance_uids=tuple(referenced_uids),
                )
            )
    rois = {
        number: NativeROI(number, name, frame_uid, tuple(contour_map[number]))
        for number, (name, frame_uid) in definitions.items()
    }
    frame_uids = tuple(dict.fromkeys(frame_uid for _, frame_uid in definitions.values() if frame_uid))
    return NativeStructureSet(
        source_path=source,
        sop_instance_uid=str(dataset.SOPInstanceUID),
        frame_of_reference_uids=frame_uids,
        rois=rois,
    )
