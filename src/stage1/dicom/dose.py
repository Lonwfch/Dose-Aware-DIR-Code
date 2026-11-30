from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom

from ..types import DOSE_NEGATIVE_TOLERANCE_GY
from .constants import DICOM_GEOMETRY_TOLERANCE_MM
from .errors import DicomIntakeError
from .types import NativeDoseGeometry, NativeDoseGrid


def _fail(path: Path, field: str, detail: str) -> DicomIntakeError:
    return DicomIntakeError("RTDOSE", path, field, detail)


def _values(dataset, field: str, count: int, path: Path) -> np.ndarray:
    try:
        result = np.asarray(getattr(dataset, field), dtype=float)
    except (AttributeError, TypeError, ValueError) as exc:
        raise _fail(path, field, f"expected {count} numeric values") from exc
    if result.shape != (count,) or not np.all(np.isfinite(result)):
        raise _fail(path, field, f"expected {count} finite values")
    return result


def read_rt_dose(path: Path) -> NativeDoseGrid:
    """Read exactly one native RTDOSE file without resampling or conversion."""
    source = Path(path)
    if not source.is_file():
        raise _fail(source, "path", "expected one RTDOSE file")
    try:
        dataset = pydicom.dcmread(source, force=False)
    except Exception as exc:
        raise _fail(source, "DICOM", "could not read file") from exc
    if getattr(dataset, "SOPClassUID", None) != pydicom.uid.RTDoseStorage:
        raise _fail(source, "SOPClassUID", "must be RT Dose Storage")
    if str(getattr(dataset, "Modality", "")) != "RTDOSE":
        raise _fail(source, "Modality", "must be RTDOSE")
    for field in ("FrameOfReferenceUID", "SOPInstanceUID", "DoseGridScaling", "DoseUnits", "DoseType", "DoseSummationType"):
        if not hasattr(dataset, field):
            raise _fail(source, field, "required metadata missing")
    dose_units = str(dataset.DoseUnits)
    if dose_units != "GY":
        raise _fail(source, "DoseUnits", "only GY is accepted")
    dose_type = str(dataset.DoseType)
    if dose_type != "PHYSICAL":
        raise _fail(source, "DoseType", "only PHYSICAL is accepted")
    try:
        rows, columns = int(dataset.Rows), int(dataset.Columns)
        frames = int(getattr(dataset, "NumberOfFrames", 1))
        scaling = float(dataset.DoseGridScaling)
    except (AttributeError, TypeError, ValueError) as exc:
        raise _fail(source, "Rows/Columns/NumberOfFrames/DoseGridScaling", "invalid required metadata") from exc
    if rows <= 0 or columns <= 0 or frames <= 0 or not np.isfinite(scaling) or scaling <= 0:
        raise _fail(source, "Rows/Columns/NumberOfFrames/DoseGridScaling", "must be finite and positive")
    ipp = _values(dataset, "ImagePositionPatient", 3, source)
    iop = _values(dataset, "ImageOrientationPatient", 6, source)
    x_dir, y_dir = iop[:3], iop[3:]
    if not np.isclose(np.linalg.norm(x_dir), 1.0, atol=1e-6, rtol=0) or not np.isclose(np.linalg.norm(y_dir), 1.0, atol=1e-6, rtol=0) or not np.isclose(float(np.dot(x_dir, y_dir)), 0.0, atol=1e-6, rtol=0):
        raise _fail(source, "ImageOrientationPatient", "row and column directions must be orthonormal")
    z_dir = np.cross(x_dir, y_dir)
    pixel_spacing = _values(dataset, "PixelSpacing", 2, source)
    if np.any(pixel_spacing <= 0):
        raise _fail(source, "PixelSpacing", "must be positive")
    offsets = _values(dataset, "GridFrameOffsetVector", frames, source)
    if np.allclose(offsets[0], 0.0, atol=DICOM_GEOMETRY_TOLERANCE_MM, rtol=0):
        frame_positions = offsets.copy()
        mode = "relative"
    elif np.allclose(iop, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0), atol=DICOM_GEOMETRY_TOLERANCE_MM, rtol=0):
        if not np.isclose(offsets[0], ipp[2], atol=DICOM_GEOMETRY_TOLERANCE_MM, rtol=0):
            raise _fail(source, "GridFrameOffsetVector/ImagePositionPatient", "absolute patient-z form must start at ImagePositionPatient[2]")
        frame_positions = offsets.copy()
        mode = "absolute_patient_z"
    else:
        raise _fail(source, "GridFrameOffsetVector", "nonzero first offset requires identity ImageOrientationPatient for absolute patient-z form")
    if frames > 1:
        gaps = np.diff(frame_positions)
        if np.any(np.isclose(gaps, 0.0, atol=DICOM_GEOMETRY_TOLERANCE_MM, rtol=0)) or not (np.all(gaps > DICOM_GEOMETRY_TOLERANCE_MM) or np.all(gaps < -DICOM_GEOMETRY_TOLERANCE_MM)):
            raise _fail(source, "GridFrameOffsetVector", "frame positions must be strictly monotonic and non-duplicated")
    try:
        pixels = np.asarray(dataset.pixel_array)
    except Exception as exc:
        raise _fail(source, "pixel data", "could not decode pixels") from exc
    if frames == 1 and pixels.ndim == 2:
        pixels = pixels[np.newaxis, ...]
    if pixels.shape != (frames, rows, columns) or np.iscomplexobj(pixels) or not np.issubdtype(pixels.dtype, np.number):
        raise _fail(source, "pixel data", "must be real numeric data with frame geometry")
    dose = pixels.astype(float) * scaling
    if not np.all(np.isfinite(dose)):
        raise _fail(source, "pixel data", "scaled dose must be finite")
    if np.any(dose < -DOSE_NEGATIVE_TOLERANCE_GY):
        raise _fail(source, "pixel data", f"dose is meaningfully negative beyond {DOSE_NEGATIVE_TOLERANCE_GY:g} Gy tolerance")
    geometry = NativeDoseGeometry(
        rows=rows,
        columns=columns,
        frames=frames,
        image_position_patient=tuple(ipp),
        image_orientation_patient=tuple(iop),
        pixel_spacing=tuple(pixel_spacing),
        frame_positions=tuple(frame_positions),
        direction_xyz=np.column_stack((x_dir, y_dir, z_dir)),
        frame_offset_mode=mode,
    )
    return NativeDoseGrid(
        data=dose,
        geometry=geometry,
        source_path=source,
        sop_instance_uid=str(dataset.SOPInstanceUID),
        frame_of_reference_uid=str(dataset.FrameOfReferenceUID),
        dose_grid_scaling=scaling,
        dose_units=dose_units,
        dose_type=dose_type,
        dose_summation_type=str(dataset.DoseSummationType),
    )
