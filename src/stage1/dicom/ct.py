from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom

from ..geometry import SpatialGeometry
from ..types import SpatialVolume
from .errors import DicomIntakeError
from .types import NativeCT


DICOM_GEOMETRY_TOLERANCE_MM = 1e-4
"""Central tolerance for native DICOM geometric metadata, in millimeters."""


def _fail(role: str, path: Path, field: str, detail: str) -> DicomIntakeError:
    return DicomIntakeError(role, path, field, detail)


def _finite_vector(ds, name: str, count: int, path: Path) -> np.ndarray:
    try:
        values = np.asarray(getattr(ds, name), dtype=float)
    except (AttributeError, TypeError, ValueError) as exc:
        raise _fail("CT", path, name, f"expected {count} numeric values") from exc
    if values.shape != (count,) or not np.all(np.isfinite(values)):
        raise _fail("CT", path, name, f"expected {count} finite values")
    return values


def _read(path: Path):
    try:
        return pydicom.dcmread(path, force=False)
    except Exception as exc:  # pydicom exposes several parse exception types
        raise _fail("CT", path, "DICOM", "could not read file") from exc


def read_ct_series(path: Path) -> NativeCT:
    """Read one metadata-consistent CT image series into canonical zyx/LPS form."""
    root = Path(path)
    if not root.is_dir():
        raise _fail("CT", root, "path", "expected a directory containing a CT series")
    candidates: list[tuple[Path, object]] = []
    for file_path in sorted(item for item in root.iterdir() if item.is_file()):
        try:
            dataset = _read(file_path)
        except DicomIntakeError:
            continue
        if getattr(dataset, "Modality", None) == "CT" and getattr(dataset, "SOPClassUID", None) == pydicom.uid.CTImageStorage:
            candidates.append((file_path, dataset))
    if not candidates:
        raise _fail("CT", root, "series", "no CT Image Storage objects found")

    first_path, first = candidates[0]
    try:
        series_uid = str(first.SeriesInstanceUID)
        frame_uid = str(first.FrameOfReferenceUID)
    except AttributeError as exc:
        raise _fail("CT", first_path, "SeriesInstanceUID/FrameOfReferenceUID", "required metadata missing") from exc
    iop = _finite_vector(first, "ImageOrientationPatient", 6, first_path)
    x_dir, y_dir = iop[:3], iop[3:]
    if not np.isclose(np.linalg.norm(x_dir), 1.0, atol=DICOM_GEOMETRY_TOLERANCE_MM, rtol=0) or not np.isclose(np.linalg.norm(y_dir), 1.0, atol=DICOM_GEOMETRY_TOLERANCE_MM, rtol=0) or not np.isclose(float(np.dot(x_dir, y_dir)), 0.0, atol=DICOM_GEOMETRY_TOLERANCE_MM, rtol=0):
        raise _fail("CT", first_path, "ImageOrientationPatient", "row and column directions must be orthonormal")
    z_dir = np.cross(x_dir, y_dir)
    direction = np.column_stack((x_dir, y_dir, z_dir))
    reference_ipp = _finite_vector(first, "ImagePositionPatient", 3, first_path)
    try:
        rows, columns = int(first.Rows), int(first.Columns)
        pixel_spacing = _finite_vector(first, "PixelSpacing", 2, first_path)
    except (AttributeError, TypeError, ValueError) as exc:
        raise _fail("CT", first_path, "Rows/Columns/PixelSpacing", "required geometry metadata missing") from exc
    if rows <= 0 or columns <= 0 or np.any(pixel_spacing <= 0):
        raise _fail("CT", first_path, "Rows/Columns/PixelSpacing", "dimensions and spacing must be positive")
    compatible = (
        rows,
        columns,
        str(getattr(first, "PhotometricInterpretation", "")),
        int(getattr(first, "BitsAllocated", -1)),
        int(getattr(first, "BitsStored", -1)),
        int(getattr(first, "HighBit", -1)),
        int(getattr(first, "PixelRepresentation", -1)),
    )
    records: list[tuple[float, Path, object, np.ndarray]] = []
    for file_path, dataset in candidates:
        if str(getattr(dataset, "SeriesInstanceUID", "")) != series_uid:
            raise _fail("CT", file_path, "SeriesInstanceUID", "mixed CT series")
        if str(getattr(dataset, "FrameOfReferenceUID", "")) != frame_uid:
            raise _fail("CT", file_path, "FrameOfReferenceUID", "mixed frame of reference")
        current_iop = _finite_vector(dataset, "ImageOrientationPatient", 6, file_path)
        if not np.allclose(current_iop, iop, atol=DICOM_GEOMETRY_TOLERANCE_MM, rtol=0):
            raise _fail("CT", file_path, "ImageOrientationPatient", "inconsistent orientation")
        current_spacing = _finite_vector(dataset, "PixelSpacing", 2, file_path)
        if not np.allclose(current_spacing, pixel_spacing, atol=DICOM_GEOMETRY_TOLERANCE_MM, rtol=0):
            raise _fail("CT", file_path, "PixelSpacing", "inconsistent spacing")
        current_compatible = (
            int(getattr(dataset, "Rows", -1)), int(getattr(dataset, "Columns", -1)),
            str(getattr(dataset, "PhotometricInterpretation", "")), int(getattr(dataset, "BitsAllocated", -1)),
            int(getattr(dataset, "BitsStored", -1)), int(getattr(dataset, "HighBit", -1)),
            int(getattr(dataset, "PixelRepresentation", -1)),
        )
        if current_compatible != compatible:
            raise _fail("CT", file_path, "pixel representation", "inconsistent CT pixel geometry or representation")
        ipp = _finite_vector(dataset, "ImagePositionPatient", 3, file_path)
        projected_displacement = float(np.dot(ipp - reference_ipp, z_dir))
        expected_ipp = reference_ipp + projected_displacement * z_dir
        if np.linalg.norm(ipp - expected_ipp) > DICOM_GEOMETRY_TOLERANCE_MM:
            raise _fail("CT", file_path, "ImagePositionPatient", "in-plane slice-position drift")
        scalar = float(np.dot(ipp, z_dir))
        try:
            stored = np.asarray(dataset.pixel_array)
            slope = float(dataset.RescaleSlope)
            intercept = float(dataset.RescaleIntercept)
        except Exception as exc:
            raise _fail("CT", file_path, "pixel data", "could not decode finite real pixels and rescale metadata") from exc
        if np.iscomplexobj(stored) or not np.issubdtype(stored.dtype, np.number):
            raise _fail("CT", file_path, "pixel data", "complex or non-numeric pixels are unsupported")
        hu = stored.astype(float) * slope + intercept
        if not np.all(np.isfinite(hu)):
            raise _fail("CT", file_path, "pixel data", "HU values must be finite")
        records.append((scalar, file_path, dataset, hu))
    records.sort(key=lambda item: item[0])
    scalars = np.asarray([item[0] for item in records], dtype=float)
    if len(records) > 1:
        gaps = np.diff(scalars)
        if np.any(gaps <= DICOM_GEOMETRY_TOLERANCE_MM):
            raise _fail("CT", root, "ImagePositionPatient", "duplicate or non-increasing slice positions")
        z_spacing = float(np.median(gaps))
        if not np.allclose(gaps, z_spacing, atol=DICOM_GEOMETRY_TOLERANCE_MM, rtol=0):
            raise _fail("CT", root, "ImagePositionPatient", "irregular slice spacing")
    else:
        try:
            z_spacing = float(records[0][2].SliceThickness)
        except (AttributeError, TypeError, ValueError):
            z_spacing = 1.0
        if not np.isfinite(z_spacing) or z_spacing <= 0:
            raise _fail("CT", records[0][1], "SliceThickness", "single-slice spacing must be positive")
    first_ipp = _finite_vector(records[0][2], "ImagePositionPatient", 3, records[0][1])
    geometry = SpatialGeometry(
        shape_zyx=(len(records), rows, columns),
        spacing_xyz_mm=(float(pixel_spacing[1]), float(pixel_spacing[0]), z_spacing),
        origin_xyz_mm=tuple(first_ipp),
        direction_xyz=direction,
    )
    volume = SpatialVolume(np.stack([item[3] for item in records], axis=0), geometry)
    return NativeCT(
        volume=volume,
        source_path=root,
        series_instance_uid=series_uid,
        frame_of_reference_uid=frame_uid,
        ordered_sop_instance_uids=tuple(str(item[2].SOPInstanceUID) for item in records),
        source_files=tuple(item[1] for item in records),
    )
