from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np

from ..geometry import SpatialGeometry, _immutable_array_copy
from ..types import SpatialVolume


def _tuple3(value: object, name: str) -> tuple[float, float, float]:
    try:
        result = tuple(float(item) for item in value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain three finite numbers") from exc
    if len(result) != 3 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain three finite numbers")
    return result  # type: ignore[return-value]


def _immutable_points(value: object) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or not np.all(np.isfinite(array)):
        raise ValueError("contour points must have shape (N, 3) and be finite")
    return _immutable_array_copy(array)


@dataclass(frozen=True)
class NativeCT:
    volume: SpatialVolume
    source_path: Path
    series_instance_uid: str
    frame_of_reference_uid: str
    ordered_sop_instance_uids: tuple[str, ...]
    source_files: tuple[Path, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.volume, SpatialVolume):
            raise ValueError("volume must be SpatialVolume")
        object.__setattr__(self, "source_path", Path(self.source_path))
        if not self.series_instance_uid or not self.frame_of_reference_uid:
            raise ValueError("native CT UIDs must be non-empty")
        uids = tuple(self.ordered_sop_instance_uids)
        files = tuple(Path(path) for path in self.source_files)
        if len(uids) != len(files) or not uids:
            raise ValueError("native CT must preserve one source file per SOP UID")
        object.__setattr__(self, "ordered_sop_instance_uids", uids)
        object.__setattr__(self, "source_files", files)


@dataclass(frozen=True)
class NativeDoseGeometry:
    rows: int
    columns: int
    frames: int
    image_position_patient: tuple[float, float, float]
    image_orientation_patient: tuple[float, float, float, float, float, float]
    pixel_spacing: tuple[float, float]
    frame_positions: tuple[float, ...]
    direction_xyz: np.ndarray
    frame_offset_mode: str

    def __post_init__(self) -> None:
        if any(int(value) <= 0 for value in (self.rows, self.columns, self.frames)):
            raise ValueError("dose dimensions must be positive")
        object.__setattr__(self, "rows", int(self.rows))
        object.__setattr__(self, "columns", int(self.columns))
        object.__setattr__(self, "frames", int(self.frames))
        object.__setattr__(self, "image_position_patient", _tuple3(self.image_position_patient, "image_position_patient"))
        iop = tuple(float(item) for item in self.image_orientation_patient)
        if len(iop) != 6 or not np.all(np.isfinite(iop)):
            raise ValueError("image_orientation_patient must contain six finite numbers")
        object.__setattr__(self, "image_orientation_patient", iop)
        spacing = tuple(float(item) for item in self.pixel_spacing)
        if len(spacing) != 2 or not np.all(np.isfinite(spacing)) or any(item <= 0 for item in spacing):
            raise ValueError("pixel_spacing must contain two positive finite numbers")
        object.__setattr__(self, "pixel_spacing", spacing)
        positions = tuple(float(item) for item in self.frame_positions)
        if len(positions) != self.frames or not np.all(np.isfinite(positions)):
            raise ValueError("frame_positions must match frames and be finite")
        object.__setattr__(self, "frame_positions", positions)
        direction = np.asarray(self.direction_xyz, dtype=float)
        if direction.shape != (3, 3) or not np.all(np.isfinite(direction)):
            raise ValueError("direction_xyz must be a finite 3x3 matrix")
        if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4, rtol=0):
            raise ValueError("direction_xyz must be orthonormal")
        object.__setattr__(self, "direction_xyz", _immutable_array_copy(direction))
        if self.frame_offset_mode not in {"relative", "absolute_patient_z"}:
            raise ValueError("frame_offset_mode must be relative or absolute_patient_z")

    @property
    def frame_origins_xyz_mm(self) -> tuple[tuple[float, float, float], ...]:
        """Physical LPS origin of every zyx dose frame, without resampling."""
        origin = np.asarray(self.image_position_patient, dtype=float)
        if self.frame_offset_mode == "relative":
            positions = (origin + offset * self.direction_xyz[:, 2] for offset in self.frame_positions)
        else:
            positions = (np.asarray((origin[0], origin[1], offset), dtype=float) for offset in self.frame_positions)
        return tuple(tuple(float(value) for value in position) for position in positions)


@dataclass(frozen=True)
class NativeDoseGrid:
    data: np.ndarray
    geometry: NativeDoseGeometry
    source_path: Path
    sop_instance_uid: str
    frame_of_reference_uid: str
    dose_grid_scaling: float
    dose_units: str
    dose_type: str
    dose_summation_type: str

    def __post_init__(self) -> None:
        array = np.asarray(self.data)
        if array.ndim != 3 or array.shape != (self.geometry.frames, self.geometry.rows, self.geometry.columns):
            raise ValueError("NativeDoseGrid data must match (frames, rows, columns)")
        if np.iscomplexobj(array) or not np.issubdtype(array.dtype, np.number) or not np.all(np.isfinite(array)):
            raise ValueError("NativeDoseGrid data must be finite real numeric values")
        object.__setattr__(self, "data", _immutable_array_copy(array))
        object.__setattr__(self, "source_path", Path(self.source_path))
        if not self.sop_instance_uid or not self.frame_of_reference_uid:
            raise ValueError("native dose UIDs must be non-empty")
        if not np.isfinite(float(self.dose_grid_scaling)) or float(self.dose_grid_scaling) < 0:
            raise ValueError("dose_grid_scaling must be finite and non-negative")
        object.__setattr__(self, "dose_grid_scaling", float(self.dose_grid_scaling))


@dataclass(frozen=True)
class NativeContour:
    points_xyz_mm: np.ndarray
    geometric_type: str
    referenced_sop_instance_uids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "points_xyz_mm", _immutable_points(self.points_xyz_mm))
        if not self.geometric_type:
            raise ValueError("geometric_type must be non-empty")
        object.__setattr__(self, "referenced_sop_instance_uids", tuple(self.referenced_sop_instance_uids))


@dataclass(frozen=True)
class NativeROI:
    roi_number: int
    roi_name: str
    referenced_frame_of_reference_uid: str | None
    contours: tuple[NativeContour, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "roi_number", int(self.roi_number))
        if not self.roi_name:
            raise ValueError("roi_name must be non-empty")
        object.__setattr__(self, "contours", tuple(self.contours))


@dataclass(frozen=True)
class NativeStructureSet:
    source_path: Path
    sop_instance_uid: str
    frame_of_reference_uids: tuple[str, ...]
    rois: Mapping[int, NativeROI]

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_path", Path(self.source_path))
        object.__setattr__(self, "frame_of_reference_uids", tuple(self.frame_of_reference_uids))
        object.__setattr__(self, "rois", MappingProxyType(dict(self.rois)))


@dataclass(frozen=True)
class NativeDicomCase:
    moving_ct: NativeCT
    fixed_ct: NativeCT
    moving_doses: Mapping[str, NativeDoseGrid]
    moving_structures: NativeStructureSet
    fixed_structures: NativeStructureSet
    registration_path: Path
    source_path: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "moving_doses", MappingProxyType(dict(self.moving_doses)))
        object.__setattr__(self, "registration_path", Path(self.registration_path))
        object.__setattr__(self, "source_path", Path(self.source_path))
