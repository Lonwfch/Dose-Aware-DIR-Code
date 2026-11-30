from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pydicom

from ..geometry import SpatialGeometry, _immutable_array_copy

REGISTRATION_GEOMETRY_TOLERANCE = 1e-6
GRID_COORDINATE_TOLERANCE = 1e-10
INTERPOLATION_CHUNK_SIZE = 131072


class RegistrationError(ValueError):
    """Raised when a DICOM registration cannot be reconstructed safely."""


def _as_float_array(value: Any, *, shape: tuple[int, ...], field_name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise RegistrationError(f"{field_name} must contain finite numeric values") from exc
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise RegistrationError(f"{field_name} must have shape {shape} and contain finite values")
    return array


def _apply_matrix(matrix: np.ndarray, points_xyz: np.ndarray) -> np.ndarray:
    return points_xyz @ matrix[:3, :3].T + matrix[:3, 3]


def _has_immutable_registration_backing(array: np.ndarray) -> bool:
    """Keep only read-only mappings or arrays backed by immutable bytes."""
    if not array.flags.writeable:
        base = array
        while isinstance(base, np.ndarray):
            if isinstance(base, np.memmap):
                return not base.flags.writeable
            base = base.base
        while isinstance(base, memoryview):
            if not base.readonly:
                return False
            base = base.obj
        return isinstance(base, bytes)
    return False


@dataclass(frozen=True)
class MatrixMetadata:
    """Validated homogeneous registration matrix with its declared DICOM type."""

    matrix: np.ndarray
    matrix_type: str

    def __post_init__(self) -> None:
        matrix = _as_float_array(self.matrix, shape=(4, 4), field_name="registration matrix")
        if not isinstance(self.matrix_type, str) or not self.matrix_type:
            raise RegistrationError("registration matrix type must be non-empty")
        if not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=REGISTRATION_GEOMETRY_TOLERANCE, rtol=0):
            raise RegistrationError("registration matrix homogeneous final row is invalid")
        if abs(float(np.linalg.det(matrix[:3, :3]))) <= REGISTRATION_GEOMETRY_TOLERANCE:
            raise RegistrationError("registration matrix spatial portion is nonsingular")
        declared = self.matrix_type.upper()
        if declared == "RIGID":
            if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=REGISTRATION_GEOMETRY_TOLERANCE, rtol=0):
                raise RegistrationError("RIGID registration matrix spatial portion is not orthonormal")
            if not np.isclose(float(np.linalg.det(matrix[:3, :3])), 1.0, atol=REGISTRATION_GEOMETRY_TOLERANCE, rtol=0):
                raise RegistrationError("RIGID registration matrix must preserve orientation")
        object.__setattr__(self, "matrix", _immutable_array_copy(matrix))
        object.__setattr__(self, "matrix_type", declared)

    @classmethod
    def identity(cls) -> "MatrixMetadata":
        return cls(np.eye(4, dtype=float), "IDENTITY")

    def apply(self, points_xyz: np.ndarray) -> np.ndarray:
        return _apply_matrix(self.matrix, np.asarray(points_xyz, dtype=float))


@dataclass(frozen=True)
class DeformationGrid:
    """Physical registered-RCS deformation grid with internal (Z,Y,X,3) vectors."""

    dimensions_xyz: tuple[int, int, int]
    origin_xyz_mm: tuple[float, float, float]
    spacing_xyz_mm: tuple[float, float, float]
    direction_xyz: np.ndarray
    field_xyz_mm: np.ndarray
    _geometry: SpatialGeometry = field(init=False, repr=False)

    def __post_init__(self) -> None:
        try:
            dimensions = tuple(int(value) for value in self.dimensions_xyz)
        except (TypeError, ValueError) as exc:
            raise RegistrationError("deformation grid dimensions must be three positive integers") from exc
        if len(dimensions) != 3 or any(value <= 0 for value in dimensions):
            raise RegistrationError("deformation grid dimensions must be three positive integers")
        spacing = tuple(float(value) for value in self.spacing_xyz_mm)
        origin = tuple(float(value) for value in self.origin_xyz_mm)
        if len(spacing) != 3 or not np.all(np.isfinite(spacing)) or any(value <= 0 for value in spacing):
            raise RegistrationError("deformation grid spacing must be finite and positive")
        if len(origin) != 3 or not np.all(np.isfinite(origin)):
            raise RegistrationError("deformation grid origin must contain finite xyz values")
        field = np.asarray(self.field_xyz_mm)
        expected_shape = (dimensions[2], dimensions[1], dimensions[0], 3)
        if field.shape != expected_shape:
            raise RegistrationError(f"deformation field must have shape {expected_shape} in (Z,Y,X,3) order")
        if np.iscomplexobj(field) or not np.issubdtype(field.dtype, np.number):
            raise RegistrationError("deformation field must contain real numeric vectors")
        if np.any(np.isinf(field)):
            raise RegistrationError("deformation field must contain finite values or all-NaN undefined vectors")
        nan_components = np.isnan(field).any(axis=-1)
        undefined = np.isnan(field).all(axis=-1)
        if np.any(nan_components & ~undefined):
            raise RegistrationError("deformation field contains mixed NaN vector components; undefined nodes must be all-NaN")
        geometry = SpatialGeometry(
            shape_zyx=(dimensions[2], dimensions[1], dimensions[0]),
            spacing_xyz_mm=spacing,
            origin_xyz_mm=origin,
            direction_xyz=np.asarray(self.direction_xyz, dtype=float),
        )
        object.__setattr__(self, "dimensions_xyz", dimensions)
        object.__setattr__(self, "origin_xyz_mm", origin)
        object.__setattr__(self, "spacing_xyz_mm", spacing)
        object.__setattr__(self, "direction_xyz", geometry.direction_xyz)
        immutable_field = (field if _has_immutable_registration_backing(field)
                           else _immutable_array_copy(field.astype(float, copy=False)))
        object.__setattr__(self, "field_xyz_mm", immutable_field)
        object.__setattr__(self, "_geometry", geometry)

    @property
    def geometry(self) -> SpatialGeometry:
        return self._geometry

    @property
    def bounding_box_xyz_mm(self) -> tuple[list[float], list[float]]:
        corners = self.physical_points_for_indices(np.asarray([(k, j, i) for k in (0, self.dimensions_xyz[2] - 1) for j in (0, self.dimensions_xyz[1] - 1) for i in (0, self.dimensions_xyz[0] - 1)]))
        return corners.min(axis=0).tolist(), corners.max(axis=0).tolist()

    def physical_points_for_indices(self, indices_zyx: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices_zyx, dtype=float)
        if indices.ndim != 2 or indices.shape[1] != 3:
            raise RegistrationError("grid indices must have shape (N,3) in z,y,x order")
        xyz_index = indices[:, (2, 1, 0)] * np.asarray(self.spacing_xyz_mm)
        return np.asarray(self.origin_xyz_mm) + xyz_index @ self.direction_xyz.T

    def continuous_coordinates(self, points_xyz: np.ndarray) -> np.ndarray:
        points = np.asarray(points_xyz, dtype=float)
        if points.ndim == 1:
            points = points.reshape(1, 3)
        if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
            raise RegistrationError("physical query points must have shape (N,3) and be finite")
        local = (points - np.asarray(self.origin_xyz_mm)) @ self.direction_xyz
        return local / np.asarray(self.spacing_xyz_mm)

    def interpolate_displacement_xyz(self, points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points_xyz, dtype=float)
        if points.ndim == 1:
            points = points.reshape(1, 3)
        if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
            raise RegistrationError("physical query points must have shape (N,3) and be finite")
        result = np.full((len(points), 3), np.nan, dtype=float)
        valid = np.zeros(len(points), dtype=bool)
        for start in range(0, len(points), INTERPOLATION_CHUNK_SIZE):
            stop = min(start + INTERPOLATION_CHUNK_SIZE, len(points))
            chunk_result, chunk_valid = self._interpolate_chunk(points[start:stop])
            result[start:stop] = chunk_result
            valid[start:stop] = chunk_valid
        return result, valid

    def _interpolate_chunk(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        coords = self.continuous_coordinates(points)
        limits = np.asarray((self.dimensions_xyz[0] - 1, self.dimensions_xyz[1] - 1, self.dimensions_xyz[2] - 1), dtype=float)
        valid = np.all((coords >= -GRID_COORDINATE_TOLERANCE) & (coords <= limits + GRID_COORDINATE_TOLERANCE), axis=1)
        if not np.any(valid):
            return np.full((len(points), 3), np.nan, dtype=float), valid
        work = coords[valid].copy()
        # Clamp only the tiny numerical excursion outside the grid. Do not
        # snap interior coordinates: a tiny positive interpolation weight is
        # still a real contribution and must observe undefined nodes.
        work[work < 0.0] = 0.0
        for axis in range(3):
            work[work[:, axis] > limits[axis], axis] = limits[axis]
        lower_xyz = np.floor(work).astype(int)
        upper_xyz = np.minimum(lower_xyz + 1, limits.astype(int))
        weights = work - lower_xyz
        output = np.full((len(points), 3), np.nan, dtype=float)
        valid_indices = np.flatnonzero(valid)
        local_valid = np.ones(len(valid_indices), dtype=bool)
        values = np.zeros((len(valid_indices), 3), dtype=float)
        for bk in (0, 1):
            for bj in (0, 1):
                for bi in (0, 1):
                    node_xyz = np.column_stack((np.where(bi, upper_xyz[:, 0], lower_xyz[:, 0]), np.where(bj, upper_xyz[:, 1], lower_xyz[:, 1]), np.where(bk, upper_xyz[:, 2], lower_xyz[:, 2])))
                    node = self.field_xyz_mm[node_xyz[:, 2], node_xyz[:, 1], node_xyz[:, 0]]
                    weight = np.where(bi, weights[:, 0], 1.0 - weights[:, 0]) * np.where(bj, weights[:, 1], 1.0 - weights[:, 1]) * np.where(bk, weights[:, 2], 1.0 - weights[:, 2])
                    contributes = weight > 0.0
                    if np.any(contributes):
                        defined = np.all(np.isfinite(node), axis=1)
                        local_valid &= (~contributes) | defined
                        values += np.where(contributes[:, None], node * weight[:, None], 0.0)
        output[valid_indices[local_valid]] = values[local_valid]
        valid[valid_indices[~local_valid]] = False
        return output, valid

@dataclass(frozen=True)
class RayStationPullTransform:
    """Authoritative DR pull mapping from registered C2 points to source C1 points."""

    deformation_grid: DeformationGrid
    m_pre: MatrixMetadata
    m_post: MatrixMetadata
    registration_path: Path
    registration_sop_instance_uid: str = ""
    source_frame_of_reference_uid: str = ""
    registered_frame_of_reference_uid: str = ""
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.deformation_grid, DeformationGrid) or not isinstance(self.m_pre, MatrixMetadata) or not isinstance(self.m_post, MatrixMetadata):
            raise RegistrationError("transform requires a deformation grid and validated pre/post matrices")
        object.__setattr__(self, "registration_path", Path(self.registration_path).resolve())
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))

    def map_points_xyz(self, points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points_xyz, dtype=float)
        if points.ndim == 1:
            points = points.reshape(1, 3)
        if points.ndim != 2 or points.shape[1] != 3:
            raise RegistrationError("physical query points must have shape (N,3)")
        displacement, valid = self.deformation_grid.interpolate_displacement_xyz(points)
        mapped = np.full((len(points), 3), np.nan, dtype=float)
        if np.any(valid):
            q = self.m_pre.apply(points[valid])
            mapped[valid] = self.m_post.apply(q + displacement[valid])
        return mapped, valid

    def interpolate_displacement_xyz(self, points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.deformation_grid.interpolate_displacement_xyz(points_xyz)

    def evaluate_c2_grid(self, c2_geometry: SpatialGeometry) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(c2_geometry, SpatialGeometry):
            raise RegistrationError("C2 evaluation requires SpatialGeometry")
        z_size, y_size, x_size = c2_geometry.shape_zyx
        mapped = np.full((z_size, y_size, x_size, 3), np.nan, dtype=float)
        support = np.zeros((z_size, y_size, x_size), dtype=bool)
        yy, xx = np.meshgrid(np.arange(y_size, dtype=float) * c2_geometry.spacing_xyz_mm[1], np.arange(x_size, dtype=float) * c2_geometry.spacing_xyz_mm[0], indexing="ij")
        base = np.asarray(c2_geometry.origin_xyz_mm) + yy[..., None] * c2_geometry.direction_xyz[:, 1] + xx[..., None] * c2_geometry.direction_xyz[:, 0]
        for z in range(z_size):
            points = base + (z * c2_geometry.spacing_xyz_mm[2]) * c2_geometry.direction_xyz[:, 2]
            plane, plane_valid = self.map_points_xyz(points.reshape(-1, 3))
            mapped[z] = plane.reshape(y_size, x_size, 3)
            support[z] = plane_valid.reshape(y_size, x_size)
        return mapped, support

    def derived_displacement_xyz(self, points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points_xyz, dtype=float)
        if points.ndim == 1:
            points = points.reshape(1, 3)
        mapped, valid = self.map_points_xyz(points)
        derived = np.full_like(mapped, np.nan, dtype=float)
        derived[valid] = mapped[valid] - points[valid]
        return derived, valid


@dataclass(frozen=True)
class RigidRegistrationDiagnostic:
    matrix: MatrixMetadata
    registration_path: Path
    frame_of_reference_uid: str
    matrices: tuple[MatrixMetadata, ...] = ()


def _matrix_from_sequence(sequence: Any, *, field_name: str, default_identity: bool = True) -> MatrixMetadata:
    if sequence is None or len(sequence) == 0:
        if default_identity:
            return MatrixMetadata.identity()
        raise RegistrationError(f"{field_name} is missing")
    if len(sequence) != 1:
        raise RegistrationError(f"{field_name} must contain exactly one matrix")
    item = sequence[0]
    nested = getattr(item, "MatrixSequence", None)
    if nested is not None:
        if len(nested) != 1:
            raise RegistrationError(f"{field_name} MatrixSequence must contain exactly one matrix")
        item = nested[0]
    try:
        matrix_type = str(item.FrameOfReferenceTransformationMatrixType)
        matrix_values = item.FrameOfReferenceTransformationMatrix
    except AttributeError as exc:
        raise RegistrationError(f"{field_name} matrix metadata is incomplete") from exc
    return MatrixMetadata(np.asarray(matrix_values, dtype=float).reshape(4, 4), matrix_type)


def _decode_vector_grid(item: Any, dimensions_xyz: tuple[int, int, int]) -> np.ndarray:
    try:
        raw = item[0x00640009].value
    except Exception as exc:
        raise RegistrationError("VectorGridData is missing") from exc
    if isinstance(raw, (bytes, bytearray, memoryview)):
        values = np.frombuffer(raw, dtype="<f4")
    else:
        values = np.asarray(raw, dtype="<f4").reshape(-1)
    expected = int(np.prod(dimensions_xyz)) * 3
    if values.size != expected:
        raise RegistrationError(f"VectorGridData length {values.size} does not match grid dimensions {dimensions_xyz}")
    # VectorGridData is specified as float32. Keep a read-only view of the
    # original byte buffer instead of making a float64 array and a second
    # immutable copy. Interpolation promotes sampled vectors via its
    # float64 weights and accumulator, preserving the existing arithmetic.
    return values.reshape((dimensions_xyz[2], dimensions_xyz[1], dimensions_xyz[0], 3), order="C")


def _grid_from_item(item: Any) -> DeformationGrid:
    try:
        dimensions = tuple(int(value) for value in item.GridDimensions)
        spacing = tuple(float(value) for value in item.GridResolution)
        origin = tuple(float(value) for value in item.ImagePositionPatient)
        iop = np.asarray(item.ImageOrientationPatient, dtype=float)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RegistrationError("deformation grid geometry is incomplete") from exc
    if len(dimensions) != 3 or len(spacing) != 3 or len(origin) != 3 or iop.shape != (6,):
        raise RegistrationError("deformation grid dimensions, resolution, origin, and orientation must be xyz/6-value metadata")
    row, column = iop[:3], iop[3:]
    direction = np.column_stack((row, column, np.cross(row, column)))
    return DeformationGrid(dimensions, origin, spacing, direction, _decode_vector_grid(item, dimensions))


def read_deformable_registration(path: Path) -> RayStationPullTransform:
    source = Path(path)
    try:
        dataset = pydicom.dcmread(source, stop_before_pixels=True, force=False)
    except Exception as exc:
        raise RegistrationError(f"could not read deformable registration {source}: {exc}") from exc
    sequence = getattr(dataset, "DeformableRegistrationSequence", None)
    if sequence is None:
        raise RegistrationError(f"{source} does not contain DeformableRegistrationSequence")
    candidates = [(index, item) for index, item in enumerate(sequence) if getattr(item, "DeformableRegistrationGridSequence", None)]
    if len(candidates) != 1:
        raise RegistrationError(f"deformable registration must contain exactly one applicable grid-bearing item; found {len(candidates)} (ambiguous)" if len(candidates) > 1 else "deformable registration contains no grid-bearing item")
    index, item = candidates[0]
    grid_sequence = item.DeformableRegistrationGridSequence
    if len(grid_sequence) != 1:
        raise RegistrationError("deformation grid sequence must contain exactly one grid")
    grid = _grid_from_item(grid_sequence[0])
    m_pre = _matrix_from_sequence(getattr(item, "PreDeformationMatrixRegistrationSequence", None), field_name="PreDeformationMatrixRegistrationSequence")
    m_post = _matrix_from_sequence(getattr(item, "PostDeformationMatrixRegistrationSequence", None), field_name="PostDeformationMatrixRegistrationSequence")
    source_uid = str(getattr(item, "SourceFrameOfReferenceUID", ""))
    registered_uid = str(getattr(dataset, "FrameOfReferenceUID", ""))
    provenance = {"grid_item_index": index, "deformable_registration_sequence_length": len(sequence), "content_label": str(getattr(dataset, "ContentLabel", "")), "sop_class_uid": str(getattr(dataset, "SOPClassUID", ""))}
    return RayStationPullTransform(grid, m_pre, m_post, source, str(getattr(dataset, "SOPInstanceUID", "")), source_uid, registered_uid, provenance)


def _rigid_matrices(item: Any) -> list[MatrixMetadata]:
    sequence = getattr(item, "MatrixRegistrationSequence", None)
    if sequence is None:
        return []
    matrices = []
    for entry in sequence:
        nested = getattr(entry, "MatrixSequence", None)
        matrices.append(_matrix_from_sequence(nested if nested is not None else [entry], field_name="MatrixSequence", default_identity=False))
    return matrices


def read_rigid_registration(path: Path, *, frame_of_reference_uid: str | None = None) -> RigidRegistrationDiagnostic:
    source = Path(path)
    try:
        dataset = pydicom.dcmread(source, stop_before_pixels=True, force=False)
    except Exception as exc:
        raise RegistrationError(f"could not read rigid registration {source}: {exc}") from exc
    sequence = getattr(dataset, "RegistrationSequence", None)
    if sequence is None:
        raise RegistrationError(f"{source} does not contain RegistrationSequence")
    candidates = []
    for item in sequence:
        uid = str(getattr(item, "FrameOfReferenceUID", ""))
        if frame_of_reference_uid is None or uid == frame_of_reference_uid:
            for matrix in _rigid_matrices(item):
                candidates.append((uid, matrix))
    if len(candidates) != 1:
        raise RegistrationError(f"rigid registration selection is ambiguous; found {len(candidates)} matrices")
    uid, matrix = candidates[0]
    all_matrices = tuple(matrix for item in sequence for matrix in _rigid_matrices(item))
    return RigidRegistrationDiagnostic(matrix, source.resolve(), uid, all_matrices)

