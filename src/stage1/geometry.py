from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Any

import numpy as np


GEOMETRY_ATOL = 1e-6
GRID_ATOL = 1e-6
CANONICAL_COORDINATE_SYSTEM = "LPS"


class GeometryError(ValueError):
    """Raised when canonical spatial geometry is invalid."""


def _immutable_array_copy(array: np.ndarray) -> np.ndarray:
    """Return a read-only array backed by immutable bytes.

    A normal owning ndarray can re-enable WRITEABLE with ``setflags``. A view
    over a bytes buffer cannot, so canonical arrays cannot be made writable by
    toggling a NumPy flag.
    """
    if isinstance(array, np.memmap) and not array.flags.writeable:
        # Read-only np.load(..., mmap_mode="r") mappings cannot re-enable writes.
        return array
    # The immutable bytes buffer is the defensive copy; avoid an additional full-size ndarray copy.
    contiguous = np.ascontiguousarray(array)
    raw = contiguous.tobytes(order="C")
    result = np.frombuffer(raw, dtype=contiguous.dtype, count=contiguous.size)
    result = result.reshape(contiguous.shape)
    result.setflags(write=False)
    return result

def _triplet(value: Any, field_name: str) -> tuple[Any, Any, Any]:
    try:
        values = tuple(value)
    except TypeError as exc:
        raise GeometryError(f"{field_name} must contain exactly three values") from exc
    if len(values) != 3:
        raise GeometryError(f"{field_name} must contain exactly three values")
    return values


@dataclass(frozen=True)
class SpatialGeometry:
    """Canonical geometry: array axes are z,y,x; physical metadata is x,y,z."""

    shape_zyx: tuple[int, int, int]
    spacing_xyz_mm: tuple[float, float, float]
    origin_xyz_mm: tuple[float, float, float]
    direction_xyz: np.ndarray
    coordinate_system: str = CANONICAL_COORDINATE_SYSTEM

    def __post_init__(self) -> None:
        shape = _triplet(self.shape_zyx, "shape_zyx")
        if any(isinstance(value, bool) or not isinstance(value, Integral) or value <= 0 for value in shape):
            raise GeometryError("shape_zyx must contain positive integers")
        object.__setattr__(self, "shape_zyx", tuple(int(value) for value in shape))

        spacing = _triplet(self.spacing_xyz_mm, "spacing_xyz_mm")
        if any(not isinstance(value, Real) for value in spacing):
            raise GeometryError("spacing_xyz_mm must contain numeric values")
        spacing_array = np.asarray(spacing, dtype=float)
        if not np.all(np.isfinite(spacing_array)) or np.any(spacing_array <= 0):
            raise GeometryError("spacing_xyz_mm must be finite and positive")
        object.__setattr__(self, "spacing_xyz_mm", tuple(float(value) for value in spacing_array))

        origin = _triplet(self.origin_xyz_mm, "origin_xyz_mm")
        if any(not isinstance(value, Real) for value in origin):
            raise GeometryError("origin_xyz_mm must contain numeric values")
        origin_array = np.asarray(origin, dtype=float)
        if not np.all(np.isfinite(origin_array)):
            raise GeometryError("origin_xyz_mm must be finite")
        object.__setattr__(self, "origin_xyz_mm", tuple(float(value) for value in origin_array))

        direction = np.asarray(self.direction_xyz, dtype=float)
        if direction.shape != (3, 3):
            raise GeometryError("direction_xyz must have shape (3, 3)")
        if not np.all(np.isfinite(direction)):
            raise GeometryError("direction_xyz must be finite")
        for column_a in range(3):
            for column_b in range(3):
                dot = sum(direction[row, column_a] * direction[row, column_b] for row in range(3))
                expected = 1.0 if column_a == column_b else 0.0
                if not math.isclose(float(dot), expected, abs_tol=GEOMETRY_ATOL, rel_tol=0.0):
                    raise GeometryError("direction_xyz must be orthonormal")
        determinant = (
            direction[0, 0] * (direction[1, 1] * direction[2, 2] - direction[1, 2] * direction[2, 1])
            - direction[0, 1] * (direction[1, 0] * direction[2, 2] - direction[1, 2] * direction[2, 0])
            + direction[0, 2] * (direction[1, 0] * direction[2, 1] - direction[1, 1] * direction[2, 0])
        )
        if not np.isclose(abs(float(determinant)), 1.0, atol=GEOMETRY_ATOL, rtol=0):
            raise GeometryError("direction_xyz must represent a valid orientation")
        object.__setattr__(self, "direction_xyz", _immutable_array_copy(direction))

        if self.coordinate_system != CANONICAL_COORDINATE_SYSTEM:
            raise GeometryError("coordinate_system must be canonical LPS")


def same_grid(first: SpatialGeometry, second: SpatialGeometry, *, atol: float = GRID_ATOL) -> bool:
    """Compare complete canonical grids, including physical convention."""
    if not isinstance(first, SpatialGeometry) or not isinstance(second, SpatialGeometry):
        return False
    return (
        first.shape_zyx == second.shape_zyx
        and first.coordinate_system == second.coordinate_system
        and np.allclose(first.spacing_xyz_mm, second.spacing_xyz_mm, atol=atol, rtol=0)
        and np.allclose(first.origin_xyz_mm, second.origin_xyz_mm, atol=atol, rtol=0)
        and np.allclose(first.direction_xyz, second.direction_xyz, atol=atol, rtol=0)
    )
