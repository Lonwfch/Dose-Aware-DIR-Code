"""Opt-in physical-mm smooth zero extension of an unchanged native RTDOSE.

This models values outside the native frame-center domain; it does not alter
the original dose grid or redefine its genuine physical support.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .types import NativeDoseGeometry, NativeDoseGrid


@dataclass(frozen=True)
class DoseExtensionSamples:
    dose_gy: np.ndarray
    raw_support: np.ndarray
    extension_support: np.ndarray
    distance_outside_mm: np.ndarray


def _domain_coordinates(
    geometry: NativeDoseGeometry, points_xyz_mm: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(geometry, NativeDoseGeometry):
        raise TypeError("geometry must be NativeDoseGeometry")
    points = np.asarray(points_xyz_mm, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("points_xyz_mm must be finite physical LPS (N,3)")
    if min(geometry.frames, geometry.rows, geometry.columns) < 2:
        raise ValueError("smooth extension requires at least two grid nodes per axis")
    direction = geometry.direction_xyz
    first_origin = np.asarray(geometry.frame_origins_xyz_mm[0], dtype=np.float64)
    local_xyz = (points - first_origin) @ direction
    frame_origins = np.asarray(geometry.frame_origins_xyz_mm, dtype=np.float64)
    z_axis = (frame_origins - first_origin) @ direction[:, 2]
    if z_axis[0] > z_axis[-1]:
        z_axis = z_axis[::-1]
    y_axis = np.arange(geometry.rows, dtype=np.float64) * geometry.pixel_spacing[0]
    x_axis = np.arange(geometry.columns, dtype=np.float64) * geometry.pixel_spacing[1]
    lower_xyz = np.asarray((x_axis[0], y_axis[0], z_axis[0]))
    upper_xyz = np.asarray((x_axis[-1], y_axis[-1], z_axis[-1]))
    nearest_xyz = np.clip(local_xyz, lower_xyz, upper_xyz)
    outside_mm = np.linalg.norm(local_xyz - nearest_xyz, axis=1)
    return nearest_xyz, outside_mm, z_axis, (y_axis, x_axis)


def raw_dose_domain_distance_mm(
    geometry: NativeDoseGeometry, points_xyz_mm: np.ndarray
) -> np.ndarray:
    """Euclidean outside distance in physical LPS mm, without dose loading."""
    _nearest, outside_mm, _z_axis, _yx_axes = _domain_coordinates(
        geometry, points_xyz_mm
    )
    return outside_mm


def sample_smooth_zero_extension(
    dose: NativeDoseGrid, points_xyz_mm: np.ndarray, *, width_mm: float
) -> DoseExtensionSamples:
    """Sample native Gy inside its grid and cosine-taper its border outside.

    `points_xyz_mm` are finite physical LPS coordinates, one point per row.
    Outside distance is Euclidean in mm because RTDOSE axes are orthonormal.
    Invalid transformations must be filtered/failed *before* calling this
    function; a nonfinite point is never interpreted as zero dose.
    """
    if not isinstance(dose, NativeDoseGrid):
        raise TypeError("dose must be NativeDoseGrid")
    width = float(width_mm)
    if not math.isfinite(width) or width <= 0:
        raise ValueError("width_mm must be finite and positive")
    if dose.dose_units != "GY" or np.any(dose.data < 0):
        raise ValueError("native RTDOSE must contain nonnegative Gy values")

    geometry = dose.geometry
    nearest_xyz, outside_mm, z_axis, (y_axis, x_axis) = _domain_coordinates(
        geometry, points_xyz_mm
    )
    source = dose.data
    frame_origins = np.asarray(geometry.frame_origins_xyz_mm, dtype=np.float64)
    first_origin = frame_origins[0]
    if ((frame_origins[-1] - first_origin) @ geometry.direction_xyz[:, 2]) < 0:
        source = source[::-1]
    raw_support = outside_mm <= 1e-10
    extension_support = (outside_mm > 1e-10) & (outside_mm < width)

    nearest_zyx = nearest_xyz[:, (2, 1, 0)]
    interpolator = RegularGridInterpolator(
        (z_axis, y_axis, x_axis), source,
        method="linear", bounds_error=True,
    )
    border_dose = np.asarray(interpolator(nearest_zyx), dtype=np.float64)
    within_width = outside_mm < width
    taper = np.zeros_like(outside_mm)
    taper[within_width] = 0.5 * (
        1.0 + np.cos(np.pi * outside_mm[within_width] / width)
    )
    values = border_dose * taper
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("modeled extension produced invalid Gy values")
    return DoseExtensionSamples(values, raw_support, extension_support, outside_mm)


__all__ = [
    "DoseExtensionSamples", "raw_dose_domain_distance_mm",
    "sample_smooth_zero_extension",
]
