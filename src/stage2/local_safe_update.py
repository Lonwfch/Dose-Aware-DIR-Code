"""Pure physical-space tapering for bounded SVF increment proposals.

This module defines the numerical primitive only. It does not decide whether
an optimizer failure is eligible for local attenuation or whether a tapered
candidate passes any transform, support, Jacobian, or FOV guard.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from src.stage1.geometry import SpatialGeometry


LOCAL_SAFE_UPDATE_VERSION = "local_safe_update_v1"
_NORM_CHUNK_ELEMENTS = 1_048_576
_MAX_DISTANCE_QUERY_POINTS = 65_536


@dataclass(frozen=True)
class LocalSafeUpdateConfig:
    """Explicit, versioned parameters for one local attenuation attempt.

    Every numeric field is required: the primitive intentionally supplies no
    scientific radius, affected-node, or no-op defaults.

    ``max_radius_mm`` only validates that ``core_radius_mm + taper_width_mm``
    stays within the declared physical bound; it does not clip either radius
    or the resulting taper.
    """

    core_radius_mm: float
    taper_width_mm: float
    max_radius_mm: float
    max_affected_union_fraction: float
    max_total_affected_to_union_fraction: float
    no_op_relative_increment_tolerance: float
    version: str = LOCAL_SAFE_UPDATE_VERSION

    def __post_init__(self) -> None:
        if self.version != LOCAL_SAFE_UPDATE_VERSION:
            raise ValueError(
                f"version must be {LOCAL_SAFE_UPDATE_VERSION!r}"
            )
        for name in (
            "core_radius_mm",
            "taper_width_mm",
            "max_radius_mm",
            "max_affected_union_fraction",
            "max_total_affected_to_union_fraction",
            "no_op_relative_increment_tolerance",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a real number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")

        if self.core_radius_mm < 0.0:
            raise ValueError("core_radius_mm must be nonnegative")
        if self.taper_width_mm <= 0.0:
            raise ValueError("taper_width_mm must be positive")
        if self.max_radius_mm <= 0.0:
            raise ValueError("max_radius_mm must be positive")
        if self.core_radius_mm + self.taper_width_mm > self.max_radius_mm:
            raise ValueError(
                "core_radius_mm plus taper_width_mm exceeds max_radius_mm"
            )
        if not 0.0 <= self.max_affected_union_fraction <= 1.0:
            raise ValueError("max_affected_union_fraction must be in [0, 1]")
        if self.max_total_affected_to_union_fraction < 0.0:
            raise ValueError(
                "max_total_affected_to_union_fraction must be nonnegative"
            )
        if not 0.0 < self.no_op_relative_increment_tolerance <= 1.0:
            raise ValueError(
                "no_op_relative_increment_tolerance must be in (0, 1]"
            )


@dataclass(frozen=True)
class LocalSafeUpdatePolicy:
    """The approved P014 local-safe-update policy, expressed by grid spacing.

    The versioned experiment fixes all policy values. This object derives the
    physical-mm configurations for one active grid without introducing a
    second source of scientific defaults.
    """

    policy_id: str
    core_radius_factors_of_max_spacing: tuple[float, ...]
    taper_width_factor_of_max_spacing: float
    max_total_affected_to_union_fraction: float
    max_affected_union_fraction: float
    no_op_relative_increment_tolerance: float
    native_preacceptance: bool = True
    version: str = LOCAL_SAFE_UPDATE_VERSION

    def __post_init__(self) -> None:
        if self.version != LOCAL_SAFE_UPDATE_VERSION:
            raise ValueError(f"version must be {LOCAL_SAFE_UPDATE_VERSION!r}")
        if self.policy_id != "p014_zero_proxy_local_increment_v1":
            raise ValueError(
                "policy_id must be 'p014_zero_proxy_local_increment_v1'"
            )
        factors = tuple(self.core_radius_factors_of_max_spacing)
        if not factors:
            raise ValueError("core_radius_factors_of_max_spacing cannot be empty")
        for factor in factors:
            if isinstance(factor, bool) or not isinstance(factor, Real):
                raise ValueError("core radius factors must be real numbers")
            if not math.isfinite(float(factor)) or float(factor) < 0.0:
                raise ValueError("core radius factors must be finite and nonnegative")
        factors = tuple(float(factor) for factor in factors)
        if factors != tuple(sorted(set(factors))):
            raise ValueError("core radius factors must be strictly increasing")
        for name in (
            "taper_width_factor_of_max_spacing",
            "max_total_affected_to_union_fraction",
            "max_affected_union_fraction",
            "no_op_relative_increment_tolerance",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a real number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.taper_width_factor_of_max_spacing <= 0.0:
            raise ValueError("taper_width_factor_of_max_spacing must be positive")
        if not 0.0 <= self.max_total_affected_to_union_fraction <= 1.0:
            raise ValueError(
                "max_total_affected_to_union_fraction must be in [0, 1]"
            )
        if not 0.0 <= self.max_affected_union_fraction <= 1.0:
            raise ValueError("max_affected_union_fraction must be in [0, 1]")
        if not 0.0 < self.no_op_relative_increment_tolerance <= 1.0:
            raise ValueError(
                "no_op_relative_increment_tolerance must be in (0, 1]"
            )
        if self.native_preacceptance is not True:
            raise ValueError("native_preacceptance must be true")
        object.__setattr__(self, "core_radius_factors_of_max_spacing", factors)
        object.__setattr__(self, "taper_width_factor_of_max_spacing", float(self.taper_width_factor_of_max_spacing))
        object.__setattr__(self, "max_total_affected_to_union_fraction", float(self.max_total_affected_to_union_fraction))
        object.__setattr__(self, "max_affected_union_fraction", float(self.max_affected_union_fraction))
        object.__setattr__(self, "no_op_relative_increment_tolerance", float(self.no_op_relative_increment_tolerance))

        exact = (
            factors == (0.0, 0.25)
            and float(self.taper_width_factor_of_max_spacing) == 1.0
            and float(self.max_total_affected_to_union_fraction) == 0.01
            and float(self.max_affected_union_fraction) == 0.01
            and float(self.no_op_relative_increment_tolerance) == 0.01
        )
        if not exact:
            raise ValueError(
                "only the exact approved P014 local safe-update policy is supported"
            )

    def configs_for_level(
        self, max_spacing_mm: float
    ) -> tuple[LocalSafeUpdateConfig, ...]:
        """Derive one ordered physical-mm attempt config per core radius."""

        if (
            isinstance(max_spacing_mm, bool)
            or not isinstance(max_spacing_mm, Real)
            or not math.isfinite(float(max_spacing_mm))
            or float(max_spacing_mm) <= 0.0
        ):
            raise ValueError("max_spacing_mm must be finite and positive")
        h = float(max_spacing_mm)
        taper = self.taper_width_factor_of_max_spacing * h
        return tuple(
            LocalSafeUpdateConfig(
                core_radius_mm=factor * h,
                taper_width_mm=taper,
                max_radius_mm=(factor * h) + taper,
                max_affected_union_fraction=self.max_affected_union_fraction,
                max_total_affected_to_union_fraction=(
                    self.max_total_affected_to_union_fraction
                ),
                no_op_relative_increment_tolerance=(
                    self.no_op_relative_increment_tolerance
                ),
                version=self.version,
            )
            for factor in self.core_radius_factors_of_max_spacing
        )


@dataclass(frozen=True)
class LocalSafeUpdateDiagnostics:
    """Per-attempt measurements needed to audit a tapered proposal."""

    version: str
    status: Literal["ready", "rejected"]
    reason: str | None
    violation_center_count: int
    core_radius_mm: float
    taper_width_mm: float
    max_radius_mm: float
    affected_node_count: int
    affected_identity_valid_union_node_count: int
    identity_valid_roi_union_node_count: int
    affected_union_fraction: float
    total_affected_to_union_fraction: float
    proposed_increment_l2_mm: float
    applied_increment_l2_mm: float
    applied_to_proposed_increment_ratio: float


@dataclass(frozen=True)
class LocalSafeUpdateResult:
    """Taper weights, an optional usable candidate, and diagnostics."""

    taper_weights: np.ndarray
    candidate_velocity_xyz_mm: np.ndarray | None
    diagnostics: LocalSafeUpdateDiagnostics


def _real_array(value: object, *, field_name: str) -> np.ndarray:
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a real numeric array") from exc
    if array.dtype.kind != "f":
        raise ValueError(f"{field_name} must contain floating-point values")
    if not np.isfinite(array).all():
        raise ValueError(f"{field_name} must be finite")
    return array


def _stable_l2_norm(array: np.ndarray, *, field_name: str) -> float:
    """Calculate an L2 norm without squaring values in their source dtype."""
    flat = np.ravel(array)
    if flat.size == 0:
        return 0.0
    scale = float(np.max(np.abs(flat)))
    if scale == 0.0:
        return 0.0

    sum_squares = 0.0
    for start in range(0, flat.size, _NORM_CHUNK_ELEMENTS):
        chunk = np.asarray(
            flat[start : start + _NORM_CHUNK_ELEMENTS], dtype=np.float64
        )
        scaled = chunk / scale
        sum_squares += float(np.dot(scaled, scaled))
    norm = scale * math.sqrt(sum_squares)
    if not math.isfinite(norm):
        raise ValueError(f"{field_name} L2 norm must be finite")
    return norm


def _physical_grid_points(
    geometry: SpatialGeometry,
    *,
    z_index: int,
    y_start: int,
    y_stop: int,
) -> np.ndarray:
    """Return one bounded block of z,y,x grid nodes in physical LPS mm."""
    _z_size, _y_size, x_size = geometry.shape_zyx
    y_indices = np.arange(y_start, y_stop, dtype=np.float64)
    x_indices = np.arange(x_size, dtype=np.float64)
    y_grid, x_grid = np.meshgrid(y_indices, x_indices, indexing="ij")
    index_xyz = np.stack(
        (
            x_grid,
            y_grid,
            np.full_like(x_grid, float(z_index)),
        ),
        axis=-1,
    )
    scaled_xyz = index_xyz * np.asarray(geometry.spacing_xyz_mm)
    return (
        scaled_xyz @ np.asarray(geometry.direction_xyz).T
        + np.asarray(geometry.origin_xyz_mm)
    )


def _raised_cosine_weights(
    centers_lps_mm: np.ndarray,
    geometry: SpatialGeometry,
    config: LocalSafeUpdateConfig,
) -> np.ndarray:
    tree = cKDTree(centers_lps_mm)
    z_size, y_size, _x_size = geometry.shape_zyx
    weights = np.ones(geometry.shape_zyx, dtype=np.float64)
    outer_radius_mm = config.core_radius_mm + config.taper_width_mm
    max_rows = max(1, _MAX_DISTANCE_QUERY_POINTS // max(1, _x_size))

    for z_index in range(z_size):
        for y_start in range(0, y_size, max_rows):
            y_stop = min(y_start + max_rows, y_size)
            points_lps = _physical_grid_points(
                geometry,
                z_index=z_index,
                y_start=y_start,
                y_stop=y_stop,
            )
            distances_mm = tree.query(points_lps.reshape(-1, 3), k=1)[0].reshape(
                y_stop - y_start, -1
            )
            block = np.ones_like(distances_mm, dtype=np.float64)
            in_core = distances_mm <= config.core_radius_mm
            in_transition = (
                (distances_mm > config.core_radius_mm)
                & (distances_mm < outer_radius_mm)
            )
            block[in_core] = 0.0
            if np.any(in_transition):
                fraction = (
                    distances_mm[in_transition] - config.core_radius_mm
                ) / config.taper_width_mm
                block[in_transition] = 0.5 * (1.0 - np.cos(np.pi * fraction))
            weights[z_index, y_start:y_stop] = block

    return weights


def attenuate_svf_increment(
    current_velocity_xyz_mm: object,
    proposed_velocity_xyz_mm: object,
    *,
    violation_centers_lps_mm: object,
    identity_valid_roi_union_mask: object,
    geometry: SpatialGeometry,
    config: LocalSafeUpdateConfig,
) -> LocalSafeUpdateResult:
    """Taper a complete three-component SVF increment around unsafe centers.

    Velocity arrays use ``(..., 3, Z, Y, X)`` layout; their three components
    remain physical x/y/z components in millimetres. The scalar weight map is
    derived from Euclidean physical LPS distance and is shared by every vector
    component and any leading batch dimensions.

    The affected-node cap is the number of active-grid nodes with weight less
    than one inside ``identity_valid_roi_union_mask``, divided by the number
    of true nodes in that mask. Rejected candidates never expose a velocity.
    """
    if not isinstance(config, LocalSafeUpdateConfig):
        raise ValueError("config must be a LocalSafeUpdateConfig")
    if not isinstance(geometry, SpatialGeometry):
        raise ValueError("geometry must be a SpatialGeometry")

    current = _real_array(
        current_velocity_xyz_mm, field_name="current_velocity_xyz_mm"
    )
    proposed = _real_array(
        proposed_velocity_xyz_mm, field_name="proposed_velocity_xyz_mm"
    )
    if current.shape != proposed.shape:
        raise ValueError("current and proposed velocity shapes must match")
    if current.ndim < 4 or current.shape[-4] != 3:
        raise ValueError("velocity shape must be (..., 3, Z, Y, X)")
    if tuple(current.shape[-3:]) != geometry.shape_zyx:
        raise ValueError("velocity spatial shape must match geometry shape")
    if any(size <= 0 for size in current.shape):
        raise ValueError("velocity dimensions must be nonempty")

    centers = _real_array(
        violation_centers_lps_mm,
        field_name="violation_centers_lps_mm",
    )
    if centers.ndim != 2 or centers.shape[1] != 3 or centers.shape[0] == 0:
        raise ValueError("violation_centers_lps_mm must have shape (N, 3), N > 0")

    union = np.asarray(identity_valid_roi_union_mask)
    if union.dtype.kind != "b" or union.shape != geometry.shape_zyx:
        raise ValueError(
            "identity_valid_roi_union_mask must be a boolean array with a shape matching geometry"
        )
    union_count = int(np.count_nonzero(union))
    if union_count == 0:
        raise ValueError("identity_valid_roi_union_mask must contain valid nodes")

    output_dtype = np.result_type(current.dtype, proposed.dtype)
    current_work = np.asarray(current, dtype=output_dtype)
    proposed_work = np.asarray(proposed, dtype=output_dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        increment = np.subtract(proposed_work, current_work, dtype=output_dtype)
    if not np.isfinite(increment).all():
        raise ValueError("SVF increment must be finite")

    weights = _raised_cosine_weights(centers, geometry, config)
    affected = weights < 1.0
    affected_count = int(np.count_nonzero(affected))
    affected_union_count = int(np.count_nonzero(affected & union))
    affected_union_fraction = affected_union_count / union_count
    total_affected_to_union_fraction = affected_count / union_count

    broadcast_shape = (1,) * (current.ndim - 3) + geometry.shape_zyx
    weights_broadcast = weights.reshape(broadcast_shape)
    with np.errstate(over="ignore", invalid="ignore"):
        applied_increment = np.asarray(
            increment * weights_broadcast, dtype=output_dtype
        )
        candidate = current_work + applied_increment
    if not np.isfinite(candidate).all():
        raise ValueError("attenuated candidate velocity must be finite")

    zero_weight = np.broadcast_to(weights_broadcast == 0.0, candidate.shape)
    full_weight = np.broadcast_to(weights_broadcast == 1.0, candidate.shape)
    np.copyto(candidate, current_work, where=zero_weight)
    np.copyto(candidate, proposed_work, where=full_weight)

    proposed_norm = _stable_l2_norm(increment, field_name="proposed increment")
    with np.errstate(over="ignore", invalid="ignore"):
        realized_increment = np.subtract(candidate, current_work, dtype=output_dtype)
    if not np.isfinite(realized_increment).all():
        raise ValueError("applied SVF increment must be finite")
    applied_norm = _stable_l2_norm(
        realized_increment, field_name="applied increment"
    )
    ratio = 0.0 if proposed_norm == 0.0 else applied_norm / proposed_norm
    if not math.isfinite(ratio):
        raise ValueError("applied-to-proposed increment ratio must be finite")

    reason = None
    if affected_union_fraction > config.max_affected_union_fraction:
        reason = "affected_union_cap_exceeded"
    elif (
        total_affected_to_union_fraction
        > config.max_total_affected_to_union_fraction
    ):
        reason = "total_affected_cap_exceeded"
    elif ratio <= config.no_op_relative_increment_tolerance:
        reason = "no_op"

    diagnostics = LocalSafeUpdateDiagnostics(
        version=config.version,
        status="rejected" if reason is not None else "ready",
        reason=reason,
        violation_center_count=int(centers.shape[0]),
        core_radius_mm=config.core_radius_mm,
        taper_width_mm=config.taper_width_mm,
        max_radius_mm=config.max_radius_mm,
        affected_node_count=affected_count,
        affected_identity_valid_union_node_count=affected_union_count,
        identity_valid_roi_union_node_count=union_count,
        affected_union_fraction=float(affected_union_fraction),
        total_affected_to_union_fraction=float(total_affected_to_union_fraction),
        proposed_increment_l2_mm=float(proposed_norm),
        applied_increment_l2_mm=float(applied_norm),
        applied_to_proposed_increment_ratio=float(ratio),
    )
    return LocalSafeUpdateResult(
        taper_weights=weights,
        candidate_velocity_xyz_mm=None if reason is not None else candidate,
        diagnostics=diagnostics,
    )
