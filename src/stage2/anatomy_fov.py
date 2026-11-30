"""Anatomy-FOV safety for residual Direct-SVF candidates.

This is not a coverage loss and is not a dose-support metric. ``C_D_RS``
remains the dose-validity quantity.

The hard constraint is the union of configured C2 clinical M2 ROIs.
External/Body new-OOB is diagnostic only. Candidate validity is the
residual pull coordinate at voxel centers, not ``exp_svf`` transform
validity. New out-of-FOV loss is counted only on voxels that are in-FOV
at the identity residual, because Stage-1 may already clip some boundary
anatomy. Small boundary losses remain reportable. The run fails only
when either the union loss exceeds its YAML tolerance or an individual
clinical ROI exceeds both its count and fraction tolerances, except for the
approved small boundary-only exception: every new OOB voxel must be on an
image face and remain within the versioned boundary count/fraction limits.
The separate ``image_face_report_only_v1`` opt-in waives only per-ROI
all-face limit breaches; the union limit and every interior breach remain hard.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

import torch
import torch.nn.functional as F

from src.stage1.geometry import SpatialGeometry, same_grid
from src.stage2.transform import (
    ALIGN_CORNERS,
    continuous_index_xyz_to_normalized_grid_xyz,
    identity_pull_grid,
    physical_xyz_to_continuous_index_xyz,
)


PREFERRED_BODY_NAMES = (
    "External",
    "Body",
    "BODY",
    "body",
    "ExternalContour",
    "BODYCONTOUR",
    "bodycontour",
    "BodyContour",
)
_EXCLUDED_DOSE_SUPPORT_NAMES = frozenset({"C_D_RS", "C_I_RS", "C_safe"})
_NON_CLINICAL_NAMES = frozenset(PREFERRED_BODY_NAMES) | _EXCLUDED_DOSE_SUPPORT_NAMES
_HARD_CONSTRAINT = "clinical_roi_union"
_REFERENCE = "configured_c2_clinical_rois"
CLINICAL_FOV_BOUNDARY_POLICY_STRICT_V1 = "strict_v1"
CLINICAL_FOV_BOUNDARY_POLICY_IMAGE_FACE_REPORT_ONLY_V1 = "image_face_report_only_v1"
CLINICAL_FOV_BOUNDARY_POLICY_MONITOR_REPORT_ONLY_V1 = "monitor_report_only_v1"


@dataclass(frozen=True)
class AnatomyFOVConfig:
    """Version-controlled anatomy-FOV candidate rejection."""

    policy_id: str
    reference: str = _REFERENCE
    hard_constraint: str = _HARD_CONSTRAINT
    occupancy_threshold: float = 0.5
    clinical_new_oob_count_tolerance: int = 0
    clinical_new_oob_fraction_tolerance: float = 0.01
    clinical_roi_new_oob_count_tolerance: int = 10
    clinical_roi_new_oob_fraction_tolerance: float = 0.05
    clinical_roi_boundary_new_oob_count_tolerance: int = 16
    clinical_roi_boundary_new_oob_fraction_tolerance: float = 0.10
    identity: str = "identity_residual"
    enforcement_mode: str = "strict_reject"
    applicable_case_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not self.policy_id.strip():
            raise ValueError("anatomy FOV policy_id cannot be empty")
        if str(self.reference) != _REFERENCE:
            raise ValueError("anatomy FOV reference must be 'configured_c2_clinical_rois'")
        if str(self.hard_constraint) != _HARD_CONSTRAINT:
            raise ValueError("anatomy FOV hard_constraint must be 'clinical_roi_union'")
        if str(self.identity) != "identity_residual":
            raise ValueError("anatomy FOV identity must be 'identity_residual'")
        if not isinstance(self.enforcement_mode, str) or self.enforcement_mode not in {
            "strict_reject",
            "monitor_report_only",
        }:
            raise ValueError(
                "anatomy FOV enforcement_mode must be 'strict_reject' or 'monitor_report_only'"
            )
        if self.applicable_case_id is not None:
            if not isinstance(self.applicable_case_id, str) or not self.applicable_case_id.strip():
                raise ValueError("anatomy FOV applicable_case_id must be a nonempty string")
        elif self.enforcement_mode == "monitor_report_only":
            raise ValueError(
                "anatomy FOV monitor_report_only requires an explicit applicable_case_id"
            )
        occupancy = float(self.occupancy_threshold)
        if not math.isfinite(occupancy) or not 0.0 < occupancy <= 1.0:
            raise ValueError("occupancy_threshold must be in (0, 1]")
        if isinstance(self.clinical_new_oob_count_tolerance, bool):
            raise ValueError("clinical_new_oob_count_tolerance must be an integer")
        raw_tolerance = self.clinical_new_oob_count_tolerance
        if isinstance(raw_tolerance, float) and raw_tolerance.is_integer():
            raw_tolerance = int(raw_tolerance)
        if not isinstance(raw_tolerance, int):
            raise ValueError("clinical_new_oob_count_tolerance must be an integer")
        if int(raw_tolerance) < 0:
            raise ValueError("clinical_new_oob_count_tolerance cannot be negative")
        if isinstance(self.clinical_new_oob_fraction_tolerance, bool):
            raise ValueError("clinical_new_oob_fraction_tolerance must be a real number")
        if not isinstance(self.clinical_new_oob_fraction_tolerance, (int, float)):
            raise ValueError("clinical_new_oob_fraction_tolerance must be a real number")
        fraction_tolerance = float(self.clinical_new_oob_fraction_tolerance)
        if not math.isfinite(fraction_tolerance) or not 0.0 < fraction_tolerance <= 1.0:
            raise ValueError("clinical_new_oob_fraction_tolerance must be in (0, 1]")
        roi_count_tolerance = self.clinical_roi_new_oob_count_tolerance
        if isinstance(roi_count_tolerance, bool):
            raise ValueError("clinical_roi_new_oob_count_tolerance must be an integer")
        if isinstance(roi_count_tolerance, float) and roi_count_tolerance.is_integer():
            roi_count_tolerance = int(roi_count_tolerance)
        if not isinstance(roi_count_tolerance, int) or roi_count_tolerance < 0:
            raise ValueError("clinical_roi_new_oob_count_tolerance must be a nonnegative integer")
        roi_fraction_tolerance = self.clinical_roi_new_oob_fraction_tolerance
        if isinstance(roi_fraction_tolerance, bool) or not isinstance(
            roi_fraction_tolerance, (int, float)
        ):
            raise ValueError("clinical_roi_new_oob_fraction_tolerance must be a real number")
        roi_fraction_tolerance = float(roi_fraction_tolerance)
        if not math.isfinite(roi_fraction_tolerance) or not 0.0 < roi_fraction_tolerance <= 1.0:
            raise ValueError("clinical_roi_new_oob_fraction_tolerance must be in (0, 1]")
        boundary_count_tolerance = self.clinical_roi_boundary_new_oob_count_tolerance
        if isinstance(boundary_count_tolerance, bool):
            raise ValueError("clinical_roi_boundary_new_oob_count_tolerance must be an integer")
        if isinstance(boundary_count_tolerance, float) and boundary_count_tolerance.is_integer():
            boundary_count_tolerance = int(boundary_count_tolerance)
        if not isinstance(boundary_count_tolerance, int) or boundary_count_tolerance < 0:
            raise ValueError(
                "clinical_roi_boundary_new_oob_count_tolerance must be a nonnegative integer"
            )
        boundary_fraction_tolerance = self.clinical_roi_boundary_new_oob_fraction_tolerance
        if isinstance(boundary_fraction_tolerance, bool) or not isinstance(
            boundary_fraction_tolerance, (int, float)
        ):
            raise ValueError(
                "clinical_roi_boundary_new_oob_fraction_tolerance must be a real number"
            )
        boundary_fraction_tolerance = float(boundary_fraction_tolerance)
        if not math.isfinite(boundary_fraction_tolerance) or not 0.0 < boundary_fraction_tolerance <= 1.0:
            raise ValueError(
                "clinical_roi_boundary_new_oob_fraction_tolerance must be in (0, 1]"
            )
        object.__setattr__(self, "occupancy_threshold", occupancy)
        object.__setattr__(self, "clinical_new_oob_count_tolerance", int(raw_tolerance))
        object.__setattr__(
            self, "clinical_new_oob_fraction_tolerance", fraction_tolerance
        )
        object.__setattr__(self, "clinical_roi_new_oob_count_tolerance", roi_count_tolerance)
        object.__setattr__(
            self, "clinical_roi_new_oob_fraction_tolerance", roi_fraction_tolerance
        )
        object.__setattr__(
            self,
            "clinical_roi_boundary_new_oob_count_tolerance",
            boundary_count_tolerance,
        )
        object.__setattr__(
            self,
            "clinical_roi_boundary_new_oob_fraction_tolerance",
            boundary_fraction_tolerance,
        )
        object.__setattr__(self, "reference", _REFERENCE)
        object.__setattr__(self, "hard_constraint", _HARD_CONSTRAINT)
        object.__setattr__(self, "identity", "identity_residual")
        object.__setattr__(self, "enforcement_mode", str(self.enforcement_mode))
        if self.applicable_case_id is not None:
            object.__setattr__(self, "applicable_case_id", self.applicable_case_id.strip())

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy_id": str(self.policy_id),
            "reference": str(self.reference),
            "hard_constraint": str(self.hard_constraint),
            "occupancy_threshold": float(self.occupancy_threshold),
            "clinical_new_oob_count_tolerance": int(self.clinical_new_oob_count_tolerance),
            "clinical_new_oob_fraction_tolerance": float(
                self.clinical_new_oob_fraction_tolerance
            ),
            "clinical_roi_new_oob_count_tolerance": int(
                self.clinical_roi_new_oob_count_tolerance
            ),
            "clinical_roi_new_oob_fraction_tolerance": float(
                self.clinical_roi_new_oob_fraction_tolerance
            ),
            "clinical_roi_boundary_new_oob_count_tolerance": int(
                self.clinical_roi_boundary_new_oob_count_tolerance
            ),
            "clinical_roi_boundary_new_oob_fraction_tolerance": float(
                self.clinical_roi_boundary_new_oob_fraction_tolerance
            ),
            "identity": str(self.identity),
            "enforcement_mode": str(self.enforcement_mode),
            "applicable_case_id": self.applicable_case_id,
        }


def _mask_tensor(value: Any, name: str) -> torch.Tensor:
    if hasattr(value, "data"):
        value = value.data
    tensor = torch.as_tensor(value)
    if tensor.ndim == 5:
        tensor = tensor[0, 0]
    elif tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.ndim != 3:
        raise ValueError(f"{name} must be a 3-D mask")
    if tensor.is_complex() or not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} mask must contain only finite real values")
    return tensor


def configured_clinical_roi_names(organ_weights: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Return configured SoftDVH organ names that form the hard FOV union."""

    if not isinstance(organ_weights, Mapping) or not organ_weights:
        raise ValueError("configured C2 clinical ROIs are required for anatomy-FOV safety")
    names: list[str] = []
    for name, weight in organ_weights.items():
        label = str(name)
        if not label.strip():
            raise ValueError("clinical ROI name cannot be empty")
        if label in _NON_CLINICAL_NAMES:
            raise ValueError(
                f"{label} is not a clinical FOV constraint; External/Body and dose-support "
                "names cannot enter the hard anatomy-FOV union"
            )
        if float(weight) > 0.0:
            names.append(label)
    if not names:
        raise ValueError("configured C2 clinical ROIs are required for anatomy-FOV safety")
    return tuple(names)


def _resolve_clinical_roi_mask(
    masks: Mapping[str, Any],
    name: Any,
    occupancy_threshold: float,
) -> tuple[str, torch.Tensor]:
    label = str(name)
    if label in _NON_CLINICAL_NAMES:
        raise ValueError(
            f"{label} is not a clinical FOV constraint; External/Body and dose-support "
            "names cannot enter the hard anatomy-FOV union"
        )
    if label not in masks:
        raise ValueError(
            "configured C2 clinical ROI is missing from M2: "
            f"{label}; available={sorted(str(item) for item in masks)}"
        )
    occupied = _mask_tensor(masks[label], label) >= float(occupancy_threshold)
    return label, occupied.to(dtype=torch.bool)


def resolve_clinical_roi_masks(
    masks: Mapping[str, Any] | None,
    names: tuple[str, ...] | list[str] | None,
    *,
    occupancy_threshold: float = 0.5,
) -> tuple[dict[str, torch.Tensor], tuple[str, ...]]:
    """Return occupancy masks for the configured C2 clinical M2 ROIs."""

    if not isinstance(masks, Mapping) or not masks:
        raise ValueError("fixed C2 clinical M2 masks are required for anatomy-FOV safety")
    if not names:
        raise ValueError("configured C2 clinical ROIs are required for anatomy-FOV safety")
    occupied: dict[str, torch.Tensor] = {}
    used: list[str] = []
    for name in tuple(names):
        label, mask = _resolve_clinical_roi_mask(
            masks, name, occupancy_threshold
        )
        occupied[label] = mask
        used.append(label)
    if not occupied or not any(bool(mask.any()) for mask in occupied.values()):
        raise ValueError("configured C2 clinical ROI union is empty")
    return occupied, tuple(used)


def prepare_clinical_roi_masks(
    masks: Mapping[str, Any] | None,
    names: tuple[str, ...] | list[str] | None,
    source_geometry: SpatialGeometry,
    target_geometry: SpatialGeometry,
    *,
    occupancy_threshold: float = 0.5,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
    after_roi: Callable[[], None] | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, tuple[str, ...]]:
    """Threshold and resample configured clinical ROIs one at a time.

    The source occupancy comparison deliberately precedes the requested cast,
    matching ``resolve_clinical_roi_masks``.  The returned mapping contains
    target-grid float masks in configured order, and the union is the bool OR
    of those masks after applying the same occupancy threshold.  A callback,
    when provided, runs after each completed ROI's source-grid temporaries
    have been released; its failures propagate to the caller.
    """

    if not isinstance(masks, Mapping) or not masks:
        raise ValueError("fixed C2 clinical M2 masks are required for anatomy-FOV safety")
    if not names:
        raise ValueError("configured C2 clinical ROIs are required for anatomy-FOV safety")
    if not isinstance(source_geometry, SpatialGeometry) or not isinstance(
        target_geometry, SpatialGeometry
    ):
        raise TypeError("source_geometry and target_geometry must be SpatialGeometry")
    if after_roi is not None and not callable(after_roi):
        raise TypeError("after_roi must be callable or None")

    # Local import avoids making geometry-pyramid setup part of this module's
    # import-time dependency path while keeping the production resampler exact.
    from src.stage2.pyramid import resample_scalar

    level_rois: dict[str, torch.Tensor] = {}
    used: list[str] = []
    source_union_nonempty = False
    target_union: torch.Tensor | None = None
    for name in tuple(names):
        label, source_occupied = _resolve_clinical_roi_mask(
            masks, name, occupancy_threshold
        )
        source_union_nonempty = source_union_nonempty or bool(
            source_occupied.any()
        )
        source_float = source_occupied.to(dtype=dtype, device=device)
        del source_occupied

        if same_grid(source_geometry, target_geometry):
            level_mask = source_float
        else:
            level_mask = resample_scalar(
                source_float,
                source_geometry,
                target_geometry,
                mode="nearest",
            )
            del source_float

        level_rois[label] = level_mask
        target_occupied = level_mask >= float(occupancy_threshold)
        target_union = (
            target_occupied
            if target_union is None
            else target_union | target_occupied
        )
        used.append(label)
        del level_mask, target_occupied
        if after_roi is not None:
            after_roi()

    if not level_rois or not source_union_nonempty:
        raise ValueError("configured C2 clinical ROI union is empty")
    assert target_union is not None
    return level_rois, target_union, tuple(used)


def resolve_clinical_roi_union(
    masks: Mapping[str, Any] | None,
    names: tuple[str, ...] | list[str] | None,
    *,
    occupancy_threshold: float = 0.5,
) -> tuple[torch.Tensor, tuple[str, ...]]:
    """Return the occupancy union of configured C2 clinical M2 ROIs."""

    resolved, used = resolve_clinical_roi_masks(
        masks, names, occupancy_threshold=occupancy_threshold
    )
    union = None
    for mask in resolved.values():
        union = mask if union is None else union | mask
    assert union is not None
    return union, used


def resolve_fixed_body_mask(masks: Mapping[str, Any] | None) -> tuple[torch.Tensor, str]:
    """Return the fixed C2 External/Body mask for diagnostic logging only."""

    if not isinstance(masks, Mapping) or not masks:
        raise ValueError("fixed C2 External/Body mask is required for anatomy-FOV safety")
    available = {
        str(name): value
        for name, value in masks.items()
        if str(name) not in _EXCLUDED_DOSE_SUPPORT_NAMES
    }
    for name in PREFERRED_BODY_NAMES:
        if name in available:
            return _mask_tensor(available[name], name), name
    raise ValueError(
        "fixed C2 External/Body mask is required for anatomy-FOV safety; "
        f"available={sorted(available)}"
    )


def pull_centers_in_fov(phi_xyz_mm: torch.Tensor, geometry: SpatialGeometry) -> torch.Tensor:
    """Return voxel-center in-FOV support from absolute pull coordinates.

    This is not ``exp_svf`` transform validity. Interpolation-support flood
    during scaling-and-squaring is a sampling-support quantity, not anatomy
    leaving the image FOV.
    """

    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")
    phi = torch.as_tensor(phi_xyz_mm)
    if phi.ndim != 5 or phi.shape[-1] != 3:
        raise ValueError("phi_xyz_mm must have shape N,Z,Y,X,3")
    finite = torch.isfinite(phi).all(dim=-1)
    safe = torch.where(finite.unsqueeze(-1), phi, torch.zeros_like(phi))
    indices = physical_xyz_to_continuous_index_xyz(safe, geometry)
    limits = torch.as_tensor(
        (geometry.shape_zyx[2] - 1, geometry.shape_zyx[1] - 1, geometry.shape_zyx[0] - 1),
        dtype=indices.dtype,
        device=indices.device,
    )
    return finite & ((indices >= 0) & (indices <= limits)).all(dim=-1)


def identity_residual_validity(
    geometry: SpatialGeometry,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return ``(1, Z, Y, X)`` identity-residual in-FOV support on voxel centers."""

    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")
    phi = identity_pull_grid(geometry, batch_size=1, dtype=dtype, device=device)
    return pull_centers_in_fov(phi, geometry)


def _compose_pull_clamped(
    outer_phi_xyz_mm: torch.Tensor,
    inner_phi_xyz_mm: torch.Tensor,
    geometry: SpatialGeometry,
) -> torch.Tensor:
    """Compose absolute pull maps, clamping lookups so destinations stay defined.

    Used only for anatomy-FOV destinations. Jacobian / warp sampling still use
    ``exp_svf`` transform validity and must not be changed here.
    """

    outer = outer_phi_xyz_mm.permute(0, 4, 1, 2, 3)
    indices = physical_xyz_to_continuous_index_xyz(inner_phi_xyz_mm, geometry)
    limits = torch.as_tensor(
        (geometry.shape_zyx[2] - 1, geometry.shape_zyx[1] - 1, geometry.shape_zyx[0] - 1),
        dtype=indices.dtype,
        device=indices.device,
    )
    clamped = torch.minimum(torch.maximum(indices, torch.zeros_like(indices)), limits)
    normalized = continuous_index_xyz_to_normalized_grid_xyz(clamped, geometry.shape_zyx)
    sampled = F.grid_sample(
        outer,
        normalized,
        mode="bilinear",
        padding_mode="border",
        align_corners=ALIGN_CORNERS,
    )
    return sampled.permute(0, 2, 3, 4, 1)


def residual_pull_coordinates_in_fov(
    velocity_xyz_mm: torch.Tensor,
    geometry: SpatialGeometry,
    *,
    squaring_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose the authoritative residual pull and return coordinates/support.

    Scaling-and-squaring here keeps destination coordinates defined at every
    voxel. A body voxel is out of FOV only when its own pull coordinate leaves
    the closed index box ``[0, n-1]``.  The returned candidate validity is the
    exact definition used by the anatomy-FOV safety gate; report-only callers
    should consume it instead of recomputing validity from ``exp_svf``.
    """

    if not isinstance(squaring_steps, int) or isinstance(squaring_steps, bool) or squaring_steps < 0:
        raise ValueError("squaring_steps must be a nonnegative integer")
    velocity = torch.as_tensor(velocity_xyz_mm)
    if velocity.ndim == 4:
        velocity = velocity[None]
    if velocity.ndim != 5 or velocity.shape[1] != 3:
        raise ValueError("velocity_xyz_mm must have shape N,3,Z,Y,X")
    if tuple(velocity.shape[2:]) != geometry.shape_zyx:
        raise ValueError("velocity_xyz_mm must match geometry.shape_zyx")
    if velocity.is_complex() or not bool(torch.isfinite(velocity).all()):
        raise FloatingPointError("residual velocity contains nonfinite or complex values")
    identity = identity_pull_grid(
        geometry,
        batch_size=velocity.shape[0],
        dtype=velocity.dtype,
        device=velocity.device,
    )
    displacement = velocity.permute(0, 2, 3, 4, 1) / (2.0 ** squaring_steps)
    phi = identity + displacement
    for _ in range(squaring_steps):
        phi = _compose_pull_clamped(phi, phi, geometry)
    if not bool(torch.isfinite(phi).all()):
        raise FloatingPointError("residual pull coordinates contain nonfinite values")
    return phi, pull_centers_in_fov(phi, geometry)


def residual_pull_centers_in_fov(
    velocity_xyz_mm: torch.Tensor,
    geometry: SpatialGeometry,
    *,
    squaring_steps: int,
) -> torch.Tensor:
    """Voxel-center support from the authoritative residual composition."""

    _phi, candidate_valid = residual_pull_coordinates_in_fov(
        velocity_xyz_mm,
        geometry,
        squaring_steps=squaring_steps,
    )
    return candidate_valid


def _volume3d(value: torch.Tensor, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if tensor.ndim == 5:
        tensor = tensor[0, 0]
    elif tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.ndim != 3:
        raise ValueError(f"{name} must have a single 3-D volume shape")
    if tensor.is_complex() or not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain only finite real values")
    return tensor


def anatomy_fov_metrics(
    body: torch.Tensor,
    identity_valid: torch.Tensor,
    candidate_valid: torch.Tensor,
    *,
    occupancy_threshold: float = 0.5,
) -> dict[str, Any]:
    """Measure new body OOB relative to identity-residual in-FOV voxels."""

    occupied = _volume3d(body, "body") >= float(occupancy_threshold)
    identity = _volume3d(identity_valid, "identity_valid").to(dtype=torch.bool, device=occupied.device)
    candidate = _volume3d(candidate_valid, "candidate_valid").to(dtype=torch.bool, device=occupied.device)
    if tuple(identity.shape) != tuple(occupied.shape) or tuple(candidate.shape) != tuple(occupied.shape):
        raise ValueError("anatomy-FOV mask and validity shapes must match")
    evaluated = occupied & identity
    new_oob = evaluated & ~candidate
    evaluated_count = int(evaluated.sum().item())
    new_oob_count = int(new_oob.sum().item())
    fraction = (
        float(new_oob_count) / float(evaluated_count) if evaluated_count > 0 else float("nan")
    )
    faces = {
        "z0": int(new_oob[0].sum().item()),
        "zlast": int(new_oob[-1].sum().item()),
        "y0": int(new_oob[:, 0].sum().item()),
        "ylast": int(new_oob[:, -1].sum().item()),
        "x0": int(new_oob[:, :, 0].sum().item()),
        "xlast": int(new_oob[:, :, -1].sum().item()),
    }
    image_face = torch.zeros_like(new_oob, dtype=torch.bool)
    image_face[0] = True
    image_face[-1] = True
    image_face[:, 0] = True
    image_face[:, -1] = True
    image_face[:, :, 0] = True
    image_face[:, :, -1] = True
    new_oob_face_count = int((new_oob & image_face).sum().item())
    return {
        "occupancy_threshold": float(occupancy_threshold),
        "body_count": int(occupied.sum().item()),
        "identity_valid_count": evaluated_count,
        "new_oob_count": new_oob_count,
        "new_oob_fraction": fraction,
        "new_oob_faces": faces,
        "new_oob_face_count": new_oob_face_count,
        "new_oob_interior_count": new_oob_count - new_oob_face_count,
    }


def _metric_count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{label} must be a finite nonnegative integer")
    number = float(value)
    if not math.isfinite(number) or not number.is_integer() or number < 0:
        raise ValueError(f"{label} must be a finite nonnegative integer")
    return int(number)


def _metric_fraction(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{label} must be finite and in [0, 1]")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{label} must be finite and in [0, 1]")
    return number


def _validated_metric_pair(metrics: Mapping[str, Any], label: str) -> tuple[int, int, float]:
    if not isinstance(metrics, Mapping):
        raise ValueError(f"{label} metrics are invalid")
    try:
        evaluated = _metric_count(metrics["identity_valid_count"], f"{label} identity_valid_count")
        count = _metric_count(metrics["new_oob_count"], f"{label} new_oob_count")
        fraction = _metric_fraction(metrics["new_oob_fraction"], f"{label} new_oob_fraction")
    except KeyError as exc:
        raise ValueError(f"{label} metrics are missing {exc.args[0]}") from exc
    if evaluated <= 0:
        raise ValueError(f"{label} support is empty after identity residual")
    if count > evaluated:
        raise ValueError(f"{label} new OOB count exceeds identity-valid support")
    expected_fraction = float(count) / float(evaluated)
    if not math.isclose(fraction, expected_fraction, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(f"{label} count and fraction metrics are inconsistent")
    if "new_oob_interior_count" in metrics and metrics["new_oob_interior_count"] is not None:
        interior = _metric_count(metrics["new_oob_interior_count"], f"{label} new_oob_interior_count")
        if interior > count:
            raise ValueError(f"{label} interior OOB count exceeds new OOB count")
    return evaluated, count, fraction


def _validated_face_partition(
    metrics: Mapping[str, Any],
    label: str,
    total_count: int,
) -> tuple[int, int]:
    try:
        face_count = _metric_count(
            metrics["new_oob_face_count"], f"{label} new_oob_face_count"
        )
        interior_count = _metric_count(
            metrics["new_oob_interior_count"], f"{label} new_oob_interior_count"
        )
    except KeyError as exc:
        raise ValueError(f"{label} metrics are missing {exc.args[0]}") from exc
    if face_count + interior_count != total_count:
        raise ValueError(f"{label} face/interior counts are inconsistent")
    return face_count, interior_count


def anatomy_fov_assessment(
    metrics: Mapping[str, Any],
    config: AnatomyFOVConfig,
    *,
    clinical_fov_boundary_policy: str = CLINICAL_FOV_BOUNDARY_POLICY_STRICT_V1,
) -> tuple[str | None, str | None, bool, str | None]:
    """Assess structural validity and strict-policy exceedance separately.

    Structural and nonfinite metric errors fail closed under every mode. A
    valid threshold exceedance remains in ``would_violate_strict_policy`` and
    ``strict_policy_reason``. Image-face policy waives only per-ROI breaches
    proven to be entirely on image faces. Monitor-report-only policy reports
    all finite union and per-ROI threshold breaches while preserving structural
    and nonfinite validation.
    """
    try:
        if not isinstance(config, AnatomyFOVConfig):
            raise ValueError("anatomy-FOV policy configuration is invalid")
        if type(clinical_fov_boundary_policy) is not str or clinical_fov_boundary_policy not in {
            CLINICAL_FOV_BOUNDARY_POLICY_STRICT_V1,
            CLINICAL_FOV_BOUNDARY_POLICY_IMAGE_FACE_REPORT_ONLY_V1,
            CLINICAL_FOV_BOUNDARY_POLICY_MONITOR_REPORT_ONLY_V1,
        }:
            raise ValueError("unsupported clinical anatomy-FOV boundary policy")
        _evaluated, _count, fraction = _validated_metric_pair(metrics, "clinical anatomy-FOV union")
        per_roi = metrics.get("per_roi", {})
        if not isinstance(per_roi, Mapping):
            raise ValueError("clinical anatomy-FOV per-ROI metrics are invalid")
        validated_rois = {
            str(name): _validated_metric_pair(roi_metrics, f"clinical anatomy-FOV ROI {name}")
            for name, roi_metrics in per_roi.items()
        }
        if clinical_fov_boundary_policy == CLINICAL_FOV_BOUNDARY_POLICY_IMAGE_FACE_REPORT_ONLY_V1:
            for name, roi_metrics in per_roi.items():
                _validated_face_partition(
                    roi_metrics,
                    f"clinical anatomy-FOV ROI {name}",
                    validated_rois[str(name)][1],
                )
    except (TypeError, ValueError, OverflowError) as exc:
        return "failed_anatomy_fov", str(exc), False, None

    strict_reason = None
    enforced_reason = None
    if fraction > float(config.clinical_new_oob_fraction_tolerance):
        strict_reason = "clinical anatomy-FOV union new OOB fraction exceeded tolerance"
        enforced_reason = strict_reason
    else:
        for name, roi_metrics in per_roi.items():
            _evaluated, roi_count, roi_fraction = validated_rois[str(name)]
            boundary_count = int(config.clinical_roi_boundary_new_oob_count_tolerance)
            boundary_fraction = float(config.clinical_roi_boundary_new_oob_fraction_tolerance)
            interior_count = roi_metrics.get("new_oob_interior_count")
            roi_reason = None
            if interior_count is not None and int(interior_count) == 0:
                if roi_count <= boundary_count and roi_fraction <= boundary_fraction:
                    continue
                roi_reason = f"clinical anatomy-FOV boundary loss exceeded limits for {name}"
            elif (
                roi_count > int(config.clinical_roi_new_oob_count_tolerance)
                and roi_fraction > float(config.clinical_roi_new_oob_fraction_tolerance)
            ):
                roi_reason = (
                    "clinical anatomy-FOV loss exceeded count and fraction tolerances "
                    f"for {name}"
                )
            if roi_reason is None:
                continue
            if strict_reason is None:
                strict_reason = roi_reason
            face_only_waiver = (
                clinical_fov_boundary_policy
                == CLINICAL_FOV_BOUNDARY_POLICY_IMAGE_FACE_REPORT_ONLY_V1
                and int(interior_count) == 0
            )
            if not face_only_waiver:
                enforced_reason = roi_reason
                break

    if strict_reason is None:
        return None, None, False, None
    if (config.enforcement_mode == "monitor_report_only"
            or clinical_fov_boundary_policy
            == CLINICAL_FOV_BOUNDARY_POLICY_MONITOR_REPORT_ONLY_V1):
        return None, None, True, strict_reason
    if enforced_reason is None:
        return None, None, True, strict_reason
    return "failed_anatomy_fov", enforced_reason, True, strict_reason


def anatomy_fov_failure(
    metrics: Mapping[str, Any],
    config: AnatomyFOVConfig,
) -> tuple[str | None, str | None]:
    """Return fail-closed status and reason for the configured FOV policy."""

    strict_config = replace(config, enforcement_mode="strict_reject")
    status, reason, _would_violate, _strict_reason = anatomy_fov_assessment(
        metrics, strict_config
    )
    return status, reason


__all__ = [
    "AnatomyFOVConfig",
    "CLINICAL_FOV_BOUNDARY_POLICY_STRICT_V1",
    "CLINICAL_FOV_BOUNDARY_POLICY_IMAGE_FACE_REPORT_ONLY_V1",
    "CLINICAL_FOV_BOUNDARY_POLICY_MONITOR_REPORT_ONLY_V1",
    "PREFERRED_BODY_NAMES",
    "anatomy_fov_failure",
    "anatomy_fov_assessment",
    "anatomy_fov_metrics",
    "configured_clinical_roi_names",
    "identity_residual_validity",
    "prepare_clinical_roi_masks",
    "pull_centers_in_fov",
    "residual_pull_coordinates_in_fov",
    "residual_pull_centers_in_fov",
    "resolve_clinical_roi_union",
    "resolve_clinical_roi_masks",
    "resolve_fixed_body_mask",
]
