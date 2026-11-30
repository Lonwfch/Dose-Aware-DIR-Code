from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from skimage.draw import polygon

from ..geometry import SpatialGeometry, same_grid
from ..types import DOSE_NEGATIVE_TOLERANCE_GY, SpatialVolume
from .types import NativeDicomCase, NativeDoseGrid, NativeStructureSet


SLICE_PLANE_TOLERANCE_MM = 0.25
GEOMETRY_TOLERANCE_MM = 1e-6


class CanonicalizationError(ValueError):
    """Raised when native data cannot be canonicalized without guessing."""


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(value))


@dataclass(frozen=True)
class OrganMapping:
    """Explicit raw-ROI to canonical-name mapping for one or both courses."""

    mapping: Mapping[str, str] | None = None
    moving: Mapping[str, str] | None = None
    fixed: Mapping[str, str] | None = None
    path: Path | None = None

    def __post_init__(self) -> None:
        if self.mapping is None and (self.moving is None or self.fixed is None):
            raise ValueError("OrganMapping requires mapping or both moving and fixed mappings")
        for name, values in (("mapping", self.mapping), ("moving", self.moving), ("fixed", self.fixed)):
            if values is not None:
                if not isinstance(values, Mapping) or any(
                    not isinstance(raw, str) or not raw or not isinstance(canonical, str) or not canonical
                    for raw, canonical in values.items()
                ):
                    raise ValueError(f"{name} organ mapping must map non-empty strings")
                if len(set(values.values())) != len(values):
                    raise CanonicalizationError(f"{name} organ mapping contains duplicate canonical names")
                object.__setattr__(self, name, MappingProxyType(dict(values)))
        if self.path is not None:
            object.__setattr__(self, "path", Path(self.path).resolve())

    def for_course(self, course: str) -> Mapping[str, str]:
        if self.mapping is not None:
            return self.mapping
        selected = self.moving if course == "moving" else self.fixed
        assert selected is not None
        return selected


@dataclass(frozen=True)
class SpatialCompatibilityEvidence:
    """Explicit, approved evidence that native object coordinates are comparable."""

    moving_ct_frame_of_reference_uid: str
    fixed_ct_frame_of_reference_uid: str
    moving_dose_frame_of_reference_uids: Mapping[str, str]
    moving_structure_frame_of_reference_uids: tuple[str, ...]
    fixed_structure_frame_of_reference_uids: tuple[str, ...]
    basis: str
    approved: bool = True
    path: Path | None = None

    def __post_init__(self) -> None:
        for name in ("moving_ct_frame_of_reference_uid", "fixed_ct_frame_of_reference_uid", "basis"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be non-empty")
        if self.approved is not True:
            raise ValueError("spatial compatibility evidence approved must be the literal boolean true")
        dose_uids = dict(self.moving_dose_frame_of_reference_uids)
        if any(not isinstance(key, str) or not key or not isinstance(value, str) or not value for key, value in dose_uids.items()):
            raise ValueError("moving dose FrameOfReferenceUID evidence must map non-empty strings")
        object.__setattr__(self, "moving_dose_frame_of_reference_uids", MappingProxyType(dose_uids))
        for name in ("moving_structure_frame_of_reference_uids", "fixed_structure_frame_of_reference_uids"):
            values = tuple(getattr(self, name))
            if any(not isinstance(value, str) or not value for value in values):
                raise ValueError(f"{name} must contain non-empty strings")
            object.__setattr__(self, name, values)
        if self.path is not None:
            object.__setattr__(self, "path", Path(self.path).resolve())

    @classmethod
    def from_native_case(cls, case: NativeDicomCase, *, basis: str, path: Path | None = None):
        return cls(
            moving_ct_frame_of_reference_uid=case.moving_ct.frame_of_reference_uid,
            fixed_ct_frame_of_reference_uid=case.fixed_ct.frame_of_reference_uid,
            moving_dose_frame_of_reference_uids={key: value.frame_of_reference_uid for key, value in case.moving_doses.items()},
            moving_structure_frame_of_reference_uids=case.moving_structures.frame_of_reference_uids,
            fixed_structure_frame_of_reference_uids=case.fixed_structures.frame_of_reference_uids,
            basis=basis, path=path,
        )

    def validate_against(self, case: NativeDicomCase) -> None:
        observed = type(self).from_native_case(case, basis=self.basis)
        if self.moving_ct_frame_of_reference_uid != observed.moving_ct_frame_of_reference_uid:
            raise CanonicalizationError("spatial compatibility evidence does not match observed moving CT FrameOfReferenceUID")
        if self.fixed_ct_frame_of_reference_uid != observed.fixed_ct_frame_of_reference_uid:
            raise CanonicalizationError("spatial compatibility evidence does not match observed fixed CT FrameOfReferenceUID")
        if dict(self.moving_dose_frame_of_reference_uids) != dict(observed.moving_dose_frame_of_reference_uids):
            raise CanonicalizationError("spatial compatibility evidence does not match observed moving dose FrameOfReferenceUIDs")
        if self.moving_structure_frame_of_reference_uids != observed.moving_structure_frame_of_reference_uids:
            raise CanonicalizationError("spatial compatibility evidence does not match observed moving RTSTRUCT FrameOfReferenceUIDs")
        if self.fixed_structure_frame_of_reference_uids != observed.fixed_structure_frame_of_reference_uids:
            raise CanonicalizationError("spatial compatibility evidence does not match observed fixed RTSTRUCT FrameOfReferenceUIDs")


def load_spatial_compatibility(path: Path) -> SpatialCompatibilityEvidence:
    """Load an explicit YAML declaration of approved native-coordinate compatibility."""
    import yaml
    source = Path(path)
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise CanonicalizationError(f"could not read spatial compatibility evidence {source}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise CanonicalizationError("spatial compatibility evidence must be a mapping")
    try:
        return SpatialCompatibilityEvidence(
            moving_ct_frame_of_reference_uid=raw["moving_ct_frame_of_reference_uid"],
            fixed_ct_frame_of_reference_uid=raw["fixed_ct_frame_of_reference_uid"],
            moving_dose_frame_of_reference_uids=raw["moving_doses"],
            moving_structure_frame_of_reference_uids=tuple(raw["moving_structures"]),
            fixed_structure_frame_of_reference_uids=tuple(raw["fixed_structures"]),
            basis=raw["basis"], approved=raw.get("approved"), path=source,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CanonicalizationError(f"invalid spatial compatibility evidence {source}: {exc}") from exc


def load_organ_mapping(path: Path) -> OrganMapping:
    """Load an explicit YAML mapping with separate moving/fixed sections."""
    import yaml

    source = Path(path)
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise CanonicalizationError(f"could not read organ mapping {source}: {exc}") from exc
    if not isinstance(raw, Mapping) or set(raw) != {"moving", "fixed"}:
        raise CanonicalizationError("organ mapping must contain exactly moving and fixed mappings")
    try:
        return OrganMapping(moving=raw["moving"], fixed=raw["fixed"], path=source)
    except ValueError as exc:
        raise CanonicalizationError(str(exc)) from exc


@dataclass(frozen=True)
class CanonicalProvenance:
    case_id: str
    subject_id: str
    source_type: str
    organ_mapping_path: Path | None
    spatial_compatibility_basis: str = ""
    spatial_compatibility_path: Path | None = None
    decisions: Mapping[str, str] = field(default_factory=dict)
    dose_reports: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    source_paths: Mapping[str, str] = field(default_factory=dict)
    structure_bindings: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    dose_selection_provenance: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        for name in ("case_id", "subject_id", "source_type"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be non-empty")
        if self.organ_mapping_path is not None:
            object.__setattr__(self, "organ_mapping_path", Path(self.organ_mapping_path).resolve())
        if self.spatial_compatibility_path is not None:
            object.__setattr__(self, "spatial_compatibility_path", Path(self.spatial_compatibility_path).resolve())
        object.__setattr__(self, "decisions", _freeze_mapping(self.decisions))
        object.__setattr__(self, "dose_reports", MappingProxyType(dict(self.dose_reports)))
        object.__setattr__(self, "source_paths", _freeze_mapping(self.source_paths))
        if not isinstance(self.structure_bindings, Mapping) or any(
            not isinstance(role, str) or not isinstance(binding, Mapping)
            for role, binding in self.structure_bindings.items()
        ):
            raise ValueError("structure_bindings must map role names to mappings")
        object.__setattr__(
            self,
            "structure_bindings",
            MappingProxyType({role: MappingProxyType(dict(binding)) for role, binding in self.structure_bindings.items()}),
        )
        if self.dose_selection_provenance is not None:
            if not isinstance(self.dose_selection_provenance, Mapping):
                raise ValueError("dose_selection_provenance must be a mapping or None")
            object.__setattr__(self, "dose_selection_provenance", MappingProxyType(dict(self.dose_selection_provenance)))
        object.__setattr__(self, "warnings", tuple(self.warnings))


@dataclass(frozen=True)
class CanonicalNativeCase:
    """Task-1C1b native-data intermediate on separate C1/C2 anatomy grids."""

    case_id: str
    subject_id: str
    moving_ct: SpatialVolume
    fixed_ct: SpatialVolume
    moving_doses: Mapping[str, SpatialVolume]
    moving_supports: Mapping[str, SpatialVolume]
    moving_masks: Mapping[str, SpatialVolume]
    fixed_masks: Mapping[str, SpatialVolume]
    moving_structure_metadata: tuple[Mapping[str, Any], ...]
    fixed_structure_metadata: tuple[Mapping[str, Any], ...]
    provenance: CanonicalProvenance

    def __post_init__(self) -> None:
        if not isinstance(self.moving_ct, SpatialVolume) or not isinstance(self.fixed_ct, SpatialVolume):
            raise ValueError("moving_ct and fixed_ct must be SpatialVolume objects")
        if not isinstance(self.provenance, CanonicalProvenance):
            raise ValueError("provenance must be CanonicalProvenance")
        if (self.case_id, self.subject_id) != (self.provenance.case_id, self.provenance.subject_id):
            raise ValueError("canonical provenance must match case identity")
        moving_grid = self.moving_ct.geometry
        fixed_grid = self.fixed_ct.geometry
        for field_name, values, grid in (
            ("moving_doses", self.moving_doses, moving_grid),
            ("moving_supports", self.moving_supports, moving_grid),
            ("moving_masks", self.moving_masks, moving_grid),
            ("fixed_masks", self.fixed_masks, fixed_grid),
        ):
            if not isinstance(values, Mapping) or not values:
                raise ValueError(f"{field_name} must be a non-empty mapping")
            copied = {}
            for key, volume in values.items():
                if not isinstance(key, str) or not key or not isinstance(volume, SpatialVolume):
                    raise ValueError(f"{field_name} contains an invalid entry")
                if not same_grid(volume.geometry, grid):
                    raise ValueError(f"{field_name}[{key!r}] must occupy its canonical course grid")
                copied[key] = volume
            object.__setattr__(self, field_name, MappingProxyType(copied))
        for dose_id, volume in self.moving_doses.items():
            if np.any(volume.data < -DOSE_NEGATIVE_TOLERANCE_GY):
                raise ValueError(f"canonical dose {dose_id!r} is meaningfully negative")
            support = self.moving_supports[dose_id]
            if np.any(support.data < 0) or np.any(support.data > 1):
                raise ValueError(f"canonical dose support {dose_id!r} must be binary [0,1]")
        object.__setattr__(self, "moving_structure_metadata", tuple(MappingProxyType(dict(item)) for item in self.moving_structure_metadata))
        object.__setattr__(self, "fixed_structure_metadata", tuple(MappingProxyType(dict(item)) for item in self.fixed_structure_metadata))


def _source_axes(dose: NativeDoseGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    geometry = dose.geometry
    frame_origins = np.asarray(geometry.frame_origins_xyz_mm, dtype=float)
    z_direction = geometry.direction_xyz[:, 2]
    z_axis = (frame_origins - frame_origins[0]) @ z_direction
    data = dose.data
    if z_axis[0] > z_axis[-1]:
        z_axis = z_axis[::-1]
        data = data[::-1, :, :]
    y_axis = np.arange(geometry.rows, dtype=float) * geometry.pixel_spacing[0]
    x_axis = np.arange(geometry.columns, dtype=float) * geometry.pixel_spacing[1]
    return z_axis, y_axis, x_axis, data


def resample_native_dose(dose: NativeDoseGrid, target_geometry: SpatialGeometry) -> tuple[SpatialVolume, SpatialVolume, dict[str, Any]]:
    """Resample one native dose to a target grid in physical LPS coordinates."""
    z_axis, y_axis, x_axis, source_data = _source_axes(dose)
    source_origin = np.asarray(dose.geometry.frame_origins_xyz_mm[0], dtype=float)
    source_direction = dose.geometry.direction_xyz
    source_x, source_y, source_z = source_direction[:, 0], source_direction[:, 1], source_direction[:, 2]
    interpolator = RegularGridInterpolator((z_axis, y_axis, x_axis), source_data, method="linear", bounds_error=False, fill_value=0.0)
    target_origin = np.asarray(target_geometry.origin_xyz_mm, dtype=float)
    target_direction = target_geometry.direction_xyz
    target_x, target_y, target_z = target_direction[:, 0], target_direction[:, 1], target_direction[:, 2]
    z_size, y_size, x_size = target_geometry.shape_zyx
    yy, xx = np.meshgrid(
        np.arange(y_size, dtype=float) * target_geometry.spacing_xyz_mm[1],
        np.arange(x_size, dtype=float) * target_geometry.spacing_xyz_mm[0],
        indexing="ij",
    )
    output = np.zeros(target_geometry.shape_zyx, dtype=float)
    support = np.zeros(target_geometry.shape_zyx, dtype=float)
    source_min = np.asarray((z_axis[0], y_axis[0], x_axis[0]), dtype=float)
    source_max = np.asarray((z_axis[-1], y_axis[-1], x_axis[-1]), dtype=float)
    for z_index in range(z_size):
        physical = target_origin + yy[..., None] * target_y + xx[..., None] * target_x + (z_index * target_geometry.spacing_xyz_mm[2]) * target_z
        delta = (physical - source_origin).reshape(-1, 3)
        coordinates = np.column_stack((delta @ source_z, delta @ source_y, delta @ source_x))
        valid = np.all((coordinates >= source_min - GEOMETRY_TOLERANCE_MM) & (coordinates <= source_max + GEOMETRY_TOLERANCE_MM), axis=1)
        valid = valid.reshape(y_size, x_size)
        clipped = np.clip(coordinates, source_min, source_max)
        output[z_index] = interpolator(clipped).reshape(y_size, x_size)
        output[z_index][~valid] = 0.0
        support[z_index][valid] = 1.0
    overlap = bool(np.any(support))
    if not overlap:
        raise CanonicalizationError(f"dose {dose.source_path} has zero physical overlap with target grid")
    if float(np.max(dose.data)) > 0 and not np.any(np.abs(output) > DOSE_NEGATIVE_TOLERANCE_GY):
        raise CanonicalizationError(f"dose {dose.source_path} resampled to a completely empty target")
    if np.any(output < -DOSE_NEGATIVE_TOLERANCE_GY):
        raise CanonicalizationError(f"dose {dose.source_path} produced meaningfully negative interpolated values")
    report = {
        "native_shape_zyx": list(dose.data.shape),
        "canonical_shape_zyx": list(target_geometry.shape_zyx),
        "native_max_gy": float(np.max(dose.data)),
        "canonical_max_gy": float(np.max(output)),
        "support_fraction": float(np.mean(support)),
        "physical_overlap": overlap,
        "finite_nonnegative": bool(np.all(np.isfinite(output)) and np.all(output >= -DOSE_NEGATIVE_TOLERANCE_GY)),
    }
    return SpatialVolume(output, target_geometry), SpatialVolume(support, target_geometry), report


def _contour_record(number: int, raw_name: str, canonical_name: str | None, contours: tuple[Any, ...], excluded: list[str], mask_voxels: int | None = None) -> Mapping[str, Any]:
    points = [contour.points_xyz_mm for contour in contours]
    all_points = np.concatenate(points, axis=0) if points else None
    return MappingProxyType({
        "roi_number": number,
        "raw_roi_name": raw_name,
        "canonical_name": canonical_name,
        "contour_count": len(contours),
        "contour_types": tuple(contour.geometric_type.upper() for contour in contours),
        "contour_point_count": sum(len(point) for point in points),
        "contour_bounding_box_xyz_mm": None if all_points is None else [all_points.min(axis=0).tolist(), all_points.max(axis=0).tolist()],
        "excluded_contour_types": tuple(excluded),
        "mask_voxel_count": mask_voxels,
    })


def rasterize_structure_set(structures: NativeStructureSet, target_geometry: SpatialGeometry, mapping: OrganMapping) -> tuple[Mapping[str, SpatialVolume], tuple[Mapping[str, Any], ...], tuple[str, ...]]:
    """Rasterize only explicitly mapped closed physical contours on one CT grid."""
    raw_mapping = mapping.for_course("moving")
    arrays: dict[str, np.ndarray] = {}
    records: list[Mapping[str, Any]] = []
    warnings: list[str] = []
    configured_canonical = set(raw_mapping.values())
    seen_canonical: set[str] = set()
    normal = target_geometry.direction_xyz[:, 2]
    origin = np.asarray(target_geometry.origin_xyz_mm, dtype=float)
    spacing = np.asarray(target_geometry.spacing_xyz_mm, dtype=float)
    z_size, y_size, x_size = target_geometry.shape_zyx
    for number, roi in structures.rois.items():
        canonical = raw_mapping.get(roi.roi_name)
        closed_contours = []
        excluded_types: list[str] = []
        for contour in roi.contours:
            contour_type = contour.geometric_type.upper()
            if contour_type in {"CLOSED_PLANAR", "CLOSEDPLANAR_XOR"}:
                closed_contours.append(contour)
            else:
                excluded_types.append(contour_type)
        if canonical is None:
            if closed_contours:
                warnings.append(f"unmapped volumetric ROI {roi.roi_name!r} (number {number}) preserved but excluded")
            records.append(_contour_record(number, roi.roi_name, None, roi.contours, excluded_types))
            continue
        if canonical in seen_canonical:
            raise CanonicalizationError(f"duplicate raw ROIs map to canonical organ {canonical!r}")
        seen_canonical.add(canonical)
        arrays[canonical] = np.zeros(target_geometry.shape_zyx, dtype=float)
        for contour in closed_contours:
            points = contour.points_xyz_mm
            centroid = np.mean(points, axis=0)
            plane_distances = np.abs((points - centroid) @ normal)
            if float(np.max(plane_distances)) > SLICE_PLANE_TOLERANCE_MM:
                raise CanonicalizationError(f"ROI {roi.roi_name!r} contour is not planar within {SLICE_PLANE_TOLERANCE_MM:g} mm")
            continuous = (centroid - origin) @ target_geometry.direction_xyz / spacing
            slice_coordinate = float(continuous[2])
            slice_index = int(round(slice_coordinate))
            if slice_index < 0 or slice_index >= z_size or abs(slice_coordinate - slice_index) * spacing[2] > SLICE_PLANE_TOLERANCE_MM:
                raise CanonicalizationError(f"ROI {roi.roi_name!r} contour does not lie on a valid CT slice plane")
            indices = (points - origin) @ target_geometry.direction_xyz / spacing
            x_coordinates, y_coordinates = indices[:, 0], indices[:, 1]
            margin_x = GEOMETRY_TOLERANCE_MM / spacing[0]
            margin_y = GEOMETRY_TOLERANCE_MM / spacing[1]
            if np.any(x_coordinates < -margin_x) or np.any(x_coordinates > x_size - 1 + margin_x) or np.any(y_coordinates < -margin_y) or np.any(y_coordinates > y_size - 1 + margin_y):
                raise CanonicalizationError(f"ROI {roi.roi_name!r} contour is materially outside the target CT field of view")
            if len(points) < 3:
                raise CanonicalizationError(f"closed ROI {roi.roi_name!r} contour requires at least three points")
            rows, columns = polygon(y_coordinates, x_coordinates, shape=(y_size, x_size))
            if contour.geometric_type.upper() == "CLOSEDPLANAR_XOR":
                arrays[canonical][slice_index, rows, columns] = 1.0 - arrays[canonical][slice_index, rows, columns]
            else:
                arrays[canonical][slice_index, rows, columns] = 1.0
        records.append(_contour_record(number, roi.roi_name, canonical, roi.contours, excluded_types, int(np.count_nonzero(arrays[canonical]))))
    missing = configured_canonical - seen_canonical
    if missing:
        raise CanonicalizationError(f"configured canonical ROIs are missing: {sorted(missing)}")
    volumes = {name: SpatialVolume(array, target_geometry) for name, array in arrays.items()}
    return MappingProxyType(volumes), tuple(records), tuple(warnings)


def _rasterize_course(structures: NativeStructureSet, target_geometry: SpatialGeometry, mapping: OrganMapping, course: str):
    selected = OrganMapping(mapping=mapping.for_course(course))
    return rasterize_structure_set(structures, target_geometry, selected)


def canonicalize_native_case(
    case: NativeDicomCase,
    *,
    case_id: str,
    subject_id: str,
    mapping: OrganMapping,
    compatibility: SpatialCompatibilityEvidence | None = None,
    dose_selection_provenance: Mapping[str, Any] | None = None,
) -> CanonicalNativeCase:
    """Build Task-1C1b canonical native data without registration or CaseInputs."""
    if compatibility is None:
        raise CanonicalizationError("explicit spatial compatibility evidence is required before canonicalization")
    compatibility.validate_against(case)
    moving_masks, moving_metadata, moving_warnings = _rasterize_course(case.moving_structures, case.moving_ct.volume.geometry, mapping, "moving")
    fixed_masks, fixed_metadata, fixed_warnings = _rasterize_course(case.fixed_structures, case.fixed_ct.volume.geometry, mapping, "fixed")
    moving_doses: dict[str, SpatialVolume] = {}
    moving_supports: dict[str, SpatialVolume] = {}
    dose_reports: dict[str, Mapping[str, Any]] = {}
    for dose_id in sorted(case.moving_doses):
        dose, support, report = resample_native_dose(case.moving_doses[dose_id], case.moving_ct.volume.geometry)
        moving_doses[dose_id] = dose
        moving_supports[dose_id] = support
        dose_reports[dose_id] = MappingProxyType(dict(report))
    provenance = CanonicalProvenance(
        case_id=case_id, subject_id=subject_id, source_type="dicom_raystation", organ_mapping_path=mapping.path,
        spatial_compatibility_basis=compatibility.basis, spatial_compatibility_path=compatibility.path,
        decisions={"dose_grid": "independent physical-space trilinear interpolation onto native C1 CT grid", "dose_support": "binary valid-native-interpolation support", "rtstruct": "closed planar contours only; no between-slice interpolation"},
        dose_reports=dose_reports,
        warnings=tuple(moving_warnings + fixed_warnings),
        source_paths={"moving_ct": str(case.moving_ct.source_path), "fixed_ct": str(case.fixed_ct.source_path), "moving_structures": str(case.moving_structures.source_path), "fixed_structures": str(case.fixed_structures.source_path), "registration": str(case.registration_path)},
        structure_bindings={
            "moving": {
                "source_path": str(case.moving_structures.source_path),
                "sop_instance_uid": case.moving_structures.sop_instance_uid,
                "frame_of_reference_uids": list(case.moving_structures.frame_of_reference_uids),
            },
            "fixed": {
                "source_path": str(case.fixed_structures.source_path),
                "sop_instance_uid": case.fixed_structures.sop_instance_uid,
                "frame_of_reference_uids": list(case.fixed_structures.frame_of_reference_uids),
            },
        },
        dose_selection_provenance=dose_selection_provenance,
    )
    return CanonicalNativeCase(
        case_id=case_id, subject_id=subject_id, moving_ct=case.moving_ct.volume, fixed_ct=case.fixed_ct.volume,
        moving_doses=moving_doses, moving_supports=moving_supports, moving_masks=moving_masks, fixed_masks=fixed_masks,
        moving_structure_metadata=moving_metadata, fixed_structure_metadata=fixed_metadata, provenance=provenance,
    )
