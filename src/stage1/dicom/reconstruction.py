from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..geometry import SpatialGeometry, same_grid
from ..types import DOSE_NEGATIVE_TOLERANCE_GY, MaskSet, SpatialVolume
from .canonical import CanonicalNativeCase
from .registration import RayStationPullTransform, RegistrationError


SOURCE_COORDINATE_TOLERANCE = 1e-10
RECONSTRUCTION_CHUNK_SIZE = 131072


class ReconstructionError(ValueError):
    """Raised when Task 1C3 cannot reconstruct a valid fixed-grid baseline."""


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(value))


@dataclass(frozen=True)
class Task1C3Provenance:
    """Registration and sampling decisions retained with the reconstruction."""

    case_id: str
    subject_id: str
    source_type: str
    registration_path: Path
    registration_sop_instance_uid: str
    source_frame_of_reference_uid: str
    registered_frame_of_reference_uid: str
    decisions: Mapping[str, str] = field(default_factory=dict)
    structure_bindings: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    dose_selection_provenance: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        for name in ("case_id", "subject_id", "source_type", "registration_sop_instance_uid", "source_frame_of_reference_uid", "registered_frame_of_reference_uid"):
            if not isinstance(getattr(self, name), str):
                raise ReconstructionError(f"{name} must be a string")
        object.__setattr__(self, "registration_path", Path(self.registration_path).resolve())
        if not isinstance(self.decisions, Mapping):
            raise ReconstructionError("decisions must be a mapping")
        object.__setattr__(self, "decisions", _freeze_mapping(self.decisions))
        if not isinstance(self.structure_bindings, Mapping) or any(
            not isinstance(role, str) or not isinstance(binding, Mapping)
            for role, binding in self.structure_bindings.items()
        ):
            raise ReconstructionError("structure_bindings must map role names to mappings")
        object.__setattr__(
            self,
            "structure_bindings",
            MappingProxyType({role: MappingProxyType(dict(binding)) for role, binding in self.structure_bindings.items()}),
        )
        if self.dose_selection_provenance is not None:
            if not isinstance(self.dose_selection_provenance, Mapping):
                raise ReconstructionError("dose_selection_provenance must be a mapping or None")
            object.__setattr__(self, "dose_selection_provenance", MappingProxyType(dict(self.dose_selection_provenance)))


@dataclass(frozen=True)
class Task1C3Reconstruction:
    """Immutable Task-1C3 moving baseline reconstructed on the fixed C2 grid."""

    case_id: str
    subject_id: str
    I2: SpatialVolume
    M2: MaskSet
    I1: SpatialVolume
    M1: MaskSet
    D1: Mapping[str, SpatialVolume]
    C_D1: Mapping[str, SpatialVolume]
    I_RS: SpatialVolume
    C_I_RS: SpatialVolume
    C_phi_RS: SpatialVolume
    M_RS: Mapping[str, SpatialVolume]
    D_RS: Mapping[str, SpatialVolume]
    C_D_RS: Mapping[str, SpatialVolume]
    transform: RayStationPullTransform
    provenance: Task1C3Provenance

    def __post_init__(self) -> None:
        for name in ("case_id", "subject_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ReconstructionError(f"{name} must be non-empty")
        if not isinstance(self.transform, RayStationPullTransform):
            raise ReconstructionError("transform must be RayStationPullTransform")
        if not isinstance(self.provenance, Task1C3Provenance):
            raise ReconstructionError("provenance must be Task1C3Provenance")
        if (self.case_id, self.subject_id) != (self.provenance.case_id, self.provenance.subject_id):
            raise ReconstructionError("reconstruction provenance must match case identity")
        if not isinstance(self.I2, SpatialVolume) or not isinstance(self.I1, SpatialVolume) or not isinstance(self.M2, MaskSet) or not isinstance(self.M1, MaskSet):
            raise ReconstructionError("I1/I2/M1/M2 have invalid scientific types")
        fixed_grid = self.I2.geometry
        if not same_grid(self.M2.geometry, fixed_grid):
            raise ReconstructionError("M2 must occupy the fixed C2 grid")
        if not same_grid(self.I_RS.geometry, fixed_grid) or not same_grid(self.C_I_RS.geometry, fixed_grid) or not same_grid(self.C_phi_RS.geometry, fixed_grid):
            raise ReconstructionError("reconstructed CT and transform support must occupy the fixed C2 grid")
        if not same_grid(self.M1.geometry, self.I1.geometry):
            raise ReconstructionError("M1 must occupy the native C1 grid")
        for name, values, grid in (("D1", self.D1, self.I1.geometry), ("C_D1", self.C_D1, self.I1.geometry), ("M_RS", self.M_RS, fixed_grid), ("D_RS", self.D_RS, fixed_grid), ("C_D_RS", self.C_D_RS, fixed_grid)):
            if not isinstance(values, Mapping) or not values:
                raise ReconstructionError(f"{name} must be a non-empty mapping")
            copied = {}
            for key, volume in values.items():
                if not isinstance(key, str) or not key or not isinstance(volume, SpatialVolume):
                    raise ReconstructionError(f"{name} contains an invalid entry")
                if not same_grid(volume.geometry, grid):
                    raise ReconstructionError(f"{name}[{key!r}] has incorrect geometry")
                copied[key] = volume
            object.__setattr__(self, name, MappingProxyType(copied))
        if set(self.D1) != set(self.C_D1) or set(self.D1) != set(self.D_RS) or set(self.D1) != set(self.C_D_RS):
            raise ReconstructionError("per-dose mappings must preserve exactly the same dose IDs")
        if set(self.M1) != set(self.M_RS):
            raise ReconstructionError("M1 and M_RS organ keys must match")
        for name, volume in (("C_I_RS", self.C_I_RS), ("C_phi_RS", self.C_phi_RS)):
            if np.any(~np.isfinite(volume.data)) or np.any((volume.data < 0) | (volume.data > 1)):
                raise ReconstructionError(f"{name} must be finite and in [0,1]")
        for name, values in (("C_D1", self.C_D1), ("C_D_RS", self.C_D_RS), ("M_RS", self.M_RS)):
            for key, volume in values.items():
                if np.any(~np.isfinite(volume.data)) or np.any((volume.data < 0) | (volume.data > 1)):
                    raise ReconstructionError(f"{name}[{key!r}] must be finite and in [0,1]")
        for name, values in (("D1", self.D1), ("D_RS", self.D_RS)):
            for key, volume in values.items():
                if np.any(~np.isfinite(volume.data)) or np.any(volume.data < -DOSE_NEGATIVE_TOLERANCE_GY):
                    raise ReconstructionError(f"{name}[{key!r}] must be finite and non-negative")


def _source_coordinates(points_xyz: np.ndarray, geometry: SpatialGeometry) -> np.ndarray:
    local_xyz = (points_xyz - np.asarray(geometry.origin_xyz_mm)) @ geometry.direction_xyz
    coordinates_xyz = local_xyz / np.asarray(geometry.spacing_xyz_mm)
    return coordinates_xyz[:, (2, 1, 0)]


def _interpolator(data: np.ndarray, geometry: SpatialGeometry) -> RegularGridInterpolator:
    z, y, x = (np.arange(size, dtype=float) for size in geometry.shape_zyx)
    return RegularGridInterpolator((z, y, x), data, method="linear", bounds_error=False, fill_value=0.0)


def _validate_source_coordinates(coordinates_zyx: np.ndarray, geometry: SpatialGeometry) -> tuple[np.ndarray, np.ndarray]:
    limits = np.asarray(geometry.shape_zyx, dtype=float) - 1.0
    valid = np.all((coordinates_zyx >= -SOURCE_COORDINATE_TOLERANCE) & (coordinates_zyx <= limits + SOURCE_COORDINATE_TOLERANCE), axis=1)
    clipped = np.clip(coordinates_zyx, 0.0, limits)
    return clipped, valid


def _clip_unit_interval(values: np.ndarray, *, field_name: str) -> np.ndarray:
    if np.any(values < -1e-8) or np.any(values > 1.0 + 1e-8) or np.any(~np.isfinite(values)):
        raise ReconstructionError(f"{field_name} interpolation produced values outside [0,1]")
    return np.clip(values, 0.0, 1.0)


def _sample_fields(
    mapped_xyz: np.ndarray,
    transform_support: np.ndarray,
    source_geometry: SpatialGeometry,
    fields: Mapping[str, tuple[np.ndarray, str]],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Sample all fields from one shared mapped-coordinate stream."""
    flat_points = mapped_xyz.reshape(-1, 3)
    flat_transform_support = transform_support.reshape(-1).astype(bool, copy=False)
    outputs = {name: np.zeros(flat_points.shape[0], dtype=float) for name in fields}
    source_support = np.zeros(flat_points.shape[0], dtype=bool)
    interpolators = {name: _interpolator(data, source_geometry) for name, (data, _) in fields.items()}
    for start in range(0, flat_points.shape[0], RECONSTRUCTION_CHUNK_SIZE):
        stop = min(start + RECONSTRUCTION_CHUNK_SIZE, flat_points.shape[0])
        points = flat_points[start:stop]
        transform_valid = flat_transform_support[start:stop]
        if not np.any(transform_valid):
            continue
        valid_indices = np.flatnonzero(transform_valid)
        coordinates = _source_coordinates(points[valid_indices], source_geometry)
        clipped, source_valid = _validate_source_coordinates(coordinates, source_geometry)
        valid_indices = valid_indices[source_valid]
        if not len(valid_indices):
            continue
        source_support[start + valid_indices] = True
        query = clipped[source_valid]
        for name, (_, kind) in fields.items():
            outputs[name][start + valid_indices] = interpolators[name](query)
    return {name: values.reshape(mapped_xyz.shape[:-1]) for name, values in outputs.items()}, source_support.reshape(mapped_xyz.shape[:-1])


def reconstruct_task1c3(case: CanonicalNativeCase, transform: RayStationPullTransform) -> Task1C3Reconstruction:
    """Apply the approved physical pull transform to native C1 data on C2."""
    if not isinstance(case, CanonicalNativeCase):
        raise ReconstructionError("case must be CanonicalNativeCase")
    if not isinstance(transform, RayStationPullTransform):
        raise ReconstructionError("transform must be RayStationPullTransform")
    fields: dict[str, tuple[np.ndarray, str]] = {"I_RS": (case.moving_ct.data, "ct")}
    for organ, volume in case.moving_masks.items():
        fields[f"M_RS::{organ}"] = (volume.data, "mask")
    for dose_id, volume in case.moving_doses.items():
        fields[f"D_RS::{dose_id}"] = (volume.data, "dose")
        fields[f"C_D_RS::{dose_id}"] = (case.moving_supports[dose_id].data, "coverage")

    # Evaluate one C2 plane at a time. This is mathematically identical to a
    # full-grid evaluation but avoids retaining the large (z,y,x,3) mapped
    # coordinate tensor alongside every sampled scientific field.
    z_size, y_size, x_size = case.fixed_ct.geometry.shape_zyx
    spacing = case.fixed_ct.geometry.spacing_xyz_mm
    direction = case.fixed_ct.geometry.direction_xyz
    origin = np.asarray(case.fixed_ct.geometry.origin_xyz_mm)
    yy, xx = np.meshgrid(
        np.arange(y_size, dtype=float) * spacing[1],
        np.arange(x_size, dtype=float) * spacing[0],
        indexing="ij",
    )
    base = origin + yy[..., None] * direction[:, 1] + xx[..., None] * direction[:, 0]
    sampled = {name: np.empty((z_size, y_size, x_size), dtype=float) for name in fields}
    transform_support = np.empty((z_size, y_size, x_size), dtype=bool)
    source_support = np.empty((z_size, y_size, x_size), dtype=bool)
    for z in range(z_size):
        points = base + (z * spacing[2]) * direction[:, 2]
        try:
            plane, plane_valid = transform.map_points_xyz(points.reshape(-1, 3))
        except RegistrationError as exc:
            raise ReconstructionError(str(exc)) from exc
        plane = plane.reshape(1, y_size, x_size, 3)
        support_plane = plane_valid.reshape(1, y_size, x_size)
        sampled_plane, source_plane = _sample_fields(
            plane, support_plane, case.moving_ct.geometry, fields
        )
        for name in fields:
            sampled[name][z] = sampled_plane[name][0]
        transform_support[z] = support_plane[0]
        source_support[z] = source_plane[0]
    c_phi = SpatialVolume(transform_support.astype(float), case.fixed_ct.geometry)
    c_i = SpatialVolume((transform_support & source_support).astype(float), case.fixed_ct.geometry)
    moving_doses =  {dose_id: SpatialVolume(sampled[f"D_RS::{dose_id}"], case.fixed_ct.geometry) for dose_id in sorted(case.moving_doses)}
    moving_supports = {dose_id: SpatialVolume(_clip_unit_interval(sampled[f"C_D_RS::{dose_id}"] * c_i.data, field_name=f"C_D_RS[{dose_id!r}]"), case.fixed_ct.geometry) for dose_id in sorted(case.moving_doses)}
    moving_masks = {organ: SpatialVolume(_clip_unit_interval(sampled[f"M_RS::{organ}"], field_name=f"M_RS[{organ!r}]"), case.fixed_ct.geometry) for organ in sorted(case.moving_masks)}
    provenance = Task1C3Provenance(
        case_id=case.case_id,
        subject_id=case.subject_id,
        source_type=case.provenance.source_type,
        registration_path=case.provenance.source_paths.get("registration", "registration.dcm"),
        registration_sop_instance_uid=transform.registration_sop_instance_uid,
        source_frame_of_reference_uid=transform.source_frame_of_reference_uid,
        registered_frame_of_reference_uid=transform.registered_frame_of_reference_uid,
        decisions={
            "mapped_coordinates": "one phi_RS physical xyz evaluation reused for CT, dose, support, and masks",
            "ct_interpolation": "linear physical-space interpolation; invalid transform/source support padded to zero",
            "dose_interpolation": "linear direct dose interpolation; no coverage renormalization",
            "dose_support": "linear interpolation of canonical C_D1 multiplied by C_I_RS",
            "mask_interpolation": "linear soft-mask interpolation; invalid source support padded to zero",
            "dose_selection": "deferred; all moving dose IDs retained independently",
            "c_safe": "deferred until explicit dose selection",
        },
        structure_bindings=case.provenance.structure_bindings,
        dose_selection_provenance=case.provenance.dose_selection_provenance,
    )
    return Task1C3Reconstruction(
        case_id=case.case_id,
        subject_id=case.subject_id,
        I2=case.fixed_ct,
        M2=MaskSet(case.fixed_masks),
        I1=case.moving_ct,
        M1=MaskSet(case.moving_masks),
        D1=case.moving_doses,
        C_D1=case.moving_supports,
        I_RS=SpatialVolume(sampled["I_RS"], case.fixed_ct.geometry),
        C_I_RS=c_i,
        C_phi_RS=c_phi,
        M_RS=moving_masks,
        D_RS=moving_doses,
        C_D_RS=moving_supports,
        transform=transform,
        provenance=provenance,
    )

