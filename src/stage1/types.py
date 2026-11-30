from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable

import numpy as np

from .geometry import SpatialGeometry, _immutable_array_copy, same_grid


DOSE_NEGATIVE_TOLERANCE_GY = 1e-6
"""Maximum tiny negative dose roundoff accepted, in canonical Gy."""


@dataclass(frozen=True)
class SpatialVolume:
    """A read-only numeric 3-D array bound to one canonical geometry."""

    data: np.ndarray
    geometry: SpatialGeometry

    def __post_init__(self) -> None:
        if not isinstance(self.geometry, SpatialGeometry):
            raise ValueError("geometry must be a SpatialGeometry")
        array = self.data if isinstance(self.data, np.memmap) else np.asarray(self.data)
        if array.ndim != 3:
            raise ValueError("SpatialVolume data must be 3-D")
        if array.shape != self.geometry.shape_zyx:
            raise ValueError("SpatialVolume data shape must match geometry.shape_zyx")
        if not np.issubdtype(array.dtype, np.number):
            raise ValueError("SpatialVolume data must be numeric")
        if np.iscomplexobj(array):
            raise ValueError("SpatialVolume data must be real-valued; complex arrays are unsupported")
        object.__setattr__(self, "data", _immutable_array_copy(array))


@dataclass(frozen=True)
class MaskSet(Mapping[str, SpatialVolume]):
    """Immutable semantic organ-name to mask-volume mapping."""

    masks: Mapping[str, SpatialVolume]
    _geometry: SpatialGeometry = field(init=False, repr=False)
    after_field_validation: InitVar[Callable[[], None] | None] = field(
        default=None, kw_only=True
    )

    def __post_init__(
        self, after_field_validation: Callable[[], None] | None
    ) -> None:
        if not isinstance(self.masks, Mapping) or not self.masks:
            raise ValueError("MaskSet must be a non-empty mapping")
        copied: dict[str, SpatialVolume] = {}
        for name, volume in self.masks.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("mask organ names must be non-empty strings")
            if not isinstance(volume, SpatialVolume):
                raise ValueError("MaskSet values must be SpatialVolume objects")
            array = _numeric_array(volume, f"mask {name!r}")
            if np.any(array < 0) or np.any(array > 1):
                raise ValueError("mask values must be in [0, 1]")
            copied[name] = volume
            if after_field_validation is not None:
                after_field_validation()
        geometry = next(iter(copied.values())).geometry
        if any(not same_grid(volume.geometry, geometry) for volume in copied.values()):
            raise ValueError("all masks in a MaskSet must share one geometry")
        object.__setattr__(self, "masks", MappingProxyType(copied))
        object.__setattr__(self, "_geometry", geometry)

    @property
    def geometry(self) -> SpatialGeometry:
        return self._geometry

    def __getitem__(self, key: str) -> SpatialVolume:
        return self.masks[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.masks)

    def __len__(self) -> int:
        return len(self.masks)


@dataclass(frozen=True)
class Stage1Provenance:
    """Canonical scientific conventions and prepared-artifact provenance."""

    case_id: str
    subject_id: str
    source_type: str
    coordinate_system: str = "LPS"
    array_axis_order: str = "zyx"
    ct_unit: str = "HU"
    dose_unit: str = "Gy"
    manifest_path: Path | None = None
    artifact_sha256: Mapping[str, str] = field(default_factory=dict)
    manifest_provenance: Mapping[str, Any] = field(default_factory=dict)
    dose_aggregation: str | None = None
    selected_dose_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("case_id", "subject_id", "source_type"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field_name} must be a non-empty string")
        if self.coordinate_system != "LPS":
            raise ValueError("coordinate_system must be LPS")
        if self.array_axis_order != "zyx":
            raise ValueError("array_axis_order must be zyx")
        if self.ct_unit != "HU":
            raise ValueError("ct_unit must be HU")
        if self.dose_unit != "Gy":
            raise ValueError("dose_unit must be Gy")
        if self.manifest_path is not None:
            object.__setattr__(self, "manifest_path", Path(self.manifest_path).resolve())
        if not isinstance(self.artifact_sha256, Mapping):
            raise ValueError("artifact_sha256 must be a mapping")
        object.__setattr__(self, "artifact_sha256", MappingProxyType(dict(self.artifact_sha256)))
        if not isinstance(self.manifest_provenance, Mapping):
            raise ValueError("manifest_provenance must be a mapping")
        object.__setattr__(self, "manifest_provenance", MappingProxyType(dict(self.manifest_provenance)))
        if self.dose_aggregation not in {None, "single", "sum"}:
            raise ValueError("dose_aggregation must be single, sum, or None")
        selected_ids = tuple(self.selected_dose_ids)
        if len(set(selected_ids)) != len(selected_ids):
            raise ValueError("selected_dose_ids must not contain duplicates")
        object.__setattr__(self, "selected_dose_ids", selected_ids)


def _numeric_array(volume: SpatialVolume, field_name: str) -> np.ndarray:
    array = volume.data
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{field_name} must contain numeric values")
    if np.iscomplexobj(array):
        raise ValueError(f"{field_name} must be real-valued; complex arrays are unsupported")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{field_name} must contain finite values")
    return array


def _validate_ct(volume: SpatialVolume, field_name: str) -> None:
    _numeric_array(volume, field_name)


def _validate_dose(volume: SpatialVolume, field_name: str) -> None:
    try:
        array = _numeric_array(volume, field_name)
    except ValueError as exc:
        raise ValueError(f"{field_name} dose must contain finite real numeric values") from exc
    if np.any(array < -DOSE_NEGATIVE_TOLERANCE_GY):
        raise ValueError(
            f"{field_name} dose must be non-negative beyond "
            f"{DOSE_NEGATIVE_TOLERANCE_GY:g} Gy roundoff tolerance"
        )


def _validate_coverage(volume: SpatialVolume, field_name: str) -> None:
    try:
        array = _numeric_array(volume, field_name)
    except ValueError as exc:
        raise ValueError(f"{field_name} coverage must contain finite real numeric values") from exc
    if np.any(array < 0) or np.any(array > 1):
        raise ValueError(f"{field_name} coverage must be in [0, 1]")


@dataclass(frozen=True)
class CaseInputs:
    """Canonical Stage-1 boundary consumed by later spatial-transform work."""

    case_id: str
    subject_id: str
    source_type: str
    provenance: Stage1Provenance
    I2: SpatialVolume
    M2: MaskSet
    D1: SpatialVolume
    M1: MaskSet
    I_RS: SpatialVolume
    D_RS: SpatialVolume
    M_RS: MaskSet
    C_I_RS: SpatialVolume
    C_D_RS: SpatialVolume
    # Run-local, opt-in modeled-dose binding. Never serialized into Stage-1.
    dose_extension_runtime: Any | None = None
    after_field_validation: InitVar[Callable[[], None] | None] = field(
        default=None, kw_only=True
    )

    def __post_init__(
        self, after_field_validation: Callable[[], None] | None
    ) -> None:
        for field_name in ("case_id", "subject_id", "source_type"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field_name} must be a non-empty string")
        if not isinstance(self.provenance, Stage1Provenance):
            raise ValueError("provenance must be Stage1Provenance")
        if (self.provenance.case_id, self.provenance.subject_id, self.provenance.source_type) != (
            self.case_id,
            self.subject_id,
            self.source_type,
        ):
            raise ValueError("provenance must match CaseInputs identity")

        volumes = (self.I2, self.D1, self.I_RS, self.D_RS, self.C_I_RS, self.C_D_RS)
        if any(not isinstance(volume, SpatialVolume) for volume in volumes):
            raise ValueError("scientific image fields must be SpatialVolume objects")
        if not isinstance(self.M2, MaskSet) or not isinstance(self.M1, MaskSet) or not isinstance(self.M_RS, MaskSet):
            raise ValueError("scientific mask fields must be MaskSet objects")

        for volume, validator, field_name in (
            (self.I2, _validate_ct, "I2 CT"),
            (self.I_RS, _validate_ct, "I_RS CT"),
            (self.D1, _validate_dose, "D1"),
            (self.D_RS, _validate_dose, "D_RS"),
            (self.C_I_RS, _validate_coverage, "C_I_RS"),
            (self.C_D_RS, _validate_coverage, "C_D_RS"),
        ):
            validator(volume, field_name)
            if after_field_validation is not None:
                after_field_validation()

        fixed_grid = self.I2.geometry
        fixed_fields = (
            ("M2", self.M2.geometry),
            ("I_RS", self.I_RS.geometry),
            ("D_RS", self.D_RS.geometry),
            ("M_RS", self.M_RS.geometry),
            ("C_I_RS", self.C_I_RS.geometry),
            ("C_D_RS", self.C_D_RS.geometry),
        )
        for field_name, geometry in fixed_fields:
            if not same_grid(fixed_grid, geometry):
                raise ValueError(f"{field_name} must occupy the fixed C2 grid")

        if not same_grid(self.D1.geometry, self.M1.geometry):
            raise ValueError("D1 and M1 must share the native C1 grid")
        if set(self.M1) != set(self.M_RS):
            raise ValueError("M1 and M_RS organ keys must match")
        if not set(self.M1).intersection(self.M2):
            raise ValueError("M1 and M2 must have at least one organ overlap")
