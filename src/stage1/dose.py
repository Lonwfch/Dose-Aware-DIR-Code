from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

import numpy as np

from .geometry import same_grid
from .types import SpatialVolume


class DoseSelectionError(ValueError):
    """Raised when dose components or explicit selection violate the contract."""


_DOSE_ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")


def _validate_dose_id(dose_id: object, label: str = "dose_id") -> None:
    if not isinstance(dose_id, str) or not dose_id:
        raise DoseSelectionError(f"{label} must be a non-empty identifier")
    if dose_id in {".", ".."} or ".." in dose_id:
        raise DoseSelectionError(f"{label} cannot contain path traversal")
    if _DOSE_ID_PATTERN.fullmatch(dose_id) is None:
        raise DoseSelectionError(
            f"{label} must contain only letters, numbers, underscore, hyphen, and period"
        )


@dataclass(frozen=True)
class DoseSelectionSpec:
    aggregation: Literal["single", "sum"]
    dose_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.aggregation not in {"single", "sum"}:
            raise DoseSelectionError("aggregation must be exactly 'single' or 'sum'")
        if isinstance(self.dose_ids, (str, bytes)):
            raise DoseSelectionError("dose_ids must be a sequence")
        ids = tuple(self.dose_ids)
        if not ids:
            raise DoseSelectionError("dose_ids must be non-empty")
        for dose_id in ids:
            _validate_dose_id(dose_id)
        if len(set(ids)) != len(ids):
            raise DoseSelectionError("dose_ids must not contain duplicates")
        if self.aggregation == "single" and len(ids) != 1:
            raise DoseSelectionError("single aggregation requires exactly one dose_id")
        if self.aggregation == "sum" and len(ids) < 2:
            raise DoseSelectionError("sum aggregation requires at least two dose_ids")
        object.__setattr__(self, "dose_ids", ids)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "DoseSelectionSpec":
        if not isinstance(value, Mapping):
            raise DoseSelectionError("dose selection must be a mapping")
        unknown = set(value).difference({"aggregation", "dose_ids"})
        missing = {"aggregation", "dose_ids"}.difference(value)
        if unknown:
            raise DoseSelectionError(f"Unknown dose selection fields: {sorted(unknown)}")
        if missing:
            raise DoseSelectionError(f"Missing dose selection fields: {sorted(missing)}")
        ids = value["dose_ids"]
        if isinstance(ids, (str, bytes)) or not isinstance(ids, (list, tuple)):
            raise DoseSelectionError("dose_ids must be a sequence")
        return cls(aggregation=value["aggregation"], dose_ids=tuple(ids))


@dataclass(frozen=True)
class DoseComponent:
    D1: SpatialVolume
    D_RS: SpatialVolume
    C_D_RS: SpatialVolume

    def __post_init__(self) -> None:
        if not all(isinstance(value, SpatialVolume) for value in (self.D1, self.D_RS, self.C_D_RS)):
            raise DoseSelectionError("dose component fields must be SpatialVolume objects")
        if not same_grid(self.D_RS.geometry, self.C_D_RS.geometry):
            raise DoseSelectionError("D_RS and C_D_RS must share the fixed C2 grid")


@dataclass(frozen=True)
class DoseCollection:
    components: Mapping[str, DoseComponent]
    _native_geometry: object = field(init=False, repr=False)
    _fixed_geometry: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.components, Mapping) or not self.components:
            raise DoseSelectionError("DoseCollection must contain at least one component")
        copied: dict[str, DoseComponent] = {}
        for dose_id, component in self.components.items():
            _validate_dose_id(dose_id)
            if not isinstance(component, DoseComponent):
                raise DoseSelectionError("DoseCollection values must be DoseComponent objects")
            copied[dose_id] = component
        native_geometry = next(iter(copied.values())).D1.geometry
        fixed_geometry = next(iter(copied.values())).D_RS.geometry
        for dose_id, component in copied.items():
            if not same_grid(component.D1.geometry, native_geometry):
                raise DoseSelectionError(f"D1 grid mismatch for dose_id={dose_id}")
            if not same_grid(component.D_RS.geometry, fixed_geometry):
                raise DoseSelectionError(f"D_RS grid mismatch for dose_id={dose_id}")
            if not same_grid(component.C_D_RS.geometry, fixed_geometry):
                raise DoseSelectionError(f"C_D_RS grid mismatch for dose_id={dose_id}")
        object.__setattr__(self, "components", MappingProxyType(copied))
        object.__setattr__(self, "_native_geometry", native_geometry)
        object.__setattr__(self, "_fixed_geometry", fixed_geometry)


@dataclass(frozen=True)
class SelectedDose:
    D1: SpatialVolume
    D_RS: SpatialVolume
    C_D_RS: SpatialVolume
    aggregation: Literal["single", "sum"]
    dose_ids: tuple[str, ...]


def resolve_dose_selection(
    collection: DoseCollection,
    selection: DoseSelectionSpec,
) -> SelectedDose:
    if not isinstance(collection, DoseCollection):
        raise DoseSelectionError("collection must be a DoseCollection")
    if not isinstance(selection, DoseSelectionSpec):
        raise DoseSelectionError("selection must be a DoseSelectionSpec")
    missing = [dose_id for dose_id in selection.dose_ids if dose_id not in collection.components]
    if missing:
        raise DoseSelectionError(f"Unknown dose_id(s): {missing}")
    selected = [collection.components[dose_id] for dose_id in selection.dose_ids]
    if selection.aggregation == "single":
        component = selected[0]
        return SelectedDose(component.D1, component.D_RS, component.C_D_RS, selection.aggregation, selection.dose_ids)
    d1 = np.add.reduce([component.D1.data for component in selected])
    d_rs = np.add.reduce([component.D_RS.data for component in selected])
    coverage = np.minimum.reduce([component.C_D_RS.data for component in selected])
    return SelectedDose(
        SpatialVolume(d1, selected[0].D1.geometry),
        SpatialVolume(d_rs, selected[0].D_RS.geometry),
        SpatialVolume(coverage, selected[0].C_D_RS.geometry),
        selection.aggregation,
        selection.dose_ids,
    )