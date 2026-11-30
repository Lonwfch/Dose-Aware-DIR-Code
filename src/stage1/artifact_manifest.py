from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import Any

import yaml

from src.config.yaml_utils import safe_load_unique

from .geometry import GeometryError, SpatialGeometry


class Stage1ManifestError(ValueError):
    """Raised when a prepared Stage-1 manifest violates its file schema."""


@dataclass(frozen=True)
class ArtifactReference:
    path: str
    sha256: str


@dataclass(frozen=True)
class DoseArtifactReferences:
    D1: ArtifactReference
    D_RS: ArtifactReference
    C_D_RS: ArtifactReference


@dataclass(frozen=True)
class Stage1Manifest:
    schema_version: int
    case_id: str
    subject_id: str
    conventions: Mapping[str, str]
    fixed_c2: SpatialGeometry
    native_c1: SpatialGeometry
    volumes: Mapping[str, ArtifactReference]
    doses: Mapping[str, DoseArtifactReferences]
    masks: Mapping[str, Mapping[str, ArtifactReference]]
    provenance: Mapping[str, Any]


_TOP_LEVEL = frozenset({
    "schema_version", "case_id", "subject_id", "conventions", "geometries",
    "volumes", "doses", "masks", "provenance",
})
_REQUIRED_TOP_LEVEL = _TOP_LEVEL - {"provenance"}
_CONVENTION_KEYS = frozenset({
    "array_axis_order", "physical_axis_order", "coordinate_system",
    "length_unit", "ct_unit", "dose_unit",
})
_GEOMETRY_KEYS = frozenset({
    "shape_zyx", "spacing_xyz_mm", "origin_xyz_mm", "direction_xyz",
    "coordinate_system",
})
_VOLUME_KEYS = frozenset({"I2", "I_RS", "C_I_RS"})
_DOSE_KEYS = frozenset({"D1", "D_RS", "C_D_RS"})
_MASK_GROUP_KEYS = frozenset({"M1", "M2", "M_RS"})
_REF_KEYS = frozenset({"path", "sha256"})
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DOSE_ID = re.compile(r"[A-Za-z0-9_.-]+")


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise Stage1ManifestError(f"{label} must be a mapping")
    return value


def _strict_keys(mapping: Mapping[str, Any], expected: frozenset[str], label: str) -> None:
    unknown = set(mapping).difference(expected)
    missing = expected.difference(mapping)
    if unknown:
        raise Stage1ManifestError(f"Unknown {label} fields: {sorted(unknown)}")
    if missing:
        raise Stage1ManifestError(f"Missing {label} fields: {sorted(missing)}")


def _validate_dose_id(dose_id: Any, label: str) -> None:
    if not isinstance(dose_id, str) or not dose_id or dose_id in {".", ".."} or ".." in dose_id:
        raise Stage1ManifestError(f"{label} must be a safe dose_id")
    if _DOSE_ID.fullmatch(dose_id) is None:
        raise Stage1ManifestError(f"{label} must be a safe dose_id")


def _artifact_reference(value: Any, label: str) -> ArtifactReference:
    mapping = _mapping(value, label)
    _strict_keys(mapping, _REF_KEYS, label)
    path = mapping["path"]
    checksum = mapping["sha256"]
    if not isinstance(path, str) or not path or Path(path).suffix.lower() != ".npy":
        raise Stage1ManifestError(f"{label}.path must name a .npy artifact")
    if "\\" in path:
        raise Stage1ManifestError(f"{label}.path must use portable POSIX separators")
    if not isinstance(checksum, str) or _SHA256.fullmatch(checksum) is None:
        raise Stage1ManifestError(f"{label}.sha256 must be 64 lowercase hexadecimal characters")
    posix_path = PurePosixPath(path)
    windows_path = PureWindowsPath(path)
    if posix_path.is_absolute() or windows_path.is_absolute() or windows_path.anchor or windows_path.drive:
        raise Stage1ManifestError(f"{label}.path must be bundle-relative")
    if any(part == ".." for parsed in (posix_path, windows_path) for part in parsed.parts):
        raise Stage1ManifestError(f"{label}.path cannot contain traversal")
    return ArtifactReference(path=path, sha256=checksum)


def _geometry(value: Any, label: str) -> SpatialGeometry:
    mapping = _mapping(value, label)
    _strict_keys(mapping, frozenset({"shape_zyx", "spacing_xyz_mm", "origin_xyz_mm", "direction_xyz", "coordinate_system"}), label)
    try:
        return SpatialGeometry(
            shape_zyx=tuple(mapping["shape_zyx"]),
            spacing_xyz_mm=tuple(mapping["spacing_xyz_mm"]),
            origin_xyz_mm=tuple(mapping["origin_xyz_mm"]),
            direction_xyz=mapping["direction_xyz"],
            coordinate_system=mapping["coordinate_system"],
        )
    except (GeometryError, TypeError, ValueError) as exc:
        raise Stage1ManifestError(f"Invalid {label} geometry: {exc}") from exc


def load_stage1_manifest(manifest_path: Path) -> Stage1Manifest:
    """Parse and validate one strict version-2 Stage-1 artifact manifest."""
    manifest_path = Path(manifest_path)
    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            raw = safe_load_unique(stream)
    except (OSError, yaml.YAMLError) as exc:
        raise Stage1ManifestError(f"Could not read Stage-1 manifest {manifest_path}: {exc}") from exc
    root = _mapping(raw, "manifest root")
    unknown = set(root).difference(_TOP_LEVEL)
    if unknown:
        raise Stage1ManifestError(f"Unknown manifest fields: {sorted(unknown)}")
    missing = _REQUIRED_TOP_LEVEL.difference(root)
    if missing:
        raise Stage1ManifestError(f"Missing manifest fields: {sorted(missing)}")
    if root["schema_version"] != 2:
        if root["schema_version"] == 1:
            raise Stage1ManifestError("schema_version 1 is superseded; use manifest schema_version 2")
        raise Stage1ManifestError(f"Unsupported schema_version: {root['schema_version']!r}")

    conventions = _mapping(root["conventions"], "conventions")
    _strict_keys(conventions, _CONVENTION_KEYS, "conventions")
    expected_conventions = {
        "array_axis_order": "zyx", "physical_axis_order": "xyz",
        "coordinate_system": "LPS", "length_unit": "mm", "ct_unit": "HU", "dose_unit": "Gy",
    }
    if dict(conventions) != expected_conventions:
        raise Stage1ManifestError("Manifest conventions are not canonical zyx/xyz LPS-mm HU/Gy")

    geometries = _mapping(root["geometries"], "geometries")
    _strict_keys(geometries, frozenset({"fixed_c2", "native_c1"}), "geometries")
    volumes = _mapping(root["volumes"], "volumes")
    _strict_keys(volumes, _VOLUME_KEYS, "volumes")
    volume_refs = {name: _artifact_reference(value, f"volumes.{name}") for name, value in volumes.items()}

    doses_root = _mapping(root["doses"], "doses")
    if not doses_root:
        raise Stage1ManifestError("doses must be a non-empty mapping")
    doses: dict[str, DoseArtifactReferences] = {}
    for dose_id, dose_value in doses_root.items():
        _validate_dose_id(dose_id, "doses key")
        dose_mapping = _mapping(dose_value, f"doses.{dose_id}")
        _strict_keys(dose_mapping, _DOSE_KEYS, f"doses.{dose_id}")
        doses[dose_id] = DoseArtifactReferences(
            D1=_artifact_reference(dose_mapping["D1"], f"doses.{dose_id}.D1"),
            D_RS=_artifact_reference(dose_mapping["D_RS"], f"doses.{dose_id}.D_RS"),
            C_D_RS=_artifact_reference(dose_mapping["C_D_RS"], f"doses.{dose_id}.C_D_RS"),
        )

    masks_root = _mapping(root["masks"], "masks")
    _strict_keys(masks_root, _MASK_GROUP_KEYS, "masks")
    masks: dict[str, Mapping[str, ArtifactReference]] = {}
    for group_name, group in masks_root.items():
        group_mapping = _mapping(group, f"masks.{group_name}")
        if not group_mapping:
            raise Stage1ManifestError(f"masks.{group_name} must be non-empty")
        masks[group_name] = MappingProxyType({
            organ: _artifact_reference(ref, f"masks.{group_name}.{organ}")
            for organ, ref in group_mapping.items()
        })
    provenance = _mapping(root.get("provenance", {}), "provenance")
    if not isinstance(root["case_id"], str) or not root["case_id"]:
        raise Stage1ManifestError("case_id must be a non-empty string")
    if not isinstance(root["subject_id"], str) or not root["subject_id"]:
        raise Stage1ManifestError("subject_id must be a non-empty string")
    return Stage1Manifest(
        schema_version=2,
        case_id=root["case_id"], subject_id=root["subject_id"],
        conventions=MappingProxyType(dict(conventions)),
        fixed_c2=_geometry(geometries["fixed_c2"], "geometries.fixed_c2"),
        native_c1=_geometry(geometries["native_c1"], "geometries.native_c1"),
        volumes=MappingProxyType(volume_refs), doses=MappingProxyType(doses),
        masks=MappingProxyType(masks), provenance=MappingProxyType(dict(provenance)),
    )