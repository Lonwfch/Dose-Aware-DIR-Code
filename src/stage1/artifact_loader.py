from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Callable

import numpy as np

from src.intake.case_source import ResolvedCaseSource
from src.config.identity import identities_match

from .artifact_manifest import Stage1ManifestError, load_stage1_manifest
from .dose import DoseCollection, DoseComponent, DoseSelectionError, DoseSelectionSpec, resolve_dose_selection
from .dose_provenance import (
    DoseSelectionProvenanceError,
    validate_requested_selection_against_manifest,
)
from .types import CaseInputs, MaskSet, Stage1Provenance, SpatialVolume


class Stage1ArtifactError(ValueError):
    """Raised when a prepared Stage-1 artifact cannot be safely loaded."""
@dataclass(frozen=True)
class ArrayMetadata:
    path: Path
    sha256: str
    shape_zyx: tuple[int, ...]
    dtype: np.dtype


@dataclass(frozen=True)
class Stage1ArtifactMetadata:
    case_id: str
    subject_id: str
    source_type: str
    manifest_path: Path
    fixed_c2: object
    native_c1: object
    volumes: MappingProxyType
    doses: MappingProxyType
    masks: MappingProxyType
    selected_dose_ids: tuple[str, ...]
    dose_aggregation: str
    manifest_provenance: MappingProxyType

    @property
    def organ_names(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.masks.get("M1", {})) | set(self.masks.get("M2", {})) | set(self.masks.get("M_RS", {}))))


def _safe_artifact_path(bundle_root: Path, relative_path: str, label: str) -> Path:
    candidate = (bundle_root / relative_path).resolve()
    try:
        candidate.relative_to(bundle_root)
    except ValueError as exc:
        raise Stage1ArtifactError(f"{label} resolves outside artifact bundle: {candidate}") from exc
    if not candidate.is_file():
        raise Stage1ArtifactError(f"Missing artifact file for {label}: {candidate}")
    return candidate


def _stream_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_npy_metadata(path: Path, label: str) -> tuple[tuple[int, ...], np.dtype]:
    try:
        with path.open("rb") as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise Stage1ArtifactError(f"Unsupported .npy header version for {label}: {version}")
    except (OSError, ValueError, EOFError) as exc:
        raise Stage1ArtifactError(f"Could not inspect {label} .npy header: {exc}") from exc
    dtype = np.dtype(dtype)
    if dtype.hasobject:
        raise Stage1ArtifactError(f"{label} must be a numeric NumPy array, not an object/pickle array")
    return tuple(int(value) for value in shape), dtype


def _array_metadata(bundle_root: Path, reference, label: str) -> ArrayMetadata:
    path = _safe_artifact_path(bundle_root, reference.path, label)
    digest = _stream_sha256(path)
    if digest != reference.sha256:
        raise Stage1ArtifactError(f"SHA-256 checksum mismatch for {label}: expected {reference.sha256}, found {digest}")
    shape, dtype = _read_npy_metadata(path, label)
    return ArrayMetadata(path, reference.sha256, shape, dtype)


def _load_array(bundle_root: Path, reference, label: str) -> tuple[np.ndarray, str]:
    path = _safe_artifact_path(bundle_root, reference.path, label)
    digest = _stream_sha256(path)
    if digest != reference.sha256:
        raise Stage1ArtifactError(f"SHA-256 checksum mismatch for {label}: expected {reference.sha256}, found {digest}")
    try:
        array = np.load(path, allow_pickle=False, mmap_mode="r")
    except (OSError, ValueError) as exc:
        raise Stage1ArtifactError(f"Could not safely load {label} with NumPy: {exc}") from exc
    if not isinstance(array, np.ndarray) or array.dtype == object:
        raise Stage1ArtifactError(f"{label} must be a numeric NumPy array, not an object/pickle array")
    return array, reference.sha256


def inspect_stage1_artifacts(source: ResolvedCaseSource, dose_selection: DoseSelectionSpec) -> Stage1ArtifactMetadata:
    """Validate Stage-1 artifact metadata without materializing array values."""
    if not isinstance(dose_selection, DoseSelectionSpec):
        raise Stage1ArtifactError("dose_selection must be a DoseSelectionSpec")
    if not isinstance(source, ResolvedCaseSource) or source.source_type != "stage1_artifacts":
        raise Stage1ArtifactError("metadata inspection requires a stage1_artifacts ResolvedCaseSource")
    try:
        manifest_path = Path(source.inputs["stage1_manifest"]).resolve()
        manifest = load_stage1_manifest(manifest_path)
    except (KeyError, TypeError, ValueError, Stage1ManifestError) as exc:
        raise Stage1ArtifactError(str(exc)) from exc
    if not identities_match(manifest.case_id, source.case_id) or not identities_match(
        manifest.subject_id, source.subject_id
    ):
        raise Stage1ArtifactError("manifest identity does not match resolved source")
    if not dose_selection.dose_ids or any(dose_id not in manifest.doses for dose_id in dose_selection.dose_ids):
        raise Stage1ArtifactError(f"unknown dose selection: {dose_selection.dose_ids}")
    if dose_selection.aggregation not in {"single", "sum"}:
        raise Stage1ArtifactError(f"unsupported dose aggregation: {dose_selection.aggregation}")
    try:
        validate_requested_selection_against_manifest(
            manifest.provenance,
            dose_selection,
            manifest_dose_ids=manifest.doses,
            artifact_references=manifest.doses,
            canonical_target_geometry=manifest.native_c1,
        )
    except DoseSelectionProvenanceError as exc:
        raise Stage1ArtifactError(str(exc)) from exc
    bundle_root = manifest_path.parent
    volumes = {name: _array_metadata(bundle_root, ref, f"volumes.{name}") for name, ref in manifest.volumes.items()}
    doses = {dose_id: MappingProxyType({field: _array_metadata(bundle_root, getattr(refs, field), f"doses.{dose_id}.{field}") for field in ("D1", "D_RS", "C_D_RS")}) for dose_id, refs in manifest.doses.items()}
    masks = {group: MappingProxyType({organ: _array_metadata(bundle_root, ref, f"masks.{group}.{organ}") for organ, ref in refs.items()}) for group, refs in manifest.masks.items()}
    for name in ("I2", "I_RS", "C_I_RS"):
        if volumes[name].shape_zyx != manifest.fixed_c2.shape_zyx:
            raise Stage1ArtifactError(f"volumes.{name} shape {volumes[name].shape_zyx} does not match fixed_c2 geometry {manifest.fixed_c2.shape_zyx}")
    for dose_id, refs in doses.items():
        if refs["D1"].shape_zyx != manifest.native_c1.shape_zyx:
            raise Stage1ArtifactError(f"doses.{dose_id}.D1 shape does not match native_c1 geometry")
        for field in ("D_RS", "C_D_RS"):
            if refs[field].shape_zyx != manifest.fixed_c2.shape_zyx:
                raise Stage1ArtifactError(f"doses.{dose_id}.{field} shape does not match fixed_c2 geometry")
    for group, refs in masks.items():
        expected = manifest.native_c1.shape_zyx if group == "M1" else manifest.fixed_c2.shape_zyx
        for organ, ref in refs.items():
            if ref.shape_zyx != expected:
                raise Stage1ArtifactError(f"masks.{group}.{organ} shape {ref.shape_zyx} does not match expected geometry {expected}")
    return Stage1ArtifactMetadata(manifest.case_id, manifest.subject_id, source.source_type, manifest_path, manifest.fixed_c2, manifest.native_c1, MappingProxyType(volumes), MappingProxyType(doses), MappingProxyType(masks), tuple(dose_selection.dose_ids), dose_selection.aggregation, MappingProxyType(dict(manifest.provenance)))

def load_stage1_artifacts(
    source: ResolvedCaseSource,
    dose_selection: DoseSelectionSpec | None = None,
    *,
    after_validation: Callable[[], None] | None = None,
    after_field_validation: Callable[[], None] | None = None,
) -> CaseInputs:
    """Load a v2 canonical package using an explicit dose selection."""
    if dose_selection is None:
        raise Stage1ArtifactError("dose_selection is required; no automatic dose selection is allowed")
    if not isinstance(dose_selection, DoseSelectionSpec):
        raise Stage1ArtifactError("dose_selection must be a DoseSelectionSpec")
    if not isinstance(source, ResolvedCaseSource):
        raise Stage1ArtifactError("source must be a ResolvedCaseSource")
    if source.source_type != "stage1_artifacts":
        raise Stage1ArtifactError(
            f"stage1_artifacts loader requires source_type='stage1_artifacts', found {source.source_type!r}"
        )
    try:
        manifest_path = Path(source.inputs["stage1_manifest"]).resolve()
    except (KeyError, TypeError, ValueError) as exc:
        raise Stage1ArtifactError("ResolvedCaseSource lacks stage1_manifest") from exc
    bundle_root = manifest_path.parent
    try:
        manifest = load_stage1_manifest(manifest_path)
    except Stage1ManifestError as exc:
        raise Stage1ArtifactError(str(exc)) from exc
    if not identities_match(manifest.case_id, source.case_id):
        raise Stage1ArtifactError(
            f"Manifest case_id {manifest.case_id!r} does not match source case_id {source.case_id!r}"
        )
    if not identities_match(manifest.subject_id, source.subject_id):
        raise Stage1ArtifactError(
            f"Manifest subject_id {manifest.subject_id!r} does not match source subject_id {source.subject_id!r}"
        )
    try:
        validate_requested_selection_against_manifest(
            manifest.provenance,
            dose_selection,
            manifest_dose_ids=manifest.doses,
            artifact_references=manifest.doses,
            canonical_target_geometry=manifest.native_c1,
        )
    except DoseSelectionProvenanceError as exc:
        raise Stage1ArtifactError(str(exc)) from exc

    fingerprints: dict[str, str] = {}
    arrays: dict[str, np.ndarray] = {}
    for name, reference in manifest.volumes.items():
        arrays[name], fingerprints[name] = _load_array(bundle_root, reference, f"volumes.{name}")

    dose_arrays: dict[str, dict[str, np.ndarray]] = {}
    for dose_id, references in manifest.doses.items():
        dose_arrays[dose_id] = {}
        for field_name, reference in (("D1", references.D1), ("D_RS", references.D_RS), ("C_D_RS", references.C_D_RS)):
            label = f"doses.{dose_id}.{field_name}"
            dose_arrays[dose_id][field_name], fingerprints[label] = _load_array(bundle_root, reference, label)

    mask_arrays: dict[str, dict[str, np.ndarray]] = {}
    for group_name, group in manifest.masks.items():
        mask_arrays[group_name] = {}
        for organ, reference in group.items():
            label = f"masks.{group_name}.{organ}"
            mask_arrays[group_name][organ], fingerprints[label] = _load_array(bundle_root, reference, label)

    try:
        volumes = {
            "I2": SpatialVolume(arrays["I2"], manifest.fixed_c2),
            "I_RS": SpatialVolume(arrays["I_RS"], manifest.fixed_c2),
            "C_I_RS": SpatialVolume(arrays["C_I_RS"], manifest.fixed_c2),
        }
        dose_collection = DoseCollection({
            dose_id: DoseComponent(
                SpatialVolume(values["D1"], manifest.native_c1),
                SpatialVolume(values["D_RS"], manifest.fixed_c2),
                SpatialVolume(values["C_D_RS"], manifest.fixed_c2),
            )
            for dose_id, values in dose_arrays.items()
        })
        if after_validation is not None:
            after_validation()
        selected = resolve_dose_selection(dose_collection, dose_selection)
        masks = {}
        for group, values, geometry in (
            ("M1", mask_arrays["M1"], manifest.native_c1),
            ("M2", mask_arrays["M2"], manifest.fixed_c2),
            ("M_RS", mask_arrays["M_RS"], manifest.fixed_c2),
        ):
            masks[group] = MaskSet(
                {
                    organ: SpatialVolume(array, geometry)
                    for organ, array in values.items()
                },
                after_field_validation=after_field_validation,
            )
            if after_validation is not None:
                after_validation()
        provenance = Stage1Provenance(
            case_id=manifest.case_id,
            subject_id=manifest.subject_id,
            source_type=source.source_type,
            manifest_path=manifest_path,
            artifact_sha256=fingerprints,
            manifest_provenance=manifest.provenance,
            dose_aggregation=selected.aggregation,
            selected_dose_ids=selected.dose_ids,
        )
        result = CaseInputs(
            case_id=manifest.case_id, subject_id=manifest.subject_id, source_type=source.source_type,
            provenance=provenance, I2=volumes["I2"], M2=masks["M2"], D1=selected.D1,
            M1=masks["M1"], I_RS=volumes["I_RS"], D_RS=selected.D_RS, M_RS=masks["M_RS"],
            C_I_RS=volumes["C_I_RS"], C_D_RS=selected.C_D_RS,
            after_field_validation=after_field_validation,
        )
        if after_validation is not None:
            after_validation()
        return result
    except DoseSelectionError as exc:
        raise Stage1ArtifactError(str(exc)) from exc
