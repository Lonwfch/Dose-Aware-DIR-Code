from __future__ import annotations

import hashlib
import os
import re
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.intake.case_source import ResolvedCaseSource
from src.stage1.artifact_loader import load_stage1_artifacts
from src.stage1.artifact_manifest import load_stage1_manifest
from src.stage1.dose import DoseSelectionSpec, _validate_dose_id
from src.stage1.dose_provenance import (
    DoseSelectionProvenanceError,
    bind_artifact_hashes,
    validate_dose_selection_provenance,
)
from src.stage1.geometry import SpatialGeometry
from src.stage1.dicom.reconstruction import ReconstructionError, Task1C3Reconstruction
from src.stage1.dicom.rtstruct import read_rt_structure_set
from src.runtime.paths import _is_reparse_point, assert_no_reparse_in_chain
from src.runtime.errors import RuntimeGuardError


class ArtifactWriterError(ValueError):
    """Raised when a schema-v2 artifact bundle cannot be safely published."""


_CONVENTIONS = {
    "array_axis_order": "zyx", "physical_axis_order": "xyz", "coordinate_system": "LPS",
    "length_unit": "mm", "ct_unit": "HU", "dose_unit": "Gy",
}


def _safe_token(value: str, label: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip(".-")[:48] or "key"
    return f"{slug}-{digest}"


def _geometry_mapping(geometry: SpatialGeometry) -> dict[str, Any]:
    return {
        "shape_zyx": list(geometry.shape_zyx),
        "spacing_xyz_mm": list(geometry.spacing_xyz_mm),
        "origin_xyz_mm": list(geometry.origin_xyz_mm),
        "direction_xyz": geometry.direction_xyz.tolist(),
        "coordinate_system": geometry.coordinate_system,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _write_array(path: Path, array: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    source = np.asarray(array)
    mapped = np.lib.format.open_memmap(
        path, mode="w+", dtype=source.dtype, shape=source.shape, fortran_order=False
    )
    try:
        np.copyto(mapped, source, casting="no")
        mapped.flush()
    finally:
        del mapped
    return _sha256_file(path)

def _reference(temp_root: Path, relative_path: str, array: np.ndarray) -> dict[str, str]:
    path = temp_root / Path(*relative_path.split("/"))
    return {"path": relative_path, "sha256": _write_array(path, array)}


def _validate_reconstruction(reconstruction: Task1C3Reconstruction) -> None:
    if not isinstance(reconstruction, Task1C3Reconstruction):
        raise ArtifactWriterError("reconstruction must be Task1C3Reconstruction")
    dose_ids = set(reconstruction.D1)
    if dose_ids != set(reconstruction.D_RS) or dose_ids != set(reconstruction.C_D_RS):
        raise ArtifactWriterError("all dose mappings must preserve identical dose IDs")
    for dose_id in sorted(dose_ids):
        try:
            _validate_dose_id(dose_id, "dose_id")
        except Exception as exc:
            raise ArtifactWriterError(str(exc)) from exc
    if set(reconstruction.M1) != set(reconstruction.M_RS):
        raise ArtifactWriterError("M1 and M_RS organ keys must match")


def _manifest(reconstruction: Task1C3Reconstruction, refs: dict[str, Any]) -> dict[str, Any]:
    p = reconstruction.provenance
    provenance = {
        "source_type": p.source_type,
        "task1c3": {
            "registration_path": str(p.registration_path),
            "registration_sop_instance_uid": p.registration_sop_instance_uid,
            "source_frame_of_reference_uid": p.source_frame_of_reference_uid,
            "registered_frame_of_reference_uid": p.registered_frame_of_reference_uid,
            "decisions": dict(p.decisions),
        },
        "transport": {"writer": "task1c4", "schema_version": 2},
    }
    if p.structure_bindings:
        bindings: dict[str, Any] = {"schema_version": 1}
        for role in ("moving", "fixed"):
            raw = p.structure_bindings.get(role)
            if not isinstance(raw, Mapping):
                raise ArtifactWriterError(f"missing RTSTRUCT binding for {role}")
            try:
                source_path = Path(raw["source_path"]).expanduser().absolute()
                assert_no_reparse_in_chain(source_path, f"RTSTRUCT binding for {role}")
                source_path = source_path.resolve(strict=True)
                sop_instance_uid = raw["sop_instance_uid"]
                frame_uids = tuple(raw["frame_of_reference_uids"])
            except (KeyError, OSError, TypeError, ValueError, RuntimeGuardError) as exc:
                raise ArtifactWriterError(f"invalid RTSTRUCT binding for {role}") from exc
            if (
                not source_path.is_file()
                or _is_reparse_point(source_path)
                or not isinstance(sop_instance_uid, str)
                or not sop_instance_uid
            ):
                raise ArtifactWriterError(f"invalid RTSTRUCT binding for {role}")
            if not frame_uids or any(not isinstance(value, str) or not value for value in frame_uids):
                raise ArtifactWriterError(f"invalid RTSTRUCT binding for {role}")
            try:
                observed = read_rt_structure_set(source_path)
            except Exception as exc:
                raise ArtifactWriterError(f"could not inspect RTSTRUCT binding for {role}") from exc
            if (
                observed.sop_instance_uid != sop_instance_uid
                or tuple(observed.frame_of_reference_uids) != frame_uids
            ):
                raise ArtifactWriterError(f"RTSTRUCT binding changed before artifact publication for {role}")
            bindings[role] = {
                "source_path": str(source_path),
                "sha256": _sha256_file(source_path),
                "sop_instance_uid": sop_instance_uid,
                "frame_of_reference_uids": list(frame_uids),
            }
        provenance["rtstruct_binding"] = bindings
    if p.dose_selection_provenance is None:
        # A multi-dose Stage-1 bundle may retain every component, but it is not
        # allowed to imply that an arbitrary caller may sum them.  The
        # explicit deferred record makes that boundary visible in new bundles;
        # the loader still accepts legacy single-dose requests.
        provenance["dose_selection"] = {
            "schema_version": 1,
            "state": "deferred",
            "available_dose_ids": sorted(refs["doses"]),
        }
    else:
        try:
            bound = bind_artifact_hashes(p.dose_selection_provenance, refs["doses"])
            provenance["dose_selection"] = validate_dose_selection_provenance(
                bound,
                manifest_dose_ids=refs["doses"],
                artifact_references=refs["doses"],
                canonical_target_geometry=reconstruction.I1.geometry,
            )
        except DoseSelectionProvenanceError as exc:
            raise ArtifactWriterError(
                f"invalid dose-selection provenance: {exc}"
            ) from exc
    return {
        "schema_version": 2,
        "case_id": reconstruction.case_id,
        "subject_id": reconstruction.subject_id,
        "conventions": dict(_CONVENTIONS),
        "geometries": {"fixed_c2": _geometry_mapping(reconstruction.I2.geometry), "native_c1": _geometry_mapping(reconstruction.I1.geometry)},
        "volumes": refs["volumes"],
        "doses": refs["doses"],
        "masks": refs["masks"],
        "provenance": provenance,
    }


def _self_validate(bundle: Path, reconstruction: Task1C3Reconstruction) -> None:
    """Validate schema, hashes, and representative values without duplicating the full bundle in RAM."""
    manifest_path = bundle / "manifest.yaml"
    if not manifest_path.is_file():
        manifest_path = bundle / "stage1_manifest.yaml"
    manifest = load_stage1_manifest(manifest_path)
    for reference in list(manifest.volumes.values()):
        path = bundle / Path(*reference.path.split("/"))
        if _sha256_file(path) != reference.sha256:
            raise ArtifactWriterError(f"self-validation checksum failed for {reference.path}")
    for values in manifest.doses.values():
        for reference in (values.D1, values.D_RS, values.C_D_RS):
            path = bundle / Path(*reference.path.split("/"))
            if _sha256_file(path) != reference.sha256:
                raise ArtifactWriterError(f"self-validation checksum failed for {reference.path}")
    for group in manifest.masks.values():
        for reference in group.values():
            path = bundle / Path(*reference.path.split("/"))
            if _sha256_file(path) != reference.sha256:
                raise ArtifactWriterError(f"self-validation checksum failed for {reference.path}")
    if manifest.schema_version != 2:
        raise ArtifactWriterError("self-validation did not produce schema_version 2")
    total_bytes = sum(path.stat().st_size for path in bundle.rglob("*.npy"))
    if total_bytes <= 1_000_000_000:
        source = ResolvedCaseSource(reconstruction.case_id, reconstruction.subject_id, "stage1_artifacts", manifest_path, bundle, {"stage1_manifest": manifest_path})
        for dose_id in sorted(reconstruction.D1):
            load_stage1_artifacts(source, DoseSelectionSpec("single", (dose_id,)))
        if len(reconstruction.D1) >= 2:
            record = manifest.provenance.get("dose_selection")
            if isinstance(record, Mapping) and record.get("aggregation") == "sum":
                selection = DoseSelectionSpec("sum", tuple(record["dose_ids"]))
                load_stage1_artifacts(source, selection)

def write_stage1_artifact_bundle(reconstruction: Task1C3Reconstruction, destination: Path) -> Path:
    """Write and atomically publish a schema-v2 bundle accepted by the real loader."""
    _validate_reconstruction(reconstruction)
    destination = Path(destination).expanduser().resolve()
    preserved_qa = None
    if destination.exists():
        children = list(destination.iterdir())
        if len(children) != 1 or children[0].name != "qa" or not children[0].is_dir():
            raise ArtifactWriterError(f"artifact destination already exists: {destination}")
        preserved_qa = children[0]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}.tmp-{uuid.uuid4().hex}"
    refs: dict[str, Any] = {"volumes": {}, "doses": {}, "masks": {"M1": {}, "M2": {}, "M_RS": {}}}
    try:
        refs["volumes"]["I2"] = _reference(temporary, "volumes/I2.npy", reconstruction.I2.data)
        refs["volumes"]["I_RS"] = _reference(temporary, "volumes/I_RS.npy", reconstruction.I_RS.data)
        refs["volumes"]["C_I_RS"] = _reference(temporary, "volumes/C_I_RS.npy", reconstruction.C_I_RS.data)
        for dose_id in sorted(reconstruction.D1):
            token = _safe_token(dose_id, "dose_id")
            refs["doses"][dose_id] = {
                "D1": _reference(temporary, f"doses/{token}/D1.npy", reconstruction.D1[dose_id].data),
                "D_RS": _reference(temporary, f"doses/{token}/D_RS.npy", reconstruction.D_RS[dose_id].data),
                "C_D_RS": _reference(temporary, f"doses/{token}/C_D_RS.npy", reconstruction.C_D_RS[dose_id].data),
            }
        for group, values in (("M1", reconstruction.M1), ("M2", reconstruction.M2), ("M_RS", reconstruction.M_RS)):
            for organ in sorted(values):
                token = _safe_token(organ, "organ")
                refs["masks"][group][organ] = _reference(temporary, f"masks/{group}/{token}.npy", values[organ].data)
        temporary.mkdir(parents=True, exist_ok=True)
        manifest = _manifest(reconstruction, refs)
        manifest_path = temporary / "manifest.yaml"
        manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
        _self_validate(temporary, reconstruction)
        if preserved_qa is None:
            os.replace(temporary, destination)
        else:
            qa_backup = destination.parent / f".{destination.name}.qa-{uuid.uuid4().hex}"
            preserved_qa.rename(qa_backup)
            destination.rmdir()
            try:
                os.replace(temporary, destination)
                qa_backup.rename(destination / "qa")
            except Exception:
                if destination.exists():
                    shutil.rmtree(destination, ignore_errors=True)
                destination.mkdir(parents=True, exist_ok=True)
                if qa_backup.exists():
                    qa_backup.rename(destination / "qa")
                raise
        return destination / "manifest.yaml"
    except ArtifactWriterError:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
        raise
    except Exception as exc:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
        raise ArtifactWriterError(f"artifact write failure ({type(exc).__name__}): {exc!r}") from exc
