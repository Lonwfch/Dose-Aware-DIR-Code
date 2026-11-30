from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from src.config.paths import resolve_project_paths, validate_data_root
from src.intake.case_selection import select_case
from src.intake.case_source import ResolvedCaseSource, resolve_case_source
from src.stage1.artifact_loader import load_stage1_artifacts
from src.stage1.artifact_manifest import load_stage1_manifest
from src.stage1.dose import DoseCollection, DoseComponent, DoseSelectionSpec, resolve_dose_selection
from src.stage1.dose_provenance import (
    DoseSelectionProvenanceError,
    validate_requested_selection_against_manifest,
)
from src.stage1.geometry import same_grid

from .artifact_writer import write_stage1_artifact_bundle
from .canonical import canonicalize_native_case, load_organ_mapping, load_spatial_compatibility
from .loader import load_native_dicom_case
from .reconstruction import ReconstructionError, Task1C3Reconstruction, reconstruct_task1c3
from .registration import read_deformable_registration


def _artifact_refs(manifest) -> dict[str, dict[str, Any]]:
    refs: dict[str, dict[str, Any]] = {}
    for group, values in manifest.volumes.items():
        refs[f"volumes.{group}"] = {"path": values.path, "sha256": values.sha256}
    for dose_id, values in manifest.doses.items():
        for name in ("D1", "D_RS", "C_D_RS"):
            ref = getattr(values, name)
            refs[f"doses.{dose_id}.{name}"] = {"path": ref.path, "sha256": ref.sha256}
    for group, values in manifest.masks.items():
        for organ, ref in values.items():
            refs[f"masks.{group}.{organ}"] = {"path": ref.path, "sha256": ref.sha256}
    return refs


def _direct_selection(reconstruction: Task1C3Reconstruction, selection: DoseSelectionSpec):
    collection = DoseCollection({dose_id: DoseComponent(reconstruction.D1[dose_id], reconstruction.D_RS[dose_id], reconstruction.C_D_RS[dose_id]) for dose_id in reconstruction.D1})
    return resolve_dose_selection(collection, selection)


def _load_optional_dose_selection_provenance(path: Path | None) -> Mapping[str, Any] | None:
    if path is None:
        return None
    try:
        value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"could not read dose-selection provenance {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("dose-selection provenance must be a mapping")
    return value


def _compare(direct: Task1C3Reconstruction, loaded, selection: DoseSelectionSpec) -> dict[str, Any]:
    selected = _direct_selection(direct, selection)
    pairs = {
        "I2": (direct.I2.data, loaded.I2.data),
        "I_RS": (direct.I_RS.data, loaded.I_RS.data),
        "C_I_RS": (direct.C_I_RS.data, loaded.C_I_RS.data),
        "D1": (selected.D1.data, loaded.D1.data),
        "D_RS": (selected.D_RS.data, loaded.D_RS.data),
        "C_D_RS": (selected.C_D_RS.data, loaded.C_D_RS.data),
    }
    for organ in sorted(direct.M2):
        pairs[f"M2.{organ}"] = (direct.M2[organ].data, loaded.M2[organ].data)
    for organ in sorted(direct.M1):
        pairs[f"M1.{organ}"] = (direct.M1[organ].data, loaded.M1[organ].data)
        pairs[f"M_RS.{organ}"] = (direct.M_RS[organ].data, loaded.M_RS[organ].data)
    differences = {
        name: float(np.max(np.abs(np.asarray(left, dtype=float) - np.asarray(right, dtype=float))))
        for name, (left, right) in pairs.items()
    }
    geometry_equal = (
        same_grid(direct.I2.geometry, loaded.I2.geometry)
        and same_grid(direct.I_RS.geometry, loaded.I_RS.geometry)
        and same_grid(direct.C_I_RS.geometry, loaded.C_I_RS.geometry)
        and same_grid(direct.I1.geometry, loaded.D1.geometry)
        and same_grid(direct.I2.geometry, loaded.D_RS.geometry)
        and same_grid(direct.I2.geometry, loaded.C_D_RS.geometry)
        and all(
            same_grid(direct.M1[organ].geometry, loaded.M1[organ].geometry)
            and same_grid(direct.M2[organ].geometry, loaded.M2[organ].geometry)
            and same_grid(direct.M_RS[organ].geometry, loaded.M_RS[organ].geometry)
            for organ in direct.M1
        )
    )
    return {
        "selection": {"aggregation": selection.aggregation, "dose_ids": list(selection.dose_ids)},
        "max_abs_difference": differences,
        "exact_scientific_equality": all(value == 0.0 for value in differences.values()),
        "geometry_equal": geometry_equal,
        "organ_keys_equal": set(direct.M1) == set(loaded.M1) == set(direct.M_RS) == set(loaded.M_RS),
    }

def _close_memmaps(value: Any) -> None:
    """Close read-only npy mappings before Windows temporary trees are removed."""
    if isinstance(value, np.memmap):
        mmap_handle = getattr(value, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()
        return
    if isinstance(value, Mapping):
        for item in value.values():
            _close_memmaps(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _close_memmaps(item)
    elif hasattr(value, "__dict__"):
        for item in vars(value).values():
            _close_memmaps(item)

def _verify_disk_checksums(manifest, bundle_root: Path) -> None:
    for label, reference in _artifact_refs(manifest).items():
        path = bundle_root / Path(*reference["path"].split("/"))
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != reference["sha256"]:
            raise ValueError(f"SHA-256 checksum mismatch for {label}")

def _compare_disk(reconstruction: Task1C3Reconstruction, manifest, bundle_root: Path, selection: DoseSelectionSpec) -> dict[str, Any]:
    """Compare one selection by memory-mapping each written .npy independently."""
    _verify_disk_checksums(manifest, bundle_root)
    def read(ref):
        return np.load(bundle_root / Path(*ref.path.split("/")), mmap_mode="r", allow_pickle=False)
    pairs = {
        "I2": (reconstruction.I2.data, read(manifest.volumes["I2"])),
        "I_RS": (reconstruction.I_RS.data, read(manifest.volumes["I_RS"])),
        "C_I_RS": (reconstruction.C_I_RS.data, read(manifest.volumes["C_I_RS"])),
    }
    for organ, reference in manifest.masks["M2"].items():
        pairs[f"M2.{organ}"] = (reconstruction.M2[organ].data, read(reference))
    for organ, reference in manifest.masks["M1"].items():
        pairs[f"M1.{organ}"] = (reconstruction.M1[organ].data, read(reference))
    for organ, reference in manifest.masks["M_RS"].items():
        pairs[f"M_RS.{organ}"] = (reconstruction.M_RS[organ].data, read(reference))
    dose_arrays = {}
    for field in ("D1", "D_RS", "C_D_RS"):
        refs = [getattr(manifest.doses[dose_id], field) for dose_id in selection.dose_ids]
        loaded_arrays = [read(ref) for ref in refs]
        source_arrays = [getattr(reconstruction, field)[dose_id].data for dose_id in selection.dose_ids]
        if selection.aggregation == "single":
            pairs[field] = (source_arrays[0], loaded_arrays[0])
        else:
            dose_arrays[field] = (source_arrays, loaded_arrays)
    differences = {}
    for name, (left, right) in pairs.items():
        differences[name] = max(float(np.max(np.abs(np.asarray(left[z], dtype=float) - np.asarray(right[z], dtype=float)))) for z in range(left.shape[0]))
    if selection.aggregation == "sum":
        for field, (sources, loaded_arrays) in dose_arrays.items():
            differences[field] = 0.0
            for z in range(sources[0].shape[0]):
                expected = np.array(sources[0][z], copy=True)
                observed = np.array(loaded_arrays[0][z], copy=True)
                for source, loaded in zip(sources[1:], loaded_arrays[1:]):
                    if field == "C_D_RS":
                        np.minimum(expected, source[z], out=expected)
                        np.minimum(observed, loaded[z], out=observed)
                    else:
                        np.add(expected, source[z], out=expected)
                        np.add(observed, loaded[z], out=observed)
                differences[field] = max(
                    differences[field], float(np.max(np.abs(expected - observed)))
                )
    geometry_equal = (
        same_grid(reconstruction.I2.geometry, manifest.fixed_c2)
        and same_grid(reconstruction.I1.geometry, manifest.native_c1)
        and all(same_grid(getattr(reconstruction, field)[dose_id].geometry, manifest.native_c1 if field == "D1" else manifest.fixed_c2) for field in ("D1", "D_RS", "C_D_RS") for dose_id in selection.dose_ids)
    )
    organ_keys_equal = set(reconstruction.M1) == set(manifest.masks["M1"]) and set(reconstruction.M2) == set(manifest.masks["M2"]) and set(reconstruction.M_RS) == set(manifest.masks["M_RS"])
    return {"selection": {"aggregation": selection.aggregation, "dose_ids": list(selection.dose_ids)}, "max_abs_difference": differences, "exact_scientific_equality": all(value == 0.0 for value in differences.values()), "geometry_equal": geometry_equal, "organ_keys_equal": organ_keys_equal, "validation": "disk_mmap"}
def run_task1c4_case(reconstruction: Task1C3Reconstruction, artifact_root: Path, qa_root: Path) -> Path:
    manifest_path = write_stage1_artifact_bundle(reconstruction, artifact_root)
    source = ResolvedCaseSource(reconstruction.case_id, reconstruction.subject_id, "stage1_artifacts", manifest_path, artifact_root, {"stage1_manifest": manifest_path})
    manifest = load_stage1_manifest(manifest_path)
    equivalence: dict[str, Any] = {}
    for dose_id in sorted(reconstruction.D1):
        selection = DoseSelectionSpec("single", (dose_id,))
        try:
            loaded = load_stage1_artifacts(source, selection)
            equivalence[f"single({dose_id})"] = _compare(reconstruction, loaded, selection)
            _close_memmaps(loaded)
        except MemoryError:
            import gc
            gc.collect()
            equivalence[f"single({dose_id})"] = _compare_disk(reconstruction, manifest, artifact_root, selection)
    if len(reconstruction.D1) >= 2:
        record = manifest.provenance.get("dose_selection")
        if isinstance(record, Mapping) and record.get("aggregation") == "sum":
            ids = tuple(record["dose_ids"])
        else:
            ids = tuple(sorted(reconstruction.D1))
        selection = DoseSelectionSpec("sum", ids)
        try:
            validate_requested_selection_against_manifest(
                manifest.provenance,
                selection,
                manifest_dose_ids=manifest.doses,
                artifact_references=manifest.doses,
                canonical_target_geometry=manifest.native_c1,
            )
        except DoseSelectionProvenanceError as exc:
            equivalence[f"sum({','.join(ids)})"] = {
                "status": "blocked",
                "reason": str(exc),
            }
        else:
            try:
                loaded = load_stage1_artifacts(source, selection)
                equivalence[f"sum({','.join(ids)})"] = _compare(reconstruction, loaded, selection)
                _close_memmaps(loaded)
            except MemoryError:
                import gc
                gc.collect()
                equivalence[f"sum({','.join(ids)})"] = _compare_disk(reconstruction, manifest, artifact_root, selection)
    with tempfile.TemporaryDirectory(prefix="task1c4-relocation-") as temp:
        relocated = Path(temp) / "different_name"
        shutil.copytree(artifact_root, relocated)
        relocated_source = ResolvedCaseSource(reconstruction.case_id, reconstruction.subject_id, "stage1_artifacts", relocated / "manifest.yaml", relocated, {"stage1_manifest": relocated / "manifest.yaml"})
        relocation_selection = DoseSelectionSpec("single", (sorted(reconstruction.D1)[0],))
        try:
            relocation_loaded = load_stage1_artifacts(relocated_source, relocation_selection)
            relocation_equivalence = _compare(reconstruction, relocation_loaded, relocation_selection)
            _close_memmaps(relocation_loaded)
        except MemoryError:
            relocation_equivalence = _compare_disk(reconstruction, load_stage1_manifest(relocated / "manifest.yaml"), relocated, relocation_selection)
        relocation_ok = bool(relocation_equivalence["exact_scientific_equality"] and relocation_equivalence["geometry_equal"] and relocation_equivalence["organ_keys_equal"])
    refs = _artifact_refs(manifest)
    summary = {
        "case_id": reconstruction.case_id,
        "schema_version": 2,
        "artifact_root": str(artifact_root.resolve()),
        "artifact_count": len(refs),
        "artifact_bytes": sum((artifact_root / Path(*ref["path"].split("/"))).stat().st_size for ref in refs.values()),
        "artifacts": refs,
        "portable_posix_paths": all("\\" not in ref["path"] and not Path(ref["path"]).is_absolute() for ref in refs.values()),
        "relocation_ok": relocation_ok,
        "relocation_equivalence": relocation_equivalence,
        "dose_ids": sorted(reconstruction.D1),
        "equivalence": equivalence,
        "scientific_provenance_preserved": bool(manifest.provenance.get("task1c3")),
        "fixed_dose_loaded": False,
        "source_type": reconstruction.provenance.source_type,
        "selection_owned_by": "Task1AB resolve_dose_selection",
    }
    qa_root.mkdir(parents=True, exist_ok=True)
    path = qa_root / "qa_summary.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return path

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write and validate Task 1C4 schema-v2 Stage-1 artifacts")
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--organ-mapping", type=Path, required=True)
    parser.add_argument("--spatial-compatibility", type=Path, required=True)
    parser.add_argument(
        "--dose-selection-provenance",
        type=Path,
        help="optional source-attested ordered C1 dose-selection provenance YAML",
    )
    args = parser.parse_args(argv)
    try:
        paths = resolve_project_paths(data_root=args.data_root, results_root=args.results_root)
        validate_data_root(paths)
        selected = select_case(data_root=paths.data_root, case_id=args.case_id)
        source = resolve_case_source(selected.spec, paths.data_root, selected.manifest_path)
        native = load_native_dicom_case(source)
        canonical = canonicalize_native_case(
            native,
            case_id=selected.spec.case_id,
            subject_id=selected.spec.subject_id,
            mapping=load_organ_mapping(args.organ_mapping),
            compatibility=load_spatial_compatibility(args.spatial_compatibility),
            dose_selection_provenance=_load_optional_dose_selection_provenance(
                args.dose_selection_provenance
            ),
        )
        transform = read_deformable_registration(Path(source.inputs["registration"]))
        if transform.registered_frame_of_reference_uid != native.fixed_ct.frame_of_reference_uid:
            raise ReconstructionError("registered DR FrameOfReferenceUID does not match fixed CT")
        reconstruction = reconstruct_task1c3(canonical, transform)
        summary = run_task1c4_case(reconstruction, paths.for_case(selected.spec.case_id).stage1_root, paths.for_case(selected.spec.case_id).stage1_qa("artifact_roundtrip"))
        print(summary)
        return 0
    except (OSError, ValueError, ReconstructionError) as exc:
        print(f"Task 1C4 failed: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
