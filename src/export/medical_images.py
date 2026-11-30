"""Permanent Slicer-compatible exports for completed Stage-2 runs.

The exporter is deliberately downstream of the scientific pipeline.  It reads
the durable Stage-1 bundle and final Stage-2 pull transform, then writes a
separate ``medical_images`` tree.  It never rewrites a scientific artifact.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import nibabel as nib
import numpy as np
import torch
import yaml

from src.config.case_spec import load_case_spec
from src.config.paths import resolve_project_paths
from src.evaluation.dvh_comparison import _stage2_warped_dose
from src.evaluation.organ_volume import MASK_OCCUPANCY_THRESHOLD, stage2_warped_mask
from src.intake.case_selection import select_case
from src.intake.case_source import resolve_case_source
from src.runtime.paths import assert_no_reparse_in_chain
from src.stage1.artifact_loader import load_stage1_artifacts
from src.stage1.dicom.ct import read_ct_series
from src.stage1.dicom.registration import read_deformable_registration
from src.stage1.dose import DoseSelectionSpec
from src.stage1.geometry import SpatialGeometry, same_grid
from src.stage2.transform import identity_pull_grid, warp_pull


LPS_TO_RAS = np.diag((-1.0, -1.0, 1.0))
OVERLAP_POLICY = "specific_organs_before_aggregate_body"
_AGGREGATE_NAMES = frozenset({"external", "body", "bodycontour", "body_contour", "skin", "lungs"})
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")
NIFTI_INTENT_DISPVECT = 1006
NIFTI_INTENT_VECTOR = 1007
_SLICER_TRANSFORM_FILES = {
    "stage2_residual_displacement.nii.gz": "stage2_residual_transform_slicer.nii.gz",
    "full_displacement.nii.gz": "full_transform_slicer.nii.gz",
}


def lps_geometry_to_nifti_affine(geometry: SpatialGeometry) -> np.ndarray:
    """Return the exact project-LPS to NIfTI/Slicer-RAS affine."""
    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = LPS_TO_RAS @ np.asarray(geometry.direction_xyz) @ np.diag(geometry.spacing_xyz_mm)
    affine[:3, 3] = LPS_TO_RAS @ np.asarray(geometry.origin_xyz_mm)
    return affine


def _nifti_header(image: nib.Nifti1Image, *, units: str) -> None:
    image.set_qform(image.affine, code=1)
    image.set_sform(image.affine, code=1)
    if units in {"mm", "HU", "Gy"}:
        image.header.set_xyzt_units("mm")
    image.header["scl_slope"] = 1.0
    image.header["scl_inter"] = 0.0


def _geometry_metadata(geometry: SpatialGeometry) -> dict[str, Any]:
    return {
        "shape_zyx": list(geometry.shape_zyx),
        "shape_xyz": [geometry.shape_zyx[2], geometry.shape_zyx[1], geometry.shape_zyx[0]],
        "spacing_xyz_mm": list(geometry.spacing_xyz_mm),
        "origin_xyz_mm": list(geometry.origin_xyz_mm),
        "direction_xyz": np.asarray(geometry.direction_xyz).tolist(),
        "source_coordinate_system": "LPS",
        "source_array_axis_order": "ZYX",
        "nifti_coordinate_system": "RAS",
        "nifti_array_axis_order": "XYZ",
        "affine_ras": lps_geometry_to_nifti_affine(geometry).tolist(),
    }


def write_nifti_scalar(
    array_zyx: np.ndarray,
    geometry: SpatialGeometry,
    path: str | Path,
    *,
    units: str,
) -> dict[str, Any]:
    """Write a scalar ZYX/LPS field as an XYZ/RAS NIfTI image."""
    values = np.asarray(array_zyx)
    if values.shape != geometry.shape_zyx or values.ndim != 3:
        raise ValueError("scalar array must match geometry.shape_zyx")
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError("scalar array must be finite and numeric")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(np.transpose(values, (2, 1, 0)), lps_geometry_to_nifti_affine(geometry))
    _nifti_header(image, units=units)
    nib.save(image, str(destination))
    return {"path": destination.name, "kind": "scalar", "units": units, **_geometry_metadata(geometry)}


def write_nifti_vector(
    vector_zyx_lps_xyz: np.ndarray,
    geometry: SpatialGeometry,
    path: str | Path,
    *,
    vector_semantics: str,
) -> dict[str, Any]:
    """Write a ZYX/LPS XYZ vector field with RAS XYZ components."""
    values = np.asarray(vector_zyx_lps_xyz)
    if values.shape != (*geometry.shape_zyx, 3) or not np.isfinite(values).all():
        raise ValueError("vector field must have shape Z,Y,X,3 and be finite")
    ras = np.einsum("ab,zyxb->zyxa", LPS_TO_RAS, values)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(np.transpose(ras, (2, 1, 0, 3)), lps_geometry_to_nifti_affine(geometry))
    image.header.set_intent("vector")
    _nifti_header(image, units="mm")
    nib.save(image, str(destination))
    return {
        "path": destination.name,
        "kind": "vector",
        "units": "mm",
        "vector_components": "RAS_xyz",
        "source_vector_components": "LPS_xyz",
        "vector_semantics": vector_semantics,
        **_geometry_metadata(geometry),
    }


def write_nifti_displacement_transform(
    vector_zyx_lps_xyz: np.ndarray,
    geometry: SpatialGeometry,
    path: str | Path,
    *,
    vector_semantics: str,
    canonical_source: str,
) -> dict[str, Any]:
    """Write a Slicer-loadable NIfTI displacement transform.

    Slicer identifies a NIfTI grid transform by its five-dimensional
    ``I,J,K,1,3`` layout and ``NIFTI_INTENT_DISPVECT`` intent.  Components
    remain physical RAS XYZ millimetres, exactly like the canonical vector
    volume written by :func:`write_nifti_vector`.
    """
    values = np.asarray(vector_zyx_lps_xyz)
    if values.shape != (*geometry.shape_zyx, 3) or not np.isfinite(values).all():
        raise ValueError("vector field must have shape Z,Y,X,3 and be finite")
    ras = np.einsum("ab,zyxb->zyxa", LPS_TO_RAS, values)
    ras_xyz = np.transpose(ras, (2, 1, 0, 3))
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(ras_xyz[:, :, :, np.newaxis, :], lps_geometry_to_nifti_affine(geometry))
    image.header.set_intent(NIFTI_INTENT_DISPVECT)
    _nifti_header(image, units="mm")
    nib.save(image, str(destination))
    return {
        **_geometry_metadata(geometry),
        "path": destination.name,
        "kind": "displacement_transform",
        "units": "mm",
        "vector_components": "RAS_xyz",
        "source_vector_components": "LPS_xyz",
        "vector_semantics": vector_semantics,
        "nifti_intent_code": NIFTI_INTENT_DISPVECT,
        "nifti_intent_name": "NIFTI_INTENT_DISPVECT",
        "nifti_array_axis_order": "XYZ_1_3",
        "canonical_source": canonical_source,
    }


def _write_slicer_transform_from_canonical(
    canonical_path: Path,
    destination: Path,
    *,
    vector_semantics: str,
) -> dict[str, Any]:
    """Create a Slicer transform strictly from a persisted canonical NIfTI."""
    canonical = nib.load(str(canonical_path))
    if canonical.ndim != 4 or canonical.shape[-1] != 3:
        raise ValueError(f"canonical displacement must have shape I,J,K,3: {canonical_path}")
    values = np.asanyarray(canonical.dataobj)
    if not np.issubdtype(values.dtype, np.number):
        raise ValueError(f"canonical displacement must be finite and numeric: {canonical_path}")
    flat_values = values.reshape(-1)
    for start in range(0, flat_values.size, 16 * 1024 * 1024):
        if not np.isfinite(flat_values[start : start + 16 * 1024 * 1024]).all():
            raise ValueError(f"canonical displacement must be finite and numeric: {canonical_path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(values[:, :, :, np.newaxis, :], canonical.affine)
    image.header.set_intent(NIFTI_INTENT_DISPVECT)
    _nifti_header(image, units="mm")
    nib.save(image, str(destination))
    del image, flat_values, values
    reloaded = nib.load(str(destination))
    if reloaded.shape != (*canonical.shape[:3], 1, 3):
        raise RuntimeError(f"unexpected Slicer displacement layout: {destination}")
    if not np.allclose(reloaded.affine, canonical.affine, rtol=0.0, atol=1e-6):
        raise RuntimeError(f"Slicer transform affine differs from canonical source: {destination}")
    if canonical.get_data_dtype() != reloaded.get_data_dtype():
        raise RuntimeError(f"Slicer transform dtype differs from canonical source: {destination}")

    def data_payload_sha256(image: nib.Nifti1Image, path: Path) -> str:
        byte_count = int(np.prod(image.shape, dtype=np.int64)) * image.get_data_dtype().itemsize
        offset = int(image.dataobj.offset)
        digest = hashlib.sha256()
        opener = gzip.open if path.name.casefold().endswith(".gz") else open
        with opener(path, "rb") as stream:
            stream.seek(offset)
            remaining = byte_count
            while remaining:
                chunk = stream.read(min(8 * 1024 * 1024, remaining))
                if not chunk:
                    raise RuntimeError(f"truncated NIfTI data payload: {path}")
                digest.update(chunk)
                remaining -= len(chunk)
        return digest.hexdigest()

    if data_payload_sha256(canonical, canonical_path) != data_payload_sha256(reloaded, destination):
        raise RuntimeError(f"Slicer transform values differ from canonical source: {destination}")
    return {
        "path": destination.name,
        "kind": "displacement_transform",
        "units": "mm",
        "vector_components": "RAS_xyz",
        "vector_semantics": vector_semantics,
        "nifti_intent_code": NIFTI_INTENT_DISPVECT,
        "nifti_intent_name": "NIFTI_INTENT_DISPVECT",
        "nifti_array_axis_order": "XYZ_1_3",
        "canonical_source": canonical_path.name,
        "canonical_source_sha256": _sha256(canonical_path),
        "canonical_source_shape": list(canonical.shape),
        "shape": list(reloaded.shape),
        "affine_ras": canonical.affine.tolist(),
        "sha256": _sha256(destination),
    }


def backfill_slicer_displacement_transforms(
    export_dir: str | Path,
    *,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Create derivative-only Slicer transforms from an existing export.

    The source export is opened read-only and is never regenerated or
    modified.  The derivative manifest binds every output to the exact SHA-256
    of its canonical RAS-XYZ displacement source.
    """
    source = Path(export_dir).resolve()
    output = Path(output_dir).resolve()
    try:
        output.relative_to(source)
        paths_overlap = True
    except ValueError:
        try:
            source.relative_to(output)
            paths_overlap = True
        except ValueError:
            paths_overlap = False
    if paths_overlap:
        raise ValueError("backfill source and output directories must be disjoint")
    source_manifest_path = source / "export_manifest.json"
    source_manifest_bytes = source_manifest_path.read_bytes()
    source_manifest = json.loads(source_manifest_bytes)
    entries = {str(entry.get("path")): entry for entry in source_manifest.get("files", ())}
    output.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    for canonical_name, transform_name in _SLICER_TRANSFORM_FILES.items():
        canonical_path = source / canonical_name
        if not canonical_path.is_file():
            continue
        entry = entries.get(canonical_name)
        if not isinstance(entry, dict):
            raise ValueError(f"canonical displacement is absent from export manifest: {canonical_name}")
        expected_sha256 = entry.get("sha256")
        if not isinstance(expected_sha256, str) or _sha256(canonical_path) != expected_sha256:
            raise ValueError(f"canonical displacement SHA-256 does not match export manifest: {canonical_name}")
        required_contract = {
            "kind": "vector",
            "units": "mm",
            "vector_components": "RAS_xyz",
            "nifti_coordinate_system": "RAS",
            "nifti_array_axis_order": "XYZ",
        }
        for key, expected in required_contract.items():
            if entry.get(key) != expected:
                raise ValueError(
                    f"canonical displacement manifest contract mismatch for {canonical_name}: "
                    f"{key} must be {expected!r}"
                )
        canonical_image = nib.load(str(canonical_path))
        if int(canonical_image.header["intent_code"]) != NIFTI_INTENT_VECTOR:
            raise ValueError(f"canonical displacement intent is not NIFTI_INTENT_VECTOR: {canonical_name}")
        if canonical_image.header.get_xyzt_units()[0] != "mm":
            raise ValueError(f"canonical displacement spatial units are not mm: {canonical_name}")
        if entry.get("shape_xyz") is not None and list(canonical_image.shape[:3]) != list(entry["shape_xyz"]):
            raise ValueError(f"canonical displacement shape differs from export manifest: {canonical_name}")
        if entry.get("affine_ras") is not None and not np.allclose(
            canonical_image.affine,
            np.asarray(entry["affine_ras"], dtype=np.float64),
            rtol=0.0,
            atol=5e-5,
        ):
            raise ValueError(f"canonical displacement affine differs from export manifest: {canonical_name}")
        semantics_value = entry.get("vector_semantics")
        if not isinstance(semantics_value, str) or not semantics_value.strip():
            raise ValueError(f"canonical displacement semantics are missing: {canonical_name}")
        semantics = semantics_value
        files.append(
            _write_slicer_transform_from_canonical(
                canonical_path,
                output / transform_name,
                vector_semantics=semantics,
            )
        )
    if not files:
        raise FileNotFoundError(f"no canonical displacement files found under {source}")
    if source_manifest_path.read_bytes() != source_manifest_bytes:
        raise RuntimeError("source export manifest changed during backfill")
    manifest = {
        "schema_version": 1,
        "artifact_type": "slicer_displacement_transform_backfill",
        "case_id": source_manifest.get("case_id"),
        "subject_id": source_manifest.get("subject_id"),
        "run_id": source_manifest.get("run_id"),
        "source_export_dir": str(source),
        "source_export_manifest": str(source_manifest_path),
        "source_export_manifest_sha256": hashlib.sha256(source_manifest_bytes).hexdigest(),
        "output_dir": str(output),
        "scientific_recomputation": False,
        "derivation": "persisted canonical RAS-XYZ physical-mm displacement NIfTI only",
        "files": files,
    }
    (output / "slicer_transform_export_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _canonical_name(name: str) -> str:
    return str(name).strip()


def _is_aggregate(name: str) -> bool:
    normalized = _canonical_name(name).lower().replace(" ", "_")
    return normalized in _AGGREGATE_NAMES


def build_label_registry(organs: Sequence[str]) -> dict[str, int]:
    """Assign stable labels independent of state availability and input order."""
    unique = sorted({_canonical_name(name) for name in organs if _canonical_name(name)})
    # Label values are lexical and stable. Overlap winner priority is a separate
    # policy and must not be inferred from the integer label value.
    return {name: index for index, name in enumerate(unique, start=1)}


def _safe_filename(name: str, used: set[str]) -> str:
    stem = _SAFE_NAME.sub("_", _canonical_name(name)).strip("._") or "organ"
    candidate = stem
    suffix = 2
    while candidate in used:
        candidate = f"{stem}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate + ".nii.gz"


def write_state_segmentations(
    masks: Mapping[str, np.ndarray],
    geometry: SpatialGeometry,
    output_dir: str | Path,
    *,
    original_roi_names: Mapping[str, str | Sequence[str]] | None = None,
    label_registry: Mapping[str, int] | None = None,
    all_organs: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Write individual binary masks and one deterministic combined labelmap."""
    root = Path(output_dir)
    individual_dir = root / "segmentations"
    individual_dir.mkdir(parents=True, exist_ok=True)
    names = tuple(sorted({_canonical_name(name) for name in masks}))
    registry = dict(label_registry or build_label_registry(all_organs or names))
    source_names = original_roi_names or {}
    used: set[str] = set()
    filenames: dict[str, str] = {}
    binary: dict[str, np.ndarray] = {}
    for name in names:
        array = np.asarray(masks[name])
        if array.shape != geometry.shape_zyx:
            raise ValueError(f"mask {name!r} does not match geometry")
        binary[name] = array > MASK_OCCUPANCY_THRESHOLD
        filename = _safe_filename(name, used)
        filenames[name] = filename
        write_nifti_scalar(binary[name].astype(np.uint8), geometry, individual_dir / filename, units="mask")

    combined = np.zeros(geometry.shape_zyx, dtype=np.uint32)
    overwritten: dict[str, int] = {}
    priority_order = sorted(names, key=lambda name: (_is_aggregate(name), name.casefold(), name))
    for name in priority_order:
        occupied = binary[name]
        overwritten[name] = int(np.count_nonzero(occupied & (combined != 0)))
        combined[(combined == 0) & occupied] = int(registry[name])
    write_nifti_scalar(combined, geometry, root / "segmentations.nii.gz", units="label")

    label_entries: dict[str, Any] = {}
    for name, value in sorted(registry.items(), key=lambda item: item[1]):
        original = source_names.get(name, name)
        if isinstance(original, str):
            original_values = [original]
        else:
            original_values = [str(item) for item in original]
        label_entries[str(value)] = {
            "canonical_organ": name,
            "original_roi_names": original_values,
            "present_in_state": name in binary,
            "individual_mask": f"segmentations/{filenames[name]}" if name in filenames else None,
        }
    payload = {
        "label_value_to_organ": label_entries,
        "canonical_to_label": {name: int(value) for name, value in sorted(registry.items())},
        "overlap_policy": OVERLAP_POLICY,
        "overlap_priority": priority_order,
        "overwritten_voxels_by_organ": overwritten,
        "total_overwritten_voxels": int(sum(overwritten.values())),
        "individual_masks_lossless_canonical": True,
        "individual_mask_definition": "binary mask > 0.5; individual files preserve each organ independently",
        "occupancy_threshold": MASK_OCCUPANCY_THRESHOLD,
        "combined_map_definition": "first-writer-wins in overlap_priority; aggregate/body structures cannot overwrite specific organs",
    }
    (root / "segmentations_labels.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"files": [f"segmentations/{value}" for value in filenames.values()], "overwritten_voxels": payload["total_overwritten_voxels"], "labels": payload}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_original_roi_names(data_root: Path, case_id: str) -> tuple[dict[str, str], dict[str, str]]:
    path = data_root / "cases" / case_id / "organ_mapping.yaml"
    if not path.is_file():
        return {}, {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    def invert(section: Any) -> dict[str, str]:
        if not isinstance(section, Mapping):
            return {}
        result: dict[str, str] = {}
        for original, canonical in section.items():
            result.setdefault(str(canonical), str(original))
        return result
    return invert(raw.get("moving")), invert(raw.get("fixed"))


def _load_run_inputs(run_dir: Path, data_root: Path):
    run_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    stage1_ref = ((run_manifest.get("stage1_artifact_manifest") or {}).get("path"))
    if not stage1_ref:
        raise ValueError("run_manifest.json lacks stage1_artifact_manifest.path")
    stage1_manifest = Path(stage1_ref)
    if not stage1_manifest.is_absolute():
        stage1_manifest = (run_dir / stage1_manifest).resolve()
    source = type("Stage1Source", (), {})()
    # Reuse the validated Stage-1 loader with the exact dose selection recorded
    # by the Stage-2 run; no Course-2 dose is consulted.
    from src.intake.case_source import ResolvedCaseSource
    source = ResolvedCaseSource(
        str(run_manifest["case_id"]), str(run_manifest.get("subject_id") or run_manifest["case_id"]),
        "stage1_artifacts", stage1_manifest, stage1_manifest.parent, {"stage1_manifest": stage1_manifest},
        manifest_resolution_source="medical_image_export",
    )
    selection = run_manifest.get("dose_selection") or {}
    dose_ids = tuple(selection.get("dose_ids") or ("plan_1",))
    aggregation = str(selection.get("aggregation") or "single")
    inputs = load_stage1_artifacts(source, DoseSelectionSpec(aggregation, dose_ids))
    selected = select_case(data_root=data_root, case_id=str(run_manifest["case_id"]))
    raw_source = resolve_case_source(selected.spec, data_root, selected.manifest_path)
    native_ct = read_ct_series(raw_source.inputs["moving_ct"])
    return inputs, raw_source, native_ct, run_manifest


def _verify_parameterized_export_input_hashes(
    run_manifest: Mapping[str, Any], *, run_dir: Path, data_root: Path
) -> None:
    """Fail closed on stale Param-SVF manifests before the exporter writes."""
    if run_manifest.get("backend") != "parameterized_svf":
        return
    stage1_ref = run_manifest.get("stage1_artifact_manifest")
    if not isinstance(stage1_ref, Mapping):
        raise ValueError("parameterized_svf run manifest lacks Stage-1 identity")
    stage1_path_value = stage1_ref.get("path")
    stage1_sha = stage1_ref.get("sha256")
    if not isinstance(stage1_path_value, str) or not stage1_path_value:
        raise ValueError("parameterized_svf run manifest lacks Stage-1 manifest path")
    if not isinstance(stage1_sha, str) or re.fullmatch(r"[0-9a-f]{64}", stage1_sha) is None:
        raise ValueError("parameterized_svf run manifest has invalid Stage-1 SHA-256")
    stage1_path = Path(stage1_path_value).expanduser()
    if not stage1_path.is_absolute():
        stage1_path = run_dir / stage1_path
    stage1_path = stage1_path.resolve()
    assert_no_reparse_in_chain(stage1_path, "parameterized_svf export Stage-1 manifest")
    if not stage1_path.is_file() or _sha256(stage1_path) != stage1_sha:
        raise ValueError("parameterized_svf Stage-1 manifest SHA-256 mismatch")

    case_ref = run_manifest.get("case_manifest")
    if not isinstance(case_ref, Mapping):
        raise ValueError("parameterized_svf run manifest lacks case-manifest identity")
    pinned_case_path = case_ref.get("path")
    case_sha = case_ref.get("sha256")
    if not isinstance(pinned_case_path, str) or not pinned_case_path:
        raise ValueError("parameterized_svf run manifest lacks case-manifest path")
    if not isinstance(case_sha, str) or re.fullmatch(r"[0-9a-f]{64}", case_sha) is None:
        raise ValueError("parameterized_svf run manifest has invalid case-manifest SHA-256")
    pinned_case_path = Path(pinned_case_path).expanduser()
    if not pinned_case_path.is_absolute():
        pinned_case_path = run_dir / pinned_case_path
    pinned_case_path = pinned_case_path.resolve()
    assert_no_reparse_in_chain(
        pinned_case_path, "parameterized_svf export pinned case manifest"
    )
    if not pinned_case_path.is_file() or _sha256(pinned_case_path) != case_sha:
        raise ValueError("parameterized_svf explicit case manifest SHA-256 mismatch")
    case_id = run_manifest.get("case_id")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("parameterized_svf run manifest lacks case_id")
    data_root = Path(data_root).expanduser().resolve()
    case_path = (data_root / "cases" / case_id / "case.yaml").resolve()
    assert_no_reparse_in_chain(case_path, "parameterized_svf export case manifest")
    try:
        case_path.relative_to(data_root)
    except ValueError as exc:
        raise ValueError("in-data-root case manifest resolves outside data_root") from exc
    if not case_path.is_file() or _sha256(case_path) != case_sha:
        raise ValueError(
            "parameterized_svf in-data-root case manifest SHA-256 mismatch"
        )


def _load_final_transform(run_dir: Path, geometry: SpatialGeometry) -> tuple[torch.Tensor, torch.Tensor | None, Path]:
    path = run_dir / "final_native_transform.pt"
    if not path.is_file():
        raise FileNotFoundError(f"final_native_transform.pt missing under {run_dir}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    phi = torch.as_tensor(payload["phi_xyz_mm"])
    validity = payload.get("transform_validity")
    validity = None if validity is None else torch.as_tensor(validity)
    if tuple(phi.shape[1:4]) != geometry.shape_zyx or phi.shape[-1] != 3:
        raise ValueError("final transform geometry does not match fixed C2")
    return phi, validity, path


def _full_pull_displacement(phi: torch.Tensor, validity: torch.Tensor | None, geometry: SpatialGeometry, registration_path: Path) -> tuple[np.ndarray, np.ndarray]:
    phi_rs = read_deformable_registration(registration_path)
    points = phi.detach().cpu().numpy()[0].reshape(-1, 3)
    mapped_flat = np.zeros_like(points, dtype=np.float64)
    valid_flat = np.zeros(len(points), dtype=bool)
    chunk_size = 131072
    for start in range(0, len(points), chunk_size):
        stop = min(start + chunk_size, len(points))
        chunk = points[start:stop]
        finite = np.isfinite(chunk).all(axis=1)
        if not np.any(finite):
            continue
        mapped, mapped_valid = phi_rs.map_points_xyz(chunk[finite])
        mapped_flat[start + np.flatnonzero(finite)] = mapped
        valid_flat[start + np.flatnonzero(finite)] = mapped_valid
    mapped = mapped_flat.reshape((*geometry.shape_zyx, 3))
    valid = valid_flat.reshape(geometry.shape_zyx)
    if validity is not None:
        valid &= validity.detach().cpu().numpy()[0].astype(bool)
    identity = identity_pull_grid(geometry, dtype=torch.float64).numpy()[0]
    displacement = np.zeros_like(mapped, dtype=np.float64)
    displacement[valid] = mapped[valid] - identity[valid]
    return displacement, valid



def export_completed_run(
    run_dir: str | Path,
    *,
    data_root: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Export one completed run and return the machine-readable manifest."""
    root = Path(run_dir).resolve()
    summary = json.loads((root / "run_summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "completed":
        raise ValueError(f"run status is {summary.get('status')!r}, expected completed")
    paths = resolve_project_paths(data_root=None if data_root is None else Path(data_root))
    initial_manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    _verify_parameterized_export_input_hashes(
        initial_manifest, run_dir=root, data_root=paths.data_root
    )
    inputs, raw_source, native_ct, run_manifest = _load_run_inputs(root, paths.data_root)
    geometry_c2 = inputs.I2.geometry
    phi, validity, transform_path = _load_final_transform(root, geometry_c2)
    _verify_parameterized_export_input_hashes(
        run_manifest, run_dir=root, data_root=paths.data_root
    )
    output = Path(output_dir).resolve() if output_dir is not None else root / "medical_images"
    output.mkdir(parents=True, exist_ok=True)

    original_names, fixed_names = _load_original_roi_names(paths.data_root, inputs.case_id)
    masks_c1 = {name: volume.data for name, volume in inputs.M1.items()}
    masks_c2 = {name: volume.data for name, volume in inputs.M2.items()}
    masks_s1 = {name: volume.data for name, volume in inputs.M_RS.items()}
    masks_s2 = {name: stage2_warped_mask(values, geometry_c2, phi, validity) for name, values in masks_s1.items()}
    all_organs = tuple(sorted(set(masks_c1) | set(masks_c2) | set(masks_s1) | set(masks_s2)))
    registry = build_label_registry(all_organs)

    stage2_ct = warp_pull(
        torch.as_tensor(inputs.I_RS.data, dtype=phi.dtype).unsqueeze(0).unsqueeze(0), phi, geometry_c2, mode="linear", validity=validity
    ).detach().cpu().numpy()[0, 0]
    if validity is not None:
        stage2_ct[~validity.detach().cpu().numpy()[0].astype(bool)] = 0.0
    stage2_dose = _stage2_warped_dose(torch.as_tensor(inputs.D_RS.data, dtype=torch.float64), geometry_c2, phi, validity).numpy()
    residual = (phi.detach().cpu().numpy()[0] - identity_pull_grid(geometry_c2, dtype=torch.float64).numpy()[0])
    if validity is not None:
        residual[~validity.detach().cpu().numpy()[0].astype(bool)] = 0.0
    full_displacement, full_validity = _full_pull_displacement(phi, validity, geometry_c2, raw_source.inputs["registration"])

    states = {
        "original_c1": {"geometry": native_ct.volume.geometry, "ct": native_ct.volume.data, "dose": inputs.D1.data, "masks": masks_c1, "roi_names": original_names},
        "fixed_c2": {"geometry": geometry_c2, "ct": inputs.I2.data, "masks": masks_c2, "roi_names": fixed_names},
        "stage1": {"geometry": geometry_c2, "ct": inputs.I_RS.data, "dose": inputs.D_RS.data, "masks": masks_s1, "roi_names": original_names},
        "stage2": {"geometry": geometry_c2, "ct": stage2_ct, "dose": stage2_dose, "masks": masks_s2, "roi_names": original_names},
    }
    files: list[dict[str, Any]] = []
    for state, values in states.items():
        state_dir = output / state
        geometry = values["geometry"]
        for field, units in (("ct", "HU"), ("dose", "Gy")):
            if field in values:
                metadata = write_nifti_scalar(values[field], geometry, state_dir / f"{field}.nii.gz", units=units)
                metadata["path"] = str(Path(state) / f"{field}.nii.gz")
                metadata["state"] = state
                files.append(metadata)
        segmentation = write_state_segmentations(values["masks"], geometry, state_dir, original_roi_names=values["roi_names"], label_registry=registry, all_organs=all_organs)
        for relative in segmentation["files"] + ["segmentations.nii.gz", "segmentations_labels.json"]:
            files.append({"path": str(Path(state) / relative), "state": state, "kind": "segmentation"})

    vector_fields = {
        "stage2_residual_displacement.nii.gz": (residual, "residual_delta_phi_minus_identity"),
        "full_displacement.nii.gz": (full_displacement, "full_phi_RS_composed_with_delta_phi_minus_identity"),
    }
    for filename, (field, semantics) in vector_fields.items():
        metadata = write_nifti_vector(field, geometry_c2, output / filename, vector_semantics=semantics)
        metadata["valid_voxels"] = int(np.count_nonzero(np.isfinite(field).all(axis=-1)))
        files.append(metadata)
        transform_filename = _SLICER_TRANSFORM_FILES[filename]
        transform_metadata = write_nifti_displacement_transform(
            field,
            geometry_c2,
            output / transform_filename,
            vector_semantics=semantics,
            canonical_source=filename,
        )
        transform_metadata["valid_voxels"] = metadata["valid_voxels"]
        files.append(transform_metadata)

    for entry in files:
        path = output / entry["path"]
        if path.is_file():
            entry["sha256"] = _sha256(path)
    manifest = {
        "schema_version": 2,
        "case_id": inputs.case_id,
        "subject_id": inputs.subject_id,
        "run_id": str(run_manifest.get("run_id") or root.name),
        "source_run_dir": str(root),
        "output_dir": str(output),
        "states": list(states),
        "label_registry": registry,
        "overlap_policy": OVERLAP_POLICY,
        "mask_occupancy_threshold": MASK_OCCUPANCY_THRESHOLD,
        "stage2_mask_definition": "M_final = linear soft-mask warp of M_RS by final residual pull transform, invalid support zeroed, then M_final > 0.5",
        "stage2_transform_definition": "final_native_transform.phi_xyz_mm is delta_phi: C2 query point -> Stage-1/RayStation source point",
        "full_transform_definition": "phi_full = phi_RS(delta_phi); displacement fields are mapped physical LPS XYZ minus C2 identity grid, exported with RAS XYZ components",
        "source_artifacts": {
            "stage1_manifest": str(inputs.provenance.manifest_path),
            "final_native_transform": str(transform_path),
            "registration": str(raw_source.inputs["registration"]),
            "moving_ct": str(raw_source.inputs["moving_ct"]),
            "fixed_ct": str(raw_source.inputs["fixed_ct"]),
        },
        "files": files,
        "geometry": {state: _geometry_metadata(values["geometry"]) for state, values in states.items()},
        "units": {"ct": "HU", "dose": "Gy", "displacement": "mm"},
    }
    manifest_path = output / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


__all__ = [
    "backfill_slicer_displacement_transforms",
    "build_label_registry",
    "export_completed_run",
    "lps_geometry_to_nifti_affine",
    "write_nifti_scalar",
    "write_nifti_displacement_transform",
    "write_nifti_vector",
    "write_state_segmentations",
]
