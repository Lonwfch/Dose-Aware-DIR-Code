"""Fail-closed production boundary for opt-in Parameterized-SVF A2 runs."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
from functools import partial
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping
from uuid import uuid4

import numpy as np
import torch
import yaml

from src.config.paths import resolve_project_paths, validate_project_volume_paths
from src.runtime.paths import assert_no_reparse_in_chain
from src.pipeline import stage2_real
from src.pipeline.stage2_real import (
    _build_objective, _dose_selection_label, _loaded_dose_selection,
    _prepare as _prepare_stage2,
    _provenance_metadata, _validate_stage2_paths, _validate_writer_runtime_root,
    approved_optimization_config, bind_anatomy_fov_clinical_rois,
    bind_image_boundary_constraint_provenance, bind_local_safe_update_policy,
    preflight_stage2,
)
from src.stage1.types import MaskSet
from src.stage2.engine import run_stage2
from src.stage2.parameterized_svf import (
    BACKEND_ID, BASIS_ID, ParameterizedSVFConfig,
    ParameterizedSVFParameterization,
)
from src.stage2.parameterized_resampler import (
    make_bounded_parameterized_scalar_resampler,
)
from src.stage2.native_memory import (
    PARAMETERIZED_NATIVE_JACOBIAN_CHUNK_DEPTH,
    exp_svf_chunked_cpu,
    physical_pull_jacobian_chunked,
    identity_residual_validity_chunked,
    residual_pull_centers_in_fov_chunked_cpu,
)

PARAMETERIZED_NATIVE_INTEGRATION_CHUNK_DEPTH = 4
PARAMETERIZED_NATIVE_FOV_CHUNK_DEPTH = 4
APPROVED_MODE = "A2"
PILOT_ORGANS = ("Heart", "Lung_L", "Lung_R", "SpinalCanal", "esophagus")
PILOT_ORGAN_WEIGHTS = MappingProxyType({name: 1.0 for name in PILOT_ORGANS})
PILOT_DOSE_IDS = ("plan_1",)
LEVEL_FACTORS = (4, 2)
STEPS_PER_LEVEL = (150, 100)
LEARNING_RATES = (0.05, 0.02)
RESOLUTION_REASON = "parameterized_svf_v1 fixed 4x/2x"
DEFAULT_PARAMETERIZED_CONFIG = Path("configs/stage2/parameterized_svf/pilot_v1.yaml")
DEVICE_SAVED_PARAMETERIZED_CONFIG = Path(
    "configs/stage2/parameterized_svf/pilot_v1_device_saved.yaml"
)
PILOT_V1_CONFIG_SHA256 = "a0630f929299044b1ab0c6e41691f4636fa9e0917ec5e0b64064962d421c06ba"
DEVICE_SAVED_CONFIG_SHA256 = "3fbf80dc020cbea611ea503bad607d642dbe85b50cea0d17caca545d9e521a56"
STAGE2_CONFIG = Path("configs/stage2/experiments/A2_dosew5_anatomy_fov.yaml")
ANATOMY_FOV_CONFIG = Path("configs/stage2/anatomy_fov/fixed_c2_clinical_rois.yaml")
JACOBIAN_SAFETY_CONFIG = Path("configs/stage2/jacobian_safety/fixed_150_100_backtracking.yaml")
STAGE2_CONFIG_SHA256 = "5a050fc369ae7de2881d83168e3d900736ba717c377833a1b0a310d1642fb6d4"
ANATOMY_FOV_CONFIG_SHA256 = "a3489bc2cd953d00fc56b2c21c367b6b5a4309f8c21bd6e8d3ecd8e15a2efcbd"
JACOBIAN_SAFETY_CONFIG_SHA256 = "ce7f2251d934bf0f09da645d7d63967642484fa767a635fea1e1be971188886c"
_ROI_OCCUPANCY_SLAB_DEPTH = 16
_ROOT_KEYS = frozenset({
    "schema_version", "backend", "mode", "basis_id", "control_spacing_mm",
    "saved_tensor_policy",
    "stage2", "jacobian_safety", "anatomy_fov", "dose_selection",
    "optimization", "organ_weights",
})
_REFERENCE_KEYS = frozenset({"path", "sha256"})
_DOSE_KEYS = frozenset({"aggregation", "moving_dose_ids"})
_OPTIMIZATION_KEYS = frozenset({
    "resolution_policy", "resolution_reason", "scheduler_mode",
    "level_factors", "steps_per_level", "learning_rates",
})


def _bounded_native_anatomy_fov(velocity, geometry, *, squaring_steps):
    """Use the existing clamped FOV operators on the velocity's device."""
    with torch.no_grad():
        identity = identity_residual_validity_chunked(
            geometry,
            chunk_depth=PARAMETERIZED_NATIVE_FOV_CHUNK_DEPTH,
            dtype=velocity.dtype,
            device=velocity.device,
        )
        candidate = residual_pull_centers_in_fov_chunked_cpu(
            velocity,
            geometry,
            squaring_steps=squaring_steps,
            chunk_depth=PARAMETERIZED_NATIVE_FOV_CHUNK_DEPTH,
        )
    return identity, candidate


class ParameterizedSVFRealError(ValueError):
    """A production or provenance constraint was not satisfied."""


@dataclass(frozen=True)
class ParameterizedSVFConfigFile:
    path: Path
    sha256: str
    backend: str
    mode: str
    basis_id: str
    control_spacing_mm: float
    stage2_path: Path
    stage2_sha256: str
    jacobian_safety_path: Path
    jacobian_safety_sha256: str
    anatomy_fov_path: Path
    anatomy_fov_sha256: str
    organ_weights: Mapping[str, float]
    dose_aggregation: str
    moving_dose_ids: tuple[str, ...]
    resolution_policy: str
    resolution_reason: str
    scheduler_mode: str
    level_factors: tuple[int, ...]
    steps_per_level: tuple[int, ...]
    learning_rates: tuple[float, ...]
    saved_tensor_policy: Literal["cpu", "device"]

    def parameterization_config(self) -> ParameterizedSVFConfig:
        return ParameterizedSVFConfig(self.basis_id, self.control_spacing_mm)


@dataclass(frozen=True)
class ParameterizedSVFRealResult:
    status: str
    command: str
    output_dir: Path
    payload: Mapping[str, Any]

    def to_json(self) -> str:
        return json.dumps({
            "status": self.status, "command": self.command,
            "output_dir": str(self.output_dir), **dict(self.payload),
        }, indent=2, sort_keys=True, default=str)


def parameterized_cache_namespace_root(
    cache_root: str | Path,
    *,
    config_sha256: str,
    saved_tensor_policy: Literal["cpu", "device"],
) -> Path:
    """Keep v1 caches in place; isolate the device-saved policy by config hash."""
    root = Path(cache_root).expanduser().resolve()
    if saved_tensor_policy == "cpu":
        return root
    if saved_tensor_policy != "device":
        raise ParameterizedSVFRealError(
            "saved_tensor_policy must be 'cpu' or 'device'"
        )
    if not isinstance(config_sha256, str) or re.fullmatch(
        r"[0-9a-fA-F]{64}", config_sha256
    ) is None:
        raise ParameterizedSVFRealError(
            "device saved-tensor cache namespace requires a config SHA-256"
        )
    return root / f"parameterized_svf_saved_tensor_device_{config_sha256.lower()}"


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ParameterizedSVFRealError(f"duplicate YAML key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_NATIVE_DOSE_CACHE_SCHEMA = "parameterized_svf_native_c1_fp32_v1"
_NATIVE_DOSE_CACHE_SLAB_DEPTH = 4
_NATIVE_DOSE_CACHE_CAST_POLICY = "numpy_float64_to_float32_z_slab_v1"


@dataclass(frozen=True)
class ParameterizedNativeDoseCache:
    """Verified, immutable FP32 memory maps for Param native-dose inputs."""

    cache_dir: Path
    manifest_path: Path
    manifest_sha256: str
    _identity_json: str
    _stage1_manifest_path: Path
    _stage1_manifest_sha256: str

    @property
    def identity(self) -> dict[str, Any]:
        return json.loads(self._identity_json)

    def verify(self) -> dict[str, Any]:
        _verified_stage1_manifest(
            self._stage1_manifest_path, self._stage1_manifest_sha256
        )
        payload = _verify_parameterized_native_dose_cache(
            self.cache_dir,
            self.identity,
            expected_manifest_sha256=self.manifest_sha256,
        )
        _verified_stage1_manifest(
            self._stage1_manifest_path, self._stage1_manifest_sha256
        )
        return payload

    def bind(self, inputs: Any) -> Any:
        identity = _native_dose_cache_identity(
            inputs,
            expected_stage1_manifest_sha256=self._stage1_manifest_sha256,
            active_organ_names=self.identity["active_organ_names"],
        )
        if identity != self.identity:
            raise ParameterizedSVFRealError(
                "loaded native-dose inputs do not match the verified cache identity"
            )
        payload = self.verify()
        _verified_stage1_manifest(
            self._stage1_manifest_path, self._stage1_manifest_sha256
        )
        maps = payload["maps"]
        dose_map = np.load(
            self.cache_dir / maps["D1"]["path"], mmap_mode="r", allow_pickle=False
        )
        bound_dose = type(inputs.D1)(dose_map, inputs.D1.geometry)
        native_masks = dict(inputs.M1.items())
        for organ in self.identity["active_organ_names"]:
            entry = maps[f"M1.{organ}"]
            mapped = np.load(
                self.cache_dir / entry["path"], mmap_mode="r", allow_pickle=False
            )
            native_masks[organ] = type(inputs.M1[organ])(mapped, inputs.M1[organ].geometry)
        if isinstance(getattr(inputs, "M1", None), MaskSet):
            # Every original mask was validated by the Stage-1 loader and the
            # replacements were proven casts of those same pinned maps. Build
            # the immutable container without rescanning all M1 voxels.
            bound_masks = object.__new__(MaskSet)
            object.__setattr__(bound_masks, "masks", MappingProxyType(native_masks))
            object.__setattr__(bound_masks, "_geometry", inputs.M1.geometry)
        else:
            bound_masks = type(inputs.M1)(native_masks)
        _verified_stage1_manifest(
            self._stage1_manifest_path, self._stage1_manifest_sha256
        )
        self.verify()
        import copy

        bound_inputs = copy.copy(inputs)
        object.__setattr__(bound_inputs, "D1", bound_dose)
        object.__setattr__(bound_inputs, "M1", bound_masks)
        return bound_inputs


def _native_dose_geometry(geometry: Any) -> dict[str, Any]:
    return {
        "shape_zyx": list(geometry.shape_zyx),
        "spacing_xyz_mm": list(geometry.spacing_xyz_mm),
        "origin_xyz_mm": list(geometry.origin_xyz_mm),
        "direction_xyz": np.asarray(geometry.direction_xyz, dtype=np.float64).tolist(),
        "coordinate_system": geometry.coordinate_system,
    }


def _native_dose_source_entry(
    volume: Any, *, artifact_key: str, provenance: Any, relative_path: str,
    expected_geometry: Any,
) -> tuple[dict[str, Any], Path, np.memmap]:
    data = getattr(volume, "data", None)
    geometry = getattr(volume, "geometry", None)
    if not isinstance(data, np.memmap) or data.flags.writeable:
        raise ParameterizedSVFRealError(
            f"native C1 source {artifact_key} must be a read-only memory map"
        )
    if data.dtype != np.dtype(np.float64):
        raise ParameterizedSVFRealError(
            f"native C1 source {artifact_key} must be float64"
        )
    if (
        geometry is None
        or tuple(data.shape) != tuple(geometry.shape_zyx)
        or _native_dose_geometry(geometry) != _native_dose_geometry(expected_geometry)
    ):
        raise ParameterizedSVFRealError(
            f"native C1 source {artifact_key} has an unexpected geometry"
        )
    artifact_hashes = getattr(provenance, "artifact_sha256", {})
    expected_source_sha = artifact_hashes.get(artifact_key)
    if (
        not isinstance(expected_source_sha, str)
        or re.fullmatch(r"[0-9a-fA-F]{64}", expected_source_sha) is None
    ):
        raise ParameterizedSVFRealError(
            f"native C1 source {artifact_key} has no Stage-1 artifact SHA-256"
        )
    try:
        source_path = Path(data.filename).expanduser().resolve()
    except (TypeError, ValueError) as exc:
        raise ParameterizedSVFRealError(
            f"native C1 source {artifact_key} has no verifiable source path"
        ) from exc
    assert_no_reparse_in_chain(source_path, f"native C1 source {artifact_key}")
    if not source_path.is_file() or _sha256(source_path) != expected_source_sha.lower():
        raise ParameterizedSVFRealError(
            f"native C1 source artifact SHA-256 mismatch for {artifact_key}"
        )
    expected_bytes = int(np.prod(data.shape, dtype=np.int64)) * np.dtype(np.float32).itemsize
    return (
        {
            "path": relative_path,
            "source_sha256": expected_source_sha.lower(),
            "shape_zyx": list(data.shape),
            "source_dtype": "float64",
            "target_dtype": "float32",
            "target_data_bytes": expected_bytes,
        },
        source_path,
        data,
    )


def _native_dose_cache_identity(
    inputs: Any, *, expected_stage1_manifest_sha256: str,
    active_organ_names: tuple[str, ...] | list[str],
) -> dict[str, Any]:
    case_id = getattr(inputs, "case_id", None)
    if not isinstance(case_id, str) or not case_id.strip():
        raise ParameterizedSVFRealError(
            "native-dose cache requires a non-empty loaded case_id"
        )
    provenance = getattr(inputs, "provenance", None)
    manifest_path, stage1_sha = _verified_stage1_manifest(
        getattr(provenance, "manifest_path", None), expected_stage1_manifest_sha256
    )
    if not isinstance(active_organ_names, (tuple, list)):
        raise TypeError("active_organ_names must be an ordered tuple or list")
    active = tuple(active_organ_names)
    if (
        not active
        or any(not isinstance(name, str) or not name.strip() for name in active)
        or len(set(active)) != len(active)
    ):
        raise ParameterizedSVFRealError(
            "native-dose cache active_organ_names must be non-empty and unique"
        )
    selection = _loaded_dose_selection(
        provenance, label="native-dose cache loaded Stage-1 provenance"
    )
    if selection.aggregation != "single" or selection.dose_ids != ("plan_1",):
        raise ParameterizedSVFRealError(
            "native-dose cache requires the single selected C1 plan_1 dose"
        )
    native_masks = getattr(inputs, "M1", None)
    if native_masks is None or any(name not in native_masks for name in active):
        raise ParameterizedSVFRealError(
            "native-dose cache is missing an active M1 ROI"
        )
    dose_geometry = getattr(getattr(inputs, "D1", None), "geometry", None)
    if dose_geometry is None:
        raise ParameterizedSVFRealError("native-dose cache requires a native C1 grid")
    fields: dict[str, Any] = {"D1": None, "M1": {}}
    _dose_entry, _dose_path, _dose_data = _native_dose_source_entry(
        inputs.D1,
        artifact_key="doses.plan_1.D1",
        provenance=provenance,
        relative_path="D1.npy",
        expected_geometry=dose_geometry,
    )
    fields["D1"] = _dose_entry
    for index, organ in enumerate(active):
        relative_path = f"M1_{index:03d}.npy"
        entry, _source_path, _source_data = _native_dose_source_entry(
            native_masks[organ],
            artifact_key=f"masks.M1.{organ}",
            provenance=provenance,
            relative_path=relative_path,
            expected_geometry=dose_geometry,
        )
        fields["M1"][organ] = entry
    return {
        "schema": _NATIVE_DOSE_CACHE_SCHEMA,
        "case_id": case_id,
        "stage1_manifest_sha256": stage1_sha,
        "selected_dose_ids": list(selection.dose_ids),
        "dose_aggregation": selection.aggregation,
        "active_organ_names": list(active),
        "native_c1_geometry": _native_dose_geometry(dose_geometry),
        "source_dtype": "float64",
        "target_dtype": "float32",
        "cast_policy": _NATIVE_DOSE_CACHE_CAST_POLICY,
        "fields": fields,
    }


def _native_cache_key(identity: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
        .encode("utf-8")
    ).hexdigest()


def _verify_parameterized_native_dose_cache(
    cache_dir: Path, identity: Mapping[str, Any], *,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    root = Path(cache_dir)
    assert_no_reparse_in_chain(root, "parameterized native-dose cache")
    key = _native_cache_key(identity)
    is_attempt = root.parent.name == "attempts" and root.name.startswith(
        f"{key[:12]}-"
    )
    if root.name != key and not is_attempt:
        raise ParameterizedSVFRealError("native-dose cache identity directory mismatch")
    manifest_path = root / "cache_manifest.json"
    assert_no_reparse_in_chain(manifest_path, "parameterized native-dose cache manifest")
    try:
        manifest_bytes = manifest_path.read_bytes()
        payload = json.loads(manifest_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ParameterizedSVFRealError(
            "parameterized native-dose cache manifest is missing or invalid"
        ) from exc
    if expected_manifest_sha256 is not None and hashlib.sha256(manifest_bytes).hexdigest() != expected_manifest_sha256:
        raise ParameterizedSVFRealError(
            "parameterized native-dose cache manifest SHA-256 mismatch"
        )
    if (
        payload.get("schema") != _NATIVE_DOSE_CACHE_SCHEMA
        or payload.get("identity") != dict(identity)
    ):
        raise ParameterizedSVFRealError(
            "parameterized native-dose cache identity mismatch"
        )
    expected_maps: dict[str, dict[str, Any]] = {"D1": identity["fields"]["D1"]}
    expected_maps.update({
        f"M1.{organ}": entry
        for organ, entry in identity["fields"]["M1"].items()
    })
    if set(payload.get("maps", {})) != set(expected_maps):
        raise ParameterizedSVFRealError(
            "parameterized native-dose cache map inventory is incomplete"
        )
    expected_files = {"cache_manifest.json"}
    for name, identity_entry in expected_maps.items():
        entry = payload["maps"][name]
        relative_path = identity_entry["path"]
        expected_files.add(relative_path)
        if entry.get("path") != relative_path:
            raise ParameterizedSVFRealError(
                f"native-dose cache map path is invalid for {name}"
            )
        map_path = root / relative_path
        assert_no_reparse_in_chain(map_path, f"parameterized native-dose map {name}")
        if not map_path.is_file() or map_path.stat().st_size != entry.get("size_bytes"):
            raise ParameterizedSVFRealError(
                f"native-dose cache map size mismatch for {name}"
            )
        if _sha256(map_path) != entry.get("sha256"):
            raise ParameterizedSVFRealError(
                f"native-dose cache map SHA-256 mismatch for {name}"
            )
        try:
            mapped = np.load(map_path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise ParameterizedSVFRealError(
                f"native-dose cache map header is invalid for {name}"
            ) from exc
        if (
            not isinstance(mapped, np.memmap)
            or mapped.dtype != np.dtype(np.float32)
            or tuple(mapped.shape) != tuple(identity_entry["shape_zyx"])
            or mapped.flags.writeable
        ):
            raise ParameterizedSVFRealError(
                f"native-dose cache map dtype, shape, or read-only state is invalid for {name}"
            )
        mmap_obj = getattr(mapped, "_mmap", None)
        if mmap_obj is not None:
            mmap_obj.close()
    actual_files = {item.name for item in root.iterdir()}
    if actual_files != expected_files:
        raise ParameterizedSVFRealError(
            "parameterized native-dose cache contains unexpected or missing files"
        )
    return payload


def _cast_native_dose_field(
    source: np.memmap, output_path: Path, *, expected_shape: tuple[int, ...]
) -> dict[str, Any]:
    if tuple(source.shape) != expected_shape or source.dtype != np.dtype(np.float64):
        raise ParameterizedSVFRealError("native-dose source changed shape or dtype")
    mapped = np.lib.format.open_memmap(
        output_path, mode="w+", dtype=np.float32, shape=expected_shape
    )
    try:
        for start in range(0, expected_shape[0], _NATIVE_DOSE_CACHE_SLAB_DEPTH):
            stop = min(start + _NATIVE_DOSE_CACHE_SLAB_DEPTH, expected_shape[0])
            mapped[start:stop] = source[start:stop].astype(np.float32, copy=True)
        mapped.flush()
    finally:
        mmap_obj = getattr(mapped, "_mmap", None)
        if mmap_obj is not None:
            mmap_obj.close()
    with output_path.open("r+b") as stream:
        os.fsync(stream.fileno())
    return {
        "path": output_path.name,
        "size_bytes": output_path.stat().st_size,
        "sha256": _sha256(output_path),
    }


def prepare_parameterized_native_dose_cache(
    inputs: Any, cache_root: str | Path, *,
    expected_stage1_manifest_sha256: str,
    active_organ_names: tuple[str, ...] | list[str],
) -> ParameterizedNativeDoseCache:
    """Build or verify the Param-only immutable FP32 native C1 input cache."""
    identity = _native_dose_cache_identity(
        inputs,
        expected_stage1_manifest_sha256=expected_stage1_manifest_sha256,
        active_organ_names=active_organ_names,
    )
    provenance = inputs.provenance
    stage1_manifest_path, stage1_sha = _verified_stage1_manifest(
        provenance.manifest_path, expected_stage1_manifest_sha256
    )
    key = _native_cache_key(identity)
    cache_parent = Path(cache_root).expanduser().resolve() / _NATIVE_DOSE_CACHE_SCHEMA
    cache_parent.mkdir(parents=True, exist_ok=True)
    assert_no_reparse_in_chain(cache_parent, "parameterized native-dose cache namespace")
    cache_dir = cache_parent / key
    assert_no_reparse_in_chain(cache_dir, "parameterized native-dose cache")
    if not cache_dir.exists():
        attempts_parent = cache_parent / "attempts"
        attempts_parent.mkdir(parents=True, exist_ok=True)
        assert_no_reparse_in_chain(attempts_parent, "parameterized native-dose cache attempts")
        attempt_dir = attempts_parent / f"{key[:12]}-{uuid4().hex[:16]}"
        assert_no_reparse_in_chain(attempt_dir, "parameterized native-dose cache build attempt")
        attempt_dir.mkdir(exist_ok=False)
        input_fields: dict[str, tuple[np.memmap, dict[str, Any]]] = {
            "D1": (inputs.D1.data, identity["fields"]["D1"]),
        }
        input_fields.update({
            f"M1.{organ}": (inputs.M1[organ].data, identity["fields"]["M1"][organ])
            for organ in identity["active_organ_names"]
        })
        maps: dict[str, Any] = {}
        for name, (source, entry) in input_fields.items():
            maps[name] = _cast_native_dose_field(
                source,
                attempt_dir / entry["path"],
                expected_shape=tuple(entry["shape_zyx"]),
            )
            stage2_real.trim_own_working_set()
        cache_manifest = {
            "schema": _NATIVE_DOSE_CACHE_SCHEMA,
            "identity": identity,
            "maps": maps,
        }
        manifest_bytes = json.dumps(
            cache_manifest, indent=2, sort_keys=True, allow_nan=False
        ).encode("utf-8")
        attempt_manifest = attempt_dir / "cache_manifest.json"
        with attempt_manifest.open("xb") as stream:
            stream.write(manifest_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        _verify_parameterized_native_dose_cache(attempt_dir, identity)
        current_identity = _native_dose_cache_identity(
            inputs,
            expected_stage1_manifest_sha256=stage1_sha,
            active_organ_names=identity["active_organ_names"],
        )
        if current_identity != identity:
            raise ParameterizedSVFRealError(
                "native-dose cache inputs changed before atomic publication"
            )
        _verified_stage1_manifest(stage1_manifest_path, stage1_sha)
        lock_path = cache_parent / f".{key}.publish.lock"
        lock_stream = _acquire_parameterized_confidence_publish_lock(lock_path)
        try:
            if cache_dir.exists():
                raise ParameterizedSVFRealError(
                    "native-dose cache publish destination conflict"
                )
            _verified_stage1_manifest(stage1_manifest_path, stage1_sha)
            try:
                os.rename(attempt_dir, cache_dir)
            except OSError as exc:
                if cache_dir.exists():
                    raise ParameterizedSVFRealError(
                        "native-dose cache publish destination conflict"
                    ) from exc
                raise ParameterizedSVFRealError(
                    f"native-dose cache atomic publication failed: {exc}"
                ) from exc
        finally:
            _release_parameterized_confidence_publish_lock(lock_stream)
    _verified_stage1_manifest(stage1_manifest_path, stage1_sha)
    _verify_parameterized_native_dose_cache(cache_dir, identity)
    cache_manifest_path = cache_dir / "cache_manifest.json"
    return ParameterizedNativeDoseCache(
        cache_dir=cache_dir,
        manifest_path=cache_manifest_path,
        manifest_sha256=hashlib.sha256(cache_manifest_path.read_bytes()).hexdigest(),
        _identity_json=json.dumps(identity, sort_keys=True, separators=(",", ":")),
        _stage1_manifest_path=stage1_manifest_path,
        _stage1_manifest_sha256=stage1_sha,
    )


def _parameterized_confidence_cache_identity(
    inputs: Any, cfg: Any, *, expected_stage1_manifest_sha256: str
) -> dict[str, Any]:
    case_id = getattr(inputs, "case_id", None)
    if not isinstance(case_id, str) or not case_id.strip():
        raise ParameterizedSVFRealError(
            "parameterized confidence requires a non-empty loaded case_id"
        )
    provenance = getattr(inputs, "provenance", None)
    raw_manifest_path = getattr(provenance, "manifest_path", None)
    if raw_manifest_path is None:
        raise ParameterizedSVFRealError(
            "parameterized confidence requires the loaded Stage-1 manifest path"
        )
    manifest_path, stage1_sha256 = _verified_stage1_manifest(
        raw_manifest_path, expected_stage1_manifest_sha256
    )
    confidence_config = getattr(cfg, "confidence_config", None)
    config_payload = stage2_real._config_dict(confidence_config)
    if config_payload is None:
        raise ParameterizedSVFRealError(
            "parameterized confidence requires an explicit confidence configuration"
        )
    selection = _loaded_dose_selection(
        provenance, label="parameterized confidence loaded Stage-1 provenance"
    )
    identity = {
        "schema": "parameterized_svf_runtime_confidence_v1",
        "case_id": case_id,
        "stage1_manifest_sha256": stage1_sha256,
        "confidence_config_sha256": hashlib.sha256(
            json.dumps(config_payload, sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest(),
        "dose_selection": {
            "aggregation": selection.aggregation,
            "dose_ids": list(selection.dose_ids),
        },
    }
    return identity


def _parameterized_confidence_run_provenance(
    confidence: Any, inputs: Any, cfg: Any, *,
    expected_stage1_manifest_sha256: str,
) -> dict[str, Any]:
    identity = _parameterized_confidence_cache_identity(
        inputs, cfg,
        expected_stage1_manifest_sha256=expected_stage1_manifest_sha256,
    )
    raw_cache_dir = getattr(confidence, "cache_dir", None)
    if raw_cache_dir is None:
        raise ParameterizedSVFRealError(
            "parameterized confidence has no cache directory provenance"
        )
    cache_dir = Path(raw_cache_dir).expanduser().resolve()
    assert_no_reparse_in_chain(cache_dir, "parameterized confidence cache")
    manifest_path = cache_dir / "cache_manifest.json"
    assert_no_reparse_in_chain(manifest_path, "parameterized confidence cache manifest")
    if not manifest_path.is_file():
        raise ParameterizedSVFRealError(
            "parameterized confidence cache has no completion manifest"
        )
    manifest_bytes = manifest_path.read_bytes()
    try:
        payload = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ParameterizedSVFRealError(
            "parameterized confidence cache manifest is invalid JSON"
        ) from exc
    if payload.get("schema") != "disk_bounded_runtime_confidence_v1":
        raise ParameterizedSVFRealError(
            "parameterized confidence cache schema is unsupported"
        )
    if payload.get("identity") != identity:
        raise ParameterizedSVFRealError(
            "parameterized confidence cache identity mismatch"
        )
    return {
        "preparer": "prepare_parameterized_runtime_confidence",
        "cache_schema": "disk_bounded_runtime_confidence_v1",
        "cache_directory": str(cache_dir),
        "cache_manifest_path": str(manifest_path),
        "cache_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "identity": identity,
    }


def _verify_parameterized_confidence_cache_files(
    cache_dir: Path, identity: Mapping[str, Any]
) -> dict[str, Any]:
    root = Path(cache_dir)
    assert_no_reparse_in_chain(root, "parameterized confidence cache verification")
    manifest_path = root / "cache_manifest.json"
    assert_no_reparse_in_chain(manifest_path, "parameterized confidence cache manifest")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ParameterizedSVFRealError(
            "parameterized confidence cache manifest cannot be verified"
        ) from exc
    if payload.get("schema") != "disk_bounded_runtime_confidence_v1":
        raise ParameterizedSVFRealError(
            "parameterized confidence cache schema is unsupported"
        )
    if payload.get("identity") != dict(identity):
        raise ParameterizedSVFRealError(
            "parameterized confidence cache identity mismatch"
        )
    expected_names = ("C_safe", "C_A", "W_CT", "W_keep")
    if set(payload.get("maps", {})) != set(expected_names):
        raise ParameterizedSVFRealError(
            "parameterized confidence cache map inventory is incomplete"
        )
    for name in expected_names:
        entry = payload["maps"][name]
        if entry.get("path") != f"{name}.npy":
            raise ParameterizedSVFRealError(
                "parameterized confidence cache map path is invalid"
            )
        path = root / entry["path"]
        assert_no_reparse_in_chain(path, "parameterized confidence cache map")
        if not path.is_file() or path.stat().st_size != entry.get("size_bytes"):
            raise ParameterizedSVFRealError(
                f"parameterized confidence cache map {name} size mismatch"
            )
        if _sha256(path) != entry.get("sha256"):
            raise ParameterizedSVFRealError(
                f"parameterized confidence cache map {name} SHA-256 mismatch"
            )
    return payload


def _acquire_parameterized_confidence_publish_lock(path: str | Path):
    """Acquire an OS-managed nonblocking lock without replacing the sidecar.

    The lock file is intentionally persistent. The operating system releases
    the byte-range/advisory lock when its owning process exits, so a crash does
    not leave a stale pathname that blocks retries. Existing bytes are never
    overwritten or removed; any active or unavailable lock fails closed.
    """
    lock_path = Path(path)
    assert_no_reparse_in_chain(lock_path, "parameterized confidence publish lock")
    stream = None
    try:
        stream = lock_path.open("a+b")
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
        raise ParameterizedSVFRealError(
            "parameterized confidence publish lock is held or unavailable"
        ) from exc
    return stream


def _release_parameterized_confidence_publish_lock(stream: Any) -> None:
    if stream.closed:
        return
    try:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    finally:
        stream.close()


def prepare_parameterized_runtime_confidence(
    inputs: Any, cfg: Any, cache_root: str | Path, *,
    expected_stage1_manifest_sha256: str,
) -> Any:
    """Load or build exact disk-backed confidence for explicit Param callers.

    The cache is reusable only for the same case, frozen Stage-1 manifest,
    confidence configuration, and loaded C1 dose selection. Builds use unique
    attempt directories; interrupted attempts remain as evidence and do not
    prevent a new attempt. Only a sealed, verified attempt is atomically
    published to the deterministic cache identity.
    """
    identity = _parameterized_confidence_cache_identity(
        inputs, cfg,
        expected_stage1_manifest_sha256=expected_stage1_manifest_sha256,
    )
    provenance = getattr(inputs, "provenance", None)
    manifest_path = Path(getattr(provenance, "manifest_path")).expanduser().resolve()
    stage1_sha256 = expected_stage1_manifest_sha256.lower()
    confidence_config = cfg.confidence_config
    key = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
        .encode("utf-8")
    ).hexdigest()
    cache_parent = Path(cache_root).expanduser().resolve() / "parameterized_svf_confidence_v1"
    cache_parent.mkdir(parents=True, exist_ok=True)
    assert_no_reparse_in_chain(cache_parent, "parameterized confidence cache namespace")
    cache_dir = cache_parent / key
    assert_no_reparse_in_chain(cache_dir, "parameterized confidence cache")
    if cache_dir.exists():
        confidence = stage2_real.load_verified_runtime_confidence_cache(
            cache_dir, identity
        )
    else:
        attempts_parent = cache_parent / "attempts"
        attempts_parent.mkdir(parents=True, exist_ok=True)
        assert_no_reparse_in_chain(attempts_parent, "parameterized confidence attempts")
        attempt_dir = attempts_parent / f"{key[:12]}-{uuid4().hex[:16]}"
        assert_no_reparse_in_chain(attempt_dir, "parameterized confidence build attempt")
        _verified_stage1_manifest(manifest_path, stage1_sha256)
        confidence = stage2_real.build_disk_bounded_runtime_confidence(
            I_RS=inputs.I_RS,
            I2=inputs.I2,
            C_I_RS=inputs.C_I_RS,
            C_D_RS=inputs.C_D_RS,
            geometry=inputs.I2.geometry,
            config=confidence_config,
            cache_dir=attempt_dir,
            chunk_depth=8,
            trim_working_set=True,
        )
        _verified_stage1_manifest(manifest_path, stage1_sha256)
        stage2_real.seal_runtime_confidence_cache(confidence, identity)
        stage2_real.load_verified_runtime_confidence_cache(attempt_dir, identity)
        _verify_parameterized_confidence_cache_files(attempt_dir, identity)
        publish_dir = attempts_parent / f"publish-{uuid4().hex[:16]}"
        assert_no_reparse_in_chain(publish_dir, "parameterized confidence publish staging")
        publish_dir.mkdir(exist_ok=False)
        manifest_payload = _verify_parameterized_confidence_cache_files(
            attempt_dir, identity
        )
        for name in (
            "cache_manifest.json",
            *(manifest_payload["maps"][field]["path"] for field in ("C_safe", "C_A", "W_CT", "W_keep")),
        ):
            try:
                os.link(attempt_dir / name, publish_dir / name)
            except OSError as exc:
                raise ParameterizedSVFRealError(
                    f"parameterized confidence cache hard-link staging failed: {exc}"
                ) from exc
        _verify_parameterized_confidence_cache_files(publish_dir, identity)
        publish_lock = cache_parent / f".{key}.publish.lock"
        lock_stream = _acquire_parameterized_confidence_publish_lock(publish_lock)
        try:
            if cache_dir.exists():
                raise ParameterizedSVFRealError(
                    "parameterized confidence publish destination conflict"
                )
            _verified_stage1_manifest(manifest_path, stage1_sha256)
            try:
                os.rename(publish_dir, cache_dir)
            except OSError as exc:
                if cache_dir.exists():
                    raise ParameterizedSVFRealError(
                        "parameterized confidence publish destination conflict"
                    ) from exc
                raise ParameterizedSVFRealError(
                    f"parameterized confidence publish failed: {exc}"
                ) from exc
        finally:
            _release_parameterized_confidence_publish_lock(lock_stream)
        confidence = stage2_real.load_verified_runtime_confidence_cache(
            cache_dir, identity
        )
    _verified_stage1_manifest(manifest_path, stage1_sha256)
    expected_shape = tuple(inputs.I2.geometry.shape_zyx)
    for name in ("C_safe", "C_A", "W_CT", "W_keep"):
        value = getattr(confidence, name, None)
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != expected_shape
            or value.dtype != torch.float64
            or value.requires_grad
            or value.grad_fn is not None
        ):
            raise ParameterizedSVFRealError(
                f"cached parameterized confidence field {name!r} has invalid grid, dtype, or gradient state"
            )
        for start in range(0, expected_shape[0], 8):
            try:
                if not bool(torch.isfinite(value[start : start + 8]).all()):
                    raise ParameterizedSVFRealError(
                        f"cached parameterized confidence field {name!r} contains non-finite values"
                    )
            finally:
                stage2_real.trim_own_working_set()
    stage2_real.trim_own_working_set()
    return confidence


def _verified_case_manifest(path: str | Path | None, expected_sha256: str) -> tuple[Path, str]:
    if not isinstance(expected_sha256, str) or re.fullmatch(
        r"[0-9a-fA-F]{64}", expected_sha256
    ) is None:
        raise ParameterizedSVFRealError(
            "explicit case_manifest_sha256 is required"
        )
    if path is None:
        raise ParameterizedSVFRealError(
            "explicit case_manifest path is required"
        )
    try:
        manifest_path = Path(path).expanduser().resolve()
    except (TypeError, ValueError) as exc:
        raise ParameterizedSVFRealError("case_manifest path is invalid") from exc
    assert_no_reparse_in_chain(manifest_path, "case_manifest")
    if not manifest_path.is_file():
        raise ParameterizedSVFRealError(
            f"case_manifest file does not exist: {manifest_path}"
        )
    actual_sha256 = _sha256(manifest_path)
    if actual_sha256 != expected_sha256.lower():
        raise ParameterizedSVFRealError(
            "case_manifest SHA-256 mismatch: "
            f"expected {expected_sha256.lower()}, found {actual_sha256}"
        )
    return manifest_path, actual_sha256


def _verified_stage1_manifest(
    path: str | Path | None, expected_sha256: str
) -> tuple[Path, str]:
    if not isinstance(expected_sha256, str) or re.fullmatch(
        r"[0-9a-fA-F]{64}", expected_sha256
    ) is None:
        raise ParameterizedSVFRealError(
            "explicit stage1_manifest_sha256 is required"
        )
    if path is None:
        raise ParameterizedSVFRealError(
            "explicit frozen Stage-1 manifest path is required"
        )
    try:
        manifest_path = Path(path).expanduser().resolve()
    except (TypeError, ValueError) as exc:
        raise ParameterizedSVFRealError("Stage-1 manifest path is invalid") from exc
    assert_no_reparse_in_chain(manifest_path, "stage1_manifest")
    if not manifest_path.is_file():
        raise ParameterizedSVFRealError(
            f"Stage-1 manifest file does not exist: {manifest_path}"
        )
    actual_sha256 = _sha256(manifest_path)
    if actual_sha256 != expected_sha256.lower():
        raise ParameterizedSVFRealError(
            "Stage-1 manifest SHA-256 mismatch: "
            f"expected {expected_sha256.lower()}, found {actual_sha256}"
        )
    return manifest_path, actual_sha256


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(k, str) for k in value):
        raise ParameterizedSVFRealError(f"{label} must be a string-keyed mapping")
    return value


def _keys(value: Mapping[str, Any], expected: frozenset[str], label: str) -> None:
    unknown, missing = sorted(set(value) - expected), sorted(expected - set(value))
    if unknown:
        raise ParameterizedSVFRealError(f"{label} has unknown keys: {unknown}")
    if missing:
        raise ParameterizedSVFRealError(f"{label} is missing keys: {missing}")


def _pinned_file(root: Path, ref: Any, expected_path: Path,
                 expected_sha: str, label: str) -> tuple[Path, str]:
    ref = _mapping(ref, label)
    _keys(ref, _REFERENCE_KEYS, label)
    if ref["path"] != expected_path.as_posix():
        raise ParameterizedSVFRealError(
            f"{label}.path must be {expected_path.as_posix()!r}"
        )
    if not isinstance(ref["sha256"], str) or ref["sha256"].lower() != expected_sha:
        raise ParameterizedSVFRealError(f"{label}.sha256 must match executed baseline")
    path = (root / expected_path).resolve()
    assert_no_reparse_in_chain(path, label)
    if not path.is_file():
        raise ParameterizedSVFRealError(f"{label} file does not exist: {path}")
    actual = _sha256(path)
    if actual != expected_sha:
        raise ParameterizedSVFRealError(
            f"{label} file SHA-256 mismatch: expected {expected_sha}, found {actual}"
        )
    return path, actual


def load_parameterized_svf_config(
    path: str | Path, *, expected_sha256: str,
    project_root: str | Path | None = None,
) -> ParameterizedSVFConfigFile:
    """Load the strict v1 YAML, matching explicit and referenced file hashes."""
    if not isinstance(expected_sha256, str) or re.fullmatch(
        r"[0-9a-fA-F]{64}", expected_sha256
    ) is None:
        raise ParameterizedSVFRealError("explicit parameterized config SHA-256 is required")
    path = Path(path).expanduser().resolve()
    assert_no_reparse_in_chain(path, "parameterized_svf_config")
    if not path.is_file():
        raise ParameterizedSVFRealError(f"parameterized config does not exist: {path}")
    actual_sha = _sha256(path)
    if actual_sha != expected_sha256.lower():
        raise ParameterizedSVFRealError(
            f"parameterized config sha-256 mismatch: expected {expected_sha256.lower()}, found {actual_sha}"
        )
    root = Path(project_root).expanduser().resolve() if project_root else Path(__file__).resolve().parents[2]
    approved_config_pins = {
        (root / DEFAULT_PARAMETERIZED_CONFIG).resolve(): (
            PILOT_V1_CONFIG_SHA256, "cpu"
        ),
        (root / DEVICE_SAVED_PARAMETERIZED_CONFIG).resolve(): (
            DEVICE_SAVED_CONFIG_SHA256, "device"
        ),
    }
    if path in approved_config_pins:
        pinned_sha, pinned_policy = approved_config_pins[path]
        if actual_sha != pinned_sha:
            raise ParameterizedSVFRealError(
                "versioned parameterized config differs from its approved SHA-256"
            )
    try:
        doc = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except ParameterizedSVFRealError:
        raise
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ParameterizedSVFRealError(f"cannot parse parameterized config: {exc}") from exc
    doc = _mapping(doc, "parameterized config")
    unknown = sorted(set(doc) - _ROOT_KEYS)
    missing = sorted((_ROOT_KEYS - {"saved_tensor_policy"}) - set(doc))
    if unknown:
        raise ParameterizedSVFRealError(
            f"parameterized config has unknown keys: {unknown}"
        )
    if missing:
        raise ParameterizedSVFRealError(
            f"parameterized config is missing keys: {missing}"
        )
    if doc["schema_version"] != 1 or doc["backend"] != BACKEND_ID or doc["mode"] != APPROVED_MODE:
        raise ParameterizedSVFRealError("config must specify schema v1, parameterized_svf, mode A2")
    if doc["basis_id"] != BASIS_ID:
        raise ParameterizedSVFRealError(f"basis_id must be {BASIS_ID!r}")
    saved_tensor_policy = doc.get("saved_tensor_policy", "cpu")
    if saved_tensor_policy not in {"cpu", "device"}:
        raise ParameterizedSVFRealError(
            "saved_tensor_policy must be 'cpu' or 'device'"
        )
    if path in approved_config_pins and saved_tensor_policy != approved_config_pins[path][1]:
        raise ParameterizedSVFRealError(
            "saved_tensor_policy differs from the approved versioned config"
        )
    spacing = doc["control_spacing_mm"]
    if isinstance(spacing, bool) or not isinstance(spacing, (float, int)):
        raise ParameterizedSVFRealError("control_spacing_mm must be numeric")
    try:
        parameterization = ParameterizedSVFConfig(doc["basis_id"], float(spacing))
    except (TypeError, ValueError) as exc:
        raise ParameterizedSVFRealError(str(exc)) from exc

    stage2_path, stage2_sha = _pinned_file(
        root, doc["stage2"], STAGE2_CONFIG, STAGE2_CONFIG_SHA256, "stage2"
    )
    jac_path, jac_sha = _pinned_file(
        root, doc["jacobian_safety"], JACOBIAN_SAFETY_CONFIG,
        JACOBIAN_SAFETY_CONFIG_SHA256, "jacobian_safety",
    )
    fov_path, fov_sha = _pinned_file(
        root, doc["anatomy_fov"], ANATOMY_FOV_CONFIG,
        ANATOMY_FOV_CONFIG_SHA256, "anatomy_fov",
    )
    dose = _mapping(doc["dose_selection"], "dose_selection")
    _keys(dose, _DOSE_KEYS, "dose_selection")
    if dose["aggregation"] != "single" or dose["moving_dose_ids"] != ["plan_1"]:
        raise ParameterizedSVFRealError("v1 requires single C1 moving dose plan_1 only")
    organs = _mapping(doc["organ_weights"], "organ_weights")
    if tuple(organs) != PILOT_ORGANS or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) != 1.0
        for v in organs.values()
    ):
        raise ParameterizedSVFRealError(
            f"v1 requires exactly the five unit-weight ROIs in order {list(PILOT_ORGANS)}"
        )
    opt = _mapping(doc["optimization"], "optimization")
    _keys(opt, _OPTIMIZATION_KEYS, "optimization")
    if (
        opt["resolution_policy"] != "reduced"
        or opt["resolution_reason"] != RESOLUTION_REASON
        or opt["scheduler_mode"] != "fixed"
        or opt["level_factors"] != [4, 2]
        or opt["steps_per_level"] != [150, 100]
        or opt["learning_rates"] != [0.05, 0.02]
    ):
        raise ParameterizedSVFRealError("v1 requires the fixed 4-to-2 150/100 schedule")
    return ParameterizedSVFConfigFile(
        path, actual_sha, BACKEND_ID, APPROVED_MODE, parameterization.basis_id,
        parameterization.control_spacing_mm, stage2_path, stage2_sha,
        jac_path, jac_sha, fov_path, fov_sha,
        MappingProxyType({name: 1.0 for name in PILOT_ORGANS}), "single",
        PILOT_DOSE_IDS, "reduced", RESOLUTION_REASON, "fixed", LEVEL_FACTORS,
        STEPS_PER_LEVEL, LEARNING_RATES, saved_tensor_policy,
    )


def _canonical_config(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    expected = {
        (root / DEFAULT_PARAMETERIZED_CONFIG).resolve(),
        (root / DEVICE_SAVED_PARAMETERIZED_CONFIG).resolve(),
    }
    if path not in expected:
        raise ParameterizedSVFRealError(
            "parameterized_config must be one of the two approved versioned Parameterized-SVF configs"
        )
    assert_no_reparse_in_chain(path, "parameterized_svf_config")
    return path


def _resolve_runtime(*, data_root=None, results_root=None, cache_root=None,
                     case_id: str, case_manifest, case_manifest_sha256: str,
                     stage1_manifest, stage1_manifest_sha256: str, fixed_rtstruct,
                     writer_runtime_root, parameterized_config,
                     parameterized_config_sha256: str, run_id: str, device: str,
                     restart_from=None):
    paths = resolve_project_paths(data_root=data_root, results_root=results_root, cache_root=cache_root)
    case_manifest_path, case_manifest_sha = _verified_case_manifest(
        case_manifest, case_manifest_sha256
    )
    stage1_manifest_path, stage1_manifest_sha = _verified_stage1_manifest(
        stage1_manifest, stage1_manifest_sha256
    )
    config_path = _canonical_config(parameterized_config, Path(paths.project_root))
    config = load_parameterized_svf_config(
        config_path, expected_sha256=parameterized_config_sha256,
        project_root=paths.project_root,
    )
    paths = replace(
        paths,
        cache_root=parameterized_cache_namespace_root(
            paths.cache_root,
            config_sha256=config.sha256,
            saved_tensor_policy=config.saved_tensor_policy,
        ),
    )
    try:
        output = paths.for_case(case_id).backend_mode_run_root(BACKEND_ID, APPROVED_MODE, run_id)
    except (TypeError, ValueError) as exc:
        raise ParameterizedSVFRealError(f"unsafe case_id or run_id: {exc}") from exc
    if stage1_manifest is None or fixed_rtstruct is None:
        raise ParameterizedSVFRealError("explicit frozen Stage-1 manifest and fixed RTSTRUCT are required")
    validate_project_volume_paths(paths)
    _validate_stage2_paths(
        paths, case_manifest=case_manifest_path,
        artifact_manifest=stage1_manifest_path,
        stage2_config=config.stage2_path, scheduler_config_path=None,
        jacobian_safety_config_path=config.jacobian_safety_path,
        anatomy_fov_config_path=config.anatomy_fov_path,
        fixed_rtstruct=Path(fixed_rtstruct),
        restart_from=Path(restart_from) if restart_from is not None else None,
    )
    writer_root = _validate_writer_runtime_root(
        paths, Path(writer_runtime_root) if writer_runtime_root is not None else None
    )
    device = str(device).lower()
    if device not in {"cpu", "cuda"}:
        raise ParameterizedSVFRealError(f"unsupported device: {device}")
    if device == "cuda" and not torch.cuda.is_available():
        raise ParameterizedSVFRealError("requested CUDA device is unavailable; refusing fallback")
    if config.saved_tensor_policy == "device" and (
        device != "cuda" or not torch.cuda.is_available()
    ):
        raise ParameterizedSVFRealError(
            "device saved-tensor policy requires CUDA; refusing fallback"
        )
    if restart_from is not None and not Path(restart_from).is_file():
        raise ParameterizedSVFRealError(f"restart checkpoint does not exist: {restart_from}")
    return (
        paths, config, output, writer_root, device,
        case_manifest_path, case_manifest_sha, stage1_manifest_path,
        stage1_manifest_sha,
    )


def _validate_writer_lease(lease: Any, writer_root: Path) -> None:
    if lease is None:
        raise ParameterizedSVFRealError("run requires an already-held local runtime writer_lease")
    try:
        lease_root = Path(lease.runtime_root).expanduser().resolve()
        held = bool(lease.is_held)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ParameterizedSVFRealError("writer_lease is invalid") from exc
    if lease_root != writer_root:
        raise ParameterizedSVFRealError("writer_lease.runtime_root must match writer_runtime_root")
    if not held:
        raise ParameterizedSVFRealError("writer_lease must already be held")


def _optimizer(config: ParameterizedSVFConfigFile, device: str):
    opt = approved_optimization_config(
        resolution_policy=config.resolution_policy,
        resolution_reason=config.resolution_reason,
        scheduler_mode=config.scheduler_mode,
        jacobian_safety_config_path=config.jacobian_safety_path,
        anatomy_fov_config_path=config.anatomy_fov_path,
        device=device,
    )
    return opt


def _bind_optimizer(opt, cfg):
    opt = bind_anatomy_fov_clinical_rois(opt, cfg.organ_weights)
    opt = bind_image_boundary_constraint_provenance(opt, cfg)
    return bind_local_safe_update_policy(opt, cfg)


def _validate_stage2_contract(config: ParameterizedSVFConfigFile, cfg, opt) -> None:
    experiment = getattr(cfg, "experiment", None)
    weights = getattr(cfg, "weights", None)
    values = tuple(
        float(getattr(weights, field, float("nan")))
        for field in (
            "lambda_CT", "lambda_dose", "lambda_keep", "lambda_smooth",
            "lambda_jac", "lambda_cov",
        )
    )
    if (
        getattr(cfg, "mode", None) != APPROVED_MODE
        or experiment is None
        or tuple(getattr(experiment, "moving_dose_ids", ())) != PILOT_DOSE_IDS
        or not getattr(cfg, "confidence_enabled", False)
        or not getattr(cfg, "dose_enabled", False)
        or values != (1.0, 5.0, 0.02, 0.1, 1.0, 0.0)
        or dict(getattr(cfg, "organ_weights", {})) != dict(PILOT_ORGAN_WEIGHTS)
    ):
        raise ParameterizedSVFRealError(
            "pinned A2 configuration does not match fixed five-ROI plan_1 science"
        )
    if (
        getattr(cfg, "objective_variant", None) is not None
        or getattr(cfg, "boundary_anchor", None) is not None
        or bool(getattr(cfg, "boundary_anchor_provenance", {}))
        or getattr(cfg, "image_boundary_constraint", None) is not None
        or bool(getattr(cfg, "image_boundary_constraint_provenance", {}))
        or getattr(cfg, "local_safe_update_policy", None) is not None
        or getattr(cfg, "smooth_zero_extension_spec", None) is not None
    ):
        raise ParameterizedSVFRealError(
            "v1 rejects experimental objective, local-safe, boundary, and "
            "smooth-zero-extension combinations"
        )
    provenance = getattr(cfg, "stage2_config_provenance", {})
    if (
        provenance.get("sha256") != config.stage2_sha256
        or Path(str(provenance.get("path", ""))).resolve()
        != config.stage2_path.resolve()
    ):
        raise ParameterizedSVFRealError(
            "loaded Stage-2 YAML identity differs from the pinned config"
        )
    if (
        tuple(getattr(opt, "level_factors", ())) != LEVEL_FACTORS
        or tuple(getattr(opt, "steps_per_level", ())) != STEPS_PER_LEVEL
        or tuple(getattr(opt, "learning_rates", ())) != LEARNING_RATES
        or getattr(opt, "scheduler_mode", None) != "fixed"
        or getattr(opt, "scheduler_config", None) is not None
        or getattr(opt, "local_safe_update_policy", None) is not None
        or getattr(opt, "image_boundary_constraint_provenance", None) is not None
        or not getattr(opt, "allow_incomplete_full_resolution", False)
        or not str(getattr(opt, "optimization_resolution_reason", "")).strip()
    ):
        raise ParameterizedSVFRealError(
            "optimizer must be fixed reduced 4-to-2 with 150/100 updates"
        )
    safety = getattr(opt, "jacobian_safety_backtracking", None)
    anatomy = getattr(opt, "anatomy_fov", None)
    if (
        safety is None
        or getattr(safety, "policy_id", None)
        != "fixed_150_100_jacobian_safety_backtracking"
        or getattr(opt, "jacobian_safety_config_sha256", None)
        != config.jacobian_safety_sha256
        or anatomy is None
        or getattr(opt, "anatomy_fov_config_sha256", None)
        != config.anatomy_fov_sha256
        or tuple(getattr(opt, "anatomy_fov_clinical_rois", ())) != PILOT_ORGANS
    ):
        raise ParameterizedSVFRealError(
            "fixed Jacobian/anatomy-FOV safety does not match the pinned five-ROI policies"
        )


def _validate_loaded_inputs(config: ParameterizedSVFConfigFile, inputs, case_id: str) -> str:
    if getattr(inputs, "case_id", None) != case_id:
        raise ParameterizedSVFRealError("loaded Stage-1 case_id does not match request")
    provenance = getattr(inputs, "provenance", None)
    if provenance is None:
        raise ParameterizedSVFRealError("loaded Stage-1 inputs lack provenance")
    loaded = _loaded_dose_selection(provenance, label="loaded Stage-1 provenance")
    if (
        loaded.aggregation != config.dose_aggregation
        or loaded.dose_ids != config.moving_dose_ids
    ):
        raise ParameterizedSVFRealError(
            "loaded Stage-1 selection must be single Course-1 plan_1 only"
        )
    if isinstance(inputs, Mapping):
        has_fixed_dose = any(
            inputs.get(name) is not None
            for name in ("fixed_dose", "C2_dose", "c2_dose")
        )
    else:
        has_fixed_dose = any(
            getattr(inputs, name, None) is not None
            for name in ("fixed_dose", "C2_dose", "c2_dose")
        )
    if has_fixed_dose:
        raise ParameterizedSVFRealError("Course-2 dose must never enter Stage-2")
    return _dose_selection_label(loaded)


def _verify_loaded_rois(
    inputs,
    *,
    after_slab: Callable[[], None] | None = None,
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Validate positive-weight ROIs on source grids with bounded scratch."""
    if after_slab is not None and not callable(after_slab):
        raise TypeError("after_slab must be callable or None")
    mask_groups = {
        group: inputs.get(group) if isinstance(inputs, Mapping) else getattr(inputs, group, None)
        for group in ("M1", "M2")
    }
    missing = {
        group: [name for name in PILOT_ORGANS if masks is None or name not in masks]
        for group, masks in mask_groups.items()
    }
    missing = {group: names for group, names in missing.items() if names}
    if missing:
        raise ParameterizedSVFRealError(
            f"all five positive-weight ROIs must be present in loaded M1 and M2: {missing}"
        )
    verified: dict[str, dict[str, dict[str, float | int]]] = {}
    for group, masks in mask_groups.items():
        verified[group] = {}
        for name in PILOT_ORGANS:
            volume = masks[name]
            data = np.asarray(getattr(volume, "data", None))
            geometry = getattr(volume, "geometry", None)
            if (
                data.ndim != 3
                or geometry is None
                or tuple(data.shape) != tuple(getattr(geometry, "shape_zyx", ()))
            ):
                raise ParameterizedSVFRealError(
                    f"positive-weight ROI {group}.{name} lacks a valid grid-bound mask"
                )
            voxel_count = 0
            for z_start in range(0, data.shape[0], _ROI_OCCUPANCY_SLAB_DEPTH):
                slab = data[
                    z_start : z_start + _ROI_OCCUPANCY_SLAB_DEPTH
                ]
                occupancy = np.isfinite(slab) & (slab >= 0.5)
                voxel_count += int(np.count_nonzero(occupancy))
                del occupancy, slab
                if after_slab is not None:
                    after_slab()
            if voxel_count == 0:
                raise ParameterizedSVFRealError(
                    f"positive-weight ROI {group}.{name} has no occupancy at threshold 0.5"
                )
            spacing = np.asarray(getattr(geometry, "spacing_xyz_mm", ()), dtype=float)
            if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
                raise ParameterizedSVFRealError(
                    f"positive-weight ROI {group}.{name} has invalid physical spacing"
                )
            direction = np.asarray(getattr(geometry, "direction_xyz", ()), dtype=float)
            if direction.shape != (3, 3) or not np.isfinite(direction).all():
                raise ParameterizedSVFRealError(
                    f"positive-weight ROI {group}.{name} has invalid physical direction"
                )
            voxel_volume_cc = (
                abs(float(np.linalg.det(direction)))
                * float(np.prod(spacing))
                / 1000.0
            )
            if not np.isfinite(voxel_volume_cc) or voxel_volume_cc <= 0:
                raise ParameterizedSVFRealError(
                    f"positive-weight ROI {group}.{name} has invalid voxel volume"
                )
            verified[group][name] = {
                "occupancy_threshold": 0.5,
                "voxel_count": voxel_count,
                "volume_cc": float(voxel_count * voxel_volume_cc),
            }
    return verified


def _configuration_files(config: ParameterizedSVFConfigFile) -> dict[str, dict[str, str]]:
    return {
        name: {"path": str(path.resolve()), "sha256": digest}
        for name, path, digest in (
            ("parameterized_svf", config.path, config.sha256),
            ("stage2", config.stage2_path, config.stage2_sha256),
            ("jacobian_safety", config.jacobian_safety_path,
             config.jacobian_safety_sha256),
            ("anatomy_fov", config.anatomy_fov_path,
             config.anatomy_fov_sha256),
        )
    }


def _parameterization_manifest(parameterization) -> dict[str, Any]:
    return {
        **parameterization.identity(),
        "trainable_state": "sparse_control_coefficients",
        "initial_state": "zero",
        "level_transfer": "same coefficients; target geometry only",
    }


def _parameterization_factory(native_geometry, config, device, dtype):
    def factory(geometry, state):
        if not isinstance(state, Mapping):
            raise ParameterizedSVFRealError(
                "parameterized_svf restart requires tagged control coefficient state"
            )
        if (
            state.get("backend") != BACKEND_ID
            or state.get("basis_id") != config.basis_id
            or state.get("control_spacing_mm") != config.control_spacing_mm
        ):
            raise ParameterizedSVFRealError(
                "restart control state differs from the pinned parameterization"
            )
        coefficients = state.get("coefficients")
        if not isinstance(coefficients, torch.Tensor):
            raise ParameterizedSVFRealError("restart is missing exact control coefficients")
        return ParameterizedSVFParameterization(
            native_geometry, geometry, config, device=device, dtype=dtype,
            coefficients=coefficients,
        )
    return factory


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _write_manifest(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(_jsonable(dict(payload)), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _preflight_metadata(report) -> dict[str, Any]:
    metadata = getattr(report, "metadata", {}) or {}
    if not isinstance(metadata, Mapping):
        raise ParameterizedSVFRealError("Stage-2 preflight metadata is invalid")
    return dict(metadata)


def _validate_preflight_report(
    report, config, case_manifest: Path, case_manifest_sha256: str,
    stage1_manifest: Path, stage1_manifest_sha256: str, requested_case_id: str,
) -> dict[str, Any]:
    metadata = _preflight_metadata(report)
    selected_case_id = getattr(report, "case_id", None)
    loaded_case_id = metadata.get("case_id")
    if not isinstance(selected_case_id, str) or not isinstance(loaded_case_id, str):
        raise ParameterizedSVFRealError(
            "preflight did not return selected and loaded case_id values"
        )
    if selected_case_id != requested_case_id or loaded_case_id != requested_case_id:
        raise ParameterizedSVFRealError(
            "preflight selected/loaded case_id does not match requested case_id"
        )
    selected = tuple(
        getattr(report, "selected_dose_ids", None)
        or metadata.get("selected_dose_ids", ())
    )
    organs = getattr(report, "organ_weights", None) or metadata.get(
        "active_organ_weights", metadata.get("organ_weights", {})
    )
    if selected != PILOT_DOSE_IDS or dict(organs) != dict(config.organ_weights):
        raise ParameterizedSVFRealError("preflight dose/ROI selection differs from v1 contract")
    c2_dose_loaded = getattr(report, "c2_dose_loaded", metadata.get("c2_dose_loaded"))
    if c2_dose_loaded is not False:
        raise ParameterizedSVFRealError("Course-2 dose must never be loaded")
    if metadata.get("read_only") is not True or metadata.get("optimization_invoked") is not False:
        raise ParameterizedSVFRealError("Stage-2 preflight must remain read-only")
    stage1_ref = metadata.get("stage1_artifact_manifest")
    if not isinstance(stage1_ref, Mapping):
        raise ParameterizedSVFRealError("preflight did not return a Stage-1 manifest hash")
    reported_path = Path(str(stage1_ref.get("path", ""))).resolve()
    if reported_path != stage1_manifest.resolve():
        raise ParameterizedSVFRealError("preflight Stage-1 manifest path mismatch")
    recorded_sha = stage1_ref.get("sha256")
    if (
        not isinstance(recorded_sha, str)
        or recorded_sha != stage1_manifest_sha256
        or recorded_sha != _sha256(reported_path)
    ):
        raise ParameterizedSVFRealError("preflight Stage-1 manifest SHA-256 mismatch")
    case_ref = metadata.get("case_manifest")
    if not isinstance(case_ref, Mapping):
        raise ParameterizedSVFRealError("preflight did not return a case manifest hash")
    reported_case_path = Path(str(case_ref.get("path", ""))).resolve()
    if reported_case_path != case_manifest.resolve():
        raise ParameterizedSVFRealError("preflight case manifest path mismatch")
    if (
        case_ref.get("sha256") != case_manifest_sha256
        or _sha256(reported_case_path) != case_manifest_sha256
    ):
        raise ParameterizedSVFRealError("preflight case manifest SHA-256 mismatch")
    if getattr(report, "mode", APPROVED_MODE) != APPROVED_MODE:
        raise ParameterizedSVFRealError("preflight did not resolve exact A2 mode")
    return metadata


def preflight_parameterized_svf(
    *, data_root=None, results_root=None, cache_root=None, case_id: str,
    case_manifest, case_manifest_sha256: str,
    stage1_manifest, stage1_manifest_sha256: str, fixed_rtstruct,
    writer_runtime_root, parameterized_config,
    parameterized_config_sha256: str, run_id: str, device="cpu",
) -> ParameterizedSVFRealResult:
    (
        paths, config, output, _writer_root, device,
        case_manifest_path, case_manifest_sha, stage1_manifest_path,
        stage1_manifest_sha,
    ) = _resolve_runtime(
        data_root=data_root, results_root=results_root, cache_root=cache_root,
        case_id=case_id, case_manifest=case_manifest,
        case_manifest_sha256=case_manifest_sha256,
        stage1_manifest=stage1_manifest,
        stage1_manifest_sha256=stage1_manifest_sha256,
        fixed_rtstruct=fixed_rtstruct, writer_runtime_root=writer_runtime_root,
        parameterized_config=parameterized_config,
        parameterized_config_sha256=parameterized_config_sha256,
        run_id=run_id, device=device,
    )
    base = preflight_stage2(
        data_root=paths.data_root, results_root=paths.results_root,
        cache_root=paths.cache_root, case_id=None,
        case_manifest=case_manifest_path,
        stage1_manifest=stage1_manifest_path, fixed_rtstruct=Path(fixed_rtstruct),
        mode=config.mode, organ_weights=dict(config.organ_weights),
        stage2_config=config.stage2_path, device=device,
        resolution_policy=config.resolution_policy,
        resolution_reason=config.resolution_reason,
        scheduler_mode=config.scheduler_mode,
        jacobian_safety_config_path=config.jacobian_safety_path,
        anatomy_fov_config_path=config.anatomy_fov_path,
    )
    metadata = _validate_preflight_report(
        base, config, case_manifest_path, case_manifest_sha,
        stage1_manifest_path, stage1_manifest_sha, case_id,
    )
    payload = dict(base.to_dict()) if hasattr(base, "to_dict") else dict(metadata)
    ready = bool(getattr(base, "ready", False))
    payload.update({
        "status": "ready" if ready else "blocked", "command": "preflight",
        "backend": BACKEND_ID, "mode": APPROVED_MODE, "run_id": run_id,
        "output_directory": str(output),
        "result_namespace": output.relative_to(paths.results_root).as_posix(),
        "basis_id": config.basis_id,
        "control_spacing_mm": config.control_spacing_mm,
        "organ_weights": dict(config.organ_weights),
        "configuration_files": _configuration_files(config),
        "parameterization": {
            "backend": BACKEND_ID, "basis_id": config.basis_id,
            "control_spacing_mm": config.control_spacing_mm,
            "coordinate_system": "LPS", "velocity_units": "physical_mm",
            "component_order": "LPS_xyz",
        },
        "optimizer": {
            "level_factors": list(config.level_factors),
            "steps_per_level": list(config.steps_per_level),
            "learning_rates": list(config.learning_rates),
            "scheduler_mode": "fixed",
        },
        "selected_dose_ids": list(PILOT_DOSE_IDS),
        "c2_dose_loaded": False, "read_only": True,
        "optimization_invoked": False,
        "case_manifest": {
            "path": str(case_manifest_path), "sha256": case_manifest_sha,
        },
        "stage1_artifact_manifest": {
            "path": str(stage1_manifest_path), "sha256": stage1_manifest_sha,
        },
    })
    return ParameterizedSVFRealResult(
        "ready" if ready else "blocked", "preflight", output, payload
    )


def run_parameterized_svf(
    *, data_root=None, results_root=None, cache_root=None, case_id: str,
    case_manifest, case_manifest_sha256: str,
    stage1_manifest, stage1_manifest_sha256: str, fixed_rtstruct,
    writer_runtime_root, parameterized_config,
    parameterized_config_sha256: str, run_id: str, device="cpu",
    restart_from=None, writer_lease=None,
) -> ParameterizedSVFRealResult:
    (
        paths, config, declared_output, writer_root, device,
        case_manifest_path, case_manifest_sha, stage1_manifest_path,
        stage1_manifest_sha,
    ) = _resolve_runtime(
        data_root=data_root, results_root=results_root, cache_root=cache_root,
        case_id=case_id, case_manifest=case_manifest,
        case_manifest_sha256=case_manifest_sha256,
        stage1_manifest=stage1_manifest,
        stage1_manifest_sha256=stage1_manifest_sha256,
        fixed_rtstruct=fixed_rtstruct, writer_runtime_root=writer_runtime_root,
        parameterized_config=parameterized_config,
        parameterized_config_sha256=parameterized_config_sha256,
        run_id=run_id, device=device, restart_from=restart_from,
    )
    _validate_writer_lease(writer_lease, writer_root)
    assert_no_reparse_in_chain(declared_output, "parameterized_svf result namespace")
    if declared_output.exists():
        raise ParameterizedSVFRealError(f"result namespace already exists: {declared_output}")

    prepared = _prepare_stage2(
        data_root=paths.data_root, results_root=paths.results_root,
        cache_root=paths.cache_root, case_id=None,
        case_manifest=case_manifest_path,
        artifact_manifest=stage1_manifest_path, mode=config.mode,
        organ_weights=dict(config.organ_weights), stage2_config=config.stage2_path,
        fixed_rtstruct=Path(fixed_rtstruct),
        confidence_preparer=partial(
            prepare_parameterized_runtime_confidence,
            expected_stage1_manifest_sha256=stage1_manifest_sha,
        ),
    )
    prepared_paths, selected, source, inputs, cfg, confidence = prepared
    selected_case_id = getattr(getattr(selected, "spec", None), "case_id", None)
    if selected_case_id != case_id:
        raise ParameterizedSVFRealError(
            "prepared selected case_id does not match requested case_id"
        )
    selected_case_manifest = Path(
        getattr(selected, "manifest_path", "")
    ).resolve()
    if selected_case_manifest != case_manifest_path:
        raise ParameterizedSVFRealError(
            "prepared case manifest path differs from the explicit input"
        )
    if _sha256(selected_case_manifest) != case_manifest_sha:
        raise ParameterizedSVFRealError(
            "prepared case manifest SHA-256 differs from the explicit input"
        )
    source_manifest = Path(getattr(source, "manifest_path", "")).resolve()
    loaded_manifest = Path(
        getattr(getattr(inputs, "provenance", None), "manifest_path", "")
    ).resolve()
    if source_manifest != stage1_manifest_path or loaded_manifest != stage1_manifest_path:
        raise ParameterizedSVFRealError(
            "prepared Stage-1 manifest path differs from the explicit input"
        )
    if _sha256(stage1_manifest_path) != stage1_manifest_sha:
        raise ParameterizedSVFRealError(
            "Stage-1 manifest changed during preparation (SHA-256 mismatch)"
        )
    confidence_runtime = _parameterized_confidence_run_provenance(
        confidence, inputs, cfg,
        expected_stage1_manifest_sha256=stage1_manifest_sha,
    )
    if (
        confidence_runtime["identity"]["stage1_manifest_sha256"]
        != stage1_manifest_sha
        or _sha256(stage1_manifest_path) != stage1_manifest_sha
    ):
        raise ParameterizedSVFRealError(
            "parameterized confidence cache is not bound to the pinned Stage-1 manifest"
        )
    if getattr(inputs, "case_id", None) != case_id:
        raise ParameterizedSVFRealError("loaded Stage-1 case_id does not match request")
    dose_selection = _validate_loaded_inputs(config, inputs, case_id)
    verified_roi_masks = _verify_loaded_rois(
        inputs, after_slab=stage2_real.trim_own_working_set
    )
    active_organ_names = tuple(
        name for name, weight in cfg.organ_weights.items() if float(weight) > 0.0
    )
    native_dose_cache = prepare_parameterized_native_dose_cache(
        inputs,
        paths.cache_root,
        expected_stage1_manifest_sha256=stage1_manifest_sha,
        active_organ_names=active_organ_names,
    )
    inputs = native_dose_cache.bind(inputs)
    native_dose_cache_runtime = {
        "preparer": "prepare_parameterized_native_dose_cache",
        "cache_schema": _NATIVE_DOSE_CACHE_SCHEMA,
        "cache_directory": str(native_dose_cache.cache_dir),
        "cache_manifest_path": str(native_dose_cache.manifest_path),
        "cache_manifest_sha256": native_dose_cache.manifest_sha256,
        "identity": native_dose_cache.identity,
    }
    optimization = _bind_optimizer(_optimizer(config, device), cfg)
    _validate_stage2_contract(config, cfg, optimization)
    fixed_identity = stage2_real._verify_optional_fixed_rtstruct(
        source, Path(fixed_rtstruct)
    )
    geometry = getattr(getattr(inputs, "I2", None), "geometry", None)
    if geometry is None:
        raise ParameterizedSVFRealError("fixed C2 input does not provide a geometry")
    parameterization_config = config.parameterization_config()
    parameterization = ParameterizedSVFParameterization(
        geometry, geometry, parameterization_config, device=device,
        dtype=optimization.dtype,
    )
    factory = _parameterization_factory(
        geometry, parameterization_config, device, optimization.dtype
    )

    output = prepared_paths.for_case(case_id).backend_mode_run_root(
        BACKEND_ID, APPROVED_MODE, run_id
    )
    if output.resolve() != declared_output.resolve():
        raise ParameterizedSVFRealError("backend output namespace changed during preparation")
    results_root_path = Path(prepared_paths.results_root).resolve()
    try:
        output.resolve().relative_to(results_root_path)
    except ValueError as exc:
        raise ParameterizedSVFRealError("output namespace escapes results_root") from exc
    assert_no_reparse_in_chain(output, "parameterized_svf result namespace")
    if output.exists():
        raise ParameterizedSVFRealError(f"result namespace already exists: {output}")
    output.mkdir(parents=True, exist_ok=False)

    representation = _parameterization_manifest(parameterization)
    manifest = _provenance_metadata(
        prepared_paths, selected, source, inputs, cfg, confidence, optimization,
        config.resolution_reason, fixed_identity,
    )
    manifest.update({
        "backend": BACKEND_ID, "mode": APPROVED_MODE, "run_id": run_id,
        "run_status": "starting", "output_directory": str(output),
        "result_namespace": output.relative_to(prepared_paths.results_root).as_posix(),
        "selected_dose_ids": list(PILOT_DOSE_IDS),
        "dose_aggregation": "single", "c2_dose_loaded": False,
        "case_manifest": {
            "path": str(case_manifest_path), "sha256": case_manifest_sha,
        },
        "stage1_artifact_manifest": {
            "path": str(stage1_manifest_path), "sha256": stage1_manifest_sha,
        },
        "confidence_runtime": confidence_runtime,
        "native_dose_cache": native_dose_cache_runtime,
        "configuration_files": _configuration_files(config),
        "parameterization_config": {
            "path": str(config.path.resolve()), "sha256": config.sha256,
        },
        "saved_tensor_policy": config.saved_tensor_policy,
        "parameterization": representation,
        "organ_weights": dict(config.organ_weights),
        "active_organ_weights": dict(cfg.organ_weights),
        "active_roi_masks_verified": verified_roi_masks,
        "optimizer": {
            "scheduler_mode": "fixed", "level_factors": list(LEVEL_FACTORS),
            "steps_per_level": list(STEPS_PER_LEVEL),
            "learning_rates": list(LEARNING_RATES),
            "resolution_reason": config.resolution_reason,
        },
    })
    manifest_path = output / "run_manifest.json"
    _write_manifest(manifest_path, manifest)
    try:
        result = run_stage2(
            inputs=inputs, frozen_confidence=confidence,
            parameterization=parameterization,
            objective=_build_objective(
                inputs,
                cfg,
                after_native_scan=stage2_real.trim_own_working_set,
            ), run_config=optimization,
            output_dir=output, mode=APPROVED_MODE, experiment=cfg.experiment,
            case_id=case_id, experiment_id=APPROVED_MODE,
            dose_selection=dose_selection, restart_from=restart_from,
            parameterization_factory=factory, run_id=run_id,
            saved_tensor_policy=config.saved_tensor_policy,
            parameterized_input_identity={
                "stage1_manifest_sha256": stage1_manifest_sha,
                "case_manifest_sha256": case_manifest_sha,
                "native_dose_cache_manifest_sha256": native_dose_cache.manifest_sha256,
            },
            after_materialized_field=stage2_real.trim_own_working_set,
            after_anatomy_roi_materialized=stage2_real.trim_own_working_set,
            after_final_field_release=stage2_real.trim_own_working_set,
            native_anatomy_fov_fn=_bounded_native_anatomy_fov,
            native_anatomy_fov_runtime={
                "schema": "native_anatomy_fov_runtime_v1",
                "execution_scope": "native_finalization_only",
                "identity_operator": "src.stage2.native_memory.identity_residual_validity_chunked",
                "candidate_operator": "src.stage2.native_memory.residual_pull_centers_in_fov_chunked_cpu",
                "chunk_depth": PARAMETERIZED_NATIVE_FOV_CHUNK_DEPTH,
            },
            after_native_anatomy_roi=stage2_real.trim_own_working_set,
            resample_scalar_field=make_bounded_parameterized_scalar_resampler(
                after_slab=stage2_real.trim_own_working_set
            ),
            native_jacobian_fn=partial(
                physical_pull_jacobian_chunked,
                chunk_depth=PARAMETERIZED_NATIVE_JACOBIAN_CHUNK_DEPTH,
            ),
            native_integrator_fn=partial(
                exp_svf_chunked_cpu,
                chunk_depth=PARAMETERIZED_NATIVE_INTEGRATION_CHUNK_DEPTH,
                trim_after_step=False,
            ),
            native_integrator_runtime={
                "schema": "native_integration_runtime_v1",
                "operator": "src.stage2.native_memory.exp_svf_chunked_cpu",
                "execution_scope": "native_finalization_only",
                "chunk_depth": PARAMETERIZED_NATIVE_INTEGRATION_CHUNK_DEPTH,
                "trim_after_step": False,
            },
        )
    except Exception as exc:
        manifest.update(run_status="failed", failure_reason=str(exc))
        _write_manifest(manifest_path, manifest)
        raise
    run_status = getattr(result, "status", None)
    if not isinstance(run_status, str) or not run_status.strip():
        manifest.update(
            run_status="failed",
            failure_reason="optimizer returned no explicit run status",
        )
        _write_manifest(manifest_path, manifest)
        raise ParameterizedSVFRealError(
            "optimizer returned no explicit run status; recorded run as failed"
        )
    manifest["run_status"] = run_status
    manifest["failure_reason"] = getattr(result, "failure_reason", None)
    result_provenance = getattr(result, "provenance", None)
    if result_provenance is not None:
        result_provenance = (
            dict(result_provenance)
            if isinstance(result_provenance, Mapping)
            else result_provenance
        )
        if isinstance(result_provenance, dict):
            result_provenance.update(
                output_directory=str(output), run_id=run_id, case_id=case_id
            )
        manifest["stage2_result_provenance"] = _jsonable(result_provenance)
    manifest["read_only_evaluation"] = {
        "status": "not_run",
        "instruction": "run evaluate --run-dir in a separate process after optimization",
    }
    _write_manifest(manifest_path, manifest)
    return ParameterizedSVFRealResult(
        run_status, "run", output,
        {
            "backend": BACKEND_ID, "mode": APPROVED_MODE,
            "case_id": case_id, "run_id": run_id,
            "parameterization": representation,
            "configuration_files": _configuration_files(config),
            "selected_dose_ids": list(PILOT_DOSE_IDS),
            "active_organ_weights": dict(cfg.organ_weights),
            "active_roi_masks_verified": verified_roi_masks,
            "case_manifest": {
                "path": str(case_manifest_path), "sha256": case_manifest_sha,
            },
            "stage1_artifact_manifest": {
                "path": str(stage1_manifest_path), "sha256": stage1_manifest_sha,
            },
            "native_dose_cache": native_dose_cache_runtime,
            "c2_dose_loaded": False,
            "read_only_evaluation": "not_run",
            "failure_reason": getattr(result, "failure_reason", None),
        },
    )


__all__ = [
    "ParameterizedSVFConfigFile", "ParameterizedSVFRealError",
    "ParameterizedSVFRealResult", "load_parameterized_svf_config",
    "prepare_parameterized_runtime_confidence",
    "ParameterizedNativeDoseCache", "prepare_parameterized_native_dose_cache",
    "preflight_parameterized_svf", "run_parameterized_svf",
]
