"""Hash-bound, out-of-Stage-1 P014 smooth-dose-extension sidecars.

The native RTDOSE and authoritative REG are sampled plane by plane. No
original Stage-1 dose/support array is modified, and invalid REG points are
stored as NaN with a separate false validity flag, never as modeled 0 Gy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.stage1.dicom.dose_extension import (
    raw_dose_domain_distance_mm,
    sample_smooth_zero_extension,
)
from src.stage1.dicom.registration import RayStationPullTransform
from src.stage1.dicom.types import NativeDoseGrid
from src.stage1.geometry import SpatialGeometry, same_grid


MODEL_ID = "p014_smooth_zero_extension_v1"
_ARRAYS = {
    "native_dose_gy": ("E1.npy", "float64", "native"),
    "fixed_dose_gy": ("E_RS.npy", "float64", "fixed"),
    "native_raw_support": ("raw_support_native.npy", "bool", "native"),
    "fixed_raw_support": ("raw_support_fixed.npy", "bool", "fixed"),
    "native_extension_support": ("extension_support_native.npy", "bool", "native"),
    "fixed_extension_support": ("extension_support_fixed.npy", "bool", "fixed"),
    "fixed_reg_validity": ("reg_validity_fixed.npy", "bool", "fixed"),
}


@dataclass(frozen=True)
class SmoothZeroExtensionBundle:
    manifest_path: Path
    metadata: dict[str, Any]
    native_dose_gy: np.ndarray
    fixed_dose_gy: np.ndarray
    native_raw_support: np.ndarray
    fixed_raw_support: np.ndarray
    native_extension_support: np.ndarray
    fixed_extension_support: np.ndarray
    fixed_reg_validity: np.ndarray


@dataclass(frozen=True)
class SmoothZeroExtensionLevelArrays:
    dose_gy: np.ndarray
    raw_support: np.ndarray
    extension_support: np.ndarray
    reg_validity: np.ndarray


@dataclass
class SmoothZeroExtensionRuntime:
    """Verified opt-in data used by the loss and exact source-support guard."""

    bundle: SmoothZeroExtensionBundle
    raw_dose: NativeDoseGrid
    registration: RayStationPullTransform
    native_geometry: SpatialGeometry
    fixed_geometry: SpatialGeometry
    _level_cache: list[tuple[SpatialGeometry, SmoothZeroExtensionLevelArrays]] = field(
        default_factory=list, repr=False
    )

    def __post_init__(self) -> None:
        if self.bundle.metadata.get("schema") != MODEL_ID:
            raise ValueError("smooth zero-extension runtime schema mismatch")
        if not isinstance(self.raw_dose, NativeDoseGrid) or not isinstance(
            self.registration, RayStationPullTransform
        ):
            raise TypeError("runtime requires native RTDOSE and authoritative REG")
        if self.bundle.metadata.get("native_geometry") != _geometry_record(
            self.native_geometry
        ) or self.bundle.metadata.get("fixed_geometry") != _geometry_record(
            self.fixed_geometry
        ):
            raise ValueError("smooth zero-extension runtime geometry mismatch")

    def level_arrays(self, geometry: SpatialGeometry) -> SmoothZeroExtensionLevelArrays:
        if not isinstance(geometry, SpatialGeometry):
            raise TypeError("level geometry must be SpatialGeometry")
        for cached_geometry, arrays in self._level_cache:
            if same_grid(cached_geometry, geometry):
                return arrays
        if same_grid(geometry, self.fixed_geometry):
            arrays = SmoothZeroExtensionLevelArrays(
                self.bundle.fixed_dose_gy,
                self.bundle.fixed_raw_support,
                self.bundle.fixed_extension_support,
                self.bundle.fixed_reg_validity,
            )
        else:
            shape = geometry.shape_zyx
            modeled = np.empty(shape, dtype=np.float64)
            raw = np.zeros(shape, dtype=bool)
            extension = np.zeros(shape, dtype=bool)
            validity = np.zeros(shape, dtype=bool)
            for z in range(shape[0]):
                points = _plane_points(geometry, z)
                mapped, valid = self.registration.map_points_xyz(points)
                values = np.full(len(points), np.nan, dtype=np.float64)
                source = np.zeros(len(points), dtype=bool)
                band = np.zeros(len(points), dtype=bool)
                if np.any(valid):
                    samples = sample_smooth_zero_extension(
                        self.raw_dose,
                        mapped[valid],
                        width_mm=float(self.bundle.metadata["width_mm"]),
                    )
                    values[valid] = samples.dose_gy
                    source[valid] = samples.raw_support
                    band[valid] = samples.extension_support
                modeled[z] = values.reshape(shape[1:])
                raw[z] = source.reshape(shape[1:])
                extension[z] = band.reshape(shape[1:])
                validity[z] = valid.reshape(shape[1:])
            arrays = SmoothZeroExtensionLevelArrays(
                modeled, raw, extension, validity
            )
        self._level_cache.append((geometry, arrays))
        return arrays

    def raw_distance_at_fixed_points(
        self, points_xyz_mm: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply the authoritative C2->C1 REG before measuring raw-grid distance."""
        points = np.asarray(points_xyz_mm, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("fixed points must be finite physical LPS (N,3)")
        mapped, valid = self.registration.map_points_xyz(points)
        distance = np.full(len(points), np.nan, dtype=np.float64)
        if np.any(valid):
            distance[valid] = raw_dose_domain_distance_mm(
                self.raw_dose.geometry, mapped[valid]
            )
        return mapped, valid, distance


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _geometry_record(geometry: SpatialGeometry) -> dict[str, Any]:
    return {
        "shape_zyx": list(geometry.shape_zyx),
        "spacing_xyz_mm": list(geometry.spacing_xyz_mm),
        "origin_xyz_mm": list(geometry.origin_xyz_mm),
        "direction_xyz": np.asarray(geometry.direction_xyz).tolist(),
        "coordinate_system": "LPS",
    }


def _plane_points(geometry: SpatialGeometry, z: int) -> np.ndarray:
    y_size, x_size = geometry.shape_zyx[1:]
    yy, xx = np.meshgrid(
        np.arange(y_size, dtype=np.float64) * geometry.spacing_xyz_mm[1],
        np.arange(x_size, dtype=np.float64) * geometry.spacing_xyz_mm[0],
        indexing="ij",
    )
    local = np.stack(
        (xx, yy, np.full_like(xx, z * geometry.spacing_xyz_mm[2])), axis=-1
    )
    return (
        local.reshape(-1, 3) @ geometry.direction_xyz.T
        + np.asarray(geometry.origin_xyz_mm)
    )


def _hex(value: str, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdefABCDEF" for character in value
    ):
        raise ValueError(f"{name} must be a SHA-256 hex digest")
    return value.lower()


def write_smooth_zero_extension_bundle(
    *,
    dose: NativeDoseGrid,
    registration: RayStationPullTransform,
    native_geometry: SpatialGeometry,
    fixed_geometry: SpatialGeometry,
    width_mm: float,
    output_dir: str | Path,
    stage1_sha256: str,
    dose_sha256: str,
    registration_sha256: str,
) -> Path:
    """Create a new immutable-identity sidecar directory, never overwrite one."""
    if not isinstance(dose, NativeDoseGrid):
        raise TypeError("dose must be NativeDoseGrid")
    if not isinstance(registration, RayStationPullTransform):
        raise TypeError("registration must be RayStationPullTransform")
    if not isinstance(native_geometry, SpatialGeometry) or not isinstance(
        fixed_geometry, SpatialGeometry
    ):
        raise TypeError("native_geometry and fixed_geometry must be SpatialGeometry")
    width = float(width_mm)
    if not np.isfinite(width) or width <= 0:
        raise ValueError("width_mm must be finite and positive")
    sources = {
        "stage1_sha256": _hex(stage1_sha256, "stage1_sha256"),
        "dose_sha256": _hex(dose_sha256, "dose_sha256"),
        "registration_sha256": _hex(registration_sha256, "registration_sha256"),
    }
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    maps = {
        key: np.lib.format.open_memmap(
            root / filename,
            mode="w+",
            dtype=np.dtype(dtype),
            shape=(native_geometry if domain == "native" else fixed_geometry).shape_zyx,
        )
        for key, (filename, dtype, domain) in _ARRAYS.items()
    }
    for domain, geometry in (("native", native_geometry), ("fixed", fixed_geometry)):
        for z in range(geometry.shape_zyx[0]):
            points = _plane_points(geometry, z)
            if domain == "fixed":
                mapped, valid = registration.map_points_xyz(points)
            else:
                mapped, valid = points, np.ones(points.shape[0], dtype=bool)
            values = np.full(points.shape[0], np.nan, dtype=np.float64)
            raw = np.zeros(points.shape[0], dtype=bool)
            extension = np.zeros(points.shape[0], dtype=bool)
            if np.any(valid):
                samples = sample_smooth_zero_extension(
                    dose, mapped[valid], width_mm=width
                )
                values[valid] = samples.dose_gy
                raw[valid] = samples.raw_support
                extension[valid] = samples.extension_support
            shape_yx = geometry.shape_zyx[1:]
            maps[f"{domain}_dose_gy"][z] = values.reshape(shape_yx)
            maps[f"{domain}_raw_support"][z] = raw.reshape(shape_yx)
            maps[f"{domain}_extension_support"][z] = extension.reshape(shape_yx)
            if domain == "fixed":
                maps["fixed_reg_validity"][z] = valid.reshape(shape_yx)
    for value in maps.values():
        value.flush()
    del maps
    arrays = {
        key: {
            "path": filename,
            "sha256": _sha256(root / filename),
            "bytes": (root / filename).stat().st_size,
            "dtype": dtype,
            "shape_zyx": list(
                (native_geometry if domain == "native" else fixed_geometry).shape_zyx
            ),
        }
        for key, (filename, dtype, domain) in _ARRAYS.items()
    }
    manifest = {
        "schema": MODEL_ID,
        "width_mm": width,
        "dose_unit": "Gy",
        "physical_coordinate_system": "LPS",
        "source": sources,
        "native_geometry": _geometry_record(native_geometry),
        "fixed_geometry": _geometry_record(fixed_geometry),
        "arrays": arrays,
        "invalid_reg_policy": "NaN_dose_with_separate_false_validity; never impute",
        "raw_support_policy": "inside original RTDOSE frame-center domain",
        "extension_support_policy": "outside raw RTDOSE, positive distance < width_mm",
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def load_smooth_zero_extension_bundle(
    manifest_path: str | Path,
    *,
    stage1_sha256: str,
    dose_sha256: str,
    registration_sha256: str,
    expected_width_mm: float,
    native_geometry: SpatialGeometry | None = None,
    fixed_geometry: SpatialGeometry | None = None,
) -> SmoothZeroExtensionBundle:
    supplied_path = Path(manifest_path).absolute()
    if supplied_path.is_symlink():
        raise ValueError("smooth zero-extension manifest is linked")
    path = supplied_path.resolve()
    if not path.is_file():
        raise ValueError("smooth zero-extension manifest is missing or linked")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != MODEL_ID:
        raise ValueError("smooth zero-extension schema mismatch")
    if float(manifest.get("width_mm", -1)) != float(expected_width_mm):
        raise ValueError("smooth zero-extension width mismatch")
    for field, expected in (
        ("stage1_sha256", stage1_sha256),
        ("dose_sha256", dose_sha256),
        ("registration_sha256", registration_sha256),
    ):
        if manifest.get("source", {}).get(field) != _hex(expected, field):
            raise ValueError(f"smooth zero-extension {field} mismatch")
    for name, expected_geometry in (
        ("native_geometry", native_geometry),
        ("fixed_geometry", fixed_geometry),
    ):
        if expected_geometry is not None and manifest.get(name) != _geometry_record(
            expected_geometry
        ):
            raise ValueError(f"smooth zero-extension {name} mismatch")
    if set(manifest.get("arrays", {})) != set(_ARRAYS):
        raise ValueError("smooth zero-extension array inventory mismatch")
    loaded: dict[str, np.ndarray] = {}
    for key, (filename, dtype, domain) in _ARRAYS.items():
        entry = manifest["arrays"][key]
        if entry.get("path") != filename or entry.get("dtype") != dtype:
            raise ValueError(f"smooth zero-extension {key} metadata mismatch")
        supplied_item = path.parent / filename
        if supplied_item.is_symlink():
            raise ValueError(f"smooth zero-extension {key} path is linked")
        item = supplied_item.resolve()
        if item.parent != path.parent or not item.is_file():
            raise ValueError(f"smooth zero-extension {key} path is missing or linked")
        if item.stat().st_size != entry.get("bytes") or _sha256(item) != entry.get("sha256"):
            raise ValueError(f"smooth zero-extension {key} SHA-256/size mismatch")
        array = np.load(item, mmap_mode="r", allow_pickle=False)
        expected_shape = tuple(manifest[f"{domain}_geometry"]["shape_zyx"])
        if tuple(array.shape) != expected_shape or array.dtype != np.dtype(dtype):
            raise ValueError(f"smooth zero-extension {key} shape/dtype mismatch")
        loaded[key] = array
    for domain in ("native", "fixed"):
        dose_values = loaded[f"{domain}_dose_gy"]
        validity = loaded["fixed_reg_validity"] if domain == "fixed" else None
        for z in range(dose_values.shape[0]):
            values = dose_values[z]
            if validity is None:
                if not np.isfinite(values).all() or np.any(values < 0):
                    raise ValueError("native extension dose contains invalid values")
            else:
                valid = validity[z]
                if not np.isfinite(values[valid]).all() or np.any(values[valid] < 0):
                    raise ValueError("fixed extension dose is invalid on valid REG points")
                if not np.isnan(values[~valid]).all():
                    raise ValueError("invalid REG points must be NaN, not 0 Gy")
                if np.any(loaded["fixed_raw_support"][z][~valid]) or np.any(
                    loaded["fixed_extension_support"][z][~valid]
                ):
                    raise ValueError("invalid REG points cannot claim dose support")
    return SmoothZeroExtensionBundle(path, manifest, **loaded)


__all__ = [
    "MODEL_ID", "SmoothZeroExtensionBundle", "SmoothZeroExtensionLevelArrays",
    "SmoothZeroExtensionRuntime", "write_smooth_zero_extension_bundle",
    "load_smooth_zero_extension_bundle",
]
