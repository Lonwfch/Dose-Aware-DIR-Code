"""Disk-backed, value-equivalent frozen confidence for large opt-in P014 grids.

The arithmetic is the established float64 confidence calculation. Native
arrays and temporary convolution fields are mapped from a versioned cache so
their complete volumes need not remain resident in host RAM.
"""

from __future__ import annotations

import math
import hashlib
import json
import os
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

from src.stage1.geometry import SpatialGeometry, same_grid
from .gradients import physical_gradient
from .intensity import high_hu_confidence
from .types import ConfidenceConfig


@dataclass(frozen=True)
class DiskBoundedRuntimeConfidence:
    C_safe: torch.Tensor
    C_A: torch.Tensor
    W_CT: torch.Tensor
    W_keep: torch.Tensor
    metadata: Mapping[str, Any]
    cache_dir: Path


def trim_own_working_set() -> None:
    """Release reclaimable pages held by this process; never touch other apps."""
    import os
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
    psapi.EmptyWorkingSet.restype = wintypes.BOOL
    if not psapi.EmptyWorkingSet(kernel32.GetCurrentProcess()):
        error = ctypes.get_last_error()
        raise OSError(error, f"EmptyWorkingSet failed with Windows error {error}")


def _array(value: Any, geometry: SpatialGeometry, name: str) -> np.ndarray:
    value_geometry = getattr(value, "geometry", None)
    if value_geometry is not None and not same_grid(value_geometry, geometry):
        raise ValueError(f"{name} geometry does not match confidence geometry")
    array = value.data if value_geometry is not None else value
    array = np.asarray(array)
    if array.ndim != 3 or tuple(array.shape) != geometry.shape_zyx or np.iscomplexobj(array):
        raise ValueError(f"{name} must be a real 3-D array on exact C2 geometry")
    return array


def _memmap(root: Path, name: str, dtype: np.dtype, shape: tuple[int, ...]) -> np.memmap:
    return np.lib.format.open_memmap(root / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)


def _slabs(z_size: int, depth: int):
    for start in range(0, z_size, depth):
        yield slice(start, min(z_size, start + depth))


def _disk_backed_percentile(
    magnitude: np.ndarray,
    valid: np.ndarray,
    percentile: float,
    *,
    cache_dir: Path,
    chunk_depth: int,
) -> tuple[float, int]:
    """Compute NumPy's linear percentile without a full-volume sample copy."""
    magnitude_shape = tuple(getattr(magnitude, "shape", ()))
    valid_shape = tuple(getattr(valid, "shape", ()))
    if len(magnitude_shape) != 3 or magnitude_shape != valid_shape:
        raise ValueError("magnitude and validity arrays must share one 3-D shape")
    if type(chunk_depth) is not int or chunk_depth < 1:
        raise ValueError("chunk_depth must be a positive integer")
    if (
        isinstance(percentile, (bool, np.bool_))
        or not isinstance(percentile, (int, float, np.integer, np.floating))
        or not math.isfinite(float(percentile))
        or not 0 < float(percentile) <= 100
    ):
        raise ValueError("percentile must be finite and in (0, 100]")
    percentile = float(percentile)

    def selection_mask(core: slice) -> np.ndarray:
        mask = np.isfinite(magnitude[core])
        np.logical_and(mask, valid[core], out=mask)
        return mask

    sample_count = sum(
        int(np.count_nonzero(selection_mask(core)))
        for core in _slabs(magnitude_shape[0], chunk_depth)
    )
    if sample_count == 0:
        return 0.0, 0

    scratch_dir = Path(cache_dir)
    sample_dtype = np.result_type(
        np.dtype(getattr(magnitude, "dtype", np.float64)), np.float64
    )
    descriptor, scratch_name = tempfile.mkstemp(
        prefix=".gradient-percentile-", suffix=".npy", dir=scratch_dir
    )
    scratch_path = Path(scratch_name)
    samples: np.memmap | None = None
    try:
        os.close(descriptor)
        samples = np.lib.format.open_memmap(
            scratch_path,
            mode="w+",
            dtype=sample_dtype,
            shape=(sample_count,),
        )
        offset = 0
        for core in _slabs(magnitude_shape[0], chunk_depth):
            slab = magnitude[core]
            selected = slab[selection_mask(core)]
            next_offset = offset + selected.size
            if next_offset > sample_count:
                raise ValueError("magnitude/validity values changed during percentile selection")
            samples[offset:next_offset] = selected
            offset = next_offset
        if offset != sample_count:
            raise ValueError("magnitude/validity values changed during percentile selection")
        samples.flush()
        value = np.percentile(
            samples,
            percentile,
            method="linear",
            overwrite_input=True,
        )
        return float(value), sample_count
    finally:
        try:
            if samples is not None:
                mapped_file = getattr(samples, "_mmap", None)
                if mapped_file is not None:
                    mapped_file.close()
        finally:
            try:
                scratch_path.unlink()
            except FileNotFoundError:
                pass


def _tensor_part(array: np.ndarray, core: slice) -> torch.Tensor:
    return torch.as_tensor(array[core]).to(dtype=torch.float64)


def _close_owned_maps(values):
    """Close every phase-owned map; retain the first error and its context."""
    first_error = None
    for value in reversed(values):
        mapping = getattr(value, "_mmap", None)
        if mapping is not None and not mapping.closed:
            try:
                if value.flags.writeable:
                    value.flush()
            except BaseException as error:
                if first_error is None:
                    first_error = error
            try:
                mapping.close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
    if first_error is not None:
        raise first_error


def _write_gradient_slab(image, coverage, geometry, magnitude, validity, core):
    shape = geometry.shape_zyx
    lo, hi = max(0, core.start - 1), min(shape[0], core.stop + 1)
    halo = slice(lo, hi)
    slab_geometry = SpatialGeometry(
        (hi - lo, shape[1], shape[2]), geometry.spacing_xyz_mm,
        geometry.origin_xyz_mm, geometry.direction_xyz,
    )
    image_part = _tensor_part(image, halo)
    valid_part = None if coverage is None else _tensor_part(coverage, halo) > 0
    result = physical_gradient(image_part, slab_geometry, valid=valid_part)
    offset = slice(core.start - lo, core.stop - lo)
    magnitude[core] = result.magnitude[offset].numpy()
    validity[core] = result.valid[offset].numpy()


def _write_product_slab(moving, fixed, coverage, name, product, core):
    w = _tensor_part(coverage, core)
    a = _tensor_part(moving, core) if name != "sw" else None
    b = _tensor_part(fixed, core) if name in {"sB", "sB2", "sAB"} else None
    if name == "sw": value = w
    elif name == "sA": value = w * a
    elif name == "sB": value = w * b
    elif name == "sA2": value = w * a * a
    elif name == "sB2": value = w * b * b
    else: value = w * a * b
    product[core] = value.numpy()


def _write_confidence_slab(outputs, ci, cd, moving, fixed, mag_rs, valid_rs,
                           mag_2, valid_2, conv, config, q_rs, q_2, nominal, core):
    eps = config.lncc_epsilon
    c_i, c_d = _tensor_part(ci, core), _tensor_part(cd, core)
    c_safe = torch.minimum(c_i, c_d)
    rs_mag, fixed_mag = _tensor_part(mag_rs, core), _tensor_part(mag_2, core)
    rs_valid = torch.as_tensor(valid_rs[core])
    fixed_valid = torch.as_tensor(valid_2[core])
    g_rs = torch.where(rs_valid, torch.clamp(rs_mag / q_rs, 0, 1), torch.zeros_like(rs_mag)) if q_rs > torch.finfo(torch.float64).eps else torch.zeros_like(rs_mag)
    g_2 = torch.where(fixed_valid, torch.clamp(fixed_mag / q_2, 0, 1), torch.zeros_like(fixed_mag)) if q_2 > torch.finfo(torch.float64).eps else torch.zeros_like(fixed_mag)
    g_i = torch.sqrt(torch.clamp(g_rs * g_2, 0, 1))
    h_rs = high_hu_confidence(_tensor_part(moving, core), config, valid=c_i > 0)
    h_2 = high_hu_confidence(_tensor_part(fixed, core), config)
    h_i = torch.sqrt(torch.clamp(h_rs * h_2, 0, 1))
    f_ct = torch.clamp(1 - (1 - g_i) * (1 - h_i), 0, 1)
    sw, sa, sb, sa2, sb2, sab = ( _tensor_part(conv[name], core) for name in ("sw", "sA", "sB", "sA2", "sB2", "sAB") )
    mu_a = sa / (sw + eps)
    mu_b = sb / (sw + eps)
    var_a = (sa2 / (sw + eps) - mu_a * mu_a).clamp_min(0)
    var_b = (sb2 / (sw + eps) - mu_b * mu_b).clamp_min(0)
    covariance = sab / (sw + eps) - mu_a * mu_b
    fraction = sw / nominal
    supported = (c_i > 0) & (fraction >= config.lncc_min_support_fraction)
    nondeg = supported & (var_a >= config.lncc_variance_epsilon) & (var_b >= config.lncc_variance_epsilon)
    correlation = torch.where(nondeg, covariance / (torch.sqrt(var_a * var_b) + eps), torch.zeros_like(covariance)).clamp(-1, 1)
    s_i = torch.where(supported, (1 + correlation) / 2, torch.zeros_like(correlation))
    c_a = torch.clamp(c_safe * f_ct * torch.pow(torch.clamp(s_i, 0, 1), config.eta), 0, 1)
    w_ct = torch.clamp(c_safe * (config.c_CT + (1 - config.c_CT) * c_a), 0, 1)
    w_keep = torch.clamp(c_safe * (config.c_keep + (1 - config.c_keep) * c_a), 0, 1)
    for name, value in (("C_safe", c_safe), ("C_A", c_a), ("W_CT", w_ct), ("W_keep", w_keep)):
        outputs[name][core] = value.numpy()


def _gradient_magnitude(
    image: np.ndarray, coverage: np.ndarray | None, geometry: SpatialGeometry,
    root: Path, prefix: str, chunk_depth: int, trim: bool,
) -> tuple[np.memmap, np.memmap, float, int]:
    owned = []
    try:
        shape = geometry.shape_zyx
        magnitude = _memmap(root, f"{prefix}_magnitude", np.float64, shape)
        owned.append(magnitude)
        validity = _memmap(root, f"{prefix}_validity", np.bool_, shape)
        owned.append(validity)
        for core in _slabs(shape[0], chunk_depth):
            _write_gradient_slab(image, coverage, geometry, magnitude, validity, core)
            if trim:
                trim_own_working_set()
        magnitude.flush(); validity.flush()
        if trim:
            trim_own_working_set()
        return magnitude, validity, 0.0, int(np.count_nonzero(validity))
    except BaseException as error:
        # Unwound helper frames may otherwise retain views of the owned maps.
        # Preserve traceback locations while releasing completed frame locals.
        traceback.clear_frames(error.__traceback__)
        _close_owned_maps(owned)
        raise


def _convolution_fields(
    moving: np.ndarray, fixed: np.ndarray, coverage: np.ndarray,
    geometry: SpatialGeometry, config: ConfidenceConfig, root: Path,
    chunk_depth: int, trim: bool,
) -> tuple[dict[str, np.memmap], tuple[int, int, int], tuple[int, int, int]]:
    radius = tuple(int(math.floor(config.confidence_lncc_radius_mm / s + .5)) for s in geometry.spacing_xyz_mm)
    kernel_xyz = tuple(2 * r + 1 for r in radius)
    kernel_zyx = (kernel_xyz[2], kernel_xyz[1], kernel_xyz[0])
    nominal = float(math.prod(kernel_zyx))
    shape = geometry.shape_zyx
    scratch, created = [], []
    convolutions: dict[str, np.memmap] = {}
    try:
        product = _memmap(root, "lncc_product_scratch", np.float64, shape)
        scratch.append(product)
        first = _memmap(root, "lncc_filter_scratch_a", np.float64, shape)
        scratch.append(first)
        second = _memmap(root, "lncc_filter_scratch_b", np.float64, shape)
        scratch.append(second)
        for name in ("sw", "sA", "sB", "sA2", "sB2", "sAB"):
            for core in _slabs(shape[0], chunk_depth):
                _write_product_slab(moving, fixed, coverage, name, product, core)
            product.flush()
            uniform_filter1d(product, kernel_zyx[0], axis=0, mode="constant", cval=0.0, output=first)
            if trim: trim_own_working_set()
            uniform_filter1d(first, kernel_zyx[1], axis=1, mode="constant", cval=0.0, output=second)
            if trim: trim_own_working_set()
            output = _memmap(root, f"lncc_{name}", np.float64, shape)
            created.append(output)
            uniform_filter1d(second, kernel_zyx[2], axis=2, mode="constant", cval=0.0, output=output)
            for core in _slabs(shape[0], chunk_depth):
                output[core] *= nominal
            output.flush()
            convolutions[name] = output
            if trim: trim_own_working_set()
        # Ownership transfers only after scratch cleanup has succeeded.
        _close_owned_maps(scratch)
    except BaseException as error:
        traceback.clear_frames(error.__traceback__)
        _close_owned_maps((*created, *scratch))
        raise
    return convolutions, radius, kernel_zyx


def build_disk_bounded_runtime_confidence(
    *, I_RS: Any, I2: Any, C_I_RS: Any, C_D_RS: Any,
    geometry: SpatialGeometry, config: ConfidenceConfig,
    cache_dir: Path, chunk_depth: int = 8, trim_working_set: bool = False,
) -> DiskBoundedRuntimeConfidence:
    """Compute the four required P014 frozen maps without full-volume intermediates."""
    if not isinstance(config, ConfidenceConfig) or not isinstance(geometry, SpatialGeometry):
        raise TypeError("explicit confidence config and geometry are required")
    if type(chunk_depth) is not int or chunk_depth < 1:
        raise ValueError("chunk_depth must be positive")
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=False)
    moving = _array(I_RS, geometry, "I_RS")
    fixed = _array(I2, geometry, "I2")
    ci = _array(C_I_RS, geometry, "C_I_RS")
    cd = _array(C_D_RS, geometry, "C_D_RS")
    shape = geometry.shape_zyx
    for core in _slabs(shape[0], chunk_depth):
        for name, array in (("I_RS", moving), ("I2", fixed), ("C_I_RS", ci), ("C_D_RS", cd)):
            part = array[core]
            if not np.all(np.isfinite(part)):
                raise ValueError(f"{name} must be finite")
            if name.startswith("C_") and (np.any(part < 0) or np.any(part > 1)):
                raise ValueError(f"{name} must be in [0,1]")
        if trim_working_set: trim_own_working_set()
    owned = []
    try:
        mag_rs, valid_rs, _, _ = _gradient_magnitude(moving, ci, geometry, root, "rs", chunk_depth, trim_working_set)
        owned.extend((mag_rs, valid_rs))
        mag_2, valid_2, _, _ = _gradient_magnitude(fixed, None, geometry, root, "fixed", chunk_depth, trim_working_set)
        owned.extend((mag_2, valid_2))
        q_rs, n_rs = _disk_backed_percentile(
            mag_rs, valid_rs, config.gradient_scale_percentile,
            cache_dir=root, chunk_depth=chunk_depth,
        )
        q_2, n_2 = _disk_backed_percentile(
            mag_2, valid_2, config.gradient_scale_percentile,
            cache_dir=root, chunk_depth=chunk_depth,
        )
        if trim_working_set: trim_own_working_set()
        conv, radius, kernel = _convolution_fields(moving, fixed, ci, geometry, config, root, chunk_depth, trim_working_set)
        owned.extend(conv.values())
        nominal = float(math.prod(kernel))
        outputs = {}
        for name in ("C_safe", "C_A", "W_CT", "W_keep"):
            outputs[name] = _memmap(root, name, np.float64, shape)
            owned.append(outputs[name])
        for core in _slabs(shape[0], chunk_depth):
            _write_confidence_slab(outputs, ci, cd, moving, fixed, mag_rs, valid_rs,
                                   mag_2, valid_2, conv, config, q_rs, q_2, nominal, core)
            if trim_working_set: trim_own_working_set()
        for value in outputs.values(): value.flush()
    except BaseException as error:
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        _close_owned_maps(owned)
    if trim_working_set: trim_own_working_set()
    metadata = {
        "gradient_scale_percentile": config.gradient_scale_percentile,
        "q_g_RS": q_rs, "q_g_2": q_2,
        "gradient_valid_count_RS": n_rs, "gradient_valid_count_2": n_2,
        "hu_clip_low": config.hu_clip_low, "hu_clip_high": config.hu_clip_high,
        "high_hu_low": config.high_hu_low, "high_hu_high": config.high_hu_high,
        "confidence_lncc_radius_mm": config.confidence_lncc_radius_mm,
        "radius_vox_xyz": radius, "kernel_size_zyx": kernel,
        "effective_half_width_xyz_mm": tuple(float(r * s) for r, s in zip(radius, geometry.spacing_xyz_mm)),
        "lncc_epsilon": config.lncc_epsilon,
        "lncc_variance_epsilon": config.lncc_variance_epsilon,
        "lncc_support_threshold": config.lncc_min_support_fraction,
        "eta": config.eta, "c_CT": config.c_CT, "c_keep": config.c_keep,
    }
    values = {name: torch.as_tensor(np.load(root / f"{name}.npy", mmap_mode="r")) for name in outputs}
    return DiskBoundedRuntimeConfidence(
        values["C_safe"], values["C_A"], values["W_CT"], values["W_keep"],
        MappingProxyType(metadata), root,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seal_runtime_confidence_cache(
    confidence: DiskBoundedRuntimeConfidence, identity: Mapping[str, str]
) -> Path:
    """Seal the four frozen scientific maps for reuse only under one input identity."""
    root = confidence.cache_dir
    manifest_path = root / "cache_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"confidence cache already sealed: {manifest_path}")
    maps = {}
    for name in ("C_safe", "C_A", "W_CT", "W_keep"):
        path = root / f"{name}.npy"
        maps[name] = {
            "path": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
            "shape_zyx": list(getattr(confidence, name).shape),
            "dtype": str(getattr(confidence, name).numpy().dtype),
        }
        trim_own_working_set()
    payload = {
        "schema": "disk_bounded_runtime_confidence_v1",
        "identity": dict(identity),
        "maps": maps,
        "metadata": dict(confidence.metadata),
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path


def load_verified_runtime_confidence_cache(
    cache_dir: Path, identity: Mapping[str, str]
) -> DiskBoundedRuntimeConfidence:
    """Fail closed on incomplete, altered, or differently sourced frozen maps."""
    root = Path(cache_dir)
    manifest_path = root / "cache_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("confidence cache has no completion manifest")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema") != "disk_bounded_runtime_confidence_v1":
        raise ValueError("confidence cache schema is unsupported")
    if payload.get("identity") != dict(identity):
        raise ValueError("confidence cache identity mismatch")
    expected_names = ("C_safe", "C_A", "W_CT", "W_keep")
    if set(payload.get("maps", {})) != set(expected_names):
        raise ValueError("confidence cache map inventory is incomplete")
    values = {}
    for name in expected_names:
        entry = payload["maps"][name]
        if entry.get("path") != f"{name}.npy":
            raise ValueError("confidence cache path mismatch")
        path = root / entry["path"]
        if not path.is_file() or path.stat().st_size != entry.get("size_bytes"):
            raise ValueError(f"confidence cache {name} size mismatch")
        if _sha256_file(path) != entry.get("sha256"):
            raise ValueError(f"confidence cache {name} SHA-256 mismatch")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(array.shape) != entry.get("shape_zyx") or str(array.dtype) != entry.get("dtype"):
            raise ValueError(f"confidence cache {name} array metadata mismatch")
        values[name] = torch.as_tensor(array)
        trim_own_working_set()
    metadata = dict(payload["metadata"])
    for name in ("radius_vox_xyz", "kernel_size_zyx", "effective_half_width_xyz_mm"):
        metadata[name] = tuple(metadata[name])
    return DiskBoundedRuntimeConfidence(
        values["C_safe"], values["C_A"], values["W_CT"], values["W_keep"],
        MappingProxyType(metadata), root,
    )
