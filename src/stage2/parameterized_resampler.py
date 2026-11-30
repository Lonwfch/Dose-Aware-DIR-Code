"""Bounded-scratch materialization for Parameterized-SVF scalar volumes.

This opt-in adapter preserves Torch dtype conversion and the existing scalar
resampler. CPU targets fill a full CPU FP32 destination from bounded slabs;
CUDA targets fill the required full CUDA FP32 destination by synchronously
copying each CPU-cast slab into its matching slice. After each copy, CPU slab
temporaries are dropped before the caller's reserve/trim callback runs.

The 16 MiB limit bounds only per-slab source-plus-cast scratch. It excludes the
required full destination and does not bound OS-managed residency of source
memory-map pages; the caller callback owns process-trim policy. Other inputs
use the shared historical path unchanged.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import torch

from src.stage1.geometry import SpatialGeometry, same_grid
from src.stage1.types import SpatialVolume
from src.stage2.lazy_context import _resample_scalar_field
from src.stage2.pyramid import resample_scalar


# Scratch-only bound for one source plus one cast slab. The required full CPU or
# CUDA destination and OS-managed source mmap residency are outside this cap.
MAX_CPU_CAST_TEMP_BYTES = 16 * 1024**2
_SOURCE_ITEM_BYTES = 8
_TARGET_ITEM_BYTES = 4


def _volume_slices(
    shape_zyx: tuple[int, int, int], max_voxels: int
) -> Iterator[tuple[slice, slice, slice]]:
    """Yield rectangular 3-D views containing no more than ``max_voxels``."""
    z_size, y_size, x_size = shape_zyx
    if x_size > max_voxels:
        for z in range(z_size):
            for y in range(y_size):
                for x0 in range(0, x_size, max_voxels):
                    yield (
                        slice(z, z + 1),
                        slice(y, y + 1),
                        slice(x0, min(x_size, x0 + max_voxels)),
                    )
        return

    plane_voxels = y_size * x_size
    if plane_voxels > max_voxels:
        rows_per_slab = max(1, max_voxels // x_size)
        for z in range(z_size):
            for y0 in range(0, y_size, rows_per_slab):
                yield (
                    slice(z, z + 1),
                    slice(y0, min(y_size, y0 + rows_per_slab)),
                    slice(0, x_size),
                )
        return

    planes_per_slab = max(1, max_voxels // plane_voxels)
    for z0 in range(0, z_size, planes_per_slab):
        yield (
            slice(z0, min(z_size, z0 + planes_per_slab)),
            slice(0, y_size),
            slice(0, x_size),
        )


def _eligible_source(
    value: Any, source_geometry: SpatialGeometry
) -> np.ndarray | torch.Tensor | None:
    if isinstance(value, SpatialVolume):
        if not same_grid(value.geometry, source_geometry):
            return None
        value = value.data

    if isinstance(value, np.ndarray):
        if value.ndim != 3 or value.dtype != np.dtype(np.float64):
            return None
        source = value
    elif isinstance(value, torch.Tensor):
        if (
            value.ndim != 3
            or value.device.type != "cpu"
            or value.layout is not torch.strided
            or value.dtype is not torch.float64
            or value.requires_grad
            or value.grad_fn is not None
        ):
            return None
        source = value
    else:
        return None

    if tuple(source.shape) != source_geometry.shape_zyx:
        return None
    return source


def make_bounded_parameterized_scalar_resampler(
    *, after_slab: Callable[[], None]
) -> Callable[..., torch.Tensor]:
    """Create an opt-in scalar-field resampler with bounded cast scratch.

    Eligible detached CPU float64 scalar volumes are cast with Torch once per
    bounded slab. CPU targets write into a full CPU FP32 destination; CUDA
    targets write each CPU-cast slab synchronously into a full CUDA FP32
    destination, without a full-volume CPU FP32 staging copy. ``after_slab``
    runs after CPU slab temporaries are released and propagates reserve
    failures. The 16 MiB cap covers only per-slab source-plus-cast scratch; OS
    residency of source mmap pages remains outside the cap and is subject to
    the caller's trim policy. Unsupported inputs use the existing materializer
    unchanged.
    """
    if not callable(after_slab):
        raise TypeError("after_slab must be callable")

    def resample_scalar_field(
        value: Any,
        source_geometry: SpatialGeometry,
        target_geometry: SpatialGeometry,
        dtype: torch.dtype,
        device: torch.device,
        *,
        mode: str = "linear",
    ) -> torch.Tensor:
        try:
            target_device = torch.device(device)
        except (TypeError, RuntimeError):
            return _resample_scalar_field(
                value, source_geometry, target_geometry, dtype, device, mode=mode
            )

        if (
            dtype is not torch.float32
            or target_device.type not in {"cpu", "cuda"}
            or not isinstance(source_geometry, SpatialGeometry)
            or not isinstance(target_geometry, SpatialGeometry)
            or (target_device.type == "cuda" and not torch.cuda.is_available())
        ):
            return _resample_scalar_field(
                value, source_geometry, target_geometry, dtype, target_device,
                mode=mode,
            )

        source = _eligible_source(value, source_geometry)
        if source is None:
            return _resample_scalar_field(
                value, source_geometry, target_geometry, dtype, target_device,
                mode=mode,
            )

        max_temporary_bytes = int(MAX_CPU_CAST_TEMP_BYTES)
        bytes_per_voxel = _SOURCE_ITEM_BYTES + _TARGET_ITEM_BYTES
        if max_temporary_bytes < bytes_per_voxel:
            raise RuntimeError(
                "MAX_CPU_CAST_TEMP_BYTES must hold one float64 source and "
                "one FP32 cast value"
            )
        max_voxels = max_temporary_bytes // bytes_per_voxel
        output_device = (
            target_device if target_device.type == "cuda" else torch.device("cpu")
        )
        output = torch.empty(
            source_geometry.shape_zyx,
            dtype=torch.float32,
            device=output_device,
        )

        for selection in _volume_slices(source_geometry.shape_zyx, max_voxels):
            numpy_slab: np.ndarray | None = None
            if isinstance(source, np.ndarray):
                # Own each read-only/strided slab before wrapping it as a tensor.
                numpy_slab = np.array(source[selection], copy=True, order="C")
                source_slab = torch.from_numpy(numpy_slab)
            else:
                source_slab = source[selection]
            cast_slab = source_slab.to(dtype=torch.float32, device="cpu")
            output[selection].copy_(cast_slab, non_blocking=False)
            del cast_slab, source_slab
            if numpy_slab is not None:
                del numpy_slab
            after_slab()

        placed = output

        if same_grid(source_geometry, target_geometry):
            return placed
        return resample_scalar(
            placed, source_geometry, target_geometry, mode=mode
        )

    return resample_scalar_field


__all__ = ["MAX_CPU_CAST_TEMP_BYTES", "make_bounded_parameterized_scalar_resampler"]
