"""Opt-in LRU for detached scalar resamples of immutable SpatialVolumes.

The wrapped resampler remains the authority for all values and arithmetic.
This adapter only retains finite detached outputs produced for read-only
NumPy-backed ``SpatialVolume`` sources. Writable arrays, Torch inputs,
gradient-bearing inputs, native-sized targets, and unsupported calls delegate
without caching. Cache entries are shared with callers; current lazy-context,
CT, and dose consumers read materialized scalar fields without in-place
mutation. Call ``clear`` at native finalization and on any failed run to release
the retained target payloads.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from src.stage1.geometry import SpatialGeometry, same_grid
from src.stage1.types import SpatialVolume


MAX_SCALAR_RESAMPLE_CACHE_BYTES = 512 * 1024**2


def _geometry_key(geometry: Any) -> tuple[Any, ...] | None:
    if not isinstance(geometry, SpatialGeometry):
        return None
    direction = tuple(float(value) for value in geometry.direction_xyz.reshape(-1))
    return (
        geometry.shape_zyx,
        geometry.spacing_xyz_mm,
        geometry.origin_xyz_mm,
        direction,
        geometry.coordinate_system,
    )


def _readonly_array_metadata(
    value: Any, source_geometry: SpatialGeometry
) -> tuple[tuple[Any, ...], Any] | None:
    """Return stable metadata and a strong backing reference for safe sources."""
    if not isinstance(value, SpatialVolume) or not same_grid(
        value.geometry, source_geometry
    ):
        return None
    array = value.data
    if (
        not isinstance(array, np.ndarray)
        or array.ndim != 3
        or array.flags.writeable
        or tuple(array.shape) != source_geometry.shape_zyx
    ):
        return None

    if isinstance(array, np.memmap):
        if array.flags.writeable or getattr(array, "mode", None) != "r":
            return None
        backing = getattr(array, "_mmap", None)
        if backing is None:
            return None
        backing_identity = ("memmap", id(backing), str(array.filename))
    else:
        root: Any = array
        seen: set[int] = set()
        while isinstance(root, np.ndarray) and root.base is not None:
            if id(root) in seen:
                return None
            seen.add(id(root))
            root = root.base
        if not isinstance(root, bytes):
            return None
        backing = root
        backing_identity = ("immutable-bytes", id(root))

    metadata = (
        id(value),
        _geometry_key(value.geometry),
        id(array),
        array.dtype.str,
        tuple(int(size) for size in array.shape),
        tuple(int(stride) for stride in array.strides),
        bool(array.flags.writeable),
        backing_identity,
    )
    return metadata, backing


def _canonical_device_key(device: Any) -> tuple[str, int | None] | None:
    try:
        normalized = torch.device(device)
    except (TypeError, RuntimeError, ValueError):
        return None
    if normalized.type not in {"cpu", "cuda"}:
        return None
    if normalized.type == "cuda" and normalized.index is None:
        if not torch.cuda.is_available():
            return None
        normalized = torch.device("cuda", torch.cuda.current_device())
    return normalized.type, normalized.index


@dataclass(frozen=True)
class _Entry:
    source: SpatialVolume
    backing: Any
    value: torch.Tensor
    payload_bytes: int


class FrozenScalarResampleCache:
    """Wrap a scalar resampler with a bounded, single-context LRU.

    ``delegate`` is called with the original scalar-resampler arguments and
    owns every resampling calculation. ``native_geometry`` is optional for
    compatibility with callers that can only identify native targets by a
    matching source grid; provide it to bypass all native-sized targets even
    when a source volume has a different geometry.
    """

    def __init__(
        self,
        delegate: Callable[..., torch.Tensor],
        *,
        max_bytes: int = MAX_SCALAR_RESAMPLE_CACHE_BYTES,
        native_geometry: SpatialGeometry | None = None,
    ) -> None:
        if not callable(delegate):
            raise TypeError("delegate must be callable")
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
            raise TypeError("max_bytes must be an integer")
        if max_bytes <= 0 or max_bytes > MAX_SCALAR_RESAMPLE_CACHE_BYTES:
            raise ValueError(
                "max_bytes must be positive and no greater than 512 MiB"
            )
        if native_geometry is not None and not isinstance(
            native_geometry, SpatialGeometry
        ):
            raise TypeError("native_geometry must be SpatialGeometry or None")
        self._delegate = delegate
        self.max_bytes = int(max_bytes)
        self.native_geometry = native_geometry
        self._entries: OrderedDict[tuple[Any, ...], _Entry] = OrderedDict()
        self._context: tuple[Any, ...] | None = None
        self.hits = 0
        self.misses = 0
        self.bypasses = 0
        self.evictions = 0
        self.context_clears = 0
        self._cached_bytes = 0

    @property
    def cached_bytes(self) -> int:
        return self._cached_bytes

    @property
    def live_payload_bytes(self) -> int:
        """Compatibility alias for the retained tensor payload size."""
        return self._cached_bytes

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    def stats(self) -> dict[str, int]:
        """Return a numeric snapshot suitable for run diagnostics."""
        return {
            "hits": int(self.hits),
            "misses": int(self.misses),
            "bypasses": int(self.bypasses),
            "evictions": int(self.evictions),
            "context_clears": int(self.context_clears),
            "entries": int(len(self._entries)),
            "cached_bytes": int(self._cached_bytes),
        }

    def _drop_entries(self, *, eviction: bool) -> None:
        if eviction:
            self.evictions += len(self._entries)
        self._entries.clear()
        self._cached_bytes = 0

    def clear(self) -> None:
        """Release all retained source/backing/result references."""
        self._drop_entries(eviction=False)
        self._context = None

    def _is_native_target(
        self,
        source_geometry: Any,
        target_geometry: Any,
    ) -> bool:
        if not isinstance(target_geometry, SpatialGeometry):
            return False
        if isinstance(self.native_geometry, SpatialGeometry) and (
            same_grid(target_geometry, self.native_geometry)
        ):
            return True
        # With no explicit native reference, never retain a same-sized/full
        # same-grid placement; these are the only safe generic native signals.
        return bool(
            isinstance(source_geometry, SpatialGeometry)
            and (
                target_geometry.shape_zyx == source_geometry.shape_zyx
                or same_grid(target_geometry, source_geometry)
            )
        )

    def _result_is_cacheable(
        self,
        result: Any,
        target_geometry: SpatialGeometry,
        dtype: Any,
        device_key: tuple[str, int | None],
    ) -> bool:
        if (
            not isinstance(result, torch.Tensor)
            or result.layout is not torch.strided
            or result.requires_grad
            or result.grad_fn is not None
            or tuple(result.shape) != target_geometry.shape_zyx
            or result.dtype is not dtype
        ):
            return False
        if result.device.type != device_key[0]:
            return False
        if device_key[1] is not None and result.device.index != device_key[1]:
            return False
        try:
            return bool(torch.isfinite(result).all().item())
        except (RuntimeError, TypeError, ValueError):
            return False

    def _delegate_or_clear(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        try:
            return self._delegate(*args, **kwargs)
        except BaseException:
            self.clear()
            raise

    def __call__(
        self,
        value: Any,
        source_geometry: SpatialGeometry,
        target_geometry: SpatialGeometry,
        dtype: torch.dtype,
        device: torch.device,
        *,
        mode: str = "linear",
    ) -> torch.Tensor:
        if self._is_native_target(source_geometry, target_geometry):
            self.bypasses += 1
            self.clear()
            return self._delegate_or_clear(
                value,
                source_geometry,
                target_geometry,
                dtype,
                device,
                mode=mode,
            )

        device_key = _canonical_device_key(device)
        source_key = _readonly_array_metadata(value, source_geometry)
        target_key = _geometry_key(target_geometry)
        source_geometry_key = _geometry_key(source_geometry)
        if (
            device_key is None
            or source_key is None
            or target_key is None
            or source_geometry_key is None
            or not isinstance(dtype, torch.dtype)
            or not isinstance(mode, str)
        ):
            self.bypasses += 1
            return self._delegate_or_clear(
                value,
                source_geometry,
                target_geometry,
                dtype,
                device,
                mode=mode,
            )

        source_metadata, backing = source_key
        context = (target_key, device_key, dtype)
        if self._context != context:
            if self._entries:
                self.context_clears += 1
                self._drop_entries(eviction=True)
            self._context = context

        key = (
            source_metadata,
            source_geometry_key,
            target_key,
            dtype,
            device_key,
            mode,
        )
        entry = self._entries.get(key)
        if entry is not None and entry.source is value:
            self.hits += 1
            self._entries.move_to_end(key)
            return entry.value

        self.misses += 1
        result = self._delegate_or_clear(
            value,
            source_geometry,
            target_geometry,
            dtype,
            device,
            mode=mode,
        )

        if not self._result_is_cacheable(result, target_geometry, dtype, device_key):
            self.bypasses += 1
            return result
        payload_bytes = int(result.numel()) * int(result.element_size())
        if payload_bytes > self.max_bytes:
            self.bypasses += 1
            return result

        while self._entries and self._cached_bytes + payload_bytes > self.max_bytes:
            _old_key, old = self._entries.popitem(last=False)
            self._cached_bytes -= old.payload_bytes
            self.evictions += 1
        self._entries[key] = _Entry(
            source=value,
            backing=backing,
            value=result,
            payload_bytes=payload_bytes,
        )
        self._cached_bytes += payload_bytes
        return result


__all__ = ["MAX_SCALAR_RESAMPLE_CACHE_BYTES", "FrozenScalarResampleCache"]
