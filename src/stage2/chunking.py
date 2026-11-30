"""Runtime-derived spatial chunk planning for exact Stage-2 field streaming."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class SpatialChunkPlan:
    shape_zyx: tuple[int, int, int]
    chunk_z: int
    halo_z: int
    available_bytes: int
    estimated_bytes: int
    safety_fraction: float


def plan_spatial_chunks(
    shape_zyx: tuple[int, int, int],
    *,
    dtype: torch.dtype,
    device: torch.device | str,
    fields: int = 1,
    halo_z: int = 0,
    safety_fraction: float = 0.60,
    available_bytes: int | None = None,
    min_chunk_z: int = 1,
    max_chunk_z: int | None = None,
    resident_bytes: int = 0,
) -> SpatialChunkPlan:
    """Choose a safe z-depth from runtime geometry/device properties.

    The estimate is deliberately conservative: it accounts for the core plus
    halo and one working copy per requested field. Changing the chosen depth
    only changes evaluation order, not the scientific formula.
    """
    if len(shape_zyx) != 3 or any(int(n) <= 0 for n in shape_zyx):
        raise ValueError("shape_zyx must contain three positive dimensions")
    if int(fields) <= 0 or int(halo_z) < 0:
        raise ValueError("fields must be positive and halo_z nonnegative")
    if not 0 < float(safety_fraction) <= 1:
        raise ValueError("safety_fraction must be in (0,1]")
    if int(min_chunk_z) < 1:
        raise ValueError("min_chunk_z must be positive")
    if int(resident_bytes) < 0:
        raise ValueError("resident_bytes must be nonnegative")
    z, y, x = (int(v) for v in shape_zyx)
    element_bytes = torch.empty((), dtype=dtype).element_size()
    if available_bytes is None:
        if torch.device(device).type == "cuda" and torch.cuda.is_available():
            available_bytes = int(torch.cuda.mem_get_info(torch.device(device))[0])
        else:
            # Host execution is not capacity constrained by the CUDA allocator;
            # retain a geometry-derived estimate plus resident fields.
            available_bytes = max(1, (int(resident_bytes) + z * y * x * element_bytes * max(1, int(fields)) * 2) * 4)
    usable = int(max(0, math.floor(int(available_bytes) * float(safety_fraction)) - int(resident_bytes)))
    per_plane = max(1, y * x * element_bytes * int(fields))
    max_core = int((usable // per_plane) - 2 * int(halo_z))
    if max_core < int(min_chunk_z):
        required = (int(min_chunk_z) + 2 * int(halo_z)) * per_plane
        raise MemoryError(
            "Stage-2 spatial chunk cannot fit available working set: "
            f"minimum_bytes={required}, available_bytes={available_bytes}, "
            f"shape_zyx={tuple(shape_zyx)}, fields={fields}, halo_z={halo_z}, "
            f"resident_bytes={resident_bytes}"
        )
    chunk = min(z, max_core)
    if max_chunk_z is not None:
        chunk = min(chunk, int(max_chunk_z))
    chunk = max(int(min_chunk_z), chunk)
    estimated = int(resident_bytes) + (chunk + 2 * int(halo_z)) * per_plane
    return SpatialChunkPlan(tuple(shape_zyx), chunk, int(halo_z), int(available_bytes), estimated, float(safety_fraction))
