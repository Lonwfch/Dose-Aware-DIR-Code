from __future__ import annotations

from pathlib import Path

import numpy as np
import nrrd

from ..geometry import SpatialGeometry
from ..types import SpatialVolume


def _header_for_geometry(geometry: SpatialGeometry) -> dict:
    direction = geometry.direction_xyz
    spacing = geometry.spacing_xyz_mm
    # Data axes remain z,y,x; NRRD vectors therefore follow direction z,y,x.
    return {
        "space": "left-posterior-superior",
        "space directions": [
            (direction[:, 2] * spacing[2]).tolist(),
            (direction[:, 1] * spacing[1]).tolist(),
            (direction[:, 0] * spacing[0]).tolist(),
        ],
        "space origin": list(geometry.origin_xyz_mm),
        "kinds": ["domain", "domain", "domain"],
        "encoding": "raw",
    }


def write_nrrd_spatial_volume(volume: SpatialVolume, path: Path) -> Path:
    """Write an interoperability NRRD while retaining internal zyx/LPS semantics."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    nrrd.write(str(destination), volume.data, header=_header_for_geometry(volume.geometry), compression_level=0)
    return destination


def read_nrrd_spatial_volume(path: Path) -> SpatialVolume:
    """Read a Task-1C1b NRRD and reconstruct explicit SpatialGeometry."""
    data, header = nrrd.read(str(path))
    if header.get("space") != "left-posterior-superior":
        raise ValueError("NRRD must explicitly declare left-posterior-superior (LPS) space")
    vectors = np.asarray(header.get("space directions"), dtype=float)
    if vectors.shape != (3, 3) or not np.all(np.isfinite(vectors)):
        raise ValueError("NRRD space directions must contain three finite vectors")
    spacing_zyx = np.linalg.norm(vectors, axis=1)
    if np.any(spacing_zyx <= 0):
        raise ValueError("NRRD space directions must have positive lengths")
    direction = np.column_stack((vectors[2] / spacing_zyx[2], vectors[1] / spacing_zyx[1], vectors[0] / spacing_zyx[0]))
    geometry = SpatialGeometry(
        shape_zyx=tuple(np.asarray(data).shape),
        spacing_xyz_mm=(float(spacing_zyx[2]), float(spacing_zyx[1]), float(spacing_zyx[0])),
        origin_xyz_mm=tuple(float(value) for value in header.get("space origin")),
        direction_xyz=direction,
    )
    return SpatialVolume(np.asarray(data), geometry)
