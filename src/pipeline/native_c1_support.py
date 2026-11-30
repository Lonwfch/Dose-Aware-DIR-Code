"""Strict binding for the frozen native C1 dose-support sidecar."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from src.stage1.geometry import SpatialGeometry
from src.stage1.types import SpatialVolume


EXPECTED_RELATIVE_PATH = "qa/canonicalization/3d/C1_DoseSupport_plan_1.nrrd"
EXPECTED_DOSE_ID = "plan_1"


@dataclass(frozen=True)
class BoundNativeC1Support:
    volume: SpatialVolume
    identity: Mapping[str, Any]


def bind_native_c1_support(
    spec: Mapping[str, Any],
    *,
    stage1_manifest_path: Path,
    selected_case_id: str,
    manifest_case_id: str,
    selected_dose_ids: tuple[str, ...],
    native_c1_geometry: SpatialGeometry,
) -> BoundNativeC1Support:
    raise ValueError("Historical native C1 support binding is unavailable in the public release")
