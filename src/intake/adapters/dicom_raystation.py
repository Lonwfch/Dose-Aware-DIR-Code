from __future__ import annotations

from pathlib import Path

from ..case_source import _resolve_required_inputs


REQUIRED_INPUTS = (
    "moving_ct",
    "fixed_ct",
    "moving_doses",
    "moving_structures",
    "fixed_structures",
    "registration",
)


def resolve_inputs(spec: object, data_root: Path) -> dict:
    """Resolve DICOM/RayStation source paths, including all moving doses."""
    return _resolve_required_inputs(spec, data_root, REQUIRED_INPUTS)