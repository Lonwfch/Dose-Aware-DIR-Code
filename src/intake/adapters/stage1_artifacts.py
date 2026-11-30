from __future__ import annotations

from pathlib import Path

from ..case_source import CaseSourceError, _resolve_required_inputs


REQUIRED_INPUTS = ("stage1_manifest",)


def resolve_inputs(spec: object, data_root: Path) -> dict[str, Path]:
    """Resolve the one previously validated Stage-1 manifest path."""
    resolved_inputs = _resolve_required_inputs(spec, data_root, REQUIRED_INPUTS)
    stage1_manifest = resolved_inputs["stage1_manifest"]
    if not stage1_manifest.is_file():
        raise CaseSourceError(
            f"stage1_manifest must be a file for case_id={spec.case_id} "
            f"source_type={spec.source_type}: {stage1_manifest}"
        )
    return resolved_inputs
