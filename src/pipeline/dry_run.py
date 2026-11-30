from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Mapping

from src.config.paths import ProjectPaths, resolve_project_paths, validate_data_root
from src.intake.case_selection import select_case, select_case_list
from src.intake.case_source import CaseSourceError, resolve_case_source


@dataclass(frozen=True)
class DryRunReport:
    """Immutable, JSON-serializable result of a read-only resolution pass."""

    paths: ProjectPaths
    cases: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_root": str(self.paths.project_root),
            "project_root_source": self.paths.project_root_source,
            "data_root": str(self.paths.data_root),
            "data_root_source": self.paths.data_root_source,
            "results_root": str(self.paths.results_root),
            "results_root_source": self.paths.results_root_source,
            "cache_root": str(self.paths.cache_root),
            "cache_root_source": self.paths.cache_root_source,
            "cases": [dict(case) for case in self.cases],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def _assert_source_type(cases: tuple[Any, ...], expected: str | None) -> None:
    if expected is None:
        return
    for selected in cases:
        actual = selected.spec.source_type
        if actual != expected:
            raise CaseSourceError(
                f"source_type assertion failed for case_id={selected.spec.case_id}: "
                f"expected {expected!r}, found {actual!r}"
            )



def _serialize_resolved_input(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {name: str(value[name]) for name in sorted(value)}
    return str(value)
def _case_report(selected: Any, paths: ProjectPaths) -> dict[str, Any]:
    resolved = resolve_case_source(
        selected.spec,
        paths.data_root,
        selected.manifest_path,
    )
    return {
        "case_id": selected.spec.case_id,
        "subject_id": selected.spec.subject_id,
        "moving_course": selected.spec.moving_course,
        "fixed_course": selected.spec.fixed_course,
        "source_type": selected.spec.source_type,
        "manifest_path": str(selected.manifest_path),
        "resolved_inputs": {
            name: _serialize_resolved_input(resolved.inputs[name]) for name in sorted(resolved.inputs)
        },
    }


def run_dry_run(
    *,
    project_root: Path | None = None,
    data_root: Path | None = None,
    results_root: Path | None = None,
    cache_root: Path | None = None,
    case_id: str | None = None,
    case_manifest: Path | None = None,
    case_list: Path | None = None,
    source_type: str | None = None,
) -> DryRunReport:
    """Resolve configured roots, cases, and source paths without loading data."""
    selectors = (case_id is not None, case_manifest is not None, case_list is not None)
    if sum(selectors) != 1:
        raise ValueError(
            "Provide exactly one of case_id, case_manifest, or case_list"
        )

    paths = resolve_project_paths(
        project_root=project_root,
        data_root=data_root,
        results_root=results_root,
        cache_root=cache_root,
    )
    validate_data_root(paths)

    if case_id is not None:
        selected_cases = (select_case(data_root=paths.data_root, case_id=case_id),)
    elif case_manifest is not None:
        selected_cases = (
            select_case(data_root=paths.data_root, case_manifest=case_manifest),
        )
    else:
        selected_cases = select_case_list(
            data_root=paths.data_root,
            case_list=case_list,
        )

    _assert_source_type(selected_cases, source_type)
    case_reports = tuple(_case_report(selected, paths) for selected in selected_cases)
    return DryRunReport(paths=paths, cases=case_reports)
