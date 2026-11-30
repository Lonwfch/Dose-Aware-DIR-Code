from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from src.config.case_spec import CaseSpec

from src.config.case_spec import CaseSpecError, load_case_spec


class CaseSelectionError(ValueError):
    """Raised when a requested case or case list cannot be selected."""


@dataclass(frozen=True)
class SelectedCase:
    manifest_path: Path
    spec: CaseSpec

    def __post_init__(self) -> None:
        object.__setattr__(self, "manifest_path", Path(self.manifest_path).resolve())


_CASE_ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")


def _absolute_path(path: Path, label: str) -> Path:
    path = Path(path)
    if not path.is_absolute():
        raise CaseSelectionError(f"{label} must be an absolute path: {path}")
    return path.resolve()


def _data_root_path(data_root: Path) -> Path:
    return _absolute_path(data_root, "data_root")


def _validate_requested_case_id(case_id: object) -> str:
    if not isinstance(case_id, str) or not case_id:
        raise CaseSelectionError("case_id must be a non-empty identifier")
    if case_id in {".", ".."} or ".." in case_id:
        raise CaseSelectionError(f"case_id is path-like or unsafe: {case_id!r}")
    if _CASE_ID_PATTERN.fullmatch(case_id) is None:
        raise CaseSelectionError(f"case_id is not a valid identifier: {case_id!r}")
    return case_id


def _manifest_file(path: Path, label: str) -> Path:
    resolved_path = _absolute_path(path, label)
    if not resolved_path.is_file():
        raise CaseSelectionError(f"{label} must be a concrete manifest file: {resolved_path}")
    return resolved_path


def _selected_from_manifest(
    manifest_path: Path,
    requested_case_id: str | None = None,
) -> SelectedCase:
    try:
        spec = load_case_spec(manifest_path)
    except CaseSpecError:
        raise
    if requested_case_id is not None and spec.case_id != requested_case_id:
        raise CaseSelectionError(
            f"Requested case_id={requested_case_id!r} does not match "
            f"CaseSpec.case_id={spec.case_id!r} in manifest {manifest_path}"
        )
    return SelectedCase(manifest_path=manifest_path, spec=spec)


def select_case(
    *,
    data_root: Path,
    case_id: str | None = None,
    case_manifest: Path | None = None,
) -> SelectedCase:
    """Select exactly one case by ID or by an explicit manifest path."""
    if (case_id is None) == (case_manifest is None):
        raise CaseSelectionError(
            "Provide exactly one of case_id or case_manifest; both or neither "
            "were supplied"
        )

    resolved_data_root = _data_root_path(data_root)
    if case_id is not None:
        requested_case_id = _validate_requested_case_id(case_id)
        manifest_path = (
            resolved_data_root / "cases" / requested_case_id / "case.yaml"
        ).resolve()
        try:
            manifest_path.relative_to(resolved_data_root)
        except ValueError as exc:
            raise CaseSelectionError(
                f"case_id={requested_case_id!r} resolves outside data_root: "
                f"{manifest_path}"
            ) from exc
        manifest_path = _manifest_file(manifest_path, "case manifest")
        return _selected_from_manifest(manifest_path, requested_case_id)

    manifest_path = _manifest_file(Path(case_manifest), "case_manifest")
    return _selected_from_manifest(manifest_path)


def select_case_list(
    *,
    data_root: Path,
    case_list: Path,
) -> tuple[SelectedCase, ...]:
    """Select an ordered tuple of cases from a strict case-list YAML file."""
    case_list_path = _manifest_file(Path(case_list), "case_list")
    try:
        with case_list_path.open("r", encoding="utf-8") as stream:
            raw_case_list = yaml.safe_load(stream)
    except yaml.YAMLError as exc:
        raise CaseSelectionError(
            f"Malformed YAML in case_list {case_list_path}: {exc}"
        ) from exc
    except OSError as exc:
        raise CaseSelectionError(
            f"Could not read case_list {case_list_path}: {exc}"
        ) from exc

    if not isinstance(raw_case_list, Mapping):
        raise CaseSelectionError(
            f"case_list root must be a mapping: {case_list_path}"
        )
    unknown_fields = [field for field in raw_case_list if field != "cases"]
    if unknown_fields:
        raise CaseSelectionError(
            f"Unknown case_list fields in {case_list_path}: {unknown_fields}"
        )
    if "cases" not in raw_case_list:
        raise CaseSelectionError(
            f"case_list must contain a cases field: {case_list_path}"
        )

    case_ids = raw_case_list["cases"]
    if not isinstance(case_ids, list):
        raise CaseSelectionError(
            f"case_list cases must be an ordered sequence: {case_list_path}"
        )
    if not case_ids:
        raise CaseSelectionError(f"case_list cases must be non-empty: {case_list_path}")

    validated_case_ids: list[str] = []
    seen: set[str] = set()
    for entry in case_ids:
        case_id = _validate_requested_case_id(entry)
        if case_id in seen:
            raise CaseSelectionError(
                f"Duplicate case_id={case_id!r} in case_list {case_list_path}"
            )
        seen.add(case_id)
        validated_case_ids.append(case_id)

    return tuple(
        select_case(data_root=data_root, case_id=case_id)
        for case_id in validated_case_ids
    )
