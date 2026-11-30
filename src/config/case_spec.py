from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import Any

import yaml

from .yaml_utils import safe_load_unique


SUPPORTED_SOURCE_TYPES = frozenset({"dicom_raystation", "stage1_artifacts"})
_ALLOWED_TOP_LEVEL_FIELDS = frozenset(
    {
        "case_id",
        "subject_id",
        "moving_course",
        "fixed_course",
        "source_type",
        "inputs",
        "metadata",
    }
)
_REQUIRED_TOP_LEVEL_FIELDS = frozenset(
    {
        "case_id",
        "subject_id",
        "moving_course",
        "fixed_course",
        "source_type",
        "inputs",
    }
)
_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")


class CaseSpecError(ValueError):
    """Raised when a case manifest violates the common CaseSpec contract."""


def _validate_identifier(field_name: str, value: Any) -> None:
    if not isinstance(value, str) or not value:
        raise CaseSpecError(f"{field_name} must be a non-empty identifier")
    if value in {".", ".."} or ".." in value:
        raise CaseSpecError(f"{field_name} cannot contain path traversal")
    if _IDENTIFIER_PATTERN.fullmatch(value) is None:
        raise CaseSpecError(
            f"{field_name} must contain only letters, numbers, underscore, "
            "hyphen, and period"
        )


def _validate_relative_input_path(input_name: str, value: Any) -> None:
    if not isinstance(value, str) or not value:
        raise CaseSpecError(f"inputs[{input_name!r}] must be a non-empty relative path")

    posix_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if (
        posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.anchor
        or windows_path.drive
    ):
        raise CaseSpecError(
            f"inputs[{input_name!r}] must be relative and portable"
        )

    if any(
        part == ".."
        for parsed_path in (posix_path, windows_path)
        for part in parsed_path.parts
    ):
        raise CaseSpecError(
            f"inputs[{input_name!r}] cannot contain path traversal"
        )


def _freeze_inputs(inputs: Any) -> Mapping[str, str | Mapping[str, str]]:
    if not isinstance(inputs, Mapping):
        raise CaseSpecError("inputs must be a mapping")

    copied_inputs: dict[str, str | Mapping[str, str]] = {}
    for input_name, input_value in inputs.items():
        if not isinstance(input_name, str) or not input_name:
            raise CaseSpecError("inputs keys must be non-empty strings")
        if isinstance(input_value, Mapping):
            if not input_value:
                raise CaseSpecError(f"inputs[{input_name!r}] must be a non-empty mapping")
            copied_nested: dict[str, str] = {}
            for dose_id, input_path in input_value.items():
                _validate_identifier(f"inputs[{input_name!r}] dose_id", dose_id)
                _validate_relative_input_path(
                    f"{input_name}.{dose_id}", input_path
                )
                copied_nested[dose_id] = input_path
            copied_inputs[input_name] = MappingProxyType(copied_nested)
        else:
            _validate_relative_input_path(input_name, input_value)
            copied_inputs[input_name] = input_value
    return MappingProxyType(copied_inputs)


def _freeze_metadata(metadata: Any) -> Mapping[str, object] | None:
    if metadata is None:
        return None
    if not isinstance(metadata, Mapping):
        raise CaseSpecError("metadata must be a mapping")
    return MappingProxyType(dict(metadata))


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    subject_id: str
    moving_course: str
    fixed_course: str
    source_type: str
    inputs: Mapping[str, str | Mapping[str, str]]
    metadata: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "case_id",
            "subject_id",
            "moving_course",
            "fixed_course",
        ):
            _validate_identifier(field_name, getattr(self, field_name))

        if self.moving_course == self.fixed_course:
            raise CaseSpecError("moving_course and fixed_course must be different")

        if not isinstance(self.source_type, str):
            raise CaseSpecError("source_type must be a string")
        if self.source_type not in SUPPORTED_SOURCE_TYPES:
            supported = ", ".join(sorted(SUPPORTED_SOURCE_TYPES))
            raise CaseSpecError(
                f"unsupported source_type {self.source_type!r}; "
                f"expected one of: {supported}"
            )

        object.__setattr__(self, "inputs", _freeze_inputs(self.inputs))
        object.__setattr__(self, "metadata", _freeze_metadata(self.metadata))


def load_case_spec(manifest_path: Path) -> CaseSpec:
    """Load and validate one source-agnostic CaseSpec YAML manifest."""
    manifest_path = Path(manifest_path)
    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            raw_manifest = safe_load_unique(stream)
    except yaml.YAMLError as exc:
        raise CaseSpecError(f"Malformed YAML in {manifest_path}: {exc}") from exc
    except OSError as exc:
        raise CaseSpecError(f"Could not read case manifest {manifest_path}: {exc}") from exc

    if not isinstance(raw_manifest, Mapping):
        raise CaseSpecError(f"Case manifest root must be a mapping: {manifest_path}")

    unknown_fields = [
        field for field in raw_manifest if field not in _ALLOWED_TOP_LEVEL_FIELDS
    ]
    if unknown_fields:
        raise CaseSpecError(
            f"Unknown top-level fields in {manifest_path}: {unknown_fields}"
        )

    missing_fields = sorted(
        field for field in _REQUIRED_TOP_LEVEL_FIELDS if field not in raw_manifest
    )
    if missing_fields:
        raise CaseSpecError(
            f"Missing required fields in {manifest_path}: {missing_fields}"
        )

    case_data = {
        field: raw_manifest[field]
        for field in _REQUIRED_TOP_LEVEL_FIELDS
    }
    if "metadata" in raw_manifest:
        case_data["metadata"] = raw_manifest["metadata"]

    try:
        return CaseSpec(**case_data)
    except CaseSpecError as exc:
        raise CaseSpecError(f"Invalid CaseSpec in {manifest_path}: {exc}") from exc