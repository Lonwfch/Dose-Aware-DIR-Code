from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.config.case_spec import CaseSpec


class CaseSourceError(ValueError):
    """Raised when a valid CaseSpec cannot resolve its concrete source."""


_DOSE_ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")


def _validate_dose_id(dose_id: object) -> None:
    if not isinstance(dose_id, str) or not dose_id:
        raise CaseSourceError("moving_doses keys must be non-empty dose_id identifiers")
    if dose_id in {".", ".."} or ".." in dose_id or _DOSE_ID_PATTERN.fullmatch(dose_id) is None:
        raise CaseSourceError(f"unsafe dose_id {dose_id!r}")


@dataclass(frozen=True)
class ResolvedCaseSource:
    case_id: str
    subject_id: str
    source_type: str
    manifest_path: Path
    data_root: Path
    inputs: Mapping[str, Path | Mapping[str, Path]]
    moving_doses: Mapping[str, Path] = field(default_factory=dict)
    manifest_resolution_source: str = "explicit"

    def __post_init__(self) -> None:
        object.__setattr__(self, "manifest_path", Path(self.manifest_path))
        object.__setattr__(self, "data_root", Path(self.data_root))
        copied: dict[str, Path | Mapping[str, Path]] = {}
        nested = self.moving_doses
        for name, value in self.inputs.items():
            if name == "moving_doses":
                if not isinstance(value, Mapping):
                    raise CaseSourceError("resolved moving_doses must be a mapping")
                dose_map = {dose_id: Path(path) for dose_id, path in value.items()}
                nested = dose_map
                copied[name] = MappingProxyType(dose_map)
            else:
                copied[name] = Path(value)
        if nested:
            nested_copy = {dose_id: Path(path) for dose_id, path in nested.items()}
            object.__setattr__(self, "moving_doses", MappingProxyType(nested_copy))
            copied.setdefault("moving_doses", MappingProxyType(nested_copy))
        else:
            object.__setattr__(self, "moving_doses", MappingProxyType({}))
        object.__setattr__(self, "inputs", MappingProxyType(copied))


def _resolve_one_input(data_root: Path, input_name: str, relative_path: object, case_id: str, source_type: str) -> Path:
    if not isinstance(relative_path, str):
        raise CaseSourceError(f"Input {input_name!r} must be a relative path")
    resolved_path = (data_root / relative_path).resolve()
    try:
        resolved_path.relative_to(data_root)
    except ValueError as exc:
        raise CaseSourceError(
            f"Resolved input {input_name!r} escapes data_root for "
            f"case_id={case_id} source_type={source_type}: {resolved_path}"
        ) from exc
    return resolved_path


def _resolve_required_inputs(
    spec: CaseSpec,
    data_root: Path,
    required_inputs: Sequence[str],
) -> dict[str, Path | Mapping[str, Path]]:
    required = tuple(required_inputs)
    input_names = set(spec.inputs)
    missing = [name for name in required if name not in input_names]
    if missing:
        missing_name = missing[0]
        raise CaseSourceError(
            f"Missing required input {missing_name!r} for case_id={spec.case_id} "
            f"source_type={spec.source_type}; resolved path: <not configured>"
        )

    unknown = sorted(input_names.difference(required))
    if unknown:
        if "moving_dose" in unknown:
            raise CaseSourceError(
                "legacy moving_dose is rejected; configure moving_doses as a dose_id mapping"
            )
        if "fixed_dose" in unknown:
            raise CaseSourceError(
                f"fixed_dose/Course-2 dose is not allowed for case_id={spec.case_id} "
                f"source_type={spec.source_type}"
            )
        raise CaseSourceError(
            f"Unknown source input {unknown[0]!r} for case_id={spec.case_id} "
            f"source_type={spec.source_type}"
        )

    data_root = Path(data_root)
    if not data_root.is_absolute():
        raise CaseSourceError("data_root must be an absolute path")
    resolved_root = data_root.resolve()
    resolved_inputs: dict[str, Path | Mapping[str, Path]] = {}
    for input_name in required:
        raw_value = spec.inputs[input_name]
        if input_name == "moving_doses":
            if not isinstance(raw_value, Mapping) or not raw_value:
                raise CaseSourceError("moving_doses must be a non-empty mapping")
            resolved_doses: dict[str, Path] = {}
            for dose_id in sorted(raw_value):
                _validate_dose_id(dose_id)
                resolved_doses[dose_id] = _resolve_one_input(
                    resolved_root,
                    f"moving_doses[{dose_id!r}]",
                    raw_value[dose_id],
                    spec.case_id,
                    spec.source_type,
                )
            resolved_inputs[input_name] = MappingProxyType(resolved_doses)
        else:
            resolved_inputs[input_name] = _resolve_one_input(
                resolved_root, input_name, raw_value, spec.case_id, spec.source_type
            )

    for input_name, resolved_value in resolved_inputs.items():
        values = resolved_value.items() if isinstance(resolved_value, Mapping) else ((input_name, resolved_value),)
        for nested_name, resolved_path in values:
            if not resolved_path.exists():
                label = input_name if nested_name == input_name else f"{input_name}[{nested_name!r}]"
                raise CaseSourceError(
                    f"Missing source for case_id={spec.case_id} source_type={spec.source_type} "
                    f"input={label}: {resolved_path}"
                )
    return resolved_inputs


def resolve_case_source(
    spec: CaseSpec,
    data_root: Path,
    manifest_path: Path,
) -> ResolvedCaseSource:
    """Resolve one valid CaseSpec through its configured source adapter."""
    from .adapters.dicom_raystation import resolve_inputs as resolve_dicom_inputs
    from .adapters.stage1_artifacts import resolve_inputs as resolve_stage1_inputs

    adapters: dict[str, Callable[[CaseSpec, Path], dict[str, Path | Mapping[str, Path]]]] = {
        "dicom_raystation": resolve_dicom_inputs,
        "stage1_artifacts": resolve_stage1_inputs,
    }
    try:
        adapter = adapters[spec.source_type]
    except (AttributeError, KeyError) as exc:
        source_type = getattr(spec, "source_type", "<missing>")
        raise CaseSourceError(f"Unsupported source_type: {source_type}") from exc

    resolved_inputs = adapter(spec, Path(data_root))
    return ResolvedCaseSource(
        case_id=spec.case_id,
        subject_id=spec.subject_id,
        source_type=spec.source_type,
        manifest_path=Path(manifest_path),
        data_root=Path(data_root).resolve(),
        inputs=resolved_inputs,
    )
