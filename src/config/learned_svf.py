"""Strict, immutable configuration for the approved Learned-SVF POC."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import yaml

from src.config.paths import resolve_project_paths
from src.config.yaml_utils import safe_load_unique


POC_ENGINEERING_DEFAULT = "poc_engineering_default"
_APPROVED_ORGANS = (
    "Carina",
    "Heart",
    "Lung_L",
    "Lung_R",
    "SpinalCanal",
    "esophagus",
)


class LearnedSVFConfigError(ValueError):
    """Raised when Learned-SVF POC YAML violates its locked contract."""


@dataclass(frozen=True)
class LearnedSVFModelConfig:
    widths: tuple[int, ...]
    widths_choice_class: str
    input_channels: tuple[str, ...]
    ct_clip_hu: tuple[float, float]
    output_components: str
    output_coordinate_system: str
    output_unit: str
    output_unbounded: bool
    activation_checkpointing: bool = False


@dataclass(frozen=True)
class LearnedSVFLevelConfig:
    factor: int
    learning_rate: float
    learning_rate_choice_class: str
    updates: int
    updates_choice_class: str


@dataclass(frozen=True)
class LearnedSVFTrainingConfig:
    backend: str
    mode: str
    model: LearnedSVFModelConfig
    levels: tuple[LearnedSVFLevelConfig, ...]
    optimizer: str
    weight_decay: float
    batch_size: int
    augmentation: bool
    seed: int
    deterministic: bool
    network_amp: bool
    scientific_core_fp32: bool
    checkpoint_selection: str


@dataclass(frozen=True)
class LearnedSVFCohortConfig:
    case_id: str
    subject_id: str
    moving_dose_id: str
    mode: str
    dose_weight: float
    organs: tuple[str, ...]


def _config_path(config_path: Path | str, project_root: Path | None) -> Path:
    root = Path(project_root) if project_root is not None else resolve_project_paths().project_root
    path = Path(config_path)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _load_mapping(config_path: Path | str, project_root: Path | None) -> tuple[dict[str, Any], Path]:
    path = _config_path(config_path, project_root)
    if not path.is_file():
        raise LearnedSVFConfigError(f"missing Learned-SVF config: {path}")
    try:
        with path.open("r", encoding="utf-8") as stream:
            data = safe_load_unique(stream)
    except yaml.YAMLError as exc:
        raise LearnedSVFConfigError(f"malformed YAML in {path}: {exc}") from exc
    except OSError as exc:
        raise LearnedSVFConfigError(f"could not read Learned-SVF config {path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise LearnedSVFConfigError(f"config root must be a mapping: {path}")
    copied = dict(data)
    _reject_course2_dose_keys(copied)
    return copied, path


def default_learned_svf_cohort_path(
    *, project_root: Path | None = None
) -> Path:
    """Resolve the single version-controlled Learned-SVF cohort definition."""
    root = (
        Path(project_root)
        if project_root is not None
        else resolve_project_paths().project_root
    )
    candidates = sorted((root / "configs" / "cohorts").glob("learned_svf_poc_*.yaml"))
    if len(candidates) != 1:
        raise LearnedSVFConfigError(
            "expected exactly one version-controlled Learned-SVF POC cohort YAML"
        )
    return candidates[0].resolve()


def default_learned_svf_config_path(
    *, project_root: Path | None = None
) -> Path:
    """Resolve the single version-controlled Learned-SVF POC YAML."""
    root = (
        Path(project_root)
        if project_root is not None
        else resolve_project_paths().project_root
    )
    candidates = sorted(
        (root / "configs" / "stage2" / "learned_svf").glob("poc_*.yaml")
    )
    if len(candidates) != 1:
        raise LearnedSVFConfigError(
            "expected exactly one version-controlled Learned-SVF POC YAML"
        )
    return candidates[0].resolve()


def _reject_course2_dose_keys(value: Any) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = str(key).lower().replace("-", "_")
            compact = normalized.replace("_", "")
            if "dose" in compact and (
                "course2" in compact or "c2" in compact or "fixed" in compact
            ):
                raise LearnedSVFConfigError(
                    f"Course-2 dose is forbidden in Learned-SVF configuration key {key!r}"
                )
            _reject_course2_dose_keys(child)
    elif isinstance(value, list):
        for child in value:
            _reject_course2_dose_keys(child)


def _mapping(value: Any, context: str, *, required: set[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LearnedSVFConfigError(f"{context} must be a mapping")
    fields = set(value)
    missing = required - fields
    unknown = fields - required
    if missing:
        raise LearnedSVFConfigError(f"{context} missing required fields: {sorted(missing)}")
    if unknown:
        raise LearnedSVFConfigError(f"{context} has unknown fields: {sorted(unknown)}")
    return value


def _choice_values(value: Any, context: str) -> tuple[list[Any], str]:
    mapping = _mapping(value, context, required={"values", "choice_class"})
    values = mapping["values"]
    choice_class = mapping["choice_class"]
    if not isinstance(values, list) or not values:
        raise LearnedSVFConfigError(f"{context}.values must be a non-empty list")
    if choice_class != POC_ENGINEERING_DEFAULT:
        raise LearnedSVFConfigError(
            f"{context}.choice_class must be {POC_ENGINEERING_DEFAULT!r}"
        )
    return values, choice_class


def _int(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LearnedSVFConfigError(f"{context} must be an integer")
    return value


def _bool(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise LearnedSVFConfigError(f"{context} must be a boolean")
    return value


def _finite_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LearnedSVFConfigError(f"{context} must be a finite numeric scalar")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise LearnedSVFConfigError(
            f"{context} must be a finite numeric scalar"
        ) from exc
    if not math.isfinite(number):
        raise LearnedSVFConfigError(f"{context} must be a finite numeric scalar")
    return number


def _string_list(value: Any, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise LearnedSVFConfigError(f"{context} must be a list of strings")
    return tuple(value)


def load_learned_svf_config(
    config_path: Path | str,
    *,
    project_root: Path | None = None,
) -> LearnedSVFTrainingConfig:
    raw, path = _load_mapping(config_path, project_root)
    root = _mapping(raw, str(path), required={"backend", "mode", "model", "training"})
    if root["backend"] != "learned_svf":
        raise LearnedSVFConfigError("backend must be 'learned_svf'")
    if root["mode"] != "A2":
        raise LearnedSVFConfigError("POC mode must be 'A2'")

    model_raw = _mapping(
        root["model"],
        "model",
        required={
            "widths", "input_channels", "ct_clip_hu", "output",
            "activation_checkpointing",
        },
    )
    widths, widths_choice_class = _choice_values(model_raw["widths"], "model.widths")
    widths_tuple = tuple(_int(width, "model.widths") for width in widths)
    if widths_tuple != (8, 16, 32, 32):
        raise LearnedSVFConfigError("POC model.widths must be [8, 16, 32, 32]")
    input_channels = _string_list(model_raw["input_channels"], "model.input_channels")
    if input_channels != ("I_RS", "I2"):
        raise LearnedSVFConfigError("model.input_channels must be [I_RS, I2]")
    ct_clip = model_raw["ct_clip_hu"]
    if not isinstance(ct_clip, list) or len(ct_clip) != 2:
        raise LearnedSVFConfigError("model.ct_clip_hu must have two values")
    ct_clip_tuple = (
        _finite_float(ct_clip[0], "model.ct_clip_hu[0]"),
        _finite_float(ct_clip[1], "model.ct_clip_hu[1]"),
    )
    if ct_clip_tuple != (-1000.0, 2000.0):
        raise LearnedSVFConfigError("model.ct_clip_hu must be [-1000, 2000]")
    output_raw = _mapping(
        model_raw["output"],
        "model.output",
        required={"components", "coordinate_system", "unit", "unbounded"},
    )
    model = LearnedSVFModelConfig(
        widths=widths_tuple,
        widths_choice_class=widths_choice_class,
        input_channels=input_channels,
        ct_clip_hu=ct_clip_tuple,
        output_components=output_raw["components"],
        output_coordinate_system=output_raw["coordinate_system"],
        output_unit=output_raw["unit"],
        output_unbounded=_bool(output_raw["unbounded"], "model.output.unbounded"),
        activation_checkpointing=_bool(
            model_raw["activation_checkpointing"],
            "model.activation_checkpointing",
        ),
    )
    if (model.output_components, model.output_coordinate_system, model.output_unit) != (
        "xyz",
        "LPS",
        "mm",
    ) or not model.output_unbounded:
        raise LearnedSVFConfigError("model output must be unbounded physical-LPS xyz millimetres")

    training = _mapping(
        root["training"],
        "training",
        required={
            "factors", "learning_rates", "updates", "optimizer", "weight_decay",
            "batch_size", "augmentation", "seed", "deterministic", "network_amp",
            "scientific_core_fp32", "checkpoint_selection",
        },
    )
    factors = training["factors"]
    learning_rates, learning_rates_choice_class = _choice_values(
        training["learning_rates"], "training.learning_rates"
    )
    updates, updates_choice_class = _choice_values(training["updates"], "training.updates")
    if not isinstance(factors, list) or not all(isinstance(factor, int) and not isinstance(factor, bool) for factor in factors):
        raise LearnedSVFConfigError("training.factors must be an integer list")
    if not (len(factors) == len(learning_rates) == len(updates)):
        raise LearnedSVFConfigError("training factors, learning_rates, and updates lengths must agree")
    levels = tuple(
        LearnedSVFLevelConfig(
            factor=factor,
            learning_rate=_finite_float(learning_rate, "training.learning_rates"),
            learning_rate_choice_class=learning_rates_choice_class,
            updates=_int(update, "training.updates"),
            updates_choice_class=updates_choice_class,
        )
        for factor, learning_rate, update in zip(factors, learning_rates, updates, strict=True)
    )
    if [(level.factor, level.learning_rate, level.updates) for level in levels] != [
        (4, 1e-4, 150),
        (2, 5e-5, 100),
    ]:
        raise LearnedSVFConfigError("POC levels must be factor 4 then 2 with approved defaults")
    weight_decay = _finite_float(training["weight_decay"], "training.weight_decay")
    if training["optimizer"] != "adam" or weight_decay != 0.0:
        raise LearnedSVFConfigError("POC optimizer must be Adam with zero weight decay")
    if _int(training["batch_size"], "training.batch_size") != 1:
        raise LearnedSVFConfigError("POC batch_size must be 1")
    if _bool(training["augmentation"], "training.augmentation"):
        raise LearnedSVFConfigError("POC augmentation must be disabled")
    if not _bool(training["deterministic"], "training.deterministic"):
        raise LearnedSVFConfigError("POC deterministic mode must be enabled")
    if not _bool(training["network_amp"], "training.network_amp") or not _bool(
        training["scientific_core_fp32"], "training.scientific_core_fp32"
    ):
        raise LearnedSVFConfigError("POC AMP is network-only and the scientific core is FP32")
    if training["checkpoint_selection"] != "final_factor2":
        raise LearnedSVFConfigError("POC checkpoint_selection must be final_factor2")

    return LearnedSVFTrainingConfig(
        backend=root["backend"],
        mode=root["mode"],
        model=model,
        levels=levels,
        optimizer=training["optimizer"],
        weight_decay=weight_decay,
        batch_size=_int(training["batch_size"], "training.batch_size"),
        augmentation=_bool(training["augmentation"], "training.augmentation"),
        seed=_int(training["seed"], "training.seed"),
        deterministic=_bool(training["deterministic"], "training.deterministic"),
        network_amp=_bool(training["network_amp"], "training.network_amp"),
        scientific_core_fp32=_bool(training["scientific_core_fp32"], "training.scientific_core_fp32"),
        checkpoint_selection=training["checkpoint_selection"],
    )


def load_learned_svf_cohort(
    cohort_path: Path | str,
    *,
    project_root: Path | None = None,
) -> LearnedSVFCohortConfig:
    raw, path = _load_mapping(cohort_path, project_root)
    cohort = _mapping(
        raw,
        str(path),
        required={"case_id", "subject_id", "moving_dose_id", "mode", "dose_weight", "organs"},
    )
    organs = cohort["organs"]
    if not isinstance(organs, list):
        raise LearnedSVFConfigError("cohort.organs must be a list")
    result = LearnedSVFCohortConfig(
        case_id=cohort["case_id"],
        subject_id=cohort["subject_id"],
        moving_dose_id=cohort["moving_dose_id"],
        mode=cohort["mode"],
        dose_weight=_finite_float(cohort["dose_weight"], "cohort.dose_weight"),
        organs=tuple(organs),
    )
    if result.moving_dose_id != "plan_1" or result.mode != "A2":
        raise LearnedSVFConfigError(
            "cohort must select the approved single Course-1 plan and A2 mode"
        )
    if result.dose_weight != 5.0 or result.organs != _APPROVED_ORGANS:
        raise LearnedSVFConfigError(
            "cohort must use the approved A2/D5 six-organ definition"
        )
    # The canonical cohort YAML is the version-controlled identity boundary;
    # patient/case names remain data rather than production-code literals.
    try:
        canonical_path = default_learned_svf_cohort_path(project_root=path.parent.parent.parent)
        canonical_raw, _ = _load_mapping(canonical_path, path.parent.parent.parent)
        canonical = _mapping(
            canonical_raw,
            str(canonical_path),
            required={
                "case_id", "subject_id", "moving_dose_id", "mode",
                "dose_weight", "organs",
            },
        )
        canonical_result = LearnedSVFCohortConfig(
            case_id=canonical["case_id"],
            subject_id=canonical["subject_id"],
            moving_dose_id=canonical["moving_dose_id"],
            mode=canonical["mode"],
            dose_weight=_finite_float(
                canonical["dose_weight"], "canonical cohort.dose_weight"
            ),
            organs=tuple(canonical["organs"]),
        )
    except LearnedSVFConfigError:
        canonical_result = None
    if canonical_result is not None and result != canonical_result:
        raise LearnedSVFConfigError(
            "cohort identity does not match the version-controlled Learned-SVF POC"
        )
    return result
