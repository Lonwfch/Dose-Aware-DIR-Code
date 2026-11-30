"""Load version-controlled experiment and evaluation default YAML files."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

from src.config.paths import resolve_project_paths
from src.config.yaml_utils import safe_load_unique

__all__ = [
    "ConfigError",
    "LoadedConfig",
    "load_evaluation_defaults",
    "load_learned_svf_config",
    "load_stage2_boundary_anchor_config",
    "load_stage2_image_boundary_constraint_config",
    "load_stage2_config",
    "load_stage2_defaults",
    "load_stage2_anatomy_fov_config",
    "load_stage2_jacobian_safety_config",
    "load_stage2_scheduler_config",
]


class ConfigError(ValueError):
    """Raised when a default YAML config cannot be loaded."""


class LoadedConfig(dict):
    """Mapping plus provenance for a loaded YAML config."""

    path: Path
    sha256: str

    def __init__(self, data: dict[str, Any], *, path: Path, sha256: str):
        super().__init__(data)
        self.path = path
        self.sha256 = sha256

    def provenance(self) -> dict[str, str]:
        return {"path": str(self.path.as_posix()), "sha256": self.sha256}


def _load(relative: str, *, project_root: Path | None = None) -> LoadedConfig:
    root = Path(project_root) if project_root is not None else resolve_project_paths().project_root
    path = (root / relative).resolve()
    if not path.is_file():
        raise ConfigError(f"missing config file: {path}")
    raw = path.read_bytes()
    try:
        data = safe_load_unique(raw.decode("utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"malformed YAML config: {path}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a mapping: {path}")
    return LoadedConfig(data, path=path, sha256=hashlib.sha256(raw).hexdigest())


def load_stage2_defaults(mode: str, *, project_root: Path | None = None) -> LoadedConfig:
    mode = str(mode).upper()
    return _load(f"configs/stage2/{mode}.yaml", project_root=project_root)


def load_stage2_scheduler_config(
    config_path: str | Path = "configs/stage2/schedulers/adaptive_direct_svf.yaml",
    *,
    project_root: Path | None = None,
) -> LoadedConfig:
    """Load a version-controlled Stage-2 scheduler policy.

    Scheduler policies are kept separate from historical scientific experiment
    YAML so selecting the experimental scheduler cannot silently change the
    fixed A2 baseline hash.
    """

    path = Path(config_path)
    relative = str(path) if not path.is_absolute() else path
    loaded = _load(relative, project_root=project_root)
    if "scheduler" not in loaded and "levels" not in loaded:
        raise ConfigError(f"scheduler config must include a scheduler or levels mapping: {loaded.path}")
    return loaded


def load_stage2_anatomy_fov_config(
    config_path: str | Path = "configs/stage2/anatomy_fov/fixed_c2_clinical_rois.yaml",
    *,
    project_root: Path | None = None,
) -> LoadedConfig:
    """Load the version-controlled anatomy-FOV candidate safety policy.

    Clinical-ROI occupancy and the union-fraction tolerance stay out of CLI
    flags so the constraint cannot become a hidden scientific override.
    """

    path = Path(config_path)
    relative = str(path) if not path.is_absolute() else path
    loaded = _load(relative, project_root=project_root)
    required = (
        "policy_id",
        "reference",
        "hard_constraint",
        "occupancy_threshold",
        "clinical_new_oob_count_tolerance",
        "clinical_new_oob_fraction_tolerance",
        "clinical_roi_new_oob_count_tolerance",
        "clinical_roi_new_oob_fraction_tolerance",
        "clinical_roi_boundary_new_oob_count_tolerance",
        "clinical_roi_boundary_new_oob_fraction_tolerance",
        "identity",
    )
    missing = [name for name in required if name not in loaded]
    if missing:
        raise ConfigError(
            "anatomy FOV config missing required fields: "
            f"{', '.join(missing)}: {loaded.path}"
        )
    return loaded


def load_stage2_jacobian_safety_config(
    config_path: str | Path = "configs/stage2/jacobian_safety/fixed_150_100_backtracking.yaml",
    *,
    project_root: Path | None = None,
) -> LoadedConfig:
    """Load a version-controlled fixed-mode Jacobian safety backtracking policy.

    Safety numbers stay out of the experiment YAML so enabling backtracking
    cannot silently change the A2 baseline hash, and they stay out of CLI
    flags so the retry budget cannot become a hidden scientific override.
    """

    path = Path(config_path)
    relative = str(path) if not path.is_absolute() else path
    loaded = _load(relative, project_root=project_root)
    required = (
        "policy_id",
        "scheduler_mode",
        "criterion",
        "max_retries_per_accepted_step",
        "learning_rate_decay",
        "decay_scope",
        "count",
        "post_level_jacobian_check",
        "run_failure_fold_fraction",
    )
    missing = [name for name in required if name not in loaded]
    if missing:
        raise ConfigError(
            "jacobian safety config missing required fields: "
            f"{', '.join(missing)}: {loaded.path}"
        )
    return loaded


def load_stage2_boundary_anchor_config(
    config_path: str | Path = "configs/stage2/boundary_anchor/fixed_c2_10_20mm.yaml",
    *,
    project_root: Path | None = None,
) -> LoadedConfig:
    """Load the version-controlled residual-SVF boundary-anchor policy.

    The 0–10 / 10–20 mm physical FOV definition stays out of CLI flags so the
    taper cannot become a hidden scientific override.
    """

    path = Path(config_path)
    relative = str(path) if not path.is_absolute() else path
    loaded = _load(relative, project_root=project_root)
    required = ("reference", "zero_band_mm", "full_band_mm", "taper")
    missing = [name for name in required if name not in loaded]
    if missing:
        raise ConfigError(
            "boundary-anchor config missing required fields: "
            f"{', '.join(missing)}: {loaded.path}"
        )
    return loaded


def load_stage2_image_boundary_constraint_config(
    config_path: str | Path = "configs/stage2/image_boundary_constraint/fixed_c2_image_faces_normal.yaml",
    *,
    project_root: Path | None = None,
) -> LoadedConfig:
    """Load the version-controlled fixed-C2 image-face normal policy."""

    path = Path(config_path)
    relative = str(path) if not path.is_absolute() else path
    loaded = _load(relative, project_root=project_root)
    required = ("policy_id", "reference", "enabled", "normal_definition")
    missing = [name for name in required if name not in loaded]
    if missing:
        raise ConfigError(
            "image-boundary constraint config missing required fields: "
            f"{', '.join(missing)}: {loaded.path}"
        )
    return loaded


def load_stage2_config(
    config_path: str | Path,
    *,
    expected_mode: str | None = None,
    project_root: Path | None = None,
) -> LoadedConfig:
    """Load one explicit Stage-2 experiment YAML and optionally validate its mode."""
    root = Path(project_root) if project_root is not None else resolve_project_paths().project_root
    path = Path(config_path)
    if not path.is_absolute():
        path = (root / path).resolve()
    else:
        path = path.resolve()
    if not path.is_file():
        raise ConfigError(f"missing config file: {path}")
    raw = path.read_bytes()
    try:
        data = safe_load_unique(raw.decode("utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"malformed YAML config: {path}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a mapping: {path}")
    config_mode = str(data.get("mode", "") or "").upper()
    if not config_mode:
        raise ConfigError(f"stage2 config must include mode: {path}")
    if expected_mode is not None and config_mode != str(expected_mode).upper():
        raise ConfigError(
            f"stage2 config mode {config_mode!r} does not match requested mode "
            f"{str(expected_mode).upper()!r}: {path}"
        )
    return LoadedConfig(data, path=path, sha256=hashlib.sha256(raw).hexdigest())


def load_evaluation_defaults(
    *,
    project_root: Path | None = None,
    config_path: str | Path | None = None,
) -> LoadedConfig:
    """Load the default evaluation contract or an explicitly selected YAML."""
    return _load(
        "configs/evaluation/default.yaml" if config_path is None else config_path,
        project_root=project_root,
    )


def load_learned_svf_config(
    config_path: str | Path,
    *,
    project_root: Path | None = None,
):
    """Load the strict Learned-SVF POC configuration without a circular import."""
    from src.config.learned_svf import load_learned_svf_config as _load_learned_svf

    return _load_learned_svf(config_path, project_root=project_root)


def bins_from_spec(spec: Any) -> list[float]:
    if isinstance(spec, dict):
        start = float(spec["start"])
        stop = float(spec["stop"])
        step = float(spec.get("step", 1.0))
        if step <= 0:
            raise ConfigError("dose bin step must be positive")
        values = []
        value = start
        while value < stop - 1e-12:
            values.append(value)
            value += step
        return values
    if isinstance(spec, (list, tuple)):
        return [float(v) for v in spec]
    raise ConfigError("dose_bins_gy must be a list or {start, stop, step} mapping")
