"""Production Stage-2 orchestration boundary (Task 5R).

This module is intentionally glue only: it resolves a validated Stage-1
artifact bundle, builds the frozen confidence/objective objects, and delegates
optimization to :func:`src.stage2.engine.run_stage2`.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, asdict, replace, fields, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import re
from types import MappingProxyType
from typing import Any, Callable, Mapping
import warnings

import torch

from src.config.paths import validate_project_volume_path, validate_project_volume_paths, resolve_project_paths, validate_data_root
from src.intake.case_selection import select_case, SelectedCase
from src.intake.case_source import ResolvedCaseSource
from src.stage1.artifact_loader import load_stage1_artifacts, inspect_stage1_artifacts
from src.stage1.artifact_manifest import Stage1ManifestError, load_stage1_manifest
from src.stage1.dose import DoseSelectionError, DoseSelectionSpec
from src.stage1.dose_provenance import (
    DoseSelectionProvenanceError,
    validate_requested_selection_against_manifest,
)
from src.stage1.provenance_guard import (
    RTStructIdentity,
    RTStructProvenanceError,
    verify_stage1_rtstruct_binding,
)
from src.confidence.types import ConfidenceConfig
from src.confidence.anatomical_confidence import build_frozen_confidence
from src.confidence.memory_bounded import (
    build_disk_bounded_runtime_confidence,
    load_verified_runtime_confidence_cache,
    seal_runtime_confidence_cache,
    trim_own_working_set,
)
from src.losses import (LossWeights, Stage2Objective, CTLossConfig,
    ConfidenceWeightedCTLoss, BaselineKeepConfig, BaselineKeepLoss,
    SVFSmoothnessLoss, JacobianLossConfig, JacobianLoss,
    CoverageLossConfig, CoverageLoss, SoftDVHConfig, SoftDVHLoss,
    Stage2ExperimentConfig, EXPERIMENTAL_KEEP_DOSE_NOCT_MODE)
from src.stage1.types import SpatialVolume
from src.stage1.dicom.nrrd_io import write_nrrd_spatial_volume
from src.pipeline.native_c1_support import (
    BoundNativeC1Support,
    bind_native_c1_support,
)
from src.stage2.direct_svf import DirectSVFParameterization
from src.stage2.engine import run_stage2, Stage2OptimizationConfig
from src.config.defaults import (
    ConfigError,
    bins_from_spec,
    load_evaluation_defaults,
    load_stage2_anatomy_fov_config,
    load_stage2_boundary_anchor_config,
    load_stage2_config,
    load_stage2_defaults,
    load_stage2_image_boundary_constraint_config,
    load_stage2_jacobian_safety_config,
    load_stage2_scheduler_config,
)
from src.stage2.anatomy_fov import AnatomyFOVConfig, configured_clinical_roi_names
from src.stage2.boundary_anchor import BoundaryAnchorConfig
from src.stage2.image_boundary_constraint import ImageBoundaryConstraintConfig
from src.stage2.jacobian_safety import JacobianSafetyBacktrackingConfig
from src.stage2.scheduler import AdaptiveSchedulerConfig, SchedulerLevelConfig
from src.stage2.local_safe_update import LocalSafeUpdatePolicy
from src.stage2.zero_proxy_safety import (
    IDENTITY_RETENTION_FLOOR,
    IDENTITY_SUPPORT_BASELINE,
    ZERO_PROXY_DOSE_GRADIENT_PROJECTION,
    ZERO_PROXY_INVALID_MAPPING_CLASSIFICATION,
    ZERO_PROXY_MAPPING_GUARD_STAGES,
    ZERO_PROXY_NONFINITE_VALID_TRANSFORM_CLASSIFICATION,
    ZERO_PROXY_NONFINITE_VELOCITY_CLASSIFICATION,
    ZERO_PROXY_SUPPORT_POLICY_ID,
    ZERO_PROXY_SUPPORT_TOLERANCE,
)
from src.evaluation.dvh_comparison import write_dvh_comparison
from src.stage2.pyramid import GeometryPyramid
from src.runtime.locking import WriterLease
from src.runtime.paths import assert_no_reparse_in_chain


class Stage2RealError(ValueError):
    """Configuration or provenance error at the real-run boundary."""


_EXPERIMENTAL_OBJECTIVE_VARIANT = "frozen_confidence_keep_dose_no_ct_v1"
_EXPERIMENTAL_OBJECTIVE_EQUATION = (
    "0*L_CT + 5*L_DVH + 0.02*L_keep + 0.1*L_smooth + 1*L_jac + 0*L_cov"
)
_EXPERIMENTAL_NON_CT_WEIGHTS = {
    "lambda_dose": 5.0,
    "lambda_keep": 0.02,
    "lambda_smooth": 0.1,
    "lambda_jac": 1.0,
    "lambda_cov": 0.0,
}
_LOCAL_SAFE_UPDATE_POLICY_ID = "p014_zero_proxy_local_increment_v1"
_LOCAL_SAFE_UPDATE_POLICY_FIELDS = frozenset(
    {
        "policy_id",
        "core_radius_factors_of_max_spacing",
        "taper_width_factor_of_max_spacing",
        "max_total_affected_to_union_fraction",
        "max_affected_union_fraction",
        "no_op_relative_increment_tolerance",
        "native_preacceptance",
    }
)
_LOCAL_SAFE_UPDATE_CONFIGS = {
    "ct_on": (
        "A2_p014_sc_abszero_v3_localstep_v1_ct_on.yaml",
        "A2_p014_sc_abszero_v3_ct_on.yaml",
    ),
    "ct_off": (
        "A2_p014_sc_abszero_v3_localstep_v1_ct_off.yaml",
        "A2_p014_sc_abszero_v3_ct_off.yaml",
    ),
}
_SMOOTH_ZERO_EXTENSION_CONFIG_NAME = (
    "A2_p014_sc_abszero_v3_localstep_v1_ct_off_smoothzero6mm_v1.yaml"
)
_ZERO_PROXY_SAFETY_POLICY = MappingProxyType(
    {
        "policy_id": ZERO_PROXY_SUPPORT_POLICY_ID,
        "support_regression_tolerance_absolute": ZERO_PROXY_SUPPORT_TOLERANCE,
        "dose_gradient_projection": ZERO_PROXY_DOSE_GRADIENT_PROJECTION,
        "identity_support_baseline": IDENTITY_SUPPORT_BASELINE,
        "identity_retention_floor": IDENTITY_RETENTION_FLOOR,
        "invalid_mapping_classification": (
            ZERO_PROXY_INVALID_MAPPING_CLASSIFICATION
        ),
        "nonfinite_velocity_classification": (
            ZERO_PROXY_NONFINITE_VELOCITY_CLASSIFICATION
        ),
        "nonfinite_valid_transform_classification": (
            ZERO_PROXY_NONFINITE_VALID_TRANSFORM_CLASSIFICATION
        ),
        "mapping_guard_stages": ZERO_PROXY_MAPPING_GUARD_STAGES,
        "required_validity_fields": (
            "residual_transform_validity",
            "warped_c1_image_support",
        ),
        "invalid_mapping_fails_closed": True,
    }
)
_FORBIDDEN_ZERO_PROXY_CONFIG_FIELDS = frozenset(
    {
        "zero_proxy_safety",
        "zero_proxy_safety_policy",
        "support_mapping_policy",
        "support_mapping_guard",
        "dose_gradient_projection",
        "support_regression_tolerance_absolute",
    }
)
_EXPERIMENTAL_CONFIDENCE_MAPS = (
    "C_safe",
    "G_RS",
    "G_2",
    "G_I",
    "C_grad_RS",
    "H_RS",
    "H_2",
    "H_I",
    "F_CT",
    "LNCC_I",
    "C_LNCC",
    "LNCC_support_fraction",
    "S_I",
    "C_A",
    "W_CT",
    "W_keep",
)


@dataclass(frozen=True)
class Stage1ManifestResolution:
    path: Path
    source: str


def _verify_optional_fixed_rtstruct(
    source: ResolvedCaseSource, fixed_rtstruct: Path | None
) -> RTStructIdentity | None:
    """Verify a supplied fixed RTSTRUCT against the selected Stage-1 binding."""
    if fixed_rtstruct is None:
        return None
    manifest_path = source.inputs.get("stage1_manifest", source.manifest_path)
    try:
        return verify_stage1_rtstruct_binding(
            Path(manifest_path), role="fixed", rtstruct_path=Path(fixed_rtstruct)
        )
    except RTStructProvenanceError as exc:
        raise Stage2RealError(
            "fixed RTSTRUCT is not bound to the selected Stage-1 manifest; "
            "refusing to run or recompute from an unbound structure"
        ) from exc


def _rtstruct_identity_dict(identity: RTStructIdentity | None) -> dict[str, Any] | None:
    if identity is None:
        return None
    return {
        "source_path": str(identity.source_path),
        "sha256": identity.sha256,
        "sop_instance_uid": identity.sop_instance_uid,
        "frame_of_reference_uids": list(identity.frame_of_reference_uids),
    }


def _validate_stage2_paths(
    paths: Any,
    *,
    case_manifest: Path | None,
    artifact_manifest: Path | None,
    stage2_config: str | Path | None,
    scheduler_config_path: str | Path | None,
    jacobian_safety_config_path: str | Path | None = None,
    anatomy_fov_config_path: str | Path | None = None,
    fixed_rtstruct: Path | None = None,
    restart_from: Path | None = None,
) -> None:
    validate_project_volume_paths(paths)
    for path, label in (
        (case_manifest, "case_manifest"),
        (artifact_manifest, "stage1_manifest"),
        (stage2_config, "stage2_config"),
        (scheduler_config_path, "scheduler_config"),
        (jacobian_safety_config_path, "jacobian_safety_config"),
        (anatomy_fov_config_path, "anatomy_fov_config"),
        (fixed_rtstruct, "fixed_rtstruct"),
        (restart_from, "restart_from"),
    ):
        if path is not None:
            validate_project_volume_path(Path(path), project_root=paths.project_root, label=label)


def _validate_writer_runtime_root(paths: Any, writer_runtime_root: Path | None) -> Path:
    if writer_runtime_root is None:
        raise Stage2RealError(
            "writer_runtime_root is required for every Stage-2 run so the local runtime WriterLease covers all writes"
        )
    writer_candidate = Path(writer_runtime_root).expanduser().absolute()
    assert_no_reparse_in_chain(writer_candidate, "writer_runtime_root")
    writer_root = validate_project_volume_path(
        writer_candidate, project_root=paths.project_root, label="writer_runtime_root"
    )
    if not writer_root.is_dir():
        raise Stage2RealError(f"writer_runtime_root is not an existing directory: {writer_root}")
    for path, label in (
        (paths.data_root, "data_root"),
        (paths.results_root, "results_root"),
        (paths.cache_root, "cache_root"),
    ):
        try:
            path.relative_to(writer_root)
        except ValueError as exc:
            raise Stage2RealError(
                f"{label} must be inside writer_runtime_root so the WriterLease covers the run: {path}"
            ) from exc
    return writer_root


def resolve_stage1_manifest(*, results_root: Path, case_id: str, explicit: Path | None = None) -> Stage1ManifestResolution:
    """Resolve one Stage-1 manifest without mutating historical artifacts."""
    if not isinstance(case_id, str) or not case_id or re.fullmatch(r"[A-Za-z0-9_.-]+", case_id) is None:
        raise Stage2RealError(f"unsafe case_id for Stage-1 resolution: {case_id!r}")
    root = Path(results_root).expanduser().resolve()
    if explicit is not None:
        candidate = Path(explicit).expanduser().resolve()
        if not candidate.is_file():
            raise Stage2RealError(f"explicit Stage-1 manifest does not exist: {candidate}")
        return Stage1ManifestResolution(candidate, "explicit")
    canonical = (root / case_id / "stage1" / "manifest.yaml").resolve()
    if canonical.is_file():
        return Stage1ManifestResolution(canonical, "canonical")
    legacy = (root / case_id / "task1c4_artifact" / "stage1_manifest.yaml").resolve()
    if legacy.is_file():
        warnings.warn(f"Using legacy Stage-1 manifest fallback (read-only): {legacy}", RuntimeWarning, stacklevel=2)
        return Stage1ManifestResolution(legacy, "legacy_fallback")
    raise Stage2RealError(f"No validated Stage-1 manifest found for case_id={case_id}; expected {canonical} or legacy fallback {legacy}. Provide --stage1-manifest to override.")


@dataclass(frozen=True)
class Stage2ModeConfiguration:
    mode: str
    weights: LossWeights
    confidence_enabled: bool
    dose_enabled: bool
    experiment: Stage2ExperimentConfig | None
    confidence_config: ConfidenceConfig
    ct_config: CTLossConfig
    soft_dvh_config: SoftDVHConfig | None
    organ_weights: Mapping[str, float]
    stage2_config_provenance: Mapping[str, Any]
    boundary_anchor: BoundaryAnchorConfig | None = None
    boundary_anchor_provenance: Mapping[str, Any] = MappingProxyType({})
    objective_variant: str | None = None
    objective_provenance: Mapping[str, Any] = MappingProxyType({})
    image_boundary_constraint: ImageBoundaryConstraintConfig | None = None
    image_boundary_constraint_provenance: Mapping[str, Any] = MappingProxyType({})
    native_c1_support_spec: Mapping[str, str] | None = None
    native_c1_dose_support: SpatialVolume | None = None
    native_c1_support_binding: Mapping[str, Any] = MappingProxyType({})
    zero_proxy_safety_policy: Mapping[str, Any] = MappingProxyType({})
    local_safe_update_policy: LocalSafeUpdatePolicy | None = None
    smooth_zero_extension_spec: Mapping[str, Any] | None = None
    smooth_zero_extension_runtime: Any | None = None


@dataclass(frozen=True)
class _BoundSoftDVHConfig(SoftDVHConfig):
    """Loss config extended with immutable run identity and derived v2 policy."""

    native_c1_support_binding: Mapping[str, Any] = MappingProxyType({})
    zero_proxy_safety_policy: Mapping[str, Any] = MappingProxyType({})
    smooth_zero_extension_binding: Mapping[str, Any] = MappingProxyType({})


@dataclass(frozen=True)
class Stage2PreflightReport:
    case_id: str
    subject_id: str
    source_type: str
    mode: str
    selected_dose_ids: tuple[str, ...]
    manifest_path: str
    artifact_manifest: str
    confidence_checksum: str | None
    organ_weights: Mapping[str, float]
    dose_min_gy: float
    dose_max_gy: float
    result_root: str
    c2_dose_loaded: bool = False
    ready: bool = True
    metadata: Mapping[str, Any] = MappingProxyType({})

    def to_dict(self) -> dict[str, Any]:
        value = {"case_id": self.case_id, "subject_id": self.subject_id, "source_type": self.source_type, "mode": self.mode, "selected_dose_ids": list(self.selected_dose_ids), "manifest_path": self.manifest_path, "artifact_manifest": self.artifact_manifest, "confidence_checksum": self.confidence_checksum, "organ_weights": dict(self.organ_weights), "dose_min_gy": self.dose_min_gy, "dose_max_gy": self.dose_max_gy, "result_root": self.result_root, "c2_dose_loaded": self.c2_dose_loaded, "ready": self.ready}
        value.update(_jsonable(dict(self.metadata)))
        return value

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def approved_confidence_config(mode: str = "A1") -> ConfidenceConfig:
    loaded = load_stage2_defaults(mode)
    return ConfidenceConfig(**loaded["confidence"])


def _normalize_resolution_policy(value: str) -> str:
    policy = str(value).strip().lower()
    if policy not in {"full", "reduced"}:
        raise Stage2RealError("optimization resolution policy must be 'full' or 'reduced'")
    return policy


def approved_adaptive_scheduler_config(
    config_path: str | Path | None = None,
) -> tuple[AdaptiveSchedulerConfig, Any]:
    """Load and validate the version-controlled experimental scheduler.

    The returned ``LoadedConfig`` carries the path and SHA-256 used in run
    provenance.  Keeping it separate from the scientific A2 YAML preserves
    the historical fixed-run configuration identity.
    """

    try:
        loaded = load_stage2_scheduler_config(
            config_path or "configs/stage2/schedulers/adaptive_direct_svf.yaml"
        )
    except ConfigError as exc:
        raise Stage2RealError(str(exc)) from exc
    configured_mode = str(loaded.get("scheduler_mode", "")).strip().lower()
    if configured_mode != "adaptive":
        raise Stage2RealError(
            f"scheduler config must declare scheduler_mode=adaptive; got {configured_mode!r}"
        )
    expected_sources = {
        "plateau_loss_source": "loss_total",
        "dose_grace_source": "raw_L_dose",
    }
    for name, expected in expected_sources.items():
        actual = loaded.get(name)
        if actual != expected:
            raise Stage2RealError(
                f"scheduler config {name} source must be {expected!r}; got {actual!r}"
            )
    block = loaded.get("scheduler")
    if not isinstance(block, Mapping):
        raise Stage2RealError("scheduler config scheduler block must be a mapping")
    level_control_names = {
        "window_size",
        "check_interval",
        "plateau_threshold",
        "patience",
        "reduction_factor",
        "max_reductions",
    }
    ambiguous = sorted(level_control_names.intersection(block))
    if ambiguous:
        raise Stage2RealError(
            "scheduler level controls must be declared per level; "
            f"global values are ambiguous: {', '.join(ambiguous)}"
        )
    raw_levels = block.get("levels")
    if not isinstance(raw_levels, (list, tuple)) or not raw_levels:
        raise Stage2RealError("scheduler config must define non-empty scheduler levels")

    required_level_fields = (
        "factor",
        "base_lr",
        "min_steps",
        "max_steps",
        "min_lr",
        "window_size",
        "check_interval",
        "plateau_threshold",
        "patience",
        "reduction_factor",
        "max_reductions",
    )
    required_global_fields = (
        "epsilon",
        "dose_grace_improvement",
        "dose_grace_updates",
        "best_relative_tolerance",
    )
    for name in required_global_fields:
        if name not in block:
            raise Stage2RealError(f"scheduler config missing required field {name!r}")

    try:
        levels_list = []
        for index, raw_level in enumerate(raw_levels):
            if not isinstance(raw_level, Mapping):
                raise TypeError(f"scheduler level {index} must be a mapping")
            missing = [name for name in required_level_fields if name not in raw_level]
            if missing:
                raise KeyError(
                    f"scheduler level {index} missing required fields: {', '.join(missing)}"
                )
            levels_list.append(SchedulerLevelConfig(**dict(raw_level)))
        levels = tuple(levels_list)
        config = AdaptiveSchedulerConfig(
            epsilon=block["epsilon"],
            dose_grace_improvement=block["dose_grace_improvement"],
            dose_grace_updates=block["dose_grace_updates"],
            best_relative_tolerance=block["best_relative_tolerance"],
            levels=levels,
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise Stage2RealError(f"invalid adaptive scheduler config: {exc}") from exc
    return config, loaded


load_adaptive_scheduler_config = approved_adaptive_scheduler_config

_FIXED_COHORT_JACOBIAN_SAFETY_CONFIG = (
    "configs/stage2/jacobian_safety/fixed_150_100_backtracking.yaml"
)
_FIXED_COHORT_JACOBIAN_SAFETY_POLICY_ID = (
    "fixed_150_100_jacobian_safety_backtracking"
)
_FIXED_COHORT_ANATOMY_FOV_CONFIG = (
    "configs/stage2/anatomy_fov/fixed_c2_clinical_rois.yaml"
)
_FIXED_COHORT_ANATOMY_FOV_POLICY_ID = "fixed_c2_clinical_roi_substantial_anatomy_fov"


def approved_jacobian_safety_config(
    config_path: str | Path | None = None,
) -> tuple[JacobianSafetyBacktrackingConfig, Any]:
    """Load the version-controlled Jacobian safety backtracking YAML."""

    path = config_path or _FIXED_COHORT_JACOBIAN_SAFETY_CONFIG
    try:
        loaded = load_stage2_jacobian_safety_config(path)
    except ConfigError as exc:
        raise Stage2RealError(str(exc)) from exc
    scheduler_mode = str(loaded.get("scheduler_mode", "")).strip().lower()
    if scheduler_mode != "fixed":
        raise Stage2RealError(
            "jacobian safety config scheduler_mode must be 'fixed'"
        )
    try:
        config = JacobianSafetyBacktrackingConfig(
            policy_id=loaded["policy_id"],
            criterion=loaded["criterion"],
            max_retries_per_accepted_step=loaded["max_retries_per_accepted_step"],
            learning_rate_decay=loaded["learning_rate_decay"],
            decay_scope=loaded["decay_scope"],
            count=loaded["count"],
            post_level_jacobian_check=loaded["post_level_jacobian_check"],
            run_failure_fold_fraction=loaded["run_failure_fold_fraction"],
        )
    except (TypeError, ValueError) as exc:
        raise Stage2RealError(f"invalid jacobian safety config: {exc}") from exc
    return config, loaded


def approved_anatomy_fov_config(
    config_path: str | Path | None = None,
) -> tuple[AnatomyFOVConfig, Any]:
    """Load a version-controlled clinical-ROI anatomy-FOV policy YAML."""

    path = config_path or _FIXED_COHORT_ANATOMY_FOV_CONFIG
    try:
        loaded = load_stage2_anatomy_fov_config(path)
    except ConfigError as exc:
        raise Stage2RealError(str(exc)) from exc
    try:
        config = AnatomyFOVConfig(
            policy_id=loaded["policy_id"],
            reference=loaded["reference"],
            hard_constraint=loaded["hard_constraint"],
            occupancy_threshold=loaded["occupancy_threshold"],
            clinical_new_oob_count_tolerance=loaded["clinical_new_oob_count_tolerance"],
            clinical_new_oob_fraction_tolerance=loaded[
                "clinical_new_oob_fraction_tolerance"
            ],
            clinical_roi_new_oob_count_tolerance=loaded[
                "clinical_roi_new_oob_count_tolerance"
            ],
            clinical_roi_new_oob_fraction_tolerance=loaded[
                "clinical_roi_new_oob_fraction_tolerance"
            ],
            clinical_roi_boundary_new_oob_count_tolerance=loaded[
                "clinical_roi_boundary_new_oob_count_tolerance"
            ],
            clinical_roi_boundary_new_oob_fraction_tolerance=loaded[
                "clinical_roi_boundary_new_oob_fraction_tolerance"
            ],
            identity=loaded["identity"],
            enforcement_mode=loaded.get("enforcement_mode", "strict_reject"),
            applicable_case_id=loaded.get("applicable_case_id"),
        )
    except (TypeError, ValueError) as exc:
        raise Stage2RealError(f"invalid anatomy FOV config: {exc}") from exc
    return config, loaded


def _validate_anatomy_fov_case_scope(
    opt: Stage2OptimizationConfig,
    case_id: str,
) -> None:
    """Prevent report-only FOV policy from escaping its versioned case scope."""

    anatomy = getattr(opt, "anatomy_fov", None)
    if anatomy is None or anatomy.enforcement_mode != "monitor_report_only":
        return
    applicable_case_id = anatomy.applicable_case_id
    if not applicable_case_id or str(case_id) != applicable_case_id:
        raise Stage2RealError(
            "anatomy FOV monitor_report_only policy "
            f"{anatomy.policy_id!r} only applies to case {applicable_case_id}; "
            f"selected case is {case_id!r}"
        )


def approved_boundary_anchor_config(
    config_path: str | Path | None = None,
) -> tuple[BoundaryAnchorConfig, Any]:
    """Load the version-controlled residual-SVF boundary-anchor YAML."""

    path = config_path or "configs/stage2/boundary_anchor/fixed_c2_10_20mm.yaml"
    try:
        loaded = load_stage2_boundary_anchor_config(path)
    except ConfigError as exc:
        raise Stage2RealError(str(exc)) from exc
    try:
        config = BoundaryAnchorConfig(
            zero_band_mm=loaded["zero_band_mm"],
            full_band_mm=loaded["full_band_mm"],
            taper=loaded["taper"],
            reference=loaded["reference"],
        )
    except (TypeError, ValueError) as exc:
        raise Stage2RealError(f"invalid boundary-anchor config: {exc}") from exc
    return config, loaded


def approved_image_boundary_constraint_config(
    config_path: str | Path | None = None,
) -> tuple[ImageBoundaryConstraintConfig, Any]:
    """Load the opt-in fixed-C2 image-face normal projection policy."""

    path = config_path or "configs/stage2/image_boundary_constraint/fixed_c2_image_faces_normal.yaml"
    try:
        loaded = load_stage2_image_boundary_constraint_config(path)
    except ConfigError as exc:
        raise Stage2RealError(str(exc)) from exc
    try:
        config = ImageBoundaryConstraintConfig(
            policy_id=loaded["policy_id"],
            reference=loaded["reference"],
            enabled=loaded["enabled"],
            normal_definition=loaded["normal_definition"],
        )
    except (TypeError, ValueError) as exc:
        raise Stage2RealError(f"invalid image-boundary constraint config: {exc}") from exc
    return config, loaded

def bind_anatomy_fov_clinical_rois(
    opt: Stage2OptimizationConfig,
    organ_weights: Mapping[str, Any] | None,
) -> Stage2OptimizationConfig:
    """Attach the run's configured C2 clinical ROIs to anatomy-FOV safety."""

    if opt.anatomy_fov is None:
        return opt
    try:
        names = configured_clinical_roi_names(organ_weights)
    except ValueError as exc:
        raise Stage2RealError(str(exc)) from exc
    return replace(opt, anatomy_fov_clinical_rois=names)


def bind_image_boundary_constraint_provenance(
    opt: Stage2OptimizationConfig,
    cfg: Stage2ModeConfiguration,
) -> Stage2OptimizationConfig:
    """Bind YAML-backed image-boundary identity into optimizer provenance."""

    provenance = dict(getattr(cfg, "image_boundary_constraint_provenance", {}) or {})
    return replace(opt, image_boundary_constraint_provenance=provenance or None)


def bind_local_safe_update_policy(
    opt: Stage2OptimizationConfig,
    cfg: Stage2ModeConfiguration,
) -> Stage2OptimizationConfig:
    """Bind only the policy and YAML identity parsed from the explicit config."""

    policy = getattr(cfg, "local_safe_update_policy", None)
    supplied_binding = (
        opt.local_safe_update_policy,
        opt.local_safe_update_config_path,
        opt.local_safe_update_config_sha256,
    )
    if policy is None:
        if any(value is not None for value in supplied_binding):
            raise Stage2RealError(
                "local_safe_update activation must come from a version-controlled Stage-2 YAML"
            )
        return opt

    if cfg.mode != "A2":
        raise Stage2RealError(
            "local_safe_update is supported only for fixed A2 P014 C/D settings"
        )
    if (
        cfg.soft_dvh_config is None
        or cfg.soft_dvh_config.mode_schema_version != 2
        or dict(cfg.soft_dvh_config.organ_modes)
        != {"SpinalCanal": "whole_organ_zero_proxy_cc"}
    ):
        raise Stage2RealError(
            "local_safe_update requires schema-v2 whole_organ_zero_proxy_cc"
        )
    if (
        cfg.image_boundary_constraint is not None
        or bool(cfg.image_boundary_constraint_provenance)
    ):
        raise Stage2RealError(
            "local_safe_update cannot enable image_boundary_constraint"
        )
    if cfg.boundary_anchor is not None or bool(cfg.boundary_anchor_provenance):
        raise Stage2RealError("local_safe_update cannot enable boundary_anchor")
    if (
        opt.scheduler_mode != "fixed"
        or tuple(opt.level_factors) != (4, 2)
        or tuple(opt.steps_per_level) != (150, 100)
        or tuple(opt.learning_rates) != (0.05, 0.02)
        or not opt.allow_incomplete_full_resolution
    ):
        raise Stage2RealError(
            "local_safe_update requires the fixed reduced A2 schedule "
            "(factors 4,2; steps 150,100; rates 0.05,0.02)"
        )

    config_provenance = dict(cfg.stage2_config_provenance)
    config_path = config_provenance.get("path")
    config_sha256 = config_provenance.get("sha256")
    if not isinstance(config_path, str) or not config_path.strip():
        raise Stage2RealError(
            "local_safe_update requires a version-controlled Stage-2 config path"
        )
    if not isinstance(config_sha256, str) or len(config_sha256) != 64:
        raise Stage2RealError(
            "local_safe_update requires a SHA-256-bound Stage-2 config"
        )
    if opt.local_safe_update_policy is not None and opt.local_safe_update_policy != policy:
        raise Stage2RealError(
            "local_safe_update optimizer override does not match the Stage-2 YAML policy"
        )
    if (
        opt.local_safe_update_config_path is not None
        and os.path.normcase(opt.local_safe_update_config_path)
        != os.path.normcase(config_path)
    ):
        raise Stage2RealError(
            "local_safe_update config path must come from the Stage-2 YAML"
        )
    if (
        opt.local_safe_update_config_sha256 is not None
        and opt.local_safe_update_config_sha256 != config_sha256
    ):
        raise Stage2RealError(
            "local_safe_update config SHA-256 must come from the Stage-2 YAML"
        )
    try:
        return replace(
            opt,
            local_safe_update_policy=policy,
            local_safe_update_config_path=config_path,
            local_safe_update_config_sha256=config_sha256,
        )
    except (TypeError, ValueError) as exc:
        raise Stage2RealError(f"invalid local_safe_update binding: {exc}") from exc


def approved_optimization_config(
    *,
    resolution_policy: str = "full",
    resolution_reason: str | None = None,
    scheduler_mode: str = "fixed",
    scheduler_config_path: str | Path | None = None,
    jacobian_safety_config_path: str | Path | None = None,
    anatomy_fov_config_path: str | Path | None = None,
    **overrides: Any,
) -> Stage2OptimizationConfig:
    if "scheduler_config" in overrides or "scheduler_config_sha256" in overrides:
        raise Stage2RealError(
            "adaptive scheduler configuration must come from the version-controlled scheduler YAML"
        )
    if (
        "jacobian_safety_backtracking" in overrides
        or "jacobian_safety_config_sha256" in overrides
    ):
        raise Stage2RealError(
            "jacobian safety configuration must come from the version-controlled YAML"
        )
    if "anatomy_fov" in overrides or "anatomy_fov_config_sha256" in overrides:
        raise Stage2RealError(
            "anatomy FOV configuration must come from the version-controlled YAML"
        )
    if "image_boundary_constraint_provenance" in overrides:
        raise Stage2RealError(
            "image-boundary constraint configuration must come from the version-controlled Stage-2 YAML"
        )
    local_policy_overrides = {
        "local_safe_update",
        "local_safe_update_policy",
        "local_safe_update_config_path",
        "local_safe_update_config_sha256",
    }.intersection(overrides)
    if local_policy_overrides:
        raise Stage2RealError(
            "local_safe_update policy and binding must come from the "
            "version-controlled Stage-2 YAML"
        )
    if "scheduler_mode" in overrides:
        scheduler_mode = str(overrides.pop("scheduler_mode"))
    if "scheduler_config_path" in overrides:
        scheduler_config_path = overrides.pop("scheduler_config_path")
    if "jacobian_safety_config_path" in overrides:
        jacobian_safety_config_path = overrides.pop("jacobian_safety_config_path")
    if "anatomy_fov_config_path" in overrides:
        anatomy_fov_config_path = overrides.pop("anatomy_fov_config_path")
    scheduler_mode = str(scheduler_mode).strip().lower()
    if scheduler_mode not in {"fixed", "adaptive"}:
        raise Stage2RealError("scheduler_mode must be 'fixed' or 'adaptive'")
    if scheduler_mode == "fixed" and scheduler_config_path is not None:
        raise Stage2RealError(
            "scheduler_config_path requires scheduler_mode=adaptive"
        )
    policy = _normalize_resolution_policy(resolution_policy)
    loaded = load_stage2_defaults("A1")
    opt = loaded["optimization"]
    block = opt[policy]
    values = dict(
        level_factors=tuple(int(v) for v in block["level_factors"]),
        steps_per_level=tuple(int(v) for v in block["steps_per_level"]),
        learning_rates=tuple(float(v) for v in block["learning_rates"]),
        betas=tuple(float(v) for v in opt.get("betas", (0.9, 0.999))),
        adam_epsilon=float(opt.get("adam_epsilon", 1e-8)),
        weight_decay=float(opt.get("weight_decay", 0.0)),
        squaring_steps=int(opt.get("squaring_steps", 6)),
        gradient_clip=None,
        retry_on_nonfinite=False,
        allow_incomplete_full_resolution=policy == "reduced",
        optimization_resolution_reason=resolution_reason,
        scheduler_mode=scheduler_mode,
    )
    if scheduler_mode == "adaptive":
        scheduler_config, loaded_scheduler = approved_adaptive_scheduler_config(
            scheduler_config_path
        )
        values.update(
            scheduler_config=scheduler_config,
            scheduler_config_path=str(loaded_scheduler.path.as_posix()),
            scheduler_config_sha256=loaded_scheduler.sha256,
        )
    if jacobian_safety_config_path is not None:
        safety_config, loaded_safety = approved_jacobian_safety_config(
            jacobian_safety_config_path
        )
        values.update(
            jacobian_safety_backtracking=safety_config,
            jacobian_safety_config_path=str(loaded_safety.path.as_posix()),
            jacobian_safety_config_sha256=loaded_safety.sha256,
        )
    if anatomy_fov_config_path is not None:
        anatomy_config, loaded_anatomy = approved_anatomy_fov_config(
            anatomy_fov_config_path
        )
        values.update(
            anatomy_fov=anatomy_config,
            anatomy_fov_config_path=str(loaded_anatomy.path.as_posix()),
            anatomy_fov_config_sha256=loaded_anatomy.sha256,
        )
    values.update(overrides)
    return Stage2OptimizationConfig(**values)


_FIXED_COHORT_LEVEL_FACTORS = (4, 2)
_FIXED_COHORT_STEPS_PER_LEVEL = (150, 100)


def _required_resolution_reason(value: str | None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires an explicit resolution reason"
        )
    return value.strip()


def _validate_fixed_cohort_optimization_config(
    opt: Stage2OptimizationConfig,
) -> None:
    if not isinstance(opt, Stage2OptimizationConfig):
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires a Stage2OptimizationConfig"
        )
    if tuple(opt.level_factors) != _FIXED_COHORT_LEVEL_FACTORS or tuple(
        opt.steps_per_level
    ) != _FIXED_COHORT_STEPS_PER_LEVEL:
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires the approved reduced 4x/2x pyramid "
            "with 150/100 steps"
        )
    if opt.scheduler_mode != "fixed" or not opt.allow_incomplete_full_resolution:
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires the fixed scheduler and an authorized "
            "reduced-resolution configuration"
        )
    safety = opt.jacobian_safety_backtracking
    if safety is None:
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires YAML-backed Jacobian safety backtracking"
        )
    if safety.policy_id != _FIXED_COHORT_JACOBIAN_SAFETY_POLICY_ID:
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires policy_id "
            f"{_FIXED_COHORT_JACOBIAN_SAFETY_POLICY_ID}"
        )
    if safety.criterion != "det_le_0" or safety.count != "accepted_safe_updates":
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires det_le_0 Jacobian safety counting "
            "accepted_safe_updates"
        )
    if safety.post_level_jacobian_check is not True:
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires an explicit post-level Jacobian check"
        )
    if not opt.jacobian_safety_config_path or not opt.jacobian_safety_config_sha256:
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires jacobian safety YAML path and sha256"
        )
    official, loaded = approved_jacobian_safety_config(
        _FIXED_COHORT_JACOBIAN_SAFETY_CONFIG
    )
    if opt.jacobian_safety_config_sha256 != loaded.sha256:
        raise Stage2RealError(
            "fixed-cohort Jacobian safety YAML sha256 does not match the official file"
        )
    if safety.as_dict() != official.as_dict():
        raise Stage2RealError(
            "fixed-cohort Jacobian safety numbers must match the official YAML"
        )
    anatomy = opt.anatomy_fov
    if anatomy is None:
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires YAML-backed anatomy-FOV safety"
        )
    if anatomy.policy_id != _FIXED_COHORT_ANATOMY_FOV_POLICY_ID:
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires policy_id "
            f"{_FIXED_COHORT_ANATOMY_FOV_POLICY_ID}"
        )
    if not opt.anatomy_fov_config_path or not opt.anatomy_fov_config_sha256:
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires anatomy FOV YAML path and sha256"
        )
    official_anatomy, loaded_anatomy = approved_anatomy_fov_config(
        _FIXED_COHORT_ANATOMY_FOV_CONFIG
    )
    if opt.anatomy_fov_config_sha256 != loaded_anatomy.sha256:
        raise Stage2RealError(
            "fixed-cohort anatomy FOV YAML sha256 does not match the official file"
        )
    if anatomy.as_dict() != official_anatomy.as_dict():
        raise Stage2RealError(
            "fixed-cohort anatomy FOV numbers must match the official YAML"
        )


def fixed_cohort_optimization_config(
    *,
    resolution_reason: str | None,
    device: str = "cpu",
    scheduler_mode: str = "fixed",
    scheduler_config_path: str | Path | None = None,
    **overrides: Any,
) -> Stage2OptimizationConfig:
    """Return the fail-closed optimization budget for the fixed cohort.

    The historical ``approved_optimization_config`` API keeps its full
    resolution default.  This separate entrypoint is the only production
    configuration path for the fixed-cohort workflow and requires a written
    reason for omitting the factor-1 level.
    """
    reason = _required_resolution_reason(resolution_reason)
    if str(scheduler_mode).strip().lower() != "fixed":
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires the fixed scheduler for the 150/100 budget"
        )
    requested_policy = overrides.pop("resolution_policy", None)
    if requested_policy is not None and _normalize_resolution_policy(requested_policy) != "reduced":
        raise Stage2RealError(
            "fixed-cohort Stage-2 only permits the reduced resolution policy"
        )
    configured_reason = overrides.pop("optimization_resolution_reason", None)
    if configured_reason is not None:
        if not isinstance(configured_reason, str) or configured_reason.strip() != reason:
            raise Stage2RealError(
                "optimization resolution reason conflicts with fixed-cohort resolution reason"
            )
    if "level_factors" in overrides or "steps_per_level" in overrides:
        raise Stage2RealError(
            "fixed-cohort Stage-2 does not permit a custom optimization pyramid"
        )
    if "jacobian_safety_config_path" in overrides:
        raise Stage2RealError(
            "fixed-cohort Jacobian safety YAML is version-controlled and not overridable"
        )
    if "anatomy_fov_config_path" in overrides:
        raise Stage2RealError(
            "fixed-cohort anatomy FOV YAML is version-controlled and not overridable"
        )
    config = approved_optimization_config(
        resolution_policy="reduced",
        resolution_reason=reason,
        device=device,
        scheduler_mode=scheduler_mode,
        scheduler_config_path=scheduler_config_path,
        jacobian_safety_config_path=_FIXED_COHORT_JACOBIAN_SAFETY_CONFIG,
        anatomy_fov_config_path=_FIXED_COHORT_ANATOMY_FOV_CONFIG,
        **overrides,
    )
    _validate_fixed_cohort_optimization_config(config)
    return config


def _selection_from_ids(ids: Any, *, label: str) -> DoseSelectionSpec:
    if isinstance(ids, (str, bytes)):
        raise Stage2RealError(f"{label} dose_ids must be a sequence, not a string")
    try:
        normalized = tuple(ids)
        aggregation = "single" if len(normalized) == 1 else "sum"
        return DoseSelectionSpec(aggregation, normalized)
    except (DoseSelectionError, TypeError, ValueError) as exc:
        raise Stage2RealError(f"{label} has an invalid dose selection: {exc}") from exc


def _configured_dose_selection(cfg: Stage2ModeConfiguration) -> DoseSelectionSpec:
    experiment = cfg.experiment
    ids = ("plan_1",) if experiment is None else experiment.moving_dose_ids
    return _selection_from_ids(ids, label="Stage-2 configuration")


def _loaded_dose_selection(provenance: Any, *, label: str) -> DoseSelectionSpec:
    aggregation = getattr(provenance, "dose_aggregation", None)
    ids = getattr(provenance, "selected_dose_ids", None)
    if aggregation is None or ids is None:
        raise Stage2RealError(
            f"{label} is missing authoritative dose aggregation and selected_dose_ids"
        )
    if isinstance(ids, (str, bytes)):
        raise Stage2RealError(f"{label} selected_dose_ids must be a sequence")
    try:
        selection = DoseSelectionSpec(aggregation, tuple(ids))
    except (DoseSelectionError, TypeError, ValueError) as exc:
        raise Stage2RealError(f"{label} has an invalid authoritative dose selection: {exc}") from exc
    manifest_provenance = getattr(provenance, "manifest_provenance", {})
    manifest_dose_ids: Any = selection.dose_ids
    artifact_references = None
    canonical_target_geometry = None
    manifest_path = getattr(provenance, "manifest_path", None)
    dose_selection_record = (
        manifest_provenance.get("dose_selection")
        if isinstance(manifest_provenance, Mapping)
        else None
    )
    # Schema-v2 canonicalized selection records are bound to the generated
    # artifact references and the selected C1 CT target geometry. A schema-v2
    # summed record remains selectable per-component for artifact QA, so only
    # an exact schema-v2 single record binds a single-dose request here.
    requires_manifest_binding = (
        isinstance(dose_selection_record, Mapping)
        and dose_selection_record.get("schema_version") == 2
        and (
            selection.aggregation == "sum"
            or (
                selection.aggregation == "single"
                and dose_selection_record.get("aggregation") == "single"
            )
        )
    )
    if manifest_path is not None and requires_manifest_binding:
        manifest_path = Path(manifest_path)
        if manifest_path.is_file():
            try:
                manifest = load_stage1_manifest(manifest_path)
            except (OSError, Stage1ManifestError, TypeError, ValueError) as exc:
                raise Stage2RealError(
                    f"{label} could not reload the Stage-1 manifest for dose provenance: {exc}"
                ) from exc
            manifest_dose_ids = manifest.doses
            artifact_references = manifest.doses
            canonical_target_geometry = manifest.native_c1
    try:
        validate_requested_selection_against_manifest(
            manifest_provenance,
            selection,
            manifest_dose_ids=manifest_dose_ids,
            artifact_references=artifact_references,
            canonical_target_geometry=canonical_target_geometry,
        )
    except DoseSelectionProvenanceError as exc:
        raise Stage2RealError(f"{label} manifest dose-selection provenance is invalid: {exc}") from exc
    return selection


def _dose_selection_label(selection: DoseSelectionSpec) -> str:
    return ",".join(selection.dose_ids)


def _assert_dose_selection_matches(
    requested: DoseSelectionSpec,
    loaded: DoseSelectionSpec,
    *,
    label: str,
) -> None:
    if requested != loaded:
        raise Stage2RealError(
            f"{label} dose selection does not match the requested Stage-2 "
            f"selection: requested={requested.aggregation}:{requested.dose_ids}, "
            f"loaded={loaded.aggregation}:{loaded.dose_ids}"
        )


def _stage2_config_provenance(loaded: Any, weights: LossWeights) -> dict[str, Any]:
    return {
        "path": str(loaded.path.as_posix()),
        "sha256": loaded.sha256,
        "effective_config": dict(loaded),
        "loss_weights": {
            "lambda_CT": weights.lambda_CT,
            "lambda_dose": weights.lambda_dose,
            "lambda_keep": weights.lambda_keep,
            "lambda_smooth": weights.lambda_smooth,
            "lambda_jac": weights.lambda_jac,
            "lambda_cov": weights.lambda_cov,
        },
    }


def _parse_local_safe_update_policy(
    loaded: Mapping[str, Any], *, mode: str
) -> LocalSafeUpdatePolicy | None:
    """Parse the one approved, explicit P014 local-safe-update opt-in."""

    if "local_safe_update" not in loaded:
        return None
    if loaded.get("boundary_anchor") is not None:
        raise Stage2RealError("local_safe_update cannot enable boundary_anchor")
    spec = loaded.get("local_safe_update")
    if not isinstance(spec, Mapping):
        raise Stage2RealError("local_safe_update must be a mapping")
    unknown = sorted(set(spec) - _LOCAL_SAFE_UPDATE_POLICY_FIELDS)
    if unknown:
        raise Stage2RealError(
            f"unknown local_safe_update fields: {unknown}"
        )
    missing = sorted(_LOCAL_SAFE_UPDATE_POLICY_FIELDS - set(spec))
    if missing:
        raise Stage2RealError(
            f"local_safe_update is missing required fields: {missing}"
        )
    try:
        raw_factors = spec["core_radius_factors_of_max_spacing"]
        if not isinstance(raw_factors, (tuple, list)):
            raise ValueError(
                "core_radius_factors_of_max_spacing must be a sequence"
            )
        policy = LocalSafeUpdatePolicy(
            policy_id=spec["policy_id"],
            core_radius_factors_of_max_spacing=tuple(raw_factors),
            taper_width_factor_of_max_spacing=spec[
                "taper_width_factor_of_max_spacing"
            ],
            max_total_affected_to_union_fraction=spec[
                "max_total_affected_to_union_fraction"
            ],
            max_affected_union_fraction=spec[
                "max_affected_union_fraction"
            ],
            no_op_relative_increment_tolerance=spec[
                "no_op_relative_increment_tolerance"
            ],
            native_preacceptance=spec["native_preacceptance"],
        )
    except (TypeError, ValueError) as exc:
        raise Stage2RealError(
            f"local_safe_update must match the exact approved P014 policy: {exc}"
        ) from exc

    if mode != "A2":
        raise Stage2RealError(
            "local_safe_update is supported only for fixed A2 P014 C/D settings"
        )
    soft = loaded.get("soft_dvh")
    if (
        not isinstance(soft, Mapping)
        or soft.get("mode_schema_version") != 2
    ):
        raise Stage2RealError(
            "local_safe_update requires schema-v2 whole_organ_zero_proxy_cc"
        )
    organ_modes = soft.get("organ_modes")
    if (
        not isinstance(organ_modes, Mapping)
        or dict(organ_modes)
        != {"SpinalCanal": "whole_organ_zero_proxy_cc"}
    ):
        raise Stage2RealError(
            "local_safe_update requires schema-v2 whole_organ_zero_proxy_cc"
        )
    if loaded.get("image_boundary_constraint") is not None:
        raise Stage2RealError(
            "local_safe_update cannot enable image_boundary_constraint"
        )

    weights = loaded.get("weights")
    ct_weight = weights.get("lambda_CT") if isinstance(weights, Mapping) else None
    if isinstance(ct_weight, bool) or ct_weight not in (0.0, 1.0):
        raise Stage2RealError(
            "local_safe_update requires exact C/D P014 settings"
        )
    arm = "ct_on" if float(ct_weight) == 1.0 else "ct_off"
    local_name, base_name = _LOCAL_SAFE_UPDATE_CONFIGS[arm]
    extension_enabled = "smooth_zero_extension" in loaded
    if extension_enabled:
        if arm != "ct_off":
            raise Stage2RealError("smooth zero extension v1 is limited to the P014 CT-off arm")
        local_name = _SMOOTH_ZERO_EXTENSION_CONFIG_NAME
    project_root = Path(__file__).resolve().parents[2]
    base_path = project_root / "configs" / "stage2" / "experiments" / base_name
    approved_path = (
        project_root / "configs" / "stage2" / "experiments" / local_name
    ).resolve()
    try:
        base = load_stage2_config(base_path, expected_mode="A2")
    except ConfigError as exc:
        raise Stage2RealError(
            f"cannot load the fixed A2 P014 C/D contract: {exc}"
        ) from exc
    contract = dict(loaded)
    contract.pop("local_safe_update")
    if extension_enabled:
        contract.pop("smooth_zero_extension")
    if contract != dict(base):
        raise Stage2RealError(
            "local_safe_update requires exact C/D P014 settings copied from the v3 contract"
        )
    loaded_path = getattr(loaded, "path", None)
    if loaded_path is None or os.path.normcase(str(Path(loaded_path).resolve())) != os.path.normcase(str(approved_path)):
        raise Stage2RealError(
            "local_safe_update activation requires the version-controlled P014 C/D YAML"
        )
    return policy


def _parse_smooth_zero_extension_spec(
    loaded: Mapping[str, Any], *, mode: str,
    local_safe_update_policy: LocalSafeUpdatePolicy | None,
) -> Mapping[str, Any] | None:
    block = loaded.get("smooth_zero_extension")
    if block is None:
        return None
    raise Stage2RealError("Historical smooth zero extension is unavailable in the public release")


def _validate_experimental_objective(
    loaded: Mapping[str, Any], weights: LossWeights
) -> Mapping[str, Any]:
    """Validate the no-CT experiment without introducing new loss semantics."""
    block = loaded.get("experimental_objective")
    if not isinstance(block, Mapping):
        raise Stage2RealError(
            "A2_KEEP_DOSE_NOCT requires an experimental_objective mapping"
        )
    required = {
        "variant",
        "equation",
        "direct_ct_similarity",
        "confidence_source",
        "confidence_maps",
        "keep_term",
        "keep_weight_map",
        "dose_term",
        "dose_support",
        "dose_confidence_mask",
    }
    unknown = sorted(set(block).difference(required))
    missing = sorted(required.difference(block))
    if missing:
        raise Stage2RealError(
            "experimental_objective missing required fields: "
            + ", ".join(missing)
        )
    if unknown:
        raise Stage2RealError(
            "experimental_objective has unknown fields: " + ", ".join(unknown)
        )
    expected = {
        "variant": _EXPERIMENTAL_OBJECTIVE_VARIANT,
        "equation": _EXPERIMENTAL_OBJECTIVE_EQUATION,
        "direct_ct_similarity": "disabled",
        "confidence_source": "stage1_ct_agreement",
        "confidence_maps": list(_EXPERIMENTAL_CONFIDENCE_MAPS),
        "keep_term": "BaselineKeepLoss",
        "keep_weight_map": "W_keep",
        "dose_term": "SoftDVHLoss",
        "dose_support": "C_D_RS",
        "dose_confidence_mask": "none",
    }
    for name, value in expected.items():
        if block.get(name) != value:
            raise Stage2RealError(
                f"experimental_objective {name} must be {value!r}; "
                f"got {block.get(name)!r}"
            )
    if weights.lambda_CT != 0.0:
        raise Stage2RealError(
            "A2_KEEP_DOSE_NOCT requires lambda_CT=0 so direct CT similarity "
            "is absent"
        )
    for name, expected_value in _EXPERIMENTAL_NON_CT_WEIGHTS.items():
        if getattr(weights, name) != expected_value:
            raise Stage2RealError(
                "A2_KEEP_DOSE_NOCT must inherit the approved A2_dosew5 "
                f"{name}={expected_value}; got {getattr(weights, name)}"
            )
    return MappingProxyType(dict(block))


def build_mode_configuration(
    mode: str,
    *,
    organ_weights: Mapping[str, float] | None = None,
    stage2_config: str | Path | None = None,
) -> Stage2ModeConfiguration:
    mode = str(mode).upper()
    allowed_modes = {"Z0", "R0", "A1", "A2", "A3", EXPERIMENTAL_KEEP_DOSE_NOCT_MODE}
    if mode not in allowed_modes:
        raise Stage2RealError(
            "mode must be one of Z0, R0, A1, A2, A3, A2_KEEP_DOSE_NOCT"
        )
    if mode in {"Z0", "R0"}:
        if (
            stage2_config is not None
            and Path(stage2_config).name
            in {pair[0] for pair in _LOCAL_SAFE_UPDATE_CONFIGS.values()}
        ):
            raise Stage2RealError(
                "local_safe_update is supported only for fixed A2 P014 C/D settings"
            )
        organs = {str(k): float(v) for k, v in (organ_weights or {}).items()}
        conf = approved_confidence_config("A1")
        ct = CTLossConfig(10.0, .75, 1e-6, 1e-6)
        vals = {"Z0": (0, 0, 0, 0, 0, 0), "R0": (0, 0, .02, .1, 1, 2)}[mode]
        weights = LossWeights(*vals)
        return Stage2ModeConfiguration(
            mode, weights, False, False, None, conf, ct, None, MappingProxyType(organs),
            MappingProxyType({}),
        )

    if mode == EXPERIMENTAL_KEEP_DOSE_NOCT_MODE and stage2_config is None:
        raise Stage2RealError(
            "A2_KEEP_DOSE_NOCT requires an explicit version-controlled stage2_config"
        )
    try:
        if stage2_config is None:
            loaded = load_stage2_defaults(mode)
        else:
            loaded = load_stage2_config(stage2_config, expected_mode=mode)
    except ConfigError as exc:
        raise Stage2RealError(str(exc)) from exc
    attempted_policy_fields = _FORBIDDEN_ZERO_PROXY_CONFIG_FIELDS.intersection(loaded)
    if attempted_policy_fields:
        raise Stage2RealError(
            "zero-proxy safety policy is derived from schema v2 and cannot be "
            f"configured or overridden: {sorted(attempted_policy_fields)}"
        )
    local_safe_update_policy = _parse_local_safe_update_policy(
        loaded, mode=mode
    )
    smooth_zero_extension_spec = _parse_smooth_zero_extension_spec(
        loaded, mode=mode,
        local_safe_update_policy=local_safe_update_policy,
    )
    yaml_organs = {str(k): float(v) for k, v in (loaded.get("organ_weights") or {}).items()}
    organs = yaml_organs if organ_weights is None else {str(k): float(v) for k, v in organ_weights.items()}
    if any(v < 0 or not torch.isfinite(torch.tensor(v)) for v in organs.values()):
        raise Stage2RealError("organ weights must be finite and non-negative")
    if mode in {"A2", "A3", EXPERIMENTAL_KEEP_DOSE_NOCT_MODE} and not any(v > 0 for v in organs.values()):
        raise Stage2RealError("dose modes require at least one strictly positive organ weight")
    conf = ConfidenceConfig(**loaded["confidence"])
    ct = CTLossConfig(**loaded["ct_loss"])
    dose = None
    support_spec = None
    safety_policy: Mapping[str, Any] = MappingProxyType({})
    if loaded.get("dose_enabled"):
        soft = loaded["soft_dvh"]
        if not isinstance(soft, Mapping):
            raise Stage2RealError("soft_dvh must be a mapping")
        allowed_soft_dvh_fields = {
            "dose_bins_gy",
            "temperature_per_gy",
            "epsilon",
            "mode_schema_version",
            "organ_modes",
            "native_c1_support",
        }
        unknown_soft_dvh_fields = sorted(set(soft) - allowed_soft_dvh_fields)
        if unknown_soft_dvh_fields:
            raise Stage2RealError(
                f"unknown soft_dvh fields: {unknown_soft_dvh_fields}"
            )
        mode_schema_version = soft.get("mode_schema_version", 1)
        support_spec = soft.get("native_c1_support")
        if mode_schema_version == 2 and organ_weights is not None:
            raise Stage2RealError(
                "schema v2 requires YAML-bound active ROI weights; CLI organ_weights overrides are not permitted"
            )
        if support_spec is not None and mode_schema_version != 2:
            raise Stage2RealError(
                "soft_dvh.native_c1_support is schema v2 only"
            )
        if mode_schema_version == 2:
            if support_spec is None:
                raise Stage2RealError(
                    "schema v2 requires soft_dvh.native_c1_support"
                )
            if not isinstance(support_spec, Mapping):
                raise Stage2RealError(
                    "soft_dvh.native_c1_support must be a mapping"
                )
            if set(support_spec) != {"path", "dose_id", "sha256"}:
                raise Stage2RealError(
                    "soft_dvh.native_c1_support must contain only path, dose_id, and sha256"
                )
            raise Stage2RealError("Historical native C1 support binding is unavailable in the public release")
        elif "native_c1_support" in soft:
            raise Stage2RealError(
                "soft_dvh.native_c1_support is schema v2 only"
            )
        if "organ_modes" in soft and "mode_schema_version" not in soft:
            raise Stage2RealError(
                "soft_dvh.organ_modes requires an explicit mode_schema_version"
            )
        dose = SoftDVHConfig(
            dose_bins_gy=torch.tensor(bins_from_spec(soft["dose_bins_gy"]), dtype=torch.float64),
            temperature_per_gy=float(soft["temperature_per_gy"]),
            organ_weights=organs,
            epsilon=float(soft["epsilon"]),
            mode_schema_version=mode_schema_version,
            organ_modes=soft.get("organ_modes", {}),
        )
    w = loaded["weights"]
    weights = LossWeights(
        float(w["lambda_CT"]), float(w["lambda_dose"]), float(w["lambda_keep"]),
        float(w["lambda_smooth"]), float(w["lambda_jac"]), float(w["lambda_cov"]),
    )
    objective_variant = None
    objective_provenance: Mapping[str, Any] = MappingProxyType({})
    if mode == EXPERIMENTAL_KEEP_DOSE_NOCT_MODE:
        objective_provenance = _validate_experimental_objective(loaded, weights)
        objective_variant = str(objective_provenance["variant"])
    exp = Stage2ExperimentConfig(
        mode=mode,
        confidence_enabled=bool(loaded.get("confidence_enabled")),
        dose_enabled=bool(loaded.get("dose_enabled")),
        weights=weights,
        moving_dose_ids=tuple(loaded.get("moving_dose_ids") or ("plan_1",)),
        scientific_config_id="default" if stage2_config is None else loaded.path.stem,
        stage2_config_path=str(loaded.path.as_posix()),
        stage2_config_sha256=loaded.sha256,
    )
    boundary_anchor = None
    boundary_provenance: dict[str, Any] = {}
    spec = loaded.get("boundary_anchor")
    if spec is not None:
        if not isinstance(spec, Mapping) or "config" not in spec:
            raise Stage2RealError("boundary_anchor must be a mapping with a config path")
        unknown = [key for key in spec if key != "config"]
        if unknown:
            raise Stage2RealError(
                f"boundary_anchor has unknown fields: {sorted(unknown)}"
            )
        boundary_anchor, loaded_anchor = approved_boundary_anchor_config(spec["config"])
        boundary_provenance = {
            "zero_band_mm": boundary_anchor.zero_band_mm,
            "full_band_mm": boundary_anchor.full_band_mm,
            "taper": boundary_anchor.taper,
            "reference": boundary_anchor.reference,
            "policy_id": loaded_anchor.get("policy_id"),
            "config_path": str(loaded_anchor.path.as_posix()),
            "config_sha256": loaded_anchor.sha256,
        }
    image_boundary_constraint = None
    image_boundary_provenance: dict[str, Any] = {}
    image_spec = loaded.get("image_boundary_constraint")
    if image_spec is not None:
        if not isinstance(image_spec, Mapping) or "config" not in image_spec:
            raise Stage2RealError("image_boundary_constraint must be a mapping with a config path")
        unknown = [key for key in image_spec if key != "config"]
        if unknown:
            raise Stage2RealError(
                f"image_boundary_constraint has unknown fields: {sorted(unknown)}"
            )
        image_boundary_constraint, loaded_image = approved_image_boundary_constraint_config(image_spec["config"])
        image_boundary_provenance = {
            **image_boundary_constraint.as_dict(),
            "config_path": str(loaded_image.path.as_posix()),
            "config_sha256": loaded_image.sha256,
        }
    return Stage2ModeConfiguration(
        mode, weights, bool(loaded.get("confidence_enabled")), bool(loaded.get("dose_enabled")),
        exp, conf, ct, dose, MappingProxyType(organs),
        MappingProxyType(_stage2_config_provenance(loaded, weights)),
        boundary_anchor,
        MappingProxyType(boundary_provenance),
        objective_variant,
        objective_provenance,
        image_boundary_constraint,
        MappingProxyType(image_boundary_provenance),
        MappingProxyType(dict(support_spec)) if support_spec is not None else None,
        None,
        MappingProxyType({}),
        safety_policy,
        local_safe_update_policy,
        smooth_zero_extension_spec,
    )



def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return {f.name: _jsonable(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        try: return value.tolist()
        except Exception: pass
    if hasattr(value, "item"):
        try: return value.item()
        except Exception: pass
    return value

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _config_dict(value: Any) -> dict[str, Any] | None:
    return None if value is None else _jsonable(value)

def _git_provenance() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return {"commit": commit, "dirty": dirty, "status": "dirty" if dirty else "clean"}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None, "status": "unavailable"}

def _original_source_type(selected: Any, source: Any) -> str:
    return getattr(getattr(selected, 'spec', None), 'source_type', source.source_type)

def _resolution_provenance(
    opt: Stage2OptimizationConfig,
    fixed_c2_geometry: Any,
    resolution_reason: str | None = None,
) -> dict[str, Any]:
    factors = tuple(int(value) for value in opt.level_factors)
    if factors == (4, 2, 1):
        policy = "FULL"
        default_reason = "factor-1 optimization selected within the available execution envelope"
    elif factors == (4, 2):
        policy = "REDUCED"
        default_reason = "approved reduced production pyramid selected by experiment configuration"
    else:
        policy = "CUSTOM"
        default_reason = "explicit non-production optimization configuration"
    configured_reason = resolution_reason or opt.optimization_resolution_reason
    reason = str(configured_reason).strip() if configured_reason else default_reason
    geometries = GeometryPyramid.from_geometry(
        fixed_c2_geometry,
        factors,
    ).levels
    detected_cuda_total_memory_bytes = None
    if str(opt.device).startswith("cuda") and torch.cuda.is_available():
        try:
            detected_cuda_total_memory_bytes = int(
                torch.cuda.get_device_properties(0).total_memory
            )
        except (AssertionError, RuntimeError):
            pass
    return {
        "optimization_resolution_policy": policy,
        "optimization_resolution_reason": reason,
        "optimization_geometries": [
            _jsonable(level.geometry)
            for level in geometries
        ],
        "native_c2_geometry": _jsonable(fixed_c2_geometry),
        "final_evaluation_geometry": _jsonable(fixed_c2_geometry),
        "velocity_units": "physical_mm",
        "vector_amplitude_scaled_for_resolution": False,
        "kmp_duplicate_lib_ok": os.environ.get("KMP_DUPLICATE_LIB_OK"),
        "detected_cuda_total_memory_bytes": detected_cuda_total_memory_bytes,
    }


def _scheduler_provenance(opt: Stage2OptimizationConfig) -> dict[str, Any]:
    scheduler_source = Path(__file__).resolve().parents[1] / "stage2" / "scheduler.py"
    return {
        "mode": opt.scheduler_mode,
        "config": None if opt.scheduler_config is None else opt.scheduler_config.as_dict(),
        "config_path": opt.scheduler_config_path,
        "config_sha256": opt.scheduler_config_sha256,
        "source": {
            "path": str(scheduler_source),
            "sha256": _sha256(scheduler_source) if scheduler_source.is_file() else None,
        },
        "plateau_loss_source": "loss_total",
        "dose_grace_source": "raw_L_dose",
    }


def _jacobian_safety_provenance(opt: Stage2OptimizationConfig) -> dict[str, Any] | None:
    safety = opt.jacobian_safety_backtracking
    if safety is None:
        return None
    return {
        **safety.as_dict(),
        "config_path": opt.jacobian_safety_config_path,
        "config_sha256": opt.jacobian_safety_config_sha256,
    }


def _anatomy_fov_provenance(opt: Stage2OptimizationConfig) -> dict[str, Any] | None:
    anatomy = opt.anatomy_fov
    if anatomy is None:
        return None
    return {
        **anatomy.as_dict(),
        "clinical_rois": list(opt.anatomy_fov_clinical_rois or ()),
        "config_path": opt.anatomy_fov_config_path,
        "config_sha256": opt.anatomy_fov_config_sha256,
    }


def _provenance_metadata(paths: Any, selected: SelectedCase, source: ResolvedCaseSource, inputs: Any, cfg: Stage2ModeConfiguration, confidence: Any, opt: Stage2OptimizationConfig | None = None, resolution_reason: str | None = None, fixed_rtstruct_identity: RTStructIdentity | None = None) -> dict[str, Any]:
    opt = opt or approved_optimization_config()
    provenance = inputs.provenance
    selection = _loaded_dose_selection(provenance, label="loaded Stage-1 provenance")
    selected_refs = {
        key: value
        for key, value in provenance.artifact_sha256.items()
        if any(key.startswith(f"doses.{dose_id}.") for dose_id in selection.dose_ids)
    }
    selected_dose = _dose_selection_label(selection)
    metadata = {
        "case_id": inputs.case_id, "subject_id": inputs.subject_id,
        "case_manifest": {"path": str(selected.manifest_path), "sha256": _sha256(selected.manifest_path)},
        "source_type": _original_source_type(selected, source), "original_source_type": _original_source_type(selected, source),
        "manifest_resolution_source": getattr(source, "manifest_resolution_source", "explicit"),
        "stage1_artifact_manifest": {"path": str(source.manifest_path), "sha256": _sha256(source.manifest_path)},
        "stage1_artifact_provenance": _jsonable(provenance.manifest_provenance),
        "artifact_sha256": _jsonable(dict(provenance.artifact_sha256)),
        "dose_selection": {"aggregation": selection.aggregation, "dose_ids": list(selection.dose_ids), "selected_artifacts": selected_refs},
        "selected_dose": selected_dose, "selected_dose_ids": list(selection.dose_ids),
        "confidence_configuration": _config_dict(cfg.confidence_config),
        "confidence_config": _config_dict(cfg.confidence_config),
        "confidence_checksum": _confidence_checksum(confidence),
        "confidence_fingerprints": {name: _sha256_tensor_planes(getattr(confidence, name)) for name in ("C_safe", "W_CT", "W_keep")},
        "loss_weights": _config_dict(cfg.weights), "ct_loss_configuration": _config_dict(cfg.ct_config),
        "experiment_config": _config_dict(cfg.experiment),
        "stage2_config": dict(cfg.stage2_config_provenance),
        "stage2_defaults": {
            "path": cfg.stage2_config_provenance.get("path"),
            "sha256": cfg.stage2_config_provenance.get("sha256"),
        },
        "softdvh": _config_dict(cfg.soft_dvh_config), "active_organ_weights": dict(cfg.organ_weights),
        "softdvh_bins_gy": list(range(52)),
        "softdvh_temperature_per_gy": 2.0,
        "jacobian_configuration": _config_dict(JacobianLossConfig(.20, 1e-6)), "jacobian_config": _config_dict(JacobianLossConfig(.20, 1e-6)),
        "coverage_configuration": _config_dict(CoverageLossConfig(1e-6)),
        "pyramid": {"level_factors": list(opt.level_factors), "learning_rates": list(opt.learning_rates), "steps_per_level": list(opt.steps_per_level)},
        "scheduler": _scheduler_provenance(opt),
        "jacobian_safety_backtracking": _jacobian_safety_provenance(opt),
        "anatomy_fov": _anatomy_fov_provenance(opt),
        "boundary_anchor": dict(getattr(cfg, "boundary_anchor_provenance", {}) or {}),
        "image_boundary_constraint": dict(getattr(cfg, "image_boundary_constraint_provenance", {}) or {}),
        "pyramid_factors": list(opt.level_factors), "learning_rates": list(opt.learning_rates), "steps_per_level": list(opt.steps_per_level),
        "optimizer": {"type": "Adam", "betas": list(opt.betas), "epsilon": opt.adam_epsilon, "weight_decay": opt.weight_decay},
        "optimizer_configuration": {"type": "Adam", "betas": list(opt.betas), "epsilon": opt.adam_epsilon, "weight_decay": opt.weight_decay},
        "svf_squaring_steps": opt.squaring_steps, "requested_device": opt.device, "effective_device": str(opt.device), "device": opt.device, "dtype": str(opt.dtype), "cuda_available": bool(torch.cuda.is_available()), "device_available": bool(opt.device == "cpu" or torch.cuda.is_available()), "cuda_device_name": (torch.cuda.get_device_name(0) if opt.device == "cuda" and torch.cuda.is_available() else None), "pytorch_version": torch.__version__, "cuda_version": torch.version.cuda, "dtype": str(opt.dtype), "device_available": bool(opt.device == "cpu" or torch.cuda.is_available()),
        "geometry": {"fixed_c2": _jsonable(getattr(getattr(inputs, "I2", None), "geometry", None)), "native_c1": _jsonable(getattr(getattr(inputs, "D1", None), "geometry", None))},
        "roots": {"project_root": str(paths.project_root), "project_root_provenance": paths.project_root_source, "data_root": str(paths.data_root), "data_root_provenance": paths.data_root_source, "results_root": str(paths.results_root), "results_root_provenance": paths.results_root_source, "cache_root": str(paths.cache_root), "cache_root_provenance": paths.cache_root_source},
        "c2_dose_loaded": False, "git": _git_provenance(),
    } | _resolution_provenance(opt, inputs.I2.geometry, resolution_reason)
    if fixed_rtstruct_identity is not None:
        metadata["fixed_rtstruct_binding"] = _rtstruct_identity_dict(fixed_rtstruct_identity)
    metadata.update(_zero_proxy_provenance(cfg))
    metadata.update(
        _local_safe_update_provenance(opt, inputs.I2.geometry)
    )
    if cfg.objective_variant is not None:
        metadata["experimental_objective"] = _jsonable(dict(cfg.objective_provenance))
        metadata["confidence_freeze"] = {
            "source": "stage1_ct_agreement",
            "computed_once": True,
            "frozen": True,
            "detached": all(
                not getattr(confidence, name).requires_grad
                and getattr(confidence, name).grad_fn is None
                for name in ("C_safe", "C_A", "W_CT", "W_keep")
            ),
            "checksum": _confidence_checksum(confidence),
        }
    return metadata


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _source_for_case(selected: SelectedCase, data_root: Path, results_root: Path, artifact_manifest: Path | None) -> ResolvedCaseSource:
    try:
        resolution = resolve_stage1_manifest(
            results_root=results_root,
            case_id=selected.spec.case_id,
            explicit=artifact_manifest,
        )
    except Stage2RealError as exc:
        if artifact_manifest is not None or selected.spec.source_type == "stage1_artifacts":
            raise
        raise Stage2RealError(
            "validated stage1_manifest is required; Stage2 does not recompute Stage-1 from raw DICOM"
        ) from exc
    manifest = resolution.path
    return ResolvedCaseSource(selected.spec.case_id, selected.spec.subject_id,
                              "stage1_artifacts", manifest, manifest.parent,
                              {"stage1_manifest": manifest},
                              manifest_resolution_source=resolution.source)


def _bind_native_c1_support_configuration(
    cfg: Stage2ModeConfiguration,
    *,
    stage1_manifest_path: Path,
    selected_case_id: str,
    manifest_case_id: str,
    selected_dose_ids: tuple[str, ...],
    native_c1_geometry: Any,
    retain_volume: bool,
) -> Stage2ModeConfiguration:
    """Validate the v2 sidecar against the selected frozen Stage-1 identity."""
    if cfg.soft_dvh_config is None or cfg.soft_dvh_config.mode_schema_version != 2:
        return cfg
    if cfg.native_c1_support_spec is None or not cfg.zero_proxy_safety_policy:
        raise Stage2RealError(
            "schema v2 requires its frozen support binding and derived safety policy"
        )
    try:
        bound: BoundNativeC1Support = bind_native_c1_support(
            cfg.native_c1_support_spec,
            stage1_manifest_path=stage1_manifest_path,
            selected_case_id=selected_case_id,
            manifest_case_id=manifest_case_id,
            selected_dose_ids=selected_dose_ids,
            native_c1_geometry=native_c1_geometry,
        )
    except (OSError, TypeError, ValueError) as exc:
        raise Stage2RealError(f"native C1 support binding failed: {exc}") from exc
    identity = _jsonable(bound.identity)
    policy = _jsonable(cfg.zero_proxy_safety_policy)
    resolved_config = dict(cfg.stage2_config_provenance)
    resolved_config["native_c1_support_binding"] = identity
    resolved_config["zero_proxy_safety_policy"] = policy
    return replace(
        cfg,
        native_c1_dose_support=bound.volume if retain_volume else None,
        native_c1_support_binding=MappingProxyType(identity),
        zero_proxy_safety_policy=MappingProxyType(policy),
        stage2_config_provenance=MappingProxyType(resolved_config),
    )


def _bind_smooth_zero_extension_configuration(
    cfg: Stage2ModeConfiguration,
    *,
    project_root: Path,
    stage1_manifest_path: Path,
    selected_case_id: str,
    native_geometry: Any,
    fixed_geometry: Any,
    retain_runtime: bool,
) -> Stage2ModeConfiguration:
    if cfg.smooth_zero_extension_spec is None:
        return cfg
    raise Stage2RealError("Historical smooth zero extension is unavailable in the public release")


def _attach_run_local_smooth_extension(inputs: Any, runtime: Any) -> Any:
    """Attach auxiliary model state without revalidating all Stage-1 volumes.

    The artifact loader has already validated the immutable scientific fields.
    ``dataclasses.replace(inputs, ...)`` would invoke CaseInputs.__post_init__
    and rescan every native/fixed volume, causing a multi-GiB transient peak.
    Only this optional, never-serialized runtime field is assigned in place.
    """
    if runtime is None or getattr(inputs, "dose_extension_runtime", None) is not None:
        raise Stage2RealError("run-local smooth extension is absent or already bound")
    object.__setattr__(inputs, "dose_extension_runtime", runtime)
    return inputs


def _zero_proxy_provenance(cfg: Stage2ModeConfiguration) -> dict[str, Any]:
    if cfg.soft_dvh_config is None or cfg.soft_dvh_config.mode_schema_version != 2:
        return {}
    if not cfg.native_c1_support_binding:
        raise Stage2RealError(
            "schema-v2 provenance requires a verified native C1 support binding"
        )
    return {
        "native_c1_support_binding": _jsonable(cfg.native_c1_support_binding),
        "zero_proxy_safety_policy": _jsonable(cfg.zero_proxy_safety_policy),
    }


def _local_safe_update_provenance(
    opt: Stage2OptimizationConfig,
    fixed_c2_geometry: Any,
) -> dict[str, Any]:
    policy = opt.local_safe_update_policy
    if policy is None:
        return {}
    if not isinstance(policy, LocalSafeUpdatePolicy):
        raise Stage2RealError(
            "local_safe_update_policy must be LocalSafeUpdatePolicy"
        )
    if (
        opt.local_safe_update_config_path is None
        or opt.local_safe_update_config_sha256 is None
    ):
        raise Stage2RealError(
            "local_safe_update provenance requires its versioned config path/SHA-256"
        )
    try:
        levels = GeometryPyramid.from_geometry(
            fixed_c2_geometry, opt.level_factors
        ).levels
        serialized_levels = []
        for level in levels:
            max_spacing_mm = max(
                float(value) for value in level.geometry.spacing_xyz_mm
            )
            serialized_levels.append(
                {
                    "factor": level.factor,
                    "max_active_voxel_spacing_mm": max_spacing_mm,
                    "attempts": [
                        _jsonable(config)
                        for config in policy.configs_for_level(max_spacing_mm)
                    ],
                }
            )
    except (AttributeError, TypeError, ValueError) as exc:
        raise Stage2RealError(
            f"cannot derive local_safe_update level provenance: {exc}"
        ) from exc
    return {
        "local_safe_update": {
            **_jsonable(policy),
            "config_path": opt.local_safe_update_config_path,
            "config_sha256": opt.local_safe_update_config_sha256,
            "level_parameters": serialized_levels,
        }
    }


def _preflight_metadata(paths: Any, selected: SelectedCase, source: ResolvedCaseSource, metadata: Any, cfg: Stage2ModeConfiguration, opt: Stage2OptimizationConfig, resolution_reason: str | None = None) -> dict[str, Any]:
    artifact_sha256 = {}
    for name, ref in metadata.volumes.items():
        artifact_sha256[f"volumes.{name}"] = ref.sha256
    for dose_id, refs in metadata.doses.items():
        for field, ref in refs.items():
            artifact_sha256[f"doses.{dose_id}.{field}"] = ref.sha256
    for group, refs in metadata.masks.items():
        for organ, ref in refs.items():
            artifact_sha256[f"masks.{group}.{organ}"] = ref.sha256
    selection = _loaded_dose_selection(metadata, label="Stage-1 metadata")
    selected_refs = {
        key: value
        for key, value in artifact_sha256.items()
        if any(key.startswith(f"doses.{dose_id}.") for dose_id in selection.dose_ids)
    }
    selected_dose = _dose_selection_label(selection)
    return {
        "case_id": metadata.case_id, "subject_id": metadata.subject_id, "source_type": _original_source_type(selected, source), "original_source_type": _original_source_type(selected, source),
        "manifest_resolution_source": getattr(source, "manifest_resolution_source", "explicit"),
        "case_manifest": {"path": str(selected.manifest_path), "sha256": _sha256(selected.manifest_path)},
        "stage1_artifact_manifest": {"path": str(metadata.manifest_path), "sha256": _sha256(metadata.manifest_path)},
        "stage1_artifact_provenance": _jsonable(dict(metadata.manifest_provenance)), "artifact_sha256": artifact_sha256,
        "dose_selection": {"aggregation": selection.aggregation, "dose_ids": list(selection.dose_ids), "selected_artifacts": selected_refs},
        "selected_dose": selected_dose, "selected_dose_ids": list(selection.dose_ids),
        "available_dose_ids": sorted(metadata.doses), "available_canonical_organs": list(metadata.organ_names),
        "requested_active_softdvh_organs": sorted(cfg.organ_weights), "confidence_configuration": _config_dict(cfg.confidence_config),
        "confidence_config": _config_dict(cfg.confidence_config), "confidence_checksum": None, "confidence_fingerprints": {},
        "loss_weights": _config_dict(cfg.weights), "ct_loss_configuration": _config_dict(cfg.ct_config),
        "experiment_config": _config_dict(cfg.experiment),
        "stage2_config": dict(cfg.stage2_config_provenance),
        "stage2_defaults": {
            "path": cfg.stage2_config_provenance.get("path"),
            "sha256": cfg.stage2_config_provenance.get("sha256"),
        },
        "softdvh": _config_dict(cfg.soft_dvh_config), "active_organ_weights": dict(cfg.organ_weights),
        "softdvh_bins_gy": list(range(52)), "softdvh_temperature_per_gy": 2.0,
        "jacobian_configuration": _config_dict(JacobianLossConfig(.20, 1e-6)), "jacobian_config": _config_dict(JacobianLossConfig(.20, 1e-6)),
        "coverage_configuration": _config_dict(CoverageLossConfig(1e-6)),
        "pyramid": {"level_factors": list(opt.level_factors), "learning_rates": list(opt.learning_rates), "steps_per_level": list(opt.steps_per_level)},
        "scheduler": _scheduler_provenance(opt),
        "jacobian_safety_backtracking": _jacobian_safety_provenance(opt),
        "anatomy_fov": _anatomy_fov_provenance(opt),
        "boundary_anchor": dict(getattr(cfg, "boundary_anchor_provenance", {}) or {}),
        "image_boundary_constraint": dict(getattr(cfg, "image_boundary_constraint_provenance", {}) or {}),
        "optimizer": {"type": "Adam", "betas": list(opt.betas), "epsilon": opt.adam_epsilon, "weight_decay": opt.weight_decay},
        "optimizer_configuration": {"type": "Adam", "betas": list(opt.betas), "epsilon": opt.adam_epsilon, "weight_decay": opt.weight_decay},
        "svf_squaring_steps": opt.squaring_steps, "requested_device": opt.device, "effective_device": str(opt.device), "device": opt.device,
        "dtype": str(opt.dtype), "cuda_available": bool(torch.cuda.is_available()), "device_available": bool(opt.device == "cpu" or torch.cuda.is_available()),
        "cuda_device_name": (torch.cuda.get_device_name(0) if opt.device == "cuda" and torch.cuda.is_available() else None), "pytorch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "geometry": {"fixed_c2": _jsonable(metadata.fixed_c2), "native_c1": _jsonable(metadata.native_c1)},
        "roots": {"project_root": str(paths.project_root), "project_root_provenance": paths.project_root_source, "data_root": str(paths.data_root), "data_root_provenance": paths.data_root_source, "results_root": str(paths.results_root), "results_root_provenance": paths.results_root_source, "cache_root": str(paths.cache_root), "cache_root_provenance": paths.cache_root_source},
        "result_destination": str(paths.for_case(metadata.case_id).mode_root(cfg.mode)), "c2_dose_loaded": False,
        "dose_value_scan": "deferred", "read_only": True, "optimization_invoked": False, "git": _git_provenance(),
    } | _resolution_provenance(opt, metadata.fixed_c2, resolution_reason) | _zero_proxy_provenance(cfg) | _local_safe_update_provenance(opt, metadata.fixed_c2)


def _prepare_preflight(*, data_root: Path | None, results_root: Path | None, cache_root: Path | None, case_id: str | None, case_manifest: Path | None, artifact_manifest: Path | None, mode: str, organ_weights: Mapping[str, float] | None, stage2_config: str | Path | None = None, device: str, resolution_policy: str, resolution_reason: str | None, scheduler_mode: str = "fixed", scheduler_config_path: str | Path | None = None, jacobian_safety_config_path: str | Path | None = None, anatomy_fov_config_path: str | Path | None = None, fixed_rtstruct: Path | None = None) -> tuple[Any, Any, Any, Any, Stage2ModeConfiguration, Stage2OptimizationConfig]:
    paths = resolve_project_paths(data_root=data_root, results_root=results_root, cache_root=cache_root)
    _validate_stage2_paths(
        paths,
        case_manifest=case_manifest,
        artifact_manifest=artifact_manifest,
        stage2_config=stage2_config,
        scheduler_config_path=scheduler_config_path,
        jacobian_safety_config_path=jacobian_safety_config_path,
        anatomy_fov_config_path=anatomy_fov_config_path,
        fixed_rtstruct=fixed_rtstruct,
    )
    validate_data_root(paths)
    selected = select_case(data_root=paths.data_root, case_id=case_id, case_manifest=case_manifest)
    source = _source_for_case(selected, paths.data_root, paths.results_root, artifact_manifest)
    _verify_optional_fixed_rtstruct(source, fixed_rtstruct)
    cfg = build_mode_configuration(mode, organ_weights=organ_weights, stage2_config=stage2_config)
    opt = approved_optimization_config(
        resolution_policy=resolution_policy,
        resolution_reason=resolution_reason,
        device=device,
        scheduler_mode=scheduler_mode,
        scheduler_config_path=scheduler_config_path,
        jacobian_safety_config_path=jacobian_safety_config_path,
        anatomy_fov_config_path=anatomy_fov_config_path,
    )
    opt = bind_anatomy_fov_clinical_rois(opt, cfg.organ_weights)
    opt = bind_image_boundary_constraint_provenance(opt, cfg)
    opt = bind_local_safe_update_policy(opt, cfg)
    requested_selection = _configured_dose_selection(cfg)
    metadata = inspect_stage1_artifacts(source, requested_selection)
    _assert_dose_selection_matches(
        requested_selection,
        _loaded_dose_selection(metadata, label="Stage-1 metadata"),
        label="Stage-1 metadata",
    )
    cfg = _bind_native_c1_support_configuration(
        cfg,
        stage1_manifest_path=metadata.manifest_path,
        selected_case_id=selected.spec.case_id,
        manifest_case_id=metadata.case_id,
        selected_dose_ids=tuple(metadata.selected_dose_ids),
        native_c1_geometry=metadata.native_c1,
        retain_volume=False,
    )
    cfg = _bind_smooth_zero_extension_configuration(
        cfg,
        project_root=paths.project_root,
        stage1_manifest_path=metadata.manifest_path,
        selected_case_id=selected.spec.case_id,
        native_geometry=metadata.native_c1,
        fixed_geometry=metadata.fixed_c2,
        retain_runtime=False,
    )
    if cfg.mode in {"A2", "A3", EXPERIMENTAL_KEEP_DOSE_NOCT_MODE}:
        missing_m1 = [name for name, weight in cfg.organ_weights.items() if weight > 0 and name not in metadata.masks["M1"]]
        missing_m2 = [name for name, weight in cfg.organ_weights.items() if weight > 0 and name not in metadata.masks["M2"]]
        if missing_m1 or missing_m2:
            raise Stage2RealError(f"active SoftDVH organs must exist in both M1 and M2 (M1 missing={missing_m1}, M2 missing={missing_m2})")
    return paths, selected, source, metadata, cfg, opt

def _confidence_checksum(confidence: Any) -> str:
    h = hashlib.sha256()
    for name in ("C_safe", "W_CT", "W_keep"):
        value = confidence[name] if isinstance(confidence, Mapping) else getattr(confidence, name)
        h.update(name.encode())
        for plane in value.detach().cpu().numpy():
            h.update(plane.tobytes(order="C"))
    return h.hexdigest()


def _sha256_tensor_planes(value: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for plane in value.detach().cpu().numpy():
        digest.update(plane.tobytes(order="C"))
    return digest.hexdigest()


def _load_or_build_bounded_runtime_confidence(inputs: Any, cfg: Stage2ModeConfiguration, cache_root: Path) -> Any:
    """Reuse only fully hash-verified maps from the same frozen Stage-1/config."""
    if (
        str(inputs.case_id) != "patient014_c1_c2"
        or tuple(getattr(inputs.provenance, "selected_dose_ids", ())) != ("plan_1",)
        or getattr(inputs.provenance, "dose_aggregation", None) != "single"
    ):
        raise Stage2RealError(
            "P014 bounded confidence requires the frozen single C1 plan_1 selection"
        )
    manifest_path = Path(inputs.provenance.manifest_path)
    identity = {
        "case_id": str(inputs.case_id),
        "stage1_manifest_sha256": _sha256(manifest_path),
        "confidence_config_sha256": hashlib.sha256(
            json.dumps(_config_dict(cfg.confidence_config), sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
    parent = Path(cache_root) / "frozen_confidence_bounded_v1"
    parent.mkdir(parents=True, exist_ok=True)
    cache_dir = parent / f"{inputs.case_id}_{key[:20]}"
    if cache_dir.exists():
        return load_verified_runtime_confidence_cache(cache_dir, identity)
    confidence = build_disk_bounded_runtime_confidence(
        I_RS=inputs.I_RS, I2=inputs.I2,
        C_I_RS=inputs.C_I_RS, C_D_RS=inputs.C_D_RS,
        geometry=inputs.I2.geometry, config=cfg.confidence_config,
        cache_dir=cache_dir, chunk_depth=8, trim_working_set=True,
    )
    seal_runtime_confidence_cache(confidence, identity)
    trim_own_working_set()
    return confidence


def _compact_runtime_confidence(confidence: Any) -> Mapping[str, torch.Tensor]:
    """Keep only objective-declared frozen fields after provenance is persisted."""
    selected: dict[str, torch.Tensor] = {}
    for name in ("C_safe", "W_CT", "W_keep"):
        value = getattr(confidence, name)
        if not isinstance(value, torch.Tensor) or value.requires_grad or value.grad_fn is not None:
            raise Stage2RealError(f"runtime confidence field {name!r} is not a detached tensor")
        selected[name] = value
    return MappingProxyType(selected)


def _persist_experimental_confidence(
    output_dir: Path,
    confidence: Any,
    geometry: Any,
    cfg: Stage2ModeConfiguration,
) -> dict[str, Any]:
    """Persist the one-shot frozen confidence artifact for the opt-in mode."""
    if cfg.objective_variant != _EXPERIMENTAL_OBJECTIVE_VARIANT:
        raise Stage2RealError(
            "experimental confidence persistence requires the no-CT objective"
        )
    target = Path(output_dir) / "frozen_confidence"
    target.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Any] = {}
    for name in _EXPERIMENTAL_CONFIDENCE_MAPS:
        value = getattr(confidence, name)
        if not isinstance(value, torch.Tensor):
            raise Stage2RealError(f"frozen confidence field {name!r} is not a tensor")
        if value.requires_grad or value.grad_fn is not None:
            raise Stage2RealError(
                f"frozen confidence field {name!r} must be detached before persistence"
            )
        path = target / f"{name}.nrrd"
        write_nrrd_spatial_volume(
            SpatialVolume(value.detach().cpu().numpy(), geometry), path
        )
        artifacts[name] = {
            "path": path.relative_to(Path(output_dir)).as_posix(),
            "sha256": _sha256(path),
            "detached": True,
        }
    manifest = {
        "artifact_kind": "stage2_frozen_confidence",
        "objective_variant": cfg.objective_variant,
        "source": "stage1_ct_agreement",
        "computed_once": True,
        "frozen": True,
        "detached": True,
        "confidence_configuration": _config_dict(cfg.confidence_config),
        "confidence_checksum": _confidence_checksum(confidence),
        "geometry": _jsonable(geometry),
        "maps": artifacts,
    }
    manifest_path = target / "manifest.json"
    manifest["manifest_path"] = manifest_path.relative_to(Path(output_dir)).as_posix()
    manifest_path.write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return manifest


def _build_objective(
    inputs: Any,
    cfg: Stage2ModeConfiguration,
    *,
    after_native_scan: Callable[[], None] | None = None,
) -> Stage2Objective:
    geo = inputs.I2.geometry
    ct_loss = (
        None
        if cfg.objective_variant == _EXPERIMENTAL_OBJECTIVE_VARIANT
        else ConfidenceWeightedCTLoss(cfg.ct_config)
    )
    components: dict[str, Any] = {
        "ct_loss": ct_loss,
        "keep_loss": BaselineKeepLoss(BaselineKeepConfig(1e-6)),
        "smooth_loss": SVFSmoothnessLoss(geo),
        "jac_loss": JacobianLoss(JacobianLossConfig(.20, 1e-6)),
        "cov_loss": CoverageLoss(CoverageLossConfig(1e-6)),
    }
    if cfg.dose_enabled:
        loss_config = cfg.soft_dvh_config
        native_support = None
        if loss_config.mode_schema_version == 2:
            if cfg.native_c1_dose_support is None or not cfg.native_c1_support_binding:
                raise Stage2RealError(
                    "schema v2 requires a verified native C1 support binding before objective construction"
                )
            loss_config = _BoundSoftDVHConfig(
                dose_bins_gy=loss_config.dose_bins_gy,
                temperature_per_gy=loss_config.temperature_per_gy,
                organ_weights=loss_config.organ_weights,
                epsilon=loss_config.epsilon,
                mode_schema_version=loss_config.mode_schema_version,
                organ_modes=loss_config.organ_modes,
                native_c1_support_binding=cfg.native_c1_support_binding,
                zero_proxy_safety_policy=cfg.zero_proxy_safety_policy,
                smooth_zero_extension_binding=MappingProxyType(
                    dict(cfg.stage2_config_provenance.get(
                        "smooth_zero_extension_binding", {}
                    ))
                ),
            )
            native_support = cfg.native_c1_dose_support
        components["dose_loss"] = SoftDVHLoss(
            loss_config, native_c1_dose_support=native_support,
            smooth_zero_extension=cfg.smooth_zero_extension_runtime,
            after_native_scan=after_native_scan,
        )
    return Stage2Objective(cfg.weights, ct_loss=components["ct_loss"],
        dose_loss=components.get("dose_loss"), keep_loss=components["keep_loss"],
        smooth_loss=components["smooth_loss"], jac_loss=components["jac_loss"],
        cov_loss=components["cov_loss"])


def _prepare(*, data_root: Path | None, results_root: Path | None, cache_root: Path | None,
             case_id: str | None, case_manifest: Path | None, artifact_manifest: Path | None,
             mode: str, organ_weights: Mapping[str, float] | None, stage2_config: str | Path | None = None,
             fixed_rtstruct: Path | None = None,
             confidence_preparer: Callable[[Any, Stage2ModeConfiguration, Path], Any] | None = None
             ) -> tuple[Any, Any, Any, Any, Stage2ModeConfiguration, Any]:
    if confidence_preparer is not None and not callable(confidence_preparer):
        raise Stage2RealError("confidence_preparer must be callable when provided")
    paths = resolve_project_paths(data_root=data_root, results_root=results_root, cache_root=cache_root)
    _validate_stage2_paths(
        paths,
        case_manifest=case_manifest,
        artifact_manifest=artifact_manifest,
        stage2_config=stage2_config,
        scheduler_config_path=None,
        fixed_rtstruct=fixed_rtstruct,
    )
    validate_data_root(paths)
    selected = select_case(data_root=paths.data_root, case_id=case_id, case_manifest=case_manifest)
    source = _source_for_case(selected, paths.data_root, paths.results_root, artifact_manifest)
    _verify_optional_fixed_rtstruct(source, fixed_rtstruct)
    cfg = build_mode_configuration(mode, organ_weights=organ_weights, stage2_config=stage2_config)
    requested_selection = _configured_dose_selection(cfg)
    use_bounded_confidence = bool(
        cfg.local_safe_update_policy is not None
        and cfg.mode == "A2"
        and cfg.objective_variant is None
        and selected.spec.case_id == "patient014_c1_c2"
    )
    if use_bounded_confidence:
        raise Stage2RealError("Historical case-bound confidence preparation is unavailable in the public release")
    if confidence_preparer is not None:
        inputs = load_stage1_artifacts(
            source,
            requested_selection,
            after_validation=trim_own_working_set,
            after_field_validation=trim_own_working_set,
        )
    else:
        inputs = load_stage1_artifacts(source, requested_selection)
    _assert_dose_selection_matches(
        requested_selection,
        _loaded_dose_selection(inputs.provenance, label="loaded Stage-1 provenance"),
        label="loaded Stage-1 provenance",
    )
    manifest_path = getattr(inputs.provenance, "manifest_path", None) or source.manifest_path
    if confidence_preparer is not None:
        # Hash validation has touched every Stage-1 mmap page. Release its
        # inactive working set before binding the independent support/model
        # sidecars; no array contents or numerical computation are changed.
        trim_own_working_set()
    cfg = _bind_native_c1_support_configuration(
        cfg,
        stage1_manifest_path=manifest_path,
        selected_case_id=selected.spec.case_id,
        manifest_case_id=inputs.case_id,
        selected_dose_ids=tuple(inputs.provenance.selected_dose_ids),
        native_c1_geometry=inputs.D1.geometry,
        retain_volume=True,
    )
    if confidence_preparer is not None:
        trim_own_working_set()
    cfg = _bind_smooth_zero_extension_configuration(
        cfg,
        project_root=paths.project_root,
        stage1_manifest_path=manifest_path,
        selected_case_id=selected.spec.case_id,
        native_geometry=inputs.D1.geometry,
        fixed_geometry=inputs.I2.geometry,
        retain_runtime=True,
    )
    if cfg.smooth_zero_extension_runtime is not None:
        inputs = _attach_run_local_smooth_extension(
            inputs, cfg.smooth_zero_extension_runtime
        )
    if confidence_preparer is not None:
        trim_own_working_set()
    missing = set(cfg.organ_weights).difference(set(inputs.M1) | set(inputs.M2))
    if missing:
        raise Stage2RealError(f"organ weights reference unknown organs: {sorted(missing)}")
    if mode.upper() in {"A2", "A3", EXPERIMENTAL_KEEP_DOSE_NOCT_MODE}:
        absent_m1 = [name for name, weight in cfg.organ_weights.items() if weight > 0 and name not in inputs.M1]
        absent_m2 = [name for name, weight in cfg.organ_weights.items() if weight > 0 and name not in inputs.M2]
        if absent_m1 or absent_m2:
            raise Stage2RealError(f"active SoftDVH organs must exist in both M1 and M2 (M1 missing={absent_m1}, M2 missing={absent_m2})")
    if confidence_preparer is not None:
        confidence = confidence_preparer(inputs, cfg, paths.cache_root)
        if confidence is None:
            raise Stage2RealError("confidence_preparer returned no frozen confidence")
        trim_own_working_set()
    else:
        confidence = build_frozen_confidence(I_RS=inputs.I_RS, I2=inputs.I2,
            C_I_RS=inputs.C_I_RS, C_D_RS=inputs.C_D_RS, geometry=inputs.I2.geometry,
            config=cfg.confidence_config)
    if cfg.mode == "A3":
        confidence = replace(confidence, W_CT=confidence.C_safe.detach().clone(), W_keep=confidence.C_safe.detach().clone())
    return paths, selected, source, inputs, cfg, confidence


def _validate_device(device: str) -> None:
    requested = str(device).lower()
    if requested not in {"cpu", "cuda"}:
        raise Stage2RealError(f"unsupported device: {device}")
    if requested == "cuda" and not torch.cuda.is_available():
        raise Stage2RealError("requested CUDA device is unavailable; refusing CPU fallback")


def _validate_resolution_reason(
    opt: Stage2OptimizationConfig, resolution_reason: str | None
) -> None:
    if opt.level_factors[-1] != 1 and not str(resolution_reason or "").strip():
        raise Stage2RealError(
            "reduced production optimization requires an explicit resolution reason"
        )


def _resolve_resolution_reason(
    opt: Stage2OptimizationConfig, resolution_reason: str | None
) -> tuple[Stage2OptimizationConfig, str | None]:
    configured = str(opt.optimization_resolution_reason or "").strip()
    requested = str(resolution_reason or "").strip()
    if configured and requested and configured != requested:
        raise Stage2RealError(
            "optimization resolution reason conflicts with optimization_config"
        )
    effective = requested or configured or None
    if effective != opt.optimization_resolution_reason:
        opt = replace(opt, optimization_resolution_reason=effective)
    _validate_resolution_reason(opt, effective)
    return opt, effective


def preflight_stage2(*, data_root=None, results_root=None, cache_root=None, case_id=None,
                     case_manifest=None, stage1_manifest=None, mode="A1", organ_weights=None,
                     stage2_config=None, device="cpu",
                     resolution_policy="full", resolution_reason=None,
                     scheduler_mode="fixed", scheduler_config_path=None,
                     jacobian_safety_config_path=None,
                     anatomy_fov_config_path=None,
                     fixed_rtstruct=None) -> Stage2PreflightReport:
    _validate_device(device)
    paths, selected, source, metadata, cfg, opt = _prepare_preflight(data_root=data_root, results_root=results_root,
        cache_root=cache_root, case_id=case_id, case_manifest=case_manifest,
        artifact_manifest=stage1_manifest, mode=mode, organ_weights=organ_weights,
        stage2_config=stage2_config, device=device,
        resolution_policy=resolution_policy, resolution_reason=resolution_reason,
        scheduler_mode=scheduler_mode, scheduler_config_path=scheduler_config_path,
        jacobian_safety_config_path=jacobian_safety_config_path,
        anatomy_fov_config_path=anatomy_fov_config_path,
        fixed_rtstruct=fixed_rtstruct)
    _validate_anatomy_fov_case_scope(opt, selected.spec.case_id)
    opt, resolution_reason = _resolve_resolution_reason(opt, resolution_reason)
    report_metadata = _preflight_metadata(
        paths,
        selected,
        source,
        metadata,
        cfg,
        opt,
        resolution_reason,
    )
    fixed_identity = _verify_optional_fixed_rtstruct(source, fixed_rtstruct)
    if fixed_identity is not None:
        report_metadata["fixed_rtstruct_binding"] = _rtstruct_identity_dict(fixed_identity)
    readiness_failures: list[str] = []
    if fixed_identity is None:
        readiness_failures.append(
            "fixed_rtstruct is required and must be verified against Stage-1 provenance before execution"
        )
    report_metadata["readiness_failures"] = readiness_failures
    return Stage2PreflightReport(metadata.case_id, metadata.subject_id, selected.spec.source_type, cfg.mode,
        metadata.selected_dose_ids, str(selected.manifest_path), str(metadata.manifest_path), None, cfg.organ_weights,
        None, None, str(paths.results_root), False, not readiness_failures, MappingProxyType(report_metadata))

def run_real_stage2(*, data_root=None, results_root=None, cache_root=None, case_id=None,
                    case_manifest=None, stage1_manifest=None, mode="A1", organ_weights=None,
                    stage2_config=None, run_id=None, optimization_config=None, device="cpu",
                    resolution_policy="full", resolution_reason=None,
                    scheduler_mode="fixed", scheduler_config_path=None,
                    jacobian_safety_config_path=None,
                    anatomy_fov_config_path=None,
    restart_from=None, fixed_rtstruct=None, writer_runtime_root=None,
    writer_lease: WriterLease | None = None):
    if fixed_rtstruct is None:
        raise Stage2RealError(
            "fixed_rtstruct is required for every Stage-2 run and must match the Stage-1 provenance binding"
        )
    if writer_runtime_root is None:
        raise Stage2RealError(
            "writer_runtime_root is required for every Stage-2 run so the local runtime WriterLease covers all writes"
        )
    _validate_device(device)
    if optimization_config is not None and str(optimization_config.device) != str(device):
        raise Stage2RealError("optimization_config.device must match requested device; refusing silent fallback")
    initial_paths = resolve_project_paths(data_root=data_root, results_root=results_root, cache_root=cache_root)
    _validate_stage2_paths(
        initial_paths,
        case_manifest=case_manifest,
        artifact_manifest=stage1_manifest,
        stage2_config=stage2_config,
        scheduler_config_path=scheduler_config_path,
        jacobian_safety_config_path=jacobian_safety_config_path,
        anatomy_fov_config_path=anatomy_fov_config_path,
        fixed_rtstruct=fixed_rtstruct,
        restart_from=restart_from,
    )
    _validate_writer_runtime_root(initial_paths, Path(writer_runtime_root))
    opt = optimization_config or approved_optimization_config(
        resolution_policy=resolution_policy,
        resolution_reason=resolution_reason,
        device=device,
        scheduler_mode=scheduler_mode,
        scheduler_config_path=scheduler_config_path,
        jacobian_safety_config_path=jacobian_safety_config_path,
        anatomy_fov_config_path=anatomy_fov_config_path,
    )
    _validate_device(str(opt.device))
    opt, resolution_reason = _resolve_resolution_reason(opt, resolution_reason)
    paths, selected, source, inputs, cfg, confidence = _prepare(data_root=data_root, results_root=results_root,
        cache_root=cache_root, case_id=case_id, case_manifest=case_manifest,
        artifact_manifest=stage1_manifest, mode=mode, organ_weights=organ_weights,
        stage2_config=stage2_config, fixed_rtstruct=fixed_rtstruct)
    _validate_anatomy_fov_case_scope(opt, selected.spec.case_id)
    opt = bind_anatomy_fov_clinical_rois(opt, cfg.organ_weights)
    opt = bind_image_boundary_constraint_provenance(opt, cfg)
    opt = bind_local_safe_update_policy(opt, cfg)
    loaded_selection = _loaded_dose_selection(
        inputs.provenance, label="loaded Stage-1 provenance"
    )
    _assert_dose_selection_matches(
        _configured_dose_selection(cfg),
        loaded_selection,
        label="loaded Stage-1 provenance",
    )
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    writer_root = _validate_writer_runtime_root(paths, Path(writer_runtime_root))
    if writer_lease is not None:
        if Path(writer_lease.runtime_root).expanduser().absolute() != writer_root:
            raise Stage2RealError(
                "writer_lease.runtime_root must match writer_runtime_root"
            )
        if not writer_lease.is_held:
            raise Stage2RealError(
                "writer_lease must already be held when supplied to run_real_stage2"
            )
    _validate_stage2_paths(
        paths,
        case_manifest=case_manifest,
        artifact_manifest=stage1_manifest,
        stage2_config=stage2_config,
        scheduler_config_path=scheduler_config_path,
        jacobian_safety_config_path=jacobian_safety_config_path,
        anatomy_fov_config_path=anatomy_fov_config_path,
        fixed_rtstruct=fixed_rtstruct,
        restart_from=restart_from,
    )
    fixed_rtstruct_identity = _verify_optional_fixed_rtstruct(source, fixed_rtstruct)
    with ExitStack() as stack:
        if writer_lease is None:
            stack.enter_context(WriterLease(writer_root, job_id=run_id))
        out = paths.for_case(inputs.case_id).mode_run_root(cfg.mode, run_id)
        out.mkdir(parents=True, exist_ok=False)
        manifest = _provenance_metadata(
            paths,
            selected,
            source,
            inputs,
            cfg,
            confidence,
            opt,
            resolution_reason,
            fixed_rtstruct_identity,
        )
        manifest.update({"run_id": run_id, "mode": cfg.mode, "run_status": "starting",
                         "output_directory": str(out), "result_namespace": str(paths.for_case(inputs.case_id).mode_run_root(cfg.mode, run_id).relative_to(paths.results_root).as_posix())})
        if getattr(cfg, "objective_variant", None) is not None:
            manifest["frozen_confidence_artifacts"] = _persist_experimental_confidence(
                out, confidence, inputs.I2.geometry, cfg
            )
        (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        if opt.local_safe_update_policy is not None:
            full_confidence = confidence
            confidence = _compact_runtime_confidence(full_confidence)
            del full_confidence
        parameterization = DirectSVFParameterization(
            inputs.I2.geometry,
            dtype=opt.dtype,
            device=opt.device,
            boundary_anchor=getattr(cfg, "boundary_anchor", None),
            image_boundary_constraint=getattr(cfg, "image_boundary_constraint", None),
        )
        def parameterization_factory(geometry, initial_velocity):
            return DirectSVFParameterization(
                geometry,
                dtype=opt.dtype,
                device=opt.device,
                initial_velocity=initial_velocity,
                boundary_anchor=getattr(cfg, "boundary_anchor", None),
                image_boundary_constraint=getattr(cfg, "image_boundary_constraint", None),
            )
        try:
            result = run_stage2(inputs=inputs, frozen_confidence=confidence,
                parameterization=parameterization, objective=_build_objective(inputs, cfg),
                run_config=opt, output_dir=out, mode=cfg.mode, experiment=cfg.experiment,
                case_id=inputs.case_id, experiment_id=cfg.mode,
                dose_selection=_dose_selection_label(loaded_selection),
                restart_from=restart_from,
                parameterization_factory=parameterization_factory, run_id=run_id)
        except Exception as exc:
            manifest.update(run_status="failed", failure_reason=str(exc))
            (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
            raise
        manifest["run_status"] = getattr(result, "status", "completed")
        manifest["failure_reason"] = getattr(result, "failure_reason", None)
        result_provenance = getattr(result, "provenance", None)
        if result_provenance is not None:
            manifest["stage2_result_provenance"] = _jsonable(result_provenance)
        if getattr(result, "status", None) == "completed":
            try:
                organ_names = tuple(cfg.organ_weights) if cfg.organ_weights else None
                eval_defaults = load_evaluation_defaults()
                dvh_payload = write_dvh_comparison(
                    inputs,
                    result,
                    out,
                    organs=organ_names,
                    dose_bins_gy=bins_from_spec(eval_defaults["dose_bins_gy"]),
                )
                manifest["dvh_comparison"] = {
                    "status": "completed",
                    "output_directory": str((out / "evaluation" / "dvh").as_posix()),
                    "organs": list(dvh_payload.get("organs", [])),
                    "figures": list(dvh_payload.get("figures", [])),
                    "all_organs_figure": dvh_payload.get("all_organs_figure"),
                }
            except Exception as exc:
                manifest["dvh_comparison"] = {"status": "failed", "failure_reason": str(exc)}
        if isinstance(getattr(result, "provenance", None), dict):
            result.provenance["output_directory"] = str(out)
            result.provenance["run_id"] = run_id
            result.provenance["case_id"] = inputs.case_id
        (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        return result


def _fixed_cohort_kwargs(
    kwargs: dict[str, Any],
    *,
    resolution_reason: str | None,
    include_optimization_config: bool = False,
) -> dict[str, Any]:
    reason = _required_resolution_reason(resolution_reason)
    if str(kwargs.get("mode", "")).upper() == EXPERIMENTAL_KEEP_DOSE_NOCT_MODE:
        raise Stage2RealError(
            "fixed-cohort Stage-2 does not accept the unrun experimental objective"
        )
    if str(kwargs.get("scheduler_mode", "fixed")).strip().lower() != "fixed":
        raise Stage2RealError(
            "fixed-cohort Stage-2 requires the fixed scheduler for the 150/100 budget"
        )
    if kwargs.get("scheduler_config_path") is not None:
        raise Stage2RealError(
            "fixed-cohort Stage-2 does not accept an adaptive scheduler configuration"
        )
    requested_policy = kwargs.pop("resolution_policy", None)
    if requested_policy is not None and _normalize_resolution_policy(requested_policy) != "reduced":
        raise Stage2RealError(
            "fixed-cohort Stage-2 only permits the reduced resolution policy"
        )
    optimization_config = kwargs.get("optimization_config")
    if optimization_config is not None:
        _validate_fixed_cohort_optimization_config(optimization_config)
        if not include_optimization_config:
            raise Stage2RealError(
                "fixed-cohort preflight does not accept a custom optimization_config"
            )
        configured_reason = str(
            getattr(optimization_config, "optimization_resolution_reason", "") or ""
        ).strip()
        if configured_reason and configured_reason != reason:
            raise Stage2RealError(
                "optimization resolution reason conflicts with fixed-cohort resolution reason"
            )
    else:
        optimization_config = fixed_cohort_optimization_config(
            resolution_reason=reason,
            device=str(kwargs.get("device", "cpu")),
            scheduler_mode="fixed",
            scheduler_config_path=kwargs.get("scheduler_config_path"),
        )
    kwargs["jacobian_safety_config_path"] = _FIXED_COHORT_JACOBIAN_SAFETY_CONFIG
    kwargs["anatomy_fov_config_path"] = _FIXED_COHORT_ANATOMY_FOV_CONFIG
    if include_optimization_config:
        kwargs["optimization_config"] = optimization_config
    kwargs["resolution_policy"] = "reduced"
    kwargs["resolution_reason"] = reason
    return kwargs


def preflight_fixed_cohort_stage2(
    *, resolution_reason: str | None = None, **kwargs: Any
) -> Stage2PreflightReport:
    """Run the fixed-cohort preflight through an explicit reduced entrypoint."""
    return preflight_stage2(
        **_fixed_cohort_kwargs(dict(kwargs), resolution_reason=resolution_reason)
    )


def run_fixed_cohort_stage2(
    *, resolution_reason: str | None = None, **kwargs: Any
) -> Any:
    """Run fixed-cohort Stage-2 with the approved reduced budget only."""
    return run_real_stage2(
        **_fixed_cohort_kwargs(
            dict(kwargs),
            resolution_reason=resolution_reason,
            include_optimization_config=True,
        )
    )
