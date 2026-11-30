"""Fail-closed production boundary for the approved Learned-SVF POC."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping
import warnings

import torch

from src.config.learned_svf import (
    LearnedSVFCohortConfig,
    LearnedSVFTrainingConfig,
    default_learned_svf_cohort_path,
    default_learned_svf_config_path,
    load_learned_svf_cohort,
    load_learned_svf_config,
)
from src.config.identity import identities_match
from src.pipeline.stage2_real import (
    _build_objective,
    _prepare as _prepare_stage2,
    approved_optimization_config,
)
from src.stage1.geometry import SpatialGeometry
from src.stage2.jacobian import physical_pull_jacobian
from src.stage2.learned_svf.checkpoint import config_digest, load_training_checkpoint
from src.stage2.learned_svf.inference import run_learned_svf_inference
from src.stage2.learned_svf.model import CompactSVFUNet3D
from src.stage2.learned_svf.sample import build_learned_svf_sample
from src.stage2.learned_svf.trainer import (
    A2_TERM_NAMES,
    _configure_determinism,
    _effective_scientific_config,
    _level_scientific_args,
    _release_factor_state,
    learned_svf_training_step,
    reproducibility_provenance,
    train_learned_svf,
)
from src.stage2.pyramid import GeometryPyramid, resample_scalar
from src.stage2.result_artifacts import COORDINATE_CONVENTION
from src.stage2.svf import exp_svf
from src.stage2.transform import identity_pull_grid


APPROVED_MODE = "A2"
APPROVED_ORGANS = (
    "Carina", "Heart", "Lung_L", "Lung_R", "SpinalCanal", "esophagus",
)
APPROVED_FACTORS = (4, 2)
NORMALIZATION_CONTRACT = {
    "channels": ["I_RS", "I2"],
    "ct_clip_hu": [-1000.0, 2000.0],
    "network_range": [-1.0, 1.0],
    "scientific_ct": "raw_hu",
}


class LearnedSVFRealError(ValueError):
    """Raised when a production Learned-SVF run violates its locked contract."""


@dataclass(frozen=True)
class LearnedSVFCommandResult:
    status: str
    command: str
    output_dir: Path
    payload: Mapping[str, Any]

    def to_json(self) -> str:
        return json.dumps(
            {"status": self.status, "command": self.command,
             "output_dir": str(self.output_dir), **dict(self.payload)},
            indent=2,
            sort_keys=True,
            default=str,
        )


@dataclass(frozen=True)
class _PreparedRuntime:
    command: str
    paths: Any
    inputs: Any
    confidence: Any
    mode_config: Any
    run_config: Any
    training_config: LearnedSVFTrainingConfig
    cohort: LearnedSVFCohortConfig
    samples_by_factor: Mapping[int, Any]
    scientific_args_by_factor: Mapping[int, Mapping[str, Any]]
    scientific_config: Mapping[str, Any]
    output_dir: Path
    stage1_manifest: Path
    config_digests: Mapping[str, str]
    configuration_files: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    checkpoint_reference: Mapping[str, str] | None = None
    run_id: str | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(dict(payload), indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _require_free_namespace(output_dir: Path) -> None:
    if output_dir.exists():
        raise LearnedSVFRealError(
            f"result namespace already exists; refusing overwrite: {output_dir}"
        )


def _checkpoint_reference(path: str | Path) -> dict[str, str]:
    checkpoint = Path(path).resolve()
    if not checkpoint.is_file():
        raise LearnedSVFRealError(f"checkpoint does not exist: {checkpoint}")
    return {
        "path": str(checkpoint),
        "sha256": _sha256(checkpoint),
        "selection": "final_factor2",
    }


def _approved_case_identity(cohort: LearnedSVFCohortConfig) -> tuple[str, str]:
    return cohort.case_id, cohort.subject_id


def _durable_run_identity(
    runtime: _PreparedRuntime, *, command: str,
    checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    case_id = runtime.cohort.case_id
    subject_id = getattr(runtime.inputs, "subject_id", runtime.cohort.subject_id)
    if not isinstance(subject_id, str) or not subject_id:
        raise LearnedSVFRealError("loaded Stage-1 inputs must provide subject_id")
    checkpoint_reference = (
        _checkpoint_reference(checkpoint)
        if checkpoint is not None
        else runtime.checkpoint_reference
    )
    payload: dict[str, Any] = {
        "status": "completed",
        "command": command,
        "backend": "learned_svf",
        "mode": APPROVED_MODE,
        "case_id": case_id,
        "subject_id": subject_id,
        "run_id": runtime.run_id or runtime.output_dir.name,
        "output_directory": str(runtime.output_dir.resolve()),
        "stage1_artifact_manifest": {
            "path": str(runtime.stage1_manifest.resolve()),
            "sha256": runtime.config_digests.get("stage1_manifest"),
        },
        "configuration_files": {
            name: dict(reference)
            for name, reference in runtime.configuration_files.items()
        },
        "config_digests": dict(runtime.config_digests),
        "c2_dose_loaded": False,
        "reproducibility": reproducibility_provenance(
            runtime.training_config,
            runtime.samples_by_factor[4].network_input.device,
        ),
    }
    if checkpoint_reference is not None:
        payload["checkpoint"] = dict(checkpoint_reference)
    return payload


def _load_recorded_stage1(
    *, data_root, results_root, cache_root, case_id, case_manifest,
    stage1_manifest, mode, stage2_config,
):
    """Use only the validated Stage-1 artifact loader with Course-1 plan_1."""
    return _prepare_stage2(
        data_root=data_root,
        results_root=results_root,
        cache_root=cache_root,
        case_id=case_id,
        case_manifest=case_manifest,
        artifact_manifest=stage1_manifest,
        mode=mode,
        organ_weights=None,
        stage2_config=stage2_config,
    )


def _validate_approved_inputs(
    inputs: Any, cohort: LearnedSVFCohortConfig, mode: str
) -> None:
    case_id, subject_id = _approved_case_identity(cohort)
    if mode != APPROVED_MODE:
        raise LearnedSVFRealError("Learned-SVF POC mode must be exact A2")
    if not identities_match(getattr(inputs, "case_id", None), case_id):
        raise LearnedSVFRealError(
            f"Learned-SVF POC case does not match the approved cohort; expected {case_id}"
        )
    if not identities_match(getattr(inputs, "subject_id", None), subject_id):
        raise LearnedSVFRealError(
            f"Learned-SVF POC subject does not match the approved cohort; expected {subject_id}"
        )
    if getattr(inputs, "source_type", None) != "stage1_artifacts":
        raise LearnedSVFRealError("Learned-SVF requires a recorded Stage-1 artifact source")
    if (
        not identities_match(cohort.case_id, case_id)
        or not identities_match(cohort.subject_id, subject_id)
        or cohort.mode != APPROVED_MODE
        or cohort.moving_dose_id != "plan_1"
    ):
        raise LearnedSVFRealError("cohort identity is not the approved Learned-SVF POC")
    if tuple(cohort.organs) != APPROVED_ORGANS:
        raise LearnedSVFRealError("cohort must contain the approved six organs")
    m1 = getattr(inputs, "M1", {})
    m2 = getattr(inputs, "M2", {})
    if any(name not in m1 or name not in m2 for name in APPROVED_ORGANS):
        raise LearnedSVFRealError(
            "all approved six organs must exist in both M1 and M2"
        )


def _validate_scientific_configuration(mode_config: Any) -> None:
    weights = getattr(mode_config, "weights", None)
    actual = tuple(
        float(getattr(weights, name, float("nan")))
        for name in (
            "lambda_CT", "lambda_dose", "lambda_keep", "lambda_smooth",
            "lambda_jac", "lambda_cov",
        )
    )
    if actual != (1.0, 5.0, 0.02, 0.1, 1.0, 2.0):
        raise LearnedSVFRealError(
            "A2/D5 weights must activate exactly ct,dose,keep,smooth,jac,cov"
        )
    if tuple(getattr(mode_config, "organ_weights", {})) != APPROVED_ORGANS:
        raise LearnedSVFRealError("A2/D5 YAML must name the approved six organs")
    if any(float(value) != 1.0 for value in mode_config.organ_weights.values()):
        raise LearnedSVFRealError("A2/D5 organ weights must all equal one")


def _validate_device(command: str, device: str) -> torch.device:
    requested = str(device).lower()
    if requested not in {"cpu", "cuda"}:
        raise LearnedSVFRealError(f"unsupported device: {device}")
    if command in {"memory-probe", "train"} and requested != "cuda":
        raise LearnedSVFRealError(
            f"real Learned-SVF {command} requires CUDA; refusing CPU fallback"
        )
    if requested == "cuda" and not torch.cuda.is_available():
        raise LearnedSVFRealError("requested CUDA device is unavailable; refusing fallback")
    target = torch.device(requested)
    if target.type == "cuda":
        capability = torch.cuda.get_device_capability(target)
        properties = torch.cuda.get_device_properties(target)
        if len(capability) != 2 or properties.total_memory <= 0:
            raise LearnedSVFRealError("CUDA capability query returned invalid values")
    return target


def _ct_tensor(value: Any, device: torch.device) -> torch.Tensor:
    data = getattr(value, "data", value)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        tensor = torch.as_tensor(data).clone()
    if tensor.ndim != 3 or not torch.isfinite(tensor).all():
        raise LearnedSVFRealError("Stage-1 CT fields must be finite 3-D volumes")
    return tensor.to(device=device, dtype=torch.float32).unsqueeze(0)


def _build_samples_and_science(
    inputs: Any, confidence: Any, mode_config: Any,
    training_config: LearnedSVFTrainingConfig, run_config: Any,
    device: torch.device,
):
    native_geometry = getattr(getattr(inputs, "I2", None), "geometry", None)
    if not isinstance(native_geometry, SpatialGeometry):
        raise LearnedSVFRealError("Stage-1 I2 must provide a physical geometry")
    factors = tuple(level.factor for level in training_config.levels)
    if factors != APPROVED_FACTORS:
        raise LearnedSVFRealError("Learned-SVF factors must be exactly 4 then 2")
    pyramid = GeometryPyramid.from_geometry(native_geometry, factors=factors)
    source_i_rs = _ct_tensor(inputs.I_RS, device)
    source_i2 = _ct_tensor(inputs.I2, device)
    samples = {}
    scientific_args = {}
    for level in pyramid.levels:
        if any(length <= 0 for length in level.geometry.shape_zyx):
            raise LearnedSVFRealError(f"factor-{level.factor} geometry is empty")
        factor_inputs = SimpleNamespace(
            I_RS=resample_scalar(
                source_i_rs, native_geometry, level.geometry, mode="linear"
            ),
            I2=resample_scalar(
                source_i2, native_geometry, level.geometry, mode="linear"
            ),
        )
        sample = build_learned_svf_sample(factor_inputs, level.geometry)
        objective = _build_objective(inputs, mode_config)
        objective.bind_stage2_geometry(level.geometry)
        if tuple(objective._names) != A2_TERM_NAMES:
            raise LearnedSVFRealError(
                "scientific objective terms must be exactly ct,dose,keep,smooth,jac,cov"
            )
        samples[level.factor] = sample
        scientific_args[level.factor] = {
            "inputs": inputs,
            "frozen_confidence": confidence,
            "objective": objective,
            "geometry": level.geometry,
            "squaring_steps": int(run_config.squaring_steps),
            "chunk_depth": None,
        }
    return samples, scientific_args


def _model_factory(runtime: _PreparedRuntime):
    device = runtime.samples_by_factor[4].network_input.device

    def build():
        return CompactSVFUNet3D(
            widths=runtime.training_config.model.widths,
            input_channels=len(runtime.training_config.model.input_channels),
            activation_checkpointing=runtime.training_config.model.activation_checkpointing,
        ).to(device)

    return build


def _prepare_runtime(
    *, command: str, data_root=None, results_root=None, cache_root=None,
    case_id=None, case_manifest=None, stage1_manifest=None, mode="A2",
    stage2_config=None, learned_config=None, cohort_config=None,
    checkpoint=None, device="cuda", run_id=None,
) -> _PreparedRuntime:
    if command not in {"memory-probe", "train", "infer"}:
        raise LearnedSVFRealError(f"unsupported Learned-SVF command: {command}")
    if not isinstance(run_id, str) or not run_id:
        raise LearnedSVFRealError("run_id is required")
    target_device = _validate_device(command, device)
    loaded = _load_recorded_stage1(
        data_root=data_root, results_root=results_root, cache_root=cache_root,
        case_id=case_id, case_manifest=case_manifest,
        stage1_manifest=stage1_manifest, mode=mode, stage2_config=stage2_config,
    )
    paths, _selected, source, inputs, mode_config, confidence = loaded
    project_root = Path(paths.project_root)
    expected_stage2 = (project_root / "configs/stage2/experiments/A2_dosew5.yaml").resolve()
    supplied_stage2 = Path(stage2_config).resolve() if Path(stage2_config).is_absolute() else (project_root / stage2_config).resolve()
    if supplied_stage2 != expected_stage2:
        raise LearnedSVFRealError("stage2_config must be the version-controlled A2_dosew5.yaml")
    expected_learned = default_learned_svf_config_path(project_root=project_root)
    supplied_learned = Path(learned_config).resolve() if Path(learned_config).is_absolute() else (project_root / learned_config).resolve()
    if supplied_learned != expected_learned:
        raise LearnedSVFRealError("learned_config must be the approved Learned-SVF POC YAML")
    cohort_path = cohort_config or default_learned_svf_cohort_path(
        project_root=project_root
    )
    supplied_cohort = Path(cohort_path)
    if not supplied_cohort.is_absolute():
        supplied_cohort = project_root / supplied_cohort
    supplied_cohort = supplied_cohort.resolve()
    training_config = load_learned_svf_config(supplied_learned, project_root=project_root)
    cohort = load_learned_svf_cohort(supplied_cohort, project_root=project_root)
    _validate_approved_inputs(inputs, cohort, mode)
    _validate_scientific_configuration(mode_config)
    selected_ids = tuple(getattr(getattr(inputs, "provenance", None), "selected_dose_ids", ()))
    if selected_ids != ("plan_1",):
        raise LearnedSVFRealError("Learned-SVF must load only Course-1 dose plan_1")
    run_config = approved_optimization_config(
        resolution_policy="reduced", device=str(target_device)
    )
    samples, scientific_args = _build_samples_and_science(
        inputs, confidence, mode_config, training_config, run_config, target_device
    )
    declared_science = dict(mode_config.stage2_config_provenance)
    effective_science = _effective_scientific_config(
        declared_science, APPROVED_FACTORS, scientific_args
    )
    output_dir = paths.for_case(cohort.case_id).backend_mode_run_root(
        "learned_svf", APPROVED_MODE, run_id
    )
    _require_free_namespace(output_dir)
    manifest_path = Path(getattr(source, "manifest_path", stage1_manifest)).resolve()
    digests = {
        "model": config_digest(training_config.model),
        "training": config_digest(training_config),
        "scientific": config_digest(effective_science),
        "stage1_manifest": _sha256(manifest_path),
        "stage2_yaml": _sha256(supplied_stage2),
        "learned_yaml": _sha256(supplied_learned),
        "cohort_yaml": _sha256(supplied_cohort),
    }
    configuration_files = {
        "stage2": {"path": str(supplied_stage2), "sha256": digests["stage2_yaml"]},
        "learned_svf": {
            "path": str(supplied_learned), "sha256": digests["learned_yaml"]
        },
        "cohort": {"path": str(supplied_cohort), "sha256": digests["cohort_yaml"]},
    }
    checkpoint_path = Path(checkpoint) if checkpoint is not None else None
    checkpoint_reference = None
    if command == "infer":
        if checkpoint_path is None or checkpoint_path.name != "final_factor2.pt":
            raise LearnedSVFRealError("inference requires canonical final_factor2.pt")
        checkpoint_reference = _checkpoint_reference(checkpoint_path)
    runtime = _PreparedRuntime(
        command=command, paths=paths, inputs=inputs, confidence=confidence,
        mode_config=mode_config, run_config=run_config,
        training_config=training_config, cohort=cohort,
        samples_by_factor=samples, scientific_args_by_factor=scientific_args,
        scientific_config=effective_science, output_dir=output_dir,
        stage1_manifest=manifest_path, config_digests=digests,
        configuration_files=configuration_files,
        checkpoint_reference=checkpoint_reference,
        run_id=run_id,
    )
    if command == "infer":
        model = _model_factory(runtime)()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=training_config.levels[0].learning_rate,
            weight_decay=training_config.weight_decay,
        )
        load_training_checkpoint(
            checkpoint_path, model=model, optimizer=optimizer,
            model_config=training_config.model, training_config=training_config,
            scientific_config=effective_science,
            normalization_contract=NORMALIZATION_CONTRACT,
            coordinate_convention=COORDINATE_CONVENTION,
            training_case_ids=(cohort.case_id,), restore_rng=False,
            map_location=target_device,
        )
    return runtime


def preflight_learned_svf(**kwargs) -> LearnedSVFCommandResult:
    runtime = _prepare_runtime(**kwargs)
    return LearnedSVFCommandResult(
        "ready", runtime.command, runtime.output_dir,
        {
            "case_id": runtime.cohort.case_id,
            "subject_id": getattr(runtime.inputs, "subject_id", runtime.cohort.subject_id),
            "mode": APPROVED_MODE,
            "factors": list(APPROVED_FACTORS),
            "organs": list(APPROVED_ORGANS),
            "stage1_manifest": str(runtime.stage1_manifest),
            "stage1_artifact_manifest": {
                "path": str(runtime.stage1_manifest.resolve()),
                "sha256": runtime.config_digests.get("stage1_manifest"),
            },
            "config_digests": dict(runtime.config_digests),
            "reproducibility": reproducibility_provenance(
                runtime.training_config,
                runtime.samples_by_factor[4].network_input.device,
            ),
            "configuration_files": {
                name: dict(reference)
                for name, reference in runtime.configuration_files.items()
            },
            "checkpoint": (
                dict(runtime.checkpoint_reference)
                if runtime.checkpoint_reference is not None else None
            ),
            "c2_dose_loaded": False,
        },
    )


def _validate_probe_step(step: Any, *, factor: int) -> None:
    objective = step.objective
    if tuple(objective.raw_terms) != A2_TERM_NAMES:
        raise LearnedSVFRealError("probe objective terms are not exact A2")
    values = [
        float(objective.total_loss), float(step.gradient_norm),
        float(step.max_velocity_norm), float(step.elapsed_seconds),
    ]
    if not all(math.isfinite(value) for value in values):
        raise LearnedSVFRealError("memory probe produced nonfinite diagnostics")
    if factor == 4 and (
        not step.head_was_zero or not step.head_gradient_nonzero
        or step.non_head_gradient_nonzero
    ):
        raise LearnedSVFRealError(
            "factor-4 zero-head pass must update only the output head"
        )
    if factor == 2 and not step.non_head_gradient_nonzero:
        raise LearnedSVFRealError(
            "factor-2 probe requires a finite earlier-layer gradient after the zero-head pass"
        )


def _validate_model_transform(
    *, model: torch.nn.Module, sample: Any, geometry: SpatialGeometry,
    squaring_steps: int, use_network_amp: bool,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        with torch.autocast(device_type="cuda", enabled=use_network_amp):
            velocity = model(sample.network_input).float()
        if not torch.isfinite(velocity).all():
            raise LearnedSVFRealError("memory probe produced nonfinite velocity")
        with torch.autocast(device_type=velocity.device.type, enabled=False):
            phi, validity = exp_svf(velocity, geometry, squaring_steps=squaring_steps)
            determinant, jacobian_validity = physical_pull_jacobian(
                phi, geometry, validity=validity
            )
        if (
            not jacobian_validity.any()
            or not torch.isfinite(determinant[jacobian_validity]).all()
            or (determinant[jacobian_validity] <= 0).any()
        ):
            raise LearnedSVFRealError("memory probe transform-safety validation failed")
        identity = identity_pull_grid(
            geometry,
            batch_size=phi.shape[0],
            dtype=phi.dtype,
            device=phi.device,
        )
        displacement = phi - identity
        displacement_validity = validity & torch.isfinite(displacement).all(dim=-1)
        if not displacement_validity.any():
            raise LearnedSVFRealError(
                "memory probe transform has no finite valid displacement support"
            )
        displacement_norm = torch.linalg.vector_norm(displacement, dim=-1)
        valid_displacement = displacement_norm[displacement_validity]
        valid_jacobian = determinant[jacobian_validity]
        diagnostics = {
            "valid_fraction": float(validity.float().mean().cpu()),
            "max_displacement_mm": float(valid_displacement.max().cpu()),
            "mean_displacement_mm": float(valid_displacement.mean().cpu()),
            "jacobian_valid_fraction": float(jacobian_validity.float().mean().cpu()),
            "jacobian_determinant_min": float(valid_jacobian.min().cpu()),
        }
        if not all(math.isfinite(value) for value in diagnostics.values()):
            raise LearnedSVFRealError(
                "memory probe transform diagnostics are nonfinite"
            )
    model.train()
    return diagnostics


def _common_kwargs(kwargs: Mapping[str, Any], command: str) -> dict[str, Any]:
    value = dict(kwargs)
    value["command"] = command
    return value


def run_learned_svf_memory_probe(**kwargs) -> LearnedSVFCommandResult:
    runtime = _prepare_runtime(**_common_kwargs(kwargs, "memory-probe"))
    runtime.output_dir.mkdir(parents=True, exist_ok=False)
    _configure_determinism(runtime.training_config.seed, seed_rng=True)
    model = _model_factory(runtime)()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=runtime.training_config.levels[0].learning_rate,
        weight_decay=runtime.training_config.weight_decay,
    )
    records = []
    for level in runtime.training_config.levels:
        sample = runtime.samples_by_factor[level.factor]
        for group in optimizer.param_groups:
            group["lr"] = level.learning_rate
        if sample.network_input.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(sample.network_input.device)
        use_amp = bool(
            runtime.training_config.network_amp
            and sample.network_input.device.type == "cuda"
        )
        level_args = _level_scientific_args(
            runtime.scientific_args_by_factor[level.factor], sample
        )
        step = learned_svf_training_step(
            model=model,
            sample=sample,
            optimizer=optimizer,
            scientific_args=level_args,
            use_network_amp=use_amp,
        )
        _validate_probe_step(step, factor=level.factor)
        transform_diagnostics = _validate_model_transform(
            model=model, sample=sample,
            geometry=runtime.scientific_args_by_factor[level.factor]["geometry"],
            squaring_steps=runtime.run_config.squaring_steps,
            use_network_amp=use_amp,
        )
        record = {
            **_durable_run_identity(runtime, command="memory-probe"),
            "status": "completed", "factor": level.factor,
            "learning_rate": level.learning_rate,
            "total_loss": float(step.objective.total_loss),
            "gradient_norm": step.gradient_norm,
            "max_velocity_norm": step.max_velocity_norm,
            "cuda_peak_allocated_bytes": step.cuda_peak_allocated_bytes,
            "cuda_peak_reserved_bytes": step.cuda_peak_reserved_bytes,
            "active_terms": list(A2_TERM_NAMES),
            "network_amp": use_amp,
            "scientific_core_dtype": "float32",
            "transform_diagnostics": dict(transform_diagnostics or {}),
        }
        _atomic_json(
            runtime.output_dir / f"memory_probe_factor{level.factor}.json", record
        )
        records.append(record)
        _release_factor_state(optimizer=optimizer, scientific_args=level_args)
        # The completed level's local references must not survive into the
        # next factor; allocator trimming alone would not release these.
        del step, transform_diagnostics, level_args, sample
    summary = {
        **_durable_run_identity(runtime, command="memory-probe"),
        "levels": records,
    }
    _atomic_json(runtime.output_dir / "run_manifest.json", summary)
    return LearnedSVFCommandResult("completed", "memory-probe", runtime.output_dir, summary)


def run_real_learned_svf_training(**kwargs):
    runtime = _prepare_runtime(**_common_kwargs(kwargs, "train"))
    result = train_learned_svf(
        model_factory=_model_factory(runtime),
        samples_by_factor=runtime.samples_by_factor,
        scientific_args_by_factor=runtime.scientific_args_by_factor,
        training_config=runtime.training_config,
        scientific_config=runtime.scientific_config["declared"],
        normalization_contract=NORMALIZATION_CONTRACT,
        coordinate_convention=COORDINATE_CONVENTION,
        training_case_ids=(runtime.cohort.case_id,),
        output_dir=runtime.output_dir,
    )
    final_checkpoint = Path(result.final_checkpoint_path)
    if final_checkpoint.name != "final_factor2.pt" or not final_checkpoint.is_file():
        raise LearnedSVFRealError("training did not publish predetermined final_factor2.pt")
    _atomic_json(
        runtime.output_dir / "run_manifest.json",
        {
            **_durable_run_identity(
                runtime, command="train", checkpoint=final_checkpoint
            ),
            "training_case_ids": [runtime.cohort.case_id],
            "checkpoint": {
                "path": str(final_checkpoint.resolve()),
                "sha256": _sha256(final_checkpoint),
                "selection": "final_factor2",
            },
            "trainer_config_digests": dict(result.config_digests),
        },
    )
    return result


def run_real_learned_svf_inference(*, checkpoint, **kwargs):
    runtime = _prepare_runtime(
        **_common_kwargs({**kwargs, "checkpoint": checkpoint}, "infer")
    )
    # Inference has no scientific backward pass, but it still needs the same
    # deterministic controls and seed provenance as training/probing.
    _configure_determinism(runtime.training_config.seed, seed_rng=True)
    result = run_learned_svf_inference(
        model_factory=_model_factory(runtime),
        checkpoint_path=Path(checkpoint),
        inputs=runtime.inputs,
        frozen_confidence=runtime.confidence,
        training_config=runtime.training_config,
        scientific_config=runtime.scientific_config,
        normalization_contract=NORMALIZATION_CONTRACT,
        coordinate_convention=COORDINATE_CONVENTION,
        training_case_ids=(runtime.cohort.case_id,),
        run_config=runtime.run_config,
        output_dir=runtime.output_dir,
        provenance={
            "backend": "learned_svf", "mode": APPROVED_MODE,
            "case_id": runtime.cohort.case_id,
            "subject_id": getattr(runtime.inputs, "subject_id", runtime.cohort.subject_id),
            "run_id": kwargs["run_id"], "experiment_id": APPROVED_MODE,
            "stage1_manifest": str(runtime.stage1_manifest),
            "config_digests": dict(runtime.config_digests),
            "reproducibility": reproducibility_provenance(
                runtime.training_config,
                runtime.samples_by_factor[4].network_input.device,
            ),
        },
    )
    if getattr(result, "status", None) != "completed":
        raise LearnedSVFRealError(
            f"Learned-SVF inference failed transform/field safety: {result.failure_reason}"
        )
    _atomic_json(
        runtime.output_dir / "run_manifest.json",
        _durable_run_identity(
            runtime, command="infer", checkpoint=Path(checkpoint)
        ),
    )
    return result


__all__ = [
    "LearnedSVFCommandResult", "LearnedSVFRealError",
    "preflight_learned_svf", "run_learned_svf_memory_probe",
    "run_real_learned_svf_training", "run_real_learned_svf_inference",
]
