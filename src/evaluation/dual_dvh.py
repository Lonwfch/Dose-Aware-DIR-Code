"""Opt-in support-conditioned SpinalCanal DVH evaluation.

Products from this module are separate from the canonical unfiltered
``evaluation/dvh/dvh_curves.json`` and never modify a completed run.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.evaluation.dvh_comparison import warp_stage2_scalar_field
from src.evaluation.organ_volume import mask_volume_cc, stage2_warped_mask, voxel_volume_cc
from src.losses.dose.soft_dvh import COVERAGE_ROUNDOFF_TOLERANCE
from src.stage1.geometry import SpatialGeometry

__all__ = [
    "compute_support_conditioned_dual_dvh",
    "evaluate_run_directory",
    "evaluate_support_conditioned_dual_dvh",
    "weighted_dose_at_volume_cc",
]

EVALUATION_LABEL = "support_conditioned"
DEFAULT_DOSE_BINS_GY = tuple(float(value) for value in range(52))
DEFAULT_DXCC_TARGETS = (0.1, 0.5, 1.0, 2.0)
_STATES = ("C1_native", "Stage1_on_C2", "Stage2_on_C2")
_PAIRS = (("Stage1_on_C2", "C1_native"), ("Stage2_on_C2", "C1_native"), ("Stage2_on_C2", "Stage1_on_C2"))


def _field(value: Any, label: str) -> tuple[np.ndarray, SpatialGeometry]:
    if value is None:
        raise ValueError(f"{label} is unavailable")
    data = getattr(value, "data", value)
    if torch.is_tensor(data):
        data = data.detach().cpu().numpy()
    array = np.asarray(data, dtype=np.float64)
    geometry = getattr(value, "geometry", None)
    if array.ndim != 3 or not np.isfinite(array).all():
        raise ValueError(f"{label} must be a finite three-dimensional volume")
    if not isinstance(geometry, SpatialGeometry) or tuple(array.shape) != geometry.shape_zyx:
        raise ValueError(f"{label} must provide a matching SpatialGeometry")
    return array, geometry


def _same_geometry(a: SpatialGeometry, b: SpatialGeometry) -> bool:
    return (
        a.shape_zyx == b.shape_zyx
        and np.array_equal(a.spacing_xyz_mm, b.spacing_xyz_mm)
        and np.array_equal(a.origin_xyz_mm, b.origin_xyz_mm)
        and np.array_equal(a.direction_xyz, b.direction_xyz)
    )


def _require_geometry(got: SpatialGeometry, expected: SpatialGeometry, label: str) -> None:
    if not _same_geometry(got, expected):
        raise ValueError(f"{label} geometry differs from its reference dose geometry")


def _mask(mapping: Any, label: str) -> Any:
    if mapping is None or "SpinalCanal" not in mapping:
        raise ValueError(f"{label} is missing SpinalCanal")
    return mapping["SpinalCanal"]


def _bins(values: Sequence[float] | None) -> np.ndarray:
    result = np.asarray(DEFAULT_DOSE_BINS_GY if values is None else values, dtype=np.float64)
    if result.ndim != 1 or result.size == 0 or not np.isfinite(result).all():
        raise ValueError("dose_bins_gy must be finite and non-empty")
    if result.size > 1 and np.any(np.diff(result) <= 0):
        raise ValueError("dose_bins_gy must be strictly increasing")
    return result


def _targets(values: Sequence[float]) -> tuple[float, ...]:
    result = tuple(float(v) for v in values)
    if not result or any(not np.isfinite(v) or v <= 0 for v in result) or len(set(result)) != len(result):
        raise ValueError("Dxcc targets must be distinct finite positive cc values")
    return result


def weighted_dose_at_volume_cc(
    dose_gy: np.ndarray,
    weights: np.ndarray,
    voxel_volume_cc: float,
    requested_volumes_cc: Sequence[float] = DEFAULT_DXCC_TARGETS,
) -> dict[str, dict[str, Any]]:
    """Hard descending-dose weighted Dxcc; insufficient support is null, never extrapolated."""
    dose = np.asarray(dose_gy, dtype=np.float64).reshape(-1)
    weight = np.asarray(weights, dtype=np.float64).reshape(-1)
    voxel_cc = float(voxel_volume_cc)
    if dose.shape != weight.shape:
        raise ValueError("dose and weights must have equal sample counts")
    if not np.isfinite(dose).all() or not np.isfinite(weight).all() or np.any(weight < 0):
        raise ValueError("dose must be finite and weights finite/nonnegative")
    if not np.isfinite(voxel_cc) or voxel_cc <= 0:
        raise ValueError("voxel_volume_cc must be finite and positive")
    targets = _targets(requested_volumes_cc)
    masses = weight * voxel_cc
    total = float(np.sum(masses, dtype=np.float64))
    valid_indices = np.flatnonzero(masses > 0)
    output: dict[str, dict[str, Any]] = {}
    for target in targets:
        key = f"{target:.1f}"
        status = "valid" if total >= target else ("empty_support" if total == 0 else "insufficient_supported_volume")
        if status != "valid":
            output[key] = {"requested_cc": target, "supported_volume_cc": total, "valid": False, "status": status, "dose_gy": None}
            continue
        order = valid_indices[np.argsort(-dose[valid_indices], kind="stable")]
        index = int(np.searchsorted(np.cumsum(masses[order]), target, side="left"))
        # np.sum and cumulative summation can differ by a few ulps at the exact
        # total-volume boundary. The validity check above remains fail-closed;
        # only this valid exact-total case maps to the final supported sample.
        index = min(index, order.size - 1)
        output[key] = {"requested_cc": target, "supported_volume_cc": total, "valid": True, "status": "valid", "dose_gy": float(dose[order[index]])}
    return output


def _curve(dose: np.ndarray, weight: np.ndarray, bins: np.ndarray, voxel_cc: float) -> list[float]:
    d, w = dose.reshape(-1), weight.reshape(-1)
    return [float(np.sum(w * (d >= value), dtype=np.float64) * voxel_cc) for value in bins]


def _relative_curve(curve: Sequence[float], denominator_cc: float) -> list[float | None]:
    if denominator_cc <= 0:
        return [None] * len(curve)
    return [float(100.0 * value / denominator_cc) for value in curve]


def _distance(a: Sequence[float | None], b: Sequence[float | None], unit: str) -> dict[str, Any]:
    if len(a) != len(b):
        raise ValueError("DVH curves must use the same dose bins")
    if any(value is None for value in (*a, *b)):
        return {
            "status": "unavailable_empty_support",
            "mae": {"value": None, "unit": unit},
            "rmse": {"value": None, "unit": unit},
        }
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return {"status": "valid",
            "mae": {"value": float(np.mean(np.abs(diff))), "unit": unit},
            "rmse": {"value": float(np.sqrt(np.mean(diff * diff))), "unit": unit}}


def _dmean(dose: np.ndarray, weight: np.ndarray) -> tuple[float | None, str]:
    total = float(np.sum(weight, dtype=np.float64))
    if total <= 0:
        return None, "empty_support"
    return float(np.sum(dose * weight, dtype=np.float64) / total), "valid"


def compute_support_conditioned_dual_dvh(
    inputs: Any,
    result: Any,
    *,
    dose_bins_gy: Sequence[float] | None = None,
    dxcc_targets_cc: Sequence[float] = DEFAULT_DXCC_TARGETS,
) -> dict[str, Any]:
    """Compute support-conditioned SpinalCanal curves in cc and relative percent."""
    if getattr(result, "status", None) != "completed":
        raise ValueError(f"status={getattr(result, 'status', None)}; expected completed")
    d1, g1 = _field(getattr(inputs, "D1", None), "D1")
    drs, g2 = _field(getattr(inputs, "D_RS", None), "D_RS")
    m1, gm1 = _field(_mask(getattr(inputs, "M1", None), "M1"), "M1.SpinalCanal")
    m2, gm2 = _field(_mask(getattr(inputs, "M2", None), "M2"), "M2.SpinalCanal")
    mrs, gmrs = _field(_mask(getattr(inputs, "M_RS", None), "M_RS"), "M_RS.SpinalCanal")
    support, gs = _field(getattr(inputs, "C_D_RS", None), "C_D_RS")
    _require_geometry(gm1, g1, "M1.SpinalCanal")
    for label, geometry in (("M2.SpinalCanal", gm2), ("M_RS.SpinalCanal", gmrs), ("C_D_RS", gs)):
        _require_geometry(geometry, g2, label)
    for label, value in (("M1", m1), ("M2", m2), ("M_RS", mrs)):
        if np.any(value < 0) or np.any(value > 1):
            raise ValueError(f"{label} SpinalCanal mask must be in [0, 1]")
    if np.any(support < 0) or np.any(support > 1.0 + COVERAGE_ROUNDOFF_TOLERANCE):
        raise ValueError("C_D_RS must be in [0, 1] with interpolation roundoff tolerance")
    phi_value = getattr(result, "final_delta_phi", None)
    if phi_value is None:
        raise ValueError("final residual transform unavailable")
    phi = torch.as_tensor(phi_value)
    if phi.ndim != 5 or phi.shape[-1] != 3 or tuple(phi.shape[1:4]) != g2.shape_zyx or phi.shape[0] != 1:
        raise ValueError("final residual transform must be a single-case field on the C2 dose geometry")
    validity_value = getattr(result, "final_transform_validity", None)
    if validity_value is None:
        raise ValueError("final_transform_validity is required for support-conditioned Stage-2 DVH")
    validity = torch.as_tensor(validity_value)
    if tuple(validity.shape) != (1, *g2.shape_zyx) or validity.dtype != torch.bool:
        raise ValueError("final_transform_validity must be boolean and match the exact fixed C2 grid")
    warped_dose = warp_stage2_scalar_field(torch.tensor(drs, dtype=phi.dtype, device=phi.device), g2, phi, validity).numpy()
    warped_support = warp_stage2_scalar_field(torch.tensor(support, dtype=phi.dtype, device=phi.device), g2, phi, validity).numpy()
    warped_mask = stage2_warped_mask(np.array(mrs, copy=True), g2, phi, validity)
    if (not np.isfinite(warped_support).all() or np.any(warped_support < 0)
            or np.any(warped_support > 1.0 + COVERAGE_ROUNDOFF_TOLERANCE)):
        raise ValueError("warped C_D_RS support must be finite and in [0, 1] with interpolation roundoff tolerance")

    dose_bins = _bins(dose_bins_gy)
    dxcc = _targets(dxcc_targets_cc)
    v1, v2 = voxel_volume_cc(g1), voxel_volume_cc(g2)
    doses = {"C1_native": d1, "Stage1_on_C2": drs, "Stage2_on_C2": warped_dose}
    weights = {"C1_native": m1, "Stage1_on_C2": m2 * support, "Stage2_on_C2": m2 * warped_support}
    voxel_cc = {"C1_native": v1, "Stage1_on_C2": v2, "Stage2_on_C2": v2}
    supported_cc = {state: float(np.sum(weights[state], dtype=np.float64) * voxel_cc[state]) for state in _STATES}
    absolute = {state: _curve(doses[state], weights[state], dose_bins, voxel_cc[state]) for state in _STATES}
    relative = {state: _relative_curve(absolute[state], supported_cc[state]) for state in _STATES}
    common_c1_reference = {
        state: _relative_curve(absolute[state], supported_cc["C1_native"])
        for state in _STATES
    }
    metrics = {}
    for prediction, reference in _PAIRS:
        metrics[f"{prediction}_vs_{reference}"] = {
            "absolute_cc": _distance(absolute[prediction], absolute[reference], "cc"),
            "relative_pct": _distance(relative[prediction], relative[reference], "percentage_points"),
            "common_c1_reference_pct": _distance(
                common_c1_reference[prediction], common_c1_reference[reference], "percentage_points"
            ),
        }
    anatomy = {
        "C1_native_M1": mask_volume_cc(m1, g1)["volume_cc"],
        "C2_fixed_M2": mask_volume_cc(m2, g2)["volume_cc"],
        "Stage1_M_RS_on_C2": mask_volume_cc(mrs, g2)["volume_cc"],
        "Stage2_warped_M_RS_on_C2": mask_volume_cc(warped_mask, g2)["volume_cc"],
    }
    m2_sum = float(np.sum(m2, dtype=np.float64))
    support_report = {
        "C1_native": {"fraction_of_native_M1_weight_sum": 1.0, "definition": "native C1 grid; no separate fractional C1 support field is supplied"},
        "Stage1_on_C2": {"fraction_of_M2_weight_sum": float(np.sum(weights["Stage1_on_C2"]) / m2_sum) if m2_sum else None},
        "Stage2_on_C2": {"fraction_of_M2_weight_sum": float(np.sum(weights["Stage2_on_C2"]) / m2_sum) if m2_sum else None},
    }
    dose_metrics = {}
    for state in _STATES:
        mean, mean_status = _dmean(doses[state], weights[state])
        dose_metrics[state] = {
            "dmean_gy": mean,
            "dmean_status": mean_status,
            "dose_supported_weighted_volume_cc": supported_cc[state],
            "d_at_cc": weighted_dose_at_volume_cc(doses[state], weights[state], voxel_cc[state], dxcc),
        }
    provenance = getattr(result, "provenance", {})
    case_id = getattr(inputs, "case_id", None)
    if case_id is None and isinstance(provenance, Mapping):
        case_id = provenance.get("case_id")
    return {
        "schema_version": 1,
        "status": "completed",
        "evaluation_label": EVALUATION_LABEL,
        "case_id": str(case_id or "unknown"),
        "mode": str(getattr(result, "mode", "unknown")),
        "organ": "SpinalCanal",
        "dose_bins_gy": [float(v) for v in dose_bins],
        "curve_units": {
            "absolute_cc": "cc",
            "relative_pct": "percent of each state's dose-supported weighted ROI volume",
            "common_c1_reference_pct": "percent of native C1 M1 volume (auxiliary common denominator)",
        },
        "curves": {
            "absolute_cc": absolute,
            "relative_pct": relative,
            "common_c1_reference_pct": common_c1_reference,
        },
        "metrics": metrics,
        "volumes": {
            "anatomical_occupancy_cc": anatomy,
            "anatomical_occupancy_definition": "count(mask > 0.5) * physical voxel cc; Stage2 anatomy is warped M_RS with transform-invalid samples zeroed",
            "dose_supported_weighted_cc": {
                "C1_native_M1_native_dose_grid": supported_cc["C1_native"],
                "Stage1_on_C2_M2_times_C_D_RS": supported_cc["Stage1_on_C2"],
                "Stage2_on_C2_M2_times_warped_C_D_RS": supported_cc["Stage2_on_C2"],
            },
        },
        "support": support_report,
        "support_value_validation": {
            "valid_range": "[0, 1]",
            "upper_interpolation_roundoff_tolerance": COVERAGE_ROUNDOFF_TOLERANCE,
            "negative_values_rejected": True,
            "roundoff_values_above_one_clamped": False,
        },
        "dose_metrics": dose_metrics,
        "geometry": {"C1_native_voxel_volume_cc": v1, "C2_fixed_voxel_volume_cc": v2},
        "definitions": {
            "C1_native": "D1 on native M1; no separate fractional C1 dose-support field is provided",
            "Stage1_on_C2": "D_RS on fixed M2 weighted by the actual C_D_RS support field",
            "Stage2_on_C2": "D_RS and C_D_RS pulled through final_delta_phi; transform-invalid samples are zeroed",
            "relative_curve": "100 * state absolute V(d) cc / that state's own dose-supported weighted ROI volume cc; C1 uses native M1, Stage1 uses M2*C_D_RS, Stage2 uses M2*warped(C_D_RS); an empty denominator produces null curve points",
            "common_c1_reference_curve": "auxiliary 100 * state absolute V(d) cc / native C1 M1 volume cc; common denominator for every state; null if C1 M1 volume is empty",
            "absolute_curve": "hard cumulative physical volume receiving at least each dose bin; continuous ROI/support weights times physical voxel cc",
            "support_fraction": "sum(M2 * C_D_valid) / sum(M2), distinct from occupancy-based anatomy volumes",
            "support_validation": "C_D_RS and its Stage2 warp reject negative values and values above 1 + COVERAGE_ROUNDOFF_TOLERANCE; tolerated upper roundoff is recorded as-is, never clamped or normalized",
            "dmean": "sum(dose * ROI * actual support) / sum(ROI * actual support); C1 uses native M1",
            "dxcc": "hard descending-dose weighted quantile; valid only when weighted physical support >= requested cc; no extrapolation",
            "legacy_dvh": "canonical dvh_curves.json is unfiltered relative-fraction evaluation and is not changed or recalculated",
        },
    }


def _write_csv(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "evaluation_label", "organ", "state", "dose_gy", "absolute_volume_cc",
            "relative_pct_of_state_supported_volume", "common_c1_reference_pct",
        ])
        for state in _STATES:
            for index, dose in enumerate(payload["dose_bins_gy"]):
                writer.writerow([EVALUATION_LABEL, "SpinalCanal", state, dose,
                                 payload["curves"]["absolute_cc"][state][index],
                                 payload["curves"]["relative_pct"][state][index],
                                 payload["curves"]["common_c1_reference_pct"][state][index]])


def _plot(path: Path, bins: Sequence[float], curves: Mapping[str, Sequence[float | None]], ylabel: str, title: str) -> None:
    figure, axis = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
    styles = {"C1_native": "-", "Stage1_on_C2": "--", "Stage2_on_C2": ":"}
    for state in _STATES:
        axis.plot(bins, curves[state], styles[state], linewidth=2, label=state)
    axis.set_xlabel("Dose (Gy)")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_dual(
    path: Path,
    bins: Sequence[float],
    relative: Mapping[str, Sequence[float | None]],
    absolute: Mapping[str, Sequence[float]],
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), sharex=True, constrained_layout=True)
    styles = {"C1_native": "-", "Stage1_on_C2": "--", "Stage2_on_C2": ":"}
    for state in _STATES:
        axes[0].plot(bins, relative[state], styles[state], linewidth=2, label=state)
        axes[1].plot(bins, absolute[state], styles[state], linewidth=2, label=state)
    axes[0].set_title("Relative (% of state supported volume)")
    axes[0].set_ylabel("Volume (%)")
    axes[1].set_title("Absolute physical volume")
    axes[1].set_ylabel("Volume (cc)")
    for axis in axes:
        axis.set_xlabel("Dose (Gy)")
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.suptitle("SpinalCanal support-conditioned dual DVH")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def evaluate_support_conditioned_dual_dvh(
    inputs: Any,
    result: Any,
    output_dir: str | Path,
    *,
    dose_bins_gy: Sequence[float] | None = None,
    dxcc_targets_cc: Sequence[float] = DEFAULT_DXCC_TARGETS,
    source_artifacts: Sequence[Mapping[str, Any]] = (),
    reused_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute separate dual curves and plots in a fresh standalone directory."""
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"dual-DVH output directory is not empty: {output}")
    payload = compute_support_conditioned_dual_dvh(inputs, result, dose_bins_gy=dose_bins_gy, dxcc_targets_cc=dxcc_targets_cc)
    payload["source_artifacts"] = [dict(item) for item in source_artifacts]
    payload["reused_metrics"] = dict(reused_metrics or {})
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "support_conditioned_dual_dvh.csv", payload)
    _plot(output / "spinalcanal_relative_percent.png", payload["dose_bins_gy"], payload["curves"]["relative_pct"], "Volume (% of state dose-supported weighted ROI volume)", "SpinalCanal support-conditioned relative DVH")
    _plot(output / "spinalcanal_absolute_cc.png", payload["dose_bins_gy"], payload["curves"]["absolute_cc"], "Volume (cc)", "SpinalCanal support-conditioned absolute DVH")
    _plot_dual(
        output / "spinalcanal_dual_curves.png",
        payload["dose_bins_gy"],
        payload["curves"]["relative_pct"],
        payload["curves"]["absolute_cc"],
    )
    payload["artifacts"] = {
        "json": "support_conditioned_dual_dvh.json",
        "csv": "support_conditioned_dual_dvh.csv",
        "relative_plot": "spinalcanal_relative_percent.png",
        "absolute_plot": "spinalcanal_absolute_cc.png",
        "paired_dual_plot": "spinalcanal_dual_curves.png",
    }
    temp = output / ".support_conditioned_dual_dvh.json.tmp"
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(output / "support_conditioned_dual_dvh.json")
    return payload


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_record(path: Path, role: str, run_root: Path | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    record: dict[str, Any] = {"role": role, "path": str(resolved), "sha256": _sha256(resolved)}
    if run_root is not None:
        try:
            record["path_relative_to_run_dir"] = resolved.relative_to(run_root.resolve()).as_posix()
        except ValueError:
            pass
    return record


def _read_object(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def _safety_field_status(
    summary: Mapping[str, Any] | None,
    field: str,
    required_keys: Sequence[str],
) -> dict[str, Any]:
    if summary is None or field not in summary:
        return {"status": "not_located", "value": None}
    value = summary[field]
    if value is None:
        return {"status": "unavailable", "value": None}
    if not isinstance(value, Mapping):
        return {"status": "partial", "value": value}
    status = "available" if all(key in value and value[key] is not None for key in required_keys) else "partial"
    return {"status": status, "value": value}


def _dose_support_safety_status(summary: Mapping[str, Any] | None) -> dict[str, Any]:
    if summary is None:
        return {"status": "not_located", "value": None}
    if "coverage_metrics" in summary:
        value = summary["coverage_metrics"]
        if value is None:
            return {"status": "unavailable", "value": None}
        if not isinstance(value, Mapping):
            return {"status": "partial", "value": value}
        required = ("coverage_valid_fraction", "support_fraction")
        status = "available" if all(key in value and value[key] is not None for key in required) else "partial"
        return {"status": status, "value": value}
    if "dose_support" in summary:
        value = summary["dose_support"]
        if value is None:
            return {"status": "unavailable", "value": None}
        if not isinstance(value, Mapping):
            return {"status": "partial", "value": value}
        required = ("coverage_valid_fraction", "support_fraction")
        status = "available" if all(key in value and value[key] is not None for key in required) else "partial"
        return {"status": status, "value": value}
    top_level = {key: summary[key] for key in ("coverage_valid_fraction", "support_fraction") if key in summary}
    if not top_level:
        return {"status": "not_located", "value": None}
    status = "available" if all(key in top_level and top_level[key] is not None for key in ("coverage_valid_fraction", "support_fraction")) else "partial"
    return {"status": status, "value": top_level}


def _combined_availability(fields: Mapping[str, Mapping[str, Any]]) -> str:
    statuses = [field.get("status") for field in fields.values()]
    if all(status == "available" for status in statuses):
        return "available"
    if all(status == "not_located" for status in statuses):
        return "not_located"
    if any(status in {"available", "partial"} for status in statuses):
        return "partial_or_not_located"
    return "unavailable"


def _run_source_artifacts(run_root: Path, inputs: Any, result: Any) -> list[dict[str, Any]]:
    from src.evaluation.backfill import _stage1_manifest_from_run
    from src.stage1.artifact_manifest import load_stage1_manifest

    run_manifest_path = run_root / "run_manifest.json"
    run_summary_path = run_root / "run_summary.json"
    run_manifest = _read_object(run_manifest_path)
    run_summary = _read_object(run_summary_path)
    if run_manifest is None or run_summary is None:
        raise FileNotFoundError("completed run requires run_manifest.json and run_summary.json")
    if run_manifest.get("run_status") != "completed" or run_summary.get("status") != "completed":
        raise ValueError("run_manifest/run_summary must both record a completed run")

    summary_provenance = run_summary.get("provenance")
    manifest_result_provenance = run_manifest.get("stage2_result_provenance")
    result_provenance = getattr(result, "provenance", None)
    if not isinstance(summary_provenance, Mapping):
        raise ValueError("run_summary.provenance is required for completed-run identity binding")
    if not isinstance(manifest_result_provenance, Mapping):
        raise ValueError("run_manifest.stage2_result_provenance is required")
    if not isinstance(result_provenance, Mapping):
        raise ValueError("loaded transform result provenance is required")

    case_id = str(getattr(inputs, "case_id", "") or "")
    run_id = str(run_manifest.get("run_id", "") or "")
    if not case_id or not run_id:
        raise ValueError("loaded case_id and run_manifest.run_id are required")
    identity_records = (
        ("run_manifest.case_id", run_manifest.get("case_id"), case_id),
        ("run_summary.provenance.case_id", summary_provenance.get("case_id"), case_id),
        ("run_manifest.stage2_result_provenance.case_id", manifest_result_provenance.get("case_id"), case_id),
        ("transform.case_id", result_provenance.get("case_id"), case_id),
        ("run_summary.provenance.run_id", summary_provenance.get("run_id"), run_id),
        ("run_manifest.stage2_result_provenance.run_id", manifest_result_provenance.get("run_id"), run_id),
        ("transform.run_id", result_provenance.get("run_id"), run_id),
    )
    if run_manifest.get("run_id") != run_id:
        raise ValueError("run_manifest.run_id is missing")
    for label, recorded, expected in identity_records:
        if not isinstance(recorded, str) or not recorded:
            raise ValueError(f"{label} is missing")
        if recorded != expected:
            raise ValueError(f"{label} {recorded!r} does not match {expected!r}")

    input_provenance = getattr(inputs, "provenance", None)
    selected_ids = tuple(getattr(input_provenance, "selected_dose_ids", ()) or ())
    recorded_ids = tuple(run_manifest.get("selected_dose_ids") or ())
    dose_selection = run_manifest.get("dose_selection")
    dose_selection_ids = tuple(dose_selection.get("dose_ids") or ()) if isinstance(dose_selection, Mapping) else ()
    if len(selected_ids) != 1 or recorded_ids != selected_ids or dose_selection_ids != selected_ids:
        raise ValueError("loaded dose selection must match run_manifest selected_dose_ids and dose_selection.dose_ids")

    stage1_record = run_manifest.get("stage1_artifact_manifest")
    if not isinstance(stage1_record, Mapping):
        raise ValueError("run_manifest.stage1_artifact_manifest is required")
    manifest_path = _stage1_manifest_from_run(run_root).resolve()
    recorded_manifest_path = stage1_record.get("path")
    if not isinstance(recorded_manifest_path, str) or not recorded_manifest_path:
        raise ValueError("run_manifest.stage1_artifact_manifest.path is missing")
    if Path(recorded_manifest_path).resolve() != manifest_path:
        raise ValueError("run_manifest Stage-1 manifest path differs from the evaluated manifest")
    manifest_sha256 = _sha256(manifest_path)
    if stage1_record.get("sha256") != manifest_sha256:
        raise ValueError("run_manifest Stage-1 manifest SHA-256 does not match the evaluated manifest")

    transform_path = run_root / "final_native_transform.pt"
    transform_sha256 = _sha256(transform_path)
    result_transform_record = result_provenance.get("final_native_transform_artifact")
    if not isinstance(result_transform_record, Mapping) or result_transform_record.get("path") != transform_path.name:
        raise ValueError("loaded result final_native_transform_artifact provenance is missing or mismatched")
    for label, provenance in (
        ("run_summary.provenance.final_native_transform_artifact", summary_provenance),
        ("run_manifest.stage2_result_provenance.final_native_transform_artifact", manifest_result_provenance),
    ):
        artifact = provenance.get("final_native_transform_artifact")
        if not isinstance(artifact, Mapping):
            raise ValueError(f"{label} is missing")
        if artifact.get("path") != transform_path.name:
            raise ValueError(f"{label} path does not match final_native_transform.pt")
        if artifact.get("sha256") != transform_sha256:
            raise ValueError(f"{label} SHA-256 does not match final_native_transform.pt")

    sources = []
    for name, role in (("run_manifest.json", "run_manifest"),
                       ("run_summary.json", "run_summary"),
                       ("final_native_transform.pt", "final_native_transform")):
        path = run_root / name
        if not path.is_file():
            raise FileNotFoundError(f"required source artifact missing: {path}")
        sources.append(_artifact_record(path, role, run_root))

    manifest = load_stage1_manifest(manifest_path)
    if manifest.case_id != case_id:
        raise ValueError("Stage-1 manifest case_id does not match the completed run")
    sources.append(_artifact_record(manifest_path, "stage1_manifest"))
    dose_id = selected_ids[0]
    if dose_id not in manifest.doses:
        raise ValueError(f"selected dose ID {dose_id!r} is absent from the Stage-1 manifest")
    references = [
        (f"doses.{dose_id}.D1", manifest.doses[dose_id].D1),
        (f"doses.{dose_id}.D_RS", manifest.doses[dose_id].D_RS),
        (f"doses.{dose_id}.C_D_RS", manifest.doses[dose_id].C_D_RS),
    ]
    for group in ("M1", "M2", "M_RS"):
        if "SpinalCanal" not in manifest.masks[group]:
            raise ValueError(f"Stage-1 manifest is missing masks.{group}.SpinalCanal")
        references.append((f"masks.{group}.SpinalCanal", manifest.masks[group]["SpinalCanal"]))
    fingerprints = getattr(input_provenance, "artifact_sha256", {}) or {}
    recorded_fingerprints = run_manifest.get("artifact_sha256")
    if not isinstance(recorded_fingerprints, Mapping):
        raise ValueError("run_manifest.artifact_sha256 is required")
    selected_dose_artifacts = dose_selection.get("selected_artifacts")
    if not isinstance(selected_dose_artifacts, Mapping):
        raise ValueError("run_manifest.dose_selection.selected_artifacts is required")
    for label, reference in references:
        path = (manifest_path.parent / reference.path).resolve()
        actual = _sha256(path)
        if actual != reference.sha256:
            raise ValueError(f"SHA-256 mismatch for {label}: expected {reference.sha256}, found {actual}")
        if fingerprints.get(label) != actual:
            raise ValueError(f"loaded Stage-1 fingerprint differs for {label}")
        if recorded_fingerprints.get(label) != actual:
            raise ValueError(f"run_manifest artifact_sha256 fingerprint differs or is missing for {label}")
        if label.startswith("doses.") and selected_dose_artifacts.get(label) != actual:
            raise ValueError(f"run_manifest dose_selection selected artifact fingerprint differs or is missing for {label}")
        sources.append({
            "role": f"stage1_array:{label}",
            "path": str(path),
            "path_relative_to_stage1_bundle": reference.path,
            "sha256": actual,
        })
    for name, role in (("evaluation/dvh/dvh_curves.json", "legacy_unfiltered_relative_dvh"),
                       ("evaluation/evaluation_summary.json", "existing_evaluation_summary"),
                       ("final_evaluation_summary.json", "final_safety_summary")):
        path = run_root / name
        if path.is_file():
            sources.append(_artifact_record(path, role, run_root))
    return sources


def _reused_metrics(run_root: Path, sources: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_role = {item["role"]: dict(item) for item in sources}
    evaluation = _read_object(run_root / "evaluation" / "evaluation_summary.json")
    final = _read_object(run_root / "final_evaluation_summary.json")
    dose = {} if evaluation is None else evaluation.get("dose_volume", {})
    anatomy = {} if evaluation is None else evaluation.get("organ_volume", {})
    containment = {} if evaluation is None else evaluation.get("kaichen_geometry", {})
    final_safety_fields = {
        "anatomy_fov": _safety_field_status(final, "anatomy_fov", ("new_oob_count", "new_oob_fraction")),
        "jacobian": _safety_field_status(final, "jacobian", ("valid_count", "valid_fraction", "fold_count", "fold_fraction")),
        "dose_support": _dose_support_safety_status(final),
    }
    return {
        "legacy_unfiltered_relative_dvh": {
            "status": "available" if "legacy_unfiltered_relative_dvh" in by_role else "not_located",
            "source_artifact": by_role.get("legacy_unfiltered_relative_dvh"),
            "semantics": "canonical unfiltered relative-fraction curves; not recalculated",
        },
        "five_organ_relative_metrics": {
            "status": "available" if isinstance(dose, dict) and {"Heart", "Lung_L", "Lung_R", "SpinalCanal", "esophagus"}.issubset(dose) else "partial_or_not_located",
            "source_artifact": by_role.get("existing_evaluation_summary"),
            "values": dose if isinstance(dose, dict) else {},
        },
        "anatomical_occupancy_and_volume_change": {
            "status": "available" if isinstance(anatomy, dict) and "SpinalCanal" in anatomy else "not_located",
            "source_artifact": by_role.get("existing_evaluation_summary"),
            "values": anatomy if isinstance(anatomy, dict) else {},
        },
        "containment": {
            "status": "available" if isinstance(containment, dict) and isinstance(containment.get("c1_vs_stage2"), dict) else "not_located",
            "source_artifact": by_role.get("existing_evaluation_summary"),
            "values": containment if isinstance(containment, dict) else {},
        },
        "final_fov_jacobian_and_support": {
            "status": _combined_availability(final_safety_fields),
            "source_artifact": by_role.get("final_safety_summary"),
            "values": {} if final is None else final,
            "fields": final_safety_fields,
        },
    }


def evaluate_run_directory(run_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Read a completed run and write dual-DVH files to a separate fresh directory."""
    root, output = Path(run_dir).resolve(), Path(output_dir).resolve()
    if root == output or root in output.parents:
        raise ValueError("dual-DVH output directory must be outside the completed run directory")
    from src.evaluation.backfill import _load_inputs, _stage1_manifest_from_run, load_completed_run_result

    inputs = _load_inputs(root)
    result = load_completed_run_result(root)
    stage1_root = _stage1_manifest_from_run(root).resolve().parent
    if output == stage1_root or stage1_root in output.parents:
        raise ValueError("dual-DVH output directory must be outside the Stage-1 evidence bundle")
    sources = _run_source_artifacts(root, inputs, result)
    return evaluate_support_conditioned_dual_dvh(
        inputs,
        result,
        output,
        source_artifacts=sources,
        reused_metrics=_reused_metrics(root, sources),
    )
