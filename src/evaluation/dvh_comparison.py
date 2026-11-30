"""Historical point-curve DVH figures for completed Stage-2 runs.

This writer predates support-explicit whole-organ accounting. It evaluates
full masks on zero-padded dose arrays and has no native C1 support input, so
its point curves must not be presented as measured whole-organ DVHs wherever
source dose is unknown. Investigator-authorized legacy sensitivity studies
retain these explicitly labeled experimental curves. Support-explicit bounds
can be reported separately after source-support and mapping provenance are bound;
they do not install a replacement training contract.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from src.evaluation.hard_dvh import hard_dvh
from src.stage1.geometry import SpatialGeometry
from src.stage2.transform import warp_pull

_DEFAULT_BINS = torch.arange(0, 52, dtype=torch.float64)
_EXCLUDED_ORGANS = frozenset({"External", "body", "external", "Body", "BODY"})

__all__ = ["resolve_evaluation_organs", "warp_stage2_scalar_field", "write_dvh_comparison"]


def _as_array(value: Any) -> np.ndarray:
    if value is None:
        raise ValueError("required dose/organ field is unavailable")
    if hasattr(value, "data"):
        value = value.data
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError("dose/organ fields must be 3-D volumes")
    return array


def _geometry(value: Any, fallback: SpatialGeometry | None = None) -> SpatialGeometry:
    geometry = getattr(value, "geometry", None)
    if geometry is None:
        geometry = fallback
    if not isinstance(geometry, SpatialGeometry):
        raise ValueError("dose/organ fields must provide SpatialGeometry")
    return geometry


def resolve_evaluation_organs(inputs: Any, organs: Sequence[str] | None = None) -> tuple[str, ...]:
    m1 = getattr(inputs, "M1", None) or {}
    m2 = getattr(inputs, "M2", None) or {}
    shared = set(str(name) for name in m1) & set(str(name) for name in m2)
    shared = {name for name in shared if name not in _EXCLUDED_ORGANS}
    if organs is None:
        return tuple(sorted(shared))
    return tuple(name for name in organs if name in shared and name not in _EXCLUDED_ORGANS)


def warp_stage2_scalar_field(
    source_rs: torch.Tensor,
    geometry: SpatialGeometry,
    phi: torch.Tensor,
    transform_validity: torch.Tensor | None,
) -> torch.Tensor:
    if phi.ndim != 5 or phi.shape[-1] != 3:
        raise ValueError("final residual transform must have shape N,Z,Y,X,3")
    if source_rs.ndim != 3 or tuple(source_rs.shape) != geometry.shape_zyx:
        raise ValueError("Stage-2 scalar source must match the fixed C2 dose grid")
    source = source_rs.to(dtype=phi.dtype, device=phi.device).unsqueeze(0).unsqueeze(0)
    warped = warp_pull(source, phi, geometry, mode="linear", validity=transform_validity)
    if transform_validity is not None:
        validity = transform_validity.to(dtype=torch.bool, device=warped.device)
        if validity.shape != warped.shape[0:1] + warped.shape[2:]:
            raise ValueError("transform validity must match warped dose grid")
        warped = warped.masked_fill(~validity.unsqueeze(1), 0.0)
    return warped.detach().cpu().to(dtype=torch.float64)[0, 0]


def _stage2_warped_dose(
    dose_rs: torch.Tensor,
    geometry: SpatialGeometry,
    phi: torch.Tensor,
    transform_validity: torch.Tensor | None,
) -> torch.Tensor:
    return warp_stage2_scalar_field(dose_rs, geometry, phi, transform_validity)


def _write_all_organs_dvh_figure(
    output_dir: str | Path,
    case_id: str,
    mode: str,
    organs: Sequence[str],
    bins_list: Sequence[float],
    curves: Mapping[str, Mapping[str, Sequence[float]]],
) -> str:
    """Write the ordinary all-organ DVH summary figure."""
    figure_path = Path(output_dir) / "evaluation" / "dvh_all_organs_comparison.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.0, 6.5))
    colors = plt.get_cmap("tab20")
    organ_handles: list[Line2D] = []
    curve_styles = (
        ("original_c1", "-"),
        ("stage1_on_c2", "--"),
        ("stage2_on_c2", ":"),
    )
    for index, organ in enumerate(organs):
        color = colors(index % colors.N)
        organ_handles.append(Line2D([], [], color=color, linewidth=2.0, label=organ))
        organ_curves = curves[organ]
        for curve_key, linestyle in curve_styles:
            ax.plot(
                bins_list,
                [100.0 * float(value) for value in organ_curves[curve_key]],
                linestyle=linestyle,
                color=color,
                linewidth=1.8,
            )

    ax.set_xlabel("Dose (Gy)")
    ax.set_ylabel("Volume (%)")
    ax.set_title(
        f"{case_id} | {mode} | Legacy DVH Comparison\n"
        "Zero-padded dose; source support unverified (not measured whole-organ where unknown)",
        fontsize=10,
    )
    ax.set_xlim(float(bins_list[0]), float(bins_list[-1]))
    ax.set_ylim(0.0, 100.0)
    ax.grid(True, alpha=0.3)
    fig.subplots_adjust(left=0.10, right=0.68, bottom=0.12, top=0.88)
    organ_legend = ax.legend(
        handles=organ_handles,
        title="Organs",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
    )
    ax.add_artist(organ_legend)
    style_handles = [
        Line2D([], [], color="black", linestyle="-", linewidth=1.8, label="Original C1"),
        Line2D([], [], color="black", linestyle="--", linewidth=1.8, label="Stage-1"),
        Line2D([], [], color="black", linestyle=":", linewidth=1.8, label="Stage-2"),
    ]
    ax.legend(
        handles=style_handles,
        title="Curves",
        loc="upper left",
        bbox_to_anchor=(1.02, 0.48),
        borderaxespad=0.0,
    )
    fig.savefig(figure_path, dpi=140)
    plt.close(fig)
    return "evaluation/dvh_all_organs_comparison.png"


def write_dvh_comparison(
    inputs: Any,
    result: Any,
    output_dir: str | Path,
    organs: Sequence[str] | None = None,
    dose_bins_gy: torch.Tensor | Sequence[float] | None = None,
) -> dict[str, Any]:
    """Write per-organ DVH comparison figures and curve tables for one completed run."""
    if getattr(result, "status", None) != "completed":
        raise ValueError(f"status={getattr(result, 'status', None)}")
    selected = resolve_evaluation_organs(inputs, organs)
    if not selected:
        raise ValueError("no evaluation organs")

    try:
        d1 = _as_array(getattr(inputs, "D1"))
        d_rs = _as_array(getattr(inputs, "D_RS"))
        geometry_c1 = _geometry(getattr(inputs, "D1"))
        geometry_c2 = _geometry(getattr(inputs, "D_RS"))
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc

    missing = [name for name in selected if name not in getattr(inputs, "M1", {}) or name not in getattr(inputs, "M2", {})]
    if missing:
        raise ValueError("missing organs: " + ", ".join(missing))

    bins = torch.as_tensor(_DEFAULT_BINS if dose_bins_gy is None else dose_bins_gy, dtype=torch.float64).reshape(-1)
    if not isinstance(bins, torch.Tensor) or not bool(torch.isfinite(bins.detach()).all()):
        raise ValueError("dose_bins_gy must be finite")

    phi = getattr(result, "final_delta_phi", None)
    if phi is None:
        raise ValueError("final residual transform unavailable")
    transform_validity = getattr(result, "final_transform_validity", None)
    stage2_dose = _stage2_warped_dose(
        torch.as_tensor(d_rs, dtype=torch.float64),
        geometry_c2,
        torch.as_tensor(phi),
        None if transform_validity is None else torch.as_tensor(transform_validity),
    )

    curves: dict[str, dict[str, list[float]]] = {}
    for organ in selected:
        m1 = _as_array(getattr(inputs, "M1")[organ])
        m2 = _as_array(getattr(inputs, "M2")[organ])
        original = hard_dvh(d1, m1, bins).tolist()
        stage1 = hard_dvh(d_rs, m2, bins).tolist()
        stage2 = hard_dvh(stage2_dose.numpy(), m2, bins).tolist()
        curves[organ] = {
            "original_c1": [float(v) for v in original],
            "stage1_on_c2": [float(v) for v in stage1],
            "stage2_on_c2": [float(v) for v in stage2],
        }

    case_id = getattr(inputs, "case_id", None)
    if case_id is None and isinstance(getattr(result, "provenance", None), Mapping):
        case_id = result.provenance.get("case_id")
    if case_id is None:
        case_id = "unknown"
    mode = getattr(result, "mode", "unknown")
    bins_list = [float(v) for v in bins.tolist()]
    payload = {
        "case_id": str(case_id),
        "mode": str(mode),
        "definition_version": "legacy_zero_padded_v1",
        "source_support_status": "unverified",
        "unknown_dose_policy": "zero_padding_not_measured_zero",
        "organs": list(selected),
        "dose_bins_gy": bins_list,
        "volume_metric": "fraction_receiving_at_least_dose",
        "line_styles": {"original_c1": "solid", "stage1_on_c2": "dashed", "stage2_on_c2": "dotted"},
        "definitions": {
            "original_c1": "native C1 dose D1 evaluated on M1",
            "stage1_on_c2": "Stage-1 warped dose D_RS evaluated on M2",
            "stage2_on_c2": "Stage-2 residual-warped D_RS evaluated on M2",
        },
        "curves": curves,
    }

    out = Path(output_dir) / "evaluation" / "dvh"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "dvh_curves.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "case_id",
                "mode",
                "organ",
                "dose_gy",
                "original_c1_volume_fraction",
                "stage1_on_c2_volume_fraction",
                "stage2_on_c2_volume_fraction",
            ]
        )
        for organ, organ_curves in curves.items():
            for index, dose_gy in enumerate(bins_list):
                writer.writerow(
                    [
                        case_id,
                        mode,
                        organ,
                        dose_gy,
                        organ_curves["original_c1"][index],
                        organ_curves["stage1_on_c2"][index],
                        organ_curves["stage2_on_c2"][index],
                    ]
                )

    figure_names = []
    for organ, organ_curves in curves.items():
        figure_name = f"dvh_comparison_{organ}.png".replace(" ", "-")
        figure_path = out / figure_name
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.plot(bins_list, organ_curves["original_c1"], "-", color="#1f77b4", label="Original C1")
        ax.plot(bins_list, organ_curves["stage1_on_c2"], "--", color="#ff7f0e", label="Stage-1 (on C2 organs)")
        ax.plot(bins_list, organ_curves["stage2_on_c2"], ":", color="#2ca02c", label="Stage-2 (on C2 organs)")
        ax.set_xlabel("Dose (Gy)")
        ax.set_ylabel("Volume Fraction")
        ax.set_title(
            f"{case_id} | {mode} | {organ} | Legacy DVH\n"
            "Zero-padded dose; support unverified",
            fontsize=10,
        )
        ax.set_xlim(float(bins_list[0]), float(bins_list[-1]))
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(figure_path, dpi=140)
        plt.close(fig)
        figure_names.append(figure_name)

    payload["figures"] = figure_names
    payload["all_organs_figure"] = _write_all_organs_dvh_figure(
        output_dir=output_dir,
        case_id=str(case_id),
        mode=str(mode),
        organs=selected,
        bins_list=bins_list,
        curves=curves,
    )
    (out / "dvh_curves.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
