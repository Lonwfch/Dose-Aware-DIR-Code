"""Plots for spatial analysis."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

__all__ = [
    "ANATOMICAL_ANGULAR_COLUMNS",
    "ANATOMICAL_AXIAL_ROW_LABELS",
    "build_anatomical_heatmap_data",
    "write_containment_3d_plot",
    "clipping_summary",
    "write_duvh_plot",
    "write_eci_waterfall_plot",
    "write_subregion_3d_plot",
    "write_subregion_plot",
    "resolve_visualization_scales",
    "kaichen_visualization_metadata",
]


# The four sector IDs used in spatial analysis are encoded as Anterior, Right, Posterior,
# Left. This is a display-only permutation; the decomposition never changes.
ANATOMICAL_ANGULAR_COLUMNS = (
    ("Right", 1),
    ("Anterior", 0),
    ("Left", 3),
    ("Posterior", 2),
)
ANATOMICAL_AXIAL_ROW_LABELS = (
    "Superior",
    "Level 4",
    "Level 3",
    "Level 2",
    "Inferior",
)
_ANATOMICAL_SECTOR_TO_COLUMN = {
    sector_id: column
    for column, (_, sector_id) in enumerate(ANATOMICAL_ANGULAR_COLUMNS)
}


def _validate_scale(scale: Sequence[float], *, name: str) -> tuple[float, float]:
    values = tuple(float(value) for value in scale)
    if len(values) != 2 or not np.isfinite(values).all() or values[0] >= values[1]:
        raise ValueError(f"{name} must contain two finite increasing bounds")
    return values


def resolve_visualization_scales(config: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """Resolve the configured dose and signed-error display bounds for spatial analysis."""
    kaichen_cfg = config.get("kaichen", config)
    visualization_cfg = kaichen_cfg.get("visualization")
    if not isinstance(visualization_cfg, Mapping):
        raise ValueError("evaluation config must define kaichen.visualization scales")
    absolute = _validate_scale(
        visualization_cfg.get("absolute_dose_scale_gy", ()),
        name="kaichen.visualization.absolute_dose_scale_gy",
    )
    signed = _validate_scale(
        visualization_cfg.get("signed_error_scale_gy", ()),
        name="kaichen.visualization.signed_error_scale_gy",
    )
    if not np.isclose(signed[0], -signed[1]):
        raise ValueError("kaichen.visualization.signed_error_scale_gy must be symmetric")
    return {"absolute_dose_gy": absolute, "signed_error_gy": signed}


def clipping_summary(values: Any, scale: Sequence[float]) -> dict[str, Any]:
    """Count out-of-scale finite values without changing the input values."""
    lower, upper = _validate_scale(scale, name="visualization scale")
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    n_below = int(np.count_nonzero(finite < lower))
    n_above = int(np.count_nonzero(finite > upper))
    n_finite = int(finite.size)
    n_clipped = n_below + n_above
    return {
        "lower": lower,
        "upper": upper,
        "n_finite": n_finite,
        "n_below": n_below,
        "n_above": n_above,
        "n_clipped": n_clipped,
        "fraction_clipped": float(n_clipped / n_finite) if n_finite else 0.0,
    }


def _scale_payload(scale: Sequence[float]) -> dict[str, float]:
    lower, upper = _validate_scale(scale, name="visualization scale")
    return {"vmin": lower, "vmax": upper}


def kaichen_visualization_metadata(
    *,
    reference_dmean_gy: Any,
    mapped_dmean_gy: Any,
    signed_errors_gy: Any,
    whole_organ_error_gy: float,
    duvh_thresholds_gy: Any,
    absolute_dose_scale_gy: Sequence[float],
    signed_error_scale_gy: Sequence[float],
) -> dict[str, Any]:
    """Return configured scales and clipping counts for spatial analysis dose plots."""
    signed = np.asarray(signed_errors_gy, dtype=np.float64).reshape(-1)
    sorted_signed = np.sort(signed[np.isfinite(signed)])
    cumulative = np.cumsum(sorted_signed)
    absolute = _validate_scale(absolute_dose_scale_gy, name="absolute dose scale")
    signed_scale = _validate_scale(signed_error_scale_gy, name="signed error scale")
    return {
        "scales_gy": {
            "absolute_dose": _scale_payload(absolute),
            "signed_error": _scale_payload(signed_scale),
        },
        "clipping": {
            "reference_dmean_gy": clipping_summary(reference_dmean_gy, absolute),
            "mapped_dmean_gy": clipping_summary(mapped_dmean_gy, absolute),
            "duvh_thresholds_gy": clipping_summary(duvh_thresholds_gy, absolute),
            "signed_errors_gy": clipping_summary(signed, signed_scale),
            "whole_organ_error_gy": clipping_summary([whole_organ_error_gy], signed_scale),
            "cumulative_signed_error_gy": clipping_summary(cumulative, signed_scale),
        },
    }


def build_anatomical_heatmap_data(
    subregions: Sequence[Mapping[str, Any]],
    *,
    axial_levels: int = 5,
    angular_sectors: int = 4,
) -> dict[str, Any]:
    """Build display-order matrices from already-computed subregion rows.

    Axial IDs are normalized from inferior (0) to superior (4), while the
    returned arrays are ordered for display from superior to inferior. The
    angular order is a presentation permutation of the existing four-sector
    IDs and does not recalculate or redefine subregion membership.
    """
    if axial_levels != len(ANATOMICAL_AXIAL_ROW_LABELS) or angular_sectors != len(ANATOMICAL_ANGULAR_COLUMNS):
        raise ValueError("anatomical heatmaps for spatial analysis require 5 axial levels and 4 angular sectors")

    matrices = {
        name: np.full((5, 4), np.nan, dtype=np.float64)
        for name in ("reference_dmean_gy", "mapped_dmean_gy", "signed_error_gy")
    }
    seen: set[tuple[int, int]] = set()
    for row in subregions:
        try:
            axial_level = int(row["axial_level"])
            angular_sector = int(row["angular_sector"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("subregion rows must contain integer axial_level and angular_sector") from exc
        if not 0 <= axial_level < 5:
            raise ValueError(f"axial_level must be in [0, 4], got {axial_level}")
        if angular_sector not in _ANATOMICAL_SECTOR_TO_COLUMN:
            raise ValueError(f"angular_sector must be one of 0, 1, 2, 3, got {angular_sector}")
        key = (axial_level, angular_sector)
        if key in seen:
            raise ValueError(f"duplicate spatial analysis subregion row for {key}")
        seen.add(key)

        display_row = 4 - axial_level
        display_column = _ANATOMICAL_SECTOR_TO_COLUMN[angular_sector]
        for name in matrices:
            value = row.get(name)
            if value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(numeric):
                matrices[name][display_row, display_column] = numeric

    return {
        **matrices,
        "column_labels": tuple(label for label, _ in ANATOMICAL_ANGULAR_COLUMNS),
        "row_labels": ANATOMICAL_AXIAL_ROW_LABELS,
        "sector_ids": tuple(sector_id for _, sector_id in ANATOMICAL_ANGULAR_COLUMNS),
    }


def _organ_dir(output_dir: Path, organ: str) -> Path:
    out = output_dir / organ
    out.mkdir(parents=True, exist_ok=True)
    return out


def _annotation_text_color(value: float, *, norm: Normalize, cmap: Any) -> str:
    """Choose the higher-contrast text color for a rendered heatmap cell."""
    rgb = np.asarray(cmap(norm(float(value)))[:3], dtype=np.float64)
    linear_rgb = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )
    luminance = float(np.dot(linear_rgb, (0.2126, 0.7152, 0.0722)))
    contrast_with_white = 1.05 / (luminance + 0.05)
    contrast_with_black = (luminance + 0.05) / 0.05
    return "white" if contrast_with_white >= contrast_with_black else "black"


def _annotate_heatmap(ax: Any, data: np.ndarray, *, signed: bool, norm: Normalize, cmap: Any) -> None:
    for row_index in range(data.shape[0]):
        for column_index in range(data.shape[1]):
            value = data[row_index, column_index]
            if np.isfinite(value):
                label = f"{value:+.1f}" if signed else f"{value:.1f}"
                color = _annotation_text_color(value, norm=norm, cmap=cmap)
            else:
                label = "N/A"
                color = "#4b5563"
            ax.text(
                column_index,
                row_index,
                label,
                ha="center",
                va="center",
                color=color,
                fontsize=8,
            )


def write_subregion_plot(
    output_dir: Path,
    organ: str,
    *,
    subregions: Sequence[Mapping[str, Any]],
    axial_levels: int,
    angular_sectors: int,
    absolute_dose_scale_gy: Sequence[float],
    signed_error_scale_gy: Sequence[float],
) -> Path:
    out = _organ_dir(output_dir, organ)
    path = out / "subregion.png"
    plot_data = build_anatomical_heatmap_data(
        subregions,
        axial_levels=axial_levels,
        angular_sectors=angular_sectors,
    )
    absolute_data = (
        plot_data["reference_dmean_gy"],
        plot_data["mapped_dmean_gy"],
    )
    signed_data = plot_data["signed_error_gy"]
    absolute_norm = Normalize(*_validate_scale(absolute_dose_scale_gy, name="absolute dose scale"), clip=True)
    signed_norm = Normalize(*_validate_scale(signed_error_scale_gy, name="signed error scale"), clip=True)
    dose_cmap = plt.get_cmap("viridis").copy()
    dose_cmap.set_bad(color="#d9d9d9", alpha=0.9)
    error_cmap = plt.get_cmap("coolwarm").copy()
    error_cmap.set_bad(color="#d9d9d9", alpha=0.9)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), constrained_layout=True)
    panels = (
        (axes[0], absolute_data[0], "Reference Dmean (Gy)", absolute_norm, dose_cmap, False),
        (axes[1], absolute_data[1], "Mapped Dmean (Gy)", absolute_norm, dose_cmap, False),
        (axes[2], signed_data, "Signed error (Gy)", signed_norm, error_cmap, True),
    )
    for ax, data, title, norm, cmap, signed in panels:
        ax.imshow(
            np.ma.masked_invalid(data),
            aspect="auto",
            origin="upper",
            cmap=cmap,
            norm=norm,
        )
        ax.set_title(title)
        ax.set_xlabel("Angular direction")
        ax.set_ylabel("Axial level (superior → inferior)")
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(plot_data["column_labels"])
        ax.set_yticks(np.arange(5))
        ax.set_yticklabels(plot_data["row_labels"])
        ax.tick_params(axis="x", rotation=0)
        ax.set_xticks(np.arange(-0.5, 4.5, 1.0), minor=True)
        ax.set_yticks(np.arange(-0.5, 5.5, 1.0), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        _annotate_heatmap(ax, data, signed=signed, norm=norm, cmap=cmap)

    dose_mappable = ScalarMappable(norm=absolute_norm, cmap=dose_cmap)
    dose_mappable.set_array([])
    fig.colorbar(dose_mappable, ax=axes[:2], fraction=0.046, extend="both", label="Dose (Gy)")
    error_mappable = ScalarMappable(norm=signed_norm, cmap=error_cmap)
    error_mappable.set_array([])
    fig.colorbar(error_mappable, ax=axes[2], fraction=0.046, extend="both", label="Signed error (Gy)")
    fig.suptitle(f"{organ} anatomical subregion dose comparison")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_eci_waterfall_plot(
    output_dir: Path,
    organ: str,
    *,
    signed_errors_gy: Sequence[float],
    whole_organ_error_gy: float,
    eci: float | None,
    signed_error_scale_gy: Sequence[float],
) -> Path:
    out = _organ_dir(output_dir, organ)
    path = out / "eci_waterfall.png"
    errors = np.asarray(signed_errors_gy, dtype=np.float64)
    order = np.argsort(errors)
    sorted_errors = errors[order]
    cumulative = np.cumsum(sorted_errors)
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    x = np.arange(sorted_errors.size)
    ax.bar(x, sorted_errors, color=np.where(sorted_errors >= 0, "#c44e52", "#4c72b0"))
    ax.axhline(float(whole_organ_error_gy), color="black", linestyle="--", label="Whole-organ error")
    ax2 = ax.twinx()
    ax2.plot(x, cumulative, color="#55a868", linewidth=2, label="Cumulative signed error")
    error_lower, error_upper = _validate_scale(signed_error_scale_gy, name="signed error scale")
    ax.set_ylim(error_lower, error_upper)
    ax2.set_ylim(error_lower, error_upper)
    ax.set_xlabel("Subregion (sorted by signed error)")
    ax.set_ylabel("Signed subregion error (Gy)")
    ax2.set_ylabel("Cumulative signed error (Gy)")
    title = f"{organ} ECI waterfall"
    if eci is not None:
        title += f" (ECI={eci:.3f})"
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_duvh_plot(
    output_dir: Path,
    organ: str,
    *,
    duvh: dict[str, Any],
    absolute_dose_scale_gy: Sequence[float],
) -> Path:
    out = _organ_dir(output_dir, organ)
    path = out / "duvh.png"
    thresholds = np.asarray(duvh["thresholds_gy"], dtype=np.float64)
    percentage = np.asarray(duvh["percentage_exceeding"], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.plot(thresholds, percentage, color="#4c72b0", linewidth=2)
    ax.set_xlim(*_validate_scale(absolute_dose_scale_gy, name="absolute dose scale"))
    ax.set_xlabel("Dose Discrepancy Threshold (Gy)")
    ax.set_ylabel("Percentage of Subregions Exceeding")
    ax.set_title(f"{organ} DUVH")
    d_unc = duvh.get("d_unc_5pct_gy")
    if d_unc is not None:
        ax.axvline(float(d_unc), color="#c44e52", linestyle="--", label=f"D_unc(5%)={float(d_unc):.3g} Gy")
        ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_subregion_3d_plot(
    output_dir: Path,
    organ: str,
    *,
    xyz_mm: np.ndarray,
    label_volume: np.ndarray,
    support: np.ndarray,
    max_points: int = 20000,
) -> Path:
    out = _organ_dir(output_dir, organ)
    path = out / "3d_subregions.png"
    labels = label_volume[support]
    points = xyz_mm
    if points.shape[0] > max_points:
        stride = int(np.ceil(points.shape[0] / max_points))
        points = points[::stride]
        labels = labels[::stride]
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=labels, cmap="tab20", s=4, alpha=0.8)
    fig.colorbar(scatter, ax=ax, shrink=0.6, label="Subregion label")
    ax.set_xlabel("L (mm)")
    ax.set_ylabel("P (mm)")
    ax.set_zlabel("S (mm)")
    ax.set_title(f"{organ} 3-D subregion partition")
    _set_equal_aspect_3d(ax, points)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_containment_3d_plot(
    output_dir: Path,
    organ: str,
    *,
    mapped_xyz_mm: np.ndarray,
    contained_mask: np.ndarray,
    finite_mask: np.ndarray,
    inside_mask: np.ndarray,
    max_points: int = 20000,
) -> Path:
    out = _organ_dir(output_dir, organ)
    path = out / "3d_containment.png"
    valid = finite_mask & inside_mask
    points = mapped_xyz_mm[valid]
    contained = contained_mask[valid]
    if points.shape[0] > max_points:
        stride = int(np.ceil(points.shape[0] / max_points))
        points = points[::stride]
        contained = contained[::stride]
    colors = np.where(contained, "#4c72b0", "#c44e52")
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=4, alpha=0.8)
    ax.set_xlabel("L (mm)")
    ax.set_ylabel("P (mm)")
    ax.set_zlabel("S (mm)")
    ax.set_title(f"{organ} mapped C1 points (containment)")
    _set_equal_aspect_3d(ax, points)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _set_equal_aspect_3d(ax, points: np.ndarray) -> None:
    if points.size == 0:
        for setter in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            setter(-1.0, 1.0)
        return
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    centers = 0.5 * (mins + maxs)
    radius = 0.5 * np.max(maxs - mins)
    if radius <= 0:
        radius = 1.0
    for center, setter in zip(centers, (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
        setter(center - radius, center + radius)
