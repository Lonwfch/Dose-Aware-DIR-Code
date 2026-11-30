"""Organ-ROI 3-D dose scatter in physical LPS coordinates."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Sequence
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np

from src.stage1.geometry import SpatialGeometry
from src.evaluation.kaichen_plots import clipping_summary

__all__ = [
    "organ_dose_difference_stats",
    "organ_roi_physical_points",
    "subsample_points",
    "write_organ_dose_gallery",
]

_PANEL_SPECS = (
    ("Original C1 Dose in Native C1 ROI", "original"),
    ("Stage-1 Warped C1 Dose in C2 ROI", "stage1"),
    ("Stage-2 Warped C1 Dose in C2 ROI", "stage2"),
)
_DEFAULT_MAX_POINTS = 40_000
_VIEW_ELEV = 22.0
_VIEW_AZIM = -60.0
_DOSE_CMAP = "turbo"


def organ_dose_difference_stats(stage2_dose: np.ndarray, stage1_dose: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    a = np.asarray(stage2_dose, dtype=np.float64)
    b = np.asarray(stage1_dose, dtype=np.float64)
    m = np.asarray(mask, dtype=np.float64)
    if a.shape != b.shape or a.shape != m.shape:
        raise ValueError("dose and mask shapes must match")
    support = m > 0
    if not np.any(support):
        raise ValueError("organ support is empty")
    diff = a[support] - b[support]
    return {
        "mean": float(diff.mean()),
        "mae": float(np.abs(diff).mean()),
        "max_abs": float(np.abs(diff).max()),
        "n_voxels": int(support.sum()),
    }


def organ_roi_physical_points(
    dose: np.ndarray,
    mask: np.ndarray,
    geometry: SpatialGeometry,
) -> tuple[np.ndarray, np.ndarray]:
    """Return LPS xyz (mm) and dose (Gy) for voxels with mask > 0."""
    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")
    dose_t = np.asarray(dose, dtype=np.float64)
    mask_t = np.asarray(mask, dtype=np.float64)
    if dose_t.shape != mask_t.shape or tuple(dose_t.shape) != tuple(geometry.shape_zyx):
        raise ValueError("dose and mask must match geometry.shape_zyx")
    if not (np.isfinite(dose_t).all() and np.isfinite(mask_t).all()):
        raise ValueError("dose and mask must be finite")
    support = mask_t > 0
    if not np.any(support):
        raise ValueError("organ support is empty")
    zyx = np.argwhere(support)
    index_xyz = np.column_stack((zyx[:, 2], zyx[:, 1], zyx[:, 0])).astype(np.float64)
    spacing = np.asarray(geometry.spacing_xyz_mm, dtype=np.float64)
    origin = np.asarray(geometry.origin_xyz_mm, dtype=np.float64)
    direction = np.asarray(geometry.direction_xyz, dtype=np.float64)
    xyz = (index_xyz * spacing) @ direction.T + origin
    return xyz, dose_t[support]


def subsample_points(
    xyz: np.ndarray,
    dose: np.ndarray,
    *,
    max_points: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic spatial stride subsample; never selects by dose."""
    del seed  # accepted for a stable API; sampling is index-stride, not RNG.
    points = np.asarray(xyz)
    values = np.asarray(dose)
    if points.shape[0] != values.shape[0]:
        raise ValueError("xyz and dose length must match")
    if max_points <= 0:
        raise ValueError("max_points must be positive")
    n = int(points.shape[0])
    if n <= max_points:
        return points, values
    stride = int(np.ceil(n / max_points))
    index = np.arange(0, n, stride, dtype=np.int64)[:max_points]
    return points[index], values[index]


def _xyz_bounds(xyz: np.ndarray) -> tuple[float, float, float, float, float, float]:
    return (
        float(xyz[:, 0].min()),
        float(xyz[:, 0].max()),
        float(xyz[:, 1].min()),
        float(xyz[:, 1].max()),
        float(xyz[:, 2].min()),
        float(xyz[:, 2].max()),
    )


def _set_equal_lps_aspect(ax, bounds: tuple[float, float, float, float, float, float]) -> None:
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_zlim(zmin, zmax)
    spans = (max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6), max(zmax - zmin, 1e-6))
    ax.set_box_aspect(spans)
    ax.view_init(elev=_VIEW_ELEV, azim=_VIEW_AZIM)


def write_organ_dose_gallery(
    *,
    output_dir: str | Path,
    organ: str,
    original_dose: np.ndarray,
    stage1_dose: np.ndarray,
    stage2_dose: np.ndarray,
    mask_c1: np.ndarray,
    mask_c2: np.ndarray,
    geometry_c1: SpatialGeometry,
    geometry_c2: SpatialGeometry,
    case_id: str,
    mode: str,
    max_points: int = _DEFAULT_MAX_POINTS,
    absolute_dose_scale_gy: Sequence[float],
    **_ignored: Any,
) -> dict[str, Any]:
    """Write a 3-panel organ-ROI physical LPS dose scatter for Original/Stage-1/Stage-2."""
    original_xyz, original_values = organ_roi_physical_points(original_dose, mask_c1, geometry_c1)
    stage1_xyz, stage1_values = organ_roi_physical_points(stage1_dose, mask_c2, geometry_c2)
    stage2_xyz, stage2_values = organ_roi_physical_points(stage2_dose, mask_c2, geometry_c2)
    all_values = [original_values, stage1_values, stage2_values]
    clouds = [
        subsample_points(original_xyz, original_values, max_points=max_points),
        subsample_points(stage1_xyz, stage1_values, max_points=max_points),
        subsample_points(stage2_xyz, stage2_values, max_points=max_points),
    ]
    vmin, vmax = (float(absolute_dose_scale_gy[0]), float(absolute_dose_scale_gy[1]))
    if not np.isfinite([vmin, vmax]).all() or vmin >= vmax:
        raise ValueError("absolute_dose_scale_gy must contain two finite increasing bounds")
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)

    organ_dir = Path(output_dir) / "evaluation" / "dose_3d" / organ
    organ_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15.5, 5.2))
    for index, ((title, _), (xyz, values)) in enumerate(zip(_PANEL_SPECS, clouds), start=1):
        ax = fig.add_subplot(1, 3, index, projection="3d")
        ax.scatter(
            xyz[:, 0],
            xyz[:, 1],
            xyz[:, 2],
            c=values,
            cmap=_DOSE_CMAP,
            norm=norm,
            s=4,
            linewidths=0,
            depthshade=False,
        )
        ax.set_title(title)
        ax.set_xlabel("LPS X (mm)")
        ax.set_ylabel("LPS Y (mm)")
        ax.set_zlabel("LPS Z (mm)")
        _set_equal_lps_aspect(ax, _xyz_bounds(xyz))
    fig.suptitle(f"{case_id} | {mode} | {organ}")
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=_DOSE_CMAP), ax=fig.axes, fraction=0.02, pad=0.04)
    colorbar.set_label("Dose (Gy)")
    fig.subplots_adjust(left=0.04, right=0.90, top=0.86, bottom=0.08, wspace=0.12)
    figure_path = organ_dir / "dose_3d_distribution.png"
    fig.savefig(figure_path, dpi=140)
    plt.close(fig)

    stats = organ_dose_difference_stats(stage2_dose, stage1_dose, mask_c2)
    return {
        "organ": organ,
        "figures": [figure_path.name],
        "difference_stats": stats,
        "dose_scale_gy": {"vmin": vmin, "vmax": vmax},
        "visualization_clipping": {
            label: clipping_summary(values, (vmin, vmax))
            for label, values in zip(("original_c1", "stage1_on_c2", "stage2_on_c2"), all_values)
        },
        "coordinate_system": "LPS",
        "n_points_displayed": {
            "original_c1": int(clouds[0][0].shape[0]),
            "stage1_on_c2": int(clouds[1][0].shape[0]),
            "stage2_on_c2": int(clouds[2][0].shape[0]),
        },
        "n_roi_voxels": {
            "original_c1": int(original_xyz.shape[0]),
            "stage1_on_c2": int(stage1_xyz.shape[0]),
            "stage2_on_c2": int(stage2_xyz.shape[0]),
        },
    }
