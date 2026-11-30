"""Transform-based geometric containment adapted to Stage-2 pull semantics."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.evaluation.kaichen_geometry import decompose_subregions, mask_occupancy_support, physical_axes
from src.evaluation.organ_volume import MASK_OCCUPANCY_THRESHOLD
from src.stage1.geometry import SpatialGeometry

__all__ = [
    "containment_tolerance_mm",
    "evaluate_containment",
    "load_phi_rs_for_case",
    "require_phi_rs",
]


def require_phi_rs(
    phi_rs: Any,
    *,
    transform_mode: str,
    context: str | None = None,
) -> Any:
    """Require a usable RayStation pull mapper for full-composition evaluation."""
    if transform_mode not in {"phi_rs", "phi_rs_o_delta_phi"}:
        raise ValueError(f"phi_RS is not required for transform_mode={transform_mode!r}")
    detail = f" ({context})" if context else ""
    if phi_rs is None:
        raise ValueError(
            f"phi_RS is required for transform_mode={transform_mode!r}{detail}; "
            "provide a valid Stage-1 RayStation deformable registration"
        )
    mapper = getattr(phi_rs, "map_points_xyz", None)
    if not callable(mapper):
        raise ValueError(
            f"phi_RS is invalid for transform_mode={transform_mode!r}{detail}; "
            "the transform must provide callable map_points_xyz"
        )
    return phi_rs


def _apply_phi_rs(points_xyz: np.ndarray, phi_rs: Any) -> tuple[np.ndarray, np.ndarray, bool]:
    mapper = getattr(phi_rs, "map_points_xyz", None)
    if not callable(mapper):
        raise ValueError("phi_RS mapper must provide callable map_points_xyz")
    mapped, valid = mapper(np.asarray(points_xyz, dtype=np.float64))
    return np.asarray(mapped, dtype=np.float64), np.asarray(valid, dtype=bool), True


def _recorded_registration_path(inputs: Any) -> Path | None:
    provenance = getattr(inputs, "provenance", None)
    manifest_provenance = getattr(provenance, "manifest_provenance", None)
    candidates: list[Any] = []
    for value in (manifest_provenance, provenance):
        if not isinstance(value, Mapping):
            continue
        candidates.append(value.get("registration_path"))
        source_paths = value.get("source_paths")
        if isinstance(source_paths, Mapping):
            candidates.append(source_paths.get("registration"))
        task1c3 = value.get("task1c3")
        if isinstance(task1c3, Mapping):
            candidates.append(task1c3.get("registration_path"))
        registration = value.get("registration")
        if isinstance(registration, Mapping):
            candidates.append(registration.get("path"))
        else:
            candidates.append(registration)
    candidates.append(getattr(inputs, "registration_path", None))
    for candidate in candidates:
        if candidate:
            path = Path(candidate).expanduser()
            manifest_path = getattr(provenance, "manifest_path", None)
            if not path.is_absolute() and manifest_path is not None:
                path = Path(manifest_path).parent / path
            return path
    return None


def load_phi_rs_for_case(case_id: str, *, inputs: Any | None = None) -> tuple[Any, str | None]:
    """Load the production RayStation pull transform for physical composition."""
    from src.stage1.dicom.registration import read_deformable_registration

    recorded_path = _recorded_registration_path(inputs) if inputs is not None else None
    if recorded_path is not None:
        if not recorded_path.is_file():
            raise FileNotFoundError(
                f"Recorded phi_RS registration path is missing for case_id={case_id}: "
                f"{recorded_path}"
            )
        try:
            transform = read_deformable_registration(recorded_path)
        except Exception as exc:
            raise ValueError(
                f"Recorded phi_RS registration is invalid for case_id={case_id}: "
                f"{recorded_path}"
            ) from exc
        return transform, str(recorded_path.resolve().as_posix())

    from src.config.paths import resolve_project_paths, validate_data_root
    from src.intake.case_selection import select_case
    from src.intake.case_source import resolve_case_source

    paths = resolve_project_paths()
    validate_data_root(paths)
    selected = select_case(data_root=paths.data_root, case_id=str(case_id))
    source = resolve_case_source(selected.spec, paths.data_root, selected.manifest_path)
    registration = source.inputs.get("registration")
    if registration is None:
        return None, None
    registration_path = Path(registration)
    if not registration_path.is_file():
        raise FileNotFoundError(
            f"Configured phi_RS registration path is missing for case_id={case_id}: "
            f"{registration_path}"
        )
    try:
        transform = read_deformable_registration(registration_path)
    except Exception as exc:
        raise ValueError(
            f"Configured phi_RS registration is invalid for case_id={case_id}: "
            f"{registration_path}"
        ) from exc
    return transform, str(registration_path.resolve().as_posix())


def containment_tolerance_mm(geometry: SpatialGeometry, *, rule: str = "kaichen_voxel_diagonal") -> dict[str, Any]:
    spacing = np.asarray(geometry.spacing_xyz_mm, dtype=np.float64)
    if rule == "kaichen_voxel_diagonal":
        value = float(2.0 * np.linalg.norm(spacing))
        definition = "2 * sqrt(sx^2 + sy^2 + sz^2) using native C1 geometry spacing (mm)"
    else:
        raise ValueError(f"unknown containment tolerance rule: {rule}")
    return {
        "tolerance_mm": value,
        "rule": rule,
        "geometry": "native_c1",
        "spacing_xyz_mm": [float(v) for v in spacing.tolist()],
        "definition": definition,
    }


def _voxel_centers_xyz(geometry: SpatialGeometry) -> np.ndarray:
    z, y, x = geometry.shape_zyx
    spacing = np.asarray(geometry.spacing_xyz_mm, dtype=np.float64)
    origin = np.asarray(geometry.origin_xyz_mm, dtype=np.float64)
    direction = np.asarray(geometry.direction_xyz, dtype=np.float64)
    zz, yy, xx = np.meshgrid(
        np.arange(z, dtype=np.float64),
        np.arange(y, dtype=np.float64),
        np.arange(x, dtype=np.float64),
        indexing="ij",
    )
    index_xyz = np.stack((xx, yy, zz), axis=-1)
    return (index_xyz * spacing) @ direction.T + origin


def _nearest_distance(query_xyz: np.ndarray, target_xyz: np.ndarray) -> np.ndarray:
    if target_xyz.size == 0:
        return np.full(query_xyz.shape[0], np.inf, dtype=np.float64)
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(target_xyz, dtype=np.float64))
    distances, _ = tree.query(np.asarray(query_xyz, dtype=np.float64), k=1, workers=-1)
    return np.asarray(distances, dtype=np.float64)


def evaluate_containment(
    *,
    query_mask_c2: np.ndarray,
    target_mask_c1: np.ndarray,
    geometry_c2: SpatialGeometry,
    geometry_c1: SpatialGeometry,
    phi_final_xyz_mm: torch.Tensor,
    transform_validity: torch.Tensor | None,
    axial_levels: int,
    angular_sectors: int,
    occupancy_threshold: float = MASK_OCCUPANCY_THRESHOLD,
    tolerance_rule: str = "kaichen_voxel_diagonal",
    phi_rs: Any = None,
    stage: str = "stage2",
) -> dict[str, Any]:
    """Map native C2 organ points through the physical pull transform into native C1.

    Stage-2 uses ``phi_final = phi_RS(delta_phi(x))``. ``phi_final_xyz_mm`` is the
    stored residual pull ``delta_phi : Omega2 -> Omega2``. When ``phi_rs`` is
    provided it is applied to those mapped Omega2 points. Additive DVF shortcuts
    are not used.
    """
    if phi_final_xyz_mm.ndim != 5 or phi_final_xyz_mm.shape[-1] != 3:
        raise ValueError("phi_final must have shape N,Z,Y,X,3")
    stage_name = str(stage).lower()
    transform_mode = "phi_rs" if stage_name == "stage1" else "phi_rs_o_delta_phi"
    phi_rs = require_phi_rs(phi_rs, transform_mode=transform_mode)
    phi = phi_final_xyz_mm[0].detach().cpu().numpy()
    query_support = mask_occupancy_support(query_mask_c2, threshold=occupancy_threshold)
    target_support = mask_occupancy_support(target_mask_c1, threshold=occupancy_threshold)
    if not np.any(query_support):
        raise ValueError("query organ support is empty")
    if not np.any(target_support):
        raise ValueError("target organ support is empty")

    tol_info = containment_tolerance_mm(geometry_c1, rule=tolerance_rule)
    tolerance = float(tol_info["tolerance_mm"])
    target_xyz = _voxel_centers_xyz(geometry_c1)[target_support]
    zyx = np.argwhere(query_support)
    query_xyz = _voxel_centers_xyz(geometry_c2)[query_support]
    if stage_name == "stage1":
        intermediate_xyz = query_xyz
        composition = "phi_RS"
        inside = np.ones(query_xyz.shape[0], dtype=bool)
        finite = np.ones(query_xyz.shape[0], dtype=bool)
    else:
        intermediate_xyz = phi[zyx[:, 0], zyx[:, 1], zyx[:, 2], :]
        composition = "phi_RS o delta_phi"
        finite = np.isfinite(intermediate_xyz).all(axis=1)
        if transform_validity is not None:
            valid = transform_validity.detach().cpu().numpy()[0].astype(bool)
            inside = valid[zyx[:, 0], zyx[:, 1], zyx[:, 2]]
        else:
            inside = np.ones(query_xyz.shape[0], dtype=bool)

    mapped_xyz, phi_rs_valid, used_phi_rs = _apply_phi_rs(intermediate_xyz, phi_rs)
    inside = inside & phi_rs_valid
    finite = finite & np.isfinite(mapped_xyz).all(axis=1)

    distances = _nearest_distance(mapped_xyz, target_xyz)
    contained = finite & inside & (distances <= tolerance)
    outside = finite & inside & ~contained

    left, post, superior = physical_axes(geometry_c2)
    decomposition = decompose_subregions(
        query_mask_c2,
        geometry_c2,
        axial_levels=axial_levels,
        angular_sectors=angular_sectors,
        threshold=occupancy_threshold,
    )
    query_axial = (query_xyz - query_xyz.mean(axis=0)) @ superior
    query_angle = np.arctan2((query_xyz - query_xyz.mean(axis=0)) @ post, (query_xyz - query_xyz.mean(axis=0)) @ left)
    mapped_axial = (mapped_xyz - query_xyz.mean(axis=0)) @ superior
    mapped_angle = np.arctan2((mapped_xyz - query_xyz.mean(axis=0)) @ post, (mapped_xyz - query_xyz.mean(axis=0)) @ left)
    axial_disp = np.abs(mapped_axial - query_axial)
    angular_disp = np.abs(((mapped_angle - query_angle + np.pi) % (2.0 * np.pi)) - np.pi) / np.pi

    per_subregion: list[dict[str, Any]] = []
    worst = None
    worst_fraction = -1.0
    query_flat_indices = (
        zyx[:, 0] * query_support.shape[1] * query_support.shape[2]
        + zyx[:, 1] * query_support.shape[2]
        + zyx[:, 2]
    )
    for key, region in decomposition["regions"].items():
        az, ang = key
        region_mask = np.isin(query_flat_indices, region["flat_indices"])
        if not np.any(region_mask):
            continue
        n_query = int(region_mask.sum())
        n_inside = int((inside[region_mask]).sum())
        n_contained = int((contained[region_mask]).sum())
        fraction = float(n_contained / n_query) if n_query else 0.0
        row = {
            "axial_level": az,
            "angular_sector": ang,
            "n_query_points": n_query,
            "n_inside_transform_support": n_inside,
            "n_contained": n_contained,
            "n_outside": int((outside[region_mask]).sum()),
            "containment_fraction": fraction,
            "mean_abs_axial_displacement": float(axial_disp[region_mask].mean()),
            "mean_angular_displacement_over_pi": float(angular_disp[region_mask].mean()),
        }
        per_subregion.append(row)
        if fraction < worst_fraction or worst is None:
            worst_fraction = fraction
            worst = {"axial_level": az, "angular_sector": ang, "containment_fraction": fraction}

    n_query = int(finite.size)
    n_inside = int(inside.sum())
    n_contained = int(contained.sum())
    return {
        "tolerance": tol_info,
        "n_query_points": n_query,
        "n_inside_transform_support": n_inside,
        "n_contained": n_contained,
        "n_outside": int(outside.sum()),
        "containment_fraction": float(n_contained / n_query) if n_query else 0.0,
        "mean_abs_axial_displacement": float(axial_disp[finite & inside].mean()) if np.any(finite & inside) else 0.0,
        "mean_angular_displacement_over_pi": float(angular_disp[finite & inside].mean()) if np.any(finite & inside) else 0.0,
        "per_subregion": per_subregion,
        "worst_containment_subregion": worst,
        "composition": composition,
        "used_phi_rs": bool(used_phi_rs),
        "additive_dvf_shortcut": False,
        "query_xyz_mm": query_xyz,
        "mapped_xyz_mm": mapped_xyz,
        "contained_mask": contained,
        "finite_mask": finite,
        "inside_transform_mask": inside,
    }
