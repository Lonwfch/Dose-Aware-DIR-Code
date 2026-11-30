"""Dose-pair and geometry-pair definitions for spatial analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.stage1.geometry import SpatialGeometry

PAIR_IDS = ("c1_vs_stage1", "c1_vs_stage2", "stage1_vs_stage2")
MASK_VIEW_IDS = ("target_roi", "warped_source_roi")


@dataclass(frozen=True)
class KaichenPairSpec:
    pair_id: str
    mask_view: str
    organ: str
    reference_label: str
    mapped_label: str
    reference_dose: np.ndarray
    mapped_dose: np.ndarray
    reference_mask: np.ndarray
    mapped_mask: np.ndarray
    reference_geometry: SpatialGeometry
    mapped_geometry: SpatialGeometry
    reference_mask_name: str
    mapped_mask_name: str
    reference_dose_support: np.ndarray | None
    mapped_dose_support: np.ndarray | None


@dataclass(frozen=True)
class KaichenGeometrySpec:
    pair_id: str
    organ: str
    query_mask: np.ndarray
    target_mask: np.ndarray
    query_geometry: SpatialGeometry
    target_geometry: SpatialGeometry
    transform_mode: str


def build_kaichen_pair_specs(
    *,
    organ: str,
    original_dose: np.ndarray,
    stage1_dose: np.ndarray,
    stage2_dose: np.ndarray,
    mask_c1: np.ndarray,
    mask_c2: np.ndarray,
    mask_rs: np.ndarray,
    mask_final: np.ndarray,
    geometry_c1: SpatialGeometry,
    geometry_c2: SpatialGeometry,
    support_original: np.ndarray | None,
    support_stage1: np.ndarray | None,
    support_stage2: np.ndarray | None,
) -> dict[str, dict[str, KaichenPairSpec]]:
    """Build the six explicit dose/mask-view comparisons for one organ."""
    values: dict[str, tuple[Any, ...]] = {
        "c1_vs_stage1": (
            "Original C1", "Stage-1", original_dose, stage1_dose,
            support_original, support_stage1,
        ),
        "c1_vs_stage2": (
            "Original C1", "Stage-2", original_dose, stage2_dose,
            support_original, support_stage2,
        ),
        "stage1_vs_stage2": (
            "Stage-1", "Stage-2", stage1_dose, stage2_dose,
            support_stage1, support_stage2,
        ),
    }
    masks: dict[str, dict[str, tuple[np.ndarray, str, str, SpatialGeometry]]] = {
        "target_roi": {
            "c1_vs_stage1": (mask_c1, mask_c2, "M1", "M2"),
            "c1_vs_stage2": (mask_c1, mask_c2, "M1", "M2"),
            "stage1_vs_stage2": (mask_c2, mask_c2, "M2", "M2"),
        },
        "warped_source_roi": {
            "c1_vs_stage1": (mask_c1, mask_rs, "M1", "M_RS"),
            "c1_vs_stage2": (mask_c1, mask_final, "M1", "M_final"),
            "stage1_vs_stage2": (mask_rs, mask_final, "M_RS", "M_final"),
        },
    }
    specs: dict[str, dict[str, KaichenPairSpec]] = {}
    for pair_id in PAIR_IDS:
        ref_label, mapped_label, ref_dose, mapped_dose, ref_support, mapped_support = values[pair_id]
        specs[pair_id] = {}
        for mask_view in MASK_VIEW_IDS:
            ref_mask, mapped_mask, ref_mask_name, mapped_mask_name = masks[mask_view][pair_id]
            ref_geometry = geometry_c1 if ref_mask_name == "M1" else geometry_c2
            mapped_geometry = geometry_c1 if mapped_mask_name == "M1" else geometry_c2
            specs[pair_id][mask_view] = KaichenPairSpec(
                pair_id=pair_id,
                mask_view=mask_view,
                organ=organ,
                reference_label=ref_label,
                mapped_label=mapped_label,
                reference_dose=np.asarray(ref_dose, dtype=np.float64),
                mapped_dose=np.asarray(mapped_dose, dtype=np.float64),
                reference_mask=np.asarray(ref_mask, dtype=np.float64),
                mapped_mask=np.asarray(mapped_mask, dtype=np.float64),
                reference_geometry=ref_geometry,
                mapped_geometry=mapped_geometry,
                reference_mask_name=ref_mask_name,
                mapped_mask_name=mapped_mask_name,
                reference_dose_support=None if ref_support is None else np.asarray(ref_support, dtype=np.float64),
                mapped_dose_support=None if mapped_support is None else np.asarray(mapped_support, dtype=np.float64),
            )
    return specs


def build_kaichen_geometry_specs(
    *,
    organ: str,
    mask_c1: np.ndarray,
    mask_c2: np.ndarray,
    mask_rs: np.ndarray,
    mask_final: np.ndarray,
    geometry_c1: SpatialGeometry,
    geometry_c2: SpatialGeometry,
) -> dict[str, KaichenGeometrySpec]:
    """Build pair-specific containment query/target geometry definitions."""
    return {
        "c1_vs_stage1": KaichenGeometrySpec(
            "c1_vs_stage1", organ, np.asarray(mask_c2), np.asarray(mask_c1),
            geometry_c2, geometry_c1, "phi_rs",
        ),
        "c1_vs_stage2": KaichenGeometrySpec(
            "c1_vs_stage2", organ, np.asarray(mask_c2), np.asarray(mask_c1),
            geometry_c2, geometry_c1, "phi_rs_o_delta_phi",
        ),
        "stage1_vs_stage2": KaichenGeometrySpec(
            "stage1_vs_stage2", organ, np.asarray(mask_final), np.asarray(mask_rs),
            geometry_c2, geometry_c2, "delta_phi",
        ),
    }
