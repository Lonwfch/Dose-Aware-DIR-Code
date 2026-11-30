"""EvaluationContext loader for completed Stage-2 runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from src.evaluation.dvh_comparison import (
    _as_array,
    _geometry,
    _stage2_warped_dose,
    resolve_evaluation_organs,
    warp_stage2_scalar_field,
)
from src.evaluation.organ_volume import stage2_warped_mask
from src.stage1.geometry import SpatialGeometry

__all__ = ["EvaluationContext", "build_evaluation_context"]


@dataclass(frozen=True)
class EvaluationContext:
    case_id: str
    mode: str
    organs: tuple[str, ...]
    geometry_c1: SpatialGeometry
    geometry_c2: SpatialGeometry
    original_dose: np.ndarray
    stage1_dose: np.ndarray
    stage2_dose: np.ndarray
    masks_c1: Mapping[str, np.ndarray]
    masks_c2: Mapping[str, np.ndarray]
    masks_rs: Mapping[str, np.ndarray]
    masks_stage2: Mapping[str, np.ndarray]
    ct_c2: np.ndarray | None = None
    stage1_dose_support: np.ndarray | None = None
    stage2_dose_support: np.ndarray | None = None


def build_evaluation_context(
    inputs: Any,
    result: Any,
    organs: Sequence[str] | None = None,
) -> EvaluationContext:
    if getattr(result, "status", None) != "completed":
        raise ValueError(f"status={getattr(result, 'status', None)}")
    selected = resolve_evaluation_organs(inputs, organs)
    if not selected:
        raise ValueError("no evaluation organs")

    d1 = _as_array(getattr(inputs, "D1"))
    d_rs = _as_array(getattr(inputs, "D_RS"))
    geometry_c1 = _geometry(getattr(inputs, "D1"))
    geometry_c2 = _geometry(getattr(inputs, "D_RS"))
    phi = getattr(result, "final_delta_phi", None)
    if phi is None:
        raise ValueError("final residual transform unavailable")
    transform_validity = getattr(result, "final_transform_validity", None)
    phi_tensor = torch.as_tensor(phi)
    validity_tensor = None if transform_validity is None else torch.as_tensor(transform_validity)
    stage2_dose = _stage2_warped_dose(
        torch.as_tensor(d_rs, dtype=torch.float64),
        geometry_c2,
        phi_tensor,
        validity_tensor,
    ).numpy()

    support_value = getattr(inputs, "C_D_RS", None)
    stage1_dose_support = None if support_value is None else _as_array(support_value)
    stage2_dose_support = None
    if stage1_dose_support is not None:
        stage2_dose_support = warp_stage2_scalar_field(
            torch.as_tensor(stage1_dose_support, dtype=torch.float64),
            geometry_c2,
            phi_tensor,
            validity_tensor,
        ).numpy()

    masks_c1 = {name: _as_array(getattr(inputs, "M1")[name]) for name in selected}
    masks_c2 = {name: _as_array(getattr(inputs, "M2")[name]) for name in selected}
    m_rs = getattr(inputs, "M_RS", None) or {}
    missing_rs = [name for name in selected if name not in m_rs]
    if missing_rs:
        raise ValueError("missing M_RS organs: " + ", ".join(missing_rs))
    masks_rs = {name: _as_array(m_rs[name]) for name in selected}
    masks_stage2 = {
        name: stage2_warped_mask(masks_rs[name], geometry_c2, phi_tensor, validity_tensor)
        for name in selected
    }
    ct_c2 = None
    if getattr(inputs, "I2", None) is not None:
        try:
            ct_c2 = _as_array(getattr(inputs, "I2"))
        except ValueError:
            ct_c2 = None

    case_id = getattr(inputs, "case_id", None)
    if case_id is None and isinstance(getattr(result, "provenance", None), Mapping):
        case_id = result.provenance.get("case_id")
    if case_id is None:
        case_id = "unknown"

    return EvaluationContext(
        case_id=str(case_id),
        mode=str(getattr(result, "mode", "unknown")),
        organs=tuple(selected),
        geometry_c1=geometry_c1,
        geometry_c2=geometry_c2,
        original_dose=d1,
        stage1_dose=d_rs,
        stage2_dose=np.asarray(stage2_dose, dtype=np.float64),
        masks_c1=masks_c1,
        masks_c2=masks_c2,
        masks_rs=masks_rs,
        masks_stage2=masks_stage2,
        ct_c2=ct_c2,
        stage1_dose_support=stage1_dose_support,
        stage2_dose_support=None if stage2_dose_support is None else np.asarray(stage2_dose_support, dtype=np.float64),
    )
