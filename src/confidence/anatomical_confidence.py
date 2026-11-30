from __future__ import annotations
from typing import Any
import torch
from src.stage1.geometry import SpatialGeometry, same_grid
from .gradients import physical_gradient, robust_normalize_gradient
from .intensity import high_hu_confidence
from .lncc_map import local_lncc
from .support import combine_coverage
from .types import ConfidenceConfig, FrozenConfidenceMaps


def _tensor(value, *, dtype=torch.float64):
    if hasattr(value, "data") and hasattr(value, "geometry"): value = value.data
    if isinstance(value, torch.Tensor):
        if torch.is_complex(value): raise ValueError("confidence inputs must be real-valued")
        return value.to(dtype=dtype)
    tensor = torch.as_tensor(value)
    if torch.is_complex(tensor): raise ValueError("confidence inputs must be real-valued")
    return tensor.to(dtype=dtype)


def _validate_scalar(name: str, value: torch.Tensor, geometry: SpatialGeometry) -> None:
    if value.ndim != 3 or tuple(value.shape) != geometry.shape_zyx: raise ValueError(f"{name} must match exact C2 geometry")
    if not torch.isfinite(value).all(): raise ValueError(f"{name} must be finite")


def build_frozen_confidence(*, I_RS, I2, C_I_RS, C_D_RS, geometry: SpatialGeometry, config: ConfidenceConfig) -> FrozenConfidenceMaps:
    """Build deterministic frozen confidence maps from selected Stage-1 fields only."""
    if not isinstance(config, ConfidenceConfig): raise TypeError("config must be an explicit ConfidenceConfig")
    if not isinstance(geometry, SpatialGeometry): raise TypeError("geometry must be SpatialGeometry")
    for name, value in (("I_RS", I_RS), ("I2", I2), ("C_I_RS", C_I_RS), ("C_D_RS", C_D_RS)):
        value_geometry = getattr(value, "geometry", None)
        if value_geometry is not None and not same_grid(value_geometry, geometry):
            raise ValueError(f"{name} geometry does not match requested confidence geometry")
    i_rs, i2, ci, cd = _tensor(I_RS), _tensor(I2), _tensor(C_I_RS), _tensor(C_D_RS)
    for name, value in (("I_RS", i_rs), ("I2", i2), ("C_I_RS", ci), ("C_D_RS", cd)): _validate_scalar(name, value, geometry)
    c_safe=combine_coverage(ci,cd,geometry); rs_grad=physical_gradient(i_rs,geometry,valid=ci>0); fixed_grad=physical_gradient(i2,geometry)
    g_rs,q_rs,n_rs=robust_normalize_gradient(rs_grad.magnitude,rs_grad.valid,config.gradient_scale_percentile); g_2,q_2,n_2=robust_normalize_gradient(fixed_grad.magnitude,fixed_grad.valid,config.gradient_scale_percentile)
    g_i=torch.sqrt(torch.clamp(g_rs*g_2,0,1)); h_rs=high_hu_confidence(i_rs,config,valid=ci>0); h_2=high_hu_confidence(i2,config); h_i=torch.sqrt(torch.clamp(h_rs*h_2,0,1)); f_ct=torch.clamp(1-(1-g_i)*(1-h_i),0,1)
    lncc=local_lncc(i_rs,i2,ci,geometry,config); c_a=torch.clamp(c_safe*f_ct*torch.pow(torch.clamp(lncc.S_I,0,1),config.eta),0,1); w_ct=torch.clamp(c_safe*(config.c_CT+(1-config.c_CT)*c_a),0,1); w_keep=torch.clamp(c_safe*(config.c_keep+(1-config.c_keep)*c_a),0,1)
    metadata={"gradient_scale_percentile":config.gradient_scale_percentile,"q_g_RS":q_rs,"q_g_2":q_2,"gradient_valid_count_RS":n_rs,"gradient_valid_count_2":n_2,"hu_clip_low":config.hu_clip_low,"hu_clip_high":config.hu_clip_high,"high_hu_low":config.high_hu_low,"high_hu_high":config.high_hu_high,"confidence_lncc_radius_mm":config.confidence_lncc_radius_mm,"radius_vox_xyz":lncc.radius_vox_xyz,"kernel_size_zyx":lncc.kernel_size_zyx,"effective_half_width_xyz_mm":lncc.effective_half_width_xyz_mm,"lncc_epsilon":config.lncc_epsilon,"lncc_variance_epsilon":config.lncc_variance_epsilon,"lncc_support_threshold":config.lncc_min_support_fraction,"eta":config.eta,"c_CT":config.c_CT,"c_keep":config.c_keep}
    return FrozenConfidenceMaps(c_safe,g_rs,g_2,g_i,rs_grad.valid.to(torch.float64),h_rs,h_2,h_i,f_ct,lncc.LNCC_I,lncc.C_LNCC.to(torch.float64),lncc.support_fraction,lncc.S_I,c_a,w_ct,w_keep,metadata)

