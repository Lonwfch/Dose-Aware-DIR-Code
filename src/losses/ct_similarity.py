from __future__ import annotations
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F
from src.stage2.lazy_context import Stage2FieldRequirements
from torch.utils.checkpoint import checkpoint
from src.stage1.geometry import SpatialGeometry
from src.stage2.chunking import plan_spatial_chunks
from .objective import LossResult

CT_CHUNK_Z: int | None = None

@dataclass(frozen=True)
class CTLossConfig:
    ct_lncc_radius_mm: float
    ct_lncc_min_support_fraction: float
    ct_lncc_epsilon: float
    ct_lncc_variance_epsilon: float
    def __post_init__(self):
        values = (self.ct_lncc_radius_mm, self.ct_lncc_min_support_fraction, self.ct_lncc_epsilon, self.ct_lncc_variance_epsilon)
        if any(isinstance(value, bool) or not math.isfinite(float(value)) for value in values): raise ValueError("CT-LNCC configuration must be finite")
        if self.ct_lncc_radius_mm <= 0: raise ValueError("ct_lncc_radius_mm must be positive")
        if not 0 < self.ct_lncc_min_support_fraction <= 1: raise ValueError("ct_lncc_min_support_fraction must be in (0,1]")
        if self.ct_lncc_epsilon <= 0 or self.ct_lncc_variance_epsilon <= 0: raise ValueError("CT-LNCC epsilons must be positive")

def resolve_ct_kernel(config, geometry):
    radius_xyz = tuple(int(math.floor(config.ct_lncc_radius_mm / spacing + 0.5)) for spacing in geometry.spacing_xyz_mm); kernel_xyz = tuple(2 * radius + 1 for radius in radius_xyz)
    return radius_xyz, (kernel_xyz[2], kernel_xyz[1], kernel_xyz[0])

def _box_filter3d(value: torch.Tensor, kernel_zyx: tuple[int, int, int]) -> torch.Tensor:
    """Apply an all-ones 3-D box filter as separable 1-D convolutions."""
    if value.ndim != 3:
        raise ValueError("box-filter input must be 3-D")
    out = value[None, None]
    for axis, width in enumerate(kernel_zyx):
        shape = [1, 1, 1]
        shape[axis] = int(width)
        kernel = torch.ones((1, 1, *shape), dtype=value.dtype, device=value.device)
        padding = [0, 0, 0]
        padding[axis] = int(width) // 2
        out = F.conv3d(out, kernel, padding=tuple(padding))
    return out[0, 0]

class ConfidenceWeightedCTLoss(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self._chunk_plans = {}
    def stage2_requirements(self):
        return Stage2FieldRequirements(
            fixed_fields=frozenset({"I2"}),
            moving_fields=frozenset({"I_RS"}),
            host_moving_fields=frozenset({"I_RS"}),
            confidence_fields=frozenset({"W_CT", "C_safe"}),
            host_fixed_fields=frozenset({"I2"}),
            host_confidence_fields=frozenset({"W_CT", "C_safe"}),
        )

    def stage2_inputs(self, provider):
        _radius_xyz, kernel_zyx = resolve_ct_kernel(self.config, provider.geometry)
        if hasattr(provider, "moving_chunks"):
            return {"I_final_chunks": provider.moving_chunks(("I_RS",), halo_z=kernel_zyx[0] // 2, crop_to_core=False), "I2": provider.fixed("I2"), "W_CT": provider.confidence("W_CT"), "C_safe": provider.confidence("C_safe"), "geometry": provider.geometry}
        return {"I_final": provider.moving("I_RS"), "I2": provider.fixed("I2"), "W_CT": provider.confidence("W_CT"), "C_safe": provider.confidence("C_safe"), "geometry": provider.geometry}
    def _forward_chunked(self, I_final_chunks, I2, W_CT, C_safe, geometry):
        radius_xyz, kernel_zyx = resolve_ct_kernel(self.config, geometry)
        nominal = float(math.prod(kernel_zyx))
        # The global means are accumulated from the same exact halo stream;
        # retaining only scalar accumulators avoids a full transformed CT
        # allocation while preserving the LNCC definition.
        total = None
        count = 0
        for core, halo, fields, _validity in I_final_chunks:
            a = fields["I_RS"]
            lo, hi = halo.start, halo.stop
            offset, length = core.start - lo, core.stop - core.start
            a_core = a[offset:offset + length]
            total = a_core.sum() if total is None else total + a_core.sum()
            count += int(a_core.numel())
        if total is None or count == 0:
            raise ValueError("moving CT stream was empty")
        global_a = total / float(count)
        global_b = I2.mean().to(device=global_a.device, dtype=global_a.dtype)
        numerator = global_a.new_zeros(()); denominator = global_a.new_zeros(())
        support_ineligible_count = variance_degenerate_count = active_count = 0
        planner = getattr(I_final_chunks, "_plan", None)
        for core, halo, fields, _validity in I_final_chunks:
            a = fields["I_RS"]
            lo, hi = halo.start, halo.stop
            offset, length = core.start - lo, core.stop - core.start
            b = I2[lo:hi].to(device=a.device, dtype=a.dtype)
            w = W_CT[lo:hi].to(device=a.device, dtype=a.dtype)
            c = C_safe[lo:hi].to(device=a.device, dtype=a.dtype)
            def box(value):
                return _box_filter3d(value, kernel_zyx)[offset:offset + length]
            sum_w = box(w); local_denominator = sum_w + self.config.ct_lncc_epsilon
            mean_a = box(w * a) / local_denominator; mean_b = box(w * b) / local_denominator
            centered_a = a - global_a; centered_b = b - global_b
            shift_a = mean_a - global_a; shift_b = mean_b - global_b
            var_a = (box(w * centered_a.square()) / local_denominator - shift_a.square()).clamp_min(0)
            var_b = (box(w * centered_b.square()) / local_denominator - shift_b.square()).clamp_min(0)
            covariance = box(w * centered_a * centered_b) / local_denominator - shift_a * shift_b
            center = slice(offset, offset + length); center_c = c[center]; center_w = w[center]
            support_fraction = box(c) / nominal
            support_eligible = (center_c > 0) & (support_fraction >= self.config.ct_lncc_min_support_fraction)
            variance_degenerate = support_eligible & ((var_a <= self.config.ct_lncc_variance_epsilon) | (var_b <= self.config.ct_lncc_variance_epsilon))
            active = support_eligible & ~variance_degenerate
            rho = (covariance / torch.sqrt((var_a + self.config.ct_lncc_epsilon) * (var_b + self.config.ct_lncc_epsilon))).clamp(-1.0, 1.0)
            center_weight = center_w * active.to(w.dtype)
            numerator = numerator + (center_weight * ((1.0 - rho) / 2.0)).sum()
            denominator = denominator + center_weight.sum()
            support_ineligible_count += int((~support_eligible).sum().detach().item())
            variance_degenerate_count += int(variance_degenerate.sum().detach().item())
            active_count += int(active.sum().detach().item())
        scalar = numerator / (denominator + self.config.ct_lncc_epsilon)
        if active_count == 0:
            scalar = global_a.sum() * 0.0
        diagnostics = {"support_ineligible_center_count": support_ineligible_count, "variance_degenerate_center_count": variance_degenerate_count, "active_ct_center_count": active_count, "active_ct_center_fraction": float(active_count / (count or 1)), "no_active_ct_support": active_count == 0, "radius_vox_xyz": radius_xyz, "kernel_size_zyx": kernel_zyx, "effective_half_width_xyz_mm": tuple(radius * spacing for radius, spacing in zip(radius_xyz, geometry.spacing_xyz_mm)), "chunk_z": getattr(planner, "chunk_z", None)}
        return LossResult(scalar, diagnostics)
    def forward(self, I_final=None, I2=None, W_CT=None, C_safe=None, geometry=None, I_final_chunks=None):
        if I_final_chunks is not None:
            return self._forward_chunked(I_final_chunks, I2, W_CT, C_safe, geometry)
        tensors = (I_final, I2, W_CT, C_safe)
        if not all(isinstance(value, torch.Tensor) for value in tensors):
            raise TypeError("CT loss inputs must be tensors")
        if any(value.ndim != 3 for value in tensors) or any(value.shape != I_final.shape for value in tensors):
            raise ValueError("CT loss inputs must be matching 3-D tensors")
        if tuple(I_final.shape) != geometry.shape_zyx:
            raise ValueError("CT loss tensors must match geometry")
        if not all(torch.isfinite(value).all() for value in tensors):
            raise ValueError("CT loss inputs must be finite")
        if bool((W_CT < 0).any()) or bool((W_CT > 1).any()) or bool((C_safe < 0).any()) or bool((C_safe > 1).any()):
            raise ValueError("CT weights/support must be in [0,1]")
        I2 = I2.detach()
        W_CT = W_CT.detach()
        C_safe = C_safe.detach()
        radius_xyz, kernel_zyx = resolve_ct_kernel(self.config, geometry)
        global_a = I_final.mean()
        global_b = I2.mean().to(device=I_final.device, dtype=I_final.dtype)
        nominal = float(math.prod(kernel_zyx))
        plan_key = (tuple(I_final.shape), str(I_final.dtype), str(I_final.device), kernel_zyx, CT_CHUNK_Z)
        planner = self._chunk_plans.get(plan_key)
        if planner is None:
            planner = plan_spatial_chunks(
                tuple(I_final.shape), dtype=I_final.dtype, device=I_final.device,
                fields=4, halo_z=kernel_zyx[0] // 2, max_chunk_z=CT_CHUNK_Z,
            )
            self._chunk_plans[plan_key] = planner
        numerator = I_final.new_zeros(())
        denominator = I_final.new_zeros(())
        support_ineligible_count = 0
        variance_degenerate_count = 0
        active_count = 0

        for start_z in range(0, I_final.shape[0], planner.chunk_z):
            end_z = min(I_final.shape[0], start_z + planner.chunk_z)
            halo = kernel_zyx[0] // 2
            lo = max(0, start_z - halo)
            hi = min(I_final.shape[0], end_z + halo)
            offset = start_z - lo
            length = end_z - start_z
            a_slab = I_final[lo:hi]
            b_slab = I2[lo:hi].to(device=I_final.device, dtype=I_final.dtype)
            w_slab = W_CT[lo:hi].to(device=I_final.device, dtype=I_final.dtype)
            c_slab = C_safe[lo:hi].to(device=I_final.device, dtype=I_final.dtype)

            def chunk_value(a, b, w, c, _offset=offset, _length=length, _kernel=kernel_zyx):
                def box(value):
                    filtered = _box_filter3d(value, _kernel)
                    return filtered[_offset:_offset + _length]

                sum_w = box(w)
                local_denominator = sum_w + self.config.ct_lncc_epsilon
                mean_a = box(w * a) / local_denominator
                mean_b = box(w * b) / local_denominator
                centered_a = a - global_a
                centered_b = b - global_b
                shift_a = mean_a - global_a
                shift_b = mean_b - global_b
                var_a = (box(w * centered_a.square()) / local_denominator - shift_a.square()).clamp_min(0)
                var_b = (box(w * centered_b.square()) / local_denominator - shift_b.square()).clamp_min(0)
                covariance = box(w * centered_a * centered_b) / local_denominator - shift_a * shift_b
                center = slice(_offset, _offset + _length)
                center_c = c[center]
                center_w = w[center]
                support_fraction = box(c) / nominal
                support_eligible = (center_c > 0) & (support_fraction >= self.config.ct_lncc_min_support_fraction)
                variance_degenerate = support_eligible & (
                    (var_a <= self.config.ct_lncc_variance_epsilon)
                    | (var_b <= self.config.ct_lncc_variance_epsilon)
                )
                active = support_eligible & ~variance_degenerate
                rho = (covariance / torch.sqrt(
                    (var_a + self.config.ct_lncc_epsilon)
                    * (var_b + self.config.ct_lncc_epsilon)
                )).clamp(-1.0, 1.0)
                local_loss = (1.0 - rho) / 2.0
                center_weight = center_w * active.to(w.dtype)
                return torch.stack((
                    (center_weight * local_loss).sum(),
                    center_weight.sum(),
                    (~support_eligible).sum().to(a.dtype),
                    variance_degenerate.sum().to(a.dtype),
                    active.sum().to(a.dtype),
                ))

            if I_final.requires_grad:
                chunk_result = checkpoint(chunk_value, a_slab, b_slab, w_slab, c_slab, use_reentrant=False)
            else:
                chunk_result = chunk_value(a_slab, b_slab, w_slab, c_slab)
            numerator = numerator + chunk_result[0]
            denominator = denominator + chunk_result[1]
            support_ineligible_count += int(chunk_result[2].detach().item())
            variance_degenerate_count += int(chunk_result[3].detach().item())
            active_count += int(chunk_result[4].detach().item())

        scalar = numerator / (denominator + self.config.ct_lncc_epsilon)
        if active_count == 0:
            scalar = I_final.sum() * 0.0
        diagnostics = {
            "support_ineligible_center_count": support_ineligible_count,
            "variance_degenerate_center_count": variance_degenerate_count,
            "active_ct_center_count": active_count,
            "active_ct_center_fraction": float(active_count / I_final.numel()),
            "no_active_ct_support": active_count == 0,
            "radius_vox_xyz": radius_xyz,
            "kernel_size_zyx": kernel_zyx,
            "effective_half_width_xyz_mm": tuple(
                radius * spacing for radius, spacing in zip(radius_xyz, geometry.spacing_xyz_mm)
            ),
            "chunk_z": planner.chunk_z,
        }
        return LossResult(scalar, diagnostics)
