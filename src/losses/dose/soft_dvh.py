from __future__ import annotations
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import math
import numpy as np
from types import MappingProxyType
import torch
from torch.utils.checkpoint import checkpoint
from src.stage1.geometry import SpatialGeometry, same_grid
from src.stage2.lazy_context import Stage2FieldRequirements
from src.stage2.chunking import plan_spatial_chunks
from .base import DoseLoss, DoseLossResult

COVERAGE_ROUNDOFF_TOLERANCE = 1e-6
"""Small interpolation roundoff accepted above the canonical coverage bound."""

SOFT_DVH_MODE_SCHEMA_VERSION = 1
SOFT_DVH_SUPPORTED_MODE_SCHEMA_VERSIONS = frozenset({1, 2})
SOFT_DVH_ORGAN_MODES = frozenset({
    "relative_fraction",
    "absolute_cc",
    "whole_organ_zero_proxy_cc",
})


def _dose_unit_metadata(metadata):
    """Return a truthful dose-unit label without inferring from values."""

    if isinstance(metadata, Mapping):
        unit = metadata.get("dose_unit")
        source = metadata.get("dose_unit_source")
    else:
        unit = getattr(metadata, "dose_unit", None)
        source = getattr(metadata, "dose_unit_source", None)
    if unit != "Gy":
        return None, "unknown"
    return "Gy", str(source or "explicit_metadata")


def _dose_representation_metadata(metadata, epsilon, *, mode_schema_version=SOFT_DVH_MODE_SCHEMA_VERSION, organ_modes=None, smooth_zero_extension=False):
    unit, source = _dose_unit_metadata(metadata)
    representation = {
        "name": "SoftDVHLoss",
        "target_dose_field": "D1",
        "target_roi_mask": "M1",
        "target_validity": "native ROI mask",
        "target_support": "sum(M1)",
        "prediction_dose_field": "D_final",
        "prediction_roi_mask": "M2",
        "prediction_validity": "C_D_RS",
        "prediction_support": "sum(M2*C_D_RS)",
        "normalization": {
            "curve": "weighted_numerator/(support+epsilon)",
            "dmean": "weighted_dose_sum/(support+epsilon)",
            "epsilon": float(epsilon),
        },
        "dose_unit": unit,
        "dose_unit_source": source,
    }
    if organ_modes and any(mode == "absolute_cc" for mode in organ_modes.values()):
        representation["mode_schema_version"] = int(mode_schema_version)
        representation["organ_curve_modes"] = dict(organ_modes)
        representation["normalization"]["curve"] = (
            "relative_fraction: weighted_numerator/(support+epsilon); "
            "absolute_cc: voxel_volume_cc*numerator; "
            "loss=mean(((A_pred-A_ref)/reference_organ_volume_cc)^2)"
        )
    if organ_modes and any(
        mode == "whole_organ_zero_proxy_cc" for mode in organ_modes.values()
    ):
        representation.update(
            {
                "mode_schema_version": int(mode_schema_version),
                "organ_curve_modes": dict(organ_modes),
                "target_validity": (
                    "finite native C1 dose; native-image and source mapping "
                    "guards are validated upstream"
                ),
                "target_support": "full sum(M1) at 0 Gy",
                "prediction_validity": (
                    "finite D_RS and valid residual transform mapping within M2"
                ),
                "prediction_support": "full sum(M2) at 0 Gy",
                "target_dose_availability": (
                    "native C1 dose support binary >0 for positive bins"
                ),
                "prediction_frozen_dose_availability": (
                    "frozen C_D_RS binary >0 for positive bins"
                ),
                "zero_assigned_dose_gy": 0.0,
                "dose_interpretation": (
                    "experimental zero-proxy convention; not a clinical-dose claim"
                ),
                "normalization": {
                    "curve": (
                        "whole-organ cc; bin 0 is full ROI volume; positive "
                        "bins use sigmoid curves zero-anchored at 0 Gy"
                    ),
                    "loss": "mean(((A_pred-A_ref)/reference_organ_volume_cc)^2)",
                    "epsilon": float(epsilon),
                },
            }
        )
    if smooth_zero_extension:
        representation.update({
            "model_id": "p014_smooth_zero_extension_v1",
            "target_dose_field": "original D1 on raw C1 support; E1 outside",
            "target_dose_availability": "direct source RTDOSE support R1",
            "prediction_dose_field": (
                "original residual-warped D_RS on frozen raw-supported S0; "
                "detached E_RS elsewhere"
            ),
            "prediction_raw_support": "direct RTDOSE grid after phi_RS o delta_phi",
            "prediction_gradient_domain": "frozen S0=(C_D_RS>0)&raw_R0",
            "modeled_extension_is_measured_dose": False,
            "dose_interpretation": (
                "bounded physical-mm source-dose zero extension, distinct from "
                "measured dose; not a clinical-dose claim"
            ),
        })
        representation.pop("zero_assigned_dose_gy", None)
    return representation


def _per_roi_diagnostic_entry(
    *,
    active,
    inactive_reason,
    dvh_loss,
    target_dmean,
    predicted_dmean,
    target_support,
    predicted_support,
    curve_mode=None,
    curve_unit=None,
):
    entry = {
        "active": bool(active),
        "inactive_reason": inactive_reason,
        "dvh_loss": None if dvh_loss is None else float(dvh_loss),
        "target_dmean": None if target_dmean is None else float(target_dmean),
        "predicted_dmean": None if predicted_dmean is None else float(predicted_dmean),
        "dmean_error": (
            None
            if target_dmean is None or predicted_dmean is None
            else float(predicted_dmean - target_dmean)
        ),
        "target_support": None if target_support is None else float(target_support),
        "predicted_support": None if predicted_support is None else float(predicted_support),
    }
    if curve_mode is not None and curve_unit is not None:
        entry["curve_mode"] = curve_mode
        entry["curve_unit"] = curve_unit
    return entry

@dataclass(frozen=True)
class SoftDVHConfig:
    dose_bins_gy: torch.Tensor
    temperature_per_gy: float
    organ_weights: Mapping[str, float]
    epsilon: float
    mode_schema_version: int = SOFT_DVH_MODE_SCHEMA_VERSION
    organ_modes: Mapping[str, str] = field(default_factory=dict)
    def __post_init__(self):
        bins = torch.as_tensor(self.dose_bins_gy, dtype=torch.float64).detach().clone()
        if bins.ndim != 1 or bins.numel() < 2 or not torch.isfinite(bins).all() or bool((bins < 0).any()) or not bool((bins[1:] > bins[:-1]).all()): raise ValueError("dose_bins_gy must be finite, nonnegative, strictly increasing, and contain at least two bins")
        if not math.isfinite(float(self.temperature_per_gy)) or self.temperature_per_gy <= 0: raise ValueError("temperature_per_gy must be positive and finite")
        if not math.isfinite(float(self.epsilon)) or self.epsilon <= 0: raise ValueError("epsilon must be positive and finite")
        if not isinstance(self.organ_weights, Mapping) or not any(float(value) > 0 for value in self.organ_weights.values()): raise ValueError("organ_weights must contain a positive weight")
        if (
            type(self.mode_schema_version) is not int
            or self.mode_schema_version not in SOFT_DVH_SUPPORTED_MODE_SCHEMA_VERSIONS
        ):
            raise ValueError(
                "mode_schema_version must be one of "
                f"{sorted(SOFT_DVH_SUPPORTED_MODE_SCHEMA_VERSIONS)}"
            )
        if not isinstance(self.organ_modes, Mapping):
            raise ValueError("organ_modes must be a mapping")
        clean = {}
        for organ, value in self.organ_weights.items():
            if not isinstance(organ, str) or not organ or not math.isfinite(float(value)) or float(value) < 0: raise ValueError("organ_weights must contain finite nonnegative values")
            clean[organ] = float(value)
        clean_modes = {}
        for organ, mode in self.organ_modes.items():
            if not isinstance(organ, str) or organ not in clean:
                raise ValueError(f"organ_modes keys must name a configured organ: {organ!r}")
            if not isinstance(mode, str) or mode not in SOFT_DVH_ORGAN_MODES:
                raise ValueError(
                    f"unsupported organ mode for {organ!r}: {mode!r}; "
                    f"expected one of {sorted(SOFT_DVH_ORGAN_MODES)}"
                )
            clean_modes[organ] = mode
        zero_proxy_mode = "whole_organ_zero_proxy_cc"
        if self.mode_schema_version == 1 and zero_proxy_mode in clean_modes.values():
            raise ValueError(f"{zero_proxy_mode} requires schema v2")
        if self.mode_schema_version == 2:
            if clean_modes.get("SpinalCanal") != zero_proxy_mode:
                raise ValueError(
                    "schema v2 requires organ_modes.SpinalCanal="
                    f"{zero_proxy_mode!r}"
                )
            if clean.get("SpinalCanal", 0.0) <= 0:
                raise ValueError("schema v2 requires a positive SpinalCanal weight")
            if any(
                organ != "SpinalCanal" and mode != "relative_fraction"
                for organ, mode in clean_modes.items()
            ):
                raise ValueError(
                    "schema v2 supports whole_organ_zero_proxy_cc only for "
                    "SpinalCanal; other organs must use relative_fraction"
                )
            expected_bins = torch.arange(52, dtype=torch.float64)
            if not torch.equal(bins, expected_bins):
                raise ValueError("schema v2 requires exactly 52 bins from 0 through 51 Gy")
            if float(self.temperature_per_gy) != 2.0:
                raise ValueError("schema v2 requires temperature_per_gy=2.0")
        object.__setattr__(self, "dose_bins_gy", bins)
        object.__setattr__(self, "organ_weights", MappingProxyType(clean))
        object.__setattr__(self, "organ_modes", MappingProxyType(clean_modes))

    def mode_for(self, organ: str) -> str:
        return self.organ_modes.get(organ, "relative_fraction")


def _voxel_volume_cc(geometry: SpatialGeometry) -> float:
    """Physical voxel volume; the orientation determinant has unit magnitude."""
    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("dose geometries must be SpatialGeometry")
    return float(math.prod(geometry.spacing_xyz_mm) / 1000.0)

def _volume(value, geometry, name):
    tensor = torch.as_tensor(value)
    if tensor.ndim != 3 or tuple(tensor.shape) != geometry.shape_zyx: raise ValueError(f"{name} must match its geometry")
    if not torch.isfinite(tensor).all(): raise ValueError(f"{name} must be finite")
    return tensor

def _chunk_volume(value, name, *, lower=None, upper=None):
    tensor = torch.as_tensor(value)
    if tensor.ndim != 3 or any(int(n) <= 0 for n in tensor.shape):
        raise ValueError(f"{name} must be a non-empty z,y,x chunk")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    if lower is not None and bool((tensor < lower).any()):
        raise ValueError(f"{name} is below its lower bound")
    if upper is not None and bool((tensor > upper).any()):
        raise ValueError(f"{name} exceeds its upper bound")
    return tensor


def _validity_volume(value, geometry, name):
    tensor = torch.as_tensor(value)
    if tensor.ndim != 3 or tuple(tensor.shape) != geometry.shape_zyx:
        raise ValueError(f"{name} must match its geometry")
    if tensor.is_floating_point() and not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    if tensor.dtype != torch.bool and bool(((tensor != 0) & (tensor != 1)).any()):
        raise ValueError(f"{name} must contain only boolean validity values")
    return tensor.to(dtype=torch.bool).detach()


def _validity_chunk(value, expected_shape, name):
    tensor = torch.as_tensor(value)
    if tensor.ndim != 3 or tuple(tensor.shape) != tuple(expected_shape):
        raise ValueError(f"{name} must match its dose chunk")
    if tensor.is_floating_point() and not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    if tensor.dtype != torch.bool and bool(((tensor != 0) & (tensor != 1)).any()):
        raise ValueError(f"{name} must contain only boolean validity values")
    return tensor.to(dtype=torch.bool).detach()


def _zero_anchored_curve(sigmoid_numerators, binary_support, bins, temperature, full_volume):
    baseline = torch.sigmoid(-float(temperature) * bins)
    curve = (sigmoid_numerators - baseline * binary_support) / (1.0 - baseline)
    return torch.cat((full_volume.reshape(1).to(curve), curve[1:]))
def _streamed_curve(dose: torch.Tensor, mask: torch.Tensor, bins: torch.Tensor, temperature: float, support: torch.Tensor | None) -> torch.Tensor:
    """Evaluate bins with checkpointed one-bin graphs, never retaining volume activations."""
    def one_bin(dose_value: torch.Tensor, mask_value: torch.Tensor, bin_value: torch.Tensor) -> torch.Tensor:
        numerator = (mask_value * torch.sigmoid(temperature * (dose_value - bin_value))).sum()
        return numerator if support is None else numerator / support
    values = []
    for bin_value in bins:
        if dose.requires_grad:
            values.append(checkpoint(one_bin, dose, mask, bin_value, use_reentrant=False))
        else:
            values.append(one_bin(dose, mask, bin_value))
    return torch.stack(values)


def _chunk_statistics(dose, coverage, bins, temperature, masks):
    """Return organ-by-bin numerators and supports for one spatial chunk."""
    stacked = torch.stack([
        mask.to(device=dose.device, dtype=dose.dtype) for mask in masks
    ])
    weights = stacked * coverage.to(device=dose.device, dtype=dose.dtype).unsqueeze(0)
    flat_weights = weights.reshape(weights.shape[0], -1)
    flat_dose = dose.reshape(-1)
    numerators = []
    for bin_value in bins.to(device=dose.device, dtype=dose.dtype):
        sigmoid = torch.sigmoid(float(temperature) * (flat_dose - bin_value))
        numerators.append(flat_weights @ sigmoid)
    return torch.stack(numerators, dim=1), flat_weights.sum(dim=1)


class _ChunkSoftDVH(torch.autograd.Function):
    """Exact loss-owned recomputation with CPU-saved spatial intermediates."""

    @staticmethod
    def forward(ctx, dose, coverage, bins, temperature, *masks):
        numerators, supports = _chunk_statistics(
            dose, coverage.detach(), bins, float(temperature), masks
        )
        ctx.temperature = float(temperature)
        ctx.input_count = 4 + len(masks)
        ctx.output_device = dose.device
        ctx.output_dtype = dose.dtype
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(
                dose.detach().to("cpu"),
                coverage.detach().to("cpu"),
                bins.detach().to("cpu"),
                *(mask.detach().to("cpu") for mask in masks),
            )
        return numerators, supports

    @staticmethod
    def backward(ctx, grad_numerators, _grad_supports):
        if not ctx.needs_input_grad[0]:
            return (None,) * ctx.input_count
        dose_cpu, coverage_cpu, bins_cpu, *masks_cpu = ctx.saved_tensors
        dose = dose_cpu.to(device=ctx.output_device, dtype=ctx.output_dtype)
        coverage = coverage_cpu.to(device=ctx.output_device, dtype=ctx.output_dtype)
        bins = bins_cpu.to(device=ctx.output_device, dtype=ctx.output_dtype)
        masks = torch.stack([
            mask.to(device=ctx.output_device, dtype=ctx.output_dtype)
            for mask in masks_cpu
        ])
        flat_weights = (masks * coverage.unsqueeze(0)).reshape(len(masks_cpu), -1)
        flat_dose = dose.reshape(-1)
        grad_bins = grad_numerators.to(device=ctx.output_device, dtype=ctx.output_dtype)
        grad_dose = torch.zeros_like(flat_dose)
        for index, bin_value in enumerate(bins):
            sigmoid = torch.sigmoid(ctx.temperature * (flat_dose - bin_value))
            spatial_weight = grad_bins[:, index] @ flat_weights
            grad_dose.add_(spatial_weight * ctx.temperature * sigmoid * (1.0 - sigmoid))
        return (grad_dose.reshape_as(dose), None, None, None, *((None,) * len(masks_cpu)))

class SoftDVHLoss(DoseLoss):
    def __init__(
        self,
        config,
        *,
        native_c1_dose_support=None,
        smooth_zero_extension=None,
        after_native_scan: Callable[[], None] | None = None,
    ):
        super().__init__()
        self.config = config
        self._uses_zero_proxy = config.mode_schema_version == 2
        if after_native_scan is not None and not callable(after_native_scan):
            raise TypeError("after_native_scan must be callable when provided")
        self._after_native_scan = after_native_scan
        if smooth_zero_extension is not None and not self._uses_zero_proxy:
            raise ValueError("smooth zero extension requires schema-v2 SoftDVH")
        if smooth_zero_extension is not None and getattr(
            getattr(smooth_zero_extension, "bundle", None), "metadata", {}
        ).get("schema") != "p014_smooth_zero_extension_v1":
            raise ValueError("smooth zero extension requires a versioned model bundle")
        self._smooth_zero_extension = smooth_zero_extension
        if self._uses_zero_proxy and native_c1_dose_support is None:
            raise ValueError(
                "schema v2 requires native_c1_dose_support for the zero-proxy curve"
            )
        support_value = native_c1_dose_support
        if hasattr(support_value, "geometry") and hasattr(support_value, "data"):
            support_value = support_value.data
        self._native_c1_dose_support = None
        self._native_c1_dose_binary_support = None
        self._zero_proxy_reference_cache_key = None
        self._zero_proxy_reference_cache = None
        self._smooth_reference_domain_counts = None
        if support_value is not None:
            support = torch.as_tensor(support_value)
            if support.ndim != 3 or any(int(n) <= 0 for n in support.shape):
                raise ValueError("native_c1_dose_support must be a non-empty 3-D map")
            if not torch.isfinite(support).all():
                raise ValueError("native_c1_dose_support must be finite")
            if bool((support < 0).any()) or bool((support > 1).any()):
                raise ValueError("native_c1_dose_support must be in [0,1]")
            self._native_c1_dose_support = support.detach().clone()
            self._native_c1_dose_binary_support = (support > 0).detach().clone()
        self._reference_cache_key = None
        self._reference_cache = None

    def _trim_after_native_scan(self) -> None:
        """Invoke the Param-only native working-set trim when explicitly enabled."""
        if not self._uses_zero_proxy and self._after_native_scan is not None:
            self._after_native_scan()

    @staticmethod
    def _tensor_identity(value):
        tensor = torch.as_tensor(value)
        return (int(tensor.data_ptr()), tuple(tensor.shape), str(tensor.dtype), int(tensor._version))

    def _reference_statistics(self, d1, native_masks, positive, geometry, device):
        key = (
            self._tensor_identity(d1),
            tuple((organ, self._tensor_identity(native_masks[organ])) for organ in positive),
            tuple(geometry.shape_zyx),
        )
        if key == self._reference_cache_key:
            numerators, supports = self._reference_cache
            return numerators.to(device=device, dtype=d1.dtype), supports.to(device=device, dtype=d1.dtype)

        available = None
        if device.type == "cuda" and torch.cuda.is_available():
            free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
            reclaimable = max(
                0,
                int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)),
            )
            available = int(free_bytes) + reclaimable
        working_fields = 2 * len(positive) + 5
        plan = plan_spatial_chunks(
            geometry.shape_zyx,
            dtype=d1.dtype,
            device=device,
            fields=working_fields,
            available_bytes=available,
        )
        bins = self.config.dose_bins_gy.to(device=device, dtype=d1.dtype)
        numerators = torch.zeros((len(positive), bins.numel()), device=device, dtype=d1.dtype)
        supports = torch.zeros(len(positive), device=device, dtype=d1.dtype)
        with torch.no_grad():
            for start in range(0, geometry.shape_zyx[0], plan.chunk_z):
                end = min(geometry.shape_zyx[0], start + plan.chunk_z)
                core = slice(start, end)
                dose_chunk = d1[core].to(device=device, dtype=d1.dtype)
                mask_chunks = tuple(native_masks[organ][core] for organ in positive)
                chunk_numerators, chunk_supports = _chunk_statistics(
                    dose_chunk, torch.ones_like(dose_chunk), bins,
                    self.config.temperature_per_gy, mask_chunks,
                )
                numerators.add_(chunk_numerators)
                supports.add_(chunk_supports)
                self._trim_after_native_scan()
        cached = (numerators.detach().cpu(), supports.detach().cpu())
        self._reference_cache_key = key
        self._reference_cache = cached
        return numerators, supports

    def _zero_proxy_native_inputs(
        self, native_c1_dose, native_c1_organs, native_c1_geometry
    ):
        if not isinstance(native_c1_geometry, SpatialGeometry):
            raise TypeError("dose geometries must be SpatialGeometry")
        d1 = _volume(
            native_c1_dose, native_c1_geometry, "native_c1_dose"
        ).detach()
        if bool((d1 < 0).any()):
            raise ValueError("dose must be nonnegative")
        positive = [
            organ
            for organ, weight in self.config.organ_weights.items()
            if weight > 0
        ]
        missing = [
            organ
            for organ in positive
            if organ not in native_c1_organs
        ]
        if missing:
            raise ValueError(f"positive-weight native organs missing: {missing}")
        native_masks = {}
        for organ in positive:
            mask = _volume(
                native_c1_organs[organ],
                native_c1_geometry,
                f"native mask {organ}",
            ).to(device=d1.device, dtype=d1.dtype).detach()
            if bool((mask < 0).any()) or bool((mask > 1).any()):
                raise ValueError("organ masks must be in [0,1]")
            native_masks[organ] = mask
        support = self._native_c1_dose_binary_support
        if support is None or tuple(support.shape) != native_c1_geometry.shape_zyx:
            raise ValueError(
                "native_c1_dose_support must match native_c1_geometry"
            )
        native_binary = support.to(device=d1.device).detach()
        reference_identity = None
        if "SpinalCanal" in positive:
            reference_identity = (
                self._tensor_identity(native_c1_dose),
                self._tensor_identity(native_c1_organs["SpinalCanal"]),
                self._tensor_identity(self._native_c1_dose_binary_support),
                tuple(native_c1_geometry.shape_zyx),
                self._tensor_identity(self.config.dose_bins_gy),
                float(self.config.temperature_per_gy),
            )
        return d1, positive, native_masks, native_binary, reference_identity

    def _zero_proxy_reference_statistics(
        self, d1, native_mask, native_binary, geometry, device, cache_identity
    ):
        key = cache_identity + (str(device), str(d1.dtype))
        if key == self._zero_proxy_reference_cache_key:
            cached = self._zero_proxy_reference_cache
            return tuple(value.to(device=device, dtype=d1.dtype) for value in cached)

        available = None
        if device.type == "cuda" and torch.cuda.is_available():
            free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
            reclaimable = max(
                0,
                int(torch.cuda.memory_reserved(device))
                - int(torch.cuda.memory_allocated(device)),
            )
            available = int(free_bytes) + reclaimable
        plan = plan_spatial_chunks(
            geometry.shape_zyx,
            dtype=d1.dtype,
            device=device,
            fields=7,
            available_bytes=available,
        )
        bins = self.config.dose_bins_gy.to(device=device, dtype=d1.dtype)
        numerators = torch.zeros(
            bins.numel(), device=device, dtype=d1.dtype
        )
        support = torch.zeros((), device=device, dtype=d1.dtype)
        modeled_dmean = torch.zeros((), device=device, dtype=d1.dtype)
        raw_count = torch.zeros((), device=device, dtype=d1.dtype)
        extension_count = torch.zeros((), device=device, dtype=d1.dtype)
        model = self._smooth_zero_extension
        if model is not None and not same_grid(model.native_geometry, geometry):
            raise ValueError("smooth zero-extension native geometry mismatch")
        with torch.no_grad():
            for start in range(0, geometry.shape_zyx[0], plan.chunk_z):
                end = min(geometry.shape_zyx[0], start + plan.chunk_z)
                core = slice(start, end)
                dose_chunk = d1[core].to(device=device, dtype=d1.dtype)
                mask_chunk = native_mask[core].to(device=device, dtype=d1.dtype)
                if model is None:
                    mask_chunk = mask_chunk * native_binary[core].to(
                        device=device, dtype=d1.dtype
                    )
                else:
                    raw = torch.as_tensor(
                        np.array(model.bundle.native_raw_support[core], copy=True),
                        device=device, dtype=torch.bool,
                    )
                    extension = torch.as_tensor(
                        np.array(model.bundle.native_extension_support[core], copy=True),
                        device=device, dtype=torch.bool,
                    )
                    modeled = torch.as_tensor(
                        np.array(model.bundle.native_dose_gy[core], copy=True),
                        device=device, dtype=d1.dtype,
                    )
                    if tuple(raw.shape) != tuple(dose_chunk.shape) or tuple(
                        modeled.shape
                    ) != tuple(dose_chunk.shape):
                        raise ValueError("native extension sidecar shape mismatch")
                    if not torch.isfinite(modeled).all() or bool((modeled < 0).any()):
                        raise ValueError("native modeled dose is invalid")
                    dose_chunk = torch.where(raw, dose_chunk, modeled)
                    modeled_dmean.add_((dose_chunk * mask_chunk).sum())
                    raw_count.add_((mask_chunk * raw).sum())
                    extension_count.add_((mask_chunk * extension).sum())
                chunk_numerators, chunk_support = _chunk_statistics(
                    dose_chunk,
                    torch.ones_like(dose_chunk),
                    bins,
                    self.config.temperature_per_gy,
                    (mask_chunk,),
                )
                numerators.add_(chunk_numerators[0])
                support.add_(chunk_support[0])
        cached = (numerators.detach().cpu(), support.detach().cpu())
        if model is not None:
            cached += (modeled_dmean.detach().cpu(),)
            self._smooth_reference_domain_counts = (
                raw_count.detach().cpu(), extension_count.detach().cpu()
            )
        self._zero_proxy_reference_cache_key = key
        self._zero_proxy_reference_cache = cached
        return (numerators, support, modeled_dmean) if model is not None else (
            numerators, support
        )

    @staticmethod
    def _validate_zero_proxy_fixed_inputs(
        fixed_c2_organs,
        fixed_c2_geometry,
        frozen_c2_dose_support,
        valid_coverage,
        *,
        device=None,
        dtype=None,
    ):
        if not isinstance(fixed_c2_geometry, SpatialGeometry):
            raise TypeError("dose geometries must be SpatialGeometry")
        if frozen_c2_dose_support is None:
            raise ValueError("schema v2 requires frozen_c2_dose_support")
        frozen = _volume(
            frozen_c2_dose_support,
            fixed_c2_geometry,
            "frozen_c2_dose_support",
        )
        if bool((frozen < 0).any()) or bool(
            (frozen > 1 + COVERAGE_ROUNDOFF_TOLERANCE).any()
        ):
            raise ValueError("frozen dose support must be in [0,1]")
        frozen = frozen.clamp(0.0, 1.0).detach()
        coverage = _volume(
            valid_coverage, fixed_c2_geometry, "valid_coverage"
        )
        if bool((coverage < 0).any()) or bool(
            (coverage > 1 + COVERAGE_ROUNDOFF_TOLERANCE).any()
        ):
            raise ValueError("coverage must be in [0,1]")
        if device is not None or dtype is not None:
            frozen = frozen.to(device=device or frozen.device, dtype=dtype or frozen.dtype)
            coverage = coverage.to(
                device=device or coverage.device, dtype=dtype or coverage.dtype
            )
        masks = {}
        for organ, value in fixed_c2_organs.items():
            mask = _volume(
                value, fixed_c2_geometry, f"fixed mask {organ}"
            )
            if bool((mask < 0).any()) or bool((mask > 1).any()):
                raise ValueError("organ masks must be in [0,1]")
            if device is not None or dtype is not None:
                mask = mask.to(
                    device=device or mask.device, dtype=dtype or mask.dtype
                )
            masks[organ] = mask.detach()
        return frozen, coverage, masks

    def _forward_full_zero_proxy(
        self,
        *,
        native_c1_dose,
        native_c1_organs,
        warped_c1_dose_on_c2,
        fixed_c2_organs,
        valid_coverage,
        frozen_c2_dose_support,
        residual_transform_validity,
        native_c1_geometry,
        fixed_c2_geometry,
        metadata,
    ):
        if not isinstance(fixed_c2_geometry, SpatialGeometry):
            raise TypeError("dose geometries must be SpatialGeometry")
        if valid_coverage is None:
            raise ValueError("schema v2 requires dynamic coverage for QA")
        if residual_transform_validity is None:
            raise ValueError("schema v2 requires residual transform validity")
        core = slice(0, fixed_c2_geometry.shape_zyx[0])
        dose = torch.as_tensor(warped_c1_dose_on_c2)
        coverage = torch.as_tensor(valid_coverage)
        validity = torch.as_tensor(residual_transform_validity)

        class FullVolumeChunk:
            device = dose.device

            def __iter__(self):
                yield core, core, {"D_RS": dose, "C_D_RS": coverage}, validity

        return self._forward_chunked_zero_proxy(
            native_c1_dose=native_c1_dose,
            native_c1_organs=native_c1_organs,
            warped_c1_dose_chunks=FullVolumeChunk(),
            fixed_c2_organs=fixed_c2_organs,
            native_c1_geometry=native_c1_geometry,
            fixed_c2_geometry=fixed_c2_geometry,
            metadata=metadata,
            frozen_c2_dose_support=frozen_c2_dose_support,
            spatial_streaming=False,
        )

    def _forward_chunked_zero_proxy(
        self,
        *,
        native_c1_dose,
        native_c1_organs,
        warped_c1_dose_chunks,
        fixed_c2_organs,
        native_c1_geometry,
        fixed_c2_geometry,
        metadata,
        frozen_c2_dose_support,
        spatial_streaming=True,
    ):
        d1, positive, native_masks, native_binary, reference_identity = self._zero_proxy_native_inputs(
            native_c1_dose, native_c1_organs, native_c1_geometry
        )
        if not isinstance(fixed_c2_geometry, SpatialGeometry):
            raise TypeError("dose geometries must be SpatialGeometry")
        if frozen_c2_dose_support is None:
            raise ValueError("schema v2 requires frozen_c2_dose_support")
        frozen = _volume(
            frozen_c2_dose_support,
            fixed_c2_geometry,
            "frozen_c2_dose_support",
        )
        if bool((frozen < 0).any()) or bool(
            (frozen > 1 + COVERAGE_ROUNDOFF_TOLERANCE).any()
        ):
            raise ValueError("frozen dose support must be in [0,1]")
        frozen = frozen.clamp(0.0, 1.0).detach()
        missing = [organ for organ in positive if organ not in fixed_c2_organs]
        if missing:
            raise ValueError(f"positive-weight fixed organs missing: {missing}")
        fixed_masks = {}
        for organ in positive:
            mask = _volume(
                fixed_c2_organs[organ],
                fixed_c2_geometry,
                f"fixed mask {organ}",
            ).detach()
            if bool((mask < 0).any()) or bool((mask > 1).any()):
                raise ValueError("organ masks must be in [0,1]")
            fixed_masks[organ] = mask

        model = self._smooth_zero_extension
        level_model = model.level_arrays(fixed_c2_geometry) if model is not None else None
        if level_model is not None:
            expected_shape = fixed_c2_geometry.shape_zyx
            if any(
                tuple(np.asarray(getattr(level_model, name)).shape) != expected_shape
                for name in ("dose_gy", "raw_support", "extension_support", "reg_validity")
            ):
                raise ValueError("fixed extension sidecar shape mismatch")
            fixed_canal = fixed_masks["SpinalCanal"].detach().cpu().numpy() > 0
            if np.any(fixed_canal & ~np.asarray(level_model.reg_validity, dtype=bool)):
                raise ValueError("invalid REG mapping inside fixed SpinalCanal ROI")

        device = torch.device(getattr(warped_c1_dose_chunks, "device", d1.device))
        other_organs = [organ for organ in positive if organ != "SpinalCanal"]
        other_reference_numerators = other_reference_supports = None
        if other_organs:
            other_reference_numerators, other_reference_supports = (
                self._reference_statistics(
                    d1, native_masks, other_organs, native_c1_geometry, device
                )
            )
        bins = self.config.dose_bins_gy.to(device=device, dtype=d1.dtype)
        reference_numerators = torch.zeros(
            (len(positive), bins.numel()), device=device, dtype=d1.dtype
        )
        reference_supports = torch.zeros(
            len(positive), device=device, dtype=d1.dtype
        )
        for index, organ in enumerate(positive):
            if organ == "SpinalCanal":
                reference = self._zero_proxy_reference_statistics(
                    d1,
                    native_masks[organ],
                    native_binary,
                    native_c1_geometry,
                    device,
                    reference_identity,
                )
                numerator, support = reference[:2]
                reference_numerators[index] = numerator
                reference_supports[index] = support
            else:
                other_index = other_organs.index(organ)
                reference_numerators[index] = other_reference_numerators[other_index]
                reference_supports[index] = other_reference_supports[other_index]
        positive_index = {organ: index for index, organ in enumerate(positive)}
        reference_dmean_numerators = {}
        with torch.no_grad():
            for organ in positive:
                if organ == "SpinalCanal" and model is not None:
                    reference_dmean_numerators[organ] = reference[2]
                    continue
                reference_dmean_numerators[organ] = (
                d1 * (
                    native_masks[organ].to(d1)
                    * (native_binary.to(d1) if organ == "SpinalCanal" else 1.0)
                )
                ).sum().to(device=device, dtype=d1.dtype)
        other_prediction_numerators = None
        other_prediction_supports = None
        spinal_prediction_numerators = None
        spinal_prediction_known = None
        other_prediction_dmean_numerators = {
            organ: None for organ in other_organs
        }
        spinal_prediction_dmean_numerator = None
        spinal_dynamic_coverage_count = None
        spinal_raw_supported_count = None
        spinal_modeled_extension_count = None
        spinal_gradient_eligible_count = None
        saw_chunk = False

        for core, _halo, fields, validity_value in warped_c1_dose_chunks:
            if not isinstance(core, slice) or core.start is None or core.stop is None:
                raise ValueError("zero-proxy dose stream core must be a z slice")
            dose_chunk = torch.as_tensor(fields["D_RS"])
            validity = _validity_chunk(
                validity_value, dose_chunk.shape, "residual transform validity"
            )
            spinal_mask_core = fixed_masks.get("SpinalCanal")
            if spinal_mask_core is not None:
                spinal_mask_core = spinal_mask_core[core].to(device=dose_chunk.device)
                if bool(((spinal_mask_core > 0) & ~validity.to(dose_chunk.device)).any()):
                    raise ValueError(
                        "invalid residual transform inside fixed SpinalCanal ROI"
                    )
            coverage_chunk = _chunk_volume(
                fields["C_D_RS"], "warped dose coverage", lower=0.0,
                upper=1.0 + COVERAGE_ROUNDOFF_TOLERANCE,
            ).detach()
            if not torch.isfinite(dose_chunk).all():
                raise ValueError("warped dose must be finite")
            if bool((dose_chunk < 0).any()):
                raise ValueError("dose must be nonnegative")
            if bool((coverage_chunk < 0).any()) or bool(
                (coverage_chunk > 1 + COVERAGE_ROUNDOFF_TOLERANCE).any()
            ):
                raise ValueError("coverage must be in [0,1]")
            coverage_chunk = coverage_chunk.to(
                device=dose_chunk.device, dtype=dose_chunk.dtype
            )
            chunk_masks = {
                organ: _chunk_volume(
                    fixed_masks[organ][core], f"fixed mask {organ}",
                    lower=0.0, upper=1.0,
                )
                for organ in other_organs
            }
            if other_organs:
                other_numerators, other_supports = _ChunkSoftDVH.apply(
                    dose_chunk,
                    coverage_chunk,
                    bins.to(device=dose_chunk.device, dtype=dose_chunk.dtype),
                    self.config.temperature_per_gy,
                    *(chunk_masks[organ] for organ in other_organs),
                )
                other_prediction_numerators = (
                    other_numerators if other_prediction_numerators is None
                    else other_prediction_numerators + other_numerators
                )
                other_prediction_supports = (
                    other_supports if other_prediction_supports is None
                    else other_prediction_supports + other_supports
                )
                with torch.no_grad():
                    for index, organ in enumerate(other_organs):
                        weighted_mask = chunk_masks[organ].to(
                            device=dose_chunk.device, dtype=dose_chunk.dtype
                        ) * coverage_chunk
                        numerator = (weighted_mask * dose_chunk.detach()).sum()
                        previous = other_prediction_dmean_numerators[organ]
                        other_prediction_dmean_numerators[organ] = (
                            numerator if previous is None
                            else previous + numerator
                        )

            if spinal_mask_core is not None:
                frozen_core = frozen[core].to(device=dose_chunk.device)
                spinal_roi_mask = fixed_masks["SpinalCanal"][core].to(
                    device=dose_chunk.device, dtype=dose_chunk.dtype
                ).detach()
                spinal_binary_mask = (
                    spinal_roi_mask * (frozen_core > 0).to(dtype=dose_chunk.dtype)
                ).detach()
                spinal_dose = dose_chunk
                if level_model is not None:
                    valid_core = np.asarray(level_model.reg_validity[core], dtype=bool)
                    modeled_core = np.where(
                        valid_core, np.asarray(level_model.dose_gy[core]), 0.0
                    )
                    modeled_tensor = torch.as_tensor(
                        np.array(modeled_core, copy=True),
                        device=dose_chunk.device, dtype=dose_chunk.dtype,
                    )
                    if not torch.isfinite(modeled_tensor).all() or bool(
                        (modeled_tensor < 0).any()
                    ):
                        raise ValueError("fixed modeled dose is invalid")
                    raw_core = torch.as_tensor(
                        np.array(level_model.raw_support[core], copy=True),
                        device=dose_chunk.device, dtype=torch.bool,
                    )
                    extension_core = torch.as_tensor(
                        np.array(level_model.extension_support[core], copy=True),
                        device=dose_chunk.device, dtype=torch.bool,
                    )
                    eligible = raw_core & (frozen_core > 0)
                    spinal_dose = torch.where(
                        eligible, dose_chunk, modeled_tensor.detach()
                    )
                    spinal_binary_mask = spinal_roi_mask
                    with torch.no_grad():
                        raw_count = (spinal_roi_mask * raw_core).sum()
                        extension_count = (spinal_roi_mask * extension_core).sum()
                        eligible_count = (spinal_roi_mask * eligible).sum()
                        spinal_raw_supported_count = (
                            raw_count if spinal_raw_supported_count is None
                            else spinal_raw_supported_count + raw_count
                        )
                        spinal_modeled_extension_count = (
                            extension_count if spinal_modeled_extension_count is None
                            else spinal_modeled_extension_count + extension_count
                        )
                        spinal_gradient_eligible_count = (
                            eligible_count if spinal_gradient_eligible_count is None
                            else spinal_gradient_eligible_count + eligible_count
                        )
                spinal_numerators, spinal_known = _ChunkSoftDVH.apply(
                    spinal_dose,
                    torch.ones_like(spinal_dose),
                    bins.to(device=spinal_dose.device, dtype=spinal_dose.dtype),
                    self.config.temperature_per_gy,
                    spinal_binary_mask,
                )
                spinal_prediction_numerators = (
                    spinal_numerators if spinal_prediction_numerators is None
                    else spinal_prediction_numerators + spinal_numerators
                )
                spinal_prediction_known = (
                    spinal_known if spinal_prediction_known is None
                    else spinal_prediction_known + spinal_known
                )
                with torch.no_grad():
                    spinal_dmean_chunk = (
                        spinal_binary_mask * spinal_dose.detach()
                    ).sum()
                    spinal_prediction_dmean_numerator = (
                        spinal_dmean_chunk
                        if spinal_prediction_dmean_numerator is None
                        else spinal_prediction_dmean_numerator + spinal_dmean_chunk
                    )
                    dynamic_chunk = (
                        fixed_masks["SpinalCanal"][core].to(
                            device=dose_chunk.device, dtype=dose_chunk.dtype
                        ) * coverage_chunk
                    ).sum()
                    spinal_dynamic_coverage_count = (
                        dynamic_chunk if spinal_dynamic_coverage_count is None
                        else spinal_dynamic_coverage_count + dynamic_chunk
                    )
            saw_chunk = True

        if not saw_chunk:
            raise ValueError("warped dose stream was empty")
        if other_organs and (
            other_prediction_numerators is None
            or other_prediction_supports is None
        ):
            raise ValueError("warped dose stream had no valid organ chunks")
        if "SpinalCanal" in positive and spinal_prediction_numerators is None:
            raise ValueError("warped dose stream had no SpinalCanal chunks")

        reference_curves = {}
        prediction_curves = {}
        per_organ = {}
        per_roi = {}
        active = []
        inactive = []
        reasons = {}
        ref_sizes = {}
        pred_sizes = {}
        native_voxel_cc = _voxel_volume_cc(native_c1_geometry)
        fixed_voxel_cc = _voxel_volume_cc(fixed_c2_geometry)
        spinal_metrics = None
        for organ, weight in self.config.organ_weights.items():
            mode = self.config.mode_for(organ)
            curve_mode = mode if self.config.organ_modes else None
            curve_unit = (
                "cc" if mode in {"absolute_cc", "whole_organ_zero_proxy_cc"}
                else "fraction"
            ) if self.config.organ_modes else None
            if weight == 0:
                inactive.append(organ)
                reasons[organ] = "inactive_by_weight"
                per_roi[organ] = _per_roi_diagnostic_entry(
                    active=False, inactive_reason=reasons[organ], dvh_loss=None,
                    target_dmean=None, predicted_dmean=None,
                    target_support=None, predicted_support=None,
                    curve_mode=curve_mode, curve_unit=curve_unit,
                )
                continue
            index = positive_index[organ]
            ref_support = reference_supports[index]
            ref_sizes[organ] = float(ref_support.detach().item())
            if mode == "whole_organ_zero_proxy_cc":
                full_target_count = native_masks[organ].sum()
                full_prediction_count = fixed_masks[organ].sum()
                target_full_cc = full_target_count * native_voxel_cc
                prediction_full_cc = full_prediction_count * fixed_voxel_cc
                target_known_count = (
                    self._smooth_reference_domain_counts[0].to(ref_support)
                    if model is not None else ref_support
                )
                target_known_cc = target_known_count * native_voxel_cc
                target_extension_count = (
                    self._smooth_reference_domain_counts[1].to(ref_support)
                    if model is not None else full_target_count * 0.0
                )
                target_zero_cc = (
                    full_target_count - target_known_count - target_extension_count
                ) * native_voxel_cc
                prediction_known_cc = (
                    spinal_raw_supported_count
                    if model is not None else spinal_prediction_known[0]
                )
                prediction_known_volume_cc = prediction_known_cc * fixed_voxel_cc
                prediction_extension_count = (
                    spinal_modeled_extension_count
                    if model is not None else full_prediction_count * 0.0
                )
                prediction_zero_cc = (
                    full_prediction_count - prediction_known_cc - prediction_extension_count
                ) * fixed_voxel_cc
                target_curve = _zero_anchored_curve(
                    reference_numerators[index],
                    full_target_count if model is not None else target_known_count,
                    bins,
                    self.config.temperature_per_gy, full_target_count,
                ) * native_voxel_cc
                prediction_curve = _zero_anchored_curve(
                    spinal_prediction_numerators[0],
                    full_prediction_count if model is not None else prediction_known_cc,
                    bins.to(spinal_prediction_numerators),
                    self.config.temperature_per_gy, full_prediction_count,
                ) * fixed_voxel_cc
                if bool(target_full_cc <= self.config.epsilon):
                    inactive.append(organ)
                    reasons[organ] = "empty_native_support"
                    per_roi[organ] = _per_roi_diagnostic_entry(
                        active=False, inactive_reason=reasons[organ], dvh_loss=None,
                        target_dmean=None, predicted_dmean=None,
                        target_support=target_full_cc.item(),
                        predicted_support=prediction_full_cc.item(),
                        curve_mode=curve_mode, curve_unit=curve_unit,
                    )
                    continue
                organ_loss = (
                    (prediction_curve - target_curve.to(prediction_curve))
                    / target_full_cc.to(prediction_curve)
                ).square().mean()
                with torch.no_grad():
                    target_dmean = reference_dmean_numerators[organ] / full_target_count
                    predicted_dmean = spinal_prediction_dmean_numerator / full_prediction_count.clamp_min(1.0)
                    if bool(full_prediction_count <= 0):
                        predicted_dmean = full_prediction_count * 0.0
                    prediction_continuous_count = (
                        fixed_masks[organ].to(frozen) * frozen
                    ).sum()
                    prediction_frozen_binary_count = (
                        fixed_masks[organ].to(frozen) * (frozen > 0)
                    ).sum()
                    spinal_dynamic_cc = (
                        spinal_dynamic_coverage_count * fixed_voxel_cc
                    )
                reference_curves[organ] = target_curve
                prediction_curves[organ] = prediction_curve
                per_organ[organ] = organ_loss
                active.append(organ)
                pred_sizes[organ] = float(full_prediction_count.detach().item())
                spinal_metrics = {
                    "target_full_volume_cc": float(target_full_cc.detach().item()),
                    "target_known_volume_cc": float(target_known_cc.detach().item()),
                    "target_zero_assigned_volume_cc": float(target_zero_cc.detach().item()),
                    "prediction_full_volume_cc": float(prediction_full_cc.detach().item()),
                    "prediction_frozen_binary_known_volume_cc": float(
                        (prediction_frozen_binary_count * fixed_voxel_cc).detach().item()
                    ),
                    "prediction_frozen_binary_zero_assigned_volume_cc": float(
                        ((full_prediction_count - prediction_frozen_binary_count)
                         * fixed_voxel_cc).detach().item()
                    ),
                    "prediction_frozen_continuous_support_volume_cc": float(
                        (prediction_continuous_count * fixed_voxel_cc).item()
                    ),
                    "prediction_dynamic_coverage_volume_cc": float(
                        spinal_dynamic_cc.item()
                    ),
                    "dose_interpretation": (
                        "modeled raw-dose zero extension; not a clinical-dose claim"
                        if model is not None else
                        "experimental zero-proxy convention; not a clinical-dose claim"
                    ),
                }
                if model is not None:
                    spinal_metrics.update({
                        "target_raw_supported_volume_cc": float(target_known_cc.detach().item()),
                        "target_modeled_extension_volume_cc": float(
                            (target_extension_count * native_voxel_cc).detach().item()
                        ),
                        "target_beyond_model_volume_cc": float(target_zero_cc.detach().item()),
                        "prediction_raw_supported_volume_cc": float(
                            prediction_known_volume_cc.detach().item()
                        ),
                        "prediction_gradient_eligible_volume_cc": float(
                            (spinal_gradient_eligible_count * fixed_voxel_cc).detach().item()
                        ),
                        "prediction_modeled_extension_volume_cc": float(
                            (prediction_extension_count * fixed_voxel_cc).detach().item()
                        ),
                        "prediction_beyond_model_volume_cc": float(prediction_zero_cc.detach().item()),
                        "model_id": "p014_smooth_zero_extension_v1",
                    })
                entry = _per_roi_diagnostic_entry(
                    active=True, inactive_reason=None,
                    dvh_loss=organ_loss.detach().cpu().item(),
                    target_dmean=target_dmean.detach().cpu().item(),
                    predicted_dmean=predicted_dmean.detach().cpu().item(),
                    target_support=spinal_metrics["target_full_volume_cc"],
                    predicted_support=spinal_metrics["prediction_full_volume_cc"],
                    curve_mode=curve_mode, curve_unit=curve_unit,
                )
                entry.update(spinal_metrics)
                per_roi[organ] = entry
                continue

            if bool(ref_support <= self.config.epsilon):
                inactive.append(organ)
                reasons[organ] = "empty_native_support"
                per_roi[organ] = _per_roi_diagnostic_entry(
                    active=False, inactive_reason=reasons[organ], dvh_loss=None,
                    target_dmean=None, predicted_dmean=None,
                    target_support=ref_sizes[organ], predicted_support=None,
                    curve_mode=curve_mode, curve_unit=curve_unit,
                )
                continue
            other_index = other_organs.index(organ)
            pred_support = other_prediction_supports[other_index]
            pred_sizes[organ] = float(pred_support.detach().item())
            if bool(pred_support <= self.config.epsilon):
                inactive.append(organ)
                reasons[organ] = "empty_prediction_support"
                per_roi[organ] = _per_roi_diagnostic_entry(
                    active=False, inactive_reason=reasons[organ], dvh_loss=None,
                    target_dmean=None, predicted_dmean=None,
                    target_support=ref_sizes[organ], predicted_support=pred_sizes[organ],
                    curve_mode=curve_mode, curve_unit=curve_unit,
                )
                continue
            ref_curve = reference_numerators[index] / (
                ref_support + self.config.epsilon
            )
            pred_curve = other_prediction_numerators[other_index] / (
                pred_support + self.config.epsilon
            )
            organ_loss = (pred_curve - ref_curve.to(pred_curve)).square().mean()
            with torch.no_grad():
                target_dmean = reference_dmean_numerators[organ] / (
                    ref_support + self.config.epsilon
                )
                predicted_dmean = other_prediction_dmean_numerators[organ] / (
                    pred_support + self.config.epsilon
                )
            reference_curves[organ] = ref_curve
            prediction_curves[organ] = pred_curve
            per_organ[organ] = organ_loss
            active.append(organ)
            per_roi[organ] = _per_roi_diagnostic_entry(
                active=True, inactive_reason=None,
                dvh_loss=organ_loss.detach().cpu().item(),
                target_dmean=target_dmean.detach().cpu().item(),
                predicted_dmean=predicted_dmean.detach().cpu().item(),
                target_support=ref_sizes[organ], predicted_support=pred_sizes[organ],
                curve_mode=curve_mode, curve_unit=curve_unit,
            )

        if not active:
            total = reference_numerators.sum() * 0.0
            no_active = True
        else:
            denom = sum(self.config.organ_weights[organ] for organ in active)
            total = sum(
                self.config.organ_weights[organ] * per_organ[organ]
                for organ in active
            ) / denom
            no_active = False
        return DoseLossResult(
            total, reference_curves, prediction_curves, per_organ,
            tuple(active), tuple(inactive), reasons, ref_sizes, pred_sizes,
            {
                "no_active_organs": no_active,
                "fixed_support": (
                    "M2*((C_D_RS>0)&raw_R0) original dose; M2*(1-S0) frozen model"
                    if model is not None else "M2*1{C_D_RS>0}"
                ),
                "reference_support": (
                    "full M1; original D1 on raw R1, modeled E1 elsewhere"
                    if model is not None else "M1*1{native C1 dose support>0}"
                ),
                "spatial_streaming": bool(spatial_streaming),
                "single_pass_spatial_stream": bool(spatial_streaming),
                "dose_representation": _dose_representation_metadata(
                    metadata,
                    self.config.epsilon,
                    mode_schema_version=self.config.mode_schema_version,
                    organ_modes=self.config.organ_modes,
                    smooth_zero_extension=model is not None,
                ),
                "per_roi": per_roi,
            },
        )
    def stage2_requirements(self):
        return Stage2FieldRequirements(
            moving_fields=frozenset({"D_RS", "C_D_RS"}),
            native_fields=frozenset({"D1"}),
            mask_groups=frozenset({"M1", "M2"}),
            host_moving_fields=frozenset({"D_RS", "C_D_RS"}),
            host_native_fields=frozenset({"D1"}),
            host_mask_groups=frozenset({"M1", "M2"}),
        )

    def stage2_inputs(self, provider):
        source_provenance = provider.bundle.get("source_provenance")
        metadata = {}
        if source_provenance is not None:
            if isinstance(source_provenance, Mapping):
                dose_unit = source_provenance.get("dose_unit")
            else:
                dose_unit = getattr(source_provenance, "dose_unit", None)
            metadata["dose_unit"] = dose_unit
            metadata["dose_unit_source"] = "Stage1Provenance.dose_unit"
        base = {
            "native_c1_dose": provider.native("D1"),
            "native_c1_organs": provider.masks("M1"),
            "fixed_c2_organs": provider.masks("M2"),
            "native_c1_geometry": provider.bundle.get("native_geometry", provider.geometry),
            "fixed_c2_geometry": provider.geometry,
            "metadata": metadata,
        }
        if self._uses_zero_proxy:
            frozen_support = provider.bundle.get("C_D_RS")
            if frozen_support is None:
                raise ValueError(
                    "schema v2 requires frozen C_D_RS in the stage-2 bundle"
                )
            base["frozen_c2_dose_support"] = frozen_support
        if hasattr(provider, "moving_chunks"):
            positive_organs = sum(weight > 0 for weight in self.config.organ_weights.values())
            base["warped_c1_dose_chunks"] = provider.moving_chunks(
                ("D_RS", "C_D_RS"), working_fields=2 * positive_organs + 5,
            )
        else:
            base["warped_c1_dose_on_c2"] = provider.moving("D_RS")
            base["valid_coverage"] = provider.valid_coverage("C_D_RS")
            if self._uses_zero_proxy:
                _phi, validity = provider.transform()
                base["residual_transform_validity"] = validity[0]
        return base

    def _forward_chunked(self, *, native_c1_dose, native_c1_organs, warped_c1_dose_chunks, fixed_c2_organs, native_c1_geometry, fixed_c2_geometry, metadata):
        d1 = _volume(native_c1_dose, native_c1_geometry, "native_c1_dose").detach()
        if bool((d1 < -1e-6).any()):
            raise ValueError("dose must be nonnegative")
        self._trim_after_native_scan()
        positive = [organ for organ, weight in self.config.organ_weights.items() if weight > 0]
        missing = [organ for organ in positive if organ not in native_c1_organs or organ not in fixed_c2_organs]
        if missing:
            raise ValueError(f"positive-weight organs missing from both grids: {missing}")
        native_masks = {}
        for organ in positive:
            native_mask = _volume(native_c1_organs[organ], native_c1_geometry, f"native mask {organ}").detach()
            if bool((native_mask < 0).any()) or bool((native_mask > 1).any()):
                raise ValueError("organ masks must be in [0,1]")
            native_masks[organ] = native_mask
            self._trim_after_native_scan()

        device = torch.device(getattr(warped_c1_dose_chunks, "device", d1.device))
        reference_numerators, reference_supports = self._reference_statistics(
            d1, native_masks, positive, native_c1_geometry, device
        )
        bins = self.config.dose_bins_gy.to(device=device, dtype=d1.dtype)
        prediction_numerators = None
        prediction_supports = None
        with torch.no_grad():
            reference_dmean_values = []
            for organ in positive:
                reference_dmean_values.append(
                    (d1 * native_masks[organ].to(device=d1.device, dtype=d1.dtype)).sum()
                )
                # The full-volume product is a temporary; trim after its scalar
                # sum is retained and the product expression has been released.
                self._trim_after_native_scan()
            reference_dmean_numerators = torch.stack(
                reference_dmean_values
            ).to(device=device, dtype=d1.dtype)
        prediction_dmean_numerators = torch.zeros(
            len(positive), device=device, dtype=d1.dtype
        )
        for core, _halo, fields, _validity in warped_c1_dose_chunks:
            dose_chunk = fields["D_RS"]
            coverage_chunk = fields["C_D_RS"].detach()
            if not torch.isfinite(dose_chunk).all() or not torch.isfinite(coverage_chunk).all():
                raise ValueError("warped dose/coverage must be finite")
            if bool((dose_chunk < 0).any()) or bool((coverage_chunk < 0).any()) or bool((coverage_chunk > 1 + COVERAGE_ROUNDOFF_TOLERANCE).any()):
                raise ValueError("dose must be nonnegative and coverage must be in [0,1]")
            mask_chunks = tuple(
                _chunk_volume(
                    fixed_c2_organs[organ][core], f"fixed mask {organ}",
                    lower=0.0, upper=1.0,
                )
                for organ in positive
            )
            with torch.no_grad():
                mask_weights = torch.stack(
                    [
                        mask.to(device=dose_chunk.device, dtype=dose_chunk.dtype)
                        for mask in mask_chunks
                    ]
                ) * coverage_chunk.to(
                    device=dose_chunk.device, dtype=dose_chunk.dtype
                ).unsqueeze(0)
                prediction_dmean_numerators.add_(
                    (mask_weights * dose_chunk.detach().unsqueeze(0))
                    .reshape(len(positive), -1)
                    .sum(dim=1)
                    .to(device=device, dtype=d1.dtype)
                )
            chunk_numerators, chunk_supports = _ChunkSoftDVH.apply(
                dose_chunk, coverage_chunk, bins,
                self.config.temperature_per_gy, *mask_chunks,
            )
            prediction_numerators = chunk_numerators if prediction_numerators is None else prediction_numerators + chunk_numerators
            prediction_supports = chunk_supports if prediction_supports is None else prediction_supports + chunk_supports
        if prediction_numerators is None or prediction_supports is None:
            raise ValueError("warped dose stream was empty")

        reference_curves = {}; prediction_curves = {}; per_organ = {}; per_roi = {}; active = []; inactive = []; reasons = {}; ref_sizes = {}; pred_sizes = {}
        positive_index = {organ: index for index, organ in enumerate(positive)}
        native_voxel_cc = _voxel_volume_cc(native_c1_geometry)
        fixed_voxel_cc = _voxel_volume_cc(fixed_c2_geometry)
        for organ, weight in self.config.organ_weights.items():
            mode = self.config.mode_for(organ)
            curve_mode = mode if self.config.organ_modes else None
            curve_unit = (
                ("cc" if mode == "absolute_cc" else "fraction")
                if self.config.organ_modes else None
            )
            if weight == 0:
                inactive.append(organ); reasons[organ] = "inactive_by_weight"
                per_roi[organ] = _per_roi_diagnostic_entry(
                    active=False, inactive_reason=reasons[organ], dvh_loss=None,
                    target_dmean=None, predicted_dmean=None,
                    target_support=None, predicted_support=None,
                    curve_mode=curve_mode, curve_unit=curve_unit,
                )
                continue
            index = positive_index[organ]
            ref_size = reference_supports[index]
            pred_size = prediction_supports[index]
            ref_sizes[organ] = float(ref_size.detach().item()); pred_sizes[organ] = float(pred_size.detach().item())
            if bool(ref_size <= self.config.epsilon):
                inactive.append(organ); reasons[organ] = "empty_native_support"
                per_roi[organ] = _per_roi_diagnostic_entry(
                    active=False, inactive_reason=reasons[organ], dvh_loss=None,
                    target_dmean=None, predicted_dmean=None,
                    target_support=ref_sizes[organ], predicted_support=pred_sizes[organ],
                    curve_mode=curve_mode, curve_unit=curve_unit,
                )
                continue
            if bool(pred_size <= self.config.epsilon):
                inactive.append(organ); reasons[organ] = "empty_prediction_support"
                per_roi[organ] = _per_roi_diagnostic_entry(
                    active=False, inactive_reason=reasons[organ], dvh_loss=None,
                    target_dmean=None, predicted_dmean=None,
                    target_support=ref_sizes[organ], predicted_support=pred_sizes[organ],
                    curve_mode=curve_mode, curve_unit=curve_unit,
                )
                continue
            if mode == "absolute_cc":
                ref_curve = reference_numerators[index] * native_voxel_cc
                pred_curve = prediction_numerators[index] * fixed_voxel_cc
                reference_volume_cc = (ref_size * native_voxel_cc).to(pred_curve)
                organ_loss = (
                    (pred_curve - ref_curve.to(pred_curve)) / reference_volume_cc
                ).square().mean()
            else:
                ref_curve = reference_numerators[index] / (ref_size + self.config.epsilon)
                pred_curve = prediction_numerators[index] / (pred_size + self.config.epsilon)
                organ_loss = (pred_curve - ref_curve.to(pred_curve)).square().mean()
            with torch.no_grad():
                target_dmean = reference_dmean_numerators[index] / (ref_size + self.config.epsilon)
                predicted_dmean = prediction_dmean_numerators[index] / (pred_size + self.config.epsilon)
            reference_curves[organ] = ref_curve; prediction_curves[organ] = pred_curve; per_organ[organ] = organ_loss; active.append(organ)
            per_roi[organ] = _per_roi_diagnostic_entry(
                active=True, inactive_reason=None,
                dvh_loss=organ_loss.detach().cpu().item(),
                target_dmean=target_dmean.detach().cpu().item(),
                predicted_dmean=predicted_dmean.detach().cpu().item(),
                target_support=ref_sizes[organ], predicted_support=pred_sizes[organ],
                curve_mode=curve_mode, curve_unit=curve_unit,
            )
        if not active:
            total = prediction_numerators.sum() * 0.0; no_active = True
        else:
            denom = sum(self.config.organ_weights[organ] for organ in active)
            total = sum(self.config.organ_weights[organ] * per_organ[organ] for organ in active) / denom; no_active = False
        diagnostics = {
            "no_active_organs": no_active,
            "fixed_support": (
                "M2*C_D_RS" if self.config.organ_modes else "M2*C_safe"
            ),
            "reference_support": "M1",
            "spatial_streaming": True,
            "single_pass_spatial_stream": True,
            "dose_representation": _dose_representation_metadata(
                metadata,
                self.config.epsilon,
                mode_schema_version=self.config.mode_schema_version,
                organ_modes=self.config.organ_modes,
            ),
            "per_roi": per_roi,
        }
        return DoseLossResult(total, reference_curves, prediction_curves, per_organ, tuple(active), tuple(inactive), reasons, ref_sizes, pred_sizes, diagnostics)
    def forward(self, *, native_c1_dose, native_c1_organs, fixed_c2_organs, native_c1_geometry, fixed_c2_geometry, metadata, warped_c1_dose_on_c2=None, valid_coverage=None, warped_c1_dose_chunks=None, frozen_c2_dose_support=None, residual_transform_validity=None):
        if self._uses_zero_proxy:
            if warped_c1_dose_chunks is not None:
                return self._forward_chunked_zero_proxy(
                    native_c1_dose=native_c1_dose,
                    native_c1_organs=native_c1_organs,
                    warped_c1_dose_chunks=warped_c1_dose_chunks,
                    fixed_c2_organs=fixed_c2_organs,
                    native_c1_geometry=native_c1_geometry,
                    fixed_c2_geometry=fixed_c2_geometry,
                    metadata=metadata,
                    frozen_c2_dose_support=frozen_c2_dose_support,
                )
            return self._forward_full_zero_proxy(
                native_c1_dose=native_c1_dose,
                native_c1_organs=native_c1_organs,
                warped_c1_dose_on_c2=warped_c1_dose_on_c2,
                fixed_c2_organs=fixed_c2_organs,
                valid_coverage=valid_coverage,
                frozen_c2_dose_support=frozen_c2_dose_support,
                residual_transform_validity=residual_transform_validity,
                native_c1_geometry=native_c1_geometry,
                fixed_c2_geometry=fixed_c2_geometry,
                metadata=metadata,
            )
        if warped_c1_dose_chunks is not None:
            return self._forward_chunked(native_c1_dose=native_c1_dose, native_c1_organs=native_c1_organs, warped_c1_dose_chunks=warped_c1_dose_chunks, fixed_c2_organs=fixed_c2_organs, native_c1_geometry=native_c1_geometry, fixed_c2_geometry=fixed_c2_geometry, metadata=metadata)
        if not isinstance(native_c1_geometry, SpatialGeometry) or not isinstance(fixed_c2_geometry, SpatialGeometry): raise TypeError("dose geometries must be SpatialGeometry")
        d1 = _volume(native_c1_dose, native_c1_geometry, "native_c1_dose"); d_final = _volume(warped_c1_dose_on_c2, fixed_c2_geometry, "warped_c1_dose_on_c2"); coverage = _volume(valid_coverage, fixed_c2_geometry, "valid_coverage")
        if bool((d1 < -1e-6).any()) or bool((d_final < 0).any()) or bool((coverage < 0).any()) or bool((coverage > 1 + COVERAGE_ROUNDOFF_TOLERANCE).any()): raise ValueError("dose must be nonnegative and coverage must be in [0,1]")
        d1 = d1.detach(); coverage = coverage.detach()
        positive = [organ for organ, weight in self.config.organ_weights.items() if weight > 0]; missing = [organ for organ in positive if organ not in native_c1_organs or organ not in fixed_c2_organs]
        if missing: raise ValueError(f"positive-weight organs missing from both grids: {missing}")
        bins_pred = self.config.dose_bins_gy.to(device=d_final.device, dtype=d_final.dtype)
        bins_ref = self.config.dose_bins_gy.to(device=d1.device, dtype=d1.dtype)
        native_voxel_cc = _voxel_volume_cc(native_c1_geometry)
        fixed_voxel_cc = _voxel_volume_cc(fixed_c2_geometry)
        reference_curves = {}; prediction_curves = {}; per_organ = {}; per_roi = {}; active = []; inactive = []; reasons = {}; ref_sizes = {}; pred_sizes = {}
        for organ, weight in self.config.organ_weights.items():
            mode = self.config.mode_for(organ)
            curve_mode = mode if self.config.organ_modes else None
            curve_unit = (
                ("cc" if mode == "absolute_cc" else "fraction")
                if self.config.organ_modes else None
            )
            if weight == 0:
                inactive.append(organ); reasons[organ] = "inactive_by_weight"
                per_roi[organ] = _per_roi_diagnostic_entry(
                    active=False, inactive_reason=reasons[organ], dvh_loss=None,
                    target_dmean=None, predicted_dmean=None,
                    target_support=None, predicted_support=None,
                    curve_mode=curve_mode, curve_unit=curve_unit,
                )
                continue
            m1 = _volume(native_c1_organs[organ], native_c1_geometry, f"native mask {organ}").to(d1).detach(); m2 = _volume(fixed_c2_organs[organ], fixed_c2_geometry, f"fixed mask {organ}").to(d_final).detach()
            if bool((m1 < 0).any()) or bool((m1 > 1).any()) or bool((m2 < 0).any()) or bool((m2 > 1).any()): raise ValueError("organ masks must be in [0,1]")
            ref_support = m1.sum(); pred_support = (m2 * coverage).sum(); ref_sizes[organ] = float(ref_support.item()); pred_sizes[organ] = float(pred_support.item())
            if bool(ref_support <= self.config.epsilon):
                inactive.append(organ); reasons[organ] = "empty_native_support"
                per_roi[organ] = _per_roi_diagnostic_entry(
                    active=False, inactive_reason=reasons[organ], dvh_loss=None,
                    target_dmean=None, predicted_dmean=None,
                    target_support=ref_sizes[organ], predicted_support=pred_sizes[organ],
                    curve_mode=curve_mode, curve_unit=curve_unit,
                )
                continue
            if bool(pred_support <= self.config.epsilon):
                inactive.append(organ); reasons[organ] = "empty_prediction_support"
                per_roi[organ] = _per_roi_diagnostic_entry(
                    active=False, inactive_reason=reasons[organ], dvh_loss=None,
                    target_dmean=None, predicted_dmean=None,
                    target_support=ref_sizes[organ], predicted_support=pred_sizes[organ],
                    curve_mode=curve_mode, curve_unit=curve_unit,
                )
                continue
            if mode == "absolute_cc":
                ref_curve = _streamed_curve(
                    d1, m1, bins_ref, self.config.temperature_per_gy, None
                ) * native_voxel_cc
                pred_curve = _streamed_curve(
                    d_final, m2 * coverage, bins_pred,
                    self.config.temperature_per_gy, None,
                ) * fixed_voxel_cc
                reference_volume_cc = (ref_support * native_voxel_cc).to(pred_curve)
                organ_loss = (
                    (pred_curve - ref_curve.to(pred_curve)) / reference_volume_cc
                ).square().mean()
            else:
                ref_curve = _streamed_curve(d1, m1, bins_ref, self.config.temperature_per_gy, ref_support + self.config.epsilon)
                pred_curve = _streamed_curve(d_final, m2 * coverage, bins_pred, self.config.temperature_per_gy, pred_support + self.config.epsilon)
                organ_loss = (pred_curve - ref_curve.to(pred_curve)).square().mean()
            with torch.no_grad():
                target_dmean = (d1 * m1).sum() / (ref_support + self.config.epsilon)
                predicted_dmean = (d_final * (m2 * coverage)).sum() / (pred_support + self.config.epsilon)
            reference_curves[organ] = ref_curve
            prediction_curves[organ] = pred_curve
            per_organ[organ] = organ_loss
            active.append(organ)
            per_roi[organ] = _per_roi_diagnostic_entry(
                active=True, inactive_reason=None,
                dvh_loss=organ_loss.detach().cpu().item(),
                target_dmean=target_dmean.detach().cpu().item(),
                predicted_dmean=predicted_dmean.detach().cpu().item(),
                target_support=ref_sizes[organ], predicted_support=pred_sizes[organ],
                curve_mode=curve_mode, curve_unit=curve_unit,
            )
        if not active: total = d_final.sum() * 0.0; no_active = True
        else: denom = sum(self.config.organ_weights[organ] for organ in active); total = sum(self.config.organ_weights[organ] * per_organ[organ] for organ in active) / denom; no_active = False
        return DoseLossResult(
            total, reference_curves, prediction_curves, per_organ,
            tuple(active), tuple(inactive), reasons, ref_sizes, pred_sizes,
            {
                "no_active_organs": no_active,
                "fixed_support": (
                    "M2*C_D_RS" if self.config.organ_modes else "M2*C_safe"
                ),
                "reference_support": "M1",
                "dose_representation": _dose_representation_metadata(
                    metadata,
                    self.config.epsilon,
                    mode_schema_version=self.config.mode_schema_version,
                    organ_modes=self.config.organ_modes,
                ),
                "per_roi": per_roi,
            },
        )
