"""Whole-organ zero-proxy dose-loss math and historical binding interfaces.

This module is a source-preparation candidate. Production admission additionally
requires a source-closed P021 input builder and an independently checked source-
zero proof; this module alone does not admit a patient run.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Iterable

import torch

from src.losses.dose.base import DoseLoss, DoseLossResult
from src.losses.dose.soft_dvh import _ChunkSoftDVH, _zero_anchored_curve
from src.stage1.geometry import SpatialGeometry
from src.stage1.types import SpatialVolume
from src.stage2.lazy_context import Stage2FieldRequirements


ORGAN_ORDER = ("Heart", "Lung_L", "Lung_R", "SpinalCanal", "esophagus")
RELATIVE_MODE = "whole_organ_zero_proxy_relative_fraction"
MIXED_MODE = "mixed_spinal_absolute_cc_v1"
MIXED_POSITIVE_BINS_MODE_V2 = "mixed_spinal_absolute_positive_bins_fixed52_v2"
MIXED_ORGAN_MODES = MappingProxyType({n: "absolute_cc" if n == "SpinalCanal" else "relative_fraction" for n in ORGAN_ORDER})
DOSE_BINS_GY = tuple(float(value) for value in range(52))
TEMPERATURE_PER_GY = 2.0
EPSILON = 1e-6

P021_EXPECTED_BINDING = MappingProxyType({})


def _data(value: Any) -> Any:
    return value.data if type(value) is SpatialVolume else value


def _tensor(value: Any, name: str) -> torch.Tensor:
    result = torch.as_tensor(_data(value))
    if result.ndim != 3:
        raise ValueError(f"{name} must be a three-dimensional z,y,x volume")
    if not result.is_floating_point():
        result = result.to(torch.float32)
    return result


def _mask_mapping(value: Mapping[str, Any], geometry: SpatialGeometry, name: str) -> dict[str, torch.Tensor]:
    if (
        not isinstance(value, Mapping)
        or any(type(key) is not str for key in value)
        or not set(ORGAN_ORDER).issubset(set(value.keys()))
    ):
        raise ValueError(f"{name} must contain the five required organ names {ORGAN_ORDER}")
    # The objective order is frozen independently of the RTSTRUCT's source order.
    result: dict[str, torch.Tensor] = {}
    for organ in ORGAN_ORDER:
        mask = _tensor(value[organ], f"{name}.{organ}")
        if tuple(mask.shape) != geometry.shape_zyx:
            raise ValueError(f"{name}.{organ} shape must match its geometry")
        if not bool(torch.isfinite(mask).all()) or bool((mask < 0).any()) or bool((mask > 1).any()):
            raise ValueError(f"{name}.{organ} must be finite and in [0,1]")
        result[organ] = mask.detach()
    return result


def _support_gate(value: Any, geometry: SpatialGeometry, name: str) -> torch.Tensor:
    support = _tensor(value, name)
    if tuple(support.shape) != geometry.shape_zyx:
        raise ValueError(f"{name} shape must match its geometry")
    if not bool(torch.isfinite(support).all()) or bool((support < 0).any()) or bool((support > 1.0 + 1e-6).any()):
        raise ValueError(f"{name} must be finite and in [0,1]")
    # Availability is binary by contract. Fractional C_D_RS values indicate
    # interpolation confidence but never fractionalize anatomy or DVH mass.
    return support.detach()


def _voxel_volume_cc(geometry: SpatialGeometry) -> float:
    return math.prod(float(value) for value in geometry.spacing_xyz_mm) / 1000.0


@dataclass(frozen=True)
class FullOrganZeroProxyConfig:
    organ_names: tuple[str, ...] = ORGAN_ORDER
    organ_weights: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType({name: 1.0 for name in ORGAN_ORDER})
    )
    dose_bins_gy: tuple[float, ...] = DOSE_BINS_GY
    temperature_per_gy: float = TEMPERATURE_PER_GY
    epsilon: float = EPSILON
    mode: str = RELATIVE_MODE
    organ_modes: Mapping[str, str] | None = None
    schema_version: int = 1
    patient_grid: bool = False

    def __post_init__(self) -> None:
        if type(self.organ_names) is not tuple or self.organ_names != ORGAN_ORDER:
            raise ValueError("organ_names must be the exact frozen all-five order")
        if not isinstance(self.organ_weights, Mapping) or tuple(self.organ_weights) != ORGAN_ORDER:
            raise ValueError("organ_weights must bind all five organs in frozen order")
        weights = {name: self.organ_weights[name] for name in ORGAN_ORDER}
        if any(type(value) not in (int, float) or float(value) != 1.0 for value in weights.values()):
            raise ValueError("this approved P021 primary requires weight 1.0 for each organ")
        if type(self.patient_grid) is not bool:
            raise ValueError("patient_grid must be boolean")
        bins = tuple(float(value) for value in self.dose_bins_gy)
        if self.patient_grid:
            from src.losses.dose.patient_dose_grid_v1 import patient_dose_bins_v1
            if len(bins) < 2 or bins != patient_dose_bins_v1(bins[-1], len(bins)):
                raise ValueError("Expected the inclusive, equally spaced patient dose grid")
        elif bins != DOSE_BINS_GY:
            raise ValueError("P021 full-organ mode requires bins 0..51 Gy at 1 Gy spacing")
        if type(self.temperature_per_gy) not in (int, float) or float(self.temperature_per_gy) != TEMPERATURE_PER_GY:
            raise ValueError("P021 full-organ mode requires temperature_per_gy=2.0")
        if type(self.epsilon) not in (int, float) or float(self.epsilon) != EPSILON:
            raise ValueError("P021 full-organ mode requires epsilon=1e-6")
        if self.mode == RELATIVE_MODE and self.organ_modes is None:
            modes = {n: "relative_fraction" for n in ORGAN_ORDER}
        elif self.mode in {MIXED_MODE, MIXED_POSITIVE_BINS_MODE_V2} and self.organ_modes is not None and dict(self.organ_modes) == dict(MIXED_ORGAN_MODES):
            modes = dict(MIXED_ORGAN_MODES)
        else:
            raise ValueError("dose mode must be the original relative control or the explicit approved mixed organ modes")
        object.__setattr__(self, "organ_modes", MappingProxyType(modes))
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("schema_version must be exact integer 1")
        object.__setattr__(self, "organ_weights", MappingProxyType(weights))
        object.__setattr__(self, "dose_bins_gy", bins)


@dataclass(frozen=True)
class P021NativeC1DoseSupportBindingV1:
    support: SpatialVolume
    native_geometry: SpatialGeometry
    evidence: Mapping[str, Any]
    binding_sha256: str
    _seal: object = field(repr=False, compare=False)


@dataclass(frozen=True)
class P021SourceZeroProofV1:
    binding_sha256: str
    fixed_geometry: SpatialGeometry
    source_dose_sha256: str
    source_availability_sha256: str
    checked_voxel_count: int
    unavailable_voxel_count: int
    nonzero_unavailable_voxel_count: int
    _seal: object = field(repr=False, compare=False)


def bind_p021_native_c1_dose_support_v1(
    *, support: SpatialVolume, native_geometry: SpatialGeometry, evidence: Mapping[str, Any]
) -> P021NativeC1DoseSupportBindingV1:
    raise ValueError("Historical whole-organ case bindings are unavailable in the public release")


def verify_p021_source_zero_extension_v1(
    *, support_binding: P021NativeC1DoseSupportBindingV1,
    stage2_source_dose: Any,
    stage2_source_availability: Any,
    fixed_geometry: SpatialGeometry,
    source_dose_sha256: str,
    source_availability_sha256: str,
    chunk_depth: int = 8,
) -> P021SourceZeroProofV1:
    raise ValueError("Historical whole-organ case bindings are unavailable in the public release")


class FullOrganZeroProxyMath:
    """Non-admitting streamed mathematics for the selected relative mode."""

    def __init__(self, config: FullOrganZeroProxyConfig):
        if type(config) is not FullOrganZeroProxyConfig:
            raise TypeError("config must be exact FullOrganZeroProxyConfig")
        self.config = config

    def forward(
        self, *, native_c1_dose, native_c1_dose_support, native_c1_organs,
        fixed_c2_organs, native_c1_geometry, fixed_c2_geometry,
        frozen_c2_dose_support, warped_c1_dose_chunks, metadata=None,
        boundary_policy_context=None,
    ) -> DoseLossResult:
        if type(native_c1_geometry) is not SpatialGeometry or type(fixed_c2_geometry) is not SpatialGeometry:
            raise TypeError("dose geometries must be canonical SpatialGeometry objects")
        if boundary_policy_context is not None:
            from src.stage2.image_face_boundary_policy_v1 import ImageFaceBoundaryPolicyContextV1
            if type(boundary_policy_context) is not ImageFaceBoundaryPolicyContextV1:
                raise TypeError("boundary policy must be the exact original typed context")
            boundary_policy_context.assert_geometry_v1(fixed_c2_geometry)
        d1 = _tensor(native_c1_dose, "native C1 D1")
        if tuple(d1.shape) != native_c1_geometry.shape_zyx:
            raise ValueError("native C1 D1 shape must match its geometry")
        if not bool(torch.isfinite(d1).all()) or bool((d1 < -1e-6).any()):
            raise ValueError("native C1 D1 must be finite and nonnegative")
        source_gate = _support_gate(native_c1_dose_support, native_c1_geometry, "native B1")
        fixed_gate = _support_gate(frozen_c2_dose_support, fixed_c2_geometry, "frozen target B0")
        native_masks = _mask_mapping(native_c1_organs, native_c1_geometry, "native M1")
        fixed_masks = _mask_mapping(fixed_c2_organs, fixed_c2_geometry, "fixed M2")

        device = torch.device(getattr(warped_c1_dose_chunks, "device", d1.device))
        dtype = d1.dtype if d1.is_floating_point() else torch.float32
        bins = torch.tensor(self.config.dose_bins_gy, device=device, dtype=dtype)
        count = len(ORGAN_ORDER)
        native_numerators = torch.zeros((count, bins.numel()), device=device, dtype=dtype)
        native_full_counts = torch.zeros((count,), device="cpu", dtype=torch.float64)
        native_supported_counts = torch.zeros_like(native_full_counts)
        for start in range(0, native_c1_geometry.shape_zyx[0], 8):
            stop = min(native_c1_geometry.shape_zyx[0], start + 8)
            d = d1[start:stop].detach().to(device=device, dtype=dtype)
            gate = source_gate[start:stop].to(device=device) > 0
            masks = [native_masks[name][start:stop].to(device=device, dtype=dtype) for name in ORGAN_ORDER]
            numerators, _unused = _ChunkSoftDVH.apply(d, gate.to(dtype), bins, TEMPERATURE_PER_GY, *masks)
            native_numerators = native_numerators + numerators
            for index, organ in enumerate(ORGAN_ORDER):
                mask_cpu = native_masks[organ][start:stop].to(device="cpu", dtype=torch.float64)
                gate_cpu = (source_gate[start:stop].to(device="cpu") > 0).to(torch.float64)
                native_full_counts[index] += mask_cpu.sum()
                native_supported_counts[index] += (mask_cpu * gate_cpu).sum()

        target_numerators = torch.zeros((count, bins.numel()), device=device, dtype=dtype)
        target_full_counts = torch.zeros((count,), device="cpu", dtype=torch.float64)
        target_supported_counts = torch.zeros_like(target_full_counts)
        expected_z = 0
        invalid_total = torch.zeros((), device=device, dtype=torch.int64)
        boundary_totals = {
            "invalid_residual_voxel_count": 0,
            "image_face_outward_count": 0,
            "interior_crossing_count": 0,
            "nonfinite_count": 0,
            "organ_domain_voxel_count": 0,
            "organ_invalid_residual_voxel_count": 0,
            "organ_image_face_outward_count": 0,
            "organ_interior_crossing_count": 0,
            "organ_nonfinite_count": 0,
        }
        boundary_face_totals = {"x_min": 0, "x_max": 0, "y_min": 0, "y_max": 0, "z_min": 0, "z_max": 0}
        saw_chunk = False
        for chunk in warped_c1_dose_chunks:
            if not isinstance(chunk, (tuple, list)) or len(chunk) != 4:
                raise ValueError("dose stream rows must be (core, halo, fields, validity)")
            core, halo, fields, validity_value = chunk
            if not isinstance(core, slice) or type(core.start) is not int or type(core.stop) is not int or core.step not in (None, 1):
                raise ValueError("dose stream core must be a contiguous z slice")
            if core.start != expected_z or core.stop <= core.start or core.stop > fixed_c2_geometry.shape_zyx[0]:
                raise ValueError("dose stream must cover the fixed grid once in contiguous order")
            if not isinstance(halo, slice) or type(halo.start) is not int or type(halo.stop) is not int or halo.step not in (None, 1) or halo.start > core.start or halo.stop < core.stop:
                raise ValueError("dose stream halo must contain its core slice")
            if not isinstance(fields, Mapping) or "D_RS" not in fields:
                raise ValueError("dose stream must provide only the authenticated D_RS field")
            dose = torch.as_tensor(fields["D_RS"])
            core_len = core.stop - core.start
            expected_shape = (core_len, *fixed_c2_geometry.shape_zyx[1:])
            if tuple(dose.shape) != expected_shape or not dose.is_floating_point():
                raise ValueError("warped D_RS chunk shape/dtype mismatch")
            if dose.dtype != dtype:
                raise ValueError("native and warped dose must use the same original floating dtype")
            if dose.device != device:
                raise ValueError("all streamed dose chunks must use the authenticated stream device")
            if not bool(torch.isfinite(dose).all()) or bool((dose < 0).any()):
                raise ValueError("warped D_RS must be finite and nonnegative")
            validity = torch.as_tensor(validity_value, device=dose.device)
            if tuple(validity.shape) != expected_shape:
                raise ValueError("residual validity shape must match the D_RS core")
            if validity.is_floating_point() and not bool(torch.isfinite(validity).all()):
                raise ValueError("residual validity must be finite")
            if validity.dtype != torch.bool and bool(((validity != 0) & (validity != 1)).any()):
                raise ValueError("residual validity must be boolean")
            validity = validity.to(torch.bool).detach()
            organ_union = torch.zeros(expected_shape, device=dose.device, dtype=torch.bool)
            target_masks = []
            for name in ORGAN_ORDER:
                # Production provider keeps full anatomical masks on the host.
                # Pass their slab views directly: the original statistics
                # primitive casts only for computation, while saved backward
                # inputs can alias the already retained CPU mask storage.
                mask = fixed_masks[name][core]
                target_masks.append(mask)
                organ_union |= (mask > 0).to(device=dose.device)
            if boundary_policy_context is None:
                if bool((organ_union & ~validity).any()):
                    raise ValueError("invalid residual mapping inside full fixed organ anatomy")
            else:
                boundary_report = boundary_policy_context.audit_chunk_v1(core, validity, organ_union)
                nonface_inside = (boundary_report["organ_interior_crossing_count"]
                                  + boundary_report["organ_nonfinite_count"])
                if nonface_inside:
                    raise ValueError("invalid non-face residual mapping inside full fixed organ anatomy")
                for key in boundary_totals:
                    boundary_totals[key] += boundary_report[key]
                for key, value in boundary_report["image_face_outward_by_face_counts"].items():
                    boundary_face_totals[key] += value
            invalid_total = invalid_total + (~validity).sum()
            # Keep saved availability boolean and on the host instead of
            # retaining an additional float GPU-to-CPU copy for every chunk.
            gate = fixed_gate[core].to(device="cpu") > 0
            target_nums, _unused = _ChunkSoftDVH.apply(
                dose, gate, bins.to(device=dose.device), TEMPERATURE_PER_GY,
                *target_masks,
            )
            target_numerators = target_numerators + target_nums
            for index, name in enumerate(ORGAN_ORDER):
                mask_cpu = fixed_masks[name][core].to(device="cpu", dtype=torch.float64)
                gate_cpu = (fixed_gate[core].to(device="cpu") > 0).to(torch.float64)
                target_full_counts[index] += mask_cpu.sum()
                target_supported_counts[index] += (mask_cpu * gate_cpu).sum()
            expected_z = core.stop
            saw_chunk = True
        if not saw_chunk or expected_z != fixed_c2_geometry.shape_zyx[0]:
            raise ValueError("dose stream is empty or does not cover the full target geometry")

        q1 = _voxel_volume_cc(native_c1_geometry)
        q2 = _voxel_volume_cc(fixed_c2_geometry)
        native_volumes = native_full_counts * q1
        target_volumes = target_full_counts * q2
        native_available = native_supported_counts * q1
        target_available = target_supported_counts * q2
        if bool((native_volumes <= 0).any()) or bool((target_volumes <= 0).any()):
            raise ValueError("all five full anatomical masks must have positive volume")

        reference_curves: dict[str, torch.Tensor] = {}
        prediction_curves: dict[str, torch.Tensor] = {}
        reference_cc: dict[str, torch.Tensor] = {}
        prediction_cc: dict[str, torch.Tensor] = {}
        absolute_reference: dict[str, torch.Tensor] = {}
        absolute_prediction: dict[str, torch.Tensor] = {}
        per_organ: dict[str, torch.Tensor] = {}
        per_organ_absolute: dict[str, torch.Tensor] = {}
        for index, organ in enumerate(ORGAN_ORDER):
            full1 = native_full_counts[index].to(device=device, dtype=dtype)
            full2 = target_full_counts[index].to(device=device, dtype=dtype)
            avail1 = native_supported_counts[index].to(device=device, dtype=dtype)
            avail2 = target_supported_counts[index].to(device=device, dtype=dtype)
            curve1_cc = _zero_anchored_curve(
                native_numerators[index], avail1, bins, TEMPERATURE_PER_GY, full1
            ) * q1
            curve2_cc = _zero_anchored_curve(
                target_numerators[index], avail2, bins, TEMPERATURE_PER_GY, full2
            ) * q2
            vol1 = native_volumes[index].to(device=device, dtype=dtype)
            vol2 = target_volumes[index].to(device=device, dtype=dtype)
            curve1 = curve1_cc / vol1
            curve2 = curve2_cc / vol2
            curve1 = torch.cat((torch.ones_like(curve1[:1]), curve1[1:]))
            curve2 = torch.cat((torch.ones_like(curve2[:1]), curve2[1:]))
            relative_loss = (curve2 - curve1.to(curve2)).square().mean()
            absolute_difference = (curve2_cc - curve1_cc.to(curve2_cc)) / vol1
            full_absolute_loss = absolute_difference.square().mean()
            objective_absolute_loss = full_absolute_loss
            if self.config.mode == MIXED_POSITIVE_BINS_MODE_V2 and organ == "SpinalCanal":
                # The anchored zero bin is the fixed complete-mask volume, so
                # this explicit v2 objective omits only that constant term.
                # Retain the full sample count in the denominator.
                objective_absolute_loss = absolute_difference[1:].square().sum() / absolute_difference.numel()
            reference_curves[organ] = curve1
            prediction_curves[organ] = curve2
            reference_cc[organ] = curve1_cc.detach()
            prediction_cc[organ] = curve2_cc.detach()
            absolute_reference[organ] = (curve1_cc / vol1).detach()
            absolute_prediction[organ] = (curve2_cc / vol1).detach()
            per_organ[organ] = objective_absolute_loss if self.config.organ_modes[organ] == "absolute_cc" else relative_loss
            per_organ_absolute[organ] = full_absolute_loss.detach()
        loss = sum(self.config.organ_weights[name] * per_organ[name] for name in ORGAN_ORDER) / sum(self.config.organ_weights.values())
        normalized_absolute_loss = sum(
            self.config.organ_weights[name] * per_organ_absolute[name] for name in ORGAN_ORDER
        ) / sum(self.config.organ_weights.values())
        full1_out = {name: float(native_volumes[i].item()) for i, name in enumerate(ORGAN_ORDER)}
        full2_out = {name: float(target_volumes[i].item()) for i, name in enumerate(ORGAN_ORDER)}
        available1_out = {name: float(native_available[i].item()) for i, name in enumerate(ORGAN_ORDER)}
        available2_out = {name: float(target_available[i].item()) for i, name in enumerate(ORGAN_ORDER)}
        invalid_total_count = int(invalid_total.detach().cpu().item())
        diag = {
            "schema": "p021_full_organ_zero_proxy_relative_v1",
            "mode": self.config.mode,
            "organ_modes": dict(self.config.organ_modes),
            "normalized_absolute_reference": "fixed_native_C1_full_organ_volume",
            "relative_per_organ_losses": {n: float((prediction_curves[n] - reference_curves[n].to(prediction_curves[n])).square().mean().detach().cpu()) for n in ORGAN_ORDER},
            "organ_order": ORGAN_ORDER,
            "dose_bins_gy": self.config.dose_bins_gy,
            "temperature_per_gy": TEMPERATURE_PER_GY,
            "denominator_policy": "separate full M1/V1 and M2/V2; no coverage or availability cropping",
            "source_availability": "native B1 from exact C1 plan-1 support; positive bins only",
            "target_availability": "frozen B_target=1{C_D_RS>0}; applied after residual sampling",
            "source_zero_policy": "D_RS must be zero off source C_D_RS before residual sampling",
            "zero_assigned_dose_gy": 0.0,
            "native_full_volume_cc": full1_out,
            "target_full_volume_cc": full2_out,
            "native_available_volume_cc": available1_out,
            "target_frozen_available_volume_cc": available2_out,
            "native_zero_assigned_volume_cc": {n: full1_out[n] - available1_out[n] for n in ORGAN_ORDER},
            "target_zero_assigned_volume_cc": {n: full2_out[n] - available2_out[n] for n in ORGAN_ORDER},
            "normalized_absolute_loss": float(normalized_absolute_loss.detach().cpu().item()),
            "normalized_absolute_per_organ_losses": {n: float(v.detach().cpu().item()) for n, v in per_organ_absolute.items()},
            "normalized_absolute_reference_curves": {n: v.detach().cpu().tolist() for n, v in absolute_reference.items()},
            "normalized_absolute_prediction_curves": {n: v.detach().cpu().tolist() for n, v in absolute_prediction.items()},
            "reference_curves_cc": {n: v.detach().cpu().tolist() for n, v in reference_cc.items()},
            "prediction_curves_cc": {n: v.detach().cpu().tolist() for n, v in prediction_cc.items()},
            "invalid_mapping_voxel_count_outside_anatomy": (
                invalid_total_count - boundary_totals["organ_invalid_residual_voxel_count"]
                if boundary_policy_context is not None else invalid_total_count
            ),
            "invalid_mapping_voxel_count_inside_anatomy": (
                boundary_totals["organ_invalid_residual_voxel_count"]
                if boundary_policy_context is not None else 0
            ),
            "residual_validity_is_not_a_mask_denominator": True,
        }
        if self.config.patient_grid:
            from src.losses.dose.patient_dose_grid_v1 import PATIENT_DOSE_GRID_V1
            diag["patient_dose_grid"] = {
                "schema": PATIENT_DOSE_GRID_V1, "upper_gy": self.config.dose_bins_gy[-1],
                "sample_count": len(self.config.dose_bins_gy),
            }
        if boundary_policy_context is not None:
            diag.update({
                "residual_boundary_policy": boundary_policy_context.policy_id,
                "residual_boundary_audit": {
                    **boundary_totals,
                    "image_face_outward_by_face_counts": boundary_face_totals,
                    "strict_validity_unchanged": True,
                },
            })
        return DoseLossResult(
            loss=loss,
            reference_curves=reference_curves,
            prediction_curves=prediction_curves,
            per_organ_losses=per_organ,
            active_organs=ORGAN_ORDER,
            inactive_organs=(),
            inactive_reasons=MappingProxyType({}),
            reference_support_sizes=MappingProxyType(full1_out),
            prediction_support_sizes=MappingProxyType(full2_out),
            diagnostics=MappingProxyType(diag),
        )


class FullOrganZeroProxyDVHLoss(DoseLoss):
    """Stage2 component that requires typed P021 support and source-zero proofs."""

    def __init__(
        self, config: FullOrganZeroProxyConfig, *,
        support_binding: P021NativeC1DoseSupportBindingV1,
        source_zero_proof: P021SourceZeroProofV1,
    ):
        raise ValueError("Historical whole-organ case bindings are unavailable in the public release")

    def stage2_requirements(self) -> Stage2FieldRequirements:
        return Stage2FieldRequirements(
            fixed_fields=frozenset({"C_D_RS"}),
            moving_fields=frozenset({"D_RS"}),
            native_fields=frozenset({"D1"}),
            mask_groups=frozenset({"M1", "M2"}),
            host_fixed_fields=frozenset({"C_D_RS"}),
            host_moving_fields=frozenset({"D_RS"}),
            host_native_fields=frozenset({"D1"}),
            host_mask_groups=frozenset({"M1", "M2"}),
            needs_transform=True,
            needs_jacobian=False,
        )

    def stage2_inputs(self, provider) -> Mapping[str, Any]:
        raise ValueError("Historical whole-organ case bindings are unavailable in the public release")

    def forward(self, **kwargs) -> DoseLossResult:
        return self._math.forward(**kwargs)


__all__ = [
    "DOSE_BINS_GY", "EPSILON", "FullOrganZeroProxyConfig",
    "FullOrganZeroProxyDVHLoss", "FullOrganZeroProxyMath", "ORGAN_ORDER",
    "P021_EXPECTED_BINDING", "P021NativeC1DoseSupportBindingV1",
    "P021SourceZeroProofV1", "RELATIVE_MODE",
    "bind_p021_native_c1_dose_support_v1", "verify_p021_source_zero_extension_v1",
]
