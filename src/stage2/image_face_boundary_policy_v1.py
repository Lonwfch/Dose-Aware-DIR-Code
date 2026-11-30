"""Explicit report-only accounting for residual displacement at image faces.

This policy never alters residual maps, strict validity, dose values, masks, or
loss denominators. It only identifies invalid samples caused solely by outward
crossing of an image face; interior and nonfinite invalid samples remain hard
failures in the full-organ checked domain.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import torch

from src.stage1.geometry import SpatialGeometry
from src.stage2.parameterized_displacement import (
    MAX_SAMPLE_VOXELS,
    ParameterizedDisplacementParameterization,
)
from src.stage2.transform import residual_displacement_indices_xyz

IMAGE_FACE_REPORT_ONLY_V1 = "image_face_report_only_v1"
STRICT_RESIDUAL_BOUNDARY_V1 = "strict_v1"
_CONTEXT_SEAL = object()


@dataclass(frozen=True, init=False)
class ImageFaceBoundaryPolicyContextV1:
    """Recompute original strict validity and classify it in bounded chunks.

    The context is bound to the exact original typed displacement parameterization
    and active level geometry. It accepts no caller-supplied proof of validity.
    """

    parameterization: ParameterizedDisplacementParameterization
    geometry: SpatialGeometry
    resource_check: Callable[[], None]
    policy_id: str
    _seal: object = field(repr=False, compare=False)

    def __init__(self, parameterization: ParameterizedDisplacementParameterization,
                 geometry: SpatialGeometry, resource_check: Callable[[], None]):
        if type(parameterization) is not ParameterizedDisplacementParameterization:
            raise TypeError("image-face policy requires the original typed parameterization")
        if type(geometry) is not SpatialGeometry:
            raise TypeError("image-face policy requires the exact active SpatialGeometry")
        if not callable(resource_check):
            raise TypeError("image-face policy requires the original resource check")
        if type(parameterization.coefficients) is not torch.nn.Parameter:
            raise TypeError("image-face policy requires original displacement controls")
        object.__setattr__(self, "parameterization", parameterization)
        object.__setattr__(self, "geometry", geometry)
        object.__setattr__(self, "resource_check", resource_check)
        object.__setattr__(self, "policy_id", IMAGE_FACE_REPORT_ONLY_V1)
        object.__setattr__(self, "_seal", _CONTEXT_SEAL)

    def _assert_integrity_v1(self) -> None:
        if self._seal is not _CONTEXT_SEAL or self.policy_id != IMAGE_FACE_REPORT_ONLY_V1:
            raise ValueError("image-face policy context identity is invalid")

    def assert_bound_v1(self, parameterization, geometry) -> None:
        self._assert_integrity_v1()
        if parameterization is not self.parameterization or geometry is not self.geometry:
            raise ValueError("image-face policy context is bound to another parameterization or level geometry")

    def assert_geometry_v1(self, geometry: SpatialGeometry) -> None:
        self._assert_integrity_v1()
        if geometry is not self.geometry:
            raise ValueError("image-face policy context is bound to another level geometry")

    @staticmethod
    def _empty_counts():
        return {
            "voxel_count": 0,
            "invalid_residual_voxel_count": 0,
            "image_face_outward_count": 0,
            "interior_crossing_count": 0,
            "nonfinite_count": 0,
            "organ_domain_voxel_count": 0,
            "organ_invalid_residual_voxel_count": 0,
            "organ_image_face_outward_count": 0,
            "organ_interior_crossing_count": 0,
            "organ_nonfinite_count": 0,
            "image_face_outward_by_face_counts": {
                "x_min": 0, "x_max": 0, "y_min": 0, "y_max": 0, "z_min": 0, "z_max": 0,
            },
            "core_count": 0,
            "strict_validity_unchanged": True,
        }

    def _audit_z_slab(self, z_start: int, z_stop: int, provided_validity, organ_union):
        geometry = self.geometry
        parameterization = self.parameterization
        self.resource_check()
        depth, y_size, x_size = z_stop - z_start, geometry.shape_zyx[1], geometry.shape_zyx[2]
        expected = (depth, y_size, x_size)
        if tuple(provided_validity.shape) != expected or provided_validity.dtype is not torch.bool:
            raise ValueError("provided residual validity must be boolean and match the core geometry")
        if tuple(organ_union.shape) != expected or organ_union.dtype is not torch.bool:
            raise ValueError("organ union must be boolean and match the core geometry")
        device = parameterization.coefficients.device
        if provided_validity.device != device or organ_union.device != device:
            raise ValueError("boundary audit tensors must share the original parameterization device")

        plane = y_size * x_size
        flat_start, flat_stop = z_start * plane, z_stop * plane
        with torch.no_grad():
            raw = parameterization._sample_geometry_range(
                parameterization.coefficients.detach(), geometry, flat_start, flat_stop,
                include_identity=False,
            )
            _, strict_flat = residual_displacement_indices_xyz(
                raw.unsqueeze(0), geometry, flat_start=flat_start,
            )
            strict = strict_flat.reshape(expected)
            if not torch.equal(strict, provided_validity):
                raise ValueError("streamed residual validity differs from the original strict transform")

            finite_u = torch.isfinite(raw).all(dim=-1)
            safe_u = torch.where(finite_u.unsqueeze(-1), raw, torch.zeros_like(raw).detach())
            direction = torch.tensor(geometry.direction_xyz, dtype=raw.dtype, device=device)
            spacing = torch.as_tensor(geometry.spacing_xyz_mm, dtype=raw.dtype, device=device)
            delta = torch.matmul(safe_u, direction) / spacing
            finite_map = finite_u & torch.isfinite(delta).all(dim=-1)
            flat = torch.arange(flat_start, flat_stop, dtype=torch.int64, device=device)
            z = torch.div(flat, plane, rounding_mode="floor")
            in_plane = flat - z * plane
            y = torch.div(in_plane, x_size, rounding_mode="floor")
            x = in_plane - y * x_size
            base = torch.stack((x, y, z), dim=-1).to(raw.dtype)
            limits = torch.as_tensor((x_size - 1, y_size - 1, geometry.shape_zyx[0] - 1),
                                     dtype=raw.dtype, device=device)
            lower = delta < -base
            upper = delta > (limits - base)
            outside = (lower | upper).any(dim=-1)
            # Keep componentwise face tests explicit; mixed face+interior escape is not permitted.
            face_component = (lower & (base == 0)) | (upper & (base == limits))
            interior_component = (lower & (base > 0)) | (upper & (base < limits))
            face_only = finite_map & outside & face_component.any(dim=-1) & ~interior_component.any(dim=-1)
            nonfinite = ~finite_map
            interior = finite_map & outside & ~face_only
            invalid = (~strict).reshape(-1)
            if not torch.equal(invalid, face_only | interior | nonfinite):
                raise RuntimeError("strict invalid samples were not exhaustively classified")
            organ = organ_union.reshape(-1)
            invalid = invalid.reshape(-1)
            face_only = face_only.reshape(-1)
            interior = interior.reshape(-1)
            nonfinite = nonfinite.reshape(-1)
            base = base.reshape(-1, 3)
            lower = lower.reshape(-1, 3)
            upper = upper.reshape(-1, 3)
            counts = self._empty_counts()
            counts.update({
                "voxel_count": int(strict.numel()),
                "invalid_residual_voxel_count": int(invalid.sum().item()),
                "image_face_outward_count": int(face_only.sum().item()),
                "interior_crossing_count": int(interior.sum().item()),
                "nonfinite_count": int(nonfinite.sum().item()),
                "organ_domain_voxel_count": int(organ.sum().item()),
                "organ_invalid_residual_voxel_count": int((organ & invalid).sum().item()),
                "organ_image_face_outward_count": int((organ & face_only).sum().item()),
                "organ_interior_crossing_count": int((organ & interior).sum().item()),
                "organ_nonfinite_count": int((organ & nonfinite).sum().item()),
                "core_count": 1,
            })
            face_counts = counts["image_face_outward_by_face_counts"]
            for name, axis, is_min in (("x_min", 0, True), ("x_max", 0, False),
                                      ("y_min", 1, True), ("y_max", 1, False),
                                      ("z_min", 2, True), ("z_max", 2, False)):
                face = base[:, axis] == (0 if is_min else limits[axis])
                crossing = lower[:, axis] if is_min else upper[:, axis]
                face_counts[name] = int((face_only & face & crossing).sum().item())
        self.resource_check()
        return counts

    @classmethod
    def _merge_counts(cls, reports):
        merged = cls._empty_counts()
        for report in reports:
            for key in ("voxel_count", "invalid_residual_voxel_count", "image_face_outward_count",
                        "interior_crossing_count", "nonfinite_count", "organ_domain_voxel_count",
                        "organ_invalid_residual_voxel_count", "organ_image_face_outward_count",
                        "organ_interior_crossing_count", "organ_nonfinite_count", "core_count"):
                merged[key] += report[key]
            for key, value in report["image_face_outward_by_face_counts"].items():
                merged["image_face_outward_by_face_counts"][key] += value
            merged["strict_validity_unchanged"] = merged["strict_validity_unchanged"] and report["strict_validity_unchanged"]
        return merged

    def audit_chunk_v1(self, core: slice, validity: torch.Tensor, organ_union: torch.Tensor) -> dict:
        """Audit one contiguous z chunk, rechecking original strict validity."""
        self._assert_integrity_v1()
        if (not isinstance(core, slice) or type(core.start) is not int or type(core.stop) is not int
                or core.step not in (None, 1) or core.start < 0 or core.stop <= core.start
                or core.stop > self.geometry.shape_zyx[0]):
            raise ValueError("boundary audit core must be a bounded contiguous z slice")
        expected = (core.stop - core.start, *self.geometry.shape_zyx[1:])
        if tuple(validity.shape) != expected or tuple(organ_union.shape) != expected:
            raise ValueError("boundary audit input shapes differ from core")
        plane = self.geometry.shape_zyx[1] * self.geometry.shape_zyx[2]
        if plane > MAX_SAMPLE_VOXELS:
            raise ValueError("one image z slab exceeds the bounded residual-audit sample budget")
        max_depth = max(1, min(core.stop - core.start, MAX_SAMPLE_VOXELS // max(1, plane)))
        reports = []
        for start in range(core.start, core.stop, max_depth):
            stop = min(core.stop, start + max_depth)
            lo, hi = start - core.start, stop - core.start
            reports.append(self._audit_z_slab(start, stop, validity[lo:hi], organ_union[lo:hi]))
        return self._merge_counts(reports)

    def audit_volume_v1(self, validity: torch.Tensor, organ_union: torch.Tensor) -> dict:
        """Audit a full geometry using bounded z slabs and the original model."""
        self._assert_integrity_v1()
        if tuple(validity.shape) != self.geometry.shape_zyx or tuple(organ_union.shape) != self.geometry.shape_zyx:
            raise ValueError("boundary audit volume shapes differ from active geometry")
        reports = []
        max_depth = max(1, min(self.geometry.shape_zyx[0],
                               MAX_SAMPLE_VOXELS // max(1, self.geometry.shape_zyx[1] * self.geometry.shape_zyx[2])))
        for start in range(0, self.geometry.shape_zyx[0], max_depth):
            stop = min(self.geometry.shape_zyx[0], start + max_depth)
            reports.append(self.audit_chunk_v1(slice(start, stop), validity[start:stop], organ_union[start:stop]))
        return self._merge_counts(reports)
