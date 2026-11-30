"""Full-source coordinates with slabbed dose outputs for displacement only."""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from src.stage2.chunking import plan_spatial_chunks
from src.stage2.transform import warp_pull


DOSE_SOURCE_CACHE_ATTRIBUTE = "_full_geometry_displacement_dose_source_v1"


class FullGeometryDisplacementDoseStream:
    """Retain one source scalar field, never a dense warped-dose result.

    Cropping a source changes FP32 physical/index/normalized coordinates even
    when the interpolation stencil is inside that crop. The source remains on
    its original geometry, while output and checkpoint workspaces stay slabbed.
    The provider owns and releases its one source-device tensor.
    """

    def __init__(self, context, *, chunk_z, halo_z, crop_to_core, working_fields):
        if "D_RS" not in context.requirements.moving_fields:
            raise KeyError("moving field 'D_RS' was not declared")
        self.context = context
        self.device = context.velocity.device
        self.chunk_z = chunk_z
        self.halo_z = halo_z
        self.crop_to_core = bool(crop_to_core)
        self.working_fields = max(1, int(working_fields or 1))
        self._plan = None

    def _check_resources(self):
        callback = self.context.displacement_resource_check
        if callback is not None:
            callback()

    def _source(self, phi):
        context = self.context
        staged = getattr(context, DOSE_SOURCE_CACHE_ATTRIBUTE, None)
        if staged is None:
            self._check_resources()
            source = context.bundle["D_RS"]
            if not isinstance(source, torch.Tensor) or source.ndim != 3:
                raise ValueError("displacement D_RS must be a scalar tensor Z,Y,X")
            if tuple(source.shape) != context.geometry.shape_zyx:
                raise ValueError("displacement D_RS must match the full source geometry")
            staged = source[None, None].to(device=phi.device, dtype=phi.dtype)
            setattr(context, DOSE_SOURCE_CACHE_ATTRIBUTE, staged)
            self._check_resources()
        return staged

    def _source_z_bounds(self, phi_chunk, validity_chunk):
        return 0, self.context.geometry.shape_zyx[0]

    def _source_geometry(self, source_lo, source_hi):
        if (source_lo, source_hi) != (0, self.context.geometry.shape_zyx[0]):
            raise ValueError("full-geometry displacement dose stream cannot crop its source")
        return self.context.geometry

    def __iter__(self):
        context = self.context
        phi, validity = context._transform()
        source = self._source(phi)
        if self._plan is None:
            self._plan = plan_spatial_chunks(
                context.geometry.shape_zyx,
                dtype=context.velocity.dtype,
                device=context.velocity.device,
                fields=self.working_fields,
                halo_z=self.halo_z,
                max_chunk_z=self.chunk_z,
                available_bytes=context._effective_available_bytes(),
                resident_bytes=0,
            )
        plan = self._plan
        z_size = context.geometry.shape_zyx[0]
        for start in range(0, z_size, plan.chunk_z):
            self._check_resources()
            end = min(z_size, start + plan.chunk_z)
            lo = max(0, start - plan.halo_z)
            hi = min(z_size, end + plan.halo_z)
            phi_chunk = phi[:, lo:hi]
            validity_chunk = validity[:, lo:hi]

            def sample(source_value, phi_value, u_value, *, _lo=lo, _hi=hi):
                return context._warp_moving(source_value, phi_value, context.geometry,
                    start_z=_lo, stop_z=_hi, displacement=u_value)

            u_chunk = context.velocity[:, :, lo:hi]
            if u_chunk.requires_grad:
                sampled = checkpoint(sample, source, phi_chunk, u_chunk, use_reentrant=False)
            else:
                sampled = sample(source, phi_chunk, u_chunk)
            sampled = sampled.masked_fill(~validity_chunk[:, None], 0.0)[0, 0]
            core_offset = start - lo
            if self.crop_to_core:
                sampled = sampled[core_offset:core_offset + end - start]
            core_validity = validity_chunk[0, core_offset:core_offset + end - start]
            self._check_resources()
            yield slice(start, end), slice(lo, hi), {"D_RS": sampled}, core_validity
