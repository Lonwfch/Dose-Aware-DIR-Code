"""Exact finite-difference Jacobians with one full query-adjoint buffer.

The original primitive owns all arithmetic and stencil validity. Each output
core uses its original one-plane z halo. First-order backward recomputes one
halo and accumulates its VJP directly, avoiding a native-shaped slice-scatter
adjoint for every checkpoint. Dense query/determinant/adjoint storage remains.
"""
from __future__ import annotations
import torch
from torch.autograd.function import once_differentiable
from src.stage1.geometry import SpatialGeometry
from src.stage2.jacobian import physical_pull_jacobian
from src.stage2.lazy_context import LazyStage2FieldContext


def _release_completed_cuda_workspace(device):
    if device.type == 'cuda':
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


class _ChunkedJacobianAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, phi, validity, geometry, chunk_depth):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(phi, validity)
        spans = []
        depth = geometry.shape_zyx[0]
        _release_completed_cuda_workspace(phi.device)
        determinant = phi.new_empty(phi.shape[:-1])
        stencil = torch.empty(phi.shape[:-1], dtype=torch.bool, device=phi.device)
        for start in range(0, depth, chunk_depth):
            stop = min(start + chunk_depth, depth)
            left, right = max(0, start - 1), min(depth, stop + 1)
            slab_origin = geometry.origin_xyz_mm + geometry.direction_xyz[:, 2] * geometry.spacing_xyz_mm[2] * left
            slab_geometry = SpatialGeometry((right - left, *geometry.shape_zyx[1:]),
                geometry.spacing_xyz_mm, tuple(slab_origin), geometry.direction_xyz,
                coordinate_system=geometry.coordinate_system)
            spans.append((start, stop, left, right, slab_geometry))
            det, valid = physical_pull_jacobian(phi[:, left:right], slab_geometry,
                validity=validity[:, left:right])
            lo, hi = start - left, stop - left
            determinant[:, start:stop].copy_(det[:, lo:hi])
            stencil[:, start:stop].copy_(valid[:, lo:hi])
            del det, valid
            _release_completed_cuda_workspace(phi.device)
        ctx.spans = tuple(spans)
        ctx.mark_non_differentiable(stencil)
        return determinant, stencil

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_determinant, _grad_stencil):
        phi, validity = ctx.saved_tensors
        _release_completed_cuda_workspace(phi.device)
        gradient = torch.zeros_like(phi)
        if grad_determinant is None:
            return gradient, None, None, None
        for start, stop, left, right, slab_geometry in reversed(ctx.spans):
            with torch.enable_grad():
                query = phi[:, left:right].detach().requires_grad_(True)
                det, valid = physical_pull_jacobian(query, slab_geometry,
                    validity=validity[:, left:right])
                core = det[:, start - left:stop - left]
                if core.requires_grad:
                    contribution, = torch.autograd.grad(core, query,
                        grad_outputs=grad_determinant[:, start:stop],
                        retain_graph=False, create_graph=False)
                else:
                    contribution = torch.zeros_like(query)
            gradient[:, left:right].add_(contribution)
            del contribution, core, det, valid, query
            _release_completed_cuda_workspace(phi.device)
        return gradient, None, None, None


def chunked_displacement_jacobian(phi, geometry, *, validity, chunk_depth=8):
    if type(chunk_depth) is not int or chunk_depth < 1:
        raise ValueError('positive integer chunk depth required')
    if tuple(phi.shape[1:4]) != geometry.shape_zyx:
        raise ValueError('native map geometry mismatch')
    return _ChunkedJacobianAdjoint.apply(phi, validity, geometry, chunk_depth)

class DisplacementFieldContext(LazyStage2FieldContext):
    """Use unchanged shared fields with an exact halo-slab Jacobian workspace."""
    def __init__(self, *args, dose_sampling_policy="original", resource_check=None,
                 boundary_policy_context=None, **kwargs):
        if dose_sampling_policy not in {"original", "full_geometry_source_v1"}:
            raise ValueError("unsupported displacement dose sampling policy")
        if resource_check is not None and not callable(resource_check):
            raise TypeError("displacement resource check must be callable or None")
        super().__init__(*args, **kwargs)
        if boundary_policy_context is not None:
            from src.stage2.image_face_boundary_policy_v1 import ImageFaceBoundaryPolicyContextV1
            if type(boundary_policy_context) is not ImageFaceBoundaryPolicyContextV1:
                raise TypeError("boundary policy context must be the exact original typed context")
            boundary_policy_context.assert_geometry_v1(self.geometry)
        self.dose_sampling_policy = dose_sampling_policy
        self.displacement_resource_check = resource_check
        self.boundary_policy_context = boundary_policy_context

    def _transform(self):
        self._ensure_transform_budget()
        if self._phi is None or self._validity is None:
            from src.stage2.parameterized_displacement import displacement_to_pull
            self._phi, self._validity = displacement_to_pull(self.velocity, self.geometry)
        return self._phi, self._validity

    def _sampling_indices(self, start_z, stop_z, displacement=None):
        from src.stage2.transform import residual_displacement_indices_xyz
        value = self.velocity[:, :, start_z:stop_z] if displacement is None else displacement
        indices, _ = residual_displacement_indices_xyz(value.movedim(1, -1), self.geometry,
            flat_start=start_z*self.geometry.shape_zyx[1]*self.geometry.shape_zyx[2])
        return indices

    def _warp_moving(self, source, phi, source_geometry, *, start_z, stop_z,
                     displacement=None, source_z_offset=0):
        from src.stage2.transform import warp_displacement, residual_displacement_indices_xyz, _warp_pull_from_indices
        value = self.velocity[:, :, start_z:stop_z] if displacement is None else displacement
        flat_start = start_z*self.geometry.shape_zyx[1]*self.geometry.shape_zyx[2]
        if source_z_offset == 0 and source_geometry is self.geometry:
            return warp_displacement(source, value, self.geometry, flat_start=flat_start)
        # The legacy bounded source slab is a known integer slice of this very
        # grid. Subtract that exact offset; do not reconstruct its rounded world origin.
        indices, valid = residual_displacement_indices_xyz(value.movedim(1, -1),
            self.geometry, flat_start=flat_start)
        indices = indices - indices.new_tensor((0, 0, source_z_offset))
        return _warp_pull_from_indices(source, indices, valid, source_geometry,
            mode="linear", validity=None, return_validity=False)

    def moving_chunks(self, names, *, chunk_z=None, halo_z=0, crop_to_core=True, working_fields=None):
        if self.dose_sampling_policy == "full_geometry_source_v1" and tuple(names) == ("D_RS",):
            from src.stage2.displacement_dose_stream_v1 import FullGeometryDisplacementDoseStream
            return FullGeometryDisplacementDoseStream(
                self, chunk_z=self.chunk_depth if chunk_z is None else chunk_z,
                halo_z=halo_z, crop_to_core=crop_to_core, working_fields=working_fields,
            )
        return super().moving_chunks(
            names, chunk_z=chunk_z, halo_z=halo_z,
            crop_to_core=crop_to_core, working_fields=working_fields,
        )

    def release(self):
        self.__dict__.pop("_full_geometry_displacement_dose_source_v1", None)
        self.__dict__.pop("boundary_policy_context", None)
        super().release()

    def jacobian(self):
        if not self.requirements.needs_jacobian:raise KeyError('Jacobian was not declared')
        if self._det is None or self._jacobian_validity is None:
            phi,validity=self._transform()
            self._det,self._jacobian_validity=chunked_displacement_jacobian(
                phi,self.geometry,validity=validity,chunk_depth=self.chunk_depth)
        return self._det,self._jacobian_validity
