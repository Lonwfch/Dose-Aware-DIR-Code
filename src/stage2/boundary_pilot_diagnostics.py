"""Read-only diagnostics for the opt-in image-face SVF pilot.

The diagnostics in this module deliberately consume detached tensors and return
JSON-compatible summaries.  They never modify a parameter, participate in a
loss, or change a safety threshold.  Face margins are measured from the actual
absolute physical-LPS pull coordinates produced by scaling-and-squaring.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

from src.stage1.geometry import SpatialGeometry
from src.stage2.anatomy_fov import (
    anatomy_fov_metrics,
    identity_residual_validity,
    pull_centers_in_fov,
)
from src.stage2.coverage_reporting import coverage_metrics
from src.stage2.jacobian import (
    JACOBIAN_QUANTILE_SAMPLE_LIMIT,
    bounded_sample_stride,
    jacobian_metrics,
    physical_pull_jacobian,
)


BOUNDARY_PILOT_DIAGNOSTICS_SCHEMA_VERSION = "boundary_pilot_diagnostics_v2"
BOUNDARY_PILOT_MARGIN_TOLERANCE_MM = 1.0e-6
BOUNDARY_PILOT_FACE_ORDER = ("x0", "xlast", "y0", "ylast", "z0", "zlast")
BOUNDARY_PILOT_SNAPSHOT_NAMES = (
    "factor4.entry",
    "factor4.completion",
    "factor2.entry",
    "factor2.completion",
    "native.finalization",
)
BOUNDARY_PILOT_JACOBIAN_TILE_WORKSPACE_TARGET_BYTES = 16 * 1024 * 1024
_STREAMING_QUANTILE_SAMPLE_LIMIT = 100_000
_STATS_QUANTILE_SAMPLE_LIMIT = JACOBIAN_QUANTILE_SAMPLE_LIMIT
_QUANTILE_METHOD = "bounded_stride_sample"


def _bounded_stride_sampling_metadata(
    population_count: int,
    sample_cap: int,
) -> dict[str, int | None]:
    """Describe the actual bounded stride sample for a scalar population."""

    population_count = int(population_count)
    sample_cap = int(sample_cap)
    stride = bounded_sample_stride(population_count, sample_cap)
    sample_count = (
        0
        if population_count == 0
        else (population_count + stride - 1) // stride
    )
    if sample_count > sample_cap:
        raise AssertionError("bounded stride sample exceeds its sampling cap")
    return {
        "sample_count": int(sample_count),
        "population_count": int(population_count),
        "sampling_cap": int(sample_cap),
        "sampling_stride": None if population_count == 0 else int(stride),
    }


class _StreamingStats:
    """Bounded-memory scalar accumulator used by tiled Jacobian reporting."""

    def __init__(self) -> None:
        self.count = 0
        self.minimum = float("inf")
        self.maximum = float("-inf")
        self.total = 0.0
        self.samples: list[torch.Tensor] = []
        self.sample_count = 0
        self.sampling_strides: set[int] = set()

    def update(self, value: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        selected = torch.as_tensor(value).detach().float()
        if mask is not None:
            selected = selected[mask.to(device=selected.device, dtype=torch.bool)]
        selected = selected.reshape(-1)
        selected = selected[torch.isfinite(selected)]
        if selected.numel() == 0:
            return
        count = int(selected.numel())
        self.count += count
        self.minimum = min(self.minimum, float(selected.min().item()))
        self.maximum = max(self.maximum, float(selected.max().item()))
        self.total += float(selected.double().sum().item())
        remaining = _STREAMING_QUANTILE_SAMPLE_LIMIT - self.sample_count
        if remaining <= 0:
            return
        stride = max(1, (count + remaining - 1) // remaining)
        self.sampling_strides.add(int(stride))
        sample = selected[::stride][:remaining].cpu()
        if sample.numel():
            self.samples.append(sample)
            self.sample_count += int(sample.numel())

    def as_dict(self) -> dict[str, Any]:
        if self.count == 0:
            return _empty_stats(sample_cap=_STREAMING_QUANTILE_SAMPLE_LIMIT)
        sample = torch.cat(self.samples) if self.samples else torch.empty(0)
        if sample.numel():
            quantiles = torch.quantile(
                sample,
                torch.tensor((0.01, 0.05, 0.50, 0.95, 0.99)),
            )
        else:
            quantiles = torch.full((5,), float("nan"))
        if not self.sampling_strides:
            sampling_stride: int | list[int] | None = None
        elif len(self.sampling_strides) == 1:
            sampling_stride = int(next(iter(self.sampling_strides)))
        else:
            sampling_stride = sorted(int(value) for value in self.sampling_strides)
        return {
            "count": int(self.count),
            "min": float(self.minimum),
            "max": float(self.maximum),
            "mean": float(self.total / float(self.count)),
            "p01": float(quantiles[0].item()),
            "p05": float(quantiles[1].item()),
            "p50": float(quantiles[2].item()),
            "p95": float(quantiles[3].item()),
            "p99": float(quantiles[4].item()),
            "quantile_method": _QUANTILE_METHOD,
            "approximate": True,
            "sample_count": int(self.sample_count),
            "population_count": int(self.count),
            "sampling_cap": int(_STREAMING_QUANTILE_SAMPLE_LIMIT),
            "sampling_stride": sampling_stride,
        }


def _empty_stats(*, sample_cap: int = _STATS_QUANTILE_SAMPLE_LIMIT) -> dict[str, Any]:
    return {
        "count": 0,
        "min": None,
        "max": None,
        "mean": None,
        "p01": None,
        "p05": None,
        "p50": None,
        "p95": None,
        "p99": None,
        "quantile_method": _QUANTILE_METHOD,
        "approximate": True,
        "sample_count": 0,
        "population_count": 0,
        "sampling_cap": int(sample_cap),
        "sampling_stride": None,
    }


def _geometry_payload(geometry: SpatialGeometry) -> dict[str, Any]:
    return {
        "shape_zyx": list(geometry.shape_zyx),
        "spacing_xyz_mm": list(geometry.spacing_xyz_mm),
        "origin_xyz_mm": list(geometry.origin_xyz_mm),
        "direction_xyz": geometry.direction_xyz.tolist(),
    }


def _stats(value: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, Any]:
    """Return bounded-memory scalar statistics for a detached tensor subset."""

    values = torch.as_tensor(value).detach().float()
    if mask is not None:
        selected = values[mask.to(device=values.device, dtype=torch.bool)]
    else:
        selected = values.reshape(-1)
    selected = selected[torch.isfinite(selected)]
    if selected.numel() == 0:
        return _empty_stats()
    population_count = int(selected.numel())
    sampling = _bounded_stride_sampling_metadata(
        population_count, _STATS_QUANTILE_SAMPLE_LIMIT
    )
    stride = int(sampling["sampling_stride"])
    quantile_values = selected[::stride]
    quantiles = torch.quantile(
        quantile_values,
        torch.tensor((0.01, 0.05, 0.50, 0.95, 0.99), device=selected.device),
    )
    return {
        "count": population_count,
        "min": float(selected.min().item()),
        "max": float(selected.max().item()),
        "mean": float(selected.mean().item()),
        "p01": float(quantiles[0].item()),
        "p05": float(quantiles[1].item()),
        "p50": float(quantiles[2].item()),
        "p95": float(quantiles[3].item()),
        "p99": float(quantiles[4].item()),
        "quantile_method": _QUANTILE_METHOD,
        "approximate": True,
        **sampling,
    }


def _face_masks(geometry: SpatialGeometry, device: torch.device) -> dict[str, torch.Tensor]:
    nz, ny, nx = geometry.shape_zyx
    masks = {
        "x0": torch.zeros((nz, ny, nx), dtype=torch.bool, device=device),
        "xlast": torch.zeros((nz, ny, nx), dtype=torch.bool, device=device),
        "y0": torch.zeros((nz, ny, nx), dtype=torch.bool, device=device),
        "ylast": torch.zeros((nz, ny, nx), dtype=torch.bool, device=device),
        "z0": torch.zeros((nz, ny, nx), dtype=torch.bool, device=device),
        "zlast": torch.zeros((nz, ny, nx), dtype=torch.bool, device=device),
    }
    masks["x0"][:, :, 0] = True
    masks["xlast"][:, :, -1] = True
    masks["y0"][:, 0, :] = True
    masks["ylast"][:, -1, :] = True
    masks["z0"][0, :, :] = True
    masks["zlast"][-1, :, :] = True
    return masks


def _face_margin_report(
    phi: torch.Tensor,
    transform_validity: torch.Tensor,
    geometry: SpatialGeometry,
    *,
    tolerance_mm: float,
) -> dict[str, Any]:
    if phi.ndim != 5 or phi.shape[-1] != 3:
        raise ValueError("phi must have shape N,Z,Y,X,3")
    if transform_validity.shape != phi.shape[:-1]:
        raise ValueError("transform_validity must match phi spatial shape")
    origin = torch.as_tensor(
        geometry.origin_xyz_mm, dtype=phi.dtype, device=phi.device
    )
    direction = torch.as_tensor(
        geometry.direction_xyz, dtype=phi.dtype, device=phi.device
    )
    # Row-vector multiplication by direction is the inverse of the physical
    # construction ``local @ direction.T + origin``.
    local = torch.matmul(phi - origin, direction)
    extents = torch.as_tensor(
        tuple(
            spacing * (size - 1)
            for spacing, size in zip(
                geometry.spacing_xyz_mm,
                (geometry.shape_zyx[2], geometry.shape_zyx[1], geometry.shape_zyx[0]),
            )
        ),
        dtype=phi.dtype,
        device=phi.device,
    )
    margins = {
        "x0": local[..., 0],
        "xlast": extents[0] - local[..., 0],
        "y0": local[..., 1],
        "ylast": extents[1] - local[..., 1],
        "z0": local[..., 2],
        "zlast": extents[2] - local[..., 2],
    }
    finite = torch.isfinite(phi).all(dim=-1)
    # Face-margin violations use finite integrated coordinates. A transform
    # implementation may represent an unsupported coordinate as a nonfinite
    # sentinel; that condition is retained separately and is not assigned a
    # fabricated signed margin.
    finite_valid = finite
    sampling_valid = finite & transform_validity.to(dtype=torch.bool)
    face_masks = _face_masks(geometry, phi.device)
    per_face: dict[str, Any] = {}
    violation_masks: list[torch.Tensor] = []
    for name in BOUNDARY_PILOT_FACE_ORDER:
        face = face_masks[name][None].expand_as(finite)
        face_valid = finite_valid & face
        sampling_face_valid = sampling_valid & face
        margin = margins[name]
        nonfinite = face & ~finite
        violating = face_valid & (margin < -float(tolerance_mm))
        violation_masks.append(violating)
        per_face[name] = {
            "margin_mm": _stats(margin, face_valid),
            "sampling_valid_count": int(sampling_face_valid.sum().item()),
            "nonfinite_coordinate_count": int(nonfinite.sum().item()),
            "violation_count": int(violating.sum().item()),
            "violation_fraction": (
                float(violating.sum().item()) / float(face.sum().item())
                if bool(face.any())
                else 0.0
            ),
            "tolerance_mm": float(tolerance_mm),
        }
    incident = torch.stack(
        [face_masks[name] for name in BOUNDARY_PILOT_FACE_ORDER], dim=0
    ).sum(dim=0)
    boundary_valid = finite_valid & (incident[None] > 0)
    boundary_observed = boundary_valid
    violation_stack = torch.stack(violation_masks, dim=0)
    any_violation = violation_stack.any(dim=0)
    violating_incident_count = violation_stack.sum(dim=0)
    min_margin = torch.stack(
        [
            torch.where(
                face_masks[name][None].expand_as(finite),
                margins[name],
                torch.full_like(margins[name], float("inf")),
            )
            for name in BOUNDARY_PILOT_FACE_ORDER
        ],
        dim=0,
    ).amin(dim=0)
    histogram = {
        str(count): int(
            ((violating_incident_count == count) & boundary_observed).sum().item()
        )
        for count in range(4)
    }
    union_count = int((any_violation & boundary_observed).sum().item())
    edge_corner = boundary_observed & (incident[None] >= 2)
    edge_corner_count = int((any_violation & edge_corner).sum().item())
    boundary_count = int(boundary_observed.sum().item())
    return {
        "face_order": list(BOUNDARY_PILOT_FACE_ORDER),
        "coordinate_axes": {"x": "direction_xyz[:,0]", "y": "direction_xyz[:,1]", "z": "direction_xyz[:,2]"},
        "signed_margin_definition": "positive_inside_distance_to_face_plane_mm; negative_outside",
        "per_face": per_face,
        "violations": {
            "tolerance_mm": float(tolerance_mm),
            "union": {
                "count": union_count,
                "fraction": float(union_count) / float(boundary_count) if boundary_count else 0.0,
                "margin_mm": _stats(min_margin, boundary_valid),
            },
            "edge_or_corner_count": edge_corner_count,
            "edge_or_corner_fraction": (
                float(edge_corner_count) / float(edge_corner.sum().item())
                if bool(edge_corner.any())
                else 0.0
            ),
            "incident_face_violation_histogram": histogram,
        },
        "sampling_valid_count": int(sampling_valid.sum().item()),
        "sampling_finite_count": int(finite.sum().item()),
        "boundary_voxel_count": boundary_count,
        "shape_zyx": list(geometry.shape_zyx),
    }


def _residual_component_report(
    field: torch.Tensor,
    geometry: SpatialGeometry,
    *,
    vector_axis: int,
) -> dict[str, Any]:
    if vector_axis != 1:
        raise ValueError("residual fields must use N,3,Z,Y,X layout")
    if field.ndim != 5 or field.shape[1] != 3:
        raise ValueError("residual field must have shape N,3,Z,Y,X")
    direction = torch.as_tensor(
        geometry.direction_xyz, dtype=field.dtype, device=field.device
    )
    vector = field.detach().permute(0, 2, 3, 4, 1)
    local = torch.matmul(vector, direction)
    magnitude = torch.linalg.vector_norm(vector, dim=-1)
    faces = _face_masks(geometry, field.device)
    incident = torch.stack(
        [faces[name] for name in BOUNDARY_PILOT_FACE_ORDER], dim=0
    ).sum(dim=0)
    normal_sq = torch.zeros_like(magnitude)
    signed_sum = torch.zeros_like(magnitude)
    for axis, (negative, positive) in enumerate(
        (("x0", "xlast"), ("y0", "ylast"), ("z0", "zlast"))
    ):
        component = local[..., axis]
        axis_face = faces[negative] | faces[positive]
        normal_sq = normal_sq + torch.where(axis_face[None], component.square(), torch.zeros_like(component))
        signed_sum = signed_sum + torch.where(
            faces[negative][None], -component, torch.zeros_like(component)
        ) + torch.where(faces[positive][None], component, torch.zeros_like(component))
    boundary = incident[None] > 0
    strict = ~boundary
    normal_abs = torch.sqrt(torch.clamp(normal_sq, min=0.0))
    normal_signed = signed_sum / incident[None].clamp_min(1).to(field.dtype)
    tangential = torch.sqrt(torch.clamp(magnitude.square() - normal_sq, min=0.0))
    # In the strict interior no image-face normal is defined; the tangential
    # magnitude is therefore the complete residual-vector magnitude.
    normal_abs = torch.where(boundary, normal_abs, torch.zeros_like(normal_abs))
    normal_signed = torch.where(boundary, normal_signed, torch.zeros_like(normal_signed))
    tangential = torch.where(strict, magnitude, tangential)

    def pack(mask: torch.Tensor) -> dict[str, Any]:
        return {
            "voxel_count": int(mask.sum().item()),
            "velocity_magnitude": _stats(magnitude, mask),
            "normal_component_signed": _stats(normal_signed, mask),
            "normal_component_abs": _stats(normal_abs, mask),
            "tangential_component_magnitude": _stats(tangential, mask),
            "normal_definition": (
                "mean_signed_incident_physical_lps_face_component"
                if bool(mask.any()) and bool((mask & boundary).any())
                else "undefined_in_strict_interior"
            ),
        }

    per_face: dict[str, Any] = {}
    for index, name in enumerate(BOUNDARY_PILOT_FACE_ORDER):
        face = faces[name][None]
        axis = index // 2
        component = local[..., axis]
        face_normal = -component if index % 2 == 0 else component
        face_tangent = torch.sqrt(
            torch.clamp(magnitude.square() - component.square(), min=0.0)
        )
        per_face[name] = {
            "voxel_count": int(face.sum().item()),
            "velocity_magnitude": _stats(magnitude, face),
            "normal_component_signed": _stats(face_normal, face),
            "normal_component_abs": _stats(face_normal.abs(), face),
            "tangential_component_magnitude": _stats(face_tangent, face),
            "normal_definition": "outward_physical_lps_image_axis_normal",
        }
    return {
        "boundary": pack(boundary),
        "strict_interior": pack(strict),
        "per_face": per_face,
        "units": "mm",
    }


def _full_jacobian_report(
    phi: torch.Tensor,
    geometry: SpatialGeometry,
    jacobian_validity: torch.Tensor,
    transform_validity: torch.Tensor,
) -> dict[str, Any]:
    """Report full Jacobian statistics without allocating native ``...3x3``.

    Every tile includes a one-voxel halo in all spatial axes, so finite
    differences at tile interiors are identical to the authoritative global
    calculation.  Only the target tile contributes to statistics.  The
    regular engine path remains determinant-only; this is report-only work.
    """

    if phi.ndim != 5 or tuple(phi.shape[1:4]) != geometry.shape_zyx:
        raise ValueError("phi must match geometry for full Jacobian diagnostics")
    if jacobian_validity.shape != phi.shape[:-1]:
        raise ValueError("jacobian_validity shape mismatch")
    if transform_validity.shape != phi.shape[:-1]:
        raise ValueError("transform_validity shape mismatch")

    batch, nz, ny, nx, _ = phi.shape
    element_size = max(1, int(phi.element_size()))
    # Account conservatively for the returned matrix and derivative workspaces.
    # Batch is tiled one sample at a time, so even a large batch cannot defeat
    # the per-tile workspace target.
    max_voxels = max(
        1,
        int(BOUNDARY_PILOT_JACOBIAN_TILE_WORKSPACE_TARGET_BYTES)
        // (element_size * 9 * 4),
    )
    edge = max(1, int(max_voxels ** (1.0 / 3.0)))
    chunk_z = min(nz, edge)
    chunk_y = min(ny, edge)
    chunk_x = min(nx, edge)
    origin_tensor = torch.as_tensor(
        geometry.origin_xyz_mm, dtype=phi.dtype, device=phi.device
    )
    direction_tensor = torch.as_tensor(
        geometry.direction_xyz, dtype=phi.dtype, device=phi.device
    )

    def estimated_bytes(z_size: int, y_size: int, x_size: int) -> int:
        # One-voxel halos may occur on both sides; use the worst-case shape.
        return (
            (z_size + 2)
            * (y_size + 2)
            * (x_size + 2)
            * 9
            * element_size
            * 4
        )

    while estimated_bytes(chunk_z, chunk_y, chunk_x) > BOUNDARY_PILOT_JACOBIAN_TILE_WORKSPACE_TARGET_BYTES:
        largest = max(
            ((chunk_z, "z"), (chunk_y, "y"), (chunk_x, "x")),
            key=lambda item: item[0],
        )
        if largest[0] <= 1:
            break
        if largest[1] == "z":
            chunk_z = max(1, chunk_z // 2)
        elif largest[1] == "y":
            chunk_y = max(1, chunk_y // 2)
        else:
            chunk_x = max(1, chunk_x // 2)

    accumulators = {
        f"J{row}{column}": _StreamingStats()
        for row in range(3)
        for column in range(3)
    }
    frobenius_accumulator = _StreamingStats()

    with torch.no_grad():
        for batch_index in range(batch):
            for z0 in range(0, nz, chunk_z):
                z1 = min(nz, z0 + chunk_z)
                zs = max(0, z0 - 1)
                ze = min(nz, z1 + 1)
                for y0 in range(0, ny, chunk_y):
                    y1 = min(ny, y0 + chunk_y)
                    ys = max(0, y0 - 1)
                    ye = min(ny, y1 + 1)
                    for x0 in range(0, nx, chunk_x):
                        x1 = min(nx, x0 + chunk_x)
                        xs = max(0, x0 - 1)
                        xe = min(nx, x1 + 1)
                        local_origin = (
                            origin_tensor
                            + direction_tensor[:, 0]
                            * float(geometry.spacing_xyz_mm[0])
                            * float(xs)
                            + direction_tensor[:, 1]
                            * float(geometry.spacing_xyz_mm[1])
                            * float(ys)
                            + direction_tensor[:, 2]
                            * float(geometry.spacing_xyz_mm[2])
                            * float(zs)
                        )
                        local_geometry = SpatialGeometry(
                            shape_zyx=(ze - zs, ye - ys, xe - xs),
                            spacing_xyz_mm=geometry.spacing_xyz_mm,
                            origin_xyz_mm=tuple(float(value) for value in local_origin.tolist()),
                            direction_xyz=geometry.direction_xyz,
                        )
                        local_phi = phi[
                            batch_index : batch_index + 1, zs:ze, ys:ye, xs:xe
                        ]
                        local_transform_validity = transform_validity[
                            batch_index : batch_index + 1, zs:ze, ys:ye, xs:xe
                        ]
                        _det, _full_valid, full = physical_pull_jacobian(
                            local_phi,
                            local_geometry,
                            validity=local_transform_validity,
                            return_full=True,
                        )
                        if full is None:
                            raise RuntimeError("full Jacobian diagnostic returned no matrix")
                        target = full[
                            :,
                            z0 - zs : z1 - zs,
                            y0 - ys : y1 - ys,
                            x0 - xs : x1 - xs,
                        ]
                        target_validity = jacobian_validity[
                            batch_index : batch_index + 1, z0:z1, y0:y1, x0:x1
                        ]
                        for row in range(3):
                            for column in range(3):
                                accumulators[f"J{row}{column}"].update(
                                    target[..., row, column], target_validity
                                )
                        frobenius_accumulator.update(
                            torch.linalg.matrix_norm(target, dim=(-2, -1)),
                            target_validity,
                        )

    logical_shape = [batch, nz, ny, nx, 3, 3]
    return {
        "shape": logical_shape,
        "valid_count": int(jacobian_validity.sum().item()),
        "component_stats": {
            name: accumulator.as_dict()
            for name, accumulator in accumulators.items()
        },
        "frobenius_norm": frobenius_accumulator.as_dict(),
        "chunked": True,
        "chunk_shape_zyx": [int(chunk_z), int(chunk_y), int(chunk_x)],
        "tile_workspace_target_bytes": int(
            BOUNDARY_PILOT_JACOBIAN_TILE_WORKSPACE_TARGET_BYTES
        ),
    }


def _physical_anatomy_oob_report(
    phi: torch.Tensor,
    evaluated: torch.Tensor,
    new_oob: torch.Tensor,
    geometry: SpatialGeometry,
    *,
    tolerance_mm: float,
) -> dict[str, Any]:
    """Describe physical signed margins for the evaluated anatomy masks."""

    if phi.shape[0] != 1:
        raise ValueError("anatomy diagnostics currently require batch size one")
    coordinates = phi[0]
    evaluated = torch.as_tensor(evaluated, device=coordinates.device, dtype=torch.bool)
    new_oob = torch.as_tensor(new_oob, device=coordinates.device, dtype=torch.bool)
    if evaluated.shape != geometry.shape_zyx or new_oob.shape != geometry.shape_zyx:
        raise ValueError("anatomy masks must match geometry.shape_zyx")
    origin = torch.as_tensor(
        geometry.origin_xyz_mm, dtype=coordinates.dtype, device=coordinates.device
    )
    direction = torch.as_tensor(
        geometry.direction_xyz, dtype=coordinates.dtype, device=coordinates.device
    )
    local = torch.matmul(coordinates - origin, direction)
    extents = torch.as_tensor(
        tuple(
            spacing * (size - 1)
            for spacing, size in zip(
                geometry.spacing_xyz_mm,
                (geometry.shape_zyx[2], geometry.shape_zyx[1], geometry.shape_zyx[0]),
            )
        ),
        dtype=coordinates.dtype,
        device=coordinates.device,
    )
    margins = {
        "x0": local[..., 0],
        "xlast": extents[0] - local[..., 0],
        "y0": local[..., 1],
        "ylast": extents[1] - local[..., 1],
        "z0": local[..., 2],
        "zlast": extents[2] - local[..., 2],
    }
    finite = torch.isfinite(coordinates).all(dim=-1)
    face_masks = _face_masks(geometry, coordinates.device)
    image_face = torch.zeros(geometry.shape_zyx, dtype=torch.bool, device=coordinates.device)
    for face in face_masks.values():
        image_face |= face
    per_face: dict[str, Any] = {}
    for name in BOUNDARY_PILOT_FACE_ORDER:
        mask = new_oob & face_masks[name] & finite
        outside_distance = torch.clamp(-margins[name], min=0.0)
        per_face[name] = {
            "count": int(mask.sum().item()),
            "signed_margin_mm": _stats(margins[name], mask),
            "outside_distance_mm": _stats(outside_distance, mask),
        }
    interior = new_oob & ~image_face
    finite_interior = interior & finite
    minimum_margin = torch.stack(tuple(margins.values()), dim=0).amin(dim=0)
    outside_distance = torch.stack(
        tuple(torch.clamp(-margin, min=0.0) for margin in margins.values()), dim=0
    ).amax(dim=0)
    axis_pairs = {
        "x": ("x0", "xlast"),
        "y": ("y0", "ylast"),
        "z": ("z0", "zlast"),
    }
    axis_counts = {
        axis: int(
            (
                interior
                & finite
                & (
                    (margins[negative] < -float(tolerance_mm))
                    | (margins[positive] < -float(tolerance_mm))
                )
            ).sum().item()
        )
        for axis, (negative, positive) in axis_pairs.items()
    }
    return {
        "evaluated_count": int(evaluated.sum().item()),
        "new_oob_count": int(new_oob.sum().item()),
        "nonfinite_coordinate_count": int((new_oob & ~finite).sum().item()),
        "per_face": per_face,
        "interior": {
            "count": int(interior.sum().item()),
            "axis_counts": axis_counts,
            "signed_margin_mm": _stats(minimum_margin, finite_interior),
            "outside_distance_mm": _stats(outside_distance, finite_interior),
        },
        "tolerance_mm": float(tolerance_mm),
        "definition": (
            "new_oob=evaluated_occupied_identity_valid_and_not_authoritative_"
            "residual_pull_valid; signed physical LPS distance to each image face"
        ),
    }


def _anatomy_report(
    roi_masks: Mapping[str, torch.Tensor] | None,
    phi: torch.Tensor,
    geometry: SpatialGeometry,
    *,
    occupancy_threshold: float,
    candidate_valid: torch.Tensor | None = None,
    tolerance_mm: float = BOUNDARY_PILOT_MARGIN_TOLERANCE_MM,
) -> dict[str, Any] | None:
    if not roi_masks:
        return None
    identity_valid = identity_residual_validity(
        geometry, dtype=phi.dtype, device=phi.device
    )
    authoritative_candidate = candidate_valid is not None
    if candidate_valid is None:
        # Kept only for direct report callers that do not have a residual
        # velocity. Engine/finalizer callers pass the authoritative composed
        # residual validity from anatomy_fov.residual_pull_centers_in_fov.
        candidate_valid = pull_centers_in_fov(phi.detach(), geometry)
    candidate_valid = candidate_valid.detach().to(dtype=torch.bool)
    union: torch.Tensor | None = None
    per_roi: dict[str, Any] = {}
    for name, value in roi_masks.items():
        mask = torch.as_tensor(value, device=phi.device)
        occupied = mask >= float(occupancy_threshold)
        union = occupied if union is None else union | occupied
        roi_metrics = anatomy_fov_metrics(
            mask,
            identity_valid,
            candidate_valid,
            occupancy_threshold=occupancy_threshold,
        )
        evaluated = (mask >= float(occupancy_threshold)) & identity_valid[0]
        new_oob = evaluated & ~candidate_valid[0]
        roi_metrics["physical_oob_margins"] = _physical_anatomy_oob_report(
            phi,
            evaluated,
            new_oob,
            geometry,
            tolerance_mm=tolerance_mm,
        )
        per_roi[str(name)] = roi_metrics
    if union is None:
        return None
    union_occupied = union
    union_evaluated = union_occupied & identity_valid[0]
    union_new_oob = union_evaluated & ~candidate_valid[0]
    union_metrics = anatomy_fov_metrics(
        union,
        identity_valid,
        candidate_valid,
        occupancy_threshold=occupancy_threshold,
    )
    union_metrics["physical_oob_margins"] = _physical_anatomy_oob_report(
        phi,
        union_evaluated,
        union_new_oob,
        geometry,
        tolerance_mm=tolerance_mm,
    )
    return {
        "occupancy_threshold": float(occupancy_threshold),
        "union": union_metrics,
        "per_roi": per_roi,
        "candidate_definition": (
            "authoritative_residual_pull_composition_and_voxel_center_"
            "validity_from_anatomy_fov_safety_gate"
            if authoritative_candidate
            else "actual_integrated_pull_centers_in_physical_lps_image_domain"
        ),
    }


def _dose_support_report(
    value: torch.Tensor | Mapping[str, Any] | None,
    transform_validity: torch.Tensor,
) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        report = {str(key): item for key, item in value.items()}
        report.setdefault("source", "warped_C_D_RS")
        report.setdefault(
            "definition",
            "coverage_metrics_on_actual_warped_C_D_RS_and_integrated_sampling_validity",
        )
        report.setdefault("shape_zyx", list(transform_validity.shape[-3:]))
        if "transform_valid_count" in report:
            report.setdefault("valid_count", int(report["transform_valid_count"]))
        if "transform_valid_fraction" in report:
            report.setdefault(
                "valid_fraction", float(report["transform_valid_fraction"])
            )
        return report
    tensor = torch.as_tensor(value).detach().float()
    if tensor.ndim == 5:
        tensor = tensor[:, 0]
    metrics = coverage_metrics(tensor, transform_validity)
    return {
        "source": "warped_C_D_RS",
        "definition": "coverage_metrics_on_actual_warped_C_D_RS_and_integrated_sampling_validity",
        "shape_zyx": list(tensor.shape[-3:]),
        **metrics,
        "valid_count": int(metrics["transform_valid_count"]),
        "valid_fraction": float(metrics["transform_valid_fraction"]),
        "min": float(tensor.min().item()) if tensor.numel() else None,
        "max": float(tensor.max().item()) if tensor.numel() else None,
    }


def build_snapshot(
    *,
    name: str,
    level_factor: int | None,
    geometry: SpatialGeometry,
    velocity: torch.Tensor,
    phi: torch.Tensor,
    transform_validity: torch.Tensor,
    displacement: torch.Tensor,
    det: torch.Tensor | None,
    jacobian_validity: torch.Tensor | None,
    accepted_updates: int,
    termination: Mapping[str, Any] | None,
    anatomy_rois: Mapping[str, torch.Tensor] | None = None,
    anatomy_candidate_valid: torch.Tensor | None = None,
    anatomy_occupancy_threshold: float = 0.5,
    dose_support: torch.Tensor | Mapping[str, Any] | None = None,
    tolerance_mm: float = BOUNDARY_PILOT_MARGIN_TOLERANCE_MM,
) -> dict[str, Any]:
    """Build one JSON-compatible, read-only boundary audit snapshot."""

    if name not in BOUNDARY_PILOT_SNAPSHOT_NAMES:
        raise ValueError(f"unknown boundary pilot snapshot name: {name}")
    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be SpatialGeometry")
    velocity = velocity.detach()
    phi = phi.detach()
    transform_validity = transform_validity.detach().to(dtype=torch.bool)
    displacement = displacement.detach()
    if jacobian_validity is None:
        jacobian_validity = transform_validity
    jacobian_validity = jacobian_validity.detach().to(dtype=torch.bool)
    if det is None:
        det, jacobian_validity = physical_pull_jacobian(
            phi, geometry, validity=jacobian_validity
        )
    determinant_metrics = jacobian_metrics(det.detach(), jacobian_validity)
    determinant_population = int(
        (jacobian_validity & torch.isfinite(det.detach())).sum().item()
    )
    determinant_sampling = _bounded_stride_sampling_metadata(
        determinant_population, _STATS_QUANTILE_SAMPLE_LIMIT
    )
    determinant_metrics.update(
        {
            "quantile_method": _QUANTILE_METHOD,
            "approximate": True,
            **determinant_sampling,
        }
    )
    face_report = _face_margin_report(
        phi,
        transform_validity,
        geometry,
        tolerance_mm=float(tolerance_mm),
    )
    jacobian_report = {
        "determinant": determinant_metrics,
        "valid_domain": {
            "shape_zyx": list(geometry.shape_zyx),
            "valid_count": int(jacobian_validity.sum().item()),
            "valid_fraction": float(jacobian_validity.float().mean().item()),
            "definition": "physical_pull_jacobian_conservative_stencil_validity",
        },
        "full_matrix": _full_jacobian_report(
            phi, geometry, jacobian_validity, transform_validity
        ),
    }
    return {
        "schema_version": BOUNDARY_PILOT_DIAGNOSTICS_SCHEMA_VERSION,
        "name": name,
        "level_factor": None if level_factor is None else int(level_factor),
        "geometry": _geometry_payload(geometry),
        "sampling_coordinates": {
            "definition": "actual_integrated_absolute_physical_lps_xyz_pull_coordinates",
            "layout": "N,Z,Y,X,3",
            "coordinate_system": "LPS",
            "shape": list(phi.shape),
            "sampling_valid_count": int(transform_validity.sum().item()),
            "sampling_valid_fraction": float(transform_validity.float().mean().item()),
        },
        "face_margins_mm": face_report,
        "residual": {
            "velocity": _residual_component_report(velocity, geometry, vector_axis=1),
            "displacement": _residual_component_report(
                displacement.permute(0, 4, 1, 2, 3), geometry, vector_axis=1
            ),
        },
        "jacobian": jacobian_report,
        "anatomy_oob": _anatomy_report(
            anatomy_rois,
            phi,
            geometry,
            occupancy_threshold=float(anatomy_occupancy_threshold),
            candidate_valid=anatomy_candidate_valid,
            tolerance_mm=float(tolerance_mm),
        ),
        "dose_support": _dose_support_report(dose_support, transform_validity),
        "accepted_updates": int(accepted_updates),
        "termination": None if termination is None else dict(termination),
    }


def initialize_diagnostics(
    constraint: Any = None,
    *,
    snapshots: Mapping[str, Any] | None = None,
    required_snapshot_names: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Return the stable container persisted in all Stage-2 summaries."""

    if isinstance(constraint, Mapping):
        enabled = bool(constraint.get("enabled", False))
        constraint_payload = dict(constraint)
    else:
        enabled = bool(getattr(constraint, "enabled", False)) if constraint is not None else False
        constraint_payload = (
            None
            if constraint is None
            else dict(constraint.as_dict())
            if hasattr(constraint, "as_dict")
            else {"enabled": enabled}
        )
    values = {name: None for name in BOUNDARY_PILOT_SNAPSHOT_NAMES}
    if snapshots is not None:
        for name, value in snapshots.items():
            if name in values:
                values[name] = value
    if not enabled:
        required = []
    else:
        if required_snapshot_names is None:
            required_snapshot_names = list(BOUNDARY_PILOT_SNAPSHOT_NAMES)
        required = [
            str(name)
            for name in required_snapshot_names
            if str(name) in values
        ]
    return {
        "schema_version": BOUNDARY_PILOT_DIAGNOSTICS_SCHEMA_VERSION,
        "enabled": enabled,
        "constraint_enabled": enabled,
        "reporting_enabled": True,
        "read_only": True,
        "constraint": constraint_payload,
        "margin_tolerance_mm": BOUNDARY_PILOT_MARGIN_TOLERANCE_MM,
        "face_order": list(BOUNDARY_PILOT_FACE_ORDER),
        "required_snapshots": required,
        "errors": [],
        "snapshots": values,
    }


def set_snapshot(
    diagnostics: dict[str, Any], snapshot: Mapping[str, Any]
) -> dict[str, Any]:
    """Insert a snapshot while keeping the container JSON-compatible."""

    name = str(snapshot.get("name", ""))
    if name not in BOUNDARY_PILOT_SNAPSHOT_NAMES:
        raise ValueError(f"unknown boundary pilot snapshot name: {name}")
    diagnostics["snapshots"][name] = dict(snapshot)
    return diagnostics


__all__ = [
    "BOUNDARY_PILOT_DIAGNOSTICS_SCHEMA_VERSION",
    "BOUNDARY_PILOT_FACE_ORDER",
    "BOUNDARY_PILOT_MARGIN_TOLERANCE_MM",
    "BOUNDARY_PILOT_SNAPSHOT_NAMES",
    "BOUNDARY_PILOT_JACOBIAN_TILE_WORKSPACE_TARGET_BYTES",
    "build_snapshot",
    "initialize_diagnostics",
    "set_snapshot",
]
