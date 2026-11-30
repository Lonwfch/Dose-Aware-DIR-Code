"""Direct stationary-velocity-field parameterization for Task 5."""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

from src.stage1.geometry import SpatialGeometry
from src.stage2.boundary_anchor import BoundaryAnchorConfig, boundary_weight
from src.stage2.image_boundary_constraint import (
    ImageBoundaryConstraintConfig,
    constrain_image_boundary_normal,
)


class DirectSVFParameterization(nn.Module):
    """A single trainable physical velocity field.

    The trainable parameter is ``v_raw``, stored as ``(N=1, C=3, Z, Y, X)`` in
    mm, with channel order ``x, y, z``.  When a boundary anchor is bound, the
    scientifically defined residual SVF is ``v_delta = w_boundary * v_raw``;
    an image boundary constraint then projects face-normal components to zero.
    No displacement field is exposed or optimized.
    """

    def __init__(
        self,
        geometry: SpatialGeometry,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        initial_velocity: torch.Tensor | None = None,
        boundary_anchor: BoundaryAnchorConfig | None = None,
        image_boundary_constraint: ImageBoundaryConstraintConfig | None = None,
    ) -> None:
        super().__init__()
        self.geometry = geometry
        self.boundary_anchor = boundary_anchor
        self.image_boundary_constraint = image_boundary_constraint
        shape = (1, 3, *geometry.shape_zyx)
        if initial_velocity is None:
            value = torch.zeros(shape, device=device, dtype=dtype)
        else:
            value = torch.as_tensor(initial_velocity, device=device, dtype=dtype)
            if tuple(value.shape) != shape:
                raise ValueError(f"initial velocity must have shape {shape}, got {tuple(value.shape)}")
            value = value.detach().clone()
        self.velocity_parameter = nn.Parameter(value)
        if image_boundary_constraint is not None and not isinstance(image_boundary_constraint, ImageBoundaryConstraintConfig):
            raise TypeError("image_boundary_constraint must be ImageBoundaryConstraintConfig or None")
        if boundary_anchor is None:
            self.boundary_weight_buffer = None
        else:
            if not isinstance(boundary_anchor, BoundaryAnchorConfig):
                raise TypeError("boundary_anchor must be BoundaryAnchorConfig or None")
            self.register_buffer(
                "boundary_weight_buffer",
                boundary_weight(geometry, boundary_anchor, dtype=dtype, device=device),
            )

    @property
    def parameter(self) -> nn.Parameter:
        """Compatibility name for the sole trainable tensor."""
        return self.velocity_parameter

    def raw_velocity(self) -> torch.Tensor:
        """Return the trainable unconstrained velocity ``v_raw`` in mm."""

        return self.velocity_parameter

    def velocity(self) -> torch.Tensor:
        """Return the scientifically defined residual SVF ``v_delta`` in mm."""

        if self.boundary_weight_buffer is None:
            effective = self.velocity_parameter
        else:
            effective = self.velocity_parameter * self.boundary_weight_buffer
        return constrain_image_boundary_normal(
            effective, self.geometry, self.image_boundary_constraint
        )

    def trainable_parameters(self) -> tuple[nn.Parameter, ...]:
        return (self.velocity_parameter,)


    # This explicit spelling prevents callers from mistaking a displacement
    # parameter for the canonical SVF state.
    @property
    def displacement(self):  # pragma: no cover - defensive API guard
        raise AttributeError("DirectSVFParameterization has no displacement parameter")


__all__ = ["DirectSVFParameterization"]
