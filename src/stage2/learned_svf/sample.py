"""Network-only input construction for the Learned-SVF backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import torch

from src.stage1.geometry import SpatialGeometry
from src.stage1.types import SpatialVolume


@dataclass(frozen=True)
class LearnedSVFSample:
    """Normalized network input plus the unmodified scientific CT tensors."""
    network_input: torch.Tensor
    raw_i_rs: torch.Tensor
    raw_i2: torch.Tensor
    inputs: Any
    geometry: SpatialGeometry


def _raw_ct(inputs: Any, name: str) -> torch.Tensor:
    value = inputs[name] if isinstance(inputs, dict) else getattr(inputs, name, None)
    if isinstance(value, SpatialVolume):
        # SpatialVolume owns immutable canonical data. Expose an owned tensor
        # so consumers cannot mutate the canonical volume through this sample.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="The given NumPy array is not writable"
            )
            value = torch.as_tensor(value.data).clone().unsqueeze(0)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"inputs.{name} must be a torch.Tensor or SpatialVolume")
    if value.ndim != 4:
        raise ValueError(f"inputs.{name} must have shape (N, Z, Y, X)")
    return value


def _normalize_ct(raw: torch.Tensor) -> torch.Tensor:
    return 2.0 * (raw.clamp(-1000.0, 2000.0) + 1000.0) / 3000.0 - 1.0


def build_learned_svf_sample(inputs: Any, geometry: SpatialGeometry) -> LearnedSVFSample:
    """Build exactly the normalized `[I_RS, I2]` input for the compact U-Net."""
    if not isinstance(geometry, SpatialGeometry):
        raise TypeError("geometry must be a SpatialGeometry")
    raw_i_rs = _raw_ct(inputs, "I_RS")
    raw_i2 = _raw_ct(inputs, "I2")
    if raw_i_rs.shape != raw_i2.shape:
        raise ValueError("I_RS and I2 must have identical batch and spatial shapes")
    if tuple(raw_i_rs.shape[-3:]) != geometry.shape_zyx:
        raise ValueError("raw CT spatial shape must match geometry.shape_zyx")
    if raw_i_rs.device != raw_i2.device:
        raise ValueError("I_RS and I2 must share one device")
    network_input = torch.stack((_normalize_ct(raw_i_rs), _normalize_ct(raw_i2)), dim=1)
    return LearnedSVFSample(network_input, raw_i_rs, raw_i2, inputs, geometry)


__all__ = ["LearnedSVFSample", "build_learned_svf_sample"]
