"""Materialize the existing full-organ loss domain with its host M2 producer."""
from __future__ import annotations

from typing import Any, Callable, Mapping

import torch

from src.losses.dose.full_organ_relative import ORGAN_ORDER


@torch.no_grad()
def full_organ_loss_domain_union_v1(
    masks: Mapping[str, Any], source_geometry, target_geometry, *,
    resample_scalar_field: Callable, device, resource_check: Callable[[], None],
) -> torch.Tensor:
    """Union every host-nearest FP32 M2>0 voxel, as the loss already requires.

    Retain one boolean target union and materialize one host mask at a time.
    Eight-slice comparisons/transfers avoid five extra full GPU float masks.
    No clinical occupancy threshold or anatomy policy is applied here.
    """
    if set(masks) != set(ORGAN_ORDER):
        raise ValueError("full-organ loss domain requires all five fixed masks")
    resource_check()
    target_device = torch.device(device)
    union = torch.zeros(target_geometry.shape_zyx, dtype=torch.bool, device=target_device)
    for name in ORGAN_ORDER:
        resource_check()
        host = resample_scalar_field(masks[name], source_geometry, target_geometry,
            torch.float32, torch.device("cpu"), mode="nearest")
        if host.dtype != torch.float32 or host.device.type != "cpu" or tuple(host.shape) != target_geometry.shape_zyx:
            raise ValueError("loss-domain mask must use the actual host FP32 M2 producer")
        for z0 in range(0, target_geometry.shape_zyx[0], 8):
            resource_check()
            slab = slice(z0, min(z0 + 8, target_geometry.shape_zyx[0]))
            union[slab] |= (host[slab] > 0).to(device=target_device)
            resource_check()
        del host
        resource_check()
    return union
