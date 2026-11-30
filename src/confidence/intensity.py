from __future__ import annotations
import torch
from .types import ConfidenceConfig


def high_hu_confidence(image, config: ConfidenceConfig, valid=None):
    if isinstance(image, torch.Tensor):
        if torch.is_complex(image): raise ValueError("HU image must be real-valued")
        image = image.to(dtype=torch.float64)
    else:
        image = torch.as_tensor(image)
        if torch.is_complex(image): raise ValueError("HU image must be real-valued")
        image = image.to(dtype=torch.float64)
    clipped = image.clamp(config.hu_clip_low, config.hu_clip_high)
    t = ((clipped-config.high_hu_low)/(config.high_hu_high-config.high_hu_low)).clamp(0,1)
    out = t*t*(3-2*t)
    if valid is not None: out = torch.where(valid.bool(), out, torch.zeros_like(out))
    return out.detach().clone()
