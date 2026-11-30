"""Compact, zero-initialized 3-D U-Net for physical residual SVF prediction."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def pad_replicate_to_multiple_of_eight(value: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """Replicate-pad an ``N,C,Z,Y,X`` tensor for three exact halvings."""
    if not isinstance(value, torch.Tensor) or value.ndim != 5:
        raise ValueError("network input must have shape (N, C, Z, Y, X)")
    shape_zyx = tuple(int(length) for length in value.shape[-3:])
    padding_zyx = tuple((-length) % 8 for length in shape_zyx)
    if not any(padding_zyx):
        return value, shape_zyx
    pad_x, pad_y, pad_z = reversed(padding_zyx)
    return F.pad(value, (0, pad_x, 0, pad_y, 0, pad_z), mode="replicate"), shape_zyx


class _ConvBlock(nn.Sequential):
    """Two same-resolution convolutions, each followed by LeakyReLU."""
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__(
            nn.Conv3d(input_channels, output_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv3d(output_channels, output_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )


class CompactSVFUNet3D(nn.Module):
    """Two-channel compact 3-D U-Net with an exactly zero SVF head."""
    def __init__(
        self,
        *,
        widths: tuple[int, int, int, int] = (8, 16, 32, 32),
        input_channels: int = 2,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if tuple(widths) != (8, 16, 32, 32):
            raise ValueError("CompactSVFUNet3D widths must be (8, 16, 32, 32)")
        if input_channels != 2:
            raise ValueError("CompactSVFUNet3D accepts exactly [I_RS, I2]")
        if not isinstance(activation_checkpointing, bool):
            raise TypeError("activation_checkpointing must be a bool")
        self.activation_checkpointing = activation_checkpointing
        self.encoder_blocks = nn.ModuleList((_ConvBlock(input_channels, widths[0]), _ConvBlock(widths[1], widths[1]), _ConvBlock(widths[2], widths[2]), _ConvBlock(widths[3], widths[3])))
        self.downsamplers = nn.ModuleList(nn.Conv3d(widths[index], widths[index + 1], kernel_size=2, stride=2) for index in range(3))
        self.decoder_convolutions = nn.ModuleList((nn.Conv3d(widths[3], widths[2], kernel_size=3, padding=1), nn.Conv3d(widths[2], widths[1], kernel_size=3, padding=1), nn.Conv3d(widths[1], widths[0], kernel_size=3, padding=1)))
        self.decoder_blocks = nn.ModuleList((_ConvBlock(widths[2] * 2, widths[2]), _ConvBlock(widths[1] * 2, widths[1]), _ConvBlock(widths[0] * 2, widths[0])))
        self.activation = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.output_head = nn.Conv3d(widths[0], 3, kernel_size=1)
        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)

    def _run_block(self, block: nn.Module, value: torch.Tensor) -> torch.Tensor:
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(block, value, use_reentrant=False)
        return block(value)

    def forward(self, network_input: torch.Tensor) -> torch.Tensor:
        padded, original_shape = pad_replicate_to_multiple_of_eight(network_input)
        skips: list[torch.Tensor] = []
        encoded = padded
        for index, block in enumerate(self.encoder_blocks):
            encoded = self._run_block(block, encoded)
            if index < len(self.downsamplers):
                skips.append(encoded)
                encoded = self.downsamplers[index](encoded)
        for convolution, block, skip in zip(self.decoder_convolutions, self.decoder_blocks, reversed(skips), strict=True):
            encoded = F.interpolate(encoded, size=skip.shape[-3:], mode="trilinear", align_corners=False)
            encoded = self.activation(convolution(encoded))
            encoded = self._run_block(block, torch.cat((encoded, skip), dim=1))
        # Keep the terminal bridge in FP32 when the U-Net body runs under CUDA
        # autocast. A large 3-D output reduction can overflow FP16 bias
        # gradients before they reach the FP32 parameters; this does not alter
        # the physical warp/interpolation or scientific-core semantics. CPU
        # autocast remains unchanged for the backend-equivalence tests.
        if encoded.device.type == "cuda":
            with torch.autocast(device_type="cuda", enabled=False):
                velocity = self.output_head(encoded.float())
        else:
            velocity = self.output_head(encoded)
        z, y, x = original_shape
        return velocity[..., :z, :y, :x]


__all__ = ["CompactSVFUNet3D", "pad_replicate_to_multiple_of_eight"]
