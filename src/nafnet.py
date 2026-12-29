"""NAFNet denoiser for single-channel image restoration.

Follows Chen et al., *Simple Baselines for Image Restoration* (ECCV 2022,
https://arxiv.org/abs/2204.04676). The network is a U-shaped convolutional
architecture built from NAFBlocks with LayerNorm, SimpleGate, simplified
channel attention and learnable residual scaling. A global residual connection
adds the input image to the network output, so the model learns the correction
to the noisy input rather than the clean image from scratch.

Input and output are ``(B, 1, H, W)`` float tensors in ``[0, 1]`` (the noisy
input may slightly exceed the range; see ``src/noise.py``). The model does not
clip its output: clip to ``[0, 1]`` before computing PSNR/SSIM, as required by
the evaluation protocol in ``README.md``.

The default configuration is a compact NAFNet (width 32, one block per level)
sized for training on the 400 BSDS500 images. Larger configurations can be
selected through the constructor arguments.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Layer normalisation over the channel dimension of ``(B, C, H, W)``."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise ``x`` per pixel across channels and apply affine scaling."""
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(variance + self.eps)
        return x * self.weight[None, :, None, None] + self.bias[
            None, :, None, None
        ]


class SimpleGate(nn.Module):
    """Split channels in half and multiply the two halves element-wise."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the gating operation along the channel dimension."""
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """Nonlinear activation-free block with gated convolutions and scaling.

    The block has two residual stages: a spatial mixing stage with depthwise
    convolution, SimpleGate and simplified channel attention, followed by a
    pointwise feed-forward stage with SimpleGate. Learnable ``beta`` and
    ``gamma`` parameters scale the two residual branches and are initialised
    to zero, so each block starts close to the identity mapping.

    Args:
        channels: Number of input and output channels.
        dw_expand: Channel expansion factor in the depthwise branch (even).
        ffn_expand: Channel expansion factor in the feed-forward branch (even).
        drop_out_rate: Dropout probability used inside the block.
    """

    def __init__(
        self,
        channels: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        drop_out_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be positive, got {channels}")
        if dw_expand < 2 or dw_expand % 2 != 0:
            raise ValueError(
                f"dw_expand must be an even integer >= 2, got {dw_expand}"
            )
        if ffn_expand < 2 or ffn_expand % 2 != 0:
            raise ValueError(
                f"ffn_expand must be an even integer >= 2, got {ffn_expand}"
            )
        if not 0.0 <= drop_out_rate < 1.0:
            raise ValueError(
                f"drop_out_rate must be in [0, 1), got {drop_out_rate}"
            )

        dw_channels = channels * dw_expand
        ffn_channels = channels * ffn_expand

        # Depthwise-separable spatial branch: expand, depthwise conv 3x3,
        # gate, channel attention, project back.
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(
            dw_channels,
            dw_channels,
            kernel_size=3,
            padding=1,
            groups=dw_channels,
        )
        self.sg1 = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channels // 2, dw_channels // 2, kernel_size=1),
        )
        self.conv3 = nn.Conv2d(dw_channels // 2, channels, kernel_size=1)
        self.dropout1 = (
            nn.Dropout(drop_out_rate) if drop_out_rate > 0 else nn.Identity()
        )

        # Pointwise feed-forward branch: expand, gate, project back.
        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_channels, kernel_size=1)
        self.sg2 = SimpleGate()
        self.conv5 = nn.Conv2d(ffn_channels // 2, channels, kernel_size=1)
        self.dropout2 = (
            nn.Dropout(drop_out_rate) if drop_out_rate > 0 else nn.Identity()
        )

        # Learnable residual scales, initialised to zero (identity at start).
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply one NAFBlock to ``x`` and return a tensor of the same shape."""
        residual = x

        x = self.norm1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg1(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        y = residual + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg2(x)
        x = self.conv5(x)
        x = self.dropout2(x)
        return y + x * self.gamma


class NAFNet(nn.Module):
    """NAFNet denoiser for grayscale images.

    Architecture (defaults in parentheses):

    - intro 3x3 convolution (1 -> width, 32)
    - encoder levels of NAFBlocks (one block per level for 4 levels), each
      followed by a 2x2 strided convolution that doubles channels
    - bottleneck NAFBlocks (1)
    - decoder levels with 1x1 + PixelShuffle upsampling, skip connection
      addition and NAFBlocks (one block per level for 4 levels)
    - ending 3x3 convolution (width -> 1)
    - global residual connection: output = ending(features) + input

    The network downsamples by a factor of ``2 ** len(enc_blk_nums)`` (16 by
    default). Inputs whose spatial size is not divisible by this factor are
    zero-padded internally and cropped back. For full-image inference, the
    project protocol uses reflect padding to ``model.padder_size`` via
    ``src/nafnet_inference.py``.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        width: Number of channels after the intro convolution.
        enc_blk_nums: NAFBlock counts for each encoder level.
        middle_blk_num: Number of NAFBlocks at the bottleneck.
        dec_blk_nums: NAFBlock counts for each decoder level.

    Shapes:
        Input: ``(B, in_channels, H, W)``
        Output: ``(B, out_channels, H, W)``, same spatial size, unclipped.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        width: int = 32,
        enc_blk_nums: Sequence[int] = (1, 1, 1, 1),
        middle_blk_num: int = 1,
        dec_blk_nums: Sequence[int] = (1, 1, 1, 1),
    ) -> None:
        super().__init__()
        if in_channels < 1 or out_channels < 1:
            raise ValueError(
                "in_channels and out_channels must be positive, "
                f"got {in_channels} and {out_channels}"
            )
        if width < 1:
            raise ValueError(f"width must be positive, got {width}")

        enc_blocks = [int(count) for count in enc_blk_nums]
        dec_blocks = [int(count) for count in dec_blk_nums]
        if not enc_blocks:
            raise ValueError("enc_blk_nums must contain at least one level")
        if len(enc_blocks) != len(dec_blocks):
            raise ValueError(
                "enc_blk_nums and dec_blk_nums must have the same length, "
                f"got {len(enc_blocks)} and {len(dec_blocks)}"
            )
        if any(count < 0 for count in [*enc_blocks, *dec_blocks]):
            raise ValueError("block counts must be non-negative")
        if middle_blk_num < 0:
            raise ValueError("middle_blk_num must be non-negative")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.width = int(width)
        self.enc_blk_nums = enc_blocks
        self.middle_blk_num = int(middle_blk_num)
        self.dec_blk_nums = dec_blocks
        self.padder_size = 2 ** len(self.enc_blk_nums)

        self.intro = nn.Conv2d(
            self.in_channels, self.width, kernel_size=3, padding=1
        )
        self.ending = nn.Conv2d(
            self.width, self.out_channels, kernel_size=3, padding=1
        )

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        channels = self.width
        for count in self.enc_blk_nums:
            self.encoders.append(
                nn.Sequential(*[NAFBlock(channels) for _ in range(count)])
            )
            self.downs.append(
                nn.Conv2d(channels, channels * 2, kernel_size=2, stride=2)
            )
            channels *= 2

        self.middle_blks = nn.Sequential(
            *[NAFBlock(channels) for _ in range(self.middle_blk_num)]
        )

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for count in self.dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            channels //= 2
            self.decoders.append(
                nn.Sequential(*[NAFBlock(channels) for _ in range(count)])
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise ``x`` and return an unclipped estimate of the same shape.

        The output is not clipped to ``[0, 1]``; the caller clips before
        computing metrics, following the evaluation protocol.
        """
        if x.dim() != 4:
            raise ValueError(
                f"expected a 4D tensor (B, C, H, W), got {tuple(x.shape)}"
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} input channels, got {x.shape[1]}"
            )

        _, _, height, width = x.shape
        pad_height = (-height) % self.padder_size
        pad_width = (-width) % self.padder_size
        if pad_height or pad_width:
            x = F.pad(x, (0, pad_width, 0, pad_height))
        padded_input = x

        x = self.intro(x)

        encoder_features: list[torch.Tensor] = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encoder_features.append(x)
            x = down(x)

        x = self.middle_blks(x)

        for decoder, up, skip in zip(
            self.decoders, self.ups, reversed(encoder_features)
        ):
            x = up(x)
            x = x + skip
            x = decoder(x)

        x = self.ending(x) + padded_input
        return x[:, :, :height, :width]
