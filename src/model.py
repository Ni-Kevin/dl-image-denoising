"""DnCNN denoiser with residual learning for grayscale Gaussian denoising.

Follows Zhang et al., *Beyond a Gaussian Denoiser: Residual Learning of Deep
CNN for Image Denoising* (IEEE TIP 2017). The network does not predict the
clean image directly; it predicts the additive noise residual ``n`` such that

    y = x + n    (noisy = clean + noise)
    x_hat = y - f(y)

where ``f`` is the convolutional network. Learning the residual is easier
than learning an identity mapping and keeps the initial output close to the
input (for zero-initialised output layer it would be exactly the input).

Input and output are ``(B, 1, H, W)`` float tensors in ``[0, 1]`` (noisy input
may slightly exceed the range; see ``src/noise.py``). The model does not clip
its output: clip to ``[0, 1]`` before computing PSNR/SSIM, as required by the
evaluation protocol in ``README.md``.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DnCNN(nn.Module):
    """17-layer DnCNN denoiser for single-channel images.

    Architecture (depth=17, channels=64):

    - Layer 1: Conv(1 -> 64, 3x3, pad 1) + ReLU
    - Layers 2..depth-1: Conv(64 -> 64, 3x3, pad 1) + BatchNorm + ReLU
    - Layer depth: Conv(64 -> 1, 3x3, pad 1) predicting the noise residual

    The forward pass returns the clean estimate ``noisy - residual``. The
    receptive field is ``2 * depth + 1`` (35x35 for depth=17); use
    ``pad_to_multiple`` from ``src/data.py`` for full-image inference to avoid
    boundary effects.

    Args:
        depth: Number of 3x3 convolutional layers (default: 17).
        channels: Number of feature channels (default: 64).

    Shapes:
        Input: ``(B, 1, H, W)``
        Output: ``(B, 1, H, W)``, same spatial size, unclipped.
    """

    def __init__(self, depth: int = 17, channels: int = 64) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError(f"depth must be at least 2, got {depth}")
        self.depth = int(depth)
        self.channels = int(channels)

        layers: list[nn.Module] = [
            nn.Conv2d(1, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(depth - 2):
            layers.extend(
                [
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                ]
            )
        layers.append(nn.Conv2d(channels, 1, kernel_size=3, padding=1))
        self.layers = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming-normal initialisation with an identity start.

        Hidden convolutions use fan-in Kaiming normal init (ReLU); biases are
        zero and BatchNorm keeps PyTorch defaults (weight 1, bias 0). The
        final convolution is zero-initialised so the network starts as the
        identity mapping ``x_hat = noisy``: early training is stable because
        the initial residual is zero, and gradients still reach the output
        layer on the first step.
        """
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.zeros_(self.layers[-1].weight)

    def residual(self, noisy: torch.Tensor) -> torch.Tensor:
        """Predict the noise residual ``f(noisy)`` of shape ``(B, 1, H, W)``."""
        return self.layers(noisy)

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        """Denoise ``noisy`` and return the clean estimate ``noisy - f(noisy)``.

        The output is not clipped to ``[0, 1]``; the caller clips before
        metrics, following the evaluation protocol.
        """
        return noisy - self.residual(noisy)
