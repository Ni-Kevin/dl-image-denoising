"""Shared full-image inference helpers for the NAFNet denoiser.

Training validation (``scripts/train_nafnet.py``) and evaluation
(``scripts/evaluate_nafnet.py``) must denoise full images in exactly the same
way so model selection and reported metrics agree. This module holds that
protocol for NAFNet:

- do not clip the noisy input (see ``src/noise.py``);
- reflect-pad to a multiple of the model's ``padder_size`` (16 for the default
  four-level NAFNet), run the model, crop back to ``H, W``;
- clip the model output to ``[0, 1]`` before computing metrics.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.data import pad_to_multiple


def resolve_device(name: str) -> torch.device:
    """Resolve ``"auto"`` to CUDA, then MPS, then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def denoise_image(
    model: nn.Module, noisy: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Denoise one full ``(1, H, W)`` image, returning a clipped CPU copy.

    Follows the evaluation protocol in ``README.md``: reflect-pad to a
    multiple of ``model.padder_size``, run the model, crop back to ``H, W`` and
    clip the output to ``[0, 1]``. The noisy input itself is not clipped.
    """
    if noisy.dim() != 3:
        raise ValueError(f"expected a (1, H, W) tensor, got {tuple(noisy.shape)}")

    height, width = noisy.shape[-2:]
    multiple = int(getattr(model, "padder_size", 16))
    padded = pad_to_multiple(
        noisy.unsqueeze(0).to(device), multiple=multiple
    )
    output = model(padded)[..., :height, :width]
    return output.squeeze(0).clamp_(0.0, 1.0).cpu()
