"""Shared inference helpers for the DnCNN denoisers.

Training validation (``scripts/train.py``) and evaluation
(``scripts/evaluate.py``) must denoise full images in exactly the same way so
model selection and reported metrics agree. This module holds that protocol:

- do not clip the noisy input (see ``src/noise.py``);
- reflect-pad to a multiple of 8, run the model, crop back to ``H, W``;
- clip the model output to ``[0, 1]`` before computing metrics.
"""

from __future__ import annotations

import torch

from src.data import pad_to_multiple
from src.model import DnCNN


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
    model: DnCNN, noisy: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Denoise one full ``(1, H, W)`` image, returning a clipped CPU copy.

    Follows the evaluation protocol in ``README.md``: reflect-pad to a
    multiple of 8, run the model, crop back to ``H, W`` and clip the output
    to ``[0, 1]``. The noisy input itself is not clipped.
    """
    height, width = noisy.shape[-2:]
    padded = pad_to_multiple(noisy.unsqueeze(0).to(device))
    output = model(padded)[..., :height, :width]
    return output.squeeze(0).clamp_(0.0, 1.0).cpu()
