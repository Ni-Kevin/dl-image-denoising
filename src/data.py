"""Datasets for synthetic grayscale image denoising (Task A).

Training data: BSDS500 train split (200 images).
Validation:    BSDS500 val split (100 images).
Test:          Set12 (12 images) and BSD68 (68 images).

Images are loaded as grayscale, converted to ``float32`` in ``[0, 1]`` and
returned as ``(1, H, W)`` tensors. Noisy images may slightly exceed ``[0, 1]``
for large sigma because the standard protocol does not clip the noise. The
training dataset returns random patches; the evaluation dataset returns full
images with a deterministic noise realisation.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from src.noise import add_gaussian, stable_seed

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(root: str | Path) -> list[Path]:
    """Return all image files in ``root`` (non-recursive, sorted)."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"image directory does not exist: {root}")

    files = sorted(
        path for path in root.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"no images found in: {root}")
    return files


def load_image(path: str | Path) -> torch.Tensor:
    """Load one image as grayscale ``float32`` tensor in ``[0, 1]``."""
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)  # (1, H, W)


class TrainDenoiseDataset(Dataset):
    """Clean images + on-the-fly Gaussian noise for training.

    With ``augment=True`` a random ``patch_size`` crop and random flips /
    90-degree rotations are applied to the clean image *before* noise is
    added, so noisy and clean patches stay aligned.

    Yields:
        (noisy, clean): tensors of shape ``(1, patch_size, patch_size)``.
    """

    def __init__(
        self,
        root: str | Path,
        sigma: float = 25.0,
        patch_size: int = 64,
        augment: bool = True,
    ) -> None:
        self.files = list_images(root)
        self.sigma = float(sigma)
        self.patch_size = int(patch_size)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.files)

    def _random_crop(self, image: torch.Tensor) -> torch.Tensor:
        size = self.patch_size
        _, height, width = image.shape

        if height < size or width < size:
            image = F.pad(
                image,
                (0, max(0, size - width), 0, max(0, size - height)),
                mode="replicate",
            )
            _, height, width = image.shape

        top = random.randint(0, height - size)
        left = random.randint(0, width - size)
        return image[:, top : top + size, left : left + size]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        clean = load_image(self.files[index])

        if self.augment:
            clean = self._random_crop(clean)
            if random.random() < 0.5:
                clean = torch.flip(clean, dims=[2])  # horizontal
            if random.random() < 0.5:
                clean = torch.flip(clean, dims=[1])  # vertical
            clean = torch.rot90(clean, k=random.randint(0, 3), dims=[1, 2])
            clean = clean.contiguous()

        noisy = add_gaussian(clean, self.sigma)
        return noisy, clean


class EvalDenoiseDataset(Dataset):
    """Full test images with a reproducible noise realisation.

    The noise seed is derived from ``(file name, sigma, seed)``. Every model
    therefore sees exactly the same noisy images, independent of batch size,
    evaluation order or machine.

    Yields:
        (noisy, clean): tensors of shape ``(1, H, W)``.
    """

    def __init__(
        self,
        root: str | Path,
        sigma: float = 25.0,
        seed: int = 0,
    ) -> None:
        self.files = list_images(root)
        self.sigma = float(sigma)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        clean = load_image(self.files[index])

        generator = torch.Generator()
        generator.manual_seed(
            stable_seed(self.files[index].name, self.sigma, self.seed)
        )
        noisy = add_gaussian(clean, self.sigma, generator=generator)
        return noisy, clean


def pad_to_multiple(
    x: torch.Tensor, multiple: int = 8, mode: str = "reflect"
) -> torch.Tensor:
    """Pad ``(C, H, W)`` or ``(B, C, H, W)`` to a multiple of ``multiple``.

    Useful for U-Net / DnCNN inference on full images. Trim the output back
    to the original size afterwards (``x[..., :H, :W]``).
    """
    if x.dim() not in (3, 4):
        raise ValueError(f"expected a 3D or 4D tensor, got {tuple(x.shape)}")
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}")

    height, width = x.shape[-2:]
    pad_height = (-height) % multiple
    pad_width = (-width) % multiple
    if pad_height == 0 and pad_width == 0:
        return x

    if mode == "reflect" and (pad_height >= height or pad_width >= width):
        mode = "replicate"

    return F.pad(x, (0, pad_width, 0, pad_height), mode=mode)
