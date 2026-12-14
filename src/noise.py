"""Noise models used for synthetic image denoising (Task A).

All functions take a float tensor whose clean values are in ``[0, 1]`` with
shape ``(C, H, W)`` (``add_gaussian`` and ``add_poisson`` also accept a batch
``(B, C, H, W)``) and return a tensor of the same shape, dtype and device.
Gaussian noisy outputs may exceed ``[0, 1]`` because the benchmark protocol
does not clip the noise.

Gaussian noise is parameterised by ``sigma`` in 8-bit intensity units, i.e.
the standard deviation in ``[0, 1]`` space is ``sigma / INTENSITY_SCALE``.
"""

from __future__ import annotations

import hashlib
import io

import numpy as np
import torch
from PIL import Image

Tensor = torch.Tensor

# Images are represented as floats in [0, 1], but noise levels are specified
# in the usual 8-bit units (sigma = 15, 25, 50).
INTENSITY_SCALE = 255.0

# torch.Generator.manual_seed accepts values below 2**63.
MAX_SEED = (2**63) - 1


def _canonical_part(part: object) -> str:
    """Format values so equivalent inputs give the same seed (25 == 25.0)."""
    if isinstance(part, float):
        return format(part, ".12g")
    return str(part)


def stable_seed(*parts: object) -> int:
    """Return a deterministic 63-bit seed derived from arbitrary values.

    Used to give every (image, noise level) pair the same noise realisation,
    independent of evaluation order, batch size or machine. SHA256 is used
    instead of Python's ``hash`` because the latter is randomised per process.

    Args:
        *parts: Values identifying a noise realisation, e.g. file name,
            sigma and evaluation seed. Order matters. Numbers are
            canonicalised, so ``25`` and ``25.0`` are equivalent.

    Returns:
        Deterministic seed in ``[0, MAX_SEED)``.
    """
    key = "|".join(_canonical_part(part) for part in parts)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % MAX_SEED


def add_gaussian(
    x: Tensor,
    sigma: float,
    generator: torch.Generator | None = None,
    clip: bool = False,
) -> Tensor:
    """Add additive white Gaussian noise with standard deviation ``sigma``.

    Args:
        x: Clean image (or batch) in ``[0, 1]``.
        sigma: Noise level in 8-bit units (e.g. 15, 25, 50).
        generator: Optional torch generator for reproducible noise. If omitted,
            the global torch RNG is used (normal case during training).
        clip: Clip the result to ``[0, 1]``. Off by default to match the
            standard benchmark protocol (DnCNN does not clip noisy inputs).

    Returns:
        Noisy tensor with the same shape, dtype and device as ``x``.

    Raises:
        ValueError: If ``sigma`` is negative.
    """
    if sigma < 0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")

    # Generate on the generator's device (CPU for our datasets) and move the
    # result, so a CPU generator also works with a CUDA tensor.
    noise = torch.randn(
        x.shape,
        generator=generator,
        device=getattr(generator, "device", x.device),
        dtype=x.dtype,
    ).to(x.device)

    # sigma is given in 8-bit intensity units, but tensors live in [0, 1].
    noise.mul_(sigma / INTENSITY_SCALE)

    noisy = x + noise
    return noisy.clamp_(0.0, 1.0) if clip else noisy


def add_poisson(
    x: Tensor,
    peak: float = 30.0,
    seed: int | None = None,
    clip: bool = True,
) -> Tensor:
    """Approximate signal-dependent (shot) noise.

    ``y = Poisson(x * peak) / peak``; a smaller ``peak`` means stronger noise,
    similar to a low-light camera. Clipping is applied by default because
    Poisson samples can exceed the original pixel range.

    Args:
        x: Clean image (or batch) in ``[0, 1]``.
        peak: Peak photon count. Defaults to 30.
        seed: Optional NumPy seed for reproducible noise.
        clip: Clip the result to ``[0, 1]``.

    Returns:
        Noisy tensor with the same shape, dtype and device as ``x``.

    Raises:
        ValueError: If ``peak`` is not positive.
    """
    if peak <= 0:
        raise ValueError(f"peak must be positive, got {peak}")

    # A local NumPy RNG is used so the noise is reproducible without touching
    # the global torch RNG. (torch.poisson could take a generator, but this
    # keeps the explicit `seed` API independent of torch generator semantics.)
    rng = np.random.default_rng(seed)
    array = np.clip(x.detach().cpu().numpy().astype(np.float32), 0.0, 1.0)
    noisy = rng.poisson(array * float(peak)).astype(np.float32) / float(peak)
    if clip:
        noisy = np.clip(noisy, 0.0, 1.0)

    return torch.from_numpy(noisy).to(device=x.device, dtype=x.dtype)


def add_jpeg(x: Tensor, quality: int = 50) -> Tensor:
    """Create JPEG compression artifacts via a PIL uint8 round-trip.

    Only single images (not batches) with 1 (grayscale) or 3 (RGB) channels
    are supported. This operation is deterministic and needs no seed.

    Args:
        x: Image tensor of shape ``(1, H, W)`` or ``(3, H, W)`` in ``[0, 1]``.
        quality: JPEG quality in ``[1, 95]``; lower means stronger artifacts.

    Returns:
        Decoded image tensor with the same shape, dtype and device as ``x``.

    Raises:
        ValueError: If the input is not a single 1- or 3-channel image.
    """
    if x.dim() != 3 or x.shape[0] not in (1, 3):
        raise ValueError(
            f"expected (1, H, W) or (3, H, W) tensor, got {tuple(x.shape)}"
        )

    # Quantise to uint8 exactly like an 8-bit JPEG image.
    array = (
        x.detach()
        .clamp(0.0, 1.0)
        .mul(INTENSITY_SCALE)
        .round()
        .to(torch.uint8)
        .cpu()
    )
    channels = int(array.shape[0])

    if channels == 1:
        image = Image.fromarray(array[0].numpy(), mode="L")
        mode = "L"
    else:
        image = Image.fromarray(array.permute(1, 2, 0).numpy(), mode="RGB")
        mode = "RGB"

    # Encode in memory and decode again; PIL does the actual JPEG codec.
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)

    decoded = Image.open(buffer).convert(mode)
    result = torch.from_numpy(
        np.asarray(decoded, dtype=np.float32) / INTENSITY_SCALE
    )
    if channels == 1:
        result = result.unsqueeze(0)
    else:
        result = result.permute(2, 0, 1)

    return result.to(device=x.device, dtype=x.dtype)


def add_noise(x: Tensor, kind: str = "gaussian", **kwargs) -> Tensor:
    """Convenience dispatcher for evaluation and noise-type analysis.

    Args:
        x: Image tensor in ``[0, 1]``.
        kind: ``"gaussian"``, ``"poisson"`` or ``"jpeg"``.
        **kwargs: Forwarded to the corresponding noise function.

    Returns:
        Noisy tensor with the same shape as ``x``.

    Raises:
        ValueError: If ``kind`` is unknown.

    Examples:
        add_noise(x, "gaussian", sigma=25)
        add_noise(x, "poisson", peak=30, seed=0)
        add_noise(x, "jpeg", quality=50)
    """
    kind = kind.lower()
    if kind in ("gaussian", "gauss"):
        return add_gaussian(x, **kwargs)
    if kind == "poisson":
        return add_poisson(x, **kwargs)
    if kind == "jpeg":
        return add_jpeg(x, **kwargs)
    raise ValueError(f"unknown noise kind: {kind!r}")
