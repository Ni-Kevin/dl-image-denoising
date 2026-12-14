#!/usr/bin/env python
"""Create the Task A noise preview figure and print sanity statistics.

For one image the script saves a grid (clean, Gaussian 15/25/50, Poisson,
JPEG). For all Set12 images (or the clean BSDS500 val_holdout split as
fallback) it prints the empirical noise standard deviation and the input PSNR.

Expected Gaussian input PSNR:
    sigma=15 -> 24.61 dB, sigma=25 -> 20.17 dB, sigma=50 -> 14.15 dB

Usage:
    python scripts/preview_noise.py
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.data import list_images, load_image
from src.noise import INTENSITY_SCALE, add_gaussian, add_jpeg, add_poisson, stable_seed

SIGMAS = (15, 25, 50)
POISSON_PEAK = 30
JPEG_QUALITY = 50


def psnr(clean: torch.Tensor, noisy: torch.Tensor) -> float:
    """PSNR in dB for tensors in ``[0, 1]`` (peak value 1.0)."""
    mse = torch.mean((clean - noisy) ** 2).item()
    return float("inf") if mse == 0.0 else 10.0 * math.log10(1.0 / mse)


def noise_std(clean: torch.Tensor, noisy: torch.Tensor) -> float:
    """Empirical noise standard deviation in 8-bit intensity units."""
    return (noisy - clean).std().item() * INTENSITY_SCALE


def gaussian_variant(clean: torch.Tensor, sigma: int, name: str) -> torch.Tensor:
    """Deterministic Gaussian noise, using the eval convention with seed 0.

    This matches ``EvalDenoiseDataset(..., sigma=sigma, seed=0)``, so the
    preview shows the same noise realisation that the evaluated models see.
    """
    generator = torch.Generator()
    generator.manual_seed(stable_seed(name, sigma, 0))
    return add_gaussian(clean, sigma, generator=generator)


def poisson_variant(clean: torch.Tensor, name: str) -> torch.Tensor:
    """Deterministic Poisson-like noise for one image name."""
    return add_poisson(clean, POISSON_PEAK, seed=stable_seed(name, "poisson"))


def make_variants(clean: torch.Tensor, name: str) -> list[tuple[str, torch.Tensor]]:
    """Build all preview variants as ``(title, image)`` pairs."""
    variants = [("clean", clean)]
    for sigma in SIGMAS:
        variants.append(
            (f"Gaussian sigma={sigma}", gaussian_variant(clean, sigma, name))
        )
    variants.append((f"Poisson peak={POISSON_PEAK}", poisson_variant(clean, name)))
    variants.append((f"JPEG quality={JPEG_QUALITY}", add_jpeg(clean, JPEG_QUALITY)))
    return variants


def save_figure(
    variants: list[tuple[str, torch.Tensor]],
    clean: torch.Tensor,
    out: Path,
) -> None:
    """Save a grid of clean/noisy variants with per-variant PSNR."""
    columns = 3
    rows = math.ceil(len(variants) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4 * rows))

    for axis in axes.ravel():
        axis.axis("off")

    for axis, (title, image) in zip(axes.ravel(), variants):
        axis.imshow(image[0].numpy(), cmap="gray", vmin=0.0, vmax=1.0)
        if title != "clean":
            title = f"{title}  ({psnr(clean, image):.2f} dB)"
        axis.set_title(title, fontsize=10)

    figure.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"[saved] {out}")


def print_stats(files: list[Path]) -> None:
    """Print mean noise std and input PSNR over all test images.

    Averaging over the whole test set is more stable than a single image and
    makes the calibration numbers directly usable in the report.
    """
    print(f"\nSanity statistics over {len(files)} image(s) from {files[0].parent}")
    print(f"{'variant':<24}{'noise std (0-255)':>20}{'PSNR (dB)':>14}")
    print("-" * 58)

    rows: list[tuple[str, list[float], list[float]]] = []

    for sigma in SIGMAS:
        stds, scores = [], []
        for path in files:
            clean = load_image(path)
            noisy = gaussian_variant(clean, sigma, path.name)
            stds.append(noise_std(clean, noisy))
            scores.append(psnr(clean, noisy))
        rows.append((f"Gaussian sigma={sigma}", stds, scores))

    stds, scores = [], []
    for path in files:
        clean = load_image(path)
        noisy = poisson_variant(clean, path.name)
        stds.append(noise_std(clean, noisy))
        scores.append(psnr(clean, noisy))
    rows.append((f"Poisson peak={POISSON_PEAK}", stds, scores))

    stds, scores = [], []
    for path in files:
        clean = load_image(path)
        noisy = add_jpeg(clean, JPEG_QUALITY)
        stds.append(noise_std(clean, noisy))
        scores.append(psnr(clean, noisy))
    rows.append((f"JPEG quality={JPEG_QUALITY}", stds, scores))

    for label, std_values, score_values in rows:
        mean_std = sum(std_values) / len(std_values)
        mean_score = sum(score_values) / len(score_values)
        print(f"{label:<24}{mean_std:>20.2f}{mean_score:>14.2f}")


def main() -> None:
    """Create the figure and print the calibration table."""
    default_data = REPO_ROOT / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=default_data)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "figures" / "noise_preview.png",
        help="output figure path",
    )
    args = parser.parse_args()

    # Prefer Set12 for the preview; fall back to the clean BSDS500 val_holdout
    # split (and then the full val split) if the test sets are not available.
    test_dir = args.data_root / "Set12"
    if not test_dir.is_dir():
        test_dir = args.data_root / "bsd500" / "val_holdout"
    if not test_dir.is_dir():
        test_dir = args.data_root / "bsd500" / "val"
    try:
        files = list_images(test_dir)
    except FileNotFoundError as error:
        raise SystemExit(
            f"{error}\nRun 'python scripts/download_data.py' first."
        ) from error

    clean = load_image(files[0])
    variants = make_variants(clean, files[0].name)
    save_figure(variants, clean, args.out)
    print_stats(files)


if __name__ == "__main__":
    main()
