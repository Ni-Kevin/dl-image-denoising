#!/usr/bin/env python
"""Evaluate a trained NAFNet checkpoint (Task C).

Reports PSNR and SSIM per set and noise condition, the input (noisy) PSNR,
per-image metrics, parameter count, per-image latency/throughput and peak
GPU memory. Gaussian noise uses ``EvalDenoiseDataset`` with the fixed seed,
so every model is compared on the same noisy images. ``poisson`` (peak=30)
and ``jpeg`` (quality=50) test noise-type generalization.

All model outputs are produced with the shared NAFNet full-image protocol
(``src/nafnet_inference.py``): reflect-pad to a multiple of the model's
``padder_size`` (16 by default), crop back, clip to ``[0, 1]``. PSNR/SSIM are
computed with torchmetrics (``data_range=1.0``) on grayscale values in
``[0, 1]``.

A JSON summary (including per-image results) is written to ``results/`` by
default. ``--examples N`` additionally saves a qualitative clean/noisy/
denoised/abs-error grid for the first N images of the first evaluated set.

Examples:
    python scripts/evaluate_nafnet.py --checkpoint checkpoints/nafnet/sigma25/best.pt
    python scripts/evaluate_nafnet.py --checkpoint checkpoints/nafnet/sigma25/best.pt \\
        --sets Set12 BSD68
    python scripts/evaluate_nafnet.py --checkpoint checkpoints/nafnet/sigma25/best.pt \\
        --noise-types gaussian poisson jpeg --examples 3
    python scripts/evaluate_nafnet.py --checkpoint checkpoints/nafnet/sigma25/best.pt \\
        --sigma 50 --output results/nafnet_sigma25_at_sigma50.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)

from src.data import EvalDenoiseDataset, list_images, load_image
from src.nafnet import NAFNet
from src.nafnet_inference import denoise_image, resolve_device
from src.noise import add_jpeg, add_poisson, stable_seed

# Corruption strengths match the Task A noise preview (scripts/preview_noise.py).
POISSON_PEAK = 30.0
JPEG_QUALITY = 50

# Canonical set name -> path parts relative to --data-root.
EVAL_SETS = {
    "val_holdout": ("bsd500", "val_holdout"),
    "Set12": ("Set12",),
    "BSD68": ("BSD68",),
}

# Prefix keeps default result filenames distinct from other model families.
RESULT_PREFIX = "nafnet"


def load_model(
    path: Path, device: torch.device
) -> tuple[NAFNet, dict[str, object]]:
    """Load a NAFNet training checkpoint and return the model in eval mode."""
    checkpoint = torch.load(path, map_location="cpu")
    checkpoint_model = checkpoint.get("model")
    if checkpoint_model is not None and checkpoint_model != "NAFNet":
        raise SystemExit(
            f"checkpoint is for {checkpoint_model!r}, expected 'NAFNet': {path}"
        )
    model = NAFNet(**checkpoint.get("model_kwargs", {}))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint


def load_eval_items(
    root: Path, noise_type: str, sigma: float, seed: int
) -> list[tuple[Path, torch.Tensor, torch.Tensor]]:
    """Load ``(path, noisy, clean)`` pairs with deterministic noise.

    Gaussian uses ``EvalDenoiseDataset`` so the realisation is exactly the
    one used during training validation. Poisson/JPEG corruptions are seeded
    from ``(file name, noise type, seed)`` for full reproducibility.
    """
    if noise_type == "gaussian":
        dataset = EvalDenoiseDataset(root, sigma=sigma, seed=seed)
        return [
            (dataset.files[index], *dataset[index])
            for index in range(len(dataset))
        ]

    items = []
    for path in list_images(root):
        clean = load_image(path)
        if noise_type == "poisson":
            noisy = add_poisson(
                clean, POISSON_PEAK, seed=stable_seed(path.name, "poisson", seed)
            )
        else:
            noisy = add_jpeg(clean, JPEG_QUALITY)
        items.append((path, noisy, clean))
    return items


def image_metrics(
    clean: torch.Tensor, noisy: torch.Tensor, denoised: torch.Tensor
) -> tuple[float, float, float]:
    """Return ``(input_psnr, psnr, ssim)`` for one image in ``[0, 1]``."""
    target = clean.unsqueeze(0)
    pred = denoised.unsqueeze(0)
    input_psnr = float(
        peak_signal_noise_ratio(noisy.unsqueeze(0), target, data_range=1.0)
    )
    psnr_value = float(peak_signal_noise_ratio(pred, target, data_range=1.0))
    ssim_value = float(
        structural_similarity_index_measure(pred, target, data_range=1.0)
    )
    return input_psnr, psnr_value, ssim_value


def evaluate_set(
    model: NAFNet,
    items: list[tuple[Path, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> dict[str, object]:
    """Evaluate one (set, noise type) combination and return its summary."""
    # Warm up once so lazy initialisation does not skew the first timing.
    denoise_image(model, items[0][1], device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    per_image = []
    for path, noisy, clean in items:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        denoised = denoise_image(model, noisy, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        input_psnr, psnr_value, ssim_value = image_metrics(
            clean, noisy, denoised
        )
        per_image.append(
            {
                "file": path.name,
                "input_psnr": input_psnr,
                "psnr": psnr_value,
                "ssim": ssim_value,
                "ms": elapsed_ms,
            }
        )

    peak_memory_mb = None
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)

    count = len(per_image)
    mean_ms = sum(row["ms"] for row in per_image) / count
    return {
        "images": count,
        "input_psnr": sum(row["input_psnr"] for row in per_image) / count,
        "psnr": sum(row["psnr"] for row in per_image) / count,
        "ssim": sum(row["ssim"] for row in per_image) / count,
        "ms_per_image": mean_ms,
        "throughput": 1000.0 / mean_ms if mean_ms > 0 else None,
        "peak_memory_mb": peak_memory_mb,
        "per_image": per_image,
    }


def print_table(results: dict[str, dict[str, dict[str, object]]]) -> None:
    """Print the summary as a fixed-width table."""
    header = (
        f"{'noise':<9} {'set':<12} {'imgs':>5} {'input_dB':>9} "
        f"{'psnr_dB':>8} {'ssim':>7} {'ms/img':>8}"
    )
    print(header)
    print("-" * len(header))
    for noise_type, by_set in results.items():
        for set_name, res in by_set.items():
            print(
                f"{noise_type:<9} {set_name:<12} {res['images']:>5d} "
                f"{res['input_psnr']:>9.2f} {res['psnr']:>8.2f} "
                f"{res['ssim']:>7.4f} {res['ms_per_image']:>8.2f}"
            )


def save_examples(
    model: NAFNet,
    items: list[tuple[Path, torch.Tensor, torch.Tensor]],
    device: torch.device,
    path: Path,
    title: str,
) -> None:
    """Save a clean/noisy/denoised/abs-error grid for qualitative analysis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = len(items)
    fig, axes = plt.subplots(rows, 4, figsize=(13, 3.1 * rows), squeeze=False)
    for row, (file_path, noisy, clean) in enumerate(items):
        denoised = denoise_image(model, noisy, device)
        input_psnr, psnr_value, ssim_value = image_metrics(
            clean, noisy, denoised
        )
        error = (denoised - clean).abs()
        panels = [
            (clean[0], "gray", 0.0, 1.0, f"clean: {file_path.name}"),
            (noisy[0], "gray", 0.0, 1.0, f"noisy: {input_psnr:.2f} dB"),
            (
                denoised[0],
                "gray",
                0.0,
                1.0,
                f"denoised: {psnr_value:.2f} dB, SSIM {ssim_value:.3f}",
            ),
            (error[0], "magma", 0.0, 0.1, "abs error (0-0.1)"),
        ]
        for col, (image, cmap, vmin, vmax, label) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(image.numpy(), cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(label, fontsize=9)
            ax.axis("off")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Parse arguments, evaluate all requested conditions and save results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="trained checkpoint (e.g. checkpoints/nafnet/sigma25/best.pt)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data",
        help="root containing bsd500/, Set12/ and BSD68/",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON output path (default: results/nafnet_<run>_eval.json)",
    )
    parser.add_argument(
        "--sets",
        nargs="+",
        default=["val_holdout", "Set12", "BSD68"],
        help="sets to evaluate (val_holdout, Set12, BSD68); do not tune on test sets",
    )
    parser.add_argument(
        "--noise-types",
        nargs="+",
        choices=("gaussian", "poisson", "jpeg"),
        default=["gaussian"],
        help="noise conditions (gaussian uses the trained/--sigma level)",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=None,
        help="override Gaussian sigma (default: sigma stored in checkpoint)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="evaluation noise seed (keep fixed across models)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="compute device (auto prefers CUDA, then MPS, then CPU)",
    )
    parser.add_argument(
        "--examples",
        type=int,
        default=0,
        help="save a qualitative grid for the first N images of the first set",
    )
    args = parser.parse_args()

    if args.examples < 0:
        parser.error("--examples must be non-negative")
    if not args.checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    lookup = {name.casefold(): name for name in EVAL_SETS}
    sets: list[str] = []
    for requested in args.sets:
        canonical = lookup.get(requested.casefold())
        if canonical is None:
            parser.error(
                f"unknown set {requested!r}; choose from {', '.join(EVAL_SETS)}"
            )
        if canonical not in sets:
            sets.append(canonical)

    for set_name in sets:
        set_root = args.data_root.joinpath(*EVAL_SETS[set_name])
        if not set_root.is_dir():
            raise SystemExit(
                f"missing data directory: {set_root}\n"
                "Run 'python scripts/download_data.py' first."
            )

    device = resolve_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)

    trained_sigma = checkpoint.get("sigma")
    if args.sigma is not None:
        eval_sigma = float(args.sigma)
    elif trained_sigma is not None:
        eval_sigma = float(trained_sigma)
    else:
        parser.error("checkpoint has no sigma; pass --sigma")
    if eval_sigma <= 0:
        parser.error("--sigma must be positive")
    if (
        args.sigma is not None
        and trained_sigma is not None
        and float(args.sigma) != float(trained_sigma)
    ):
        print(
            f"note: model was trained at sigma={float(trained_sigma):g}, "
            f"evaluating Gaussian noise at sigma={eval_sigma:g}"
        )

    if args.output is None:
        args.output = (
            REPO_ROOT
            / "results"
            / f"{RESULT_PREFIX}_{args.checkpoint.parent.name}_"
            f"{args.checkpoint.stem}_eval.json"
        )

    params = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"checkpoint: {args.checkpoint} (epoch {checkpoint.get('epoch')}, "
        f"trained sigma {trained_sigma})"
    )
    print(
        f"eval sigma: {eval_sigma:g} | seed: {args.seed} | device: {device} | "
        f"params: {params:,}"
    )
    print()

    results: dict[str, dict[str, dict[str, object]]] = {}
    peak_values: list[float] = []
    for noise_type in args.noise_types:
        results[noise_type] = {}
        for set_name in sets:
            set_root = args.data_root.joinpath(*EVAL_SETS[set_name])
            items = load_eval_items(set_root, noise_type, eval_sigma, args.seed)
            summary = evaluate_set(model, items, device)
            results[noise_type][set_name] = summary
            peak = summary["peak_memory_mb"]
            if peak is not None:
                peak_values.append(float(peak))

    print_table(results)
    print()

    overall_peak = max(peak_values) if peak_values else None
    payload = {
        "checkpoint": str(args.checkpoint),
        "epoch": checkpoint.get("epoch"),
        "trained_sigma": (
            float(trained_sigma) if trained_sigma is not None else None
        ),
        "eval_sigma": eval_sigma,
        "seed": args.seed,
        "device": str(device),
        "params": params,
        "peak_memory_mb": overall_peak,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as output_file:
        json.dump(payload, output_file, indent=2)
    print(
        f"peak GPU memory: "
        f"{f'{overall_peak:.2f} MB' if overall_peak is not None else 'n/a (not CUDA)'}"
    )
    print(f"saved JSON: {args.output}")

    if args.examples > 0:
        first_set = sets[0]
        first_noise = args.noise_types[0]
        set_root = args.data_root.joinpath(*EVAL_SETS[first_set])
        items = load_eval_items(set_root, first_noise, eval_sigma, args.seed)
        example_path = (
            args.output.parent
            / f"examples_{RESULT_PREFIX}_{args.checkpoint.parent.name}_"
            f"{first_set}_{first_noise}.png"
        )
        save_examples(
            model,
            items[: args.examples],
            device,
            example_path,
            f"{args.checkpoint} | {first_set} | {first_noise} | "
            f"sigma={eval_sigma:g}",
        )
        print(f"saved examples: {example_path}")


if __name__ == "__main__":
    main()
