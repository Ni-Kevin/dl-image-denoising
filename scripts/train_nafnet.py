#!/usr/bin/env python
"""Train a NAFNet denoiser for one fixed Gaussian noise level (Task B).

Training uses the standard Train400 split (BSDS500 train + test, 400 images)
with random patches and fresh noise in every epoch. Model selection uses the
leak-free validation split ``bsd500/val_holdout`` with the fixed evaluation
noise (``seed=0``); Set12 and BSD68 are never touched here.

The default NAFNet is the compact configuration (width 32, one block per
encoder/decoder level, one middle block), sized for the 400 training images.
The architecture can be enlarged through the CLI flags ``--width``,
``--enc-blocks``, ``--middle-blocks`` and ``--dec-blocks``.

The best checkpoint (highest mean validation PSNR) and the last checkpoint
are written to ``<output-dir>/sigma<sigma>/``. A CSV log records the training
loss/MSE and validation PSNR per epoch.

Examples:
    python scripts/train_nafnet.py --sigma 15 --device cuda
    python scripts/train_nafnet.py --sigma 25 --epochs 100 --device cuda
    python scripts/train_nafnet.py --sigma 50 --width 64 \\
        --enc-blocks 2 2 4 8 --middle-blocks 12 --dec-blocks 2 2 2 2
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import EvalDenoiseDataset, TrainDenoiseDataset
from src.nafnet import NAFNet
from src.nafnet_inference import denoise_image, resolve_device


def psnr(clean: torch.Tensor, denoised: torch.Tensor) -> float:
    """PSNR in dB for tensors in ``[0, 1]`` (peak value 1.0)."""
    mse = torch.mean((clean - denoised) ** 2).item()
    return float("inf") if mse == 0.0 else 10.0 * math.log10(1.0 / mse)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(
    model: NAFNet, dataset: EvalDenoiseDataset, device: torch.device
) -> float:
    """Return mean PSNR over ``dataset`` using the deterministic eval noise."""
    model.eval()
    scores = [
        psnr(clean, denoise_image(model, noisy, device))
        for noisy, clean in (dataset[index] for index in range(len(dataset)))
    ]
    return sum(scores) / len(scores)


def train_one_epoch(
    model: NAFNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return sample-weighted mean loss and MSE.

    The optimised criterion may be L1 or MSE; MSE is tracked separately so the
    CSV log can still report a training PSNR comparable to the DnCNN runs.
    """
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    seen = 0
    for noisy, clean in loader:
        noisy = noisy.to(device, non_blocking=device.type == "cuda")
        clean = clean.to(device, non_blocking=device.type == "cuda")
        optimizer.zero_grad(set_to_none=True)
        prediction = model(noisy)
        loss = criterion(prediction, clean)
        loss.backward()
        optimizer.step()

        batch_size = noisy.size(0)
        with torch.no_grad():
            batch_mse = torch.mean((prediction - clean) ** 2).item()
        total_loss += loss.item() * batch_size
        total_mse += batch_mse * batch_size
        seen += batch_size
    return total_loss / seen, total_mse / seen


def save_checkpoint(
    path: Path,
    model: NAFNet,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_psnr: float,
    sigma: float,
    args: argparse.Namespace,
) -> None:
    """Save weights plus the metadata needed by the evaluation script."""
    model_kwargs = {
        "in_channels": model.in_channels,
        "out_channels": model.out_channels,
        "width": model.width,
        "enc_blk_nums": model.enc_blk_nums,
        "middle_blk_num": model.middle_blk_num,
        "dec_blk_nums": model.dec_blk_nums,
    }
    payload = {
        "model": "NAFNet",
        "model_kwargs": model_kwargs,
        "sigma": sigma,
        "epoch": epoch,
        "val_psnr": val_psnr,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    torch.save(payload, path)


def main() -> None:
    """Parse arguments, train and save checkpoints/logs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data",
        help="root containing bsd500/train, bsd500/test and bsd500/val_holdout",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "nafnet",
        help="directory for checkpoints and logs (one sigma<sigma>/ per run)",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=25.0,
        help="Gaussian noise level in 8-bit units (standard: 15, 25, 50)",
    )
    parser.add_argument("--epochs", type=int, default=100, help="training epochs")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--patch-size",
        type=int,
        default=128,
        help="size of random training crops (must be a multiple of the NAFNet padding size)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="initial AdamW learning rate"
    )
    parser.add_argument(
        "--weight-decay", type=float, default=0.0, help="AdamW weight decay"
    )
    parser.add_argument(
        "--loss",
        choices=("l1", "mse"),
        default="l1",
        help="training loss (L1 by default, as in NAFNet)",
    )
    parser.add_argument(
        "--width", type=int, default=32, help="NAFNet base channel width"
    )
    parser.add_argument(
        "--enc-blocks",
        type=int,
        nargs="+",
        default=[1, 1, 1, 1],
        help="NAFBlock count per encoder level",
    )
    parser.add_argument(
        "--middle-blocks",
        type=int,
        default=1,
        help="number of NAFBlocks at the bottleneck",
    )
    parser.add_argument(
        "--dec-blocks",
        type=int,
        nargs="+",
        default=[1, 1, 1, 1],
        help="NAFBlock count per decoder level",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="RNG seed for training"
    )
    parser.add_argument(
        "--val-seed",
        type=int,
        default=0,
        help="evaluation noise seed (keep fixed across models)",
    )
    parser.add_argument(
        "--num-workers", type=int, default=4, help="DataLoader worker processes"
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="compute device (auto prefers CUDA, then MPS, then CPU)",
    )
    args = parser.parse_args()

    if args.sigma <= 0:
        parser.error("--sigma must be positive")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1 or args.patch_size < 1:
        parser.error("--batch-size and --patch-size must be positive")
    if args.lr <= 0:
        parser.error("--lr must be positive")
    if args.weight_decay < 0:
        parser.error("--weight-decay must be non-negative")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.width < 1:
        parser.error("--width must be positive")
    if len(args.enc_blocks) != len(args.dec_blocks):
        parser.error("--enc-blocks and --dec-blocks must have the same length")
    if not args.enc_blocks:
        parser.error("--enc-blocks must contain at least one level")
    if any(count < 0 for count in [*args.enc_blocks, *args.dec_blocks]):
        parser.error("--enc-blocks and --dec-blocks must be non-negative")
    if args.middle_blocks < 0:
        parser.error("--middle-blocks must be non-negative")

    padder_size = 2 ** len(args.enc_blocks)
    if args.patch_size % padder_size != 0:
        parser.error(
            f"--patch-size must be a multiple of {padder_size} for "
            f"{len(args.enc_blocks)} encoder levels"
        )

    train_roots = [
        args.data_root / "bsd500" / "train",
        args.data_root / "bsd500" / "test",
    ]
    val_root = args.data_root / "bsd500" / "val_holdout"
    for root in [*train_roots, val_root]:
        if not root.is_dir():
            raise SystemExit(
                f"missing data directory: {root}\n"
                "Run 'python scripts/download_data.py' first."
            )

    run_dir = args.output_dir / f"sigma{args.sigma:g}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    log_path = run_dir / "log.csv"

    seed_everything(args.seed)
    device = resolve_device(args.device)
    if device.type == "cpu":
        print(
            "warning: training on CPU is slow; use --device cuda on a GPU "
            "machine (cluster/Colab) as noted in README.md",
            flush=True,
        )
    print(f"device: {device} | sigma: {args.sigma:g} | out: {run_dir}")

    train_set = TrainDenoiseDataset(
        train_roots, sigma=args.sigma, patch_size=args.patch_size
    )
    val_set = EvalDenoiseDataset(val_root, sigma=args.sigma, seed=args.val_seed)
    print(f"train images: {len(train_set)} | val images: {len(val_set)}")

    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        generator=loader_generator,
    )

    model = NAFNet(
        in_channels=1,
        out_channels=1,
        width=args.width,
        enc_blk_nums=args.enc_blocks,
        middle_blk_num=args.middle_blocks,
        dec_blk_nums=args.dec_blocks,
    ).to(device)
    params = sum(parameter.numel() for parameter in model.parameters())
    print(f"model: NAFNet | params: {params:,} | padder_size: {model.padder_size}")

    criterion = nn.L1Loss() if args.loss == "l1" else nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    best_psnr = -math.inf
    best_epoch = 0
    start_time = time.perf_counter()
    with log_path.open("w", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(
            ["epoch", "lr", "train_mse", "train_psnr", "val_psnr", "seconds"]
        )
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_loss, train_mse = train_one_epoch(
                model, loader, optimizer, criterion, device
            )
            scheduler.step()
            val_psnr = evaluate(model, val_set, device)
            seconds = time.perf_counter() - epoch_start

            train_psnr = (
                float("inf")
                if train_mse == 0.0
                else 10.0 * math.log10(1.0 / train_mse)
            )
            writer.writerow(
                [
                    epoch,
                    f"{lr:.6g}",
                    f"{train_mse:.8f}",
                    f"{train_psnr:.4f}",
                    f"{val_psnr:.4f}",
                    f"{seconds:.2f}",
                ]
            )
            log_file.flush()
            print(
                f"epoch {epoch:3d}/{args.epochs} | lr {lr:.2e} | "
                f"loss {train_loss:.6f} | train_mse {train_mse:.6f} | "
                f"val_psnr {val_psnr:.2f} dB | {seconds:.1f}s",
                flush=True,
            )

            if val_psnr > best_psnr:
                best_psnr = val_psnr
                best_epoch = epoch
                save_checkpoint(
                    best_path, model, optimizer, epoch, val_psnr, args.sigma, args
                )

    save_checkpoint(
        last_path, model, optimizer, args.epochs, val_psnr, args.sigma, args
    )
    elapsed = time.perf_counter() - start_time
    print(
        f"done in {elapsed:.1f}s | best val_psnr {best_psnr:.2f} dB "
        f"(epoch {best_epoch}) | saved {best_path} and {last_path}"
    )


if __name__ == "__main__":
    main()
