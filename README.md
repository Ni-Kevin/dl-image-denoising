# dl-image-denoising

Project 19: Image Denoising (192.151 Introduction to Deep Learning)

## Task A: Dataset and Noise Model

Synthetic grayscale denoising with additive white Gaussian noise (AWGN),
following the standard DnCNN setup. Three fixed noise levels are used:
**sigma = 15, 25, 50** (in 8-bit intensity units).

Training follows the standard DnCNN Train400 setup: **BSDS500 train + test
(400 images)**. Validation uses the **32 BSDS500 val images that are not in
BSD68**, and test uses Set12 and BSD68.

### Project structure

| Path | Purpose |
| --- | --- |
| `src/noise.py` | Gaussian, Poisson and JPEG noise; deterministic seeding |
| `src/data.py` | Training/evaluation datasets, image loading, padding helper |
| `src/nafnet.py` | NAFNet denoiser for grayscale images |
| `src/nafnet_inference.py` | NAFNet full-image inference protocol (`denoise_image`, `resolve_device`) |
| `scripts/download_data.py` | Downloads BSDS500 (train/val/test), Set12 and BSD68; builds `val_holdout` |
| `scripts/preview_noise.py` | Noise preview figure and calibration statistics |
| `scripts/train_nafnet.py` | NAFNet training per sigma with `val_holdout` model selection |
| `scripts/evaluate_nafnet.py` | NAFNet PSNR/SSIM evaluation, noise-type generalization, efficiency, examples |
| `figures/noise_preview.png` | Generated comparison figure for the report |
| `data/` | Downloaded images (git-ignored) |

### Setup

```bash
python -m venv venv
# Windows: .\venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### Download data

```bash
python scripts/download_data.py
```

The script downloads BSDS500 (train, val and test) and the Set12/BSD68 test
sets, verifies the image counts and is safe to rerun (existing files are
skipped, unreadable files are removed so a rerun repairs them). Data is
stored in `data/` (git-ignored):

```
data/
  bsd500/train/       200 images   training
  bsd500/test/        200 images   extra training (DnCNN Train400)
  bsd500/val/         100 images   source of BSD68; not for validation
  bsd500/val_holdout/  32 images   validation
  Set12/               12 images   test
  BSD68/               68 images   test
  raw/                             downloaded archives
```

**Why `val_holdout`?** BSD68 is a subset of the BSDS500 *val* split, so using
the full val split for model selection would leak test images. The download
script identifies the 68 BSD68 images by content and copies the remaining
32 val images into `bsd500/val_holdout`. Use only `val_holdout` for
validation; `bsd500/val` is kept as the source of BSD68. Training on
`bsd500/train` + `bsd500/test` (400 images) and testing on Set12/BSD68 is
disjoint from this validation split.

### Noise model

Images are converted to grayscale `float32` in `[0, 1]`. Gaussian noise is

```
y = x + n,    n ~ N(0, (sigma / 255)^2)
```

The noisy input is not clipped by default, matching the standard DnCNN
benchmark protocol (it may slightly exceed `[0, 1]` for large sigma). Clean
images and model outputs are in `[0, 1]`.

Training adds a fresh noise realisation to every random crop. Evaluation
uses a **deterministic** realisation derived from `(file name, sigma, seed)`,
so all group members and all models are compared on exactly the same noisy
images.

`src/noise.py` additionally provides Poisson-like noise (`peak = 30`) and
JPEG artifacts (`quality = 50`) for the noise-type generalization analysis
(Task C):

```python
from src.noise import add_gaussian, add_poisson, add_jpeg, add_noise

noisy = add_noise(clean, "gaussian", sigma=25)
noisy = add_noise(clean, "poisson", peak=30, seed=0)
noisy = add_noise(clean, "jpeg", quality=50)
```

### Using the datasets

```python
from torch.utils.data import DataLoader
from src.data import TrainDenoiseDataset, EvalDenoiseDataset, pad_to_multiple

train_set = TrainDenoiseDataset(
    ["data/bsd500/train", "data/bsd500/test"],  # 400 images (DnCNN Train400)
    sigma=25,
    patch_size=64,
)
train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
for noisy, clean in train_loader:      # (B, 1, 64, 64), float32
    ...

val_set = EvalDenoiseDataset("data/bsd500/val_holdout", sigma=25, seed=0)
test_set = EvalDenoiseDataset("data/Set12", sigma=25, seed=0)
noisy, clean = test_set[0]
test_set.files                          # sorted Path objects, e.g. for logging
test_set.sigma                          # 25.0

padded = pad_to_multiple(noisy.unsqueeze(0))   # reflect-pad to a multiple of 8
```

### Data contract

| Dataset | Returns | Shape | dtype / range |
| --- | --- | --- | --- |
| `TrainDenoiseDataset` | `(noisy, clean)` | `(1, P, P)` | `float32`; clean in `[0, 1]`, noisy may exceed |
| `EvalDenoiseDataset` | `(noisy, clean)` | `(1, H, W)` | same |

- `P` is `patch_size` with the default `augment=True`; with `augment=False`
  the training dataset returns full `(1, H, W)` images.
- `TrainDenoiseDataset` accepts one directory or a sequence of directories.
  With `["data/bsd500/train", "data/bsd500/test"]` it yields 400 images.
- Both datasets add noise on the fly; no noisy images are stored on disk.
- `EvalDenoiseDataset.files` is the sorted list of `Path` objects and matches
  the order of the dataset (use `shuffle=False`). Use `path.name` for the
  plain file name.
- Both datasets expose `.sigma`; `EvalDenoiseDataset` also keeps `.seed`.
- Default collate works for fixed-size training patches. Full evaluation
  images have different sizes (Set12 256/512, BSD68 481x321), so evaluate
  them with `batch_size=1` or a custom `collate_fn`.

### Training integration

Seed the three RNGs once in the training script (Task B). PyTorch seeds
`random` and `torch` in DataLoader workers; seed NumPy inside custom worker
code if you use it there.

```python
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data import TrainDenoiseDataset

torch.manual_seed(0)
np.random.seed(0)
random.seed(0)

train_set = TrainDenoiseDataset(
    ["data/bsd500/train", "data/bsd500/test"],
    sigma=25,
    patch_size=64,
)
train_loader = DataLoader(
    train_set, batch_size=16, shuffle=True, num_workers=4
)
```

On Windows, wrap multi-worker `DataLoader` code in
`if __name__ == "__main__":` (standard PyTorch requirement).

### NAFNet denoiser (Task B)

`src/nafnet.py` implements a self-contained NAFNet (Chen et al., ECCV 2022)
with LayerNorm, SimpleGate, simplified channel attention and learnable
residual scaling. The default configuration is compact for our 400 training
images: `width=32`, `enc_blk_nums=[1, 1, 1, 1]`, `middle_blk_num=1`,
`dec_blk_nums=[1, 1, 1, 1]`. All architecture values are configurable via the
training CLI.

The model takes grayscale `(B, 1, H, W)` tensors and returns an unclipped
estimate of the same shape. It downsamples by 16, so `padder_size = 16`;
full-image inference uses reflect padding to a multiple of 16, crops back to
`H, W` and clips the output to `[0, 1]` (see `src/nafnet_inference.py`).
Training patches must therefore have a size divisible by 16.

```bash
# Compact default configuration
python scripts/train_nafnet.py --sigma 25 --device cuda

# Larger configuration (optional)
python scripts/train_nafnet.py --sigma 25 --device cuda \
    --width 64 --enc-blocks 2 2 4 8 --middle-blocks 12 --dec-blocks 2 2 2 2
```

Training uses `bsd500/train` + `bsd500/test` (400 images), random patches
(default 128, batch size 8) with fresh Gaussian noise, AdamW with cosine
annealing and an L1 loss (configurable with `--loss mse`). Validation runs on
`bsd500/val_holdout` with the fixed evaluation noise (`seed=0`) using the same
full-image protocol as evaluation. Set12 and BSD68 are never used here.

Outputs (git-ignored):

```
checkpoints/nafnet/sigma<sigma>/best.pt   # best validation PSNR
checkpoints/nafnet/sigma<sigma>/last.pt   # final epoch
checkpoints/nafnet/sigma<sigma>/log.csv   # epoch, lr, train_mse, train_psnr, val_psnr, seconds
```

Checkpoints follow the project format: `model` (`"NAFNet"`), `model_kwargs`,
`sigma`, `epoch`, `val_psnr`, `model_state_dict`, `optimizer_state_dict` and
the training `args`.

```bash
python scripts/evaluate_nafnet.py --checkpoint checkpoints/nafnet/sigma25/best.pt
python scripts/evaluate_nafnet.py --checkpoint checkpoints/nafnet/sigma25/best.pt \
    --noise-types gaussian poisson jpeg --examples 3
```

The evaluation script uses the same sets, deterministic noise seeds, metrics,
JSON summary and efficiency measurements as the Task C protocol. Default
output names are prefixed with `nafnet_` to avoid collisions with other model
families.

### Evaluation protocol (Task C)

- Use `EvalDenoiseDataset` with the **same `seed` for every model**.
- For validation use `EvalDenoiseDataset("data/bsd500/val_holdout", sigma=...)`
  and keep Set12/BSD68 untouched. Do **not** use `data/bsd500/val` for model
  selection: it contains the 68 BSD68 test images.
- Iterate with `shuffle=False`; `test_set.files` gives the matching names.
- Add noise only through the dataset (or `add_gaussian(..., generator=...)`);
  never use an unseeded RNG.
- Do not clip the noisy input before feeding the model. Clip model outputs
  to `[0, 1]` before computing metrics.
- Evaluate full images: `pad_to_multiple`, run the model, crop back to
  `H, W`, then compute PSNR/SSIM on grayscale values in `[0, 1]` (e.g.
  `data_range=1.0`).
- Report Set12 and BSD68 separately and per sigma, as in the DnCNN protocol.

### Sanity check

```bash
python scripts/preview_noise.py
```

This saves `figures/noise_preview.png` (clean, Gaussian 15/25/50, Poisson,
JPEG) and prints the empirical noise standard deviation and input PSNR.
Expected Gaussian reference values:

| sigma | input PSNR |
| --- | --- |
| 15 | 24.61 dB |
| 25 | 20.17 dB |
| 50 | 14.15 dB |

### Environment

The local `venv` (created in Setup) uses CPU-only PyTorch. Task A (data/noise)
runs on CPU, but training the denoiser (Task B) needs a GPU, e.g. Colab or the
university cluster.

### Do / Don't

- **Do** train on `bsd500/train` + `bsd500/test` (400 images).
- **Do** use `bsd500/val_holdout` as validation and Set12/BSD68 as test.
- **Don't** use `bsd500/val` for validation or hyperparameter tuning; it is
  the source of the 68 BSD68 test images.
- **Don't** tune hyperparameters on Set12/BSD68.
- **Don't** regenerate the evaluation noise between models; keep `seed` fixed.
- **Don't** resize test images before evaluation; pad and crop instead.
- **Don't** commit `data/`; the download script recreates it.

### Sources

- BSDS500: <https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/>
- Set12 / BSD68 (grayscale test sets): <https://github.com/cszn/DnCNN/tree/master/testsets>
- DnCNN: Zhang et al., *Beyond a Gaussian Denoiser*, IEEE TIP 2017.
- NAFNet: Chen et al., *Simple Baselines for Image Restoration*, ECCV 2022
  (<https://arxiv.org/abs/2204.04676>).
