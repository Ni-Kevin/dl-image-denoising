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
| `src/model.py` | DnCNN denoiser with residual learning |
| `src/inference.py` | Shared full-image inference protocol (`denoise_image`, `resolve_device`) |
| `scripts/download_data.py` | Downloads BSDS500 (train/val/test), Set12 and BSD68; builds `val_holdout` |
| `scripts/preview_noise.py` | Noise preview figure and calibration statistics |
| `scripts/train.py` | DnCNN training per sigma with `val_holdout` model selection |
| `scripts/evaluate.py` | PSNR/SSIM evaluation, noise-type generalization, efficiency, examples |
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

### Model

`src/model.py` implements the 17-layer DnCNN denoiser with residual
learning (Zhang et al., 2017): Conv+ReLU, fifteen Conv+BN+ReLU blocks, and a
final Conv predicting the noise residual ``f(y)``; the clean estimate is
``y - f(y)`` (not clipped inside the model; clip before metrics).

```python
import torch
from src.model import DnCNN
from src.data import pad_to_multiple

model = DnCNN()                          # 17 layers, 64 channels (557,057 params)
noisy = torch.rand(1, 1, 64, 64)         # (B, 1, H, W), float32 in [0, 1]
x_hat = model(noisy)                     # same shape, unclipped

# Full-image inference: pad to multiple of 8, forward, crop back
padded = pad_to_multiple(noisy)          # (B, 1, H', W')
out = model(padded)[..., :64, :64]
```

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

### Training (Task B)

```bash
python scripts/train.py --sigma 15 --device cuda
python scripts/train.py --sigma 25 --device cuda
python scripts/train.py --sigma 50 --device cuda
```

Trains one DnCNN per sigma on `bsd500/train` + `bsd500/test` (400 images)
with random 64x64 patches, batch 16, Adam (`lr = 1e-3`, decayed x0.1 at 60%
and 80% of training) and 100 epochs by default. Every epoch validates on
`val_holdout` with the fixed evaluation noise (`seed=0`) using the full-image
protocol (pad to multiple of 8, crop, clip to `[0, 1]`) and selects the best
checkpoint by mean validation PSNR. Set12 and BSD68 are never used here.

Outputs (git-ignored):

```
checkpoints/sigma<sigma>/best.pt   # best validation PSNR
checkpoints/sigma<sigma>/last.pt   # final epoch
checkpoints/sigma<sigma>/log.csv   # epoch, lr, train_mse, train_psnr, val_psnr, seconds
```

`best.pt` contains `model_state_dict`, `model_kwargs`, `sigma`, `epoch`,
`val_psnr` and the training `args`. Training needs a GPU (cluster/Colab);
`--device auto` prefers CUDA, then MPS, then CPU.

### Evaluation (Task C)

```bash
# Gaussian test metrics on all default sets (val_holdout, Set12, BSD68)
python scripts/evaluate.py --checkpoint checkpoints/sigma25/best.pt

# Noise-type generalization + qualitative grid for the first 3 images
python scripts/evaluate.py --checkpoint checkpoints/sigma25/best.pt \
    --noise-types gaussian poisson jpeg --examples 3

# Evaluate a model at a different Gaussian noise level (noise-level ablation)
python scripts/evaluate.py --checkpoint checkpoints/sigma25/best.pt \
    --sigma 50 --output results/sigma25_at_sigma50.json
```

The script reports input (noisy) PSNR, model PSNR and SSIM (torchmetrics,
`data_range=1.0`), per-image latency/throughput and parameter count, and
saves per-image metrics plus the summary to
`results/<checkpoint-dir>_<checkpoint-name>_eval.json` (override with
`--output`). `--examples N` saves
`results/examples_<checkpoint-dir>_<set>_<noise>.png` showing clean, noisy,
denoised and absolute error for the first N images of the first set.
Gaussian noise uses `EvalDenoiseDataset` with `--seed` (default 0);
Poisson (`peak=30`) and JPEG (`quality=50`) corruptions are seeded from
`(file name, noise type, seed)`. `results/` is git-ignored.

Protocol rules:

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
