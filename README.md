# dl-image-denoising

Project 19: Image Denoising (192.151 Introduction to Deep Learning)

## Task A: Dataset and Noise Model

Synthetic grayscale denoising with additive white Gaussian noise (AWGN),
following the standard DnCNN setup. Three fixed noise levels are used:
**sigma = 15, 25, 50** (in 8-bit intensity units).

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

The script downloads BSDS500 and the Set12/BSD68 test sets, verifies the
image counts and is safe to rerun (existing files are skipped). Data is
stored in `data/` (git-ignored):

```
data/
  bsd500/train/   200 images   training
  bsd500/val/     100 images   validation
  Set12/           12 images   test
  BSD68/           68 images   test
  raw/                         downloaded archives
```

Validation uses the BSDS500 *val* split, test uses Set12/BSD68 (both are
separate from the training images, so there is no test leakage).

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

train_set = TrainDenoiseDataset("data/bsd500/train", sigma=25, patch_size=64)
train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
for noisy, clean in train_loader:      # (B, 1, 64, 64), float32
    ...

test_set = EvalDenoiseDataset("data/Set12", sigma=25, seed=0)
noisy, clean = test_set[0]
test_set.files                          # file names, e.g. for logging
test_set.sigma                          # 25.0

padded = pad_to_multiple(noisy.unsqueeze(0))   # reflect-pad to a multiple of 8
```

On Windows, wrap multi-worker `DataLoader` code in
`if __name__ == "__main__":` (standard PyTorch requirement).

For training reproducibility, seed `torch`, `numpy` and `random` in the
training script (Task B). DataLoader workers are seeded by PyTorch.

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

### Sources

- BSDS500: <https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/>
- Set12 / BSD68 (grayscale test sets): <https://github.com/cszn/DnCNN/tree/master/testsets>
- DnCNN: Zhang et al., *Beyond a Gaussian Denoiser*, IEEE TIP 2017.
