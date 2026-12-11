#!/usr/bin/env python
"""Download the datasets used in Task A.

Sources
-------
BSDS500 (train + val):
    https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/
Set12 and BSD68 (grayscale, as used by DnCNN):
    https://github.com/cszn/DnCNN/tree/master/testsets

The script is idempotent: rerunning it skips files that already exist and
only verifies the expected image counts.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --data-root /path/to/data
"""

from __future__ import annotations

import argparse
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

from PIL import Image

BSDS_URL = (
    "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/"
    "BSR_bsds500.tgz"
)
SET12_URL = "https://raw.githubusercontent.com/cszn/DnCNN/master/testsets/Set12"
BSD68_URL = "https://raw.githubusercontent.com/cszn/DnCNN/master/testsets/BSD68"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def download(url: str, destination: Path, retries: int = 3) -> None:
    """Download ``url`` to ``destination`` (skip if already present)."""
    if destination.exists() and destination.stat().st_size > 0:
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    for attempt in range(1, retries + 1):
        try:
            print(f"[download] {url}")
            with urllib.request.urlopen(request, timeout=120) as response:
                with destination.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            return
        except Exception as error:  # network errors, timeouts, HTTP errors
            destination.unlink(missing_ok=True)
            if attempt == retries:
                raise
            wait = 2 * attempt
            print(f"[retry {attempt}/{retries}] {error} (waiting {wait}s)")
            time.sleep(wait)


def image_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS
    )


def verify(directory: Path, expected: int) -> None:
    """Check image count and readability; raise a clear error otherwise."""
    files = image_files(directory)
    if len(files) != expected:
        raise RuntimeError(
            f"{directory}: expected {expected} images, found {len(files)}"
        )
    for path in files:
        try:
            with Image.open(path) as image:
                image.load()
        except Exception as error:
            raise RuntimeError(f"cannot read image {path}: {error}") from error


def fetch_testset(base_url: str, names: list[str], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        download(f"{base_url}/{name}", destination / name)


def check_no_overlap(data_root: Path) -> None:
    """Guard against accidentally mixing train/val/test files."""
    splits = {
        "train": {p.stem for p in image_files(data_root / "bsd500" / "train")},
        "val": {p.stem for p in image_files(data_root / "bsd500" / "val")},
        "Set12": {p.stem for p in image_files(data_root / "Set12")},
        "BSD68": {p.stem for p in image_files(data_root / "BSD68")},
    }
    for first, second in (
        ("train", "val"),
        ("train", "Set12"),
        ("train", "BSD68"),
        ("val", "Set12"),
        ("val", "BSD68"),
    ):
        overlap = splits[first] & splits[second]
        if overlap:
            raise RuntimeError(
                f"found {len(overlap)} file name(s) in both {first} and "
                f"{second}: {sorted(overlap)[:5]}"
            )
    print("[ok] no file name overlap between the splits")


def prepare_bsds500(data_root: Path) -> None:
    raw = data_root / "raw"
    archive = raw / "BSR_bsds500.tgz"
    download(BSDS_URL, archive)

    extract_root = raw / "bsds500"
    images_root = extract_root / "BSR" / "BSDS500" / "data" / "images"
    if not images_root.is_dir():
        print(f"[extract] {archive.name}")
        extract_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(extract_root)

    for split, expected in (("train", 200), ("val", 100)):
        source = images_root / split
        target = data_root / "bsd500" / split
        target.mkdir(parents=True, exist_ok=True)

        if len(image_files(target)) != expected:
            for path in image_files(source):
                shutil.copy2(path, target / path.name)

        verify(target, expected)
        print(f"[ok] {target} ({expected} images)")


def main() -> None:
    default_root = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=default_root,
        help="destination directory (default: <repo>/data)",
    )
    args = parser.parse_args()
    data_root: Path = args.data_root

    prepare_bsds500(data_root)

    set12 = data_root / "Set12"
    fetch_testset(SET12_URL, [f"{index:02d}.png" for index in range(1, 13)], set12)
    verify(set12, 12)
    print(f"[ok] {set12} (12 images)")

    bsd68 = data_root / "BSD68"
    fetch_testset(
        BSD68_URL,
        [f"test{index:03d}.png" for index in range(1, 69)],
        bsd68,
    )
    verify(bsd68, 68)
    print(f"[ok] {bsd68} (68 images)")

    print("\nAll datasets are ready:")
    print(f"  train : {data_root / 'bsd500' / 'train'} (200)")
    print(f"  val   : {data_root / 'bsd500' / 'val'} (100)")
    print(f"  test  : {set12} (12)")
    print(f"  test  : {bsd68} (68)")

    check_no_overlap(data_root)


if __name__ == "__main__":
    main()
