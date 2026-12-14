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

# Official split sizes, used to detect incomplete downloads or wrong folders.
EXPECTED_BSDS500 = {"train": 200, "val": 100}
SET12_COUNT = 12
BSD68_COUNT = 68

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def download(url: str, destination: Path, retries: int = 3) -> None:
    """Download ``url`` to ``destination`` unless a non-empty file exists.

    Files are written directly to their final path. On failure the partial
    file is removed, so a retry (or a later rerun) starts cleanly.

    Args:
        url: Source URL.
        destination: Target file path.
        retries: Number of attempts before the last error is raised.

    Raises:
        Exception: The last network error after all retries.
    """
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
            # Linear backoff: 2 s, 4 s, ...
            wait = 2 * attempt
            print(f"[retry {attempt}/{retries}] {error} (waiting {wait}s)")
            time.sleep(wait)


def image_files(directory: Path) -> list[Path]:
    """Return sorted image files in ``directory`` (ignores other files)."""
    return sorted(
        path
        for path in directory.iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS
    )


def verify(directory: Path, expected: int) -> None:
    """Check the expected image count and that every file decodes.

    Args:
        directory: Directory to inspect.
        expected: Required number of images.

    Raises:
        RuntimeError: If the count differs or an image cannot be read.
    """
    files = image_files(directory)
    if len(files) != expected:
        raise RuntimeError(
            f"{directory}: expected {expected} images, found {len(files)}"
        )
    for path in files:
        try:
            # load() forces decoding, so truncated downloads fail here.
            with Image.open(path) as image:
                image.load()
        except Exception as error:
            # Remove the broken file so a rerun can fetch/copy it again.
            path.unlink(missing_ok=True)
            raise RuntimeError(
                f"cannot read image {path}: {error}; removed the file, "
                "rerun the script to download it again"
            ) from error


def fetch_testset(base_url: str, names: list[str], destination: Path) -> None:
    """Download a fixed list of test images into ``destination``."""
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        download(f"{base_url}/{name}", destination / name)


def check_no_overlap(data_root: Path) -> None:
    """Guard against accidentally mixing train/val/test files.

    Compares file stems only. The split provenance itself is documented in
    the README (val = BSDS500 val, test = Set12/BSD68).
    """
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
    """Download and extract BSDS500, then copy the train/val images.

    The archive stays in ``data/raw`` so reruns do not download ~70 MB again.
    Only the official train and val splits are copied; the test split is not
    needed because Set12/BSD68 are used for testing.
    """
    raw = data_root / "raw"
    archive = raw / "BSR_bsds500.tgz"
    download(BSDS_URL, archive)

    extract_root = raw / "bsds500"
    images_root = extract_root / "BSR" / "BSDS500" / "data" / "images"
    if not images_root.is_dir():
        print(f"[extract] {archive.name}")
        extract_root.mkdir(parents=True, exist_ok=True)
        try:
            with tarfile.open(archive, "r:gz") as tar:
                tar.extractall(extract_root)
        except (tarfile.TarError, OSError) as error:
            # A corrupt archive cannot be repaired, so remove it (and any
            # partial extraction) to make the next rerun download it again.
            shutil.rmtree(extract_root, ignore_errors=True)
            archive.unlink(missing_ok=True)
            raise RuntimeError(
                f"could not extract {archive.name}: {error}; removed the "
                "archive, rerun the script to download it again"
            ) from error

    for split, expected in EXPECTED_BSDS500.items():
        source = images_root / split
        target = data_root / "bsd500" / split
        target.mkdir(parents=True, exist_ok=True)

        # A partial earlier run is repaired by copying again; verify() below
        # is the final gate.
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
    fetch_testset(
        SET12_URL,
        [f"{index:02d}.png" for index in range(1, SET12_COUNT + 1)],
        set12,
    )
    verify(set12, SET12_COUNT)
    print(f"[ok] {set12} ({SET12_COUNT} images)")

    bsd68 = data_root / "BSD68"
    fetch_testset(
        BSD68_URL,
        [f"test{index:03d}.png" for index in range(1, BSD68_COUNT + 1)],
        bsd68,
    )
    verify(bsd68, BSD68_COUNT)
    print(f"[ok] {bsd68} ({BSD68_COUNT} images)")

    print("\nAll datasets are ready:")
    train_count = EXPECTED_BSDS500["train"]
    val_count = EXPECTED_BSDS500["val"]
    print(f"  train : {data_root / 'bsd500' / 'train'} ({train_count})")
    print(f"  val   : {data_root / 'bsd500' / 'val'} ({val_count})")
    print(f"  test  : {set12} ({SET12_COUNT})")
    print(f"  test  : {bsd68} ({BSD68_COUNT})")

    check_no_overlap(data_root)


if __name__ == "__main__":
    main()
