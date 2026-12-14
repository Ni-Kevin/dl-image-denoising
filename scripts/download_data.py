#!/usr/bin/env python
"""Download the datasets used in Task A.

Sources
-------
BSDS500 (train + val + test):
    https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/
Set12 and BSD68 (grayscale, as used by DnCNN):
    https://github.com/cszn/DnCNN/tree/master/testsets

The official BSDS500 test split is used as additional training data (the
standard DnCNN Train400 setup). BSD68 is a subset of the BSDS500 val split,
so the script builds a clean 32-image validation split in
``bsd500/val_holdout`` from the val images that are not in BSD68.

The script is idempotent: rerunning it skips files that already exist,
verifies the expected image counts, and regenerates
``bsd500/val_holdout``.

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

import numpy as np
from PIL import Image

BSDS_URL = (
    "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/"
    "BSR_bsds500.tgz"
)
SET12_URL = "https://raw.githubusercontent.com/cszn/DnCNN/master/testsets/Set12"
BSD68_URL = "https://raw.githubusercontent.com/cszn/DnCNN/master/testsets/BSD68"

# Official split sizes, used to detect incomplete downloads or wrong folders.
EXPECTED_BSDS500 = {"train": 200, "val": 100, "test": 200}
SET12_COUNT = 12
BSD68_COUNT = 68
VAL_HOLDOUT_COUNT = 32

# Content matching parameters: a 64x64 grayscale fingerprint is robust to the
# grayscale conversion / JPEG decoding differences between BSD68 and BSDS500,
# while the MSE threshold is tight enough to avoid false matches.
FINGERPRINT_SIZE = 64
CONTENT_MATCH_THRESHOLD = 1e-5
BILINEAR = getattr(Image, "Resampling", Image).BILINEAR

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


def fingerprint(path: Path, size: int = FINGERPRINT_SIZE) -> np.ndarray:
    """Return a small grayscale fingerprint for content-based matching.

    BSD68 images are grayscale PNGs derived from the colour BSDS500 images,
    so byte hashes do not match. A downscaled grayscale image is robust to
    the grayscale conversion and JPEG decoding differences while still being
    discriminative enough for these roughly 100 images.
    """
    with Image.open(path) as image:
        gray = image.convert("L").resize((size, size), BILINEAR)
        return np.asarray(gray, dtype=np.float32) / 255.0


def content_matches(
    first: list[Path],
    second: list[Path],
    cache: dict[Path, np.ndarray] | None = None,
    threshold: float = CONTENT_MATCH_THRESHOLD,
) -> list[tuple[Path, Path, float]]:
    """Match images from ``first`` to their closest image in ``second``.

    Args:
        first: Images to look up.
        second: Candidate images.
        cache: Optional fingerprint cache (reused across checks).
        threshold: Maximum mean squared error for a match.

    Returns:
        ``(first_path, second_path, mse)`` for every image in ``first`` whose
        closest candidate is within ``threshold``. Images without a match are
        omitted.
    """
    if not first or not second:
        return []

    if cache is None:
        cache = {}

    def get_fingerprint(path: Path) -> np.ndarray:
        if path not in cache:
            cache[path] = fingerprint(path)
        return cache[path]

    candidates = np.stack([get_fingerprint(path) for path in second])
    matches: list[tuple[Path, Path, float]] = []
    for path in first:
        scores = np.mean(
            (candidates - get_fingerprint(path)) ** 2, axis=(1, 2)
        )
        index = int(np.argmin(scores))
        score = float(scores[index])
        if score <= threshold:
            matches.append((path, second[index], score))
    return matches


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


def build_val_holdout(data_root: Path) -> None:
    """Create ``bsd500/val_holdout`` from val images that are not in BSD68.

    BSD68 is a subset of the BSDS500 validation split, so using the full
    validation split for model selection would leak test images. The 32 val
    images that BSD68 does not contain remain a clean validation set.

    Raises:
        RuntimeError: If BSD68 cannot be matched against BSDS500 val or the
            resulting holdout does not have the expected size.
    """
    val_dir = data_root / "bsd500" / "val"
    bsd68_dir = data_root / "BSD68"
    val_files = image_files(val_dir)
    bsd68_files = image_files(bsd68_dir)

    cache: dict[Path, np.ndarray] = {}
    matches = content_matches(bsd68_files, val_files, cache=cache)
    if len(matches) != len(bsd68_files):
        raise RuntimeError(
            f"could only match {len(matches)} of {len(bsd68_files)} BSD68 "
            f"images to {val_dir}; cannot build a clean validation split"
        )

    matched_val = [second for _, second, _ in matches]
    if len(set(matched_val)) != len(matched_val):
        raise RuntimeError(
            "several BSD68 images matched the same BSDS500 val image; "
            "the content matching is ambiguous"
        )

    matched_set = set(matched_val)
    holdout = [path for path in val_files if path not in matched_set]
    if len(holdout) != VAL_HOLDOUT_COUNT:
        raise RuntimeError(
            f"{val_dir}: expected {VAL_HOLDOUT_COUNT} val images outside "
            f"BSD68, found {len(holdout)}"
        )

    target = data_root / "bsd500" / "val_holdout"
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        target.unlink()
    target.mkdir(parents=True)
    for path in holdout:
        shutil.copy2(path, target / path.name)
    print(
        f"[ok] {target} ({len(holdout)} images; excluded "
        f"{len(matched_val)} BSD68 overlaps)"
    )


def check_no_overlap(data_root: Path) -> None:
    """Guard against accidentally mixing training, validation and test files.

    BSD68 is defined as a subset of the BSDS500 val split, so the full val
    split intentionally overlaps BSD68 and must not be used for validation.
    ``val_holdout`` is the clean 32-image validation split and must be
    disjoint from every test image. The checks use both file stems (to catch
    accidentally copied folders) and image content (to catch the BSD68/val
    overlap that file names alone cannot reveal).
    """
    splits = {
        "train": image_files(data_root / "bsd500" / "train"),
        "test": image_files(data_root / "bsd500" / "test"),
        "val": image_files(data_root / "bsd500" / "val"),
        "val_holdout": image_files(data_root / "bsd500" / "val_holdout"),
        "Set12": image_files(data_root / "Set12"),
        "BSD68": image_files(data_root / "BSD68"),
    }

    # File names are distinct for these splits, so a stem check catches
    # accidental mixing (e.g. copying the wrong directory).
    stems = {name: {path.stem for path in files} for name, files in splits.items()}
    for first, second in (
        ("train", "val"),
        ("train", "test"),
        ("train", "val_holdout"),
        ("test", "val"),
        ("test", "val_holdout"),
        ("train", "Set12"),
        ("train", "BSD68"),
        ("test", "Set12"),
        ("test", "BSD68"),
        ("val", "Set12"),
        ("val_holdout", "Set12"),
        ("val_holdout", "BSD68"),
        ("Set12", "BSD68"),
    ):
        overlap = stems[first] & stems[second]
        if overlap:
            raise RuntimeError(
                f"found {len(overlap)} file name(s) in both {first} and "
                f"{second}: {sorted(overlap)[:5]}"
            )

    cache: dict[Path, np.ndarray] = {}

    def assert_content_disjoint(first: str, second: str) -> None:
        overlap = content_matches(
            splits[first], splits[second], cache=cache
        )
        if overlap:
            examples = [
                f"{a.name} <-> {b.name}" for a, b, _ in overlap[:5]
            ]
            raise RuntimeError(
                f"found {len(overlap)} content overlap(s) between {first} "
                f"and {second}: {examples}"
            )

    # BSD68 is derived from BSDS500 val, so the full val split is expected to
    # overlap; it is only used as the source for val_holdout.
    val_overlap = content_matches(splits["val"], splits["BSD68"], cache=cache)
    matched_bsd68 = {second for _, second, _ in val_overlap}
    if (
        len(val_overlap) != len(splits["BSD68"])
        or len(matched_bsd68) != len(splits["BSD68"])
    ):
        raise RuntimeError(
            f"expected all {len(splits['BSD68'])} BSD68 images to come from "
            f"BSDS500 val, found {len(matched_bsd68)} unique matches"
        )
    print(
        f"[info] bsd500/val intentionally contains {len(val_overlap)} BSD68 "
        "images; use bsd500/val_holdout for validation"
    )

    for name in ("train", "test", "val_holdout"):
        assert_content_disjoint(name, "BSD68")
    for name in ("train", "test", "val", "val_holdout"):
        assert_content_disjoint(name, "Set12")
    for name in ("train", "test"):
        assert_content_disjoint(name, "val_holdout")
    assert_content_disjoint("Set12", "BSD68")
    print("[ok] validation split is disjoint from training, Set12 and BSD68")


def prepare_bsds500(data_root: Path) -> None:
    """Download and extract BSDS500, then copy the official splits.

    The archive stays in ``data/raw`` so reruns do not download ~70 MB again.
    All official splits are copied: train and test are used for training
    (DnCNN Train400), while val is the source of BSD68 and ``val_holdout``.
    """
    raw = data_root / "raw"
    archive = raw / "BSR_bsds500.tgz"
    download(BSDS_URL, archive)

    extract_root = raw / "bsds500"
    images_root = extract_root / "BSR" / "BSDS500" / "data" / "images"

    # A previous extraction may be missing files (e.g. an interrupted run).
    # Re-extract in that case so a rerun can actually repair the data.
    sources_ready = images_root.is_dir() and all(
        (images_root / split).is_dir()
        and len(image_files(images_root / split)) == expected
        for split, expected in EXPECTED_BSDS500.items()
    )
    if not sources_ready:
        print(f"[extract] {archive.name}")
        if extract_root.exists():
            shutil.rmtree(extract_root, ignore_errors=True)
        extract_root.mkdir(parents=True, exist_ok=True)
        try:
            with tarfile.open(archive, "r:gz") as tar:
                try:
                    tar.extractall(extract_root, filter="data")
                except TypeError:  # Python versions without the filter argument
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

    build_val_holdout(data_root)

    print("\nAll datasets are ready:")
    train_count = EXPECTED_BSDS500["train"]
    test_count = EXPECTED_BSDS500["test"]
    val_count = EXPECTED_BSDS500["val"]
    print(f"  train      : {data_root / 'bsd500' / 'train'} ({train_count})")
    print(
        f"  train      : {data_root / 'bsd500' / 'test'} "
        f"({test_count}, BSDS500 test split)"
    )
    print(
        f"  val        : {data_root / 'bsd500' / 'val'} "
        f"({val_count}, BSD68 source)"
    )
    print(
        f"  val_holdout: {data_root / 'bsd500' / 'val_holdout'} "
        f"({VAL_HOLDOUT_COUNT})"
    )
    print(f"  test       : {set12} ({SET12_COUNT})")
    print(f"  test       : {bsd68} ({BSD68_COUNT})")

    check_no_overlap(data_root)


if __name__ == "__main__":
    main()
