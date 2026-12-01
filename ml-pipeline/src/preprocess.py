"""
Preprocessing and Dataset Partitioning Module
Poultry Bedding Condition Classifier

STRICT TECHNICAL INVARIANTS:
1. Preprocessing Parity:
   - Target image dimension: 224 x 224 pixels.
   - Pixel normalization: Rescaled from [0, 255] to [-1.0, 1.0] via:
       normalized = (pixel / 127.5) - 1.0  (or equivalently (pixel - 127.5) / 127.5)
   - MUST match Android BeddingClassifier.kt on-device inference identically.

2. No Data Leakage:
   - Stratified dataset partitioning into Train (70%), Val (15%), Test (15%).
   - Splits must be performed BEFORE applying any data augmentation.
   - Verified zero file overlap across all partitions.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

# Configure module logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("preprocess")

# ---------------------------------------------------------------------------
# Strict Technical Constants
# ---------------------------------------------------------------------------

TARGET_CLASSES: Tuple[str, ...] = ("good", "damp", "wet")

ADVICE_MAP: Dict[str, str] = {
    "good": "Condition is good. Maintain current ventilation and monitoring.",
    "damp": "Bedding is damp. Turn the litter, check drinkers for leaks, and top up with dry material.",
    "wet": "Bedding is wet/caked. Remove wet patches and replace bedding immediately to prevent footpad dermatitis.",
}

# Image dimensions for MobileNetV2 and on-device inference
IMG_HEIGHT: int = 224
IMG_WIDTH: int = 224
IMG_CHANNELS: int = 3
IMG_SIZE: Tuple[int, int] = (IMG_WIDTH, IMG_HEIGHT)  # (width, height) for PIL

# MobileNetV2 normalization constants: [-1.0, 1.0]
# normalized = (pixel / NORMALIZATION_SCALE) - NORMALIZATION_OFFSET
# On Android Kotlin: (pixel - 127.5f) / 127.5f
NORMALIZATION_SCALE: float = 127.5
NORMALIZATION_OFFSET: float = 1.0

# Supported image file extensions
VALID_IMAGE_EXTENSIONS: Tuple[str, ...] = (
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
)

# Stratified split defaults
DEFAULT_TRAIN_RATIO: float = 0.70
DEFAULT_VAL_RATIO: float = 0.15
DEFAULT_TEST_RATIO: float = 0.15


# ---------------------------------------------------------------------------
# Image Preprocessing & Normalization (Strict Android Parity)
# ---------------------------------------------------------------------------

def resize_and_normalize(
    image: Union[Image.Image, np.ndarray],
    target_size: Tuple[int, int] = IMG_SIZE,
) -> np.ndarray:
    """
    Resize image to target_size (224x224) and normalize pixel values to [-1.0, 1.0].

    Strict Parity Requirement:
    Android app BeddingClassifier.kt implements:
        val normalizedPixel = (pixelValue - 127.5f) / 127.5f
    This function implements the identical transformation:
        normalized = (image_float / 127.5) - 1.0

    Args:
        image: PIL Image or RGB NumPy array of shape (H, W, 3) in [0, 255].
        target_size: (width, height) tuple, default (224, 224).

    Returns:
        np.ndarray of shape (224, 224, 3) with float32 values in [-1.0, 1.0].
    """
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 and np.max(image) <= 1.0:
            # If already float [0, 1], scale to [0, 255] for standard handling
            image = (image * 255.0).astype(np.uint8)
        pil_img = Image.fromarray(image.astype(np.uint8)).convert("RGB")
    elif isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(image)}. Expected PIL.Image or np.ndarray.")

    # High-quality bilinear resize matching standard mobile inference pipelines
    if pil_img.size != target_size:
        pil_img = pil_img.resize(target_size, resample=Image.Resampling.BILINEAR)

    arr = np.array(pil_img, dtype=np.float32)

    # Pixel normalization to [-1.0, 1.0]
    normalized: np.ndarray = (arr / NORMALIZATION_SCALE) - NORMALIZATION_OFFSET
    return normalized.astype(np.float32)


def denormalize_image(norm_array: np.ndarray) -> np.ndarray:
    """
    Convert normalized float32 array in [-1.0, 1.0] back to uint8 RGB [0, 255].
    Useful for visualization, debugging, and verification.

    Args:
        norm_array: NumPy array with values in [-1.0, 1.0].

    Returns:
        np.ndarray with dtype uint8 in [0, 255].
    """
    denorm = (norm_array + NORMALIZATION_OFFSET) * NORMALIZATION_SCALE
    clipped = np.clip(denorm, 0.0, 255.0)
    return clipped.astype(np.uint8)


def load_and_preprocess_image(
    image_path: Union[str, Path],
    target_size: Tuple[int, int] = IMG_SIZE,
) -> np.ndarray:
    """
    Load an image from disk, convert to RGB, resize, and normalize to [-1.0, 1.0].

    Args:
        image_path: Path to the image file.
        target_size: Target dimensions (width, height), default (224, 224).

    Returns:
        np.ndarray of shape (224, 224, 3) with dtype float32.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        return resize_and_normalize(img, target_size=target_size)


# ---------------------------------------------------------------------------
# Classical Feature Extraction (GLCM / Haralick + Color Histograms)
# ---------------------------------------------------------------------------

def extract_color_histogram(
    image_rgb: np.ndarray,
    bins_per_channel: int = 16,
    color_space: str = "hsv",
) -> np.ndarray:
    """
    Extract normalized color histogram features from an RGB image.
    Supports HSV (default, resilient to lighting variations in poultry houses) or RGB.

    Args:
        image_rgb: NumPy array of shape (H, W, 3) with uint8 values in [0, 255].
        bins_per_channel: Number of bins per color channel.
        color_space: 'hsv' or 'rgb'.

    Returns:
        1D np.ndarray of concatenated and L1-normalized histogram features.
    """
    if image_rgb.dtype != np.uint8:
        if np.min(image_rgb) < 0:  # Normalized [-1, 1]
            image_rgb = denormalize_image(image_rgb)
        else:
            image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(image_rgb)
    if color_space.lower() == "hsv":
        transformed = np.array(pil_img.convert("HSV"))
    else:
        transformed = image_rgb

    hist_features: List[np.ndarray] = []
    for channel_idx in range(3):
        channel = transformed[:, :, channel_idx]
        hist, _ = np.histogram(channel, bins=bins_per_channel, range=(0, 256))
        hist_float = hist.astype(np.float32)
        total = hist_float.sum()
        if total > 0:
            hist_float /= total
        hist_features.append(hist_float)

    return np.concatenate(hist_features).astype(np.float32)


def extract_glcm_features(
    image_rgb: np.ndarray,
    distances: Sequence[int] = (1, 3, 5),
    angles: Sequence[float] = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
) -> np.ndarray:
    """
    Extract Gray-Level Co-occurrence Matrix (GLCM / Haralick) texture properties:
    contrast, dissimilarity, homogeneity, energy, correlation, and ASM.

    Args:
        image_rgb: NumPy array of shape (H, W, 3) or uint8 grayscale (H, W).
        distances: Pixel pair distance offsets.
        angles: Pixel pair angle offsets in radians.

    Returns:
        1D np.ndarray of texture features.
    """
    try:
        from skimage.feature import graycomatrix, graycoprops
        from skimage.color import rgb2gray
    except ImportError:
        logger.warning(
            "scikit-image is not installed. Returning fallback zero texture vector. "
            "Please install scikit-image from requirements.txt."
        )
        return np.zeros(len(distances) * len(angles) * 6, dtype=np.float32)

    if image_rgb.ndim == 3:
        if image_rgb.dtype != np.uint8:
            if np.min(image_rgb) < 0:
                image_rgb = denormalize_image(image_rgb)
            else:
                image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)
        gray = rgb2gray(image_rgb)
        gray_uint8 = (gray * 255).astype(np.uint8)
    else:
        gray_uint8 = image_rgb.astype(np.uint8)

    # Compute GLCM
    glcm = graycomatrix(
        gray_uint8,
        distances=list(distances),
        angles=list(angles),
        levels=256,
        symmetric=True,
        normed=True,
    )

    properties = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    features: List[float] = []
    for prop in properties:
        val = graycoprops(glcm, prop).ravel()
        features.extend(val.tolist())

    return np.array(features, dtype=np.float32)


def extract_classical_feature_vector(image_path_or_array: Union[str, Path, np.ndarray]) -> np.ndarray:
    """
    Extract joint Color Histogram + GLCM Haralick texture feature vector
    for classical ML classification (SVM / Random Forest).

    Args:
        image_path_or_array: Path to image or RGB array.

    Returns:
        1D float32 feature vector.
    """
    if isinstance(image_path_or_array, (str, Path)):
        with Image.open(image_path_or_array) as img:
            arr = np.array(img.convert("RGB"))
    else:
        arr = image_path_or_array

    color_hist = extract_color_histogram(arr, bins_per_channel=16, color_space="hsv")
    glcm_feat = extract_glcm_features(arr)
    return np.concatenate([color_hist, glcm_feat]).astype(np.float32)


# ---------------------------------------------------------------------------
# Stratified Partitioning & Leakage Prevention
# ---------------------------------------------------------------------------

@dataclass
class SplitManifest:
    """Metadata manifest tracking partitioned datasets to ensure zero leakage."""
    seed: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    total_images: int
    train_counts: Dict[str, int]
    val_counts: Dict[str, int]
    test_counts: Dict[str, int]
    train_files: Dict[str, List[str]]
    val_files: Dict[str, List[str]]
    test_files: Dict[str, List[str]]


def scan_raw_dataset(raw_dir: Union[str, Path]) -> Dict[str, List[Path]]:
    """
    Scan the raw dataset directory and discover images organized by class subdirectory.
    Expected structure:
        raw_dir/
            good/
            damp/
            wet/

    Args:
        raw_dir: Root path to raw dataset.

    Returns:
        Dictionary mapping class_name -> list of Path objects.
    """
    raw_path = Path(raw_dir)
    class_files: Dict[str, List[Path]] = {cls_name: [] for cls_name in TARGET_CLASSES}

    if not raw_path.exists():
        logger.warning(f"Raw data directory does not exist: {raw_path}")
        return class_files

    for cls_name in TARGET_CLASSES:
        cls_dir = raw_path / cls_name
        if not cls_dir.is_dir():
            logger.warning(f"Class folder not found: {cls_dir}")
            continue

        for ext in VALID_IMAGE_EXTENSIONS:
            # Case-insensitive extension search
            class_files[cls_name].extend(cls_dir.glob(f"*{ext}"))
            class_files[cls_name].extend(cls_dir.glob(f"*{ext.upper()}"))

        # Deduplicate and sort for deterministic ordering
        class_files[cls_name] = sorted(list(set(class_files[cls_name])))
        logger.info(f"Discovered {len(class_files[cls_name])} raw images for class '{cls_name}'.")

    return class_files


def split_dataset_stratified(
    class_files: Dict[str, List[Path]],
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    seed: int = 42,
) -> Dict[str, Dict[str, List[Path]]]:
    """
    Partition images per class with stratified sampling according to exact ratios (70/15/15).
    Guarantees reproducible splits with zero data leakage before augmentation.

    Args:
        class_files: Mapping of class_name -> List of Paths.
        train_ratio: Fraction for training (default 0.70).
        val_ratio: Fraction for validation (default 0.15).
        test_ratio: Fraction for testing (default 0.15).
        seed: Random seed for shuffling.

    Returns:
        Nested dict: {
            "train": {cls: [paths]},
            "val": {cls: [paths]},
            "test": {cls: [paths]}
        }
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-3):
        raise ValueError(
            f"Split ratios must sum to 1.0. Given: train={train_ratio}, val={val_ratio}, test={test_ratio}"
        )

    rng = np.random.RandomState(seed)

    splits: Dict[str, Dict[str, List[Path]]] = {
        "train": {cls_name: [] for cls_name in TARGET_CLASSES},
        "val": {cls_name: [] for cls_name in TARGET_CLASSES},
        "test": {cls_name: [] for cls_name in TARGET_CLASSES},
    }

    for cls_name, files in class_files.items():
        if not files:
            continue

        shuffled = list(files)
        rng.shuffle(shuffled)
        n_total = len(shuffled)

        n_train = int(round(n_total * train_ratio))
        n_val = int(round(n_total * val_ratio))
        # Ensure remaining items go to test set to avoid rounding loss
        n_test = n_total - n_train - n_val

        # Handle edge cases for very small datasets
        if n_total >= 3 and (n_train == 0 or n_val == 0 or n_test == 0):
            n_train = max(1, n_train)
            n_val = max(1, n_val)
            n_test = max(1, n_total - n_train - n_val)

        train_slice = shuffled[:n_train]
        val_slice = shuffled[n_train:n_train + n_val]
        test_slice = shuffled[n_train + n_val:]

        splits["train"][cls_name] = train_slice
        splits["val"][cls_name] = val_slice
        splits["test"][cls_name] = test_slice

        logger.info(
            f"Class '{cls_name}' ({n_total} total) -> "
            f"Train: {len(train_slice)} ({len(train_slice)/n_total*100:.1f}%), "
            f"Val: {len(val_slice)} ({len(val_slice)/n_total*100:.1f}%), "
            f"Test: {len(test_slice)} ({len(test_slice)/n_total*100:.1f}%)"
        )

    return splits


def verify_no_data_leakage(splits: Dict[str, Dict[str, List[Path]]]) -> bool:
    """
    Enforce strict No-Data-Leakage invariant.
    Asserts that:
      train_files ∩ val_files == ∅
      train_files ∩ test_files == ∅
      val_files ∩ test_files == ∅

    Returns:
        True if zero leakage is verified. Raises AssertionError if leakage occurs.
    """
    train_set: set[str] = {p.resolve().as_posix() for paths in splits["train"].values() for p in paths}
    val_set: set[str] = {p.resolve().as_posix() for paths in splits["val"].values() for p in paths}
    test_set: set[str] = {p.resolve().as_posix() for paths in splits["test"].values() for p in paths}

    train_val_leak = train_set.intersection(val_set)
    train_test_leak = train_set.intersection(test_set)
    val_test_leak = val_set.intersection(test_set)

    if train_val_leak:
        raise AssertionError(f"FATAL: Data leakage detected between Train and Val ({len(train_val_leak)} files)!")
    if train_test_leak:
        raise AssertionError(f"FATAL: Data leakage detected between Train and Test ({len(train_test_leak)} files)!")
    if val_test_leak:
        raise AssertionError(f"FATAL: Data leakage detected between Val and Test ({len(val_test_leak)} files)!")

    logger.info("Verification passed: ZERO data leakage detected across partitions.")
    return True


def copy_split_to_processed(
    splits: Dict[str, Dict[str, List[Path]]],
    processed_dir: Union[str, Path],
    clear_existing: bool = False,
) -> SplitManifest:
    """
    Copy partitioned images to the standard processed directory layout:
        processed_dir/
            train/good/, train/damp/, train/wet/
            val/good/, val/damp/, val/wet/
            test/good/, test/damp/, test/wet/
    Generates and saves split_manifest.json for audit and reproducibility.

    Args:
        splits: Partitions from split_dataset_stratified.
        processed_dir: Target destination root.
        clear_existing: If True, cleans existing partition subdirectories first.

    Returns:
        SplitManifest instance.
    """
    target_root = Path(processed_dir)
    target_root.mkdir(parents=True, exist_ok=True)

    # Verify leakage before writing to disk
    verify_no_data_leakage(splits)

    manifest_counts: Dict[str, Dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    manifest_files: Dict[str, Dict[str, List[str]]] = {"train": {}, "val": {}, "test": {}}
    total_count: int = 0

    for split_name in ("train", "val", "test"):
        split_dir = target_root / split_name
        for cls_name in TARGET_CLASSES:
            cls_target_dir = split_dir / cls_name
            if clear_existing and cls_target_dir.exists():
                shutil.rmtree(cls_target_dir)
            cls_target_dir.mkdir(parents=True, exist_ok=True)

            file_list = splits[split_name][cls_name]
            manifest_counts[split_name][cls_name] = len(file_list)
            manifest_files[split_name][cls_name] = [p.name for p in file_list]
            total_count += len(file_list)

            for src_path in file_list:
                dst_path = cls_target_dir / src_path.name
                shutil.copy2(src_path, dst_path)

    manifest = SplitManifest(
        seed=42,
        train_ratio=DEFAULT_TRAIN_RATIO,
        val_ratio=DEFAULT_VAL_RATIO,
        test_ratio=DEFAULT_TEST_RATIO,
        total_images=total_count,
        train_counts=manifest_counts["train"],
        val_counts=manifest_counts["val"],
        test_counts=manifest_counts["test"],
        train_files=manifest_files["train"],
        val_files=manifest_files["val"],
        test_files=manifest_files["test"],
    )

    manifest_path = target_root / "split_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(asdict(manifest), f, indent=2)

    logger.info(f"Dataset successfully staged to '{processed_dir}'. Manifest saved to '{manifest_path}'.")
    return manifest


# ---------------------------------------------------------------------------
# CLI & Standalone Execution
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stratified Preprocessing & Dataset Splitting for Poultry Bedding Classifier"
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw",
        help="Path to raw dataset root (default: data/raw)",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed",
        help="Path to processed target root (default: data/processed)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=DEFAULT_TRAIN_RATIO,
        help="Training partition ratio (default: 0.70)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
        help="Validation partition ratio (default: 0.15)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=DEFAULT_TEST_RATIO,
        help="Testing partition ratio (default: 0.15)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified sampling (default: 42)",
    )
    parser.add_argument(
        "--clear-existing",
        action="store_true",
        help="Clear existing files in processed directories before copying",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger.info("Initializing dataset preprocessing pipeline...")
    logger.info(f"Target classes: {TARGET_CLASSES}")
    logger.info(f"Image dimensions: {IMG_SIZE} (MobileNetV2 standard: [-1, 1] normalization)")

    class_files = scan_raw_dataset(args.raw_dir)
    total_found = sum(len(f) for f in class_files.values())

    if total_found == 0:
        logger.warning(
            f"No raw images found in '{args.raw_dir}'. "
            "Please place bedding images in 'data/raw/good', 'data/raw/damp', and 'data/raw/wet'."
        )
        return

    logger.info(f"Found {total_found} total images. Partitioning with seed={args.seed}...")
    splits = split_dataset_stratified(
        class_files,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    copy_split_to_processed(
        splits,
        processed_dir=args.processed_dir,
        clear_existing=args.clear_existing,
    )
    logger.info("Preprocessing and stratified staging completed successfully.")


if __name__ == "__main__":
    main()
