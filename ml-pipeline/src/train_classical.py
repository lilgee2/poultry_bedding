"""
Classical ML Baseline Training Script
Poultry Bedding Condition Classifier

Track: Classical Machine Learning
Extracts color features (RGB + HSV histograms) and Haralick/GLCM texture properties
(contrast, dissimilarity, homogeneity, energy, correlation via skimage.feature).
Trains and benchmarks Random Forest vs. SVM (RBF kernel), generates test confusion
matrices and classification reports, and persists the best model using joblib.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import SVC

# Ensure sibling imports work regardless of working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from preprocess import (
    ADVICE_MAP,
    IMG_SIZE,
    TARGET_CLASSES,
    VALID_IMAGE_EXTENSIONS,
    denormalize_image,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_classical")


# ---------------------------------------------------------------------------
# Feature Extraction (RGB/HSV Histograms + GLCM / Haralick Texture)
# ---------------------------------------------------------------------------

def extract_rgb_histogram(image_arr: np.ndarray, bins: int = 16) -> np.ndarray:
    """
    Extract normalized 3-channel RGB color histogram.

    Args:
        image_arr: RGB array (H, W, 3) in [0, 255].
        bins: Number of bins per color channel (default: 16 -> 48 features).

    Returns:
        1D float32 array of shape (bins * 3,).
    """
    hist_feats: List[np.ndarray] = []
    for c in range(3):
        hist, _ = np.histogram(image_arr[:, :, c], bins=bins, range=(0, 256))
        hist_f = hist.astype(np.float32)
        total = hist_f.sum()
        if total > 0:
            hist_f /= total
        hist_feats.append(hist_f)
    return np.concatenate(hist_feats).astype(np.float32)


def extract_hsv_histogram(image_arr: np.ndarray, bins: int = 16) -> np.ndarray:
    """
    Extract normalized HSV color histogram (resilient to chicken house illumination).

    Args:
        image_arr: RGB array (H, W, 3) in [0, 255].
        bins: Number of bins per channel (default: 16 -> 48 features).

    Returns:
        1D float32 array of shape (bins * 3,).
    """
    pil_img = Image.fromarray(image_arr)
    hsv_arr = np.array(pil_img.convert("HSV"))

    hist_feats: List[np.ndarray] = []
    for c in range(3):
        hist, _ = np.histogram(hsv_arr[:, :, c], bins=bins, range=(0, 256))
        hist_f = hist.astype(np.float32)
        total = hist_f.sum()
        if total > 0:
            hist_f /= total
        hist_feats.append(hist_f)
    return np.concatenate(hist_feats).astype(np.float32)


def extract_glcm_texture_features(
    image_arr: np.ndarray,
    distances: Sequence[int] = (1, 3, 5),
    angles: Sequence[float] = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
) -> np.ndarray:
    """
    Extract Haralick / GLCM texture properties: contrast, dissimilarity,
    homogeneity, energy, and correlation using skimage.feature.

    Args:
        image_arr: RGB array (H, W, 3) or uint8 grayscale.
        distances: Pixel pair distance offsets.
        angles: Pixel pair angle offsets in radians.

    Returns:
        1D float32 array of texture features (num_properties * len(distances) * len(angles)).
    """
    try:
        from skimage.color import rgb2gray
        from skimage.feature import graycomatrix, graycoprops
    except ImportError:
        logger.warning(
            "scikit-image is not installed. Returning zero-filled texture features. "
            "Install scikit-image via requirements.txt."
        )
        return np.zeros(len(distances) * len(angles) * 5, dtype=np.float32)

    if image_arr.ndim == 3:
        gray = rgb2gray(image_arr)
        gray_uint8 = (gray * 255).astype(np.uint8)
    else:
        gray_uint8 = image_arr.astype(np.uint8)

    # Compute co-occurrence matrix
    glcm = graycomatrix(
        gray_uint8,
        distances=list(distances),
        angles=list(angles),
        levels=256,
        symmetric=True,
        normed=True,
    )

    # Properties requested: contrast, dissimilarity, homogeneity, energy, correlation
    requested_props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
    features: List[float] = []
    for prop in requested_props:
        val = graycoprops(glcm, prop).ravel()
        features.extend(val.tolist())

    return np.array(features, dtype=np.float32)


def extract_features_from_image(image_input: Union[str, Path, Image.Image, np.ndarray]) -> np.ndarray:
    """
    Combine RGB histogram, HSV histogram, and GLCM texture features into a unified 1D vector.

    Args:
        image_input: Path, PIL Image, or RGB uint8 array.

    Returns:
        1D float32 feature vector.
    """
    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as img:
            arr = np.array(img.convert("RGB"))
    elif isinstance(image_input, Image.Image):
        arr = np.array(image_input.convert("RGB"))
    elif isinstance(image_input, np.ndarray):
        if image_input.dtype != np.uint8 and np.min(image_input) < 0:
            arr = denormalize_image(image_input)
        else:
            arr = image_input.astype(np.uint8)
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    rgb_hist = extract_rgb_histogram(arr, bins=16)
    hsv_hist = extract_hsv_histogram(arr, bins=16)
    glcm_feat = extract_glcm_texture_features(arr)

    return np.concatenate([rgb_hist, hsv_hist, glcm_feat]).astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset Loading
# ---------------------------------------------------------------------------

def load_split_features(
    processed_dir: Union[str, Path],
    split_name: str,
    classes: Sequence[str] = TARGET_CLASSES,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load images from a processed split directory (e.g. data/processed/train),
    extract classical feature vectors, and encode labels.

    Args:
        processed_dir: Root of processed datasets.
        split_name: 'train', 'val', or 'test'.
        classes: Ordered target class names.

    Returns:
        (X, y, file_paths) where X is float32 (N, D), y is int64 (N,).
    """
    split_dir = Path(processed_dir) / split_name
    features_list: List[np.ndarray] = []
    labels_list: List[int] = []
    paths_list: List[str] = []

    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

    if not split_dir.exists():
        logger.warning(f"Split directory not found: {split_dir}")
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64), []

    for cls_name in classes:
        cls_dir = split_dir / cls_name
        if not cls_dir.is_dir():
            continue

        image_paths: List[Path] = []
        for ext in VALID_IMAGE_EXTENSIONS:
            image_paths.extend(cls_dir.glob(f"*{ext}"))
            image_paths.extend(cls_dir.glob(f"*{ext.upper()}"))

        image_paths = sorted(list(set(image_paths)))
        logger.info(f"Loading '{split_name}/{cls_name}': {len(image_paths)} images found.")

        for img_p in image_paths:
            try:
                feat = extract_features_from_image(img_p)
                features_list.append(feat)
                labels_list.append(class_to_idx[cls_name])
                paths_list.append(str(img_p))
            except Exception as e:
                logger.warning(f"Skipping corrupt image {img_p}: {e}")

    if not features_list:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64), []

    X = np.vstack(features_list).astype(np.float32)
    y = np.array(labels_list, dtype=np.int64)
    logger.info(f"Loaded '{split_name}' dataset: shape X={X.shape}, y={y.shape}.")
    return X, y, paths_list


# ---------------------------------------------------------------------------
# Training & Benchmarking
# ---------------------------------------------------------------------------

def train_and_evaluate_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
    seed: int = 42,
) -> Tuple[Any, str, Dict[str, Any]]:
    """
    Train Random Forest and SVM (RBF kernel) on the training set,
    evaluate on the test set, generate confusion matrix plots, and select the best model.

    Args:
        X_train: Training features.
        y_train: Training integer labels.
        X_test: Test features.
        y_test: Test integer labels.
        output_dir: Directory to save confusion matrix plots and metrics.
        seed: Random seed for reproducibility.

    Returns:
        (best_model, best_model_name, metrics_dict)
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    models = {
        "Random_Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "SVM_RBF": SVC(
            kernel="rbf",
            C=1.0,
            random_state=seed,
            class_weight="balanced",
        ),
    }

    results: Dict[str, Any] = {}
    best_model_name: Optional[str] = None
    best_f1: float = -1.0
    best_model: Optional[Any] = None

    class_names = list(TARGET_CLASSES)

    for name, model in models.items():
        logger.info(f"--- Training {name} ---")
        model.fit(X_train, y_train)

        # Test evaluation
        y_pred = model.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        macro_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        macro_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        report_dict = classification_report(
            y_test,
            y_pred,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        report_text = classification_report(
            y_test,
            y_pred,
            target_names=class_names,
            zero_division=0,
        )

        logger.info(f"\n{name} Test Classification Report:\n{report_text}")

        # Confusion Matrix PNG
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        disp.plot(cmap="Blues", ax=ax, colorbar=True)
        ax.set_title(f"Confusion Matrix: {name} (Acc: {acc*100:.1f}%)")
        plt.tight_layout()

        cm_path = output_dir / f"confusion_matrix_{name.lower()}.png"
        fig.savefig(cm_path, dpi=200)
        plt.close(fig)
        logger.info(f"Saved confusion matrix plot to: {cm_path}")

        results[name] = {
            "accuracy": acc,
            "macro_precision": macro_prec,
            "macro_recall": macro_rec,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "classification_report": report_dict,
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_plot": str(cm_path),
        }

        # Select best model based on macro F1-score
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_model_name = name
            best_model = model

    logger.info(
        f"Benchmark Winner: {best_model_name} with Macro F1={best_f1:.4f} "
        f"(Accuracy={results[best_model_name]['accuracy']*100:.2f}%)"
    )

    metrics_file = output_dir / "classical_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved comparative metrics to: {metrics_file}")

    return best_model, str(best_model_name), results


# ---------------------------------------------------------------------------
# CLI & Execution
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate Classical ML baseline models")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed",
        help="Path to processed dataset root containing train/ and test/ (default: data/processed)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/classical",
        help="Directory to save evaluation plots and reports (default: outputs/classical)",
    )
    parser.add_argument(
        "--model-output",
        type=str,
        default="models/best_classical_model.joblib",
        help="Path to persist the best trained classical model (default: models/best_classical_model.joblib)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger.info("Initializing Classical ML Training Pipeline...")

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    model_output_path = Path(args.model_output)

    # Load Train and Test features
    X_train, y_train, _ = load_split_features(data_dir, "train")
    X_test, y_test, _ = load_split_features(data_dir, "test")

    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
        logger.error(
            f"No images loaded from '{data_dir}'. "
            "Ensure you have run `python src/preprocess.py` to populate train/ and test/ sets."
        )
        return

    logger.info(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features.")
    logger.info(f"Test set: {X_test.shape[0]} samples, {X_test.shape[1]} features.")

    # Train, benchmark, and evaluate
    best_model, best_name, _ = train_and_evaluate_models(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        output_dir=output_dir,
        seed=args.seed,
    )

    # Persist best model
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_output_path)
    logger.info(f"Successfully saved best classical model ({best_name}) to: {model_output_path}")


if __name__ == "__main__":
    main()
