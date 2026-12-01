"""
TFLite Export and Parity Verification Script
Poultry Bedding Condition Classifier

Responsibilities:
1. Loads trained Keras model (`models/bedding_mobilenetv2.keras`).
2. Converts to TensorFlow Lite with post-training float16 quantization.
3. Saves to `models/bedding_classifier.tflite` and mirrors to `android-app/app/src/main/assets/`.
4. Generates `models/labels.txt` in exact target class index order (`good`, `damp`, `wet`).
5. Verifies parity between Keras and TFLite output probabilities on sample/dummy input.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Sibling import resolution
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from preprocess import (
    ADVICE_MAP,
    IMG_HEIGHT,
    IMG_SIZE,
    IMG_WIDTH,
    TARGET_CLASSES,
    load_and_preprocess_image,
    resize_and_normalize,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("export_tflite")

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    logger.warning(
        "TensorFlow is not installed in the active environment. "
        "Please install via `pip install -r requirements.txt` to run TFLite export."
    )


# ---------------------------------------------------------------------------
# Label Generation
# ---------------------------------------------------------------------------

def write_labels_file(output_paths: Sequence[Union[str, Path]]) -> None:
    """
    Write target classes to labels.txt in exact index order:
    0: good
    1: damp
    2: wet
    """
    content = "\n".join(TARGET_CLASSES) + "\n"
    for out_p in output_paths:
        path = Path(out_p)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info(f"Generated labels file at: {path}")


# ---------------------------------------------------------------------------
# TFLite Conversion with Float16 Quantization
# ---------------------------------------------------------------------------

def convert_to_tflite_float16(
    keras_model: tf.keras.Model,
    output_tflite_path: Path,
) -> bytes:
    """
    Convert a tf.keras model to TensorFlow Lite format with post-training float16 quantization.

    Args:
        keras_model: Trained Keras model instance.
        output_tflite_path: Destination path for .tflite file.

    Returns:
        Converted model bytes.
    """
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow is required for TFLite conversion.")

    logger.info("Initializing TFLite Converter from Keras model...")
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)

    # Post-training float16 quantization for optimal mid-range mobile performance
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

    logger.info("Converting model with post-training float16 quantization...")
    tflite_quant_model = converter.convert()

    output_tflite_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_tflite_path, "wb") as f:
        f.write(tflite_quant_model)

    file_size_mb = len(tflite_quant_model) / (1024 * 1024)
    logger.info(f"Exported float16 TFLite model to: {output_tflite_path} ({file_size_mb:.2f} MB)")
    return tflite_quant_model


# ---------------------------------------------------------------------------
# Model Parity Verification
# ---------------------------------------------------------------------------

def verify_model_parity(
    keras_model: tf.keras.Model,
    tflite_model_path: Path,
    sample_image_path: Optional[Path] = None,
    tolerance: float = 0.05,
) -> Tuple[bool, float, Dict[str, Any]]:
    """
    Compare probability predictions of .keras model vs. float16 .tflite model on a test input.
    Ensures that preprocessing and numerical outputs match within acceptable quantization tolerance.

    Args:
        keras_model: Keras model instance.
        tflite_model_path: Path to .tflite model file.
        sample_image_path: Optional path to an image file. If None or not found, uses synthetic image.
        tolerance: Maximum permissible absolute probability difference (default: 0.05).

    Returns:
        (passed, max_abs_difference, summary_dict)
    """
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow is required for model verification.")

    # 1. Prepare normalized test input of shape (1, 224, 224, 3) in [-1.0, 1.0]
    if sample_image_path and Path(sample_image_path).is_file():
        logger.info(f"Using sample image for parity test: {sample_image_path}")
        norm_img = load_and_preprocess_image(sample_image_path)
        input_data = np.expand_dims(norm_img, axis=0)
    else:
        logger.info("No sample image provided; generating synthetic 224x224 RGB test pattern...")
        synthetic_img = np.random.randint(0, 256, (IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)
        norm_img = resize_and_normalize(synthetic_img)
        input_data = np.expand_dims(norm_img, axis=0)

    # 2. Run inference with Keras model
    keras_preds = keras_model.predict(input_data, verbose=0)[0]

    # 3. Run inference with TFLite model
    interpreter = tf.lite.Interpreter(model_path=str(tflite_model_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    interpreter.set_tensor(input_details[0]["index"], input_data.astype(np.float32))
    interpreter.invoke()
    tflite_preds = interpreter.get_tensor(output_details[0]["index"])[0]

    # 4. Compare outputs
    abs_diffs = np.abs(keras_preds - tflite_preds)
    max_diff = float(np.max(abs_diffs))

    logger.info("=" * 65)
    logger.info("       MODEL PARITY VERIFICATION (Keras vs. TFLite Float16)      ")
    logger.info("=" * 65)
    logger.info(f"{'Class':<10} | {'Keras Prob':<14} | {'TFLite Prob':<14} | {'Abs Diff':<10}")
    logger.info("-" * 65)

    comparison_details: Dict[str, Dict[str, float]] = {}
    for idx, cls_name in enumerate(TARGET_CLASSES):
        k_prob = float(keras_preds[idx])
        t_prob = float(tflite_preds[idx])
        diff = float(abs_diffs[idx])
        comparison_details[cls_name] = {
            "keras_probability": k_prob,
            "tflite_probability": t_prob,
            "absolute_difference": diff,
        }
        logger.info(f"{cls_name:<10} | {k_prob:<14.5f} | {t_prob:<14.5f} | {diff:<10.5f}")

    logger.info("-" * 65)
    logger.info(f"Maximum Absolute Probability Difference: {max_diff:.6f}")

    passed = max_diff <= tolerance
    if passed:
        logger.info(f"PARITY VERIFIED: Max diff ({max_diff:.6f}) <= tolerance ({tolerance}).")
    else:
        logger.warning(
            f"PARITY WARNING: Max diff ({max_diff:.6f}) exceeded tolerance ({tolerance})!"
        )

    summary = {
        "parity_verified": passed,
        "max_absolute_difference": max_diff,
        "tolerance": tolerance,
        "comparisons": comparison_details,
    }
    return passed, max_diff, summary


# ---------------------------------------------------------------------------
# CLI & Execution
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Keras MobileNetV2 model to Float16 TFLite and verify parity"
    )
    parser.add_argument(
        "--keras-model",
        type=str,
        default="models/bedding_mobilenetv2.keras",
        help="Path to trained Keras model (default: models/bedding_mobilenetv2.keras)",
    )
    parser.add_argument(
        "--output-tflite",
        type=str,
        default="models/bedding_classifier.tflite",
        help="Destination path for exported .tflite model (default: models/bedding_classifier.tflite)",
    )
    parser.add_argument(
        "--android-assets-dir",
        type=str,
        default="../android-app/app/src/main/assets",
        help="Path to android-app assets directory to mirror model and labels",
    )
    parser.add_argument(
        "--sample-image",
        type=str,
        default=None,
        help="Path to sample image for parity testing (optional, defaults to synthetic)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="Maximum allowable absolute probability difference (default: 0.05)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger.info("Initializing TFLite Float16 Export Pipeline...")

    if not TF_AVAILABLE:
        logger.error("TensorFlow is not installed. Please run: pip install -r requirements.txt")
        sys.exit(1)

    keras_path = Path(args.keras_model)
    output_tflite_path = Path(args.output_tflite)
    android_assets = Path(args.android_assets_dir)

    # 1. Load Keras Model
    if not keras_path.is_file():
        logger.error(
            f"Keras model not found at '{keras_path}'. "
            "Please train the model first by running `python src/train_mobilenet.py`."
        )
        sys.exit(1)

    logger.info(f"Loading Keras model from: {keras_path}")
    keras_model = tf.keras.models.load_model(str(keras_path))

    # 2. Convert to Float16 TFLite
    convert_to_tflite_float16(keras_model, output_tflite_path)

    # 3. Generate labels.txt in models/ and android-app assets/
    labels_paths = [
        output_tflite_path.parent / "labels.txt",
    ]
    if android_assets.exists():
        labels_paths.append(android_assets / "labels.txt")
        # Mirror tflite model to android assets
        android_model_dst = android_assets / output_tflite_path.name
        shutil.copy2(output_tflite_path, android_model_dst)
        logger.info(f"Mirrored TFLite model directly to Android assets: {android_model_dst}")

    write_labels_file(labels_paths)

    # 4. Parity Verification
    sample_img_p = Path(args.sample_image) if args.sample_image else None
    passed, max_diff, _ = verify_model_parity(
        keras_model=keras_model,
        tflite_model_path=output_tflite_path,
        sample_image_path=sample_img_p,
        tolerance=args.tolerance,
    )

    if passed:
        logger.info("Export and verification completed successfully!")
    else:
        logger.warning("Export succeeded with quantization difference warnings.")


if __name__ == "__main__":
    main()

