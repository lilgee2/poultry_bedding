"""
Deep Learning Transfer Learning Training Script
Poultry Bedding Condition Classifier

Track: Deep Learning (MobileNetV2)
Uses tf.keras.applications.MobileNetV2 with pre-trained ImageNet weights.
Attaches GlobalAveragePooling2D, Dropout(0.2), and Dense(3, activation='softmax').

STRICT PREPROCESSING PARITY INVARIANT:
- Input image shape: (224, 224, 3)
- Normalization: MobileNetV2 uses `tf.keras.applications.mobilenet_v2.preprocess_input`,
  which maps raw RGB pixel values in [0, 255] strictly to [-1.0, 1.0]:
      normalized_pixel = (raw_pixel / 127.5) - 1.0
  Equivalently:
      normalized_pixel = (raw_pixel - 127.5) / 127.5
- Kotlin Mirror Parity:
  Android app BeddingClassifier.kt MUST use the identical calculation:
      val normalizedPixel = (pixelValue - 127.5f) / 127.5f

TRAINING PHASES:
- Phase 1: Train top classifier head with frozen base layers (10-15 epochs, EarlyStopping).
- Phase 2: Unfreeze top 30 base layers and fine-tune with low learning rate (1e-5).

OUTPUTS:
- Training curves (accuracy & loss): outputs/mobilenet/training_curves.png
- Test confusion matrix: outputs/mobilenet/confusion_matrix.png
- Classification report & metrics: outputs/mobilenet/mobilenet_metrics.json
- Final trained model: models/bedding_mobilenetv2.keras
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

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
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_mobilenet")


# ---------------------------------------------------------------------------
# TensorFlow Import Guard & Module Setup
# ---------------------------------------------------------------------------

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    from tensorflow.keras.callbacks import (
        EarlyStopping,
        ModelCheckpoint,
        ReduceLROnPlateau,
    )
    from tensorflow.keras.models import Model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    logger.warning(
        "TensorFlow is not currently installed in this environment. "
        "Please install requirements via `pip install -r requirements.txt` before training."
    )


# ---------------------------------------------------------------------------
# Model Architecture
# ---------------------------------------------------------------------------

def build_mobilenetv2_classifier(
    input_shape: Tuple[int, int, int] = (IMG_WIDTH, IMG_HEIGHT, 3),
    num_classes: int = len(TARGET_CLASSES),
    dropout_rate: float = 0.2,
) -> Tuple[Model, Model]:
    """
    Construct MobileNetV2 transfer learning model.

    Architecture:
    1. Input layer: (224, 224, 3)
    2. MobileNetV2 base (include_top=False, weights='imagenet')
    3. GlobalAveragePooling2D
    4. Dropout(0.2)
    5. Dense(3, activation='softmax')

    Args:
        input_shape: (height, width, channels), default (224, 224, 3).
        num_classes: Number of target categories (3: good, damp, wet).
        dropout_rate: Dropout fraction before the classification layer.

    Returns:
        (full_model, base_model)
    """
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow is required to build the MobileNetV2 model.")

    # Base feature extractor
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    # Freeze base model initially for Phase 1
    base_model.trainable = False

    # Define model graph
    inputs = keras.Input(shape=input_shape, name="input_image")
    # Base model pass with training=False to keep BatchNormalization in inference mode
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classification_head")(x)

    model = Model(inputs=inputs, outputs=outputs, name="bedding_mobilenetv2")
    return model, base_model


# ---------------------------------------------------------------------------
# Data Loading & Data Augmentation (Train-Only)
# ---------------------------------------------------------------------------

def get_data_augmentation_layer() -> keras.Sequential:
    """
    Data augmentation pipeline applied strictly to the training partition.
    Prevents data leakage by ensuring validation and test partitions remain unaugmented.
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomTranslation(height_factor=0.05, width_factor=0.05),
        ],
        name="train_data_augmentation",
    )


def create_datasets(
    data_dir: Path,
    batch_size: int = 32,
    image_size: Tuple[int, int] = (IMG_WIDTH, IMG_HEIGHT),
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Load train, validation, and test datasets from partitioned directories.
    Applies tf.keras.applications.mobilenet_v2.preprocess_input to scale to [-1, 1].

    Args:
        data_dir: Root directory containing 'train/', 'val/', and 'test/' folders.
        batch_size: Mini-batch size.
        image_size: Dimensions (width, height) = (224, 224).

    Returns:
        (train_ds, val_ds, test_ds)
    """
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow is required to create datasets.")

    class_names = list(TARGET_CLASSES)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    for d in (train_dir, val_dir, test_dir):
        if not d.exists():
            raise FileNotFoundError(f"Partition directory missing: {d}")

    # Load raw datasets with categorical labels
    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        class_names=class_names,
        label_mode="categorical",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=True,
        seed=42,
    )

    val_ds = keras.utils.image_dataset_from_directory(
        val_dir,
        class_names=class_names,
        label_mode="categorical",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
    )

    test_ds = keras.utils.image_dataset_from_directory(
        test_dir,
        class_names=class_names,
        label_mode="categorical",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
    )

    augmentation = get_data_augmentation_layer()

    # Preprocessing transformation: maps [0, 255] float to [-1.0, 1.0]
    def preprocess_train(images: tf.Tensor, labels: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        aug_images = augmentation(images, training=True)
        norm_images = preprocess_input(aug_images)
        return norm_images, labels

    def preprocess_eval(images: tf.Tensor, labels: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        norm_images = preprocess_input(images)
        return norm_images, labels

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(preprocess_train, num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_ds.map(preprocess_eval, num_parallel_calls=autotune).prefetch(autotune)
    test_ds = test_ds.map(preprocess_eval, num_parallel_calls=autotune).prefetch(autotune)

    logger.info("Successfully loaded and batched train, val, and test datasets.")
    return train_ds, val_ds, test_ds


# ---------------------------------------------------------------------------
# Training Pipeline (2-Phase Transfer Learning)
# ---------------------------------------------------------------------------

def train_mobilenet_pipeline(
    data_dir: Path,
    output_dir: Path,
    model_save_path: Path,
    phase1_epochs: int = 15,
    phase2_epochs: int = 15,
    batch_size: int = 32,
    learning_rate_p1: float = 1e-3,
    learning_rate_p2: float = 1e-5,
    unfreeze_layers: int = 30,
) -> Dict[str, Any]:
    """
    Execute 2-Phase Transfer Learning:
    - Phase 1: Frozen base model training with early stopping.
    - Phase 2: Unfreeze top 30 layers and fine-tune with low learning rate (1e-5).
    - Evaluation: Test confusion matrix, metrics, and training curves.
    """
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow is required to train MobileNetV2.")

    output_dir.mkdir(parents=True, exist_ok=True)
    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Datasets
    train_ds, val_ds, test_ds = create_datasets(
        data_dir=data_dir,
        batch_size=batch_size,
    )

    # 2. Build Model
    model, base_model = build_mobilenetv2_classifier()
    model.summary(print_fn=logger.info)

    # 3. Phase 1: Train Top Classifier Head
    logger.info(f"=== Starting Phase 1: Frozen Base Model ({phase1_epochs} max epochs, lr={learning_rate_p1}) ===")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate_p1),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_p1 = [
        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history_p1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=phase1_epochs,
        callbacks=callbacks_p1,
    )

    # 4. Phase 2: Fine-Tuning Top N Layers
    logger.info(
        f"=== Starting Phase 2: Fine-Tuning Top {unfreeze_layers} Layers "
        f"({phase2_epochs} max epochs, lr={learning_rate_p2}) ==="
    )
    base_model.trainable = True

    # Freeze all layers before the top N layers
    for layer in base_model.layers[:-unfreeze_layers]:
        layer.trainable = False
    for layer in base_model.layers[-unfreeze_layers:]:
        layer.trainable = True

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate_p2),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_p2 = [
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(model_save_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    initial_epoch = len(history_p1.epoch)
    history_p2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=initial_epoch + phase2_epochs,
        initial_epoch=initial_epoch,
        callbacks=callbacks_p2,
    )

    # 5. Save Final Keras Model
    model.save(str(model_save_path))
    logger.info(f"Final model successfully saved to: {model_save_path}")

    # 6. Plot Combined Training Curves
    plot_training_curves(
        history_p1=history_p1,
        history_p2=history_p2,
        output_path=output_dir / "training_curves.png",
    )

    # 7. Evaluate on Test Partition
    metrics = evaluate_and_generate_artifacts(
        model=model,
        test_ds=test_ds,
        output_dir=output_dir,
    )

    return metrics


# ---------------------------------------------------------------------------
# Artifact Generation: Curves, Confusion Matrix, Classification Report
# ---------------------------------------------------------------------------

def plot_training_curves(
    history_p1: keras.callbacks.History,
    history_p2: keras.callbacks.History,
    output_path: Path,
) -> None:
    """
    Generate and save combined training and validation loss & accuracy curves across phases.
    """
    acc = history_p1.history.get("accuracy", []) + history_p2.history.get("accuracy", [])
    val_acc = history_p1.history.get("val_accuracy", []) + history_p2.history.get("val_accuracy", [])
    loss = history_p1.history.get("loss", []) + history_p2.history.get("loss", [])
    val_loss = history_p1.history.get("val_loss", []) + history_p2.history.get("val_loss", [])

    phase1_len = len(history_p1.epoch)
    epochs_range = range(1, len(acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy subplot
    ax1.plot(epochs_range, acc, label="Training Accuracy", color="#1f77b4", lw=2)
    ax1.plot(epochs_range, val_acc, label="Validation Accuracy", color="#ff7f0e", lw=2)
    if phase1_len < len(acc):
        ax1.axvline(x=phase1_len, color="gray", linestyle="--", label="Phase 2 Fine-Tuning")
    ax1.set_title("Training & Validation Accuracy")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Accuracy")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    # Loss subplot
    ax2.plot(epochs_range, loss, label="Training Loss", color="#1f77b4", lw=2)
    ax2.plot(epochs_range, val_loss, label="Validation Loss", color="#ff7f0e", lw=2)
    if phase1_len < len(loss):
        ax2.axvline(x=phase1_len, color="gray", linestyle="--", label="Phase 2 Fine-Tuning")
    ax2.set_title("Training & Validation Loss")
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    logger.info(f"Saved training curves to: {output_path}")


def evaluate_and_generate_artifacts(
    model: Model,
    test_ds: tf.data.Dataset,
    output_dir: Path,
) -> Dict[str, Any]:
    """
    Evaluate trained model on the test partition, compute classification metrics,
    save confusion matrix PNG and JSON report.
    """
    class_names = list(TARGET_CLASSES)
    y_true_list: List[int] = []
    y_pred_list: List[int] = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true_batch = np.argmax(labels.numpy(), axis=1)
        y_pred_batch = np.argmax(preds, axis=1)

        y_true_list.extend(y_true_batch.tolist())
        y_pred_list.extend(y_pred_batch.tolist())

    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)

    if len(y_true) == 0:
        logger.warning("Test dataset was empty. Skipping artifact generation.")
        return {}

    acc = float(accuracy_score(y_true, y_pred))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
    )

    logger.info(f"\nMobileNetV2 Test Classification Report:\n{report_text}")

    # Save Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap="Blues", ax=ax, colorbar=True)
    ax.set_title(f"MobileNetV2 Test Confusion Matrix (Acc: {acc*100:.1f}%)")
    plt.tight_layout()

    cm_path = output_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=200)
    plt.close(fig)
    logger.info(f"Saved test confusion matrix plot to: {cm_path}")

    # Metrics JSON
    metrics: Dict[str, Any] = {
        "model": "MobileNetV2_TransferLearning",
        "input_shape": [IMG_WIDTH, IMG_HEIGHT, 3],
        "normalization": "[-1.0, 1.0] via (pixel / 127.5) - 1.0",
        "test_accuracy": acc,
        "test_macro_precision": macro_prec,
        "test_macro_recall": macro_rec,
        "test_macro_f1": macro_f1,
        "test_weighted_f1": weighted_f1,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "advice_mapping": ADVICE_MAP,
    }

    metrics_path = output_dir / "mobilenet_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved evaluation metrics to: {metrics_path}")

    report_file_path = output_dir / "classification_report.txt"
    with open(report_file_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    return metrics


# ---------------------------------------------------------------------------
# CLI Argument Parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 Transfer Learning Model for Poultry Bedding Classification"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed",
        help="Path to processed root with train/, val/, test/ folders (default: data/processed)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/mobilenet",
        help="Directory to save evaluation plots and reports (default: outputs/mobilenet)",
    )
    parser.add_argument(
        "--model-output",
        type=str,
        default="models/bedding_mobilenetv2.keras",
        help="Path to save the final Keras model (default: models/bedding_mobilenetv2.keras)",
    )
    parser.add_argument(
        "--phase1-epochs",
        type=int,
        default=15,
        help="Number of epochs for Phase 1 frozen training (default: 15)",
    )
    parser.add_argument(
        "--phase2-epochs",
        type=int,
        default=15,
        help="Number of epochs for Phase 2 fine-tuning (default: 15)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training and evaluation (default: 32)",
    )
    parser.add_argument(
        "--lr-phase1",
        type=float,
        default=1e-3,
        help="Learning rate for Phase 1 (default: 1e-3)",
    )
    parser.add_argument(
        "--lr-phase2",
        type=float,
        default=1e-5,
        help="Learning rate for Phase 2 fine-tuning (default: 1e-5)",
    )
    parser.add_argument(
        "--unfreeze-layers",
        type=int,
        default=30,
        help="Number of top layers to unfreeze in Phase 2 (default: 30)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger.info("Initializing MobileNetV2 Transfer Learning Pipeline...")

    if not TF_AVAILABLE:
        logger.error(
            "TensorFlow is not installed in the active environment. "
            "Please run: pip install -r requirements.txt"
        )
        sys.exit(1)

    train_mobilenet_pipeline(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        model_save_path=Path(args.model_output),
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        batch_size=args.batch_size,
        learning_rate_p1=args.lr_phase1,
        learning_rate_p2=args.lr_phase2,
        unfreeze_layers=args.unfreeze_layers,
    )


if __name__ == "__main__":
    main()

