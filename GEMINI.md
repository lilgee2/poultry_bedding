# Project: Poultry Bedding Condition Classifier

## Architecture
This repository has two independent modules:
1. `/ml-pipeline` (Python): Data preprocessing, Classical ML (Haralick/GLCM + color histograms) vs. MobileNetV2 transfer learning, evaluation, and TFLite export.
2. `/android-app` (Kotlin / Gradle KTS): Offline-first Android app using CameraX and TensorFlow Lite.

## Target Classes & Advice Mapping
- `good`: "Condition is good. Maintain current ventilation and monitoring."
- `damp`: "Bedding is damp. Turn the litter, check drinkers for leaks, and top up with dry material."
- `wet`: "Bedding is wet/caked. Remove wet patches and replace bedding immediately to prevent footpad dermatitis."

## Strict Technical Invariants
- **Preprocessing Parity:** Image resizing (`224x224`) and pixel normalization MUST be 100% identical between `ml-pipeline/src/train_mobilenet.py` and `android-app/.../BeddingClassifier.kt`.
- **Offline-First:** The Android app must run 100% on-device using `assets/bedding_classifier.tflite` and `assets/labels.txt`. Never add cloud API dependencies for inference.
- **No Data Leakage:** Always split datasets into `train` (70%), `val` (15%), and `test` (15%) with stratified sampling before applying augmentation.
- **TFLite Quantization:** Export using post-training `float16` quantization for mid-range Android performance, and always verify `.tflite` outputs against the `.keras` model on a test image.

## Coding Standards
- **Python:** Use type hints, modular scripts in `src/`, and keep dependencies pinned in `requirements.txt`.
- **Kotlin:** Run TFLite inference on `Dispatchers.Default` coroutines so the UI thread never blocks. Use CameraX for photo capture.

## Agent Workflow
- Plan before editing: propose the file tree or changes first, then implement module by module.
- Verify every script or Gradle config by running syntax/build checks before marking a task complete.