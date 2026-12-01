# Poultry Bedding Condition Classifier

An offline-first mobile decision-support system for poultry farmers to assess litter moisture condition (`good`, `damp`, `wet`) using on-device computer vision and actionable management guidance.

---

## Architecture

This repository contains two independent modules connected by an asset sync script:

```text
poultry_bedding/
├── ml-pipeline/       # Python: preprocessing, Classical ML vs. MobileNetV2, TFLite float16 export
├── android-app/       # Kotlin / Gradle KTS: 100% offline Android app (CameraX + TensorFlow Lite)
└── sync_assets.py     # Copies bedding_classifier.tflite & labels.txt into Android assets/
```

---

## Target Classes & Advice Mapping

| Class | Label | Actionable Guidance |
| :---: | :--- | :--- |
| `0` | `good` | Condition is good. Maintain current ventilation and monitoring. |
| `1` | `damp` | Bedding is damp. Turn the litter, check drinkers for leaks, and top up with dry material. |
| `2` | `wet` | Bedding is wet/caked. Remove wet patches and replace bedding immediately to prevent footpad dermatitis. |

---

## Prerequisites & Packages Needed to Run

### 1. System & Build Tools
* **Python:** `3.10+` (for ML training & TFLite export)
* **Java Development Kit (JDK):** `17`
* **Android SDK:** `compileSdk 34`, `targetSdk 34`, `minSdk 24` (`platforms;android-34`, `build-tools;34.0.0`, `platform-tools`)
* **Gradle & Kotlin:** Gradle `8.7`, Android Gradle Plugin `8.4.1`, Kotlin `1.9.24`

### 2. Python ML Pipeline Packages (`ml-pipeline/requirements.txt`)

Install all pinned Python dependencies via `pip install -r ml-pipeline/requirements.txt`:

| Package | Pinned Version | Purpose |
| :--- | :--- | :--- |
| `numpy` | `1.26.4` | Numerical arrays & pixel preprocessing |
| `scipy` | `1.13.1` | Scientific & statistical routines |
| `pillow` | `10.3.0` | Image loading & resizing |
| `opencv-python-headless` | `4.9.0.86` | Color space conversion & image processing |
| `scikit-image` | `0.23.2` | Haralick / GLCM texture feature extraction |
| `scikit-learn` | `1.5.0` | Random Forest, SVM & stratified dataset splitting |
| `joblib` | `1.4.2` | Classical model serialization |
| `tensorflow` | `2.16.1` | MobileNetV2 transfer learning & float16 TFLite export |
| `matplotlib` | `3.8.4` | Training curves & confusion matrix plots |
| `tqdm` | `4.66.4` | Progress reporting |

### 3. Android App Dependencies (`android-app/app/build.gradle.kts`)

Gradle resolves these dependencies automatically when syncing or building `/android-app`:

| Artifact | Version | Purpose |
| :--- | :--- | :--- |
| `androidx.core:core-ktx` | `1.13.1` | AndroidX Kotlin extensions |
| `androidx.appcompat:appcompat` | `1.6.1` | AppCompat activity & resource support |
| `com.google.android.material:material` | `1.12.0` | Material components, bottom sheets & date picker |
| `androidx.constraintlayout:constraintlayout` | `2.1.4` | Constraint-based layouts |
| `androidx.activity:activity-ktx` | `1.9.0` | Activity Result & Photo Picker contracts |
| `androidx.lifecycle:lifecycle-runtime-ktx` | `2.7.0` | Lifecycle-aware coroutine scopes |
| `org.jetbrains.kotlinx:kotlinx-coroutines-core` | `1.8.1` | Coroutines for background TFLite inference |
| `org.jetbrains.kotlinx:kotlinx-coroutines-android` | `1.8.1` | Android `Dispatchers` support |
| `androidx.camera:camera-core` | `1.3.3` | CameraX core capture pipeline |
| `androidx.camera:camera-camera2` | `1.3.3` | Camera2 backend implementation |
| `androidx.camera:camera-lifecycle` | `1.3.3` | Lifecycle-bound camera binding |
| `androidx.camera:camera-view` | `1.3.3` | `PreviewView` live viewfinder |
| `androidx.exifinterface:exifinterface` | `1.3.7` | EXIF orientation correction |
| `org.tensorflow:tensorflow-lite` | `2.16.1` | On-device TFLite runtime |
| `org.tensorflow:tensorflow-lite-support` | `0.4.4` | TFLite tensor & buffer utilities |

**Testing Dependencies:**
* `junit:junit:4.13.2`
* `androidx.test.ext:junit:1.1.5`
* `androidx.test.espresso:espresso-core:3.5.1`

---

## Quickstart

### Step 1: Train & Export the TFLite Model (`ml-pipeline/`)

```bash
cd ml-pipeline
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

Place raw class images under `ml-pipeline/data/raw/{good,damp,wet}/`, then run:

```bash
# 1. Stratified split (70% train / 15% val / 15% test)
python src/preprocess.py --raw-dir data/raw --processed-dir data/processed --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 --seed 42

# 2. Train Classical ML baseline (Random Forest & SVM)
python src/train_classical.py --data-dir data/processed --output-dir outputs/classical --model-output models/best_classical_model.joblib

# 3. Train MobileNetV2 transfer learning model
python src/train_mobilenet.py --data-dir data/processed --output-dir outputs/mobilenet --model-output models/bedding_mobilenetv2.keras --phase1-epochs 15 --phase2-epochs 15 --batch-size 32

# 4. Export float16 TFLite model & verify numerical parity
python src/export_tflite.py --keras-model models/bedding_mobilenetv2.keras --output-tflite models/bedding_classifier.tflite --android-assets-dir ../android-app/app/src/main/assets --tolerance 0.05
```

Or synchronize existing model artifacts from the repository root:

```bash
python sync_assets.py
```

### Step 2: Build & Install the Android App (`android-app/`)

Ensure `android-app/local.properties` points to your Android SDK path, then build and install onto a USB-connected Android device (`API 24+` with USB debugging enabled):

**Windows:**
```bat
android-app\build_apk.bat
```

**Linux / macOS / Gradle CLI:**
```bash
cd android-app
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

*(Or open `android-app/` directly in **Android Studio** and click **Run**).*

---

## Android App Features

* **Home Dashboard:** Displays the latest bedding reading with thumbnail preview, condition status, confidence percentage, actionable advice, summary metrics, quick capture actions, and a 7-day trend strip.
* **Live CameraX & Gallery Scan:** Captures or imports bedding photos, auto-rotates via EXIF, and runs inference asynchronously on `Dispatchers.Default`.
* **Scan History:** Persists scans and compressed JPEG thumbnails offline in internal app storage (`context.filesDir/scan_thumbnails/`), with condition filters (`All`, `Good`, `Damp`, `Wet`), date filters (`All`, `Today`, `7d`, `30d`, calendar picker), sort toggle, and record detail/deletion.
* **Analytics:** Trajectory spline chart with timeframe selector (`Past 7 days`, `Past 30 days`, `All time`), condition breakdown bars, moisture risk level, and recent scans.
* **Settings & Care Guide:** Offline model status indicator, local cache usage and clear action, plain-text summary export via Android Share Sheet, photo capture tips, and litter management guidance.

---

## Technical Invariants

1. **Preprocessing Parity:** Images are resized to `224x224` and normalized to `[-1.0, 1.0]` identically in `ml-pipeline/src/train_mobilenet.py` and `android-app/.../BeddingClassifier.kt`.
2. **Offline-First:** Zero network permissions in `AndroidManifest.xml`; all inference and history storage run locally on-device.
3. **No Data Leakage:** Stratified 70/15/15 splitting occurs strictly prior to training augmentation.
4. **Float16 Quantization:** Post-training `float16` quantization with numerical parity checks against the `.keras` model.
