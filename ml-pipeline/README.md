# Poultry Bedding Condition Classifier — ML Pipeline

This module implements the end-to-end Machine Learning pipeline for poultry bedding condition assessment (`good`, `damp`, `wet`). It features dual modeling tracks (Classical ML Baseline vs. MobileNetV2 Deep Learning Transfer Learning) and exports an optimized float16 TensorFlow Lite model for on-device Android deployment.

---

## 1. Environment Setup

```bash
# Navigate to the ml-pipeline directory
cd ml-pipeline

# (Recommended) Create and activate a virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
# source .venv/bin/activate

# Install pinned dependencies
pip install -r requirements.txt
```

---

## 2. Target Classes & Advice Mapping

| Class Index | Target Class | Farmer Advisory Action |
|:---:|:---:|:---|
| `0` | `good` | "Condition is good. Maintain current ventilation and monitoring." |
| `1` | `damp` | "Bedding is damp. Turn the litter, check drinkers for leaks, and top up with dry material." |
| `2` | `wet` | "Bedding is wet/caked. Remove wet patches and replace bedding immediately to prevent footpad dermatitis." |

---

## 3. Dataset Preprocessing & Stratified Splitting

Organize raw images into class subdirectories under `data/raw/`:
```text
data/raw/
├── good/
├── damp/
└── wet/
```

Run stratified partitioning (70% Train, 15% Validation, 15% Test) with strict data leakage prevention:
```bash
python src/preprocess.py --raw-dir data/raw --processed-dir data/processed --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 --seed 42
```
*Outputs partitioned datasets into `data/processed/` and logs an audit trail in `data/processed/split_manifest.json`.*

---

## 4. Track 1: Classical ML Baseline Training

Extracts RGB & HSV color histograms and Haralick/GLCM texture features (`contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`). Trains and benchmarks Random Forest vs. SVM (RBF kernel):
```bash
python src/train_classical.py --data-dir data/processed --output-dir outputs/classical --model-output models/best_classical_model.joblib
```
*Outputs:*
- `outputs/classical/confusion_matrix_random_forest.png`
- `outputs/classical/confusion_matrix_svm_rbf.png`
- `outputs/classical/classical_metrics.json`
- `models/best_classical_model.joblib`

---

## 5. Track 2: MobileNetV2 Transfer Learning Training

Trains MobileNetV2 using two-phase transfer learning:
- **Phase 1:** Frozen ImageNet backbone, training the custom classifier head.
- **Phase 2:** Unfreezes the top 30 backbone layers for fine-tuning (`lr=1e-5`).

```bash
python src/train_mobilenet.py --data-dir data/processed --output-dir outputs/mobilenet --model-output models/bedding_mobilenetv2.keras --phase1-epochs 15 --phase2-epochs 15 --batch-size 32
```
*Outputs:*
- `outputs/mobilenet/training_curves.png` (Accuracy & Loss curves across both phases)
- `outputs/mobilenet/confusion_matrix.png`
- `outputs/mobilenet/mobilenet_metrics.json`
- `models/bedding_mobilenetv2.keras`

---

## 6. Export to TFLite (Float16) & Parity Verification

Converts the trained `.keras` model into a post-training `float16` quantized `.tflite` model, generates `labels.txt`, mirrors artifacts to Android `assets/`, and runs a numerical parity verification check:
```bash
python src/export_tflite.py --keras-model models/bedding_mobilenetv2.keras --output-tflite models/bedding_classifier.tflite --android-assets-dir ../android-app/app/src/main/assets --tolerance 0.05
```

---

## 7. Strict Technical Invariants

1. **Preprocessing Parity:**
   - Image resolution: strictly `224x224`.
   - Pixel normalization: `[-1.0, 1.0]` via `(pixel / 127.5) - 1.0`.
   - Android Kotlin mirror: `(pixelValue - 127.5f) / 127.5f`.
2. **No Data Leakage:**
   - Augmentation is exclusively applied to the training set.
   - Zero partition overlap enforced: `train ∩ val == ∅`, `train ∩ test == ∅`, `val ∩ test == ∅`.
3. **Offline-First Android Deployment:**
   - TFLite model and labels reside locally in `android-app/app/src/main/assets/`.
   - Zero internet permissions or external API dependencies.
