# Poultry Bedding Monitor — Android Application

A responsive, offline-first Android application designed for commercial poultry farmers to inspect and monitor bedding litter moisture conditions in real time using on-device TensorFlow Lite and CameraX.

---

## 1. UI & Visual Architecture

### A. Color Palette
- **Forest Green Dark (Header & Nav Rail):** `#1B4327`
- **Forest Green Active (Selected Item):** `#2D6A3E` (with `#E5D8B8` indicator bar)
- **Nav Inactive Icon & Text:** `#C8D3C2`
- **Header Cream & Chicken Silhouette:** `#F9F2DC`
- **Main Dashboard Canvas (Warm Cream):** `#F9F2DC` with `24dp` top-left sweeping corner radius
- **Card Surface (Warm White):** `#FCFBF7` with `16dp` radius, `3dp` elevation, `#EAE4D3` border
- **Status – Good (Green):** `#2E8540` (Chart band tint: `#DFF2E3`)
- **Status – Damp (Amber/Yellow):** `#F0B429` (Chart band tint: `#FDF3D7`)
- **Status – Wet (Red):** `#C92A2A` (Chart band tint: `#FCE2E2`)
- **Action Buttons:** Take Photo (`#25733A`), Upload from Gallery (`#D17B15`), View Tips (`#C9B18A`)

### B. Responsive Scaling Buckets
- **Compact Phones (`< 360dp` width):** `values-sw320dp/dimens.xml` (`0.88f` scale multiplier, `72dp` sidebar, `12dp` card padding).
- **Standard Phones (`360dp – 411dp` width):** `values/dimens.xml` (`1.0f` scale multiplier, `84dp` sidebar, `16dp` card padding).
- **Large Phones / Tablets (`> 411dp` width):** `values-sw411dp/dimens.xml` (`1.12f` scale multiplier, `96dp` sidebar, `20dp` card padding).

---

## 2. Component Highlights

1. **Top Header Bar (`#1B4327`):**
   - Displays chicken silhouette vector icon and bold `POULTRY BEDDING MONITOR` brand mark.
2. **Left Navigation Rail:**
   - 5 interactive items: `Dashboard`, `Capture / Scan`, `History` (with offline scan list), `Insights` (class distribution breakdown), and `Settings` (model specs).
3. **Card 1 — Summary Gauge (`SummaryGaugeView`):**
   - Semicircular 3-segment gauge (`Good`, `Damp`, `Wet`) with an animated forest green tapered needle pointing smoothly to the latest condition.
   - Dynamic management advice based on `GEMINI.md`.
4. **Card 2 — Latest Scan & Action Center:**
   - **Left:** Square rounded thumbnail of the most recent scan, confidence, and timestamp.
   - **Right:** 3 stacked action buttons (Take Photo, Upload from Gallery, View Tips).
5. **Card 3 — Litter Health Trend (`TrendChartView`):**
   - Custom Canvas line chart with 3 horizontal status bands (`#DFF2E3`, `#FDF3D7`, `#FCE2E2`) and a smooth cubic Bezier curve tracking the past 7 days.
   - Persisted offline across restarts using `ScanHistoryRepository`.

---

## 3. Quickstart & Deployment

### Step 1: Sync Model Assets
Ensure model assets are copied from the ML pipeline:
```bash
# From the repository root
python sync_assets.py
```
*(Mirrors `ml-pipeline/models/bedding_classifier.tflite` and `labels.txt` to `android-app/app/src/main/assets/`)*.

### Step 2: Open in Android Studio
1. Open **Android Studio** (Hedgehog 2023.1.1+).
2. Open directory: `ashie/android-app`.
3. Gradle will automatically sync dependencies.

### Step 3: Build & Run
- Connect an Android device with USB debugging enabled (API 24+).
- Run:
  ```bash
  cd android-app
  ./gradlew assembleDebug
  ./gradlew installDebug
  ```
- Or click **Run ('app')** in Android Studio.
