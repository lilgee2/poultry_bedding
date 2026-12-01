#!/usr/bin/env python3
"""
Asset Synchronization Utility
Copies trained TFLite model and labels from ml-pipeline/models/ to android-app assets/.
"""

import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
ML_MODELS_DIR = ROOT_DIR / "ml-pipeline" / "models"
ANDROID_ASSETS_DIR = ROOT_DIR / "android-app" / "app" / "src" / "main" / "assets"

FILES_TO_SYNC = [
    "bedding_classifier.tflite",
    "labels.txt",
]

def sync_assets() -> bool:
    print(f"=== Poultry Bedding Classifier: Synchronizing Assets ===")
    print(f"Source:      {ML_MODELS_DIR}")
    print(f"Destination: {ANDROID_ASSETS_DIR}\n")

    ANDROID_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    all_found = True
    for filename in FILES_TO_SYNC:
        src = ML_MODELS_DIR / filename
        dst = ANDROID_ASSETS_DIR / filename

        if src.is_file():
            shutil.copy2(src, dst)
            size_kb = dst.stat().st_size / 1024
            print(f" [OK] Synced {filename:<26} -> {dst} ({size_kb:.1f} KB)")
        else:
            print(f" [MISSING] {filename:<23} not found at {src}")
            all_found = False

    if all_found:
        print("\nAll model assets successfully synchronized to Android app!")
        return True
    else:
        print("\nWarning: Some files are missing. Have you executed `python ml-pipeline/src/export_tflite.py`?")
        return False

if __name__ == "__main__":
    success = sync_assets()
    sys.exit(0 if success else 1)

