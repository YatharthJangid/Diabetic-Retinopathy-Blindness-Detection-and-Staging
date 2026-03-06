"""Quick verification that all modules are present and importable."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

files = [
    "train/__init__.py",
    "train/config.py",
    "train/download_data.py",
    "train/preprocessing.py",
    "train/dataset.py",
    "train/models.py",
    "train/train.py",
    "train/ensemble.py",
    "train/evaluate.py",
    "app.py",
    "requirements.txt",
]

print("=== File existence check ===")
all_ok = True
for f in files:
    exists = os.path.exists(f)
    status = "OK     " if exists else "MISSING"
    print(f"  {status}  {f}")
    if not exists:
        all_ok = False

print()
print("=== Import checks ===")

from train.config import MODEL_NAMES, IMAGE_SIZE_INITIAL, IMAGE_SIZE_FINAL
print(f"  config.py:         OK  (models={MODEL_NAMES})")
print(f"                         resolutions {IMAGE_SIZE_INITIAL}->{IMAGE_SIZE_FINAL}px")

import cv2
import numpy as np
print(f"  opencv:            OK  v{cv2.__version__}")
print(f"  numpy:             OK  v{np.__version__}")

import tensorflow as tf
print(f"  tensorflow:        OK  v{tf.__version__}")

gpus = tf.config.list_physical_devices("GPU")
print(f"  GPUs available:    {len(gpus)}")
for g in gpus:
    d = tf.config.experimental.get_device_details(g)
    print(f"      -> {d.get('device_name', g.name)}")

from train.models import (
    build_efficientnetb4, build_convnext_small,
    build_efficientnetv2s, build_densenet169,
    FocalLoss, QuadraticWeightedKappa,
)
print("  models.py:         OK  (4 architectures + FocalLoss + QWK)")

from train.preprocessing import preprocess_fundus_image, mixup_batch, cutmix_batch
print("  preprocessing.py:  OK  (Ben Graham v2, CLAHE, mixup, cutmix)")

from train.dataset import build_unified_dataset, df_to_tf_dataset
print("  dataset.py:        OK")

from train.train import WarmupCosineDecay, get_callbacks, train_all_models
print("  train.py:          OK")

from train.ensemble import AttentionEnsemble, predict_ensemble_simple, load_checkpoints
print("  ensemble.py:       OK")

from train.evaluate import compute_metrics, plot_confusion_matrix
print("  evaluate.py:       OK")

print()
if all_ok:
    print("✅  ALL CHECKS PASSED — Training framework is ready!")
else:
    print("❌  Some files are missing — check the list above.")

print()
print("NEXT STEPS:")
print("  1. Install deps:   pip install -r requirements.txt")
print("  2. Download data:  python train/download_data.py --datasets aptos idrid messidor")
print("     EyePACS (batch): python train/download_data.py --datasets eyepacs --eyepacs-parts 1-10")
print("  3. Train:          python train/train.py")
print("  4. Evaluate:       python train/evaluate.py")
print("  5. Run app:        python app.py")
