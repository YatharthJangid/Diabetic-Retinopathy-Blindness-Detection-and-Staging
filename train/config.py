"""
Centralized configuration for the DR training pipeline.
All hyperparameters, paths, and settings in one place.
"""

import os

# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.expanduser("~/dr_data")          # WSL native FS — 10-15x faster than /mnt/c/
MODEL_DIR = os.path.join(BASE_DIR, "model")          # Keep models in project (Windows accessible)

# Use WSL native FS for checkpoints/logs (avoids slow NTFS writes during training)
LOG_DIR = os.path.expanduser("~/dr_logs")
CHECKPOINT_DIR = os.path.expanduser("~/dr_checkpoints")


# Dataset sub-directories
APTOS_DIR = os.path.join(DATA_DIR, "aptos2019")
EYEPACS_DIR = os.path.join(DATA_DIR, "eyepacs")
MESSIDOR_DIR = os.path.join(DATA_DIR, "messidor2")
IDRID_DIR = os.path.join(DATA_DIR, "idrid")
DDR_DIR = os.path.join(DATA_DIR, "ddr")  # DDR: 12,522 images, 0-4 grading, ~3GB

# Make sure output directories exist
for d in [MODEL_DIR, LOG_DIR, CHECKPOINT_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# IMAGE SETTINGS
# ============================================================
IMAGE_SIZE_INITIAL = 380       # Phase 1 training size
IMAGE_SIZE_FINAL = 512         # Phase 2 fine-tuning size (higher resolution)
NUM_CHANNELS = 3

# ============================================================
# TRAINING SETTINGS
# ============================================================
NUM_CLASSES = 5                # DR stages 0-4
BATCH_SIZE_PHASE1 = 16         # Phase 1 (frozen backbone) - Reduced from 32 to save RAM
BATCH_SIZE_PHASE2 = 4         # Phase 2 (full fine-tune) - Reduced from 16 to save RAM, keep at 8 for starting 3 models and 4 for densenet

# 2-Phase training epochs
PHASE1_EPOCHS = 15             # Train head only (backbone frozen)
PHASE2_EPOCHS = 30             # Full fine-tune (much smaller LR)
EARLY_STOPPING_PATIENCE = 12   # Stop if QWK doesn't improve

# Learning rates
PHASE1_LR = 1e-3               # Head-only phase
PHASE2_LR = 5e-5               # Full fine-tune phase

# Regularization
WEIGHT_DECAY = 1e-4
DROPOUT_1 = 0.4
DROPOUT_2 = 0.3
LABEL_SMOOTHING = 0.1

# Focal loss gamma (focus on hard examples)
FOCAL_GAMMA = 2.0

# ============================================================
# AUGMENTATION
# ============================================================
ROTATION_LIMIT = 30
ZOOM_RANGE = (0.85, 1.15)
BRIGHTNESS_LIMIT = 0.2
CONTRAST_LIMIT = 0.2
MIXUP_ALPHA = 0.2
CUTMIX_ALPHA = 1.0
TTA_STEPS = 8                  # Test-time augmentation iterations

# ============================================================
# DATASET SPLITS
# ============================================================
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
RANDOM_SEED = 42

# ============================================================
# MODEL NAMES (for checkpointing)
# ============================================================
MODEL_NAMES = [
    "efficientnetb4",
    "convnext_small",
    "efficientnetv2s",
    "densenet169",
]

ENSEMBLE_MODEL_PATH = os.path.join(MODEL_DIR, "ensemble_best.keras")
FINAL_SINGLE_MODEL_PATH = os.path.join(MODEL_DIR, "best_single.keras")

# ============================================================
# CLASS WEIGHTS (for imbalanced dataset)
# Will be overridden dynamically from actual dataset statistics
# These are approximate ratios to start with
# ============================================================
INITIAL_CLASS_WEIGHTS = {
    0: 1.0,    # No DR       (~50%)
    1: 3.0,    # Mild        (~10%)
    2: 2.5,    # Moderate    (~20%)
    3: 5.0,    # Severe      (~5%)
    4: 4.0,    # Proliferative (~15%)
}

# ============================================================
# THRESHOLDS (for ordinal classification)
# Will be optimized on validation set during training
# ============================================================
ORDINAL_THRESHOLD = 0.5        # Default; overridden by threshold search

# ============================================================
# HARDWARE
# ============================================================
MIXED_PRECISION = True         # Enable FP16 for RTX 4060 (massive speedup)
NUM_WORKERS = 8               # Data loading threads (increase if GPU still spikes every few seconds)
PREFETCH_BUFFER = 6            # tf.data prefetch (keep small but ≥ 2 to smooth GPU bursting)
