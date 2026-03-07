"""
Full 2-phase training pipeline for DR grading models.
Phase 1: Train head only (backbone frozen)
Phase 2: Full fine-tuning with lower LR and higher resolution
"""

import os
import sys
import argparse
import time
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.saving import register_keras_serializable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.config import (
    CHECKPOINT_DIR, LOG_DIR, MODEL_DIR,
    IMAGE_SIZE_INITIAL, IMAGE_SIZE_FINAL,
    BATCH_SIZE_PHASE1, BATCH_SIZE_PHASE2,
    PHASE1_EPOCHS, PHASE2_EPOCHS,
    PHASE1_LR, PHASE2_LR,
    WEIGHT_DECAY, MIXED_PRECISION,
    MODEL_NAMES, EARLY_STOPPING_PATIENCE,
    RANDOM_SEED,
    MIXUP_ALPHA,
)
from train.dataset import build_unified_dataset, df_to_tf_dataset, save_dataset_splits
from train.models import build_model, FocalLoss, QuadraticWeightedKappa
from train.preprocessing import mixup_batch, cutmix_batch


# ============================================================
# HARDWARE SETUP
# ============================================================

def configure_hardware():
    """Configure GPU with mixed precision and memory growth."""
    # Force TF to see only GPU 0 (avoids multi-device confusion on WSL)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅  GPU detected: {len(gpus)} device(s)")
        for g in gpus:
            details = tf.config.experimental.get_device_details(g)
            print(f"     Name: {details.get('device_name', 'Unknown')}")
            print(f"     Compute capability: {details.get('compute_capability', 'unknown')}")
    else:
        print("⚠️  No GPU detected. Training will be SLOW on CPU.")
        print("     TF GPU devices: ", tf.config.list_physical_devices())
        print("     Check CUDA_VISIBLE_DEVICES env var and CUDA/cuDNN install.")

    if MIXED_PRECISION:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("✅  Mixed precision FP16 enabled (RTX 4060 tensor cores active)")

    # Log device placement so we can verify ops go to GPU
    # tf.debugging.set_log_device_placement(True)  # Uncomment for verbose debugging
    print(f"     TF version: {tf.__version__}")
    print(f"     Built with CUDA: {tf.test.is_built_with_cuda()}")
    print(f"     GPU available: {tf.test.is_gpu_available()}")


# ============================================================
# LEARNING RATE SCHEDULE
# ============================================================

@register_keras_serializable()
class WarmupCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
    """
    Cosine annealing with linear warmup.
    Warmup helps stabilize early training; cosine decay prevents overfitting.
    """
    def __init__(self, initial_lr: float, total_steps: int, warmup_steps: int = 500):
        super().__init__()
        self.initial_lr = initial_lr
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warmup = tf.cast(self.warmup_steps, tf.float32)
        total = tf.cast(self.total_steps, tf.float32)

        # Linear warmup
        warmup_lr = self.initial_lr * step / warmup

        # Cosine decay
        progress = (step - warmup) / (total - warmup)
        cosine_lr = self.initial_lr * 0.5 * (1.0 + tf.cos(np.pi * progress))

        return tf.where(step < warmup, warmup_lr, cosine_lr)

    def get_config(self):
        return {
            "initial_lr": self.initial_lr,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
        }


# ============================================================
# CALLBACKS
# ============================================================

def get_callbacks(model_name: str, phase: int, monitor: str = "val_qwk"):
    ckpt_path = os.path.join(
        CHECKPOINT_DIR,
        f"{model_name}_phase{phase}_best.weights.h5"
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=ckpt_path,
            monitor=monitor,
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            mode="max",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            filename=os.path.join(LOG_DIR, f"{model_name}_phase{phase}.csv"),
            separator=",",
            append=False,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=os.path.join(LOG_DIR, f"{model_name}_phase{phase}"),
            histogram_freq=0,
            update_freq="epoch",
        ),
    ]
    return callbacks, ckpt_path



# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_single_model(
    model_name: str,
    train_df,
    val_df,
    class_weights: dict,
    dry_run: bool = False,
):
    """
    Train a single model through Phase 1 and Phase 2.
    Returns the path to the best checkpoint.
    """
    print(f"\n{'='*60}")
    print(f"  Training: {model_name.upper()}")
    print(f"{'='*60}")

    epochs_p1 = 1 if dry_run else PHASE1_EPOCHS
    epochs_p2 = 1 if dry_run else PHASE2_EPOCHS
    n_train = min(len(train_df), 100) if dry_run else len(train_df)
    n_val = min(len(val_df), 50) if dry_run else len(val_df)

    train_subset = train_df.head(n_train) if dry_run else train_df
    val_subset = val_df.head(n_val) if dry_run else val_df

    # ─────────────── PHASE 1: Head-only training ───────────────
    print(f"\n  Phase 1 — Backbone FROZEN, training head only ({epochs_p1} epochs)")

    model = build_model(model_name, image_size=IMAGE_SIZE_INITIAL, trainable_backbone=False)
    n_params_head = sum(
        np.prod(v.shape) for v in model.trainable_variables
    )
    print(f"  Trainable params (head): {n_params_head:,}")

    # Build datasets for Phase 1
    train_ds_p1 = df_to_tf_dataset(
        train_subset, image_size=IMAGE_SIZE_INITIAL,
        batch_size=BATCH_SIZE_PHASE1, augment=True, shuffle=True,
    )
    val_ds_p1 = df_to_tf_dataset(
        val_subset, image_size=IMAGE_SIZE_INITIAL,
        batch_size=BATCH_SIZE_PHASE1, augment=False, shuffle=False,
    )
    for imgs, labels in val_ds_p1.take(1):
        print("val_ds_p1 dtype:", imgs.dtype)
        print("val_ds_p1 shape:", imgs.shape)
        print("val_ds_p1 min:", tf.reduce_min(imgs).numpy())
        print("val_ds_p1 max:", tf.reduce_max(imgs).numpy())
        print("val imgs finite:", tf.reduce_all(tf.math.is_finite(imgs)).numpy())
        print("val labels finite:", tf.reduce_all(tf.math.is_finite(labels)).numpy())
        print("val labels[0]:", labels[0].numpy())
    for imgs, labels in train_ds_p1.take(1):
        print("TRAIN min/max:", tf.reduce_min(imgs).numpy(), tf.reduce_max(imgs).numpy())
        print("TRAIN finite:", tf.reduce_all(tf.math.is_finite(imgs)).numpy())

    for imgs, labels in val_ds_p1.take(1):
        print("VAL min/max:", tf.reduce_min(imgs).numpy(), tf.reduce_max(imgs).numpy())
        print("VAL finite:", tf.reduce_all(tf.math.is_finite(imgs)).numpy())




    steps_per_epoch = max(1, len(train_subset) // BATCH_SIZE_PHASE1)
    total_steps_p1 = epochs_p1 * steps_per_epoch

    lr_schedule_p1 = WarmupCosineDecay(
        initial_lr=PHASE1_LR,
        total_steps=total_steps_p1,
        warmup_steps=min(200, total_steps_p1 // 5),
    )

    optimizer_p1 = tf.keras.optimizers.AdamW(
        learning_rate=lr_schedule_p1,
        weight_decay=WEIGHT_DECAY,
    )
    # Cast output to float32 for mixed precision stability
    if MIXED_PRECISION:
        optimizer_p1 = tf.keras.mixed_precision.LossScaleOptimizer(optimizer_p1)

    model.compile(
        optimizer=optimizer_p1,
        loss=tf.keras.losses.CategoricalCrossentropy(
            from_logits=False,
            label_smoothing=0.0
        ), metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            QuadraticWeightedKappa(num_classes=5, name="qwk"),
        ],
    )

    callbacks_p1, ckpt_p1 = get_callbacks(model_name, phase=1)
    history_p1 = model.fit(
        train_ds_p1,
        validation_data=val_ds_p1,
        epochs=epochs_p1,
        callbacks=callbacks_p1,
        class_weight=class_weights,
        verbose=1,
    )

    print(f"  Best Phase 1 checkpoint: {ckpt_p1}")

        # ─────────────── PHASE 2: Full fine-tuning ───────────────
    print(f"\n  Phase 2 — Backbone UNFROZEN, full fine-tuning ({epochs_p2} epochs)")
    print(f"  Resolution: {IMAGE_SIZE_INITIAL}px → {IMAGE_SIZE_FINAL}px")

    best_p1_model = build_model(
        model_name,
        image_size=IMAGE_SIZE_FINAL,
        trainable_backbone=True,
    )

    best_p1_model.load_weights(ckpt_p1)

    # Optional stability tweak
    for layer in best_p1_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    n_params_full = sum(np.prod(v.shape) for v in best_p1_model.trainable_variables)
    print(f"  Trainable params (full): {n_params_full:,}")

    train_ds_p2 = df_to_tf_dataset(
        train_subset,
        image_size=IMAGE_SIZE_FINAL,
        batch_size=BATCH_SIZE_PHASE2,
        augment=True,
        shuffle=True,
    )
    val_ds_p2 = df_to_tf_dataset(
        val_subset,
        image_size=IMAGE_SIZE_FINAL,
        batch_size=BATCH_SIZE_PHASE2,
        augment=False,
        shuffle=False,
    )

    steps_per_epoch_p2 = max(1, len(train_subset) // BATCH_SIZE_PHASE2)

    optimizer_p2 = tf.keras.optimizers.AdamW(
        learning_rate=float(PHASE2_LR),
        weight_decay=WEIGHT_DECAY,
    )
    if MIXED_PRECISION:
        optimizer_p2 = tf.keras.mixed_precision.LossScaleOptimizer(optimizer_p2)

    best_p1_model.compile(
        optimizer=optimizer_p2,
        loss=tf.keras.losses.CategoricalCrossentropy(
            from_logits=False,
            label_smoothing=0.0
        ), metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            QuadraticWeightedKappa(num_classes=5, name="qwk"),
        ],
    )

    callbacks_p2, ckpt_p2 = get_callbacks(model_name, phase=2)
    history_p2 = best_p1_model.fit(
        train_ds_p2,
        validation_data=val_ds_p2,
        epochs=epochs_p2,
        callbacks=callbacks_p2,
        class_weight=class_weights,
        verbose=1,
    )


    print(f"  Best Phase 2 checkpoint: {ckpt_p2}")
    return ckpt_p2, history_p1, history_p2


# ============================================================
# MAIN TRAINING ORCHESTRATOR
# ============================================================

def train_all_models(
    model_names: list = None,
    dry_run: bool = False,
    use_aptos: bool = True,
    use_eyepacs: bool = True,
    use_messidor: bool = True,
    use_idrid: bool = True,
    use_ddr: bool = True,
    eyepacs_max_per_class: int = 10000,
):
    """
    Full training pipeline: loads data, trains all models, saves checkpoints.
    """
    configure_hardware()
    tf.random.set_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    if model_names is None:
        model_names = MODEL_NAMES

    print("\n🚀  Starting multi-model DR training pipeline")
    print(f"    Models: {model_names}")
    print(f"    Dry run: {dry_run}")

    # Load datasets
    print("\n📁  Loading datasets ...")
    train_df, val_df, test_df, class_weights = build_unified_dataset(
        use_aptos=use_aptos,
        use_eyepacs=use_eyepacs,
        use_messidor=use_messidor,
        use_idrid=use_idrid,
        use_ddr=use_ddr,
        eyepacs_max_per_class=eyepacs_max_per_class,
        verbose=True,
    )

    # Save splits for reproducibility and evaluation
    save_dataset_splits(train_df, val_df, test_df, "data/splits")

    # Save test set for evaluation
    test_df.to_csv(os.path.join("data", "test_split.csv"), index=False)

    # Train each model
    checkpoints = {}
    histories = {}

    for name in model_names:
        t0 = time.time()
        try:
            ckpt, h1, h2 = train_single_model(
                model_name=name,
                train_df=train_df,
                val_df=val_df,
                class_weights=class_weights,
                dry_run=dry_run,
            )
            checkpoints[name] = ckpt
            histories[name] = {
                "phase1": {k: [float(v) for v in vs] for k, vs in h1.history.items()},
                "phase2": {k: [float(v) for v in vs] for k, vs in h2.history.items()},
            }
            elapsed = (time.time() - t0) / 60
            print(f"\n  ✅  {name} trained in {elapsed:.1f} min → {ckpt}")
        except Exception as e:
            print(f"\n  ❌  {name} failed: {e}")
            import traceback
            traceback.print_exc()

    # Save checkpoint paths for ensemble
    checkpoints_file = os.path.join(MODEL_DIR, "checkpoints.json")
    with open(checkpoints_file, "w") as f:
        json.dump(checkpoints, f, indent=2)
    print(f"\n✅  All model checkpoints saved to {checkpoints_file}")

    # Save training histories
    histories_file = os.path.join(LOG_DIR, "training_histories.json")
    with open(histories_file, "w") as f:
        json.dump(histories, f, indent=2)

    print("\n🎉  Training complete!")
    print(f"    Checkpoints: {checkpoints_file}")
    print(f"    Next step:   python train/ensemble.py")
    print(f"    Evaluate:    python train/evaluate.py")
    return checkpoints


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DR detection models")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Models to train (default: all)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Quick test run (1 epoch, small data)")
    parser.add_argument("--no-aptos", action="store_true")
    parser.add_argument("--no-eyepacs", action="store_true")
    parser.add_argument("--no-messidor", action="store_true")
    parser.add_argument("--no-idrid", action="store_true")
    parser.add_argument("--no-ddr", action="store_true")
    parser.add_argument("--eyepacs-cap", type=int, default=10000,
                        help="Max images per class from EyePACS (default: 10000)")
    args = parser.parse_args()

    train_all_models(
        model_names=args.models,
        dry_run=args.dry_run,
        use_aptos=not args.no_aptos,
        use_eyepacs=not args.no_eyepacs,
        use_messidor=not args.no_messidor,
        use_idrid=not args.no_idrid,
        use_ddr=not args.no_ddr,
        eyepacs_max_per_class=args.eyepacs_cap,
    )
