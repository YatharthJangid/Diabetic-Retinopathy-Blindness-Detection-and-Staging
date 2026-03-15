"""
Attention-weighted ensemble inference with Test-Time Augmentation (TTA).
Combines individual model predictions using learned attention weights.
"""

import os
import sys
import json
import numpy as np
import tensorflow as tf
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.config import (
    MODEL_DIR, CHECKPOINT_DIR, NUM_CLASSES,
    IMAGE_SIZE_FINAL, TTA_STEPS, RANDOM_SEED,
)
from train.models import FocalLoss, QuadraticWeightedKappa, build_model
from train.preprocessing import tf_load_and_preprocess

# ============================================================
# ATTENTION-WEIGHTED ENSEMBLE LAYER
# ============================================================

class AttentionEnsemble(tf.keras.Model):
    """
    Learnable attention-weighted ensemble.
    Instead of simple averaging, each model's output gets a learned weight
    that can be per-class (the model may be better at detecting Stage 4, etc.)

    Architecture:
      [N_models, N_classes] predictions → Dense(64, relu) → Dense(N_classes, softmax)
    """
    def __init__(self, n_models: int, n_classes: int, **kwargs):
        super().__init__(**kwargs)
        self.n_models = n_models
        self.n_classes = n_classes

        # Small MLP to learn how to fuse model predictions
        self.flatten = tf.keras.layers.Flatten()
        self.dense1 = tf.keras.layers.Dense(128, activation="relu")
        self.bn1 = tf.keras.layers.BatchNormalization()
        self.dropout = tf.keras.layers.Dropout(0.3)
        self.dense2 = tf.keras.layers.Dense(64, activation="relu")
        self.out = tf.keras.layers.Dense(n_classes, activation="softmax")

    def call(self, inputs, training=False):
        # inputs: [B, n_models, n_classes] stacked predictions
        x = self.flatten(inputs)
        x = self.dense1(x)
        x = self.bn1(x, training=training)
        x = self.dropout(x, training=training)
        x = self.dense2(x)
        return self.out(x)


# ============================================================
# MODEL LOADER
# ============================================================

CUSTOM_OBJECTS = {
    "FocalLoss": FocalLoss,
    "QuadraticWeightedKappa": QuadraticWeightedKappa,
}


def load_checkpoints(checkpoints_file: str = None) -> dict:
    """Load model checkpoints from the JSON file saved during training."""
    if checkpoints_file is None:
        checkpoints_file = os.path.join(MODEL_DIR, "checkpoints.json")

    if not os.path.exists(checkpoints_file):
        raise FileNotFoundError(
            f"No checkpoints file found at {checkpoints_file}\n"
            "Run: python train/train.py  first"
        )

    with open(checkpoints_file) as f:
        paths = json.load(f)

    models = {}
    for name, path in paths.items():
        if os.path.exists(path):
            print(f"  Loading {name} from {path} ...")
            if path.endswith(".weights.h5"):
                model = build_model(name, image_size=IMAGE_SIZE_FINAL, trainable_backbone=True)
                model.load_weights(path)
                models[name] = model
            else:
                models[name] = tf.keras.models.load_model(path, custom_objects=CUSTOM_OBJECTS)
        else:
            print(f"  ⚠️  Checkpoint not found: {path}")

    print(f"✅  Loaded {len(models)} models")
    return models


# ============================================================
# TEST-TIME AUGMENTATION (TTA)
# ============================================================

def _augment_image(image: np.ndarray) -> list:
    """
    Generate TTA_STEPS augmented versions of an image.
    These are simple deterministic augmentations (flips, rotations).
    """
    augmented = [image]  # original
    augmented.append(np.fliplr(image))           # horizontal flip
    augmented.append(np.flipud(image))           # vertical flip
    augmented.append(np.rot90(image, 1))          # 90°
    augmented.append(np.rot90(image, 2))          # 180°
    augmented.append(np.rot90(image, 3))          # 270°
    augmented.append(np.fliplr(np.rot90(image, 1)))  # 90° + flip
    augmented.append(np.flipud(np.rot90(image, 1)))  # 90° + vertical
    return augmented[:TTA_STEPS]


def predict_with_tta(model: tf.keras.Model, image: np.ndarray) -> np.ndarray:
    """
    Run inference on TTA_STEPS augmentations and average results.
    Returns class probabilities averaged over all augmentations.
    """
    augmented = _augment_image(image)
    preds = []
    for aug_img in augmented:
        x = np.expand_dims(aug_img, axis=0).astype(np.float32)
        pred = model.predict(x, verbose=0)
        preds.append(pred[0])
    return np.mean(preds, axis=0)


# ============================================================
# ENSEMBLE PREDICTION
# ============================================================

def predict_ensemble_simple(
    models: dict,
    image: np.ndarray,
    use_tta: bool = True,
) -> tuple:
    """
    Simple average ensemble prediction (fallback before attention ensemble is trained).

    Returns:
        (predicted_class, confidence, all_probs)
    """
    all_preds = []
    for name, model in models.items():
        if use_tta:
            pred = predict_with_tta(model, image)
        else:
            x = np.expand_dims(image, axis=0).astype(np.float32)
            pred = model.predict(x, verbose=0)[0]
        all_preds.append(pred)

    avg_pred = np.mean(all_preds, axis=0)
    predicted_class = int(np.argmax(avg_pred))
    confidence = float(avg_pred[predicted_class])
    return predicted_class, confidence, avg_pred


def train_attention_ensemble(
    models: dict,
    val_df,
    output_path: str = None,
    epochs: int = 30,
    batch_size: int = 64,
) -> AttentionEnsemble:
    """
    Train the attention ensemble layer on validation set predictions.
    This learns which models to trust for which classes.
    """
    if output_path is None:
        output_path = os.path.join(MODEL_DIR, "attention_ensemble.keras")

    print("\n🔧  Training attention ensemble on validation predictions ...")
    print("    Collecting predictions from all models ...")

    # Gather predictions from all models on the validation set
    all_model_preds = {name: [] for name in models}
    true_labels = []

    for idx, row in val_df.iterrows():
        img = _load_preprocess(row["image_path"], IMAGE_SIZE_FINAL)
        if img is None:
            continue
        for name, model in models.items():
            x = np.expand_dims(img, 0).astype(np.float32)
            pred = model.predict(x, verbose=0)[0]
            all_model_preds[name].append(pred)
        true_labels.append(int(row["label"]))

    # Stack: [N_samples, n_models, n_classes]
    model_names = list(models.keys())
    stacked = np.stack(
        [np.array(all_model_preds[n]) for n in model_names],
        axis=1
    )
    y_true_oh = tf.keras.utils.to_categorical(true_labels, num_classes=NUM_CLASSES)

    print(f"    Val predictions shape: {stacked.shape}")

    # Build & train attention ensemble
    ensemble = AttentionEnsemble(n_models=len(models), n_classes=NUM_CLASSES)
    ensemble.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            QuadraticWeightedKappa(name="qwk"),
        ],
    )

    ensemble.fit(
        stacked, y_true_oh,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_qwk", mode="max", patience=8, restore_best_weights=True
            )
        ],
        verbose=1,
    )

    ensemble.save(output_path)
    print(f"✅  Attention ensemble saved to {output_path}")
    return ensemble


def _load_preprocess(image_path: str, size: int) -> np.ndarray:
    """Load and preprocess a single image using training-time TF path."""
    try:
        img = tf_load_and_preprocess(tf.constant(image_path), target_size=size)
        return img.numpy()
    except Exception:
        return None


# ============================================================
# SAVE FINAL ENSEMBLE MODEL FOR APP.PY
# ============================================================

class EnsembleWrapper(tf.keras.Model):
    """
    Wraps multiple models into a single callable object
    that returns averaged softmax predictions.
    Compatible with tf.keras.models.save() via get_model_config.
    """
    def __init__(self, sub_models: list, image_size: int = IMAGE_SIZE_FINAL, **kwargs):
        super().__init__(**kwargs)
        self.sub_models = sub_models
        self.img_size = image_size

    def call(self, inputs, training=False):
        preds = [m(inputs, training=False) for m in self.sub_models]
        return tf.reduce_mean(tf.stack(preds, axis=0), axis=0)


def build_and_save_inference_model(checkpoints_file: str = None):
    """
    Load individual model checkpoints and save a unified inference model
    at model/ensemble_best.keras for use in app.py.
    """
    models = load_checkpoints(checkpoints_file)
    sub_models = list(models.values())

    if not sub_models:
        print("❌  No models loaded.")
        return

    save_path = os.path.join(MODEL_DIR, "ensemble_best.keras")
    wrapper = EnsembleWrapper(sub_models)

    # Trace the model to make it saveable
    dummy = tf.zeros([1, IMAGE_SIZE_FINAL, IMAGE_SIZE_FINAL, 3])
    _ = wrapper(dummy)

    try:
        wrapper.save(save_path)
        print(f"✅  Ensemble inference model saved to {save_path}")
    except Exception:
        # Some TF versions need SavedModel format for multi-model wrappers
        tf.saved_model.save(wrapper, save_path.replace(".keras", "_savedmodel"))
        print(f"✅  Saved as SavedModel format (for compatibility)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build/train ensemble model")
    parser.add_argument("--train-attention", action="store_true",
                        help="Train attention ensemble on validation set")
    parser.add_argument("--save-inference", action="store_true",
                        help="Save averaged ensemble model for app.py")
    parser.add_argument("--checkpoints", default=None,
                        help="Path to checkpoints.json")
    args = parser.parse_args()

    if args.save_inference:
        build_and_save_inference_model(args.checkpoints)
    elif args.train_attention:
        from train.dataset import build_unified_dataset
        models = load_checkpoints(args.checkpoints)
        _, val_df, _, _ = build_unified_dataset(verbose=False)
        train_attention_ensemble(models, val_df)
    else:
        print("Usage: python train/ensemble.py --save-inference  OR  --train-attention")
        print("Run after training: python train/train.py")
