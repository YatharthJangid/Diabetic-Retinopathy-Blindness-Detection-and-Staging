"""
Modern CNN model architectures for DR grading.
Implements EfficientNetB4, ConvNeXt-Small, EfficientNetV2-S, DenseNet169
with custom attention heads.
"""

import os
import sys
import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.config import NUM_CLASSES, DROPOUT_1, DROPOUT_2, WEIGHT_DECAY


# ============================================================
# CUSTOM LAYERS
# ============================================================

class SEBlock(layers.Layer):
    """
    Squeeze-and-Excitation block.
    Recalibrates channel-wise feature responses adaptively.
    Adds minimal parameters but consistently improves accuracy.
    """
    def __init__(self, channels: int, reduction: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.squeeze = layers.GlobalAveragePooling2D()
        self.fc1 = layers.Dense(channels // reduction, activation="relu")
        self.fc2 = layers.Dense(channels, activation="sigmoid")
        self.reshape = layers.Reshape((1, 1, channels))
        self.multiply = layers.Multiply()

    def call(self, x):
        scale = self.squeeze(x)
        scale = self.fc1(scale)
        scale = self.fc2(scale)
        scale = self.reshape(scale)
        return self.multiply([x, scale])


class AttentionPooling(layers.Layer):
    """
    Spatial attention pooling.
    Learns which spatial locations are most informative for DR grading
    (e.g., fovea and optic disc regions).
    """
    def __init__(self, units: int = 128, **kwargs):
        super().__init__(**kwargs)
        self.W = layers.Dense(units, activation="tanh")
        self.V = layers.Dense(1)
        self.flatten = layers.Flatten()
        self.softmax = layers.Softmax(axis=1)

    def call(self, x):
        # x shape: [B, H, W, C]
        B, H, W, C = tf.shape(x)[0], x.shape[1], x.shape[2], x.shape[3]
        x_flat = tf.reshape(x, [-1, H * W, C])  # [B, H*W, C]

        # Attention weights over spatial positions
        attn = self.W(x_flat)    # [B, H*W, units]
        attn = self.V(attn)      # [B, H*W, 1]
        attn = tf.squeeze(attn, -1)  # [B, H*W]
        attn = self.softmax(attn)    # [B, H*W]
        attn = tf.expand_dims(attn, -1)  # [B, H*W, 1]

        # Weighted sum over spatial positions
        out = tf.reduce_sum(x_flat * attn, axis=1)  # [B, C]
        return out


# ============================================================
# MODEL BUILDER
# ============================================================

def _build_head(backbone_output, dropout1, dropout2, l2_reg):
    x = AttentionPooling(units=128, name="attn_pool")(backbone_output)  # replaces GAP
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dropout(dropout1, name="drop1")(x)

    x = layers.Dense(
        512,
        activation="relu",
        kernel_regularizer=regularizers.l2(l2_reg),
        name="dense1",
    )(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Dropout(dropout2, name="drop2")(x)
    x = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=regularizers.l2(l2_reg),
        name="dense2",
    )(x)
    x = layers.Dropout(dropout2 * 0.5, name="drop3")(x)
    output = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        dtype="float32",
        name="predictions"
    )(x)

    return output


def build_efficientnetb4(image_size: int = 380, trainable_backbone: bool = False) -> Model:
    inputs = layers.Input(shape=(image_size, image_size, 3), name="input")
    x = layers.Rescaling(255.0)(inputs)
    backbone = tf.keras.applications.EfficientNetB4(
        include_top=False,
        weights="imagenet",
        input_tensor=x,
    )
    backbone.trainable = trainable_backbone
    output = _build_head(backbone.output, DROPOUT_1, DROPOUT_2, WEIGHT_DECAY)
    return Model(inputs=inputs, outputs=output, name="EfficientNetB4_DR")

def build_convnext_small(image_size: int = 380, trainable_backbone: bool = False) -> Model:
    """
    ConvNeXt-Small: modern pure-CNN, available in TF 2.11+.
    Falls back to EfficientNetB3 on older TF versions (2.10-).
    """
    inputs = layers.Input(shape=(image_size, image_size, 3), name="input")

    # Try ConvNeXt first (TF 2.11+)
    try:
        x = layers.Rescaling(255.0)(inputs)  # ConvNeXt expects [0, 255]
        backbone = tf.keras.applications.ConvNeXtSmall(
            include_top=False,
            weights="imagenet",
            input_tensor=x,
        )
        backbone.trainable = trainable_backbone
        output = _build_head(backbone.output, DROPOUT_1, DROPOUT_2, WEIGHT_DECAY)
        return Model(inputs=inputs, outputs=output, name="ConvNeXtSmall_DR")
    except AttributeError:
        print("  ⚠️  ConvNeXtSmall not available in this TF version, using EfficientNetB3")
        x = layers.Rescaling(255.0)(inputs)
        backbone = tf.keras.applications.EfficientNetB3(
            include_top=False,
            weights="imagenet",
            input_tensor=x,
        )
        backbone.trainable = trainable_backbone
        output = _build_head(backbone.output, DROPOUT_1, DROPOUT_2, WEIGHT_DECAY)
        return Model(inputs=inputs, outputs=output, name="EfficientNetB3_DR")



def build_densenet169(image_size: int = 380, trainable_backbone: bool = False) -> Model:
    inputs = layers.Input(shape=(image_size, image_size, 3), name="input")
    x = layers.Rescaling(255.0)(inputs)                                          # [0,1] → [0,255]
    x = layers.Lambda(tf.keras.applications.densenet.preprocess_input)(x)        # [0,255] → normalized
    backbone = tf.keras.applications.DenseNet169(
        include_top=False,
        weights="imagenet",
        input_tensor=x,
    )
    backbone.trainable = trainable_backbone
    output = _build_head(backbone.output, DROPOUT_1, DROPOUT_2, WEIGHT_DECAY)
    return Model(inputs=inputs, outputs=output, name="DenseNet169_DR")



def build_efficientnetv2s(image_size: int = 380, trainable_backbone: bool = False) -> Model:
    inputs = layers.Input(shape=(image_size, image_size, 3), name="input")
    x = layers.Rescaling(255.0)(inputs)
    backbone = tf.keras.applications.EfficientNetV2S(
        include_top=False,
        weights="imagenet",
        input_tensor=x,
        include_preprocessing=True,
    )
    backbone.trainable = trainable_backbone
    output = _build_head(backbone.output, DROPOUT_1, DROPOUT_2, WEIGHT_DECAY)
    return Model(inputs=inputs, outputs=output, name="EfficientNetV2S_DR")


class AttentionPooling(layers.Layer):
    def __init__(self, units: int = 128, **kwargs):
        super().__init__(**kwargs)
        self.W = layers.Dense(units, activation="tanh")
        self.V = layers.Dense(1)
        self.softmax = layers.Softmax(axis=1)

    def build(self, input_shape):
        super().build(input_shape)

    def call(self, x):
        h = tf.shape(x)[1]
        w = tf.shape(x)[2]
        c = x.shape[-1]
        x_flat = tf.reshape(x, [-1, h * w, c])
        attn = self.W(x_flat)
        attn = self.V(attn)
        attn = tf.squeeze(attn, -1)
        attn = self.softmax(attn)
        attn = tf.expand_dims(attn, -1)
        out = tf.reduce_sum(x_flat * attn, axis=1)
        return out


# ============================================================
# MODEL REGISTRY
# ============================================================

MODEL_BUILDERS = {
    "efficientnetb4": build_efficientnetb4,
    "convnext_small": build_convnext_small,
    "efficientnetv2s": build_efficientnetv2s,
    "densenet169": build_densenet169,
}


def build_model(name: str, image_size: int = 380, trainable_backbone: bool = False) -> Model:
    """Factory function to build a model by name."""
    if name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model: '{name}'. Choose from {list(MODEL_BUILDERS.keys())}")
    model = MODEL_BUILDERS[name](image_size=image_size, trainable_backbone=trainable_backbone)
    return model


# ============================================================
# FOCAL LOSS
# ============================================================

class FocalLoss(tf.keras.losses.Loss):
    """
    Focal Loss: down-weights easy examples, focuses training on hard ones.
    Critical for the highly imbalanced DR dataset.
    gamma=2.0 is the standard value from the original paper.
    alpha handles class weights inside the loss.
    """
    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def call(self, y_true, y_pred):
        # Apply label smoothing
        n_classes = tf.cast(tf.shape(y_true)[-1], tf.float32)
        y_true = y_true * (1 - self.label_smoothing) + (self.label_smoothing / n_classes)

        # Clip predictions for numerical stability
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        # Cross-entropy
        ce = -y_true * tf.math.log(y_pred)

        # Focal weight
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1, keepdims=True)
        focal_weight = tf.pow(1.0 - p_t, self.gamma)

        loss = focal_weight * ce
        return tf.reduce_mean(tf.reduce_sum(loss, axis=-1))

    def get_config(self):
        return {"gamma": self.gamma, "label_smoothing": self.label_smoothing}

class OrdinalDistanceLoss(tf.keras.losses.Loss):
    """
    Cross-entropy weighted by ordinal distance between true grade
    and the predicted expected grade.
    Works with one-hot labels and softmax outputs.
    """
    def __init__(self, num_classes: int = 5, alpha: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.alpha = alpha
        self.class_range = tf.cast(tf.range(num_classes), tf.float32)

    def call(self, y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        ce = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)

        true_idx = tf.reduce_sum(
            y_true * tf.reshape(self.class_range, [1, -1]),
            axis=-1
        )
        pred_expectation = tf.reduce_sum(
            y_pred * tf.reshape(self.class_range, [1, -1]),
            axis=-1
        )

        distance = tf.abs(true_idx - pred_expectation) / tf.cast(self.num_classes - 1, tf.float32)
        loss = ce * (1.0 + self.alpha * distance)
        return tf.reduce_mean(loss)

    def get_config(self):
        return {
            "num_classes": self.num_classes,
            "alpha": self.alpha,
        }


# ============================================================
# QUADRATIC WEIGHTED KAPPA (QWK) METRIC
# ============================================================

class QuadraticWeightedKappa(tf.keras.metrics.Metric):
    """
    Quadratic Weighted Kappa — the standard DR competition metric.
    A score of 0.92+ is research-publication quality.
    """
    def __init__(self, num_classes: int = 5, name: str = "qwk", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.conf_matrix = self.add_weight(
            name="conf_matrix",
            shape=(num_classes, num_classes),
            initializer="zeros",
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(tf.argmax(y_true, axis=-1), tf.int32)
        y_pred = tf.cast(tf.argmax(y_pred, axis=-1), tf.int32)

        conf = tf.math.confusion_matrix(y_true, y_pred, num_classes=self.num_classes)
        self.conf_matrix.assign_add(tf.cast(conf, tf.float32))

    def result(self):
        n = self.num_classes
        conf = self.conf_matrix

        # Weight matrix
        weights = tf.zeros((n, n))
        for i in range(n):
            for j in range(n):
                weights = tf.tensor_scatter_nd_update(
                    weights, [[i, j]], [float((i - j) ** 2) / (n - 1) ** 2]
                )

        # Expected matrix
        hist_true = tf.reduce_sum(conf, axis=1)
        hist_pred = tf.reduce_sum(conf, axis=0)
        expected = tf.linalg.matmul(
            tf.expand_dims(hist_true, 1),
            tf.expand_dims(hist_pred, 0)
        )
        expected = expected / tf.reduce_sum(expected)

        conf_norm = conf / (tf.reduce_sum(conf) + 1e-9)
        num = tf.reduce_sum(weights * conf_norm)
        den = tf.reduce_sum(weights * expected)
        return 1 - num / (den + 1e-9)

    def reset_state(self):
        self.conf_matrix.assign(tf.zeros((self.num_classes, self.num_classes)))


if __name__ == "__main__":
    # Quick model summary check
    m = build_efficientnetb4(image_size=380, trainable_backbone=False)
    m.summary(line_length=80)
    print(f"\nTrainable params (head only): {m.count_params():,}")
