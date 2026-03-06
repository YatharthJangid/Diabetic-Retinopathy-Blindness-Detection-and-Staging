"""
Advanced preprocessing for Diabetic Retinopathy fundus images.
Implements Ben Graham v2 preprocessing + augmentation pipeline.
"""

import cv2
import numpy as np
import tensorflow as tf


# ============================================================
# CORE PREPROCESSING (Ben Graham v2)
# ============================================================

def crop_to_circle(image: np.ndarray, padding: float = 0.02) -> np.ndarray:
    """
    Detect the circular fundus region and crop tightly to it,
    removing the black background borders.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Threshold: anything above near-black
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image

    # Find largest contour (the fundus disk)
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    # Make the crop square around the center
    cx, cy = x + w // 2, y + h // 2
    radius = int(max(w, h) // 2 * (1 + padding))

    img_h, img_w = image.shape[:2]
    x1 = max(0, cx - radius)
    y1 = max(0, cy - radius)
    x2 = min(img_w, cx + radius)
    y2 = min(img_h, cy + radius)
    return image[y1:y2, x1:x2]


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple = (8, 8)) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to the LAB color space L-channel for local contrast enhancement.
    Particularly effective for revealing microaneurysms and hemorrhages.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_enhanced = clahe.apply(l_channel)
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)


def ben_graham_preprocessing(image: np.ndarray, sigmaX: int = 10) -> np.ndarray:
    """
    Ben Graham v2: illumination normalization via Gaussian blur subtraction.
    Reduces uneven illumination artifacts common in fundus photography.
    Subtracts smooth local average, then adds global mean back.
    """
    blur = cv2.GaussianBlur(image, (0, 0), sigmaX)
    enhanced = cv2.addWeighted(image, 4, blur, -4, 128)
    return enhanced


def enhance_green_channel(image: np.ndarray, strength: float = 0.3) -> np.ndarray:
    """
    Enhance the green channel, which has maximum contrast for DR lesions.
    Blends original with a green-channel emphasized version.
    """
    green = image[:, :, 1:2]  # Keep 3D shape
    green_rgb = np.concatenate([green * 0.5, green, green * 0.5], axis=2).astype(np.uint8)
    return cv2.addWeighted(image, 1 - strength, green_rgb, strength, 0)


def preprocess_fundus_image(
    image: np.ndarray,
    target_size: int = 512,
    apply_crop: bool = True,
    apply_ben_graham: bool = True,
    apply_clahe_flag: bool = True,
    apply_green: bool = False,
    sigmaX: int = 10,
) -> np.ndarray:
    """
    Full preprocessing pipeline for a single fundus image.

    Steps:
      1. Circle crop (remove black borders)
      2. Resize to target_size × target_size
      3. Ben Graham v2 (illumination normalization)
      4. CLAHE (local contrast enhancement)
      5. Normalize to [0, 1] float32

    Args:
        image:        uint8 RGB image [H, W, 3]
        target_size:  output spatial resolution
    Returns:
        float32 array [target_size, target_size, 3] in range [0, 1]
    """
    # Handle potential grayscale or RGBA
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = image[:, :, :3]

    if apply_crop:
        image = crop_to_circle(image)

    image = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_AREA)

    if apply_ben_graham:
        image = ben_graham_preprocessing(image, sigmaX=sigmaX)

    if apply_clahe_flag:
        image = apply_clahe(image)

    if apply_green:
        image = enhance_green_channel(image)

    # Normalize to [0, 1]
    image = image.astype(np.float32) / 255.0
    # Clip to valid range after enhancement
    image = np.clip(image, 0.0, 1.0)
    return image


# ============================================================
# TENSORFLOW PREPROCESSING WRAPPERS
# ============================================================

def load_and_preprocess(image_path: str, target_size: int = 512) -> tf.Tensor:
    """
    TF-friendly wrapper: loads image file and applies full preprocessing.
    Used in tf.data pipeline via tf.py_function.
    """
    img = cv2.imread(image_path)
    if img is None:
        # Return a blank image on failure rather than crashing the pipeline
        return np.zeros((target_size, target_size, 3), dtype=np.float32)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return preprocess_fundus_image(img, target_size=target_size)


def tf_load_and_preprocess(image_path: tf.Tensor, target_size: int = 512) -> tf.Tensor:
    """
    Pure TF-native image loader — no OpenCV, no tf.py_function, no GIL.
    Runs entirely as TF graph ops so the data pipeline can fully parallelize
    and the GPU is not starved by Python threads.

    Steps:
      1. Read & decode JPEG/PNG
      2. Resize to target_size
      3. Normalize to [0, 1]
      4. Mild green-channel boost (replaces Ben Graham CLAHE in hot path)
      5. ImageNet mean subtraction (backbone expects this)
    """
    # 1. Read file bytes and decode
    raw = tf.io.read_file(image_path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.cast(img, tf.float32)  # uint8 → float32

    # 2. Resize
    img = tf.image.resize(img, [target_size, target_size])

    # 3. Normalize to [0, 1]
    img = img / 255.0

    # 4. Mild green-channel boost: DR lesions are most visible in green channel
    #    Blend toward green emphasis (replaces heavy CLAHE in training pipeline)
    r, g, b = img[..., 0:1], img[..., 1:2], img[..., 2:3]
    img = tf.concat([r, g * 1.1, b], axis=-1)
    img = tf.clip_by_value(img, 0.0, 1.0)

    # 5. ImageNet normalization (mean subtraction + std division)
    mean = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
    std  = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)
    img = (img - mean) / std

    img.set_shape([target_size, target_size, 3])
    return img


# ============================================================
# AUGMENTATION (training only)
# ============================================================

def random_augment(image: tf.Tensor, seed: int = None) -> tf.Tensor:
    """
    Apply random augmentations for training data.
    All operations are TF-native for GPU execution.
    """
    # Random horizontal and vertical flip
    image = tf.image.random_flip_left_right(image, seed=seed)
    image = tf.image.random_flip_up_down(image, seed=seed)

    # Random rotation (using crop+resize trick for 90-deg multiples, plus small continuous)
    image = _random_rotate_tf(image, max_angle=0.52)  # ~30 degrees in radians

    # Color jitter
    image = tf.image.random_brightness(image, max_delta=0.2, seed=seed)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2, seed=seed)
    image = tf.image.random_saturation(image, lower=0.8, upper=1.2, seed=seed)
    image = tf.image.random_hue(image, max_delta=0.05, seed=seed)
    image = tf.clip_by_value(image, 0.0, 1.0)

    # Random zoom (crop and resize)
    image = _random_zoom_tf(image, zoom_range=(0.85, 1.15))

    # Coarse dropout (grid masking)
    image = _grid_mask_tf(image, drop_prob=0.1)

    return image


def _random_rotate_tf(image: tf.Tensor, max_angle: float = 0.52) -> tf.Tensor:
    """
    Apply random rotation. Uses tfa if available (TF <= 2.13),
    or tf.keras.layers.RandomRotation for TF 2.15+,
    otherwise falls back to random 90-degree multiples.
    """
    try:
        # TF 2.15+ built-in
        angle_deg = max_angle * 180.0 / 3.14159
        factor = angle_deg / 360.0
        rotator = tf.keras.layers.RandomRotation(factor=factor, fill_mode="reflect")
        return rotator(tf.expand_dims(image, 0))[0]
    except Exception:
        try:
            import tensorflow_addons as tfa
            angle = tf.random.uniform([], -max_angle, max_angle)
            return tfa.image.rotate(image, angle, interpolation="BILINEAR")
        except ImportError:
            # Fallback: random 90-degree multiples only
            k = tf.random.uniform([], 0, 4, dtype=tf.int32)
            return tf.image.rot90(image, k)


def _random_zoom_tf(image: tf.Tensor, zoom_range: tuple = (0.85, 1.15)) -> tf.Tensor:
    """Apply random zoom by cropping then resizing back."""
    size = tf.shape(image)[0]
    scale = tf.random.uniform([], zoom_range[0], zoom_range[1])
    new_size = tf.cast(tf.cast(size, tf.float32) * scale, tf.int32)
    # Ensure new_size is valid, casting size to float before multiplication
    new_size = tf.clip_by_value(new_size, size // 2, tf.cast(tf.cast(size, tf.float32) * 1.5, tf.int32))

    if scale < 1.0:
        # Zoom in: crop center
        offset = (size - new_size) // 2
        image = image[offset:offset + new_size, offset:offset + new_size, :]
    else:
        # Zoom out: pad with zeros
        pad = (new_size - size) // 2
        image = tf.pad(image, [[pad, pad], [pad, pad], [0, 0]])

    image = tf.image.resize(image, [size, size])
    return image


def _grid_mask_tf(image: tf.Tensor, drop_prob: float = 0.1, num_cells: int = 8) -> tf.Tensor:
    """Randomly zero out cells in a grid pattern (simplified coarse dropout)."""
    size = tf.shape(image)[0]
    cell_size = size // num_cells
    mask = tf.ones([size, size, 1], dtype=tf.float32)

    # Only apply with 50% probability
    apply = tf.random.uniform([]) > 0.5
    if not apply:
        return image

    # Drop random grid cells
    drops = tf.cast(tf.random.uniform([num_cells * num_cells]) > (1 - drop_prob), tf.float32)
    drops = tf.reshape(drops, [num_cells, num_cells])

    # Build mask
    mask_rows = []
    for i in range(num_cells):
        mask_cols = []
        for j in range(num_cells):
            cell_val = 1.0 - drops[i, j]
            cell = tf.ones([cell_size, cell_size, 1]) * cell_val
            mask_cols.append(cell)
        mask_rows.append(tf.concat(mask_cols, axis=1))
    mask = tf.concat(mask_rows, axis=0)
    mask = tf.image.resize_with_crop_or_pad(mask, size, size)
    return image * mask


# ============================================================
# MIXUP & CUTMIX (applied at batch level in train.py)
# ============================================================

def mixup_batch(images: tf.Tensor, labels: tf.Tensor, alpha: float = 0.2):
    """
    Mixup augmentation: creates convex combinations of image pairs.
    Helps the model learn smoother decision boundaries.
    """
    batch_size = tf.shape(images)[0]
    lam = tf.cast(
        tf.random.gamma([batch_size], alpha=alpha, beta=1.0) / (
            tf.random.gamma([batch_size], alpha=alpha, beta=1.0) +
            tf.random.gamma([batch_size], alpha=alpha, beta=1.0)
        ),
        tf.float32
    )
    lam = tf.reshape(lam, [-1, 1, 1, 1])
    lam_labels = tf.reshape(tf.squeeze(lam), [-1, 1])

    # Shuffle indices
    indices = tf.random.shuffle(tf.range(batch_size))
    images2 = tf.gather(images, indices)
    labels2 = tf.gather(labels, indices)

    mixed_images = lam * images + (1 - lam) * images2
    mixed_labels = lam_labels * labels + (1 - lam_labels) * labels2
    return mixed_images, mixed_labels


def cutmix_batch(images: tf.Tensor, labels: tf.Tensor, alpha: float = 1.0):
    """
    CutMix augmentation: paste a random patch from one image onto another.
    Particularly effective for fine-grained visual recognition.
    """
    batch_size = tf.shape(images)[0]
    h = tf.shape(images)[1]
    w = tf.shape(images)[2]

    # Sample lambda
    lam = tf.random.uniform([])
    cut_ratio = tf.sqrt(1.0 - lam)
    cut_h = tf.cast(tf.cast(h, tf.float32) * cut_ratio, tf.int32)
    cut_w = tf.cast(tf.cast(w, tf.float32) * cut_ratio, tf.int32)

    # Random center point
    cx = tf.random.uniform([], 0, w, dtype=tf.int32)
    cy = tf.random.uniform([], 0, h, dtype=tf.int32)

    x1 = tf.clip_by_value(cx - cut_w // 2, 0, w)
    y1 = tf.clip_by_value(cy - cut_h // 2, 0, h)
    x2 = tf.clip_by_value(cx + cut_w // 2, 0, w)
    y2 = tf.clip_by_value(cy + cut_h // 2, 0, h)

    # Create mask
    mask = tf.ones([h, w, 1], dtype=tf.float32)
    box = tf.zeros([y2 - y1, x2 - x1, 1], dtype=tf.float32)
    top = tf.ones([y1, w, 1], dtype=tf.float32)
    mid_left = tf.ones([y2 - y1, x1, 1], dtype=tf.float32)
    mid_right = tf.ones([y2 - y1, w - x2, 1], dtype=tf.float32)
    bottom = tf.ones([h - y2, w, 1], dtype=tf.float32)
    mid = tf.concat([mid_left, box, mid_right], axis=1)
    mask = tf.concat([top, mid, bottom], axis=0)

    # Shuffle for pairs
    indices = tf.random.shuffle(tf.range(batch_size))
    images2 = tf.gather(images, indices)
    labels2 = tf.gather(labels, indices)

    # Actual lambda based on mask ratio
    actual_lam = tf.reduce_sum(mask) / tf.cast(h * w, tf.float32)
    mixed = images * mask + images2 * (1 - mask)
    mixed_labels = actual_lam * labels + (1 - actual_lam) * labels2
    return mixed, mixed_labels
