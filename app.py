import os
import json
import numpy as np
import cv2
import tensorflow as tf
from flask import Flask, render_template, request
from PIL import Image

# ──────────────────────────────────────────────────────────────
# SETUP
# ──────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="static")

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

CLASS_LABELS = {
    0: "No DR",
    1: "Mild Non-Proliferative DR",
    2: "Moderate Non-Proliferative DR",
    3: "Severe Non-Proliferative DR",
    4: "Proliferative DR",
}

CLASS_SEVERITY = {
    0: "Healthy",
    1: "Early Stage",
    2: "Moderate Risk",
    3: "High Risk",
    4: "Critical — Immediate Attention Required",
}

# ──────────────────────────────────────────────────────────────
# MODEL LOADING
# Pick best available model (ensemble → single best → legacy)
# ──────────────────────────────────────────────────────────────

def _load_best_model():
    """
    Attempt to load in priority order:
     1. Trained ensemble (model/ensemble_best.keras)
     2. Best single model from checkpoints
     3. Legacy dr.h5 (original model, as fallback)
    """
    candidates = [
        os.path.join("model", "ensemble_best.keras"),
        os.path.join("model", "ensemble_best_savedmodel"),
    ]
    # Try individual model checkpoints
    ckpt_file = os.path.join("model", "checkpoints.json")
    if os.path.exists(ckpt_file):
        with open(ckpt_file) as f:
            ckpts = json.load(f)
        # Pick first available checkpoint
        for path in ckpts.values():
            if os.path.exists(path):
                candidates.append(path)

    # Legacy fallback
    candidates.append(os.path.join("model", "dr.h5"))

    custom_objects = None
    try:
        from train.models import FocalLoss, QuadraticWeightedKappa
        custom_objects = {
            "FocalLoss": FocalLoss,
            "QuadraticWeightedKappa": QuadraticWeightedKappa,
        }
    except ImportError:
        pass

    for path in candidates:
        if os.path.exists(path):
            try:
                model = tf.keras.models.load_model(path, custom_objects=custom_objects)
                print(f"✅  Loaded model: {path}")
                # Detect input size from model
                input_shape = model.input_shape
                if isinstance(input_shape, list):
                    img_size = input_shape[0][1]
                else:
                    img_size = input_shape[1]
                return model, img_size
            except Exception as e:
                print(f"⚠️  Could not load {path}: {e}")
                continue

    raise RuntimeError("No model found! Train a model first with: python train/train.py")


MODEL, MODEL_IMG_SIZE = _load_best_model()
USE_NEW_PREPROCESSING = MODEL_IMG_SIZE >= 380  # new pipeline uses 380+ px


# ──────────────────────────────────────────────────────────────
# PREPROCESSING
# ──────────────────────────────────────────────────────────────

def preprocess_image(file_path: str) -> np.ndarray:
    """
    Apply the appropriate preprocessing pipeline based on model type.
    New models (≥380px) use Ben Graham v2 + CLAHE.
    Legacy model (224px) uses simple resize + normalize.
    """
    img = cv2.imread(file_path)
    if img is None:
        raise ValueError(f"Cannot read image: {file_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if USE_NEW_PREPROCESSING:
        try:
            from train.preprocessing import preprocess_fundus_image
            processed = preprocess_fundus_image(img, target_size=MODEL_IMG_SIZE)
        except ImportError:
            # Fallback if train module not available
            processed = _simple_preprocess(img)
    else:
        processed = _simple_preprocess(img)

    return processed


def _simple_preprocess(img: np.ndarray) -> np.ndarray:
    """Legacy preprocessing for older model."""
    img = cv2.resize(img, (MODEL_IMG_SIZE, MODEL_IMG_SIZE))
    return img.astype(np.float32) / 255.0


# ──────────────────────────────────────────────────────────────
# INFERENCE
# ──────────────────────────────────────────────────────────────

LEGACY_THRESHOLD = 0.37757874193797547

def classify_image(file_path: str) -> tuple:
    """
    Classify a fundus image.
    Returns (stage: int, class_name: str, confidence: float, all_probs: list)
    """
    processed = preprocess_image(file_path)
    x = np.expand_dims(processed, axis=0).astype(np.float32)
    predictions = MODEL.predict(x, verbose=0)

    if USE_NEW_PREPROCESSING:
        # New model: softmax output → argmax
        probs = predictions[0]
        stage = int(np.argmax(probs))
        confidence = float(probs[stage])
        all_probs = [float(p) for p in probs]
    else:
        # Legacy model: threshold-based ordinal
        thresholded = (predictions > LEGACY_THRESHOLD).astype(int)
        stage = int(thresholded.sum(axis=1)[0] - 1)
        stage = max(0, min(4, stage))
        confidence = float(np.max(predictions[0]))
        all_probs = [float(p) for p in predictions[0]]

    return stage, CLASS_LABELS[stage], confidence, all_probs


def classify_video(file_path: str) -> tuple:
    """
    Classify a retinal video by averaging per-frame predictions.
    Returns (avg_stage: int, class_name: str, confidence: float)
    """
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {file_path}")

    frame_preds = []
    frame_count = 0
    sample_every = 5  # Process every 5th frame for speed

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if frame_count % sample_every != 0:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if USE_NEW_PREPROCESSING:
            from train.preprocessing import preprocess_fundus_image
            processed = preprocess_fundus_image(frame_rgb, target_size=MODEL_IMG_SIZE)
        else:
            processed = cv2.resize(frame_rgb, (MODEL_IMG_SIZE, MODEL_IMG_SIZE)).astype(np.float32) / 255.0

        x = np.expand_dims(processed, 0).astype(np.float32)
        pred = MODEL.predict(x, verbose=0)[0]
        frame_preds.append(pred)

    cap.release()

    if not frame_preds:
        return 0, CLASS_LABELS[0], 0.0

    avg_probs = np.mean(frame_preds, axis=0)
    stage = int(np.argmax(avg_probs))
    confidence = float(avg_probs[stage])
    return stage, CLASS_LABELS[stage], confidence


# ──────────────────────────────────────────────────────────────
# FLASK ROUTES
# ──────────────────────────────────────────────────────────────

ALLOWED_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
ALLOWED_VIDEOS = {".mp4", ".avi", ".mov", ".mkv"}

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("result.html", error="No file part in request.")

        file = request.files["file"]
        if file.filename == "":
            return render_template("result.html", error="No file selected.")

        file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(file_path)

        ext = os.path.splitext(file.filename)[1].lower()

        try:
            if ext in ALLOWED_IMAGES:
                stage, predicted_class, confidence, all_probs = classify_image(file_path)
                severity = CLASS_SEVERITY[stage]
                return render_template(
                    "result.html",
                    stage=stage,
                    predicted_class=predicted_class,
                    severity=severity,
                    confidence=round(confidence * 100, 1),
                    all_probs={CLASS_LABELS[i]: round(p * 100, 1) for i, p in enumerate(all_probs)},
                    error=None,
                )
            elif ext in ALLOWED_VIDEOS:
                stage, predicted_class, confidence = classify_video(file_path)
                severity = CLASS_SEVERITY[stage]
                return render_template(
                    "result.html",
                    stage=stage,
                    predicted_class=predicted_class,
                    severity=severity,
                    confidence=round(confidence * 100, 1),
                    all_probs=None,
                    error=None,
                )
            else:
                return render_template(
                    "result.html",
                    error=f"Unsupported file format: {ext}. Use JPEG, PNG, MP4, AVI, or MOV."
                )
        except Exception as e:
            return render_template("result.html", error=f"Prediction error: {str(e)}")

    return render_template("index.html", error=None)


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)