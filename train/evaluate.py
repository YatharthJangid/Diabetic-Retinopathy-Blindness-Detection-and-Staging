"""
Evaluation script: generates all metrics, plots, and comparison tables
needed for a research paper.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve, cohen_kappa_score,
    accuracy_score, precision_recall_fscore_support,
)
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.config import (
    MODEL_DIR, LOG_DIR, NUM_CLASSES, IMAGE_SIZE_FINAL,
    CHECKPOINT_DIR,
)
from train.models import FocalLoss, QuadraticWeightedKappa
from train.ensemble import load_checkpoints, predict_ensemble_simple, _load_preprocess
from train.preprocessing import preprocess_fundus_image

import cv2

# Output directory for all plots and tables
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

CUSTOM_OBJECTS = {"FocalLoss": FocalLoss, "QuadraticWeightedKappa": QuadraticWeightedKappa}


# ============================================================
# PREDICTION GATHERING
# ============================================================

def get_predictions(
    models: dict,
    test_df: pd.DataFrame,
    use_tta: bool = True,
    verbose: bool = True,
) -> tuple:
    """
    Run inference on the test set and collect predictions + ground truth.

    Returns:
        (y_true, y_pred_classes, y_pred_probs, per_model_probs)
    """
    y_true = []
    y_pred_probs = []
    per_model_probs = {name: [] for name in models}

    total = len(test_df)
    for i, (_, row) in enumerate(test_df.iterrows()):
        if verbose and i % 100 == 0:
            print(f"  Evaluating {i}/{total} ...", end="\r")

        img = _load_preprocess(row["image_path"], IMAGE_SIZE_FINAL)
        if img is None:
            continue

        pred_class, confidence, avg_probs = predict_ensemble_simple(
            models, img, use_tta=use_tta
        )
        y_true.append(int(row["label"]))
        y_pred_probs.append(avg_probs)

        # Per-model predictions
        for name, model in models.items():
            x = np.expand_dims(img, 0).astype(np.float32)
            p = model.predict(x, verbose=0)[0]
            per_model_probs[name].append(p)

    y_true = np.array(y_true)
    y_pred_probs = np.array(y_pred_probs)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)

    if verbose:
        print(f"  ✅  Evaluated {len(y_true)} test images")

    return y_true, y_pred_classes, y_pred_probs, per_model_probs


# ============================================================
# METRIC CALCULATIONS
# ============================================================

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_probs: np.ndarray) -> dict:
    """Compute all standard metrics for the paper."""
    # Overall accuracy
    accuracy = accuracy_score(y_true, y_pred)

    # Per-class precision, recall, F1
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(NUM_CLASSES)), zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # Quadratic Weighted Kappa
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")

    # ROC-AUC (one-vs-rest, macro average)
    y_true_oh = np.eye(NUM_CLASSES)[y_true]
    macro_auc = roc_auc_score(y_true_oh, y_probs, multi_class="ovr", average="macro")

    return {
        "accuracy": accuracy,
        "qwk": qwk,
        "macro_auc": macro_auc,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(CLASS_NAMES)
        },
    }


# ============================================================
# PLOTS
# ============================================================

def plot_confusion_matrix(y_true, y_pred, title: str = "Ensemble", save_path: str = None):
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f"Confusion Matrix — {title}", fontsize=14, fontweight="bold")

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[0])
    axes[0].set_title("Counts")
    axes[0].set_ylabel("True Label")
    axes[0].set_xlabel("Predicted Label")

    # Percentages
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Greens",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[1])
    axes[1].set_title("Row Percentages")
    axes[1].set_ylabel("True Label")
    axes[1].set_xlabel("Predicted Label")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    print(f"  Saved: {save_path}")


def plot_roc_curves(y_true, y_probs, title: str = "Ensemble", save_path: str = None):
    y_true_oh = np.eye(NUM_CLASSES)[y_true]
    colors = ["#e74c3c", "#f39c12", "#27ae60", "#3498db", "#9b59b6"]

    plt.figure(figsize=(10, 7))
    for i, (cls_name, color) in enumerate(zip(CLASS_NAMES, colors)):
        fpr, tpr, _ = roc_curve(y_true_oh[:, i], y_probs[:, i])
        auc = roc_auc_score(y_true_oh[:, i], y_probs[:, i])
        plt.plot(fpr, tpr, color=color, lw=2, label=f"{cls_name} (AUC={auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate (Sensitivity)", fontsize=12)
    plt.title(f"ROC Curves — {title}", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    print(f"  Saved: {save_path}")


def plot_training_curves(histories_file: str, save_path: str = None):
    """Plot training history curves for all models."""
    if not os.path.exists(histories_file):
        print(f"  No training history found at {histories_file}")
        return

    with open(histories_file) as f:
        histories = json.load(f)

    n_models = len(histories)
    fig, axes = plt.subplots(n_models, 4, figsize=(20, 5 * n_models))
    if n_models == 1:
        axes = [axes]

    for i, (model_name, history) in enumerate(histories.items()):
        for phase_idx, phase in enumerate(["phase1", "phase2"]):
            if phase not in history:
                continue
            h = history[phase]
            cols = axes[i]
            suffix = f" (P{phase_idx+1})"

            # Accuracy
            if "accuracy" in h:
                cols[0].plot(h["accuracy"], label=f"Train{suffix}")
                if "val_accuracy" in h:
                    cols[0].plot(h["val_accuracy"], label=f"Val{suffix}")
            cols[0].set_title(f"{model_name} — Accuracy")
            cols[0].legend()
            cols[0].grid(alpha=0.3)

            # QWK
            if "qwk" in h:
                cols[1].plot(h["qwk"], label=f"Train{suffix}")
                if "val_qwk" in h:
                    cols[1].plot(h["val_qwk"], label=f"Val{suffix}")
            cols[1].set_title(f"{model_name} — QWK")
            cols[1].legend()
            cols[1].grid(alpha=0.3)

            # Loss
            if "loss" in h:
                cols[2].plot(h["loss"], label=f"Train{suffix}")
                if "val_loss" in h:
                    cols[2].plot(h["val_loss"], label=f"Val{suffix}")
            cols[2].set_title(f"{model_name} — Loss")
            cols[2].legend()
            cols[2].grid(alpha=0.3)

    # Turn off unused subplots
    for i, ax_row in enumerate(axes):
        ax_row[3].axis("off")

    plt.suptitle("Training Curves", fontsize=16, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    print(f"  Saved: {save_path}")


# ============================================================
# COMPARISON TABLE
# ============================================================

PUBLISHED_RESULTS = [
    {"Model": "DenseNet121 (baseline)", "Accuracy": 0.912, "QWK": 0.88, "Dataset": "APTOS"},
    {"Model": "ResNet50 (baseline)",     "Accuracy": 0.908, "QWK": 0.87, "Dataset": "APTOS"},
    {"Model": "Original Ensemble",       "Accuracy": 0.950, "QWK": "-",  "Dataset": "APTOS"},
    {"Model": "EfficientNetB0 (Aguilar 2024)",    "Accuracy": 0.915, "QWK": 0.91, "Dataset": "EyePACS"},
    {"Model": "CNN-Transformer (Li 2024)", "Accuracy": 0.943, "QWK": 0.93, "Dataset": "APTOS+IDRiD"},
]


def print_comparison_table(metrics: dict, save_path: str = None):
    rows = PUBLISHED_RESULTS.copy()
    rows.append({
        "Model": "Ours (Attention Ensemble)",
        "Accuracy": round(metrics["accuracy"], 4),
        "QWK": round(metrics["qwk"], 4),
        "Dataset": "APTOS+EyePACS+Messidor+IDRiD",
    })
    df = pd.DataFrame(rows)
    df.to_csv(save_path or os.path.join(RESULTS_DIR, "comparison_table.csv"), index=False)
    print("\n  📊  Comparison Table:")
    print(df.to_string(index=False))


# ============================================================
# MAIN EVALUATION RUNNER
# ============================================================

def run_evaluation(
    checkpoints_file: str = None,
    test_csv: str = None,
    use_tta: bool = True,
):
    print("\n🔍  Starting model evaluation ...")

    # Load models
    models = load_checkpoints(checkpoints_file)
    if not models:
        print("❌  No models loaded. Run training first.")
        return

    # Load test data
    if test_csv is None:
        test_csv = os.path.join("data", "splits", "test_split.csv")
    if not os.path.exists(test_csv):
        test_csv = os.path.join("data", "test_split.csv")

    test_df = pd.read_csv(test_csv)
    print(f"  Test set: {len(test_df)} images")

    # Get predictions
    y_true, y_pred, y_probs, per_model_preds = get_predictions(
        models, test_df, use_tta=use_tta
    )

    # Compute metrics
    metrics = compute_metrics(y_true, y_pred, y_probs)

    # Print summary
    print("\n" + "=" * 55)
    print("  📈  EVALUATION RESULTS (ENSEMBLE)")
    print("=" * 55)
    print(f"  Overall Accuracy:    {metrics['accuracy']*100:.2f}%")
    print(f"  Quadratic WK:        {metrics['qwk']:.4f}")
    print(f"  Macro ROC-AUC:       {metrics['macro_auc']:.4f}")
    print(f"  Weighted Precision:  {metrics['weighted_precision']:.4f}")
    print(f"  Weighted Recall:     {metrics['weighted_recall']:.4f}")
    print(f"  Weighted F1:         {metrics['weighted_f1']:.4f}")
    print("=" * 55)

    print("\n  Per-Class Breakdown:")
    for cls, vals in metrics["per_class"].items():
        print(f"    {cls:<20}  P={vals['precision']:.3f}  R={vals['recall']:.3f}"
              f"  F1={vals['f1']:.3f}  n={vals['support']}")

    # Per-model accuracy
    print("\n  Per-Model Accuracy (no TTA, for ablation):")
    for name, preds in per_model_preds.items():
        if preds:
            pm_pred = np.argmax(np.array(preds), axis=1)
            pm_acc = accuracy_score(y_true[:len(pm_pred)], pm_pred)
            pm_qwk = cohen_kappa_score(y_true[:len(pm_pred)], pm_pred, weights="quadratic")
            print(f"    {name:<25}  Acc: {pm_acc*100:.2f}%  QWK: {pm_qwk:.4f}")

    # Save metrics JSON
    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics saved: {metrics_path}")

    # Plots
    print("\n  Generating plots ...")
    plot_confusion_matrix(
        y_true, y_pred, title="Attention Ensemble",
        save_path=os.path.join(RESULTS_DIR, "confusion_matrix.png")
    )
    plot_roc_curves(
        y_true, y_probs, title="Attention Ensemble",
        save_path=os.path.join(RESULTS_DIR, "roc_curves.png")
    )
    histories_file = os.path.join(LOG_DIR, "training_histories.json")
    if not os.path.exists(histories_file):
        histories_file = os.path.join(LOG_DIR, "training_histories_preprocessed.json")
    plot_training_curves(
        histories_file,
        save_path=os.path.join(RESULTS_DIR, "training_curves.png")
    )
    print_comparison_table(
        metrics, save_path=os.path.join(RESULTS_DIR, "comparison_table.csv")
    )

    print(f"\n✅  All results saved to: {RESULTS_DIR}/")
    print("    confusion_matrix.png, roc_curves.png, training_curves.png, comparison_table.csv")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate trained DR models")
    parser.add_argument("--checkpoints", default=None, help="Path to checkpoints.json")
    parser.add_argument("--test-csv", default=None, help="Path to test_split.csv")
    parser.add_argument("--no-tta", action="store_true", help="Disable TTA (faster)")
    args = parser.parse_args()

    run_evaluation(
        checkpoints_file=args.checkpoints,
        test_csv=args.test_csv,
        use_tta=not args.no_tta,
    )
