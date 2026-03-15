import os
import sys
import json
import time
import argparse
import traceback
import inspect
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.train import configure_hardware, train_single_model
from train.config import MODEL_NAMES, MODEL_DIR, LOG_DIR, RANDOM_SEED, NUM_CLASSES

def load_split_csvs(split_dir: str):
    train_csv = os.path.join(split_dir, "train_split.csv")
    val_csv = os.path.join(split_dir, "val_split.csv")
    test_csv = os.path.join(split_dir, "test_split.csv")

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)

    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        if "image_path" not in df.columns or "label" not in df.columns:
            raise ValueError(f"{name} CSV must contain image_path and label columns")
        df["label"] = df["label"].astype(int)
        df = df[df["image_path"].apply(os.path.exists)].reset_index(drop=True)
        if name == "train":
            train_df = df
        elif name == "val":
            val_df = df
        else:
            test_df = df

    return train_df, val_df, test_df

def compute_class_weights_from_train(train_df):
    cw = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=train_df["label"].values,
    )
    return {i: float(cw[i]) for i in range(NUM_CLASSES)}

def main():
    parser = argparse.ArgumentParser(description="Train from preprocessed split CSVs")
    parser.add_argument(
        "--split-dir",
        default="data/preprocessed_splits",
        help="Directory containing train_split.csv, val_split.csv, test_split.csv",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Models to train (default: config MODEL_NAMES)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Quick test run",
    )
    args = parser.parse_args()

    configure_hardware()
    np.random.seed(RANDOM_SEED)

    model_names = args.models if args.models is not None else MODEL_NAMES

    train_df, val_df, test_df = load_split_csvs(args.split_dir)
    class_weights = compute_class_weights_from_train(train_df)

    print("\nLoaded preprocessed splits")
    print(f"Train: {len(train_df):,}")
    print(f"Val:   {len(val_df):,}")
    print(f"Test:  {len(test_df):,}")
    print(f"Class weights: {class_weights}")

    checkpoints = {}
    histories = {}
    supports_use_preprocessed = "use_preprocessed" in inspect.signature(train_single_model).parameters

    for name in model_names:
        t0 = time.time()
        try:
            train_kwargs = dict(
                model_name=name,
                train_df=train_df,
                val_df=val_df,
                class_weights=class_weights,
                dry_run=args.dry_run,
            )
            if supports_use_preprocessed:
                train_kwargs["use_preprocessed"] = True

            ckpt, h1, h2 = train_single_model(**train_kwargs)
            checkpoints[name] = ckpt
            histories[name] = {
                "phase1": {k: [float(v) for v in vs] for k, vs in h1.history.items()},
                "phase2": {k: [float(v) for v in vs] for k, vs in h2.history.items()},
            }
            elapsed = (time.time() - t0) / 60.0
            print(f"\n{name} done in {elapsed:.1f} min")
        except Exception as e:
            print(f"\n{name} failed: {e}")
            traceback.print_exc()

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    with open(os.path.join(MODEL_DIR, "checkpoints_preprocessed.json"), "w") as f:
        json.dump(checkpoints, f, indent=2)

    with open(os.path.join(LOG_DIR, "training_histories_preprocessed.json"), "w") as f:
        json.dump(histories, f, indent=2)

    print("\nDone.")

if __name__ == "__main__":
    main()
