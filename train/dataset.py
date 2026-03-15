"""
Multi-dataset loader for DR grading.
Supports: APTOS 2019, EyePACS, Messidor-2, IDRiD.

All datasets are normalized to a unified CSV format and merged
into a single stratified train/val/test split.
"""

import os
import sys
import glob
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.config import (
    APTOS_DIR, EYEPACS_DIR, MESSIDOR_DIR, IDRID_DIR, DDR_DIR,
    IMAGE_SIZE_FINAL, BATCH_SIZE_PHASE1, BATCH_SIZE_PHASE2,
    TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT, RANDOM_SEED, NUM_CLASSES,
    PREFETCH_BUFFER,
)
from train.preprocessing import (
    tf_load_and_preprocess,
    tf_load_preprocessed_zero_one,
    tf_load_preprocessed_raw255,
    random_augment,
)


# ============================================================
# DATASET-SPECIFIC LOADERS
# Each returns a DataFrame with columns: [image_path, label]
# ============================================================

def load_aptos(data_dir: str = APTOS_DIR) -> pd.DataFrame:
    """Load APTOS 2019 dataset."""
    csv_path = os.path.join(data_dir, "train.csv")
    images_dir = os.path.join(data_dir, "train_images")

    if not os.path.exists(csv_path):
        print(f"⚠️  APTOS CSV not found: {csv_path}")
        return pd.DataFrame(columns=["image_path", "label"])

    df = pd.read_csv(csv_path)
    df["image_path"] = df["id_code"].apply(
        lambda x: os.path.join(images_dir, x + ".png")
    )
    df = df.rename(columns={"diagnosis": "label"})
    df = df[["image_path", "label"]]
    df = df[df["image_path"].apply(os.path.exists)]
    print(f"✅  APTOS 2019:  {len(df):,} images loaded")
    return df


def load_eyepacs(data_dir: str = EYEPACS_DIR, max_per_class: dict = None) -> pd.DataFrame:
    """
    Load EyePACS-512 dataset (ImageFolder format).
    Expects: EYEPACS_512_final/train/0/, /1/, /2/, /3/, /4/
    """
    if max_per_class is None:
        max_per_class = {0: 2000, 1: 1500, 2: 1500, 3: 1500, 4: 1500}

    # Layout 1: ImageFolder (EyePACS-512) — subdirs named 0,1,2,3,4
    for root_candidate in [
        os.path.join(data_dir, "EYEPACS_512_final", "train"),
        os.path.join(data_dir, "EYEPACS_512_final"),
    ]:
        if not os.path.isdir(root_candidate):
            continue
        subdirs = [d for d in os.listdir(root_candidate)
                   if os.path.isdir(os.path.join(root_candidate, d)) and d.isdigit()]
        if not subdirs:
            continue
        rows = []
        for class_dir in sorted(subdirs):
            label = int(class_dir)
            class_path = os.path.join(root_candidate, class_dir)
            for fname in os.listdir(class_path):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    rows.append({"image_path": os.path.join(class_path, fname), "label": label})
        df = pd.DataFrame(rows, columns=["image_path", "label"])
        
        # Robust per-class capping (avoids pandas groupby.apply quirks)
        if not df.empty:
            sampled_dfs = []
            for lbl, group in df.groupby("label"):
                cap = max_per_class.get(lbl, len(group))
                sampled_dfs.append(group.sample(n=min(len(group), cap), random_state=RANDOM_SEED))
            df = pd.concat(sampled_dfs, ignore_index=True)

        dist = df["label"].value_counts().sort_index().to_dict()
        print(f"\u2705  EyePACS:     {len(df):,} images loaded (ImageFolder)  {dist}")
        return df
    print(f"⚠️  EyePACS: no ImageFolder found in {data_dir}")
    return pd.DataFrame(columns=["image_path", "label"])


def load_messidor2(data_dir: str = MESSIDOR_DIR) -> pd.DataFrame:
    """
    Load Messidor-2 dataset.
    CSV format: id_code, diagnosis, adjudicated_dme, adjudicated_gradable
    Diagnosis: 0=No DR, 1=Mild, 2=Moderate, 3=Severe/Proliferative
    Images live in a nested 'messidor-2' subfolder.
    """
    # Find CSV
    for csv_name in ["messidor_data.csv", "messidor2.csv", "labels.csv"]:
        csv_path = os.path.join(data_dir, csv_name)
        if os.path.exists(csv_path):
            break
    else:
        csvs = glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
        if not csvs:
            print(f"⚠️  Messidor-2 CSV not found in {data_dir}")
            return pd.DataFrame(columns=["image_path", "label"])
        csv_path = csvs[0]

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.lower().str.strip()

    # Direct column mapping for known Kaggle format
    if "id_code" in df.columns and "diagnosis" in df.columns:
        img_col, label_col = "id_code", "diagnosis"
    else:
        img_col = next((c for c in df.columns if any(k in c for k in ["image", "file", "name", "id_code"])), None)
        label_col = next((c for c in df.columns if any(k in c for k in ["grade", "label", "diagnosis"])), None)

    if img_col is None or label_col is None:
        print(f"⚠️  Could not parse Messidor-2 CSV columns: {df.columns.tolist()}")
        return pd.DataFrame(columns=["image_path", "label"])

    # Known image directory paths (handles multiple Kaggle download structures)
    search_dirs = [
        os.path.join(data_dir, "messidor-2", "messidor-2", "preprocess"),
        os.path.join(data_dir, "messidor-2", "preprocess"),
        os.path.join(data_dir, "messidor-2"),
        os.path.join(data_dir, "images"),
        data_dir,
    ]
    search_dirs = [d for d in search_dirs if os.path.isdir(d)]

    def find_messidor_image(fname):
        for d in search_dirs:
            p = os.path.join(d, fname)
            if os.path.exists(p):
                return p
        return os.path.join(search_dirs[0], fname)

    df["image_path"] = df[img_col].apply(find_messidor_image)
    df["label"] = pd.to_numeric(df[label_col], errors="coerce").astype("Int64")

    # Filter only gradable images if column present
    if "adjudicated_gradable" in df.columns:
        df = df[df["adjudicated_gradable"] == 1]

    # Messidor 0-3 → remap to 0-4 (0→0, 1→1, 2→2, 3→4 — no grade 3 in Messidor)
    remap = {0: 0, 1: 1, 2: 2, 3: 4}
    df["label"] = df["label"].map(remap)

    df = df[["image_path", "label"]].dropna()
    df = df[df["image_path"].apply(os.path.exists)]
    df["label"] = df["label"].astype(int)
    print(f"✅  Messidor-2:  {len(df):,} images loaded")
    return df


def load_idrid(data_dir: str = IDRID_DIR) -> pd.DataFrame:
    """
    Load IDRiD dataset.
    Contains disease grading images with a CSV in 'B. Disease Grading' subfolder.
    """
    # Check if IDRiD is an ImageFolder structure (e.g. IDRID_original_final/train/0/...)
    if_dir = os.path.join(data_dir, "IDRID_original_final")
    if os.path.isdir(if_dir):
        rows = []
        for split in ["train", "val", "test"]:
            for cls_idx in range(5):
                cls_dir = os.path.join(if_dir, split, str(cls_idx))
                if os.path.isdir(cls_dir):
                    for img in glob.glob(os.path.join(cls_dir, "*.jpg")):
                        rows.append({"image_path": img, "label": cls_idx})
        if rows:
            df = pd.DataFrame(rows)
            print(f"✅  IDRiD:       {len(df):,} images loaded (ImageFolder)")
            return df

    possible_dirs = [
        os.path.join(data_dir, "B. Disease Grading"),
        os.path.join(data_dir, "Disease Grading"),
        data_dir,
    ]
    csv_path = None
    for d in possible_dirs:
        for csv_name in ["IDRiD_Disease Grading_Training Labels.csv",
                          "2. Groundtruths", "labels.csv"]:
            candidate = os.path.join(d, csv_name)
            if os.path.exists(candidate):
                csv_path = candidate
                break
        if csv_path:
            break

    if csv_path is None:
        # Try recursive search
        found = glob.glob(os.path.join(data_dir, "**", "*Training*Labels*.csv"), recursive=True)
        if not found:
            found = glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
        if found:
            csv_path = found[0]

    if csv_path is None or not os.path.exists(csv_path):
        print(f"⚠️  IDRiD CSV not found in {data_dir}")
        return pd.DataFrame(columns=["image_path", "label"])

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    img_col = next((c for c in df.columns if "image" in c.lower() or "name" in c.lower()), None)
    label_col = next((c for c in df.columns if "retinopathy" in c.lower() or "grade" in c.lower()), None)

    if img_col is None or label_col is None:
        print(f"⚠️  IDRiD CSV columns not recognized: {df.columns.tolist()}")
        return pd.DataFrame(columns=["image_path", "label"])

    # Find images directory
    for img_dir in [
        os.path.join(data_dir, "B. Disease Grading", "1. Original Images", "a. Training Set"),
        os.path.join(data_dir, "1. Original Images", "a. Training Set"),
        data_dir,
    ]:
        if os.path.isdir(img_dir):
            break

    df["image_path"] = df[img_col].apply(
        lambda x: _find_image(img_dir, str(x).strip())
    )
    df["label"] = pd.to_numeric(df[label_col], errors="coerce").astype("Int64")
    df = df[["image_path", "label"]].dropna()
    df = df[df["image_path"].apply(os.path.exists)]
    df["label"] = df["label"].astype(int)
    print(f"✅  IDRiD:       {len(df):,} images loaded")
    return df


def load_ddr(data_dir: str = DDR_DIR) -> pd.DataFrame:
    """
    Load DDR (Diabetic Retinopathy Detection) dataset.
    Labels are in .txt files: one line per image as '<filename> <grade>'.
    Grades: 0=No DR, 1=Mild, 2=Moderate, 3=Severe, 4=Proliferative, 5=Ungradable (skip).
    """
    # DDR might come as a CSV (DR_grading.csv) instead of TXT files
    csv_candidates = glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
    if csv_candidates:
        csv_path = csv_candidates[0]
        df = pd.read_csv(csv_path)
        img_col = next((c for c in df.columns if "id" in c or "image" in c), None)
        label_col = next((c for c in df.columns if "diagnosis" in c or "level" in c or "grade" in c), None)
        
        if img_col and label_col:
            # find images directory
            img_dir = data_dir
            for d in glob.glob(os.path.join(data_dir, "**", "image*", "*.jpg"), recursive=True):
                img_dir = os.path.dirname(d)
                break
            if img_dir == data_dir:
                for d in glob.glob(os.path.join(data_dir, "**", "*.jpg"), recursive=True):
                    img_dir = os.path.dirname(d)
                    break
            
            df["image_path"] = df[img_col].apply(lambda x: _find_image(img_dir, str(x)))
            df = df.rename(columns={label_col: "label"})
            df = df[["image_path", "label"]].dropna()
            df = df[df["image_path"].apply(os.path.exists)]
            df["label"] = df["label"].astype(int)
            print(f"✅  DDR:         {len(df):,} images loaded (CSV)")
            return df

    frames = []
    # DDR splits: train, valid, test — all in separate label txt files
    for split in ["train", "valid", "test"]:
        # Try common directory structures from different Kaggle versions
        for img_sub in [split, f"{split}/image", "DR_grading"]:
            img_dir = os.path.join(data_dir, img_sub)
            if os.path.isdir(img_dir):
                break
        else:
            img_dir = data_dir

        for label_name in [f"{split}.txt", f"DR_grading/{split}.txt", f"label/{split}.txt"]:
            label_path = os.path.join(data_dir, label_name)
            if os.path.exists(label_path):
                break
        else:
            # Try recursive search
            found = glob.glob(os.path.join(data_dir, "**", f"{split}.txt"), recursive=True)
            label_path = found[0] if found else None

        if label_path is None or not os.path.exists(label_path):
            continue

        rows = []
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                fname, grade = parts[0], int(parts[1])
                if grade == 5:   # 5 = ungradable, skip
                    continue
                image_path = _find_image(img_dir, fname)
                rows.append({"image_path": image_path, "label": grade})
        frames.append(pd.DataFrame(rows))

    if not frames:
        print(f"⚠️  DDR labels not found in {data_dir}")
        return pd.DataFrame(columns=["image_path", "label"])

    df = pd.concat(frames, ignore_index=True)
    df = df[df["image_path"].apply(os.path.exists)]
    df["label"] = df["label"].astype(int)
    print(f"✅  DDR:         {len(df):,} images loaded")
    return df


def _find_image(base_dir: str, name: str) -> str:
    """Try to find an image file given a base dir and filename (with or without extension)."""
    for ext in [".jpg", ".jpeg", ".png", ".tif", ".tiff", ""]:
        path = os.path.join(base_dir, name + ext)
        if os.path.exists(path):
            return path
    # Recursive search fallback
    for ext in [".jpg", ".jpeg", ".png"]:
        matches = glob.glob(os.path.join(base_dir, "**", name + ext), recursive=True)
        if matches:
            return matches[0]
    return os.path.join(base_dir, name)  # Return best guess even if not found


# ============================================================
# UNIFIED DATASET BUILDER
# ============================================================

def build_unified_dataset(
    use_aptos: bool = True,
    use_eyepacs: bool = True,
    use_messidor: bool = True,
    use_idrid: bool = True,
    use_ddr: bool = True,
    eyepacs_max_per_class: int = 10000,
    verbose: bool = True,
) -> tuple:
    """
    Load, merge, and split all available datasets.

    Returns:
        (train_df, val_df, test_df, class_weights)
        Each DataFrame has columns: [image_path, label]
    """
    frames = []

    if use_aptos:
        frames.append(load_aptos())
    if use_eyepacs:
        frames.append(load_eyepacs())  # per-class caps applied inside loader
    if use_messidor:
        frames.append(load_messidor2())
    if use_idrid:
        frames.append(load_idrid())
    if use_ddr:
        frames.append(load_ddr())

    if not frames or all(df.empty for df in frames):
        raise RuntimeError(
            "No datasets loaded! Check your data directory and download status.\n"
            f"Run:  python train/download_data.py --status"
        )

    # Merge
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    # Validate labels are in 0-4
    df = df[df["label"].between(0, 4)]

    # ── Global per-grade cap across ALL combined datasets ──────────────────
    # Prevents majority classes from dominating (Grade 0 was 50%, Grade 2 was 32%)
    # Capping at dataset-level after merge ensures consistent class balance
    MAX_PER_GRADE = {0: 2500, 1: 99999, 2: 3000, 3: 99999, 4: 99999}
    
    if not df.empty:
        sampled_dfs = []
        for lbl, group in df.groupby("label"):
            cap = MAX_PER_GRADE.get(int(lbl), len(group))
            sampled_dfs.append(group.sample(n=min(len(group), cap), random_state=RANDOM_SEED))
        df = pd.concat(sampled_dfs, ignore_index=True)

    if verbose:
        print(f"\n📊  Combined dataset (after grade caps): {len(df):,} total images")
        print("    Class distribution:")
        vc = df["label"].value_counts().sort_index()
        names = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
        for cls, count in vc.items():
            bar = "█" * (count // max(vc.max() // 30, 1))
            print(f"      Grade {cls} ({names[cls]:<15}): {count:>6,}  {bar}")

    # Stratified split
    labels = df["label"].values

    # First split off test set
    train_val_df, test_df = train_test_split(
        df, test_size=TEST_SPLIT, stratify=labels, random_state=RANDOM_SEED
    )
    # Then split train/val
    val_ratio = VAL_SPLIT / (TRAIN_SPLIT + VAL_SPLIT)
    train_df, val_df = train_test_split(
        train_val_df, test_size=val_ratio,
        stratify=train_val_df["label"].values,
        random_state=RANDOM_SEED,
    )

    if verbose:
        print(f"\n    Train: {len(train_df):,}  |  Val: {len(val_df):,}  |  Test: {len(test_df):,}")

    # Compute class weights
    cw = compute_class_weight(
        "balanced", classes=np.arange(NUM_CLASSES), y=train_df["label"].values
    )
    class_weights = {i: cw[i] for i in range(NUM_CLASSES)}
    if verbose:
        print(f"    Class weights: {class_weights}")

    return train_df, val_df, test_df, class_weights


# ============================================================
# TF.DATA PIPELINE BUILDER
# ============================================================

def df_to_tf_dataset(
    df: pd.DataFrame,
    image_size: int,
    batch_size: int,
    augment: bool = False,
    shuffle: bool = True,
    use_preprocessed: bool = False,
    preprocess_mode: str = "zero_one",
) -> tf.data.Dataset:

    """
    Convert a DataFrame to a tf.data.Dataset.

    Args:
        df:          DataFrame with [image_path, label]
        image_size:  spatial resolution for images
        batch_size:  batch size
        augment:     whether to apply training augmentation
        shuffle:     whether to shuffle
    """
    from train.config import NUM_WORKERS, PREFETCH_BUFFER

    paths = df["image_path"].values.tolist()
    labels = df["label"].values.tolist()

    labels_oh = tf.keras.utils.to_categorical(labels, num_classes=NUM_CLASSES)

    def load_image(path, label):
        if use_preprocessed:
            if preprocess_mode == "raw255":
                img = tf_load_preprocessed_raw255(path, target_size=image_size)
            else:
                img = tf_load_preprocessed_zero_one(path, target_size=image_size)
        else:
            img = tf_load_and_preprocess(path, target_size=image_size)
        return img, label


    def augment_fn(img, label):
        img = random_augment(img)
        return img, label

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels_oh))

    # Disable TF's internal prefetch autotuner — it was allocating 67MB+
    # chunks repeatedly and pushing RAM to 100%
    options = tf.data.Options()
    options.autotune.enabled = False
    dataset = dataset.with_options(options)

    if shuffle:
        dataset = dataset.shuffle(buffer_size=min(len(df), 2000), seed=RANDOM_SEED)

    dataset = dataset.map(load_image, num_parallel_calls=NUM_WORKERS)

    if augment:
        dataset = dataset.map(augment_fn, num_parallel_calls=NUM_WORKERS)

    dataset = dataset.batch(batch_size, drop_remainder=True)
    dataset = dataset.prefetch(buffer_size=PREFETCH_BUFFER)
    return dataset


def save_dataset_splits(train_df, val_df, test_df, output_dir: str):
    """Save dataset CSVs for reproducibility."""
    os.makedirs(output_dir, exist_ok=True)
    train_df.to_csv(os.path.join(output_dir, "train_split.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val_split.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test_split.csv"), index=False)
    print(f"✅  Saved dataset splits to {output_dir}")


if __name__ == "__main__":
    # Quick sanity check
    train_df, val_df, test_df, class_weights = build_unified_dataset(verbose=True)
    save_dataset_splits(train_df, val_df, test_df, "data/splits")
    print("\nBuilding sample tf.data pipeline...")
    ds = df_to_tf_dataset(val_df.head(32), image_size=380, batch_size=8, augment=False)
    for batch_imgs, batch_labels in ds.take(1):
        print(f"Batch images shape: {batch_imgs.shape}  Labels shape: {batch_labels.shape}")
    print("✅  Dataset pipeline OK")
