import os
import sys
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.dataset import build_unified_dataset, save_dataset_splits
from train.preprocessing import preprocess_fundus_image
from train.config import DATA_DIR

OUT_ROOT = os.path.expanduser("~/dr_data_preprocessed_512_bg_clahe")
TARGET_SIZE = 512
JPEG_QUALITY = 95

USE_APTOS = True
USE_EYEPACS = True
USE_MESSIDOR = True
USE_IDRID = True
USE_DDR = True
EYEPACS_CAP = 10000

def make_out_path(src_path: str) -> str:
    if os.path.commonpath([os.path.abspath(src_path), os.path.abspath(DATA_DIR)]) == os.path.abspath(DATA_DIR):
        rel = os.path.relpath(src_path, DATA_DIR)
    else:
        rel = os.path.basename(src_path)

    rel = os.path.splitext(rel)[0] + ".jpg"
    return os.path.join(OUT_ROOT, rel)

def process_one(src_path: str, dst_path: str) -> bool:
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)

    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
        return True

    img = cv2.imread(src_path, cv2.IMREAD_COLOR)
    if img is None:
        return False

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = preprocess_fundus_image(
        img,
        target_size=TARGET_SIZE,
        apply_crop=True,
        apply_ben_graham=True,
        apply_clahe_flag=True,
        apply_green=False,
        sigmaX=10,
    )

    img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)

    ok, buf = cv2.imencode(
        ".jpg",
        img_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    if not ok:
        return False

    with open(dst_path, "wb") as f:
        f.write(buf.tobytes())
    return True

def remap_df(df: pd.DataFrame, path_map: dict) -> pd.DataFrame:
    out = df.copy()
    out["image_path"] = out["image_path"].map(path_map)
    out = out[out["image_path"].apply(lambda p: isinstance(p, str) and os.path.exists(p))]
    return out.reset_index(drop=True)

def main():
    os.makedirs(OUT_ROOT, exist_ok=True)

    train_df, val_df, test_df, class_weights = build_unified_dataset(
        use_aptos=USE_APTOS,
        use_eyepacs=USE_EYEPACS,
        use_messidor=USE_MESSIDOR,
        use_idrid=USE_IDRID,
        use_ddr=USE_DDR,
        eyepacs_max_per_class=EYEPACS_CAP,
        verbose=True,
    )

    all_df = pd.concat([
        train_df.assign(split="train"),
        val_df.assign(split="val"),
        test_df.assign(split="test"),
    ], ignore_index=True)

    unique_paths = all_df["image_path"].drop_duplicates().tolist()
    path_map = {}
    failed = []

    total = len(unique_paths)
    for idx, src_path in enumerate(unique_paths, 1):
        dst_path = make_out_path(src_path)
        path_map[src_path] = dst_path

        ok = process_one(src_path, dst_path)
        if not ok:
            failed.append(src_path)

        if idx % 100 == 0 or idx == total:
            print(f"Processed {idx:,}/{total:,}")

    train_pp = remap_df(train_df, path_map)
    val_pp = remap_df(val_df, path_map)
    test_pp = remap_df(test_df, path_map)

    save_dataset_splits(train_pp, val_pp, test_pp, "data/preprocessed_splits")
    test_pp.to_csv("data/preprocessed_test_split.csv", index=False)

    manifest = pd.DataFrame({
        "src_path": list(path_map.keys()),
        "dst_path": list(path_map.values())
    })
    manifest.to_csv("data/preprocessed_manifest.csv", index=False)

    print("\n=== DONE ===")
    print(f"Output root: {OUT_ROOT}")
    print(f"Train images: {len(train_pp):,}")
    print(f"Val images:   {len(val_pp):,}")
    print(f"Test images:  {len(test_pp):,}")
    print(f"Failures:     {len(failed):,}")

    if failed:
        pd.DataFrame({"failed_path": failed}).to_csv("data/preprocess_failures.csv", index=False)
        print("Saved failed paths to data/preprocess_failures.csv")

if __name__ == "__main__":
    main()
