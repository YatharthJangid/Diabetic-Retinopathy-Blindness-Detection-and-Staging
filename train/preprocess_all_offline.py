import os
import cv2
import pandas as pd
from tqdm import tqdm

from dataset import build_unified_dataset, save_dataset_splits
from config import DATA_DIR
from preprocessing import preprocess_fundus_image

OUT_ROOT = os.path.expanduser("~/dr_data_preprocessed")
TARGET_SIZE = 512

os.makedirs(OUT_ROOT, exist_ok=True)

train_df, val_df, test_df, class_weights = build_unified_dataset(
    use_aptos=True,
    use_eyepacs=True,
    use_messidor=True,
    use_idrid=True,
    use_ddr=True,
    eyepacs_max_per_class=10000,
    verbose=True,
)

all_df = pd.concat([
    train_df.assign(split="train"),
    val_df.assign(split="val"),
    test_df.assign(split="test"),
], ignore_index=True)

all_df = all_df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)

path_map = {}

def make_out_path(src_path: str) -> str:
    if src_path.startswith(DATA_DIR):
        rel = os.path.relpath(src_path, DATA_DIR)
    else:
        rel = os.path.basename(src_path)

    rel_no_ext = os.path.splitext(rel)[0] + ".png"
    out_path = os.path.join(OUT_ROOT, rel_no_ext)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    return out_path

for src_path in tqdm(all_df["image_path"].tolist(), total=len(all_df)):
    dst_path = make_out_path(src_path)
    path_map[src_path] = dst_path

    if os.path.exists(dst_path):
        continue

    img = cv2.imread(src_path, cv2.IMREAD_COLOR)
    if img is None:
        continue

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

    img_u8 = (img * 255.0).clip(0, 255).astype("uint8")
    img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(dst_path, img_bgr)

def remap_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["image_path"] = out["image_path"].map(path_map)
    out = out[out["image_path"].apply(lambda p: isinstance(p, str) and os.path.exists(p))]
    return out.reset_index(drop=True)

train_pp = remap_df(train_df)
val_pp = remap_df(val_df)
test_pp = remap_df(test_df)

save_dataset_splits(train_pp, val_pp, test_pp, "data/preprocessed_splits")
test_pp.to_csv("data/preprocessed_test_split.csv", index=False)

print("Done.")
print(f"Preprocessed images saved under: {OUT_ROOT}")
print("New split CSVs saved under: data/preprocessed_splits")
