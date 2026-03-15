import os
import sys
import cv2
import math
import random
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.dataset import build_unified_dataset
from train.preprocessing import preprocess_fundus_image
from train.config import DATA_DIR

SAMPLE_SIZE = 300
TARGET_SIZE = 512
JPEG_QUALITY = 95

USE_APTOS = True
USE_EYEPACS = True
USE_MESSIDOR = True
USE_IDRID = True
USE_DDR = True
EYEPACS_CAP = 10000

def human_bytes(n):
    units = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    n = float(n)
    while n >= 1024 and i < len(units) - 1:
        n /= 1024.0
        i += 1
    return f"{n:.2f} {units[i]}"

def main():
    train_df, val_df, test_df, _ = build_unified_dataset(
        use_aptos=USE_APTOS,
        use_eyepacs=USE_EYEPACS,
        use_messidor=USE_MESSIDOR,
        use_idrid=USE_IDRID,
        use_ddr=USE_DDR,
        eyepacs_max_per_class=EYEPACS_CAP,
        verbose=True,
    )

    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    unique_paths = all_df["image_path"].drop_duplicates().tolist()

    existing_paths = [p for p in unique_paths if isinstance(p, str) and os.path.exists(p)]
    raw_total = sum(os.path.getsize(p) for p in existing_paths)

    print("\n=== SOURCE DATASET ===")
    print(f"Unique images: {len(existing_paths):,}")
    print(f"Raw total size: {human_bytes(raw_total)}")

    sample_n = min(SAMPLE_SIZE, len(existing_paths))
    sample_paths = random.sample(existing_paths, sample_n)

    encoded_sizes = []
    failures = []

    for i, path in enumerate(sample_paths, 1):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            failures.append(path)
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

        img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)

        ok, buf = cv2.imencode(
            ".jpg",
            img_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        )
        if not ok:
            failures.append(path)
            continue

        encoded_sizes.append(len(buf))

        if i % 25 == 0 or i == sample_n:
            print(f"Processed sample {i}/{sample_n}")

    if not encoded_sizes:
        raise RuntimeError("No images could be encoded in the sample.")

    mean_size = float(np.mean(encoded_sizes))
    median_size = float(np.median(encoded_sizes))
    p90_size = float(np.percentile(encoded_sizes, 90))
    est_total_mean = mean_size * len(existing_paths)
    est_total_p90 = p90_size * len(existing_paths)

    print("\n=== ESTIMATED OFFLINE OUTPUT ===")
    print(f"Sample size used: {len(encoded_sizes):,}")
    print(f"Mean output/image:   {human_bytes(mean_size)}")
    print(f"Median output/image: {human_bytes(median_size)}")
    print(f"P90 output/image:    {human_bytes(p90_size)}")
    print(f"Estimated total (mean): {human_bytes(est_total_mean)}")
    print(f"Estimated total (p90):  {human_bytes(est_total_p90)}")
    print(f"Failures in sample: {len(failures)}")

if __name__ == "__main__":
    main()
