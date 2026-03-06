"""
Dataset downloader for all 4 DR datasets.
Uses Kaggle API for APTOS 2019, EyePACS (part-by-part), and IDRiD.
Messidor-2 is downloaded directly.

SETUP (one-time):
  1. Install kaggle API:  pip install kaggle
  2. Generate API token:  https://www.kaggle.com/settings → API → Create New Token
  3. Place kaggle.json at:  C:/Users/<you>/.kaggle/kaggle.json
     (Win) or ~/.kaggle/kaggle.json (Linux/Mac)
  4. Run:  python train/download_data.py
"""

import os
import sys
import argparse
import subprocess
import zipfile
import shutil
from pathlib import Path

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.config import DATA_DIR, APTOS_DIR, EYEPACS_DIR, MESSIDOR_DIR, IDRID_DIR, DDR_DIR

# ============================================================
# Kaggle datasets
# ============================================================
DATASETS = {
    "aptos": {
        "competition": "aptos2019-blindness-detection",
        "target_dir": APTOS_DIR,
        "description": "APTOS 2019 (~3.6K images, ~3GB)",
    },
    "idrid": {
        "dataset": "tantai31124/idrid-original",
        "target_dir": IDRID_DIR,
        "description": "IDRiD (~516 images, ~1.2GB)",
    },
    "messidor": {
        "dataset": "mariaherrerot/messidor2preprocess",
        "target_dir": MESSIDOR_DIR,
        "description": "Messidor-2 preprocessed (~1.7K images, ~2GB)",
    },
    "ddr": {
        "dataset": "mariaherrerot/ddrdataset",
        "target_dir": DDR_DIR,
        "description": "DDR (~12.5K images, 0-4 grading, ~3GB)",
    },
}

# EyePACS is large — available as individual zip parts from the competition
# Files: train.zip.001 ... train.zip.051  (each ~1GB)
EYEPACS_COMPETITION = "diabetic-retinopathy-detection"
EYEPACS_FILES = [f"train.zip.{str(i).zfill(3)}" for i in range(1, 52)]  # 001-051
EYEPACS_LABELS_FILE = "trainLabels.csv.zip"


def check_kaggle_credentials():
    """Verify kaggle.json exists and is readable."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("\n❌  kaggle.json not found!")
        print("  1. Go to: https://www.kaggle.com/settings → API → Create New Token")
        print(f"  2. Place the downloaded kaggle.json at: {kaggle_json}")
        sys.exit(1)
    print(f"✅  Kaggle credentials found at {kaggle_json}")


def run_kaggle(args_list: list, cwd: str):
    """Run a kaggle CLI command."""
    cmd = ["kaggle"] + args_list
    print(f"   Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd, capture_output=False)
    if result.returncode != 0:
        print(f"❌  Kaggle command failed: {' '.join(cmd)}")
        return False
    return True


def extract_zip(zip_path: str, extract_to: str, remove_after: bool = True):
    """Extract a zip file and optionally remove it afterward."""
    print(f"   Extracting {os.path.basename(zip_path)} ...")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(extract_to)
    if remove_after:
        os.remove(zip_path)
    print(f"   ✅  Extracted to {extract_to}")


def download_aptos(skip_existing: bool = True):
    """Download APTOS 2019 competition dataset."""
    print("\n📥  Downloading APTOS 2019 ...")
    os.makedirs(APTOS_DIR, exist_ok=True)

    if skip_existing and os.path.exists(os.path.join(APTOS_DIR, "train_images")):
        print("   ⏭️  APTOS already downloaded, skipping.")
        return

    ok = run_kaggle(
        ["competitions", "download", "-c", "aptos2019-blindness-detection", "-p", APTOS_DIR],
        cwd=APTOS_DIR,
    )
    if not ok:
        return

    # Extract all zips in APTOS_DIR
    for f in os.listdir(APTOS_DIR):
        if f.endswith(".zip"):
            extract_zip(os.path.join(APTOS_DIR, f), APTOS_DIR)

    print("✅  APTOS 2019 ready!")


def download_kaggle_dataset(key: str, skip_existing: bool = True):
    """Download a standard Kaggle dataset."""
    cfg = DATASETS[key]
    target = cfg["target_dir"]
    desc = cfg["description"]
    print(f"\n📥  Downloading {desc} ...")
    os.makedirs(target, exist_ok=True)

    # Simple existence check
    if skip_existing and len(os.listdir(target)) > 2:
        print(f"   ⏭️  {key} already downloaded, skipping.")
        return

    if "competition" in cfg:
        ok = run_kaggle(
            ["competitions", "download", "-c", cfg["competition"], "-p", target],
            cwd=target,
        )
    else:
        ok = run_kaggle(
            ["datasets", "download", "-d", cfg["dataset"], "-p", target, "--unzip"],
            cwd=target,
        )

    if not ok:
        return

    # Extract any remaining zips
    for f in os.listdir(target):
        if f.endswith(".zip"):
            extract_zip(os.path.join(target, f), target)

    print(f"✅  {key} ready!")


def download_eyepacs_parts(parts: list, skip_existing: bool = True):
    """
    Download individual EyePACS zip parts from Kaggle.
    EyePACS is 50GB+, split into ~51 zip parts of ~1GB each.
    Download in batches:  --parts 1-10  (then 11-20, etc.)
    """
    os.makedirs(EYEPACS_DIR, exist_ok=True)
    print(f"\n📥  Downloading EyePACS parts: {parts[0]} to {parts[-1]} ...")
    print(f"    Target directory: {EYEPACS_DIR}")

    # Download labels CSV first if not present
    labels_dest = os.path.join(EYEPACS_DIR, "trainLabels.csv")
    if not os.path.exists(labels_dest):
        print("   Downloading labels CSV ...")
        run_kaggle(
            [
                "competitions", "download",
                "-c", EYEPACS_COMPETITION,
                "-f", EYEPACS_LABELS_FILE,
                "-p", EYEPACS_DIR,
            ],
            cwd=EYEPACS_DIR,
        )
        labels_zip = os.path.join(EYEPACS_DIR, EYEPACS_LABELS_FILE)
        if os.path.exists(labels_zip):
            extract_zip(labels_zip, EYEPACS_DIR)

    # Download individual zip parts
    downloaded_parts = []
    for part_file in parts:
        dest = os.path.join(EYEPACS_DIR, part_file)
        if skip_existing and os.path.exists(dest):
            print(f"   ⏭️  {part_file} already exists, skipping.")
            downloaded_parts.append(dest)
            continue

        print(f"   Downloading {part_file} ...")
        ok = run_kaggle(
            [
                "competitions", "download",
                "-c", EYEPACS_COMPETITION,
                "-f", part_file,
                "-p", EYEPACS_DIR,
            ],
            cwd=EYEPACS_DIR,
        )
        if ok:
            downloaded_parts.append(dest)

    # Try to combine and extract parts if we have a complete run
    train_zip = os.path.join(EYEPACS_DIR, "train.zip")
    if len(parts) == len(EYEPACS_FILES) and not os.path.exists(train_zip):
        print("\n   Combining all parts into train.zip ...")
        _combine_parts(EYEPACS_DIR, "train.zip")
        if os.path.exists(train_zip):
            images_dir = os.path.join(EYEPACS_DIR, "train")
            os.makedirs(images_dir, exist_ok=True)
            extract_zip(train_zip, images_dir)
    else:
        print(f"\n   ℹ️  {len(downloaded_parts)} parts downloaded so far.")
        print("      To combine and extract, download ALL 51 parts first.")
        print("      Or run: python train/download_data.py --combine-eyepacs")

    print("✅  EyePACS parts done!")


def _combine_parts(directory: str, output_name: str):
    """Combine multi-part zip files (*.zip.001, *.zip.002, ...) into one."""
    base_name = output_name.replace(".zip", "")
    parts_found = sorted([
        f for f in os.listdir(directory)
        if f.startswith(base_name) and f.split(".")[-1].isdigit()
    ])
    if not parts_found:
        print("   No parts found to combine.")
        return

    output_path = os.path.join(directory, output_name)
    print(f"   Combining {len(parts_found)} parts → {output_name}")
    with open(output_path, "wb") as out_f:
        for part in parts_found:
            part_path = os.path.join(directory, part)
            print(f"      + {part}")
            with open(part_path, "rb") as in_f:
                shutil.copyfileobj(in_f, out_f)

    print(f"   ✅  Combined to {output_path}")


def combine_and_extract_eyepacs():
    """Combine downloaded parts and extract images."""
    print("\n🔧  Combining EyePACS parts ...")
    _combine_parts(EYEPACS_DIR, "train.zip")
    train_zip = os.path.join(EYEPACS_DIR, "train.zip")
    if os.path.exists(train_zip):
        images_dir = os.path.join(EYEPACS_DIR, "train")
        os.makedirs(images_dir, exist_ok=True)
        print(f"   Extracting train.zip to {images_dir} ...")
        extract_zip(train_zip, images_dir)
        print("✅  EyePACS images extracted!")
    else:
        print("❌  train.zip not found. Make sure all parts are downloaded first.")


def show_status():
    """Show download status for all datasets."""
    print("\n📊  Dataset Status:")
    print("=" * 55)

    def count_images(path):
        if not os.path.exists(path):
            return 0
        cnt = 0
        for root, _, files in os.walk(path):
            cnt += sum(1 for f in files if f.lower().endswith((".jpg", ".jpeg", ".png")))
        return cnt

    datasets = [
        ("APTOS 2019", APTOS_DIR),
        ("EyePACS", EYEPACS_DIR),
        ("Messidor-2", MESSIDOR_DIR),
        ("IDRiD", IDRID_DIR),
        ("DDR", DDR_DIR),
    ]
    for name, path in datasets:
        n = count_images(path)
        status = f"✅  {n:,} images" if n > 0 else "❌  Not downloaded"
        print(f"  {name:<15}  {status}")

    # EyePACS parts check
    parts_present = sum(
        1 for p in EYEPACS_FILES
        if os.path.exists(os.path.join(EYEPACS_DIR, p))
    )
    if parts_present > 0:
        print(f"\n  EyePACS zip parts: {parts_present}/{len(EYEPACS_FILES)} downloaded")
        print(f"  Parts directory: {EYEPACS_DIR}")
    print("=" * 55)


def main():
    parser = argparse.ArgumentParser(description="Download DR datasets from Kaggle")
    parser.add_argument(
        "--datasets", nargs="+",
        choices=["aptos", "idrid", "messidor", "ddr", "eyepacs", "all"],
        default=["all"],
        help="Which datasets to download (default: all)"
    )
    parser.add_argument(
        "--eyepacs-parts", type=str, default="1-10",
        help="EyePACS parts to download, e.g. '1-10' or '11-20' (default: 1-10)"
    )
    parser.add_argument(
        "--combine-eyepacs", action="store_true",
        help="Combine already-downloaded EyePACS parts and extract"
    )
    parser.add_argument(
        "--status", action="store_true",
        help="Show download status and exit"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-download even if already exists"
    )
    args = parser.parse_args()

    if args.status:
        show_status()
        return

    if args.combine_eyepacs:
        combine_and_extract_eyepacs()
        return

    check_kaggle_credentials()

    do_all = "all" in args.datasets
    skip = not args.force

    if do_all or "aptos" in args.datasets:
        download_aptos(skip_existing=skip)

    if do_all or "idrid" in args.datasets:
        download_kaggle_dataset("idrid", skip_existing=skip)

    if do_all or "messidor" in args.datasets:
        download_kaggle_dataset("messidor", skip_existing=skip)

    if do_all or "ddr" in args.datasets:
        download_kaggle_dataset("ddr", skip_existing=skip)

    if do_all or "eyepacs" in args.datasets:
        # Parse part range, e.g., "1-10" → parts 001 to 010
        part_str = args.eyepacs_parts
        if "-" in part_str:
            lo, hi = map(int, part_str.split("-"))
        else:
            lo = hi = int(part_str)
        selected_parts = [EYEPACS_FILES[i - 1] for i in range(lo, hi + 1) if i <= len(EYEPACS_FILES)]
        download_eyepacs_parts(selected_parts, skip_existing=skip)

    show_status()
    print("\n✅  Download complete!")
    print("\nNext step: Run training with:")
    print("  python train/train.py")


if __name__ == "__main__":
    main()
