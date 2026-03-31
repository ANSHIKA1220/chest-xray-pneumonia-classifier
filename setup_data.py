"""
setup_data.py — Download and verify the Kaggle Chest X-Ray dataset

Dataset : https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
Expected structure after download:
    data/
    └── chest_xray/
        ├── train/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        ├── val/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        └── test/
            ├── NORMAL/
            └── PNEUMONIA/
"""

import os
import sys
import zipfile
import shutil


DATASET_SLUG = "paultimothymooney/chest-xray-pneumonia"
TARGET_DIR   = "data/chest_xray"
ZIP_NAME     = "chest-xray-pneumonia.zip"


def check_kaggle_api():
    try:
        import kaggle
        return True
    except ImportError:
        return False


def download_dataset():
    print("=" * 55)
    print("  Chest X-Ray Dataset Setup")
    print("=" * 55)

    # ── Already present? ──────────────────────────────────────
    splits = ["train", "val", "test"]
    if all(os.path.isdir(os.path.join(TARGET_DIR, s)) for s in splits):
        print(f"\n✓ Dataset already found at '{TARGET_DIR}'. Nothing to do.")
        _print_stats()
        return

    # ── Check kaggle package ──────────────────────────────────
    if not check_kaggle_api():
        print("\n[!] kaggle package not found. Installing ...")
        os.system(f"{sys.executable} -m pip install kaggle -q")

    # ── Check credentials ─────────────────────────────────────
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(kaggle_json):
        print("[ERROR] kaggle.json not found in ~/.kaggle/")
        sys.exit(1)

    # ── Download using API (FIXED) ────────────────────────────
    print(f"\nDownloading dataset '{DATASET_SLUG}' ...")
    os.makedirs("data", exist_ok=True)

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    api.dataset_download_files(
        DATASET_SLUG,
        path="data",
        unzip=True
    )

    # ── Move to expected path ─────────────────────────────────
    raw_path = os.path.join("data", "chest_xray")

    if not os.path.isdir(raw_path):
        for candidate in [
            "data/chest-xray-pneumonia/chest_xray",
            "data/chest_xray"
        ]:
            if os.path.isdir(candidate):
                shutil.move(candidate, TARGET_DIR)
                break

    if not os.path.isdir(TARGET_DIR):
        print(f"[ERROR] Could not locate dataset after download.")
        sys.exit(1)

    print(f"\n✓ Dataset ready at '{TARGET_DIR}'")
    _print_stats()


def _print_stats():
    splits = ["train", "val", "test"]
    print("\nDataset statistics:")
    print(f"  {'Split':<8}  {'NORMAL':>8}  {'PNEUMONIA':>10}  {'Total':>7}")
    print(f"  {'─'*8}  {'─'*8}  {'─'*10}  {'─'*7}")
    for split in splits:
        split_dir = os.path.join(TARGET_DIR, split)
        if not os.path.isdir(split_dir):
            continue
        normal    = len(os.listdir(os.path.join(split_dir, "NORMAL")))    \
                    if os.path.isdir(os.path.join(split_dir, "NORMAL"))    else 0
        pneumonia = len(os.listdir(os.path.join(split_dir, "PNEUMONIA"))) \
                    if os.path.isdir(os.path.join(split_dir, "PNEUMONIA")) else 0
        print(f"  {split.capitalize():<8}  {normal:>8}  {pneumonia:>10}  {normal+pneumonia:>7}")
    print()


if __name__ == "__main__":
    download_dataset()
