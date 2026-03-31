"""
eda.py — Exploratory Data Analysis for the Chest X-Ray dataset
Generates: class distribution chart, pixel intensity histograms, sample grid
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import cv2

from utils.visualize import visualize_class_distribution


def pixel_intensity_analysis(data_dir, n_samples=200, save_dir="outputs"):
    """Compare pixel intensity distributions between NORMAL and PNEUMONIA."""
    os.makedirs(save_dir, exist_ok=True)
    splits   = ["train"]
    classes  = ["NORMAL", "PNEUMONIA"]
    colors   = {"NORMAL": "#16a34a", "PNEUMONIA": "#dc2626"}
    all_pixels = {cls: [] for cls in classes}

    for split in splits:
        for cls in classes:
            cls_dir = os.path.join(data_dir, split, cls)
            if not os.path.isdir(cls_dir):
                continue
            files = os.listdir(cls_dir)[:n_samples]
            for fname in files:
                fpath = os.path.join(cls_dir, fname)
                img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    all_pixels[cls].extend(img.flatten().tolist())

    plt.figure(figsize=(9, 4))
    for cls in classes:
        pixels = np.array(all_pixels[cls])
        plt.hist(pixels, bins=64, alpha=0.6, color=colors[cls],
                 label=f"{cls} (n={len(pixels)//1000}k)", density=True)
    plt.xlabel("Pixel Intensity (0–255)")
    plt.ylabel("Density")
    plt.title("Pixel Intensity Distribution — NORMAL vs PNEUMONIA", fontweight="bold")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(save_dir, "intensity_distribution.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved intensity distribution → {out}")


def image_size_analysis(data_dir, save_dir="outputs"):
    """Scatter plot of image dimensions across the training set."""
    os.makedirs(save_dir, exist_ok=True)
    widths, heights, labels = [], [], []
    color_map = {"NORMAL": "#16a34a", "PNEUMONIA": "#dc2626"}
    classes   = ["NORMAL", "PNEUMONIA"]

    for cls in classes:
        cls_dir = os.path.join(data_dir, "train", cls)
        if not os.path.isdir(cls_dir):
            continue
        for fname in os.listdir(cls_dir)[:300]:
            fpath = os.path.join(cls_dir, fname)
            img = cv2.imread(fpath)
            if img is not None:
                h, w = img.shape[:2]
                widths.append(w)
                heights.append(h)
                labels.append(cls)

    plt.figure(figsize=(7, 5))
    for cls in classes:
        idxs = [i for i, l in enumerate(labels) if l == cls]
        plt.scatter([widths[i] for i in idxs],
                    [heights[i] for i in idxs],
                    c=color_map[cls], label=cls, alpha=0.5, s=15)
    plt.xlabel("Width (px)")
    plt.ylabel("Height (px)")
    plt.title("Image Dimensions in Training Set", fontweight="bold")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(save_dir, "image_sizes.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved image size scatter   → {out}")


def sample_grid(data_dir, save_dir="outputs", n_per_class=6):
    """Save a grid of raw (un-preprocessed) X-ray samples."""
    os.makedirs(save_dir, exist_ok=True)
    classes = ["NORMAL", "PNEUMONIA"]
    fig, axes = plt.subplots(len(classes), n_per_class,
                             figsize=(n_per_class * 2.5, len(classes) * 2.8))

    for r, cls in enumerate(classes):
        cls_dir = os.path.join(data_dir, "train", cls)
        files   = os.listdir(cls_dir)[:n_per_class]
        for c, fname in enumerate(files):
            img = cv2.imread(os.path.join(cls_dir, fname), cv2.IMREAD_GRAYSCALE)
            axes[r][c].imshow(img, cmap="gray")
            axes[r][c].axis("off")
            if c == 0:
                axes[r][c].set_ylabel(cls, fontsize=10, fontweight="bold",
                                      rotation=0, labelpad=60,
                                      color="#dc2626" if cls == "PNEUMONIA" else "#16a34a")

    plt.suptitle("Raw X-Ray Samples from Kaggle Dataset", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(save_dir, "sample_grid.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved sample grid          → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EDA for Chest X-Ray Dataset")
    parser.add_argument("--data_dir", type=str, default="data/chest_xray")
    parser.add_argument("--save_dir", type=str, default="outputs/eda")
    args = parser.parse_args()

    print(f"\nRunning EDA on '{args.data_dir}' ...\n")
    visualize_class_distribution(args.data_dir,
                                  save_path=os.path.join(args.save_dir, "class_distribution.png"))
    pixel_intensity_analysis(args.data_dir, save_dir=args.save_dir)
    image_size_analysis(args.data_dir,      save_dir=args.save_dir)
    sample_grid(args.data_dir,              save_dir=args.save_dir)
    print(f"\n✓ All EDA plots saved to '{args.save_dir}'\n")
