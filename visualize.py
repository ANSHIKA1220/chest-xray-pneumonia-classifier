"""
utils/visualize.py — Dataset and prediction visualization helpers
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch


def show_sample_images(loader, class_names, n=8, save_path=None):
    """Display a grid of sample training images with labels."""
    images, labels = next(iter(loader))
    images = images[:n]
    labels = labels[:n]

    # De-normalise for display
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(2, n // 2, figsize=(14, 6))
    axes = axes.flatten()

    for i, (img, lbl) in enumerate(zip(images, labels)):
        img_np = img.permute(1, 2, 0).numpy()
        img_np = std * img_np + mean
        img_np = np.clip(img_np, 0, 1)
        axes[i].imshow(img_np, cmap="gray")
        axes[i].set_title(class_names[lbl.item()], fontsize=9, fontweight="bold",
                          color="#dc2626" if lbl.item() == 1 else "#16a34a")
        axes[i].axis("off")

    plt.suptitle("Sample Training Images", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved sample images   → {save_path}")
    else:
        plt.show()
    plt.close()


def visualize_class_distribution(data_dir, save_path=None):
    """Bar chart showing per-split class distribution."""
    splits = ["train", "val", "test"]
    colors = {"NORMAL": "#16a34a", "PNEUMONIA": "#dc2626"}
    
    data = {}
    for split in splits:
        split_path = os.path.join(data_dir, split)
        if not os.path.isdir(split_path):
            continue
        class_counts = {}
        for cls in os.listdir(split_path):
            cls_path = os.path.join(split_path, cls)
            if os.path.isdir(cls_path):
                class_counts[cls] = len(os.listdir(cls_path))
        data[split] = class_counts

    x = np.arange(len(splits))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    class_names = sorted({cls for s in data.values() for cls in s})

    for i, cls in enumerate(class_names):
        counts = [data.get(s, {}).get(cls, 0) for s in splits]
        offset = (i - len(class_names) / 2 + 0.5) * width
        ax.bar(x + offset, counts, width,
               label=cls, color=list(colors.values())[i], alpha=0.85)
        for j, cnt in enumerate(counts):
            ax.text(x[j] + offset, cnt + 20, str(cnt),
                    ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Dataset Split")
    ax.set_ylabel("Number of Images")
    ax.set_title("Class Distribution per Split", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in splits])
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved class distribution → {save_path}")
    else:
        plt.show()
    plt.close()


def apply_clahe(image_path, clip_limit=2.0, tile_size=(8, 8)):
    """Apply CLAHE preprocessing to enhance X-ray contrast (demo helper)."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    enhanced = clahe.apply(img)
    return img, enhanced


def show_clahe_comparison(image_path, save_path=None):
    """Side-by-side original vs CLAHE-enhanced X-ray."""
    original, enhanced = apply_clahe(image_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.imshow(original, cmap="gray")
    ax1.set_title("Original")
    ax1.axis("off")
    ax2.imshow(enhanced, cmap="gray")
    ax2.set_title("CLAHE Enhanced")
    ax2.axis("off")
    plt.suptitle("Preprocessing: CLAHE Contrast Enhancement", fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close()
