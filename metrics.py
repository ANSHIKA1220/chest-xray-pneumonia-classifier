"""
utils/metrics.py — Evaluation metrics, confusion matrix, classification report
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(model, loader, class_names, device, save_dir="outputs"):
    """Full evaluation: accuracy, F1, AUC, confusion matrix, ROC curve."""
    os.makedirs(save_dir, exist_ok=True)

    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            all_probs.extend(probs[:, 1])       # positive class prob
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    acc       = (all_preds == all_labels).mean()
    f1        = f1_score(all_labels, all_preds, average="weighted")
    precision = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
    recall    = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
    auc       = roc_auc_score(all_labels, all_probs)

    print(f"\n{'─'*45}")
    print(f"  Test Accuracy  : {acc:.4f}")
    print(f"  F1 Score       : {f1:.4f}")
    print(f"  Precision      : {precision:.4f}")
    print(f"  Recall         : {recall:.4f}")
    print(f"  ROC-AUC        : {auc:.4f}")
    print(f"{'─'*45}")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    _plot_confusion_matrix(all_labels, all_preds, class_names,
                           save_path=os.path.join(save_dir, "confusion_matrix.png"))
    _plot_roc_curve(all_labels, all_probs,
                    save_path=os.path.join(save_dir, "roc_curve.png"))

    # Save metrics text
    with open(os.path.join(save_dir, "metrics.txt"), "w") as f:
        f.write(f"Accuracy  : {acc:.4f}\n")
        f.write(f"F1 Score  : {f1:.4f}\n")
        f.write(f"Precision : {precision:.4f}\n")
        f.write(f"Recall    : {recall:.4f}\n")
        f.write(f"ROC-AUC   : {auc:.4f}\n\n")
        f.write(classification_report(all_labels, all_preds, target_names=class_names))

    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall, "auc": auc}


def _plot_confusion_matrix(labels, preds, class_names, save_path):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, linecolor="gray")
    plt.title("Confusion Matrix", fontsize=13, fontweight="bold")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved confusion matrix → {save_path}")


def _plot_roc_curve(labels, probs, save_path):
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#2563eb", lw=2, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved ROC curve       → {save_path}")


def plot_training_curves(history, save_path="outputs/training_curves.png"):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], "o-", color="#ef4444", label="Train Loss")
    ax1.plot(epochs, history["val_loss"],   "s-", color="#f97316", label="Val Loss")
    ax1.set_title("Loss", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_acc"], "o-", color="#2563eb", label="Train Acc")
    ax2.plot(epochs, history["val_acc"],   "s-", color="#16a34a", label="Val Acc")
    ax2.set_title("Accuracy", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.suptitle("Training Curves — Chest X-Ray Classifier", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved training curves → {save_path}")
