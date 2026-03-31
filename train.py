"""
train.py — Fine-tune ResNet-50 on Chest X-Ray Pneumonia dataset
"""

import os
import argparse
import time
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from metrics import evaluate_model, plot_training_curves
from visualize import show_sample_images


def get_transforms():
    """Return train/val/test image transforms."""
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    return train_transforms, val_transforms


def load_data(data_dir, batch_size=32):
    """Load Kaggle chest X-ray dataset splits."""
    train_tf, val_tf = get_transforms()

    train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    val_dataset   = datasets.ImageFolder(os.path.join(data_dir, "val"),   transform=val_tf)
    test_dataset  = datasets.ImageFolder(os.path.join(data_dir, "test"),  transform=val_tf)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    class_names = train_dataset.classes
    print(f"  Classes : {class_names}")
    print(f"  Train   : {len(train_dataset)} images")
    print(f"  Val     : {len(val_dataset)} images")
    print(f"  Test    : {len(test_dataset)} images")

    return train_loader, val_loader, test_loader, class_names


def build_model(num_classes=2, freeze_backbone=True):
    """Load pretrained ResNet-50 and replace the classifier head."""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace fully-connected head
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes)
    )
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return running_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return running_loss / total, correct / total


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*55}")
    print(f"  Chest X-Ray Pneumonia Classifier — Training")
    print(f"  Device : {device}")
    print(f"{'='*55}\n")

    # ── Data ──────────────────────────────────────────────────
    print("[1/4] Loading dataset ...")
    train_loader, val_loader, test_loader, class_names = load_data(
        args.data_dir, args.batch_size
    )
    show_sample_images(train_loader, class_names, save_path="outputs/sample_images.png")

    # ── Model ─────────────────────────────────────────────────
    print("\n[2/4] Building model (ResNet-50 pretrained) ...")
    model = build_model(num_classes=len(class_names), freeze_backbone=True).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=args.lr, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

    # ── Training loop ──────────────────────────────────────────
    print(f"\n[3/4] Training for {args.epochs} epochs ...")
    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # Phase 1: freeze backbone; Phase 2: unfreeze all
        if epoch == args.unfreeze_epoch:
            print(f"\n  >> Epoch {epoch}: Unfreezing full backbone for fine-tuning ...")
            for param in model.parameters():
                param.requires_grad = True
            optimizer = optim.Adam(model.parameters(), lr=args.lr * 0.1, weight_decay=1e-4)
            scheduler = StepLR(optimizer, step_size=3, gamma=0.5)

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = validate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - t0
        print(f"  Epoch [{epoch:3d}/{args.epochs}]  "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}  |  "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  "
              f"({elapsed:.1f}s)")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, "checkpoints/best_model.pth")
            print(f"    ✓ Best model saved (val_acc={best_val_acc:.4f})")

    # ── Evaluation ────────────────────────────────────────────
    print(f"\n[4/4] Evaluating on test set ...")
    model.load_state_dict(torch.load("checkpoints/best_model.pth", map_location=device))
    evaluate_model(model, test_loader, class_names, device,
                   save_dir="outputs")
    plot_training_curves(history, save_path="outputs/training_curves.png")

    print(f"\n{'='*55}")
    print(f"  Training complete. Best Val Acc = {best_val_acc:.4f}")
    print(f"  Outputs saved to  ./outputs/")
    print(f"  Best model at     ./checkpoints/best_model.pth")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chest X-Ray Classifier Training")
    parser.add_argument("--data_dir",       type=str,   default="data/chest_xray")
    parser.add_argument("--batch_size",     type=int,   default=32)
    parser.add_argument("--epochs",         type=int,   default=15)
    parser.add_argument("--lr",             type=float, default=1e-3)
    parser.add_argument("--unfreeze_epoch", type=int,   default=6,
                        help="Epoch at which to unfreeze the backbone for full fine-tuning")
    args = parser.parse_args()
    train(args)
