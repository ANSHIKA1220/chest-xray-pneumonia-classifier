"""
predict.py — Run inference on a single image or a folder of images
"""

import os
import argparse

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm


CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


def load_model(checkpoint_path, num_classes=2, device="cpu"):
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes)
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])


# ── Grad-CAM ──────────────────────────────────────────────────────────────────

class GradCAM:
    """Gradient-weighted Class Activation Mapping for ResNet."""

    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        target_layer = self.model.layer4[-1]

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        score = output[0, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam).squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, torch.softmax(output, dim=1)[0].detach().cpu().numpy()


# ── Core prediction ───────────────────────────────────────────────────────────

def predict_image(image_path, model, device, save_dir=None):
    """Predict a single image and optionally save Grad-CAM overlay."""
    image_pil = Image.open(image_path).convert("RGB")
    transform = get_transform()
    input_tensor = transform(image_pil).unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)

    grad_cam = GradCAM(model)
    cam, pred_idx, probs = grad_cam.generate(input_tensor)

    label      = CLASS_NAMES[pred_idx]
    confidence = probs[pred_idx] * 100

    # ── Overlay Grad-CAM on original image ──
    orig_np = np.array(image_pil.resize((224, 224)))
    cam_resized = cv2.resize(cam, (224, 224))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (0.55 * orig_np + 0.45 * heatmap).astype(np.uint8)

    # ── Plot ──
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle(f"Prediction: {label}  ({confidence:.1f}% confidence)", fontsize=14, fontweight="bold")

    axes[0].imshow(orig_np, cmap="gray")
    axes[0].set_title("Original X-Ray")
    axes[0].axis("off")

    axes[1].imshow(cam_resized, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    plt.tight_layout()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fname = os.path.splitext(os.path.basename(image_path))[0]
        out_path = os.path.join(save_dir, f"{fname}_gradcam.png")
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"  Saved  : {out_path}")
    else:
        plt.show()

    plt.close()
    return label, confidence, probs


def predict_folder(folder_path, model, device, save_dir="outputs/predictions"):
    """Run prediction on all images in a folder."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_files = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if os.path.splitext(f)[1].lower() in exts
    ]

    print(f"\nFound {len(image_files)} images in '{folder_path}'\n")
    results = []
    for img_path in image_files:
        label, conf, probs = predict_image(img_path, model, device, save_dir=save_dir)
        results.append({"file": os.path.basename(img_path), "label": label, "confidence": conf})
        print(f"  {os.path.basename(img_path):<40} → {label}  ({conf:.1f}%)")

    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chest X-Ray Inference + Grad-CAM")
    parser.add_argument("--image",      type=str, default=None,  help="Path to a single image")
    parser.add_argument("--folder",     type=str, default=None,  help="Path to folder of images")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth")
    parser.add_argument("--save_dir",   type=str, default="outputs/predictions")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = load_model(args.checkpoint, device=device)

    if args.image:
        label, conf, probs = predict_image(args.image, model, device, save_dir=args.save_dir)
        print(f"\nResult → {label} ({conf:.1f}%)")
        for i, name in enumerate(CLASS_NAMES):
            print(f"  {name}: {probs[i]*100:.2f}%")

    elif args.folder:
        predict_folder(args.folder, model, device, save_dir=args.save_dir)

    else:
        print("Please provide --image <path> or --folder <path>")
