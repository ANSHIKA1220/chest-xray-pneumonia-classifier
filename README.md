# Chest X-Ray Pneumonia Classifier

A medical image classification system that detects **Pneumonia from Chest X-Rays** using a fine-tuned **ResNet-50** pretrained on ImageNet. The project includes full training, evaluation, Grad-CAM visualization, and inference pipelines — running entirely on real Kaggle data.

---

## Project Structure

```
chest-xray-classifier/
│
├── train.py              # Main training script
├── predict.py            # Inference + Grad-CAM visualization
├── eda.py                # Exploratory Data Analysis
├── setup_data.py         # Kaggle dataset download helper
├── requirements.txt      # Python dependencies
│
├── utils/
│   ├── metrics.py        # Evaluation: accuracy, F1, AUC, confusion matrix, ROC
│   └── visualize.py      # Dataset visualization, CLAHE preprocessing
│
├── data/                 # (created after dataset download)
│   └── chest_xray/
│       ├── train/
│       ├── val/
│       └── test/
│
├── checkpoints/          # (created during training)
│   └── best_model.pth
│
└── outputs/              # (created during training / inference)
    ├── sample_images.png
    ├── training_curves.png
    ├── confusion_matrix.png
    ├── roc_curve.png
    ├── metrics.txt
    └── predictions/
```

---

## 📦 Dataset

**Chest X-Ray Images (Pneumonia)** — Paul Mooney, Kaggle  
🔗 https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

| Split | NORMAL | PNEUMONIA | Total |
|-------|--------|-----------|-------|
| Train | 1,341  | 3,875     | 5,216 |
| Val   | 8      | 8         | 16    |
| Test  | 234    | 390       | 624   |

The dataset contains front-view chest X-ray images labeled as **NORMAL** or **PNEUMONIA** (bacterial & viral).

---

## ⚙️ Environment Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/chest-xray-classifier.git
cd chest-xray-classifier
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> ✅ GPU recommended. CUDA-capable GPU will be auto-detected.  
> CPU training is supported but slower (~2–3× longer per epoch).

---

## 🔑 Kaggle API Setup

You need a free Kaggle account to download the dataset.

1. Log in at [https://www.kaggle.com](https://www.kaggle.com)
2. Go to **Account → API → Create New API Token**
3. Download `kaggle.json`
4. Place it in the correct location:

```bash
# Linux / macOS
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# Windows
mkdir %USERPROFILE%\.kaggle
move %USERPROFILE%\Downloads\kaggle.json %USERPROFILE%\.kaggle\kaggle.json
```

---

## 🚀 Running the Project

### Step 1 — Download the dataset

```bash
python setup_data.py
```

This downloads and organises the Kaggle dataset into `data/chest_xray/`.

---

### Step 2 — Exploratory Data Analysis (optional but recommended)

```bash
python eda.py --data_dir data/chest_xray --save_dir outputs/eda
```

Generates:
- Class distribution bar chart
- Pixel intensity histogram (NORMAL vs PNEUMONIA)
- Image size scatter plot
- Raw sample image grid

---

### Step 3 — Train the model

```bash
python train.py \
  --data_dir data/chest_xray \
  --epochs 8 \
  --batch_size 16 \
  --lr 1e-3 \
  --unfreeze_epoch 6
```

**What happens:**
- Epochs 1–5: Only the classification head is trained (backbone frozen)
- Epoch 6+: Full fine-tuning — entire ResNet-50 is unfrozen at a lower LR
- Best model saved to `checkpoints/best_model.pth`
- Evaluation metrics, confusion matrix, and ROC curve saved to `outputs/`

#### CLI Arguments

| Argument          | Default           | Description                                       |
|-------------------|-------------------|---------------------------------------------------|
| `--data_dir`      | `data/chest_xray` | Path to dataset root                              |
| `--batch_size`    | `16`              | Training batch size                               |
| `--epochs`        | `8`               | Total training epochs                             |
| `--lr`            | `1e-3`            | Initial learning rate                             |
| `--unfreeze_epoch`| `6`               | Epoch to unfreeze backbone for full fine-tuning   |

---

### Step 4 — Run inference

**Single image:**
```bash
python predict.py \
  --image data/chest_xray/test/PNEUMONIA/person99_bacteria_474.jpeg \
  --checkpoint checkpoints/best_model.pth \
  --save_dir outputs/predictions
```

**Entire folder:**
```bash
python predict.py \
  --folder data/chest_xray/test/PNEUMONIA \
  --checkpoint checkpoints/best_model.pth \
  --save_dir outputs/predictions
```

Each prediction generates a **Grad-CAM overlay** image showing which regions of the X-ray influenced the model's decision.

---

## 🧠 Model Architecture

```
ResNet-50 (pretrained ImageNet)
    └── Backbone (conv layers, BatchNorm, ReLU)
          └── fc → Dropout(0.4) → Linear(2048→256) → ReLU → Dropout(0.3) → Linear(256→2)
```

**Training Strategy:**
- Phase 1 (frozen backbone): Train only the new classifier head → fast convergence
- Phase 2 (unfrozen backbone): Fine-tune all layers at 10× lower LR → domain adaptation
- Optimiser: Adam + Weight Decay 1e-4
- Scheduler: StepLR (γ=0.5, step=5)
- Loss: CrossEntropyLoss

---

## 📊 Expected Results

| Metric              | Value  |
|---------------------|--------|
| Test Accuracy       | 87.02% |
| F1 Score (weighted) | 0.8687 |
| Precision           | 0.8698 |
| Recall              | 0.8702 |
| ROC-AUC             | 0.9440 |


*Results vary slightly by hardware and random seed.*

---
## 📉 Confusion Matrix

|                       | Pred NORMAL | Pred PNEUMONIA |
|-----------------------|------------|----------------|
| **Actual NORMAL**     | 183        | 51             |
| **Actual PNEUMONIA**  | 27         | 363            |

---

## 🔍 Observations

- Strong performance on Pneumonia detection (**Recall: 0.93**)
- Slight misclassification of NORMAL cases due to dataset imbalance
- Fine-tuning after epoch 6 improved performance
- Model generalizes well despite limited epochs

---



## 🗂️ Output Files

After a full run, `outputs/` contains:

| File                        | Description                             |
|-----------------------------|-----------------------------------------|
| `sample_images.png`         | Sample training images grid             |
| `training_curves.png`       | Loss & accuracy curves                  |
| `confusion_matrix.png`      | Test set confusion matrix               |
| `roc_curve.png`             | ROC curve with AUC score                |
| `metrics.txt`               | All evaluation metrics (text)           |
| `eda/class_distribution.png`| Per-split class counts                  |
| `eda/intensity_distribution.png` | Pixel intensity histogram          |
| `predictions/*.png`         | Grad-CAM overlay for each prediction   |

---

## 🔬 Key Concepts Demonstrated

- **Transfer Learning** — pretrained ResNet-50 adapted to medical imaging
- **Fine-Tuning Strategy** — staged unfreezing (head → full)
- **Data Augmentation** — random flip, rotation, colour jitter
- **Grad-CAM** — gradient-based saliency map for model interpretability
- **Evaluation** — confusion matrix, F1, precision, recall, ROC-AUC
- **OpenCV** — CLAHE contrast enhancement for X-ray preprocessing
- **Real Kaggle Dataset** — no synthetic data

---

## 🛠️ Troubleshooting

**`ModuleNotFoundError: No module named 'kaggle'`**
```bash
pip install kaggle
```

**`CUDA out of memory`**
```bash
# Reduce batch size
python train.py --batch_size 16
```

**`OSError: [Errno 28] No space left`**
The dataset is ~1.2 GB. Ensure you have at least 3 GB free.

**Dataset folder structure wrong:**  
The expected structure is `data/chest_xray/train/NORMAL/` and `data/chest_xray/train/PNEUMONIA/`.  
If your download extracted differently, rename folders to match.

---

## 📄 License

This project is for educational purposes. The dataset is licensed under  
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by Paul Mooney / Kaggle.
