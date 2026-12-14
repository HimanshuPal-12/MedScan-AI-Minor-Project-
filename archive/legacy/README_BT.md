# 🧠 Brain Tumor (BT) — 4-Class Classification

## Project Title
**Selective Medical Image Diagnosis Using Uncertainty-Aware Deep Learning for Safer Clinical Decision Support**

---

## 📋 Overview

This folder contains the complete pipeline for **Brain Tumor MRI** classification using **DenseNet121** with **MC Dropout** uncertainty estimation and **Selective Prediction**.

Unlike DR and CX which required binary conversion, Brain Tumor classification works exceptionally well with **all 4 original classes** (glioma, meningioma, notumor, pituitary), achieving **99.47% test accuracy** directly.

**Data Source:** Raw data from `C:\Minor Dataset\Brain Tumor\` (Training + Testing folders).

---

## 📁 Folder Structure

```
BT/
├── README.md                       ← This file
├── preprocess_bt.py                ← Step 1: Preprocessing (from raw data)
├── train_bt.py                     ← Step 2: DenseNet121 GPU training
├── mc_dropout_bt.py                ← Step 3: MC Dropout inference
├── threshold_analysis_bt.py        ← Step 4: Threshold analysis
├── DenseNet121_BT.pth              ← Trained model weights (~27 MB)
├── MC_results_BT.csv               ← MC Dropout results (1311 test samples)
├── coverage_accuracy_BT.png        ← Coverage vs Accuracy plot
└── processed_data_bt/              ← Preprocessed dataset (224×224)
    ├── train/
    │   ├── glioma/      ← 1123 images
    │   ├── meningioma/  ← 1139 images
    │   ├── notumor/     ← 1356 images
    │   └── pituitary/   ← 1239 images
    ├── val/
    │   ├── glioma/      ← 198 images
    │   ├── meningioma/  ← 200 images
    │   ├── notumor/     ← 239 images
    │   └── pituitary/   ← 218 images
    └── test/
        ├── glioma/      ← 300 images
        ├── meningioma/  ← 306 images
        ├── notumor/     ← 405 images
        └── pituitary/   ← 300 images
```

---

## 📝 Detailed File Descriptions

### 1. `preprocess_bt.py` — Data Preprocessing

**What it does:**
- Uses **raw data** from `C:\Minor Dataset\Brain Tumor\` (Training + Testing folders)
- Splits the Training folder (5712 images) into **train (85%)** and **val (15%)**
- Keeps the Testing folder (1311 images) as the **test set**
- Resizes all images to **224×224 pixels** (DenseNet121 input size)
- Converts to RGB format
- Maintains all **4 original classes**: glioma, meningioma, notumor, pituitary

**Why raw data instead of processed:** Raw data has more images (7023 total vs 5712 in processed), giving the model more training examples.

**Dataset distribution:**
| Class | Train | Val | Test |
|---|---|---|---|
| glioma | 1123 | 198 | 300 |
| meningioma | 1139 | 200 | 306 |
| notumor | 1356 | 239 | 405 |
| pituitary | 1239 | 218 | 300 |
| **Total** | **4857** | **855** | **1311** |

---

### 2. `train_bt.py` — Model Training

**What it does:**
- Trains DenseNet121 (pretrained on ImageNet) for 4-class brain tumor classification
- Uses **GPU (CUDA)** — NVIDIA RTX 4050

**Training configuration:**
- All layers unfrozen (full fine-tuning)
- Data augmentation: RandomHorizontalFlip, RandomVerticalFlip, RandomRotation(15°), ColorJitter
- ImageNet normalization: `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`
- Weighted CrossEntropyLoss
- Adam optimizer (LR: 1e-4)
- ReduceLROnPlateau (factor=0.5, patience=3)
- 25 epochs, saves best model on validation accuracy

**Training results (key epochs):**
| Epoch | Train Acc | Val Acc | LR | Notes |
|---|---|---|---|---|
| 1 | 88.74% | 95.56% | 0.000100 | Best saved |
| 2 | 96.21% | 97.78% | 0.000100 | Best saved |
| 5 | 98.37% | 98.60% | 0.000100 | Best saved |
| 9 | 98.97% | 99.06% | 0.000100 | Best saved |
| 13 | 99.36% | 99.30% | 0.000100 | Best saved |
| **19** | **99.81%** | **99.65%** | **0.000050** | **FINAL BEST** |
| 25 | 99.81% | 99.42% | 0.000025 | Training completed |

**Output:** `DenseNet121_BT.pth` (~27 MB)

---

### 3. `mc_dropout_bt.py` — MC Dropout Uncertainty Estimation

**What it does:**
- Loads trained model, adds Dropout(0.5) before classifier
- Remaps weights: `classifier.X` → `base.classifier.1.X`
- Keeps BatchNorm in eval mode, enables only Dropout layers
- T=20 forward passes per test image
- Computes mean prediction + uncertainty (variance)

**Output:** `MC_results_BT.csv` + `coverage_accuracy_BT.png`

---

### 4. `threshold_analysis_bt.py` — Selective Prediction Analysis

**What it does:**
- Sweeps multiple uncertainty thresholds
- Finds optimal threshold for highest coverage at 95%+ accuracy

---

## 📊 Results

### Training & Test Results
| Metric | Value |
|---|---|
| Best Validation Accuracy | **99.65%** |
| Test Accuracy | **99.47%** |
| MC Dropout Accuracy | **99.47%** |

### Class-wise Accuracy
| Class | Accuracy | Correct / Total |
|---|---|---|
| glioma | 99.67% | 299/300 |
| meningioma | 99.02% | 303/306 |
| notumor | 99.51% | 403/405 |
| pituitary | 99.67% | 299/300 |

### Selective Prediction Results

| Coverage | Samples Accepted | Selective Accuracy |
|---|---|---|
| **100%** | 1311 | **99.47%** ✅ |
| **99.16%** | 1300 | **99.69%** ✅ |
| **97.41%** | 1277 | **99.84%** ✅ |
| **90%** | 1180 | **100.00%** ✅ |
| **80%** | 1049 | **100.00%** ✅ |
| **70%** | 917 | **100.00%** ✅ |

---

## ⭐ Key Highlights

1. **99.47% test accuracy at 100% coverage** — massively exceeds the 95% target without rejecting any samples
2. **100% selective accuracy at 90% coverage** — every accepted prediction is correct when rejecting just 10% of uncertain cases
3. **4-class classification** maintained (no need for binary conversion) — glioma, meningioma, notumor, pituitary all classified correctly
4. **99.65% best validation accuracy** — no overfitting, consistent across epochs
5. **Raw data used** — more training images (4857) than the processed dataset (3996), contributing to better generalization
6. Only **7 misclassified samples** out of 1311 test images — MC Dropout correctly identifies them as high-uncertainty

---

## 🛠️ Technical Details

| Parameter | Value |
|---|---|
| **Model** | DenseNet121 (pretrained ImageNet) |
| **Input Size** | 224 × 224 × 3 (RGB) |
| **Framework** | PyTorch 2.11.0+cu128 |
| **GPU** | NVIDIA GeForce RTX 4050 Laptop GPU |
| **Dataset** | Brain Tumor MRI (Kaggle) |
| **Total Images** | 7023 (Train: 4857, Val: 855, Test: 1311) |
| **Classes** | 4 (glioma, meningioma, notumor, pituitary) |
| **MC Dropout Passes** | T = 20 |
| **Dropout Rate** | p = 0.5 |
| **Epochs** | 25 |

---

## 🖥️ Frontend Integration

This model is integrated into the **MedScan AI** Streamlit web application located at `C:\Minor Dataset\frontend\`.

### Image Type Validation
- Brain MRI images are detected as **BT** by a trained **GradientBoosting classifier** using 24 structural + color features
- Key distinguishing features: bright center with dark corners (circular region analysis), low edge density compared to X-rays
- Chest X-Ray, fundus, and histopathology images are blocked with a mismatch warning
- Validation accuracy for BT: **99%+ precision and recall** across 1,311 test images

### Grad-CAM Visual Explanation
- Hooks into `denseblock4` of DenseNet121 to generate class-activation heatmaps
- Shows which brain regions influenced the tumor classification
- Overlaid on the original MRI with JET colormap (alpha=0.45)

### PDF Diagnostic Report
The downloadable PDF includes:
- Patient details (Name, Age, Gender)
- Predicted Class (Glioma / Meningioma / No Tumor / Pituitary)
- Confidence %, Uncertainty score, Decision (Accept / Refer)
- Side-by-side Original MRI and Grad-CAM heatmap
- Clinical explanation of findings

---

## 📌 Process Flow

```
User selects "Brain MRI" scan type
    → Image validated: ML classifier detects BT (Brain MRI) — other image types rejected
    → System loads DenseNet121_BT.pth
    → Image preprocessed: Resize(224×224) → ToTensor → Normalize(ImageNet)
    → 20 forward passes with MC Dropout (p=0.5)
    → Compute mean prediction + uncertainty (variance)
    → Grad-CAM heatmap generated on denseblock4
    → IF uncertainty ≤ threshold → Output: "glioma/meningioma/notumor/pituitary" + confidence
    → ELSE → Output: "Refer to medical expert"
    → User fills patient details → Downloads PDF report
```
