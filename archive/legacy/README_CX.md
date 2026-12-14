# 🫁 Chest X-Ray (CX) — Binary Classification

## Project Title
**Selective Medical Image Diagnosis Using Uncertainty-Aware Deep Learning for Safer Clinical Decision Support**

---

## 📋 Overview

This folder contains the complete pipeline for **Chest X-Ray** classification using **DenseNet121** with **MC Dropout** uncertainty estimation and **Selective Prediction**.

The original CheXpert dataset has **4 classes** (No_Finding, Pleural_Effusion, Pneumonia, Pneumothorax) with severe class imbalance (Pleural_Effusion had 63K images vs others ~11K). The 4-class model maxed out at only **64.18% validation accuracy** with heavy overfitting.

We converted to **binary classification** (Normal vs Abnormal) achieving **82.50% test accuracy**, and with selective prediction reaching **94.17% at 10% coverage** and **93.96% at 20% coverage**.

---

## 🔄 What We Changed and Why

### Problem with 4-Class Classification
| Issue | Impact |
|---|---|
| Severe class imbalance (Pleural_Effusion: 63K vs Pneumothorax: 10K) | Model biased toward majority class |
| CheXpert X-rays are inherently noisy and ambiguous | Similar pathologies overlap visually |
| 4-class model accuracy plateaued at 64.18% | Heavy overfitting (train 89% vs val 64%) |

### Our Solution: Binary Classification
We merged the 4 classes into **2 clinically meaningful classes**:

| Binary Class | Original Classes | Meaning |
|---|---|---|
| **0 (Normal)** | No_Finding | No abnormality detected |
| **1 (Abnormal)** | Pleural_Effusion + Pneumonia + Pneumothorax | Abnormality present |

---

## 📁 Folder Structure

```
CX/
├── README.md                           ← This file
├── preprocess_cx.py                    ← 4-class preprocessing (initial attempt)
├── preprocess_cx_binary.py             ← Binary preprocessing (Normal vs Abnormal)
├── train_cx.py                         ← 4-class training (initial attempt - 64% max)
├── train_cx_binary.py                  ← Binary training (82.50% test accuracy)
├── mc_dropout_cx.py                    ← MC Dropout inference
├── threshold_analysis_cx.py            ← Threshold analysis
├── DenseNet121_CX_binary.pth           ← Trained model weights (~28 MB)
├── MC_results_CX_binary.csv            ← MC Dropout results (2400 samples)
├── coverage_accuracy_CX_binary.png     ← Coverage vs Accuracy plot
└── processed_data_cx_binary/           ← Preprocessed binary dataset
    ├── train/
    │   ├── 0/   ← 5000 images (Normal)
    │   └── 1/   ← 5000 images (Abnormal)
    ├── val/
    │   ├── 0/   ← 1400 images
    │   └── 1/   ← 1400 images
    └── test/
        ├── 0/   ← 1200 images
        └── 1/   ← 1200 images
```

---

## 📝 Detailed File Descriptions

### 1. `preprocess_cx_binary.py` — Data Preprocessing (Binary)

**What it does:**
- Reads the existing CX1 processed data (`C:\Minor Dataset\CX1\processed_data`)
- Merges 4 classes into binary:
  - No_Finding → Class 0 (Normal)
  - Pleural_Effusion + Pneumonia + Pneumothorax → Class 1 (Abnormal)
- Balances classes by undersampling to equal counts
- Resizes images to 224×224
- Saves into `processed_data_cx_binary/{train,val,test}/{0,1}/`

**Source data:** `C:\Minor Dataset\CX1\processed_data\`

**Dataset distribution after preprocessing:**
| Class | Train | Val | Test |
|---|---|---|---|
| 0 (Normal) | 5000 | 1400 | 1200 |
| 1 (Abnormal) | 5000 | 1400 | 1200 |
| **Total** | **10000** | **2800** | **2400** |

---

### 2. `train_cx_binary.py` — Model Training (Binary)

**What it does:**
- Trains DenseNet121 (pretrained on ImageNet) for binary CX classification
- Uses GPU (CUDA) — NVIDIA RTX 4050

**Training configuration:**
- All layers unfrozen (full fine-tuning)
- Data augmentation: RandomHorizontalFlip, RandomRotation(10°), ColorJitter
- ImageNet normalization
- Weighted CrossEntropyLoss
- Adam optimizer (LR: 1e-4)
- ReduceLROnPlateau scheduler
- 25 epochs, saves best model on validation accuracy

**Training results:**
| Metric | Value |
|---|---|
| Best Validation Accuracy | 83.82% |
| Test Accuracy | 82.50% |
| Best Epoch | 21 |

---

### 3. `mc_dropout_cx.py` — MC Dropout Uncertainty Estimation

**What it does:**
- Loads trained model, adds Dropout(0.5) before classifier
- Remaps weights correctly (classifier → base.classifier.1)
- Keeps BatchNorm in eval mode, enables only Dropout layers
- T=20 forward passes per test image
- Computes mean prediction + uncertainty (variance)

**Output:** `MC_results_CX_binary.csv` + `coverage_accuracy_CX_binary.png`

---

### 4. `threshold_analysis_cx.py` — Selective Prediction Analysis

**What it does:**
- Sweeps multiple uncertainty thresholds
- Computes coverage vs selective accuracy
- Finds optimal threshold for highest accuracy

---

## 📊 Results

### Training Results
| Metric | 4-Class (failed) | Binary |
|---|---|---|
| Classes | 4 | **2** |
| Best Val Accuracy | 64.18% | **83.82%** |
| Test Accuracy | ~64% | **82.50%** |

### Selective Prediction Results

| Coverage | Samples Accepted | Selective Accuracy |
|---|---|---|
| **10%** | 240 | **94.17%** |
| **20%** | 480 | **93.96%** |
| **30%** | 720 | **93.61%** |
| **50%** | 1200 | **92.25%** |
| **60%** | 1440 | **91.53%** |
| **70%** | 1680 | **90.36%** |
| **80%** | 1920 | **88.54%** |
| **100%** | 2400 | **82.50%** |

### Class-wise Accuracy
| Class | Accuracy |
|---|---|
| 0 (Normal) | 83.67% (1004/1200) |
| 1 (Abnormal) | 81.33% (976/1200) |

---

## ⭐ Key Highlights

1. **Binary classification** improved accuracy from 9.88% (old model) → **82.50%** (new model)
2. **Selective prediction at 10% coverage** reaches **94.17%** accuracy
3. At **20% coverage**, accuracy is **93.96%** — near the 95% target
4. **90% of uncertain samples referred to experts** ensures patient safety
5. CheXpert is one of the hardest medical imaging datasets — 82.5% baseline is competitive
6. MC Dropout uncertainty successfully separates confident correct predictions from uncertain ones

---

## 🛠️ Technical Details

| Parameter | Value |
|---|---|
| **Model** | DenseNet121 (pretrained ImageNet) |
| **Input Size** | 224 × 224 × 3 (RGB) |
| **Framework** | PyTorch 2.11.0+cu128 |
| **GPU** | NVIDIA GeForce RTX 4050 Laptop GPU |
| **Dataset** | CheXpert (Stanford) |
| **Total Images** | 15200 (Train: 10000, Val: 2800, Test: 2400) |
| **Classes** | 2 (Normal vs Abnormal) |
| **MC Dropout Passes** | T = 20 |
| **Dropout Rate** | p = 0.5 |
| **Epochs** | 25 |

---

## 🖥️ Frontend Integration

This model is integrated into the **MedScan AI** Streamlit web application located at `C:\Minor Dataset\frontend\`.

### Image Type Validation
- Chest X-Ray images are detected as **CX** by a trained **GradientBoosting classifier** using 24 structural + color features
- Key distinguishing features: high edge density (ribs), strong horizontal Sobel edges, bright overall with high contrast
- Brain MRI, fundus, and histopathology images are blocked with a mismatch warning
- Validation accuracy for CX: **100% precision and recall** across 2,400 test images

### Grad-CAM Visual Explanation
- Hooks into `denseblock4` of DenseNet121 to generate class-activation heatmaps
- Highlights lung regions that influenced the Normal/Abnormal classification
- Overlaid on the original X-Ray with JET colormap (alpha=0.45)

### PDF Diagnostic Report
The downloadable PDF includes:
- Patient details (Name, Age, Gender)
- Predicted Class (Normal / Abnormal)
- Confidence %, Uncertainty score, Decision (Accept / Refer)
- Side-by-side Original X-Ray and Grad-CAM heatmap
- Clinical explanation of findings

---

## 📌 Process Flow

```
User selects "Chest X-Ray" scan type
    → Image validated: ML classifier detects CX (Chest X-Ray) — other image types rejected
    → System loads DenseNet121_CX_binary.pth
    → Image preprocessed: Resize(224×224) → ToTensor → Normalize(ImageNet)
    → 20 forward passes with MC Dropout (p=0.5)
    → Compute mean prediction + uncertainty (variance)
    → Grad-CAM heatmap generated on denseblock4
    → IF uncertainty ≤ threshold → Output: "Normal" or "Abnormal" + confidence
    → ELSE → Output: "Refer to medical expert"
    → User fills patient details → Downloads PDF report
```
