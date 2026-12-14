# 🔬 Breast Cancer (BC) — Binary Classification

## Project Title
**Selective Medical Image Diagnosis Using Uncertainty-Aware Deep Learning for Safer Clinical Decision Support**

---

## 📋 Overview

This folder contains the complete pipeline for **Breast Cancer (IDC) Histopathology** classification using **DenseNet121** with **MC Dropout** uncertainty estimation and **Selective Prediction**.

The dataset is already binary — **0 (Non-IDC / Normal)** vs **1 (IDC / Invasive Ductal Carcinoma)**. The original data was severely imbalanced (139K vs 55K), so we balanced it by undersampling.

**Test Accuracy: 88.20%** | **Selective Accuracy: 95.18% at 73.37% coverage** ✅

**Data Source:** Processed data from `C:\Minor Dataset\BC1\processed_data\`

---

## 📁 Folder Structure

```
BC/
├── README.md                       ← This file
├── preprocess_bc.py                ← Step 1: Balanced preprocessing
├── train_bc.py                     ← Step 2: DenseNet121 GPU training
├── mc_dropout_bc.py                ← Step 3: MC Dropout inference
├── threshold_analysis_bc.py        ← Step 4: Threshold analysis
├── DenseNet121_BC.pth              ← Trained model weights (~27 MB)
├── MC_results_BC.csv               ← MC Dropout results (3000 test samples)
├── coverage_accuracy_BC.png        ← Coverage vs Accuracy plot
└── processed_data_bc/              ← Preprocessed balanced dataset
    ├── train/
    │   ├── 0/   ← 5000 images (Non-IDC)
    │   └── 1/   ← 5000 images (IDC)
    ├── val/
    │   ├── 0/   ← 1500 images
    │   └── 1/   ← 1500 images
    └── test/
        ├── 0/   ← 1500 images
        └── 1/   ← 1500 images
```

---

## 📝 Detailed File Descriptions

### 1. `preprocess_bc.py` — Data Preprocessing

**What it does:**
- Reads processed data from `C:\Minor Dataset\BC1\processed_data\` (already binary: 0 vs 1)
- Balances classes by undersampling majority class (Non-IDC had 139K vs IDC 55K)
- Resizes all images to **224×224 pixels**
- Converts to RGB format

**Dataset distribution:**
| Class | Original Train | Balanced Train | Val | Test |
|---|---|---|---|---|
| 0 (Non-IDC) | 139,116 | **5,000** | 1,500 | 1,500 |
| 1 (IDC) | 55,150 | **5,000** | 1,500 | 1,500 |
| **Total** | 194,266 | **10,000** | **3,000** | **3,000** |

---

### 2. `train_bc.py` — Model Training

**What it does:**
- Trains DenseNet121 (pretrained ImageNet) for binary IDC classification
- Uses **GPU (CUDA)** — NVIDIA RTX 4050

**Training configuration:**
- All layers unfrozen (full fine-tuning)
- Data augmentation: RandomHorizontalFlip, RandomVerticalFlip, RandomRotation(15°), ColorJitter
- ImageNet normalization
- Weighted CrossEntropyLoss
- Adam optimizer (LR: 1e-4), ReduceLROnPlateau
- 25 epochs, saves best model

**Training results:**
| Metric | Value |
|---|---|
| Best Validation Accuracy | **89.77%** (Epoch 6) |
| Test Accuracy | **88.33%** |

---

### 3. `mc_dropout_bc.py` — MC Dropout Uncertainty Estimation

**What it does:**
- Loads trained model, adds Dropout(0.5) before classifier
- Remaps weights correctly
- BatchNorm eval, Dropout train
- T=20 forward passes per image

**Output:** `MC_results_BC.csv` + `coverage_accuracy_BC.png`

---

### 4. `threshold_analysis_bc.py` — Selective Prediction Analysis

Sweeps thresholds, finds optimal for 95%+ selective accuracy.

---

## 📊 Results

### Selective Prediction Results

| Coverage | Samples Accepted | Selective Accuracy |
|---|---|---|
| **10%** | 300 | **100.00%** ✅ |
| **20%** | 600 | **99.67%** ✅ |
| **30%** | 900 | **99.22%** ✅ |
| **40%** | 1200 | **98.58%** ✅ |
| **50%** | 1500 | **97.80%** ✅ |
| **60%** | 1800 | **96.89%** ✅ |
| **73.37%** ⭐ | 2201 | **95.18%** ✅ |
| **80%** | 2400 | **93.67%** |
| **90%** | 2700 | **91.19%** |
| **100%** | 3000 | **88.20%** |

### Class-wise Accuracy
| Class | Accuracy | Correct / Total |
|---|---|---|
| 0 (Non-IDC) | 86.67% | 1300/1500 |
| 1 (IDC) | 89.73% | 1346/1500 |

---

## ⭐ Key Highlights

1. **95.18% selective accuracy at 73.37% coverage** — exceeds the 95% target ✅
2. **100% accuracy at 10% coverage** — most confident predictions are always correct
3. **97.80% at 50% coverage** — half the samples get near-perfect predictions
4. MC Dropout effectively separates confident correct from uncertain predictions
5. 799 uncertain samples (26.63%) referred to pathologists for expert review
6. Balanced dataset eliminates class bias (equal Non-IDC and IDC samples)

---

## 🛠️ Technical Details

| Parameter | Value |
|---|---|
| **Model** | DenseNet121 (pretrained ImageNet) |
| **Input Size** | 224 × 224 × 3 (RGB) |
| **Framework** | PyTorch 2.11.0+cu128 |
| **GPU** | NVIDIA GeForce RTX 4050 Laptop GPU |
| **Dataset** | IDC Breast Histopathology |
| **Total Images** | 16,000 (Train: 10K, Val: 3K, Test: 3K) |
| **Classes** | 2 (Non-IDC vs IDC) |
| **MC Dropout Passes** | T = 20, Dropout p = 0.5 |
| **Epochs** | 25 |

---

## 🖥️ Frontend Integration

This model is integrated into the **MedScan AI** Streamlit web application located at `C:\Minor Dataset\frontend\`.

### Image Type Validation
- Histopathology images are detected as **BC** by a trained **GradientBoosting classifier** using 24 structural + color features
- Key distinguishing features: high saturation with pink/purple dominant hue (hue ≥ 60), tissue-like texture patterns
- Brain MRI, Chest X-Ray, and fundus images are blocked with a mismatch warning
- Validation accuracy for BC: **100% precision and recall** across 3,000 test images

### Grad-CAM Visual Explanation
- Hooks into `denseblock4` of DenseNet121 to generate class-activation heatmaps
- Highlights cellular regions that influenced the IDC / Non-IDC classification
- Overlaid on the original histopathology slide with JET colormap (alpha=0.45)

### PDF Diagnostic Report
The downloadable PDF includes:
- Patient details (Name, Age, Gender)
- Predicted Class (Non-IDC / IDC)
- Confidence %, Uncertainty score, Decision (Accept / Refer)
- Side-by-side Original Slide and Grad-CAM heatmap
- Clinical explanation of findings

---

## 📌 Process Flow

```
User selects "Breast Histopathology" scan type
    → Image validated: ML classifier detects BC (Histopathology) — other image types rejected
    → System loads DenseNet121_BC.pth
    → Image preprocessed: Resize(224×224) → ToTensor → Normalize(ImageNet)
    → 20 forward passes with MC Dropout (p=0.5)
    → Compute mean prediction + uncertainty (variance)
    → Grad-CAM heatmap generated on denseblock4
    → IF uncertainty ≤ 0.004151 → Output: "Non-IDC" or "IDC" + confidence
    → ELSE → Output: "Refer to pathologist"
    → User fills patient details → Downloads PDF report
```
