# MedScan AI project recovery

For the demo, follow [the frontend setup](../frontend/README.md). The application uses the four trained PyTorch models in New Training and the modality classifier in frontend. The raw and preprocessed training images are required for retraining and reproducing the original evaluation splits.

## What this archive contains

- [legacy](legacy) contains the first-generation preprocessing scripts, baseline training and analysis scripts, evaluation artifacts, and three PyTorch checkpoints from Removed Files.
- [minor-project](minor-project) contains the HDF5 and Keras baseline checkpoints, process flow, and technical diagrams from the separate Minor project folder.
- [research](research) contains the LaTeX source, bibliography, plots, and report generator from the Research Paper folder.

Archived scripts may rely on historical directory layouts and should be reviewed before use. In particular, cleanup.py and fix_paths.py were one-off local maintenance scripts.

## Dataset sources and retraining paths

| Modality | Source | Input expected by the current preprocessing script |
| --- | --- | --- |
| Breast histopathology | [IDC breast histopathology dataset](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images) | New Training/BC1/processed_data, produced by the archived BC preprocessing script |
| Brain tumor MRI | [Brain Tumor MRI dataset, version 1](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/1) | New Training/Brain Tumor/Training and New Training/Brain Tumor/Testing |
| Chest radiographs | [Stanford CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) | New Training/CX1/processed_data, produced by the archived CX preprocessing script |
| Diabetic retinopathy | [Kaggle APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) | New Training/DR1/raw_data/train.csv and New Training/DR1/raw_data/train_images |

Follow the upstream access and redistribution terms. Source links help retrieve the datasets. Preserve the local raw, processed, and legacy splits in a separate backup if exact restoration matters. The historical preprocessing scripts depend on directory enumeration order, so a fresh download and fixed seed can produce different splits.

When restoring the current processed splits from an exact backup, copy the contents of the four Processed Data directories into the following repository paths. Each should contain train, val, and test directories.

| Modality | Repository path |
| --- | --- |
| Breast histopathology | New Training/BC/processed_data_bc |
| Brain tumor MRI | New Training/BT/processed_data_bt |
| Chest radiographs | New Training/CX/processed_data_cx_binary |
| Diabetic retinopathy | New Training/DR/processed_data_dr_binary |

## Verified recovery for the original local folders

The raw brain tumor MRI folder matched Kaggle version 1 by relative path and SHA-256 for all 7,023 files. Extract that version to recover the original Training and Testing directories.

If keeping the original local dataset folders, two verified duplicate directories can be removed:

- `Removed Files/v1 Preprocessing - DR1/raw_data/train_images` duplicates all 3,662 images under `Removed Files/Raw Dataset - Diabetic Retinopathy/train_images`. Keep the separate `raw_data/train.csv` label file.
- `Removed Files/v1 Preprocessing - BT1/raw_data/Training` duplicates all 5,712 training images under `Removed Files/Raw Dataset - Brain Tumor/Training`.

The local research PDFs, Office drafts and templates, and dataset folders require a separate backup to recover those exact files.
