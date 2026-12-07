# BRISC 2025 Brain MRI Classification

## 1. Project Overview

This FCIS Data Science project trains and compares two deep learning image classifiers for four-way classification of T1-weighted brain MRI slices:

- Glioma
- Meningioma
- Pituitary Tumor
- No Tumor

The project compares two approaches:

1. **Custom CNN (From Scratch):** A convolutional neural network designed and trained from scratch.
2. **EfficientNet-B0 (Transfer Learning):** An ImageNet-pretrained EfficientNet-B0 model fine-tuned for brain MRI classification.

The main objective is to evaluate the difference between training a CNN from scratch and leveraging transfer learning, using consistent preprocessing, validation, and test evaluation.

> **Disclaimer:** This is an educational classification project, not a medical diagnostic tool.

---

## 2. Dataset

The project uses the **BRISC 2025 Brain MRI Classification Dataset**.

**Dataset Source:** [BRISC 2025 on Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025)

### Dataset Summary

The dataset audit recorded a total of 6,000 images:

| Split | Number of Images | Purpose |
|---|---:|---|
| Official Training Set | 5,000 | Training and validation |
| Official Test Set | 1,000 | Final evaluation |
| **Total** | **6,000** | |

The dataset contains four classes:

1. `glioma`
2. `meningioma`
3. `pituitary`
4. `no_tumor`

### Data Splitting Strategy

The official 5,000-image training portion is divided into:

- **Training:** 4,000 images (80%)
- **Validation:** 1,000 images (20%)
- **Testing:** 1,000 official test images (held out)

The splitting process is stratified and duplicate-group-aware.

Near-duplicate groups are kept together to prevent related images from being distributed across training and validation.

### Duplicate-Aware Test Evaluation

In addition to evaluating the complete official test set, the project introduces a `test_clean` subset.

- Official test set: 1,000 images.
- Cross-split duplicate-flagged images: 326.
- Clean test subset: 674 images.

The `test_clean` subset excludes test images flagged as cross-split near-duplicates.

Both test results are reported to examine how flagged duplicate cases affect evaluation.

### Dataset Directory Structure

The downloader targets `dataset/brisc2025/`. If a dataset already exists under `data/brisc2025/`, the configuration reuses that copy.

Expected classification structure:

```text
brisc2025/
└── classification_task/
    ├── train/
    │   ├── glioma/
    │   ├── meningioma/
    │   ├── pituitary/
    │   └── no_tumor/
    │
    └── test/
        ├── glioma/
        ├── meningioma/
        ├── pituitary/
        └── no_tumor/
```

---

## 3. Preprocessing Pipeline

The preprocessing pipeline is designed to provide consistent inputs and reduce data leakage.

### 3.1 Dataset Audit

The audit process:

- Checks image readability.
- Records image metadata.
- Identifies exact duplicates.
- Identifies near-duplicate image pairs.
- Generates audit reports and CSV files.

### 3.2 Train / Validation / Test Splitting

`02_preprocess.py` performs a reproducible, stratified, duplicate-group-aware 80/20 split of the official training portion.

The official test set remains completely separate from training and validation.

### 3.3 Image Preprocessing

All images undergo the following transformations:

1. Convert images to three channels (RGB).
2. Resize to 224 × 224 pixels.
3. Convert images into PyTorch tensors.
4. Normalize using ImageNet mean and standard deviation.

### 3.4 Data Augmentation

Training images receive conservative augmentation:

- Random rotation up to 10°.
- Random horizontal flipping.
- Small random resized crops.
- Brightness and contrast adjustments.

Validation and test images use deterministic resizing and normalization without augmentation.

### 3.5 Class Imbalance Handling

Class weights are calculated from training labels when the class imbalance ratio exceeds the configured threshold.

This helps reduce potential bias toward more frequent classes.

---

## 4. Models and Architectures

The project compares two main deep learning approaches.

### 4.1 Custom CNN (From Scratch)

**Implementation:** `src/models/custom_cnn.py`

The custom CNN is built using convolutional blocks containing:

- Two 3 × 3 convolutional layers.
- Batch Normalization.
- ReLU activation.
- Max Pooling.

Three model variants are available:

| Model | Description |
|---|---|
| `cnn_v1` | Baseline custom CNN architecture. |
| `cnn_v2` | Improved CNN with spatial dropout in feature blocks and dropout in the classifier. |
| `cnn_lstm` | CNN architecture with a bidirectional LSTM classification head. |

**Default model:** `cnn_v2`

The improved architecture uses dropout regularization to reduce overfitting and improve generalization.

### 4.2 EfficientNet-B0 (Transfer Learning)

**Implementation:** `src/models/pretrained_efficientnet.py`

The second approach uses ImageNet-pretrained EfficientNet-B0 from `torchvision`.

Key implementation details:

- Loads ImageNet-pretrained EfficientNet-B0 weights.
- Replaces the original ImageNet classifier with a four-class linear classification layer.
- Increases classifier dropout to 0.3.
- Fine-tunes the feature extractor using a lower learning rate than the newly initialized classifier head.

EfficientNet-B0 was selected as a compact and computationally efficient transfer-learning architecture suitable for this classification task and dataset size.

---

## 5. Training Strategy

Both training scripts use similar optimization and regularization techniques.

### Common Training Techniques

- **Optimizer:** AdamW.
- **Weight Decay:** Used for regularization.
- **Early Stopping:** Stops training when validation performance stops improving.
- **Data Augmentation:** Applied only to training images.
- **Dropout:** Helps reduce overfitting.
- **Checkpoint Saving:** Saves the best-performing model.

### Learning Rate Scheduling

The two models use different scheduling strategies:

| Model | Scheduler | Monitoring Metric |
|---|---|---|
| Custom CNN | ReduceLROnPlateau | Validation Macro-F1 |
| EfficientNet-B0 | ReduceLROnPlateau | Validation Loss |

The best model checkpoints are selected using their respective validation criteria:

- Custom CNN: Best validation Macro-F1.
- EfficientNet-B0: Best validation loss.

---

## 6. Project Structure

```text
DataSciencProject2027/
│
├── 00_download_data.py
├── 01_eda.py
├── 02_preprocess.py
├── 03_train.py
├── 03_train_pretrained.py
│
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── audit_summary.json
│   ├── metadata_audit.csv
│   ├── near_duplicate_pairs.csv
│   ├── splits.csv
│   │
│   └── brisc2025/
│       └── classification_task/
│           ├── train/
│           └── test/
│
├── figures/
│
├── src/
│   ├── data.py
│   ├── evaluation.py
│   ├── transforms.py
│   ├── utils.py
│   │
│   └── models/
│       ├── custom_cnn.py
│       └── pretrained_efficientnet.py
│
├── models/
│   └── <model checkpoints created during training>
│
└── results/
    └── <training histories and evaluation metrics>
```

---

## 7. File Descriptions

### Root Files

| File | Description |
|---|---|
| `00_download_data.py` | Downloads BRISC 2025 when needed and validates the classification directory and per-class image counts. |
| `01_eda.py` | Audits images and metadata, identifies exact and near duplicates, generates audit reports and exploratory figures. |
| `02_preprocess.py` | Creates the train/validation/test split manifest, groups duplicates, checks training batches, and generates augmentation previews. |
| `03_train.py` | Trains a selected custom CNN model (`cnn_v1`, `cnn_v2`, or `cnn_lstm`) and evaluates its performance. |
| `03_train_pretrained.py` | Fine-tunes and evaluates ImageNet-pretrained EfficientNet-B0. |
| `config.py` | Centralizes dataset paths, output paths, class names, random seeds, image dimensions, normalization, and data loader settings. |
| `requirements.txt` | Lists the Python dependencies required to run the project. |
| `README.md` | Documents the project, workflow, architectures, setup, and experimental results. |
| `.gitignore` | Excludes virtual environments, downloaded datasets, Python caches, and model checkpoints from Git. |

### Source Modules

| File | Description |
|---|---|
| `src/data.py` | Defines the BRISC PyTorch dataset, optional class weights, and train, validation, test, and duplicate-clean test loaders. |
| `src/transforms.py` | Defines shared training augmentation and deterministic evaluation preprocessing. |
| `src/evaluation.py` | Calculates accuracy, macro/weighted precision, recall, F1-score, classification reports, and confusion matrices. |
| `src/utils.py` | Provides random seed configuration, device selection, output directory management, and dataset filename helpers. |
| `src/models/custom_cnn.py` | Implements CNN building blocks, CNN and CNN-LSTM architectures, model factory, and parameter counting. |
| `src/models/pretrained_efficientnet.py` | Creates EfficientNet-B0 with optional ImageNet weights and a regularized classifier adapted to four classes. |

### Generated Files

| File / Directory | Description |
|---|---|
| `data/metadata_audit.csv` | Image-level metadata and audit results. |
| `data/near_duplicate_pairs.csv` | Detected near-duplicate image pairs. |
| `data/audit_summary.json` | Summary of dataset audit statistics. |
| `data/splits.csv` | Image paths, labels, split assignments, duplicate groups, and cross-split duplicate flags. |
| `figures/` | Exploratory analysis, augmentation previews, and evaluation plots. |
| `models/` | Best model checkpoints generated during training. |
| `results/` | Training histories and validation/test evaluation metrics in JSON format. |

---

## 8. Installation and Setup

### Requirements

Python and the packages declared in `requirements.txt` are required.

Install dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

### Step 1: Download the Dataset

```powershell
python 00_download_data.py
```

### Step 2: Perform Exploratory Data Analysis

```powershell
python 01_eda.py
```

This stage audits the dataset, identifies duplicates, and generates exploratory analysis outputs.

### Step 3: Preprocess the Dataset

```powershell
python 02_preprocess.py
```

This stage generates the reproducible train/validation/test split manifest and checks the preprocessing pipeline.

### Step 4: Train the Custom CNN

To train the default improved CNN:

```powershell
python 03_train.py --model cnn_v2
```

Available model options:

```powershell
python 03_train.py --model cnn_v1
python 03_train.py --model cnn_v2
python 03_train.py --model cnn_lstm
```

### Step 5: Train EfficientNet-B0

```powershell
python 03_train_pretrained.py
```

Both training scripts save their best checkpoints and evaluation results.

---

## 9. Experimental Results

The following table compares the custom CNN (`cnn_v2`) against ImageNet-pretrained EfficientNet-B0 across three evaluation splits.

### 9.1 Overall Performance Comparison

| Model | Evaluation Split | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted Precision | Weighted Recall | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | Validation | 93.40% | 0.9365 | 0.9327 | 0.9340 | 0.9343 | 0.9340 | 0.9335 |
| Custom CNN | Official Test | 86.90% | 0.8660 | 0.8838 | 0.8676 | 0.8770 | 0.8690 | 0.8670 |
| Custom CNN | Test Clean | 88.43% | 0.8894 | 0.8883 | 0.8845 | 0.8918 | 0.8843 | 0.8831 |
| EfficientNet-B0 | Validation | 99.70% | 0.9969 | 0.9973 | 0.9971 | 0.9970 | 0.9970 | 0.9970 |
| EfficientNet-B0 | Official Test | 99.50% | 0.9945 | 0.9959 | 0.9952 | 0.9950 | 0.9950 | 0.9950 |
| EfficientNet-B0 | Test Clean | 99.41% | 0.9940 | 0.9941 | 0.9941 | 0.9941 | 0.9941 | 0.9941 |

### 9.2 Validation Performance

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Custom CNN (`cnn_v2`) | 93.40% | 0.9340 |
| EfficientNet-B0 | 99.70% | 0.9971 |

### 9.3 Official Test Performance

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Custom CNN (`cnn_v2`) | 86.90% | 0.8676 |
| EfficientNet-B0 | 99.50% | 0.9952 |

EfficientNet-B0 also achieved an official test loss of **0.0162**.

### 9.4 Duplicate-Clean Test Performance

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Custom CNN (`cnn_v2`) | 88.43% | 0.8845 |
| EfficientNet-B0 | 99.41% | 0.9941 |

---

## 10. Key Findings

### 10.1 Transfer Learning Advantage

EfficientNet-B0 significantly outperformed the custom CNN.

On the official test set:

- EfficientNet-B0 accuracy: **99.50%**
- Custom CNN accuracy: **86.90%**
- Absolute accuracy difference: **+12.60 percentage points**

This demonstrates the substantial advantage of using pretrained feature representations for this particular classification task.

### 10.2 Performance on the Duplicate-Clean Test Set

EfficientNet-B0 maintained **99.41% accuracy** on the 674-image duplicate-clean test subset.

Its performance remained close to the complete official test result:

- Official test accuracy: 99.50%.
- Duplicate-clean test accuracy: 99.41%.

This indicates that the model's high performance was not limited to the flagged cross-split duplicate cases.

However, removing flagged duplicates alone does not establish complete independence or rule out every possible form of dataset leakage.

### 10.3 Per-Class Performance

EfficientNet-B0 achieved strong F1-scores across all four classes:

| Class | F1-Score |
|---|---:|
| Glioma | 0.9941 |
| Meningioma | 0.9934 |
| Pituitary | 0.9967 |
| No Tumor | 0.9964 |

The custom CNN experienced more difficulty distinguishing certain classes, particularly meningioma, where its F1-score was **0.7889**.

### 10.4 General Observations

The experiments highlight several important findings:

1. Transfer learning can substantially improve image classification performance.
2. Pretrained EfficientNet-B0 outperformed the custom CNN across all three evaluation splits.
3. Duplicate-aware splitting and separate test evaluation provide a more informative assessment of generalization.
4. Macro-F1 is useful for evaluating performance across multiple classes rather than relying on accuracy alone.
5. A custom CNN remains a useful educational baseline for understanding convolutional neural networks and comparing architectures.

---

## 11. Model Outputs

### Custom CNN (`cnn_v2`)

| Output | Path |
|---|---|
| Best Model Checkpoint | `models/cnn_v2_best.pth` |
| Metrics and Training History | `results/cnn_v2_metrics.json` |

### EfficientNet-B0

| Output | Path |
|---|---|
| Best Model Checkpoint | `models/pretrained_efficientnet_b0.pth` |
| Metrics and Training History | `results/pretrained_efficientnet_b0_metrics.json` |

### Evaluation Figures

The project generates confusion matrices for:

- Validation set.
- Official test set.
- Duplicate-clean test set.

These figures are saved under:

```text
figures/
```

---

## 12. Conclusion

This project demonstrates a practical comparison between a convolutional neural network trained from scratch and a pretrained EfficientNet-B0 model using transfer learning for four-class brain MRI classification.

The custom CNN provides a useful baseline for understanding CNN architecture design, feature extraction, and model training.

EfficientNet-B0 achieved significantly stronger results, reaching **99.50% accuracy on the official test set** and **99.41% on the duplicate-clean test subset**.

Overall, the experiments demonstrate the effectiveness of transfer learning for this dataset while emphasizing the importance of careful preprocessing, duplicate-aware splitting, consistent evaluation, and class-level performance analysis.

**Project Type:** Educational Data Science / Deep Learning Project  
**Framework:** PyTorch  
**Dataset:** BRISC 2025  
**Task:** Four-Class Brain MRI Image Classification  
**Models:** Custom CNN and EfficientNet-B0  
**Evaluation Metrics:** Accuracy, Precision, Recall, Macro-F1, Weighted-F1, and Confusion Matrix

---

*Note: All reported results are based on the project's current experimental outputs and should be interpreted within the scope and limitations of the BRISC 2025 dataset. High classification accuracy does not establish clinical validity or suitability for medical diagnosis.*
