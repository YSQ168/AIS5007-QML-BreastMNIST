# AIS 5007 Final Project: Quantum Machine Learning for Medical Image Classification (BreastMNIST)

Course project for **AIS 5007: Principles of Quantum Mechanics and Quantum Computation** (Problem 3).

## Overview

This repository investigates a hybrid quantum–classical **Variational Quantum Classifier (VQC)** for binary medical image classification on **BreastMNIST** from the [MedMNIST v2](https://medmnist.com/) benchmark.

- **Dataset**: `BreastMNIST` — $28 \times 28$ grayscale breast ultrasound images (784 pixels) with binary labels (`0`: malignant, `1`: normal/benign).
  - *Clinical positive class convention*: Because malignant lesions represent the minority class (~27%), we explicitly report the official MedMNIST label mapping and evaluate **malignant sensitivity (recall)**, **balanced accuracy**, **test accuracy**, and full **confusion matrices** on the complete official test split (156 images).
- **Preprocessing (Leakage-Free)**: Flatten & normalize pixel intensities to $[0, 1]$, fit 4-component PCA and angle scaling to $[0, \pi]$ strictly on a reproducible, class-balanced training subset, then transform the official test set with the training-fitted pipeline.
- **Quantum Models**: 4-qubit VQC implemented in PennyLane using $R_Y$ angle encoding, trainable $R_Y$ rotation layers, ring CNOT entangling gates (ensuring the measured qubit depends on all four input features), and Pauli-$Z$ expectation measurement $\langle Z_0 \rangle$ mapped to class probabilities:
  - **1-layer VQC**
  - **2-layer VQC**
- **Classical Baselines**:
  - **Logistic Regression** trained on the identical 4 PCA features and training subset
  - **Majority-class predictor** illustrating why raw accuracy is misleading on imbalanced medical datasets
- **Additional Course-Scoped Analyses**:
  - 4-component PCA reconstruction vs. original ultrasound images (visualizing 784 $\rightarrow$ 4 information loss)
  - 4-qubit quantum circuit diagrams (1-layer & 2-layer)
  - Multi-seed stability evaluation (mean $\pm$ std across fixed random seeds)
  - ROC curve and decision-threshold trade-off discussion (sensitivity vs. specificity)

## Repository Structure

```text
AIS5007-QML-BreastMNIST/
├── notebooks/          # Executable Jupyter Notebook (.ipynb) for full experiments
├── figures/            # Exported high-resolution plots for the report
├── report/             # LaTeX source (.tex) and compiled final PDF report
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
```

## Quick Setup

```bash
pip install -r requirements.txt
```

Launch Jupyter to view or re-run the experiment notebook (once added under `notebooks/`):

```bash
jupyter notebook
```

## Deliverables Checklist

- [ ] Part A: Theoretical explanations (PCA & angle encoding, VQC prediction/optimization, imbalanced medical metrics)
- [ ] Part B(a): BreastMNIST dataset exploration, official split counts, balanced training subset & leakage-free PCA pipeline
- [ ] Part B(b): 4-qubit 1-layer and 2-layer VQC implementation, training loss curves & circuit diagrams
- [ ] Part B(c): Logistic Regression & majority-class baselines with identical evaluation metrics and confusion matrices
- [ ] Part B(d): Visualization, PCA reconstruction analysis, multi-seed check & critical interpretation
- [ ] Final Report: Compiled English LaTeX PDF under `report/`

## References

1. J. Yang et al., "MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification," *Scientific Data* **10**, 41 (2023).
2. V. Bergholm et al., "PennyLane: Automatic differentiation of hybrid quantum-classical computations," arXiv:1811.04968 (2018).
3. M. Schuld and F. Petruccione, *Machine Learning with Quantum Computers*, Springer (2021).
