# AIS 5007 Final Project: Four-Qubit Variational Quantum Classifiers on BreastMNIST

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">中文</a>
</p>

Course project for **AIS 5007: Principles of Quantum Mechanics and Quantum Computation** (Problem 3: Quantum Machine Learning for Medical Image Classification).

---

## Overview

This repository investigates 1-layer and 2-layer **4-qubit Variational Quantum Classifiers (VQCs)** on the naturally imbalanced **BreastMNIST** breast ultrasound dataset from [MedMNIST v2](https://medmnist.com/) ($28 \times 28$ grayscale images, 784 pixels), compared against **Logistic Regression** and a **Majority-Class baseline** under a strictly leakage-free experimental protocol.

- **Official Labels Preserved**:
  - `0` = **Malignant** (147 train / 21 val / 42 test, ~26.92%)
  - `1` = **Normal / Benign** (399 train / 57 val / 114 test, ~73.08%)
- **Leakage-Free Data Protocol**:
  - **Balanced Training Subset**: `294` non-duplicated images (**all 147** malignant + **147** randomly sampled normal/benign images, `seed = 42`), the maximum balanced subset without oversampling.
  - **Validation Split**: Official `val` split (`78` images) used strictly for checking training convergence — never the test split.
  - **Evaluation Split**: Complete official `test` split (`156` images: `42` malignant, `114` normal/benign), preserving exact natural imbalance.
  - **Preprocessing**: Flatten ($28 \times 28 \to 784$), normalize to $[0, 1]$, fit 4-component PCA (retaining `62.02%` training pixel variance) and Min–Max angle scaling to $[0, \pi]$ strictly on the 294 training images; out-of-range test angles (`2 / 624 = 0.32%`) are explicitly clipped to $[0, \pi]$.
- **Quantum Models (PennyLane `default.qubit` + PyTorch)**:
  - $R_Y$ angle encoding, $L \in \{1, 2\}$ layers of trainable single-qubit $R_Y$ gates + ring CNOT entanglement (`0->1->2->3->0`), and Pauli-$Z$ expectation measurement on **qubit 3** ($\langle Z_3 \rangle$, ensuring all four features couple symmetrically without parity cancellation; verified via single-feature perturbation checks).
  - Probability mapping $p(y = 1 \mid x) = \frac{1 - \langle Z_3 \rangle_x}{2}$ with fixed threshold `0.5`, trained with full-batch Binary Cross-Entropy loss and `Adam` (`lr = 0.05`, `50` epochs).

---

## Key Experimental Results

### Official Test Split (`n = 156`: 42 Malignant `[0]`, 114 Normal/Benign `[1]`; Primary `seed = 42`, Threshold `0.50`)

| Model | Test Accuracy | Balanced Accuracy | Malignant Sensitivity (`0`) | Specificity (`1`) | Missed Malignant (`/42`) | False Positives (`/114`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Majority-Class** *(from official train 399 vs 147; pred. `1`)* | **73.08%** | 50.00% | 0.00% | 100.00% | 42 | 0 |
| **Logistic Regression** *(4 scaled PCA features)* | 71.79% | **70.18%** | **66.67%** | 73.68% | 14 | 30 |
| **1-Layer VQC** *(4 trainable params)* | 58.33% | 57.21% | 54.76% | 59.65% | 19 | 46 |
| **2-Layer VQC** *(8 trainable params)* | 67.95% | 66.79% | 64.29% | 69.30% | 15 | 35 |

> *Note*: With 42 malignant test images, 1 malignant case corresponds to ~2.38 percentage points of sensitivity.

### VQC Parameter-Initialization Stability (`seeds = [42, 123, 2026]`, Fixed 294 Train / 156 Test Splits)

| Model | Test Accuracy (Mean $\pm$ Std) | Balanced Accuracy (Mean $\pm$ Std) | Malignant Sensitivity (Mean $\pm$ Std) | Specificity (Mean $\pm$ Std) |
| :--- | :---: | :---: | :---: | :---: |
| **1-Layer VQC** | 65.60 $\pm$ 5.14% | 62.93 $\pm$ 4.06% | 57.14 $\pm$ 1.94% | 68.71 $\pm$ 6.42% |
| **2-Layer VQC** | 67.31 $\pm$ 0.52% | **67.61 $\pm$ 1.24%** | **68.25 $\pm$ 4.05%** | 66.96 $\pm$ 1.80% |

### Highlights & Visualizations

- **Why Accuracy Misleads**: The majority-class baseline attains the highest raw accuracy (**73.08%**) while missing **100% (42/42)** of malignant cases.
- **Why Depth Helps**: In the 1-layer circuit, commuting $R_Y(\theta_i)$ and $R_Y(\phi_{1,i})$ gates restrict $\langle Z_3 \rangle = \prod_{i=0}^3 \cos(\theta_i + \phi_{1,i})$ to a pure four-body parity product. Adding a second layer breaks this factorization, lowering training BCE loss (`0.6600 -> 0.5932`) and consistently improving balanced accuracy across all three seeds (`62.93% -> 67.61%`) with much smaller initialization variance.
- **Honest Assessment**: Classical Logistic Regression still achieves the best balanced accuracy (**70.18%**) on the identical four PCA features, and ~33–36% of malignancies remain missed—establishing neither quantum advantage nor clinical utility.

<p align="center">
  <img src="figures/fig5_model_comparison.png" width="49%" alt="Model Comparison" />
  <img src="figures/fig6_confusion_matrices.png" width="49%" alt="Confusion Matrices" />
</p>

---

## Repository Structure

```text
AIS5007-QML-BreastMNIST/
├── notebooks/
│   └── breastmnist_vqc_experiment.ipynb   # Self-contained executable Jupyter Notebook (22 cells)
├── figures/
│   ├── fig1_sample_images.{png,pdf}       # Representative BreastMNIST samples & split counts
│   ├── fig2_pca_analysis.{png,pdf}        # Cumulative PCA variance & 4-PC reconstructions
│   ├── fig3a_vqc_1layer.{png,pdf}         # 1-layer 4-qubit VQC circuit diagram
│   ├── fig3b_vqc_2layer.{png,pdf}         # 2-layer 4-qubit VQC circuit diagram
│   ├── fig4_training_loss.{png,pdf}       # Training BCE loss & accuracy curves (3-seed bands)
│   ├── fig5_model_comparison.{png,pdf}    # Grouped test-metric comparison across 4 models
│   ├── fig6_confusion_matrices.{png,pdf}  # [0, 1]-ordered confusion matrices on 156 test images
│   └── experiment_results.json            # Full structured quantitative results
├── report/
│   ├── AIS5007_Final_Report.tex           # LaTeX source for the final English report
│   └── AIS5007_Final_Report.pdf           # Compiled 10-page academic PDF report
├── EXPERIMENT_PLAN_REVIEW.md              # Pre-experiment plan review & checklist
├── EXPERIMENT_RESULTS_REVIEW.md           # Post-experiment numerical & methodological audit
├── requirements.txt                       # Python dependencies
├── README.md                              # English README
├── README.zh-CN.md                        # Chinese README
└── .gitignore
```

---

## Quick Reproduction

```bash
pip install -r requirements.txt
jupyter notebook notebooks/breastmnist_vqc_experiment.ipynb
```

Or execute headlessly from a clean kernel:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/breastmnist_vqc_experiment.ipynb
```

> **Data note**: `data/breastmnist.npz` is excluded from Git via `.gitignore`; running the notebook automatically downloads `BreastMNIST` into `data/` via `medmnist.BreastMNIST(..., download=True)`.

---

## Deliverables Checklist

- [x] **Part A**: Theoretical foundations (PCA compression & $R_Y$ angle encoding, VQC expectation-to-probability mapping & classical optimizer roles, imbalanced medical metrics & confusion matrices)
- [x] **Part B(a)**: BreastMNIST dataset exploration, official split counts, 294-image balanced training subset & leakage-free PCA pipeline
- [x] **Part B(b)**: 4-qubit 1-layer & 2-layer VQCs, single-feature perturbation verification (`abs(Δ⟨Z₃⟩)`), circuit diagrams & training loss curves
- [x] **Part B(c)**: Logistic Regression & official-train majority-class baselines evaluated on all 156 official test images with `[0, 1]` confusion matrices
- [x] **Part B(d)**: Visualizations, 4-PC image reconstruction analysis, 3-seed initialization stability & critical interpretation
- [x] **Final Report**: Compiled English LaTeX PDF under [`report/AIS5007_Final_Report.pdf`](report/AIS5007_Final_Report.pdf)

---

## References

1. J. Yang et al., "MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification," *Scientific Data* **10**, 41 (2023).
2. W. Al-Dhabyani et al., "Dataset of breast ultrasound images," *Data in Brief* **28**, 104863 (2020).
3. V. Bergholm et al., "PennyLane: Automatic differentiation of hybrid quantum-classical computations," arXiv:1811.04968 (2018).
4. M. Schuld and F. Petruccione, *Machine Learning with Quantum Computers*, 2nd ed., Springer (2021).
5. M. Cerezo et al., "Variational quantum algorithms," *Nature Reviews Physics* **3**, 625–644 (2021).
