# AIS 5007 期末项目：基于 BreastMNIST 的四量子比特变分量子医学影像分类

<p align="center">
  <a href="README.md">English</a> | <strong>中文</strong>
</p>

本仓库为 **AIS 5007《量子力学与量子计算原理》** 课程期末项目（Problem 3：面向医学影像分类的量子机器学习）的完整代码、图表、审阅记录与英文学术报告。

---

## 项目概览

本项目选用 [MedMNIST v2](https://medmnist.com/) 基准中的原生 $28 \times 28$ 单通道灰度二分类乳腺超声数据集 **BreastMNIST**（784 维像素，存在天然临床类别不平衡），在严格防数据泄漏的实验流程下，构建并评估 **1 层与 2 层四量子比特变分量子分类器（VQC）**，并与同特征 **Logistic Regression** 及 **多数类基线（Majority-Class）** 进行受控对比。

- **保留 MedMNIST 官方原始标签**：
  - `0` = **Malignant（恶性）**（训练集 147 / 验证集 21 / 测试集 42，约占 26.92%）
  - `1` = **Normal / Benign（正常/良性）**（训练集 399 / 验证集 57 / 测试集 114，约占 73.08%）
- **严格防泄漏的数据与预处理流程**：
  - **平衡训练子集**：从官方训练集无放回抽取 `294` 张图像（包含**全部 147 张**恶性训练图像 + 随机种子 `42` 抽取的 **147 张**正常/良性图像），这是不重复采样下的最大 1:1 平衡规模。
  - **官方验证集**：`78` 张官方 `val` 样本仅用于核查训练收敛与超参数合理性，绝不触碰测试集。
  - **完整官方测试集**：在全部 `156` 张官方 `test` 样本（42 恶性 + 114 正常/良性）上统一评估所有模型，100% 保留原始临床类别不平衡比例。
  - **特征压缩与角度映射**：像素展平（$28\times 28 \to 784$）并除以 `255.0` 归一化至 $[0,1]$；**仅在 294 张训练子集上**拟合 4 维 PCA（保留 `62.02%` 像素方差）与 $[0,\pi]$ Min–Max 缩放器；测试集中极少数越界角度（`2 / 624 = 0.32%`）显式裁剪至 $[0,\pi]$。
- **四量子比特 VQC 设计（PennyLane `default.qubit` + PyTorch）**：
  - $R_Y$ 角度编码 + $L \in \{1, 2\}$ 层可训练单比特 $R_Y$ 旋转与环形 CNOT 纠缠（`0→1→2→3→0`）+ 测量 **3 号量子比特**的 Pauli-$Z$ 期望值 $\langle Z_3 \rangle$（避免单层环形 CNOT 测 0 号比特时的 $Z_0^2=I$ 抵消问题，并通过单特征扰动检查 `abs(Δ⟨Z₃⟩)` 验证 4 个特征均有非零响应）。
  - 概率映射 $p(y = 1 \mid x) = \frac{1 - \langle Z_3 \rangle_x}{2}$，固定分类阈值 `0.5`，采用全批量二元交叉熵损失与 `Adam`（`lr = 0.05`，`50` 个 epoch）优化。

---

## 核心实验结果

### 官方完整测试集结果（`n = 156`：42 恶性 `[0]`，114 正常/良性 `[1]`；主种子 `42`，固定阈值 `0.50`）

| 模型 | 测试准确率 | 平衡准确率 | 恶性召回率（标签 `0`） | 特异度（标签 `1`） | 恶性漏判数（`/42`） | 正常/良性误报数（`/114`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Majority-Class**（由官方完整训练集 399 vs 147 确定，恒预测 `1`） | **73.08%** | 50.00% | 0.00% | 100.00% | 42 | 0 |
| **Logistic Regression**（相同 4 维缩放 PCA 特征） | 71.79% | **70.18%** | **66.67%** | 73.68% | 14 | 30 |
| **1-Layer VQC**（4 个可训练参数） | 58.33% | 57.21% | 54.76% | 59.65% | 19 | 46 |
| **2-Layer VQC**（8 个可训练参数） | 67.95% | 66.79% | 64.29% | 69.30% | 15 | 35 |

> *注*：测试集共 42 例恶性样本，单张恶性图像即对应约 2.38 个百分点的召回率变化。

### VQC 三种子参数初始化稳定性（`seeds = [42, 123, 2026]`，固定同一 294 训练 / 156 测试划分）

| 模型 | 测试准确率（Mean $\pm$ Std） | 平衡准确率（Mean $\pm$ Std） | 恶性召回率（Mean $\pm$ Std） | 特异度（Mean $\pm$ Std） |
| :--- | :---: | :---: | :---: | :---: |
| **1-Layer VQC** | 65.60 $\pm$ 5.14% | 62.93 $\pm$ 4.06% | 57.14 $\pm$ 1.94% | 68.71 $\pm$ 6.42% |
| **2-Layer VQC** | 67.31 $\pm$ 0.52% | **67.61 $\pm$ 1.24%** | **68.25 $\pm$ 4.05%** | 66.96 $\pm$ 1.80% |

### 核心发现与图表预览

- **原始准确率的误导性**：多数类基线仅靠恒猜正常/良性就拿到全场最高原始准确率（**73.08%**），却漏诊了 **100%（42/42）** 的恶性肿瘤。
- **电路深度提升的量子解析机制**：1 层纯 $R_Y$ 电路中编码门与可训练门对易，导致 $\langle Z_3 \rangle = \prod_{i=0}^3 \cos(\theta_i + \phi_{1,i})$ 受限于纯四体乘积形式；增加第 2 层后打破乘积瓶颈，训练损失从 `0.6600` 降至 `0.5932`，3 个种子的平衡准确率全部提升（均值 `62.93% → 67.61%`），且初始化方差缩小超 3 倍。
- **审慎的科学结论**：在完全相同的 4 维 PCA 特征上，经典逻辑回归仍取得最高平衡准确率（**70.18%**），且所有模型仍漏判约 33%–36% 的恶性病例——因此本小规模无噪声模拟器实验**既不确立量子优势，也不具备临床实用性**。

<p align="center">
  <img src="figures/fig5_model_comparison.png" width="49%" alt="模型指标对比" />
  <img src="figures/fig6_confusion_matrices.png" width="49%" alt="混淆矩阵对比" />
</p>

---

## 仓库目录结构

```text
AIS5007-QML-BreastMNIST/
├── notebooks/
│   └── breastmnist_vqc_experiment.ipynb   # 可从干净内核一键顺序运行的完整实验 Notebook（22 单元）
├── figures/
│   ├── fig1_sample_images.{png,pdf}       # BreastMNIST 代表性样本图与官方划分统计
│   ├── fig2_pca_analysis.{png,pdf}        # PCA 累计方差解释率与 4-PC 图像重构对比
│   ├── fig3a_vqc_1layer.{png,pdf}         # 1 层四量子比特 VQC 线路图
│   ├── fig3b_vqc_2layer.{png,pdf}         # 2 层四量子比特 VQC 线路图
│   ├── fig4_training_loss.{png,pdf}       # 训练损失与准确率曲线（含 3 种子方差带）
│   ├── fig5_model_comparison.{png,pdf}    # 四模型测试指标分组柱状对比图
│   ├── fig6_confusion_matrices.{png,pdf}  # 官方测试集 [0, 1] 顺序混淆矩阵
│   └── experiment_results.json            # 完整结构化数值结果 JSON
├── report/
│   ├── AIS5007_Final_Report.tex           # 英文期末报告 LaTeX 源码
│   └── AIS5007_Final_Report.pdf           # 编译完成的 10 页英文学术 PDF 报告
├── EXPERIMENT_PLAN_REVIEW.md              # 实验前方案审查与执行清单
├── EXPERIMENT_RESULTS_REVIEW.md           # 实验后独立数值复核与方法审阅报告
├── requirements.txt                       # Python 依赖列表
├── README.md                              # 英文版 README
├── README.zh-CN.md                        # 中文版 README
└── .gitignore
```

---

## 快速复现指南

```bash
pip install -r requirements.txt
jupyter notebook notebooks/breastmnist_vqc_experiment.ipynb
```

也可以在命令行从干净内核一键执行整份 Notebook：

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/breastmnist_vqc_experiment.ipynb
```

> **数据说明**：`data/breastmnist.npz` 已通过 `.gitignore` 排除在 Git 版本库之外；运行 Notebook 时会自动通过 `medmnist.BreastMNIST(..., download=True)` 下载至 `data/` 目录。

---

## 交付物完成清单

- [x] **Part A 理论阐释**：PCA 降维与 $R_Y$ 角度编码及信息损失、VQC 期望值概率映射与经典优化器角色、类别不平衡医学指标与混淆矩阵
- [x] **Part B(a) 数据与预处理**：BreastMNIST 官方划分统计、代表性样本图、294 张平衡训练子集与严格无泄漏 PCA/角度缩放管线
- [x] **Part B(b) 量子分类器**：1 层与 2 层四量子比特 VQC 实现、单特征扰动检验（`abs(Δ⟨Z₃⟩)`）、原生线路图与训练损失曲线
- [x] **Part B(c) 经典基线与统一评估**：同特征 Logistic Regression 与官方训练集多数类基线，在全部 156 张测试图上汇报全部指标与 `[0, 1]` 混淆矩阵
- [x] **Part B(d) 可视化与深度分析**：4-PC 重构对比、3 种子初始化稳定性评估及 4 项批判性讨论
- [x] **英文学术 PDF 报告**：已编译并逐页核验完成，见 [`report/AIS5007_Final_Report.pdf`](report/AIS5007_Final_Report.pdf)

---

## 参考文献

1. J. Yang et al., "MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification," *Scientific Data* **10**, 41 (2023).
2. W. Al-Dhabyani et al., "Dataset of breast ultrasound images," *Data in Brief* **28**, 104863 (2020).
3. V. Bergholm et al., "PennyLane: Automatic differentiation of hybrid quantum-classical computations," arXiv:1811.04968 (2018).
4. M. Schuld and F. Petruccione, *Machine Learning with Quantum Computers*, 2nd ed., Springer (2021).
5. M. Cerezo et al., "Variational quantum algorithms," *Nature Reviews Physics* **3**, 625–644 (2021).
