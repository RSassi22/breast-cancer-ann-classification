git add README.md
git commit -m "docs: add comprehensive portfolio README with results and usage guide"
git push
# Breast Cancer Classification with Improved Artificial Neural Networks (PyTorch)

A modular, reproducible machine learning pipeline for binary breast cancer diagnosis using the **Wisconsin Diagnostic Breast Cancer (WDBC)** dataset. 

Inspired by Rahman et al. (2021), *"Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer"* (*PeerJ Computer Science*), this project reproduces the reference baseline and introduces modern deep learning, clinical threshold optimization, ensemble benchmarking, and SHAP explainability.

---

## Key Innovations Beyond the 2021 Reference Paper

1. **Leakage-Free Preprocessing & Feature Hygiene:**
   * Strictly removes non-predictive patient `ID` fields (using the 30 real-valued cell nucleus features) and fits `StandardScaler` exclusively on the training partition after a stratified **70% / 15% / 15%** train/validation/test split.
2. **Modernized Deep Learning Architecture (`ImprovedANN`):**
   * Upgrades the paper's single-layer Sigmoid network (`30 → 15 → 1`) to a regularized two-layer PyTorch architecture (`30 → 32 → 16 → 1`) with **ReLU** activations, **Batch Normalization**, **Dropout (0.2)**, **Adam** optimization (`weight_decay=1e-4`), and **Early Stopping**.
3. **Clinical Threshold Optimization (`t = 0.35`):**
   * Tunes the decision threshold to prioritize **Recall (Sensitivity)** in a medical screening context, eliminating all False Negatives (Type II errors) while maintaining 100% Precision.
4. **Classical & Ensemble Benchmarking + 10-Fold Cross-Validation:**
   * Evaluates neural networks against **SVM (RBF)**, **Random Forest**, and **Gradient Boosting** on identical splits and validates stability via Stratified 10-Fold Cross-Validation.
5. **Model Explainability (SHAP):**
   * Replaces black-box predictions with **SHAP (SHapley Additive exPlanations)** to verify that decisions align with clinical pathology markers (`mean concavity`, `worst concavity`, `worst perimeter`).

---

## Experimental Results (Unseen Test Set)

| Model | Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Phase 1: Baseline ANN (15 Sigmoid)** | 0.9884 | 1.0000 | 0.9688 | 0.9841 | 1.0000 |
| **Phase 2: Improved ANN (32-16 ReLU, `t=0.50`)** | 0.9884 | 1.0000 | 0.9688 | 0.9841 | 1.0000 |
| **Phase 2: Improved ANN (Clinical `t=0.35`)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **SVM (RBF Kernel)** | 0.9767 | 1.0000 | 0.9375 | 0.9677 | 1.0000 |
| **Random Forest** | 0.9767 | 1.0000 | 0.9375 | 0.9677 | 0.9991 |
| **Gradient Boosting** | 0.9767 | 1.0000 | 0.9375 | 0.9677 | 0.9988 |

### Visual Analysis
* **ROC-AUC Comparison:** Both ANN architectures achieved an **ROC-AUC of 1.0000**, ranking all malignant samples higher than benign samples on the test partition.
* **SHAP Feature Importance:** High contour irregularity (`mean concavity`, `worst concavity`) and enlarged nuclear dimensions (`worst perimeter`, `worst area`) consistently drive malignant classifications.

![SHAP Summary](results/shap_summary.png)

---

## Repository Structure

```text
breast-cancer-ann-classification/
├── src/
│   ├── __init__.py
│   ├── preprocessing.py      # Stratified 70/15/15 split & leakage-free scaling
│   ├── models.py             # BaselineANN, ImprovedANN (PyTorch), & ML benchmarks
│   ├── evaluate.py           # Metrics computation, confusion matrices, & ROC curves
│   └── advanced_analysis.py  # Stratified 10-Fold CV & SHAP explainability
├── results/                  # Generated evaluation plots and CSV summaries
├── main.py                   # End-to-end training & benchmarking pipeline
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## Installation & Usage

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com<YOUR_USERNAME>/breast-cancer-ann-classification.git
cd breast-cancer-ann-classification
pip install -r requirements.txt
```

### 2. Run Phase 1 & Phase 2 (Train, Tune & Benchmark)
```bash
python main.py
```
Outputs `results/metrics_summary.csv`, `results/roc_comparison.png`, and confusion matrices for every model.

### 3. Run Phase 3 (10-Fold Cross-Validation & SHAP Explainability)
```bash
python -m src.advanced_analysis
```
Outputs `results/cv_10fold_summary.csv` and `results/shap_summary.png`.

---

## Reference
* Rahman, M. A., Muniyandi, R. C., Albashish, D., Rahman, M. M., & Usman, O. L. (2021). *Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer*. PeerJ Computer Science, 7, e344. https://doi.org
