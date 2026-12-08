import numpy as np
import pandas as pd
import torch
import shap
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.models import BaselineANN, ImprovedANN, get_classical_benchmarks
from src.preprocessing import load_and_split_data, to_tensors
from main import set_seed, train_pytorch_model, predict_probs

def run_10fold_cv(seed: int = 42):
    """
    Runs Stratified 10-Fold Cross-Validation across all 569 samples
    (matching Table 7 of the 2021 reference paper) with strict inside-fold scaling.
    """
    set_seed(seed)
    data = load_breast_cancer()
    X, y = data.data, 1 - data.target  # 1 = Malignant, 0 = Benign

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    model_names = [
        "Baseline ANN (15 Sigmoid)",
        "Improved ANN (32-16 ReLU, t=0.50)",
        "Improved ANN (32-16 ReLU, t=0.35)",
        "SVM (RBF Kernel)",
        "Random Forest",
        "Gradient Boosting"
    ]
    fold_metrics = {name: [] for name in model_names}

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        # Fit scaler strictly on the 9 training folds to prevent data leakage
        scaler = StandardScaler()
        X_train_full = scaler.fit_transform(X[train_idx])
        y_train_full = y[train_idx]
        X_test = scaler.transform(X[test_idx])
        y_test = y[test_idx]

        # Carve out 15% of training fold for Early Stopping validation
        val_size = int(0.15 * len(X_train_full))
        X_tr, y_tr = X_train_full[:-val_size], y_train_full[:-val_size]
        X_va, y_va = X_train_full[-val_size:], y_train_full[-val_size:]

        X_tr_t, y_tr_t = to_tensors(X_tr, y_tr)
        X_va_t, y_va_t = to_tensors(X_va, y_va)
        X_te_t, _ = to_tensors(X_test, y_test)

        # 1. Baseline ANN
        base_model = train_pytorch_model(BaselineANN(30), X_tr_t, y_tr_t, X_va_t, y_va_t, lr=0.01)
        base_probs = predict_probs(base_model, X_te_t)

        # 2. Improved ANN
        imp_model = train_pytorch_model(ImprovedANN(30, dropout_rate=0.2), X_tr_t, y_tr_t, X_va_t, y_va_t, lr=0.005)
        imp_probs = predict_probs(imp_model, X_te_t)

        predictions = {
            "Baseline ANN (15 Sigmoid)": (base_probs >= 0.50).astype(int),
            "Improved ANN (32-16 ReLU, t=0.50)": (imp_probs >= 0.50).astype(int),
            "Improved ANN (32-16 ReLU, t=0.35)": (imp_probs >= 0.35).astype(int),
        }
        probabilities = {
            "Baseline ANN (15 Sigmoid)": base_probs,
            "Improved ANN (32-16 ReLU, t=0.50)": imp_probs,
            "Improved ANN (32-16 ReLU, t=0.35)": imp_probs,
        }

        # 3. Classical & Ensemble Benchmarks
        for name, clf in get_classical_benchmarks(seed=seed + fold).items():
            clf.fit(X_train_full, y_train_full)
            probs = clf.predict_proba(X_test)[:, 1]
            predictions[name] = (probs >= 0.50).astype(int)
            probabilities[name] = probs

        for name in model_names:
            y_pred = predictions[name]
            y_prob = probabilities[name]
            fold_metrics[name].append([
                accuracy_score(y_test, y_pred),
                precision_score(y_test, y_pred, zero_division=0),
                recall_score(y_test, y_pred),
                f1_score(y_test, y_pred),
                roc_auc_score(y_test, y_prob)
            ])

    # Aggregate Mean ± Std across all 10 folds
    summary = []
    for name, scores in fold_metrics.items():
        arr = np.array(scores)
        means = arr.mean(axis=0)
        stds = arr.std(axis=0)
        summary.append({
            "Model": name,
            "Accuracy": f"{means[0]*100:.2f}% ± {stds[0]*100:.2f}%",
            "Precision": f"{means[1]*100:.2f}% ± {stds[1]*100:.2f}%",
            "Recall": f"{means[2]*100:.2f}% ± {stds[2]*100:.2f}%",
            "F1-Score": f"{means[3]*100:.2f}% ± {stds[3]*100:.2f}%",
            "ROC-AUC": f"{means[4]:.4f} ± {stds[4]:.4f}"
        })

    df_cv = pd.DataFrame(summary).set_index("Model")
    print("\n=== 10-FOLD CROSS-VALIDATION RESULTS (MEAN ± STD) ===")
    print(df_cv.to_string())
    df_cv.to_csv("results/cv_10fold_summary.csv")

def generate_shap_explanation(seed: int = 42):
    """
    Computes SHAP feature importance values for the Improved ANN
    to explain which cell nucleus features drive malignancy predictions.
    """
    set_seed(seed)
    data = load_and_split_data(seed=seed)
    X_train_t, y_train_t = to_tensors(data["X_train"], data["y_train"])
    X_val_t, y_val_t = to_tensors(data["X_val"], data["y_val"])

    model = train_pytorch_model(ImprovedANN(30, dropout_rate=0.2), X_train_t, y_train_t, X_val_t, y_val_t, lr=0.005)
    model.eval()

    # Use KernelExplainer with a 50-sample background summary
    background = shap.kmeans(data["X_train"], 25)
    explainer = shap.KernelExplainer(lambda x: predict_probs(model, torch.tensor(x, dtype=torch.float32)), background)
    shap_values = explainer.shap_values(data["X_test"], nsamples=100)

    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, data["X_test"], feature_names=data["feature_names"], show=False, max_display=10)
    plt.title("Top 10 Features Driving Improved ANN Predictions (SHAP)")
    plt.tight_layout()
    plt.savefig("results/shap_summary.png", dpi=300)
    plt.close()
    print("\nSaved SHAP feature importance chart to results/shap_summary.png")

if __name__ == "__main__":
    run_10fold_cv(seed=42)
    generate_shap_explanation(seed=42)
