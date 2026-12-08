import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from src.preprocessing import load_and_split_data, to_tensors
from src.models import BaselineANN, ImprovedANN, get_classical_benchmarks
from src.evaluate import evaluate_predictions, plot_confusion_matrix, plot_roc_comparison

def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)

def train_pytorch_model(model, X_train, y_train, X_val, y_val, lr=0.005, epochs=300, patience=25):
    """Trains a PyTorch binary classifier with Early Stopping on validation loss."""
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    wait = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_weights)
    return model

def predict_probs(model, X_tensor):
    model.eval()
    with torch.no_grad():
        logits = model(X_tensor)
        return torch.sigmoid(logits).numpy().flatten()

def main():
    set_seed(42)
    data = load_and_split_data(seed=42)

    X_train_t, y_train_t = to_tensors(data["X_train"], data["y_train"])
    X_val_t, y_val_t = to_tensors(data["X_val"], data["y_val"])
    X_test_t, _ = to_tensors(data["X_test"], data["y_test"])
    y_test = data["y_test"]

    all_probs = {}
    summary_rows = []

    # --- PHASE 1: Baseline ANN (2021 Paper Architecture) ---
    baseline_ann = BaselineANN(input_dim=30)
    baseline_ann = train_pytorch_model(baseline_ann, X_train_t, y_train_t, X_val_t, y_val_t, lr=0.01)
    all_probs["Phase 1: Baseline ANN (15 Sigmoid)"] = predict_probs(baseline_ann, X_test_t)

    # --- PHASE 2: Improved ANN (ReLU + BatchNorm + Dropout) ---
    improved_ann = ImprovedANN(input_dim=30, dropout_rate=0.2)
    improved_ann = train_pytorch_model(improved_ann, X_train_t, y_train_t, X_val_t, y_val_t, lr=0.005)
    all_probs["Phase 2: Improved ANN (32-16 ReLU)"] = predict_probs(improved_ann, X_test_t)

    # --- PHASE 2: Classical & Ensemble Benchmarks ---
    for name, clf in get_classical_benchmarks(seed=42).items():
        clf.fit(data["X_train"], data["y_train"])
        all_probs[name] = clf.predict_proba(data["X_test"])[:, 1]

    # Evaluate all models at default threshold (0.50)
    for model_name, probs in all_probs.items():
        metrics = evaluate_predictions(y_test, probs, threshold=0.50)
        cm = metrics.pop("Confusion Matrix")
        metrics["Model"] = model_name
        summary_rows.append(metrics)

        safe_name = model_name.lower().replace(" ", "_").replace(":", "").replace("(", "").replace(")", "")
        plot_confusion_matrix(cm, f"Confusion Matrix: {model_name}", f"results/cm_{safe_name}.png")

    # Clinical Threshold Tuning Experiment on Improved ANN (Threshold = 0.35)
    clinical_metrics = evaluate_predictions(y_test, all_probs["Phase 2: Improved ANN (32-16 ReLU)"], threshold=0.35)
    cm_clinical = clinical_metrics.pop("Confusion Matrix")
    clinical_metrics["Model"] = "Phase 2: Improved ANN (Threshold=0.35)"
    summary_rows.append(clinical_metrics)
    plot_confusion_matrix(cm_clinical, "Improved ANN (Medical Threshold = 0.35)", "results/cm_improved_clinical.png")

    # Save ROC comparison plot & print summary table
    plot_roc_comparison(all_probs, y_test, "results/roc_comparison.png")
    df_results = pd.DataFrame(summary_rows).set_index("Model")
    print("\n=== TEST SET PERFORMANCE COMPARISON ===")
    print(df_results.round(4).to_string())
    df_results.round(4).to_csv("results/metrics_summary.csv")

if __name__ == "__main__":
    main()
