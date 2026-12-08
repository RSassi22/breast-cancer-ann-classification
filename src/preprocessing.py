import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_split_data(seed: int = 42):
    """
    Loads the WDBC dataset (569 samples, 30 features), performs a stratified
    70/15/15 train/validation/test split, and scales features without data leakage.
    """
    data = load_breast_cancer()
    X, y = data.data, data.target  # 0 = Malignant, 1 = Benign in sklearn

    # Invert target so 1 = Malignant (Positive class), 0 = Benign (Negative class)
    # This ensures Recall/Sensitivity measures detection of cancer cases!
    y = 1 - y

    # Step 1: 70% Train, 30% Temp (Validation + Test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )

    # Step 2: Split the 30% Temp equally into 15% Validation and 15% Test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    # Step 3: Fit scaler ONLY on training data to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X_train": X_train_scaled, "y_train": y_train,
        "X_val": X_val_scaled, "y_val": y_val,
        "X_test": X_test_scaled, "y_test": y_test,
        "feature_names": data.feature_names,
        "scaler": scaler
    }

def to_tensors(X, y):
    """Converts NumPy arrays to PyTorch tensors."""
    return (
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    )
