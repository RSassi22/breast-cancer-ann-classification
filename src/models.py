import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

class BaselineANN(nn.Module):
    """
    Phase 1: Replicates the 2021 reference paper architecture.
    Input (30) -> Hidden (15, Sigmoid) -> Output (1 logit)
    """
    def __init__(self, input_dim: int = 30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 15),
            nn.Sigmoid(),
            nn.Linear(15, 1)
        )

    def forward(self, x):
        return self.net(x)

class ImprovedANN(nn.Module):
    """
    Phase 2: Modernized architecture with ReLU, BatchNorm, and Dropout
    to improve generalization and prevent overfitting.
    """
    def __init__(self, input_dim: int = 30, dropout_rate: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.net(x)

def get_classical_benchmarks(seed: int = 42):
    """Returns classical & ensemble ML models for Phase 2 comparison."""
    return {
        "SVM (RBF Kernel)": SVC(probability=True, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed)
    }
