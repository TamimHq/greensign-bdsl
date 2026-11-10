"""Classical baseline: summary statistics over time, then an RBF SVM."""
from __future__ import annotations

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .base import SignClassifier, register


def pooled_features(x: np.ndarray) -> np.ndarray:
    """(N, T, F) -> (N, 4F): mean, std, and mean of first / last thirds (coarse motion)."""
    T = x.shape[1]
    a, b = max(1, T // 3), max(1, T - T // 3)
    return np.concatenate([x.mean(1), x.std(1), x[:, :a].mean(1), x[:, b:].mean(1)], axis=1)


@register
class PooledSVM(SignClassifier):
    name = "svm"

    def __init__(self, C: float = 10.0, gamma: str | float = "scale", seed: int = 0):
        self.C, self.gamma, self.seed = C, gamma, seed
        self.model = None

    def fit(self, x, y, groups=None):
        self.model = make_pipeline(StandardScaler(), SVC(C=self.C, gamma=self.gamma, random_state=self.seed))
        self.model.fit(pooled_features(x), y)
        return self

    def predict(self, x):
        return self.model.predict(pooled_features(x))

    def n_parameters(self):
        svc = self.model[-1]
        return int(svc.support_vectors_.size + svc.dual_coef_.size)
