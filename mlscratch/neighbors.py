import numpy as np

from ._base import as_2d


class KNNClassifier:
    """k-nearest neighbours with Euclidean distance and majority vote.

    weights="distance" weights each neighbour by 1 / distance.
    Ties go to the smallest class label.
    """

    def __init__(self, k=5, weights="uniform"):
        self.k = k
        self.weights = weights

    def fit(self, X, y):
        self.X_ = as_2d(X)
        self.classes_, self.y_ = np.unique(y, return_inverse=True)
        return self

    def predict(self, X):
        X = as_2d(X)
        # ||a - b||^2 = ||a||^2 - 2 a.b + ||b||^2, computed for all pairs at once
        d2 = (X**2).sum(1)[:, None] - 2 * X @ self.X_.T + (self.X_**2).sum(1)[None, :]
        d2 = np.maximum(d2, 0)
        idx = np.argpartition(d2, self.k - 1, axis=1)[:, : self.k]
        votes = np.zeros((len(X), len(self.classes_)))
        rows = np.arange(len(X))[:, None]
        if self.weights == "distance":
            w = 1.0 / (np.sqrt(d2[rows, idx]) + 1e-12)
        else:
            w = np.ones_like(idx, dtype=float)
        np.add.at(votes, (np.repeat(rows, self.k, axis=1), self.y_[idx]), w)
        return self.classes_[votes.argmax(axis=1)]
