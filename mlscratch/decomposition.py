import numpy as np

from ._base import as_2d


class PCA:
    """Principal component analysis via SVD of the centred data.

    Component signs are fixed so the largest-magnitude loading of each
    component is positive, which makes results deterministic.
    """

    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X, y=None):
        X = as_2d(X)
        n = len(X)
        self.mean_ = X.mean(axis=0)
        U, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        signs = np.sign(Vt[np.arange(len(Vt)), np.abs(Vt).argmax(axis=1)])
        Vt *= signs[:, None]
        k = self.n_components or Vt.shape[0]
        var = S**2 / (n - 1)
        self.components_ = Vt[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = var[:k] / var.sum()
        return self

    def transform(self, X):
        return (as_2d(X) - self.mean_) @ self.components_.T

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        return np.asarray(Z) @ self.components_ + self.mean_
