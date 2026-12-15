import numpy as np

from ._base import as_2d


class GaussianNB:
    """Gaussian naive Bayes, computed in log space.

    var_smoothing adds a fraction of the largest feature variance to every
    variance so that constant features do not divide by zero.
    """

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X = as_2d(X)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        k = len(self.classes_)
        eps = self.var_smoothing * X.var(axis=0).max()
        self.theta_ = np.array([X[y_idx == c].mean(axis=0) for c in range(k)])
        self.var_ = np.array([X[y_idx == c].var(axis=0) for c in range(k)]) + eps
        self.log_prior_ = np.log(np.bincount(y_idx) / len(y_idx))
        return self

    def _joint_log_likelihood(self, X):
        X = as_2d(X)
        ll = -0.5 * (
            np.log(2 * np.pi * self.var_)[None, :, :]
            + (X[:, None, :] - self.theta_[None, :, :]) ** 2 / self.var_[None, :, :]
        ).sum(axis=2)
        return ll + self.log_prior_

    def predict_proba(self, X):
        jll = self._joint_log_likelihood(X)
        jll -= jll.max(axis=1, keepdims=True)
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self._joint_log_likelihood(X).argmax(axis=1)]
