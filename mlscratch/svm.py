import numpy as np

from ._base import as_2d


class LinearSVC:
    """Linear soft-margin SVM (binary) trained with the Pegasos algorithm:
    stochastic sub-gradient descent on
        (lambda / 2) ||w||^2 + mean(max(0, 1 - y (w.x + b))).

    The bias is learned as the weight of an appended constant feature,
    so it is (lightly) regularised too, as in the original Pegasos paper.
    """

    def __init__(self, lam=0.01, n_epochs=50, random_state=None):
        self.lam = lam
        self.n_epochs = n_epochs
        self.random_state = random_state

    def fit(self, X, y):
        X = as_2d(X)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("LinearSVC supports binary classification only")
        t = np.where(y_idx == 1, 1.0, -1.0)
        Xa = np.c_[X, np.ones(len(X))]
        n, d = Xa.shape
        rng = np.random.default_rng(self.random_state)
        w, step = np.zeros(d), 0
        for _ in range(self.n_epochs):
            for i in rng.permutation(n):
                step += 1
                eta = 1.0 / (self.lam * step)
                margin = t[i] * (Xa[i] @ w)
                w *= 1 - eta * self.lam
                if margin < 1:
                    w += eta * t[i] * Xa[i]
        self.coef_, self.intercept_ = w[:-1], w[-1]
        return self

    def decision_function(self, X):
        return as_2d(X) @ self.coef_ + self.intercept_

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
