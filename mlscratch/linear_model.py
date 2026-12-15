"""Linear models: OLS, ridge and (multinomial) logistic regression."""

import numpy as np

from ._base import as_2d, one_hot, sigmoid, softmax


class LinearRegression:
    """Ordinary least squares.

    solver="normal" solves the least-squares problem directly (via lstsq,
    which is stable even when X^T X is singular); solver="gd" runs batch
    gradient descent on the mean squared error.
    """

    def __init__(self, solver="normal", lr=0.01, n_iter=5000):
        self.solver = solver
        self.lr = lr
        self.n_iter = n_iter

    def fit(self, X, y):
        X = as_2d(X)
        y = np.asarray(y, dtype=float)
        if self.solver == "normal":
            Xb = np.c_[np.ones(len(X)), X]
            theta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
            self.intercept_, self.coef_ = theta[0], theta[1:]
        elif self.solver == "gd":
            n, d = X.shape
            w, b = np.zeros(d), 0.0
            for _ in range(self.n_iter):
                err = X @ w + b - y
                w -= self.lr * (2 / n) * (X.T @ err)
                b -= self.lr * (2 / n) * err.sum()
            self.coef_, self.intercept_ = w, b
        else:
            raise ValueError(f"unknown solver: {self.solver}")
        return self

    def predict(self, X):
        return as_2d(X) @ self.coef_ + self.intercept_


class RidgeRegression:
    """L2-regularised least squares; the intercept is not penalised."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X = as_2d(X)
        y = np.asarray(y, dtype=float)
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        d = X.shape[1]
        self.coef_ = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(d), Xc.T @ yc)
        self.intercept_ = y_mean - x_mean @ self.coef_
        return self

    def predict(self, X):
        return as_2d(X) @ self.coef_ + self.intercept_


class LogisticRegression:
    """Binary or multinomial logistic regression trained with gradient descent.

    Minimises the mean cross-entropy plus (alpha / 2) * ||W||^2.
    Two classes use the sigmoid; more than two use softmax.
    """

    def __init__(self, lr=0.1, n_iter=2000, alpha=0.0):
        self.lr = lr
        self.n_iter = n_iter
        self.alpha = alpha

    def fit(self, X, y):
        X = as_2d(X)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, d = X.shape
        k = len(self.classes_)
        self.binary_ = k == 2
        if self.binary_:
            w, b = np.zeros(d), 0.0
            t = y_idx.astype(float)
            for _ in range(self.n_iter):
                p = sigmoid(X @ w + b)
                w -= self.lr * (X.T @ (p - t) / n + self.alpha * w)
                b -= self.lr * (p - t).mean()
            self.coef_, self.intercept_ = w, b
        else:
            W, b = np.zeros((d, k)), np.zeros(k)
            Y = one_hot(y_idx, k)
            for _ in range(self.n_iter):
                P = softmax(X @ W + b)
                W -= self.lr * (X.T @ (P - Y) / n + self.alpha * W)
                b -= self.lr * (P - Y).mean(axis=0)
            self.coef_, self.intercept_ = W, b
        return self

    def decision_function(self, X):
        return as_2d(X) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        z = self.decision_function(X)
        if self.binary_:
            p = sigmoid(z)
            return np.c_[1 - p, p]
        return softmax(z)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
