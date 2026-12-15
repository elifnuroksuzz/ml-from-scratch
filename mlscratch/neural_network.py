"""A small multi-layer perceptron with hand-written backpropagation."""

import numpy as np

from ._base import as_2d, one_hot, softmax


class MLPClassifier:
    """Fully connected network: ReLU hidden layers, softmax output,
    cross-entropy loss, mini-batch Adam, He initialisation."""

    def __init__(self, hidden_layer_sizes=(64,), lr=1e-2, n_epochs=200,
                 batch_size=32, alpha=1e-4, random_state=None):
        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.alpha = alpha
        self.random_state = random_state

    def _init_params(self, sizes, rng):
        self.W_ = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b_ = [np.zeros(b) for b in sizes[1:]]

    def _forward(self, X):
        acts = [X]
        for W, b in zip(self.W_[:-1], self.b_[:-1]):
            acts.append(np.maximum(acts[-1] @ W + b, 0))
        acts.append(softmax(acts[-1] @ self.W_[-1] + self.b_[-1]))
        return acts

    def _backward(self, acts, Y):
        """Gradients of mean cross-entropy + (alpha/2) sum ||W||^2."""
        n = len(Y)
        delta = (acts[-1] - Y) / n
        gW, gb = [], []
        for layer in range(len(self.W_) - 1, -1, -1):
            gW.append(acts[layer].T @ delta + self.alpha * self.W_[layer])
            gb.append(delta.sum(axis=0))
            if layer > 0:
                delta = (delta @ self.W_[layer].T) * (acts[layer] > 0)
        return gW[::-1], gb[::-1]

    def loss(self, X, Y):
        P = self._forward(X)[-1]
        ce = -np.mean(np.sum(Y * np.log(P + 1e-12), axis=1))
        return ce + 0.5 * self.alpha * sum((W**2).sum() for W in self.W_)

    def fit(self, X, y):
        X = as_2d(X)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        Y = one_hot(y_idx, len(self.classes_))
        rng = np.random.default_rng(self.random_state)
        self._init_params([X.shape[1], *self.hidden_layer_sizes, len(self.classes_)], rng)
        params = self.W_ + self.b_
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps, t = 0.9, 0.999, 1e-8, 0
        self.loss_curve_ = []
        for _ in range(self.n_epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                idx = order[start:start + self.batch_size]
                gW, gb = self._backward(self._forward(X[idx]), Y[idx])
                t += 1
                for i, (p, g) in enumerate(zip(params, gW + gb)):
                    m[i] = beta1 * m[i] + (1 - beta1) * g
                    v[i] = beta2 * v[i] + (1 - beta2) * g**2
                    m_hat = m[i] / (1 - beta1**t)
                    v_hat = v[i] / (1 - beta2**t)
                    p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
            self.loss_curve_.append(self.loss(X, Y))
        return self

    def predict_proba(self, X):
        return self._forward(as_2d(X))[-1]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
