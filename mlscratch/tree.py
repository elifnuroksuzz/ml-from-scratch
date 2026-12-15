"""CART decision tree for classification."""

import numpy as np

from ._base import as_2d


def _impurity(counts, criterion):
    n = counts.sum(axis=-1, keepdims=True)
    p = counts / np.maximum(n, 1)
    if criterion == "gini":
        return 1.0 - (p**2).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log2(p), 0.0)
    return -(p * logp).sum(axis=-1)


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self, value, feature=None, threshold=None, left=None, right=None):
        self.value = value  # class distribution at this node
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right


class DecisionTreeClassifier:
    """Binary CART tree. Each split is the threshold that minimises the
    weighted child impurity, found in one sorted pass per feature.

    max_features limits the number of features tried at each split
    (int, "sqrt" or None for all); random forests use it for decorrelation.
    """

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 criterion="gini", max_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        X = as_2d(X)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]
        self._rng = np.random.default_rng(self.random_state)
        self.feature_importances_ = np.zeros(X.shape[1])
        self.tree_ = self._grow(X, y_idx, depth=0)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self

    def _n_try(self, d):
        if self.max_features is None:
            return d
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(d)))
        return min(d, int(self.max_features))

    def _best_split(self, X, y):
        n, d = X.shape
        k = self.n_classes_
        parent_counts = np.bincount(y, minlength=k)
        parent_imp = _impurity(parent_counts, self.criterion)
        # feature, threshold, impurity decrease. Zero-gain splits are allowed
        # (as in scikit-learn): XOR has no gain at the root but is solvable below it.
        best = (None, None, -np.inf)
        features = self._rng.permutation(d)[: self._n_try(d)]
        leaf = self.min_samples_leaf
        for f in features:
            order = np.argsort(X[:, f], kind="stable")
            xs, ys = X[order, f], y[order]
            left_counts = np.cumsum(np.eye(k)[ys], axis=0)[:-1]  # split after i
            right_counts = parent_counts - left_counts
            n_left = np.arange(1, n)
            valid = (xs[1:] != xs[:-1]) & (n_left >= leaf) & (n - n_left >= leaf)
            if not valid.any():
                continue
            child = (n_left * _impurity(left_counts, self.criterion)
                     + (n - n_left) * _impurity(right_counts, self.criterion)) / n
            gain = np.where(valid, parent_imp - child, -np.inf)
            i = int(gain.argmax())
            if gain[i] > best[2]:
                best = (f, (xs[i] + xs[i + 1]) / 2, gain[i])
        return best

    def _grow(self, X, y, depth):
        counts = np.bincount(y, minlength=self.n_classes_).astype(float)
        node = _Node(value=counts / counts.sum())
        if (len(y) < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)
                or counts.max() == len(y)):
            return node
        f, thr, gain = self._best_split(X, y)
        if f is None:
            return node
        self.feature_importances_[f] += max(gain, 0.0) * len(y)
        mask = X[:, f] <= thr
        node.feature, node.threshold = f, thr
        node.left = self._grow(X[mask], y[mask], depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    def _leaf(self, x):
        node = self.tree_
        while node.feature is not None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    def predict_proba(self, X):
        return np.array([self._leaf(x) for x in as_2d(X)])

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def get_depth(self):
        def depth(node):
            if node.feature is None:
                return 0
            return 1 + max(depth(node.left), depth(node.right))
        return depth(self.tree_)
