import numpy as np

from ._base import as_2d
from .tree import DecisionTreeClassifier


class RandomForestClassifier:
    """Bagged decision trees with per-split feature subsampling.

    Prediction averages the trees' class probabilities (soft voting).
    oob_score_ is the out-of-bag accuracy when oob_score=True.
    """

    def __init__(self, n_estimators=100, max_depth=None, max_features="sqrt",
                 min_samples_leaf=1, oob_score=False, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.oob_score = oob_score
        self.random_state = random_state

    def fit(self, X, y):
        X = as_2d(X)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n = len(X)
        k = len(self.classes_)
        rng = np.random.default_rng(self.random_state)
        self.estimators_ = []
        oob_votes = np.zeros((n, k))
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, n)
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                max_features=self.max_features,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(2**31)),
            ).fit(X[idx], y_idx[idx])
            self.estimators_.append(tree)
            if self.oob_score:
                oob = np.setdiff1d(np.arange(n), idx)
                if len(oob):
                    oob_votes[oob] += self._tree_proba(tree, X[oob], k)
        if self.oob_score:
            seen = oob_votes.sum(axis=1) > 0
            self.oob_score_ = float((oob_votes[seen].argmax(1) == y_idx[seen]).mean())
        imps = np.array([t.feature_importances_ for t in self.estimators_])
        self.feature_importances_ = imps.mean(axis=0)
        return self

    @staticmethod
    def _tree_proba(tree, X, k):
        # A bootstrap sample may miss a class; map the tree's classes back.
        p = np.zeros((len(X), k))
        p[:, tree.classes_.astype(int)] = tree.predict_proba(X)
        return p

    def predict_proba(self, X):
        X = as_2d(X)
        k = len(self.classes_)
        return np.mean([self._tree_proba(t, X, k) for t in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
