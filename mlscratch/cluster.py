import numpy as np

from ._base import as_2d


class KMeans:
    """Lloyd's k-means with k-means++ seeding and several restarts
    (the run with the lowest inertia is kept)."""

    def __init__(self, n_clusters=8, n_init=10, max_iter=300, tol=1e-6, random_state=None):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    @staticmethod
    def _sq_dist(X, C):
        return np.maximum((X**2).sum(1)[:, None] - 2 * X @ C.T + (C**2).sum(1)[None, :], 0)

    def _init_pp(self, X, rng):
        C = [X[rng.integers(len(X))]]
        for _ in range(1, self.n_clusters):
            d2 = self._sq_dist(X, np.array(C)).min(axis=1)
            probs = d2 / d2.sum() if d2.sum() > 0 else None
            C.append(X[rng.choice(len(X), p=probs)])
        return np.array(C)

    def _single_run(self, X, rng):
        C = self._init_pp(X, rng)
        for it in range(self.max_iter):
            labels = self._sq_dist(X, C).argmin(axis=1)
            new_C = C.copy()
            for j in range(self.n_clusters):
                members = X[labels == j]
                if len(members):
                    new_C[j] = members.mean(axis=0)
            shift = ((new_C - C) ** 2).sum()
            C = new_C
            if shift <= self.tol:
                break
        d2 = self._sq_dist(X, C)
        labels = d2.argmin(axis=1)
        return C, labels, d2[np.arange(len(X)), labels].sum(), it + 1

    def fit(self, X, y=None):
        X = as_2d(X)
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            run = self._single_run(X, rng)
            if best is None or run[2] < best[2]:
                best = run
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, X):
        return self._sq_dist(as_2d(X), self.cluster_centers_).argmin(axis=1)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_
