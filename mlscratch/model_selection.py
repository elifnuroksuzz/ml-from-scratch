import numpy as np


def train_test_split(X, y, test_size=0.25, stratify=True, random_state=None):
    """Shuffle and split; stratified on y by default."""
    X, y = np.asarray(X), np.asarray(y)
    rng = np.random.default_rng(random_state)
    if stratify:
        test_idx = []
        for c in np.unique(y):
            idx = rng.permutation(np.flatnonzero(y == c))
            test_idx.extend(idx[: int(round(test_size * len(idx)))])
        test_idx = np.array(sorted(test_idx))
    else:
        test_idx = np.sort(rng.permutation(len(y))[: int(round(test_size * len(y)))])
    mask = np.zeros(len(y), dtype=bool)
    mask[test_idx] = True
    return X[~mask], X[mask], y[~mask], y[mask]


def kfold_indices(n, k=5, random_state=None):
    """Yield (train_idx, val_idx) for k shuffled folds."""
    rng = np.random.default_rng(random_state)
    folds = np.array_split(rng.permutation(n), k)
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train, val


def cross_val_score(model_factory, X, y, k=5, random_state=None, scorer=None):
    from .metrics import accuracy_score
    scorer = scorer or accuracy_score
    X, y = np.asarray(X), np.asarray(y)
    scores = []
    for tr, va in kfold_indices(len(y), k, random_state):
        model = model_factory().fit(X[tr], y[tr])
        scores.append(scorer(y[va], model.predict(X[va])))
    return np.array(scores)
