import numpy as np

from mlscratch import LogisticRegression
from mlscratch.metrics import confusion_matrix, r2_score
from mlscratch.model_selection import cross_val_score, kfold_indices, train_test_split


def test_stratified_split_keeps_class_ratio():
    y = np.array([0] * 80 + [1] * 20)
    X = np.arange(100).reshape(-1, 1)
    _, _, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
    assert len(yte) == 25 and yte.sum() == 5 and ytr.sum() == 15


def test_kfold_covers_every_index_once():
    seen = np.concatenate([va for _, va in kfold_indices(23, k=5, random_state=0)])
    np.testing.assert_array_equal(np.sort(seen), np.arange(23))


def test_cross_val_score(binary):
    X, y = binary
    scores = cross_val_score(lambda: LogisticRegression(lr=0.5, n_iter=500), X, y, k=5, random_state=0)
    assert scores.shape == (5,) and scores.mean() > 0.9


def test_metrics():
    assert r2_score([1, 2, 3], [1, 2, 3]) == 1.0
    np.testing.assert_array_equal(confusion_matrix(np.array([0, 1, 1]), np.array([0, 1, 0])), [[1, 0], [1, 1]])
