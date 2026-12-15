import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.naive_bayes import GaussianNB as SkGNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from mlscratch import (DecisionTreeClassifier, GaussianNB, KNNClassifier, LinearSVC,
                       MLPClassifier, RandomForestClassifier)
from mlscratch.metrics import accuracy_score
from mlscratch.model_selection import train_test_split


@pytest.fixture(scope="module")
def iris_split():
    X, y = load_iris(return_X_y=True)
    return train_test_split(X, y, test_size=0.3, random_state=0)


@pytest.fixture(scope="module")
def cancer_split():
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), ytr, yte


def test_knn_matches_sklearn(iris_split):
    Xtr, Xte, ytr, yte = iris_split
    ours = KNNClassifier(k=5).fit(Xtr, ytr).predict(Xte)
    ref = KNeighborsClassifier(n_neighbors=5).fit(Xtr, ytr).predict(Xte)
    assert (ours == ref).mean() >= 0.97  # may differ only on exact ties


def test_knn_distance_weights(iris_split):
    Xtr, Xte, ytr, yte = iris_split
    assert accuracy_score(yte, KNNClassifier(k=7, weights="distance").fit(Xtr, ytr).predict(Xte)) > 0.9


def test_gaussian_nb_matches_sklearn(iris_split):
    Xtr, Xte, ytr, yte = iris_split
    ours = GaussianNB().fit(Xtr, ytr)
    ref = SkGNB().fit(Xtr, ytr)
    np.testing.assert_allclose(ours.predict_proba(Xte), ref.predict_proba(Xte), atol=1e-6)


def test_tree_fits_training_data_and_generalises(iris_split):
    Xtr, Xte, ytr, yte = iris_split
    tree = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr)
    assert accuracy_score(ytr, tree.predict(Xtr)) == 1.0
    assert accuracy_score(yte, tree.predict(Xte)) > 0.85
    np.testing.assert_allclose(tree.feature_importances_.sum(), 1.0)


def test_tree_respects_max_depth(iris_split):
    Xtr, _, ytr, _ = iris_split
    for depth in (1, 2, 3):
        assert DecisionTreeClassifier(max_depth=depth).fit(Xtr, ytr).get_depth() <= depth


def test_tree_entropy_criterion(iris_split):
    Xtr, Xte, ytr, yte = iris_split
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=4).fit(Xtr, ytr)
    assert accuracy_score(yte, tree.predict(Xte)) > 0.85


def test_tree_xor():
    """XOR has zero impurity gain at the root; the tree must still split."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 10, dtype=float)
    y = np.array([0, 1, 1, 0] * 10)
    tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    assert accuracy_score(y, tree.predict(X)) == 1.0


def test_random_forest(cancer_split):
    Xtr, Xte, ytr, yte = cancer_split
    rf = RandomForestClassifier(n_estimators=50, oob_score=True, random_state=0).fit(Xtr, ytr)
    acc = accuracy_score(yte, rf.predict(Xte))
    assert acc > 0.93
    assert 0.85 < rf.oob_score_ <= 1.0
    np.testing.assert_allclose(rf.predict_proba(Xte).sum(axis=1), 1.0)


def test_forest_beats_single_stump(cancer_split):
    Xtr, Xte, ytr, yte = cancer_split
    stump = DecisionTreeClassifier(max_depth=1).fit(Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=30, random_state=1).fit(Xtr, ytr)
    assert accuracy_score(yte, rf.predict(Xte)) > accuracy_score(yte, stump.predict(Xte))


def test_linear_svc(cancer_split):
    Xtr, Xte, ytr, yte = cancer_split
    svm = LinearSVC(lam=0.01, n_epochs=30, random_state=0).fit(Xtr, ytr)
    assert accuracy_score(yte, svm.predict(Xte)) > 0.94


def test_linear_svc_rejects_multiclass(iris_split):
    Xtr, _, ytr, _ = iris_split
    with pytest.raises(ValueError):
        LinearSVC().fit(Xtr, ytr)


def test_mlp_learns_xor():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (400, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    mlp = MLPClassifier(hidden_layer_sizes=(16, 16), lr=1e-2, n_epochs=150, random_state=0).fit(X, y)
    assert accuracy_score(y, mlp.predict(X)) > 0.95
    assert mlp.loss_curve_[-1] < mlp.loss_curve_[0]


def test_mlp_backprop_matches_finite_differences():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(20, 3))
    y = rng.integers(0, 3, 20)
    mlp = MLPClassifier(hidden_layer_sizes=(4,), alpha=0.01, random_state=0)
    mlp.classes_ = np.arange(3)
    mlp._init_params([3, 4, 3], rng)
    Y = np.eye(3)[y]
    gW, _ = mlp._backward(mlp._forward(X), Y)
    eps = 1e-6
    for layer in range(2):
        W = mlp.W_[layer]
        num = np.zeros_like(W)
        for idx in np.ndindex(W.shape):
            old = W[idx]
            W[idx] = old + eps
            up = mlp.loss(X, Y)
            W[idx] = old - eps
            down = mlp.loss(X, Y)
            W[idx] = old
            num[idx] = (up - down) / (2 * eps)
        np.testing.assert_allclose(gW[layer], num, rtol=1e-4, atol=1e-7)


def test_mlp_on_iris(iris_split):
    Xtr, Xte, ytr, yte = iris_split
    mlp = MLPClassifier(hidden_layer_sizes=(32,), n_epochs=200, random_state=0).fit(Xtr, ytr)
    assert accuracy_score(yte, mlp.predict(Xte)) > 0.9


def test_string_labels_are_supported(iris_split):
    Xtr, Xte, ytr, yte = iris_split
    names = np.array(["setosa", "versicolor", "virginica"])
    for model in (KNNClassifier(), GaussianNB(), DecisionTreeClassifier(max_depth=3)):
        pred = model.fit(Xtr, names[ytr]).predict(Xte)
        assert set(pred) <= set(names)
        assert accuracy_score(names[yte], pred) > 0.85
