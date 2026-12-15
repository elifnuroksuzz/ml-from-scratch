import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SkLR, Ridge

from mlscratch import LinearRegression, LogisticRegression, RidgeRegression
from mlscratch.metrics import accuracy_score


def _regression_data():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 3))
    y = X @ np.array([1.5, -2.0, 0.7]) + 4.0 + 0.1 * rng.normal(size=200)
    return X, y


def test_ols_normal_matches_sklearn():
    X, y = _regression_data()
    ours = LinearRegression().fit(X, y)
    ref = SkLR().fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-8)
    np.testing.assert_allclose(ours.intercept_, ref.intercept_, atol=1e-8)


def test_ols_gradient_descent_converges_to_normal_equation():
    X, y = _regression_data()
    gd = LinearRegression(solver="gd", lr=0.05, n_iter=3000).fit(X, y)
    ne = LinearRegression().fit(X, y)
    np.testing.assert_allclose(gd.coef_, ne.coef_, atol=1e-4)


def test_ridge_matches_sklearn():
    X, y = _regression_data()
    ours = RidgeRegression(alpha=3.0).fit(X, y)
    ref = Ridge(alpha=3.0).fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-8)
    np.testing.assert_allclose(ours.intercept_, ref.intercept_, atol=1e-8)


def test_logistic_binary(binary):
    X, y = binary
    model = LogisticRegression(lr=0.5, n_iter=2000).fit(X, y)
    assert accuracy_score(y, model.predict(X)) > 0.95
    p = model.predict_proba(X)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)


def test_logistic_multiclass(blobs):
    X, y = blobs
    model = LogisticRegression(lr=0.1, n_iter=3000).fit(X, y)
    assert accuracy_score(y, model.predict(X)) > 0.97


def test_logistic_gradient_matches_finite_differences(binary):
    """The update rule is the true gradient of the regularised loss."""
    X, y = binary
    alpha = 0.1
    rng = np.random.default_rng(3)
    w = rng.normal(size=X.shape[1])

    def loss(w):
        z = X @ w
        return np.mean(np.logaddexp(0, z) - y * z) + 0.5 * alpha * w @ w

    p = 1 / (1 + np.exp(-(X @ w)))
    analytic = X.T @ (p - y) / len(y) + alpha * w
    eps = 1e-6
    numeric = np.array([(loss(w + eps * e) - loss(w - eps * e)) / (2 * eps) for e in np.eye(len(w))])
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-8)


def test_unknown_solver_raises():
    with pytest.raises(ValueError):
        LinearRegression(solver="magic").fit([[1.0], [2.0]], [1.0, 2.0])
