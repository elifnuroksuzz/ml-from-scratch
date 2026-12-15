import numpy as np
import pytest


@pytest.fixture
def blobs():
    """Three well-separated Gaussian blobs in 2-D."""
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [5, 5], [0, 6]])
    X = np.vstack([rng.normal(c, 0.8, (60, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 60)
    return X, y


@pytest.fixture
def binary():
    """Linearly separable-ish binary data with 4 features."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    w = np.array([2.0, -1.0, 0.5, 0.0])
    y = (X @ w + 0.3 * rng.normal(size=300) > 0).astype(int)
    return X, y
