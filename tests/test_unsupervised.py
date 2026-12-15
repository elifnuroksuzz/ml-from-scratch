import numpy as np
from sklearn.decomposition import PCA as SkPCA
from sklearn.metrics import adjusted_rand_score

from mlscratch import PCA, KMeans


def test_kmeans_recovers_blobs(blobs):
    X, y = blobs
    km = KMeans(n_clusters=3, random_state=0).fit(X)
    assert adjusted_rand_score(y, km.labels_) > 0.95
    np.testing.assert_array_equal(km.predict(X), km.labels_)


def test_kmeans_inertia_decreases_with_k(blobs):
    X, _ = blobs
    inertias = [KMeans(n_clusters=k, random_state=0).fit(X).inertia_ for k in (1, 2, 3, 4)]
    assert all(a >= b for a, b in zip(inertias, inertias[1:]))


def test_pca_matches_sklearn_up_to_sign():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 5)) @ rng.normal(size=(5, 5))
    ours = PCA(n_components=3).fit(X)
    ref = SkPCA(n_components=3).fit(X)
    np.testing.assert_allclose(ours.explained_variance_, ref.explained_variance_, rtol=1e-8)
    np.testing.assert_allclose(np.abs(ours.components_), np.abs(ref.components_), atol=1e-8)


def test_pca_full_rank_reconstruction_is_exact():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 4))
    pca = PCA().fit(X)
    np.testing.assert_allclose(pca.inverse_transform(pca.transform(X)), X, atol=1e-10)
    np.testing.assert_allclose(pca.explained_variance_ratio_.sum(), 1.0)


def test_pca_components_are_orthonormal():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(80, 6))
    C = PCA(n_components=4).fit(X).components_
    np.testing.assert_allclose(C @ C.T, np.eye(4), atol=1e-10)
