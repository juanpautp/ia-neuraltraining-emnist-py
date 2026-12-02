"""Pruebas de ml/kmeans_scratch.py. Ejecutar: .venv/bin/python -m pytest ml -q

Solo se leen X_train/X_test de data/emnist_balanced.npz; nunca y_train/y_test.
"""
from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import kmeans_scratch as km  # noqa: E402

NPZ = Path(__file__).resolve().parent.parent / "data" / "emnist_balanced.npz"


@pytest.fixture(scope="module")
def emnist_sample():
    if not NPZ.exists():
        pytest.skip("falta data/emnist_balanced.npz (ejecuta ml/download_emnist.py)")
    X = np.load(NPZ)["X_train"]  # acceso perezoso: solo se lee X_train
    idx = np.random.default_rng(0).choice(len(X), 4000, replace=False)
    return X[idx].reshape(-1, 784).astype(np.float32) / 255.0


@pytest.fixture(scope="module")
def blobs():
    rng = np.random.default_rng(1)
    centers = rng.normal(size=(5, 8)) * 6
    return np.concatenate([c + rng.normal(size=(200, 8)) for c in centers]).astype(np.float32)


# ------------------------------------------------------- regla académica ---
def test_no_labels_in_api():
    for fn in (km.fit, km.kmeans_plusplus, km.predict, km.assign, km.assign_metric,
               km.plusplus_metric, km.metric_dists, km.l1_dists):
        assert not {"y", "labels_true", "y_train", "y_test"} & set(inspect.signature(fn).parameters)


def test_source_never_touches_labels():
    src = Path(km.__file__).read_text()
    assert not re.search(r"\by_(train|test)\b", src)


# --------------------------------------------------------- componentes ---
def test_sq_dists_matches_bruteforce(blobs):
    C = blobs[:7]
    brute = ((blobs[:, None, :] - C[None]) ** 2).sum(-1)
    np.testing.assert_allclose(km.sq_dists(blobs, C), brute, rtol=1e-3, atol=1e-2)


def test_plusplus_returns_k_distinct_data_points(blobs):
    C = km.kmeans_plusplus(blobs, 5, np.random.default_rng(0))
    assert C.shape == (5, 8) and len({tuple(r) for r in C}) == 5
    assert all((blobs == c).all(1).any() for c in C)


def test_recovers_separated_blobs(blobs):
    r = km.fit(blobs, 5, seed=0, n_init=3)
    assert r.converged and np.bincount(r.labels).tolist() == [200] * 5


# ------------------------------------------------------------ historial ---
def test_history_contract_and_monotone(emnist_sample):
    r = km.fit(emnist_sample, 10, seed=0)
    h = r.history
    assert set(h[0]) == {"iter", "inertia", "delta", "delta_abs", "changed", "converged"}
    assert [x["iter"] for x in h] == list(range(len(h)))
    assert h[0]["changed"] == len(emnist_sample) and h[0]["delta"] is None
    inertias = [x["inertia"] for x in h]
    assert all(b <= a * (1 + 1e-5) for a, b in zip(inertias, inertias[1:]))
    assert h[-1]["converged"] and r.converged and not any(x["converged"] for x in h[:-1])
    assert r.n_iter == h[-1]["iter"] and np.isclose(r.inertia, inertias[-1])


def test_snapshots(emnist_sample):
    r = km.fit(emnist_sample, 10, seed=0)
    its = [i for i, _ in r.snapshots]
    assert its[0] == 0 and its[-1] == r.n_iter and its == sorted(set(its))
    assert all(c.shape == (10, 784) for _, c in r.snapshots)
    np.testing.assert_allclose(r.snapshots[-1][1], r.centers)


def test_labels_consistent_with_inertia(emnist_sample):
    r = km.fit(emnist_sample, 10, seed=0)
    d = ((emnist_sample - r.centers[r.labels]) ** 2).sum(1).sum()
    assert d == pytest.approx(r.inertia, rel=1e-3)


# ------------------------------------------- equivalencia con scikit-learn ---
def test_inertia_matches_sklearn(emnist_sample):
    from sklearn.cluster import KMeans
    for k in (10, 20):
        sk = KMeans(n_clusters=k, n_init=10, random_state=0).fit(emnist_sample).inertia_
        ours = km.fit(emnist_sample, k, seed=0, n_init=10).inertia
        assert ours == pytest.approx(sk, rel=0.02), (k, ours, sk)


def test_minibatch_close_to_full_batch(emnist_sample):
    full = km.fit(emnist_sample, 10, seed=0, n_init=3).inertia
    mb = km.fit(emnist_sample, 10, seed=0, n_init=3, batch_size=512, tol=1e-3).inertia
    assert mb == pytest.approx(full, rel=0.06)


def test_empty_cluster_is_reseeded():
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal(loc=m, scale=0.1, size=(50, 3)) for m in (0, 5, 10)]).astype(np.float32)
    far = np.full((1, 3), 1000, dtype=np.float32)  # centroide inicial que no captura nada
    r = km.fit(X, 3, init_centers=np.vstack([X[:1], X[1:2], far]), max_iter=30)
    assert np.bincount(r.labels, minlength=3).tolist() == [50, 50, 50]


# -------------------------------------- variantes por métrica (coseno, L1) ---
@pytest.mark.parametrize("metric", km.METRICS)
def test_variants_have_no_labels_and_converge_monotone(emnist_sample, metric):
    """Las 3 variantes: firma solo con X, objetivo monótono no creciente y convergencia."""
    assert not {"y", "labels_true", "y_train", "y_test"} & set(inspect.signature(km.fit).parameters)
    r = km.fit(emnist_sample, 10, seed=0, metric=metric)
    obj = [h["inertia"] for h in r.history]
    assert all(b <= a * (1 + 1e-5) for a, b in zip(obj, obj[1:])), metric
    assert r.converged and r.metric == metric and r.history[-1]["converged"]
    assert len(np.unique(r.labels)) == 10


def test_l1_dists_matches_bruteforce_across_blocks(monkeypatch):
    rng = np.random.default_rng(5)
    X = rng.random((300, 20), dtype=np.float32)
    C = rng.random((7, 20), dtype=np.float32)
    monkeypatch.setattr(km, "L1_BLOCK_ELEMS", 7 * 20 * 13)  # bloques de 13 filas -> varios hilos
    ref = np.abs(X[:, None, :] - C[None]).sum(2)
    np.testing.assert_allclose(km.l1_dists(X, C), ref, rtol=1e-5)


def test_spherical_centers_unit_norm_and_cosine_assignment(emnist_sample):
    r = km.fit(emnist_sample, 12, seed=0, metric="cosine", tol=0.0, max_iter=400)  # punto fijo
    assert r.history[-1]["changed"] == 0
    np.testing.assert_allclose(np.linalg.norm(r.centers, axis=1), 1.0, rtol=1e-4)
    Xn = emnist_sample / np.linalg.norm(emnist_sample, axis=1, keepdims=True)
    np.testing.assert_array_equal(r.labels, (Xn @ r.centers.T).argmax(1))
    assert r.inertia == pytest.approx(float((1 - (Xn * r.centers[r.labels]).sum(1)).sum()), rel=1e-3)
    # la media normalizada L2 es el punto fijo: un paso extra no cambia los centroides
    mean = np.stack([Xn[r.labels == j].sum(0) for j in range(12)])
    np.testing.assert_allclose(r.centers, mean / np.linalg.norm(mean, axis=1, keepdims=True), atol=1e-4)


def test_kmedians_centers_are_coordinatewise_medians(emnist_sample):
    r = km.fit(emnist_sample, 8, seed=0, metric="manhattan", tol=0.0, max_iter=400)  # punto fijo
    assert r.converged and r.history[-1]["changed"] == 0
    med = np.stack([np.median(emnist_sample[r.labels == j], axis=0) for j in range(8)])
    np.testing.assert_allclose(r.centers, med, atol=1e-6)
    l1 = np.abs(emnist_sample - r.centers[r.labels]).sum(1).sum()
    assert l1 == pytest.approx(r.inertia, rel=1e-3)


@pytest.mark.parametrize("metric", ["cosine", "manhattan"])
def test_variants_recover_separated_blobs(blobs, metric):
    r = km.fit(blobs, 5, seed=0, n_init=3, metric=metric)
    assert r.converged and sorted(np.bincount(r.labels).tolist()) == [200] * 5


@pytest.mark.parametrize("metric", km.METRICS)
def test_predict_matches_fit_assignment(emnist_sample, metric):
    r = km.fit(emnist_sample, 10, seed=0, metric=metric)
    lab, d = km.predict(emnist_sample, r.centers, metric=metric)
    assert (lab == r.labels).mean() > 0.999
    assert float(d.sum()) == pytest.approx(r.inertia, rel=1e-3)


def test_minibatch_rejected_for_non_euclidean(blobs):
    with pytest.raises(ValueError):
        km.fit(blobs, 3, metric="manhattan", batch_size=64)
