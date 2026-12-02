"""Pruebas de gobernanza y utilidades de ml/benchmark_audit.py (sin entrenar modelos)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import benchmark_audit as ba  # noqa: E402

ML = Path(__file__).parent
# download_emnist.py solo escribe las etiquetas al .npz (no las usa); los tests las nombran.
ALLOWED_TO_MENTION_LABELS = {"benchmark_audit.py", "download_emnist.py", "test_kmeans.py",
                             "test_benchmark_audit.py", "test_supervised_live.py"}


def test_only_benchmark_audit_reads_labels():
    """Regla académica: ningún otro módulo toca y_train / y_test."""
    offenders = [p.name for p in ML.glob("*.py")
                 if p.name not in ALLOWED_TO_MENTION_LABELS and re.search(r"\by_(train|test)\b", p.read_text())]
    assert offenders == []


def test_purity_and_contingency():
    y = np.array([0, 0, 1, 1, 1, 2])
    c = np.array([0, 0, 0, 1, 1, 1])
    cont = ba.contingency(y, c, 2)
    assert cont.shape == (2, ba.N_CLASSES) and cont.sum() == 6
    assert ba.purity(cont) == pytest.approx(4 / 6)


def test_top_confusions_ordering():
    names = [str(i) for i in range(ba.N_CLASSES)]
    y = np.array([4] * 10 + [9] * 10 + [1] * 10)
    pred = np.array([4] * 6 + [9] * 4 + [9] * 10 + [1] * 8 + [7] * 2)
    top = ba.top_confusions(y, pred, names, n=2)
    assert (top[0]["true"], top[0]["pred"], top[0]["count"]) == ("4", "9", 4)
    assert top[1]["count"] == 2 and top[0]["pct_of_true_class"] == 40.0


def test_illustrative_cluster_finds_merged_group():
    names = [str(i) for i in range(10)] + [chr(c) for c in range(65, 65 + 26)] + list("abdefghnqrt")
    cont = np.zeros((3, ba.N_CLASSES), dtype=int)
    i = {n: k for k, n in enumerate(names)}
    cont[0, i["0"]], cont[0, i["O"]], cont[0, i["5"]] = 45, 40, 5   # fusión 0/O
    cont[1, i["7"]] = 100                                           # clúster puro
    cont[2, i["4"]], cont[2, i["9"]] = 50, 48                       # fusión 4/9
    out = ba.illustrative_clusters(cont, names, n=8)
    assert {o["cluster"] for o in out[:2]} == {0, 2} and {o["merged_group"] for o in out[:2]} == {"0/O", "4/9"}


@pytest.mark.skipif(not ba.NIST_ZIP.exists(), reason="falta data/nist/gzip.zip")
def test_class_names_from_official_mapping():
    n = ba.class_names()
    assert len(n) == 47 and n[:10] == list("0123456789") and n[10] == "A" and n[36] == "a" and n[46] == "t"


def test_knn_l1_exact_matches_bruteforce():
    """La poda ‖·‖₁ ≥ ‖·‖₂² en [0, 1] no pierde vecinos: igual a fuerza bruta L1."""
    rng = np.random.default_rng(7)
    X = (rng.random((3000, 64)) ** 3).astype(np.float32)  # disperso como píxeles
    Q = (rng.random((120, 64)) ** 3).astype(np.float32)
    ind, dist, surv = ba.knn_l1_exact(X, Q, k=5, n_cand=16, block=32)
    ref = np.abs(Q[:, None, :] - X[None]).sum(2)
    np.testing.assert_allclose(dist, np.sort(ref, axis=1)[:, :5], rtol=1e-5)
    assert (surv >= 5).all() and (surv <= len(X)).all()  # la eficiencia real se mide en EMNIST


def test_vote_breaks_ties_with_nearest():
    nb = np.array([[3, 7, 7, 3, 1]])
    assert ba.vote(nb, 4).tolist() == [3]  # 2 votos vs 2 votos: gana el vecino más cercano
