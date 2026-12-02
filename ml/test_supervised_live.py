"""Pruebas del motor supervisado en vivo (Fase 7): KNN, MLP y auditoría post-hoc de K-Means.

Ejecutar: .venv/bin/python -m pytest ml -q

Gobernanza: backend/supervised_engine.py (y ml/benchmark_audit.py) son los únicos autorizados a leer
y_train / y_test. Aquí se comprueba que K-Means (ml/kmeans_scratch.py y backend/engine.py) y el
enrutador (backend/server.py) siguen 100 % libres de etiquetas y que engine.py no importa el motor
supervisado. Este archivo nombra las etiquetas a propósito (como test_kmeans.py).
"""
from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ml"))

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

NPZ = ROOT / "data" / "emnist_balanced.npz"
LABELS = re.compile(r"\by_(train|test)\b")


# --------------------------------------------------------------- gobernanza ---
@pytest.mark.parametrize("rel", ["ml/kmeans_scratch.py", "backend/engine.py", "backend/server.py"])
def test_kmeans_side_is_label_free(rel):
    assert not LABELS.search((ROOT / rel).read_text()), f"{rel} no puede nombrar las etiquetas"


def test_engine_does_not_import_supervised_engine():
    src = (ROOT / "backend" / "engine.py").read_text()
    assert not re.search(r"^\s*(from|import)\s+(supervised_engine|benchmark_audit)\b", src, re.M)


def test_only_authorized_modules_read_labels():
    allowed = {"backend/supervised_engine.py", "ml/benchmark_audit.py", "ml/download_emnist.py"}
    tests = {p.relative_to(ROOT).as_posix() for p in (ROOT / "ml").glob("test_*.py")}
    offenders = [p.relative_to(ROOT).as_posix() for d in ("ml", "backend") for p in (ROOT / d).glob("*.py")
                 if LABELS.search(p.read_text()) and p.relative_to(ROOT).as_posix() not in allowed | tests]
    assert offenders == []
    assert "y_train" in (ROOT / "backend" / "supervised_engine.py").read_text()  # el motor autorizado sí las lee


# --------------------------------------------------------------- endpoints ---
@pytest.fixture(scope="module")
def client():
    if not NPZ.exists():
        pytest.skip("falta data/emnist_balanced.npz")
    import server

    with TestClient(server.app) as c:
        yield c


@pytest.fixture(scope="module")
def digit():
    """Un dígito real de test (solo píxeles) para probar los endpoints de predicción."""
    return (np.load(NPZ)["X_test"][0].reshape(784).astype(np.float32) / 255.0).tolist()


def sse(client, url, body):
    events, name = [], None
    with client.stream("POST", url, json=body) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                events.append((name, json.loads(line[6:])))
    return events


def test_health_reports_supervised_engine(client):
    h = client.get("/api/health").json()
    assert h["supervised"]["n_test"] == 18800 and h["supervised"]["n_classes"] == 47


def test_predict_without_active_model_is_404(client, digit):
    import server

    server.app.state.sup.knn = server.app.state.sup.mlp = None
    assert client.post("/api/knn/predict", json={"pixels": digit}).status_code == 404
    assert client.post("/api/mlp/predict", json={"pixels": digit}).status_code == 404


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
def test_knn_run_and_predict(client, digit, metric):
    k = 5
    r = client.post("/api/knn/run", json={"k": k, "metric": metric, "train_size": 20000, "test_size": 1500})
    assert r.status_code == 200
    m = r.json()
    assert m["family"] == "knn" and m["metric"] == metric and m["live"] is True
    assert 0.55 < m["accuracy_test"] <= 1 and 0.5 < m["macro_f1_test"] <= 1  # EMNIST balanced, 20 000 train
    assert m["n_train"] == 20000 and m["n_test_evaluated"] == 1500
    assert m["model_size_bytes"] == 20000 * 784 * 4 + 20000 * 8
    assert m["inference_time_s"] > 0 and m["fit_time_s"] >= 0 and m["per_query_ms"] > 0
    conf = m["top_confusions"]
    assert 1 <= len(conf) <= 8 and all(c["count"] > 0 and c["true"] != c["pred"] for c in conf)
    assert conf == sorted(conf, key=lambda c: -c["count"])

    p = client.post("/api/knn/predict", json={"pixels": digit}).json()
    assert p["k"] == k and p["metric"] == metric and len(p["neighbors"]) == k
    thumbs = np.frombuffer(base64.b64decode(p["thumbs_b64"]), np.uint8)
    assert thumbs.size == k * 784 and thumbs.max() <= 255
    dists = [n["dist"] for n in p["neighbors"]]
    assert dists == sorted(dists)
    assert p["pred_name"] in {n["name"] for n in p["neighbors"]}
    # los vecinos son muestras reales de train: el índice global apunta a esa etiqueta
    y_train = np.load(NPZ)["y_train"]
    assert all(y_train[n["index"]] == n["label"] for n in p["neighbors"])


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
def test_knn_k_up_to_300_limits_thumbnails_but_votes_with_all(client, digit, metric):
    """K=300 es válido: el voto usa los 300 vecinos, pero solo los 20 más cercanos llevan miniatura."""
    r = client.post("/api/knn/run", json={"k": 300, "metric": metric, "train_size": 5000, "test_size": 300})
    assert r.status_code == 200 and r.json()["hyperparameters"]["k"] == 300
    p = client.post("/api/knn/predict", json={"pixels": digit}).json()
    assert p["k"] == 300 and len(p["neighbors"]) == 300
    assert p["thumbs_shown"] == 20 and np.frombuffer(base64.b64decode(p["thumbs_b64"]), np.uint8).size == 20 * 784
    assert sum(v["count"] for v in p["votes"]) <= 300 and p["votes"][0]["count"] >= p["votes"][-1]["count"]
    d = [n["dist"] for n in p["neighbors"]]
    assert d == sorted(d)
    # con K pequeño se devuelven tantas miniaturas como vecinos
    client.post("/api/knn/run", json={"k": 6, "metric": metric, "train_size": 5000, "test_size": 300})
    q = client.post("/api/knn/predict", json={"pixels": digit}).json()
    assert q["thumbs_shown"] == 6 and np.frombuffer(base64.b64decode(q["thumbs_b64"]), np.uint8).size == 6 * 784


def test_param_limits_at_the_boundaries():
    """Topes nuevos: k ≤ 300 y epochs ≤ 5000 (un valor más → 422, comprobado arriba)."""
    import server

    assert server.KnnParams(k=300).k == 300 and server.MlpParams(epochs=5000).epochs == 5000


def test_knn_l1_equals_bruteforce_on_subset(client):
    """El KNN L1 del motor (con poda) coincide con L1 por fuerza bruta sobre el mismo subconjunto."""
    import server

    sup = server.app.state.sup
    sup.knn_run(7, "manhattan", 3000, 100)
    m = sup.knn
    q = sup.Xte[:20]
    from benchmark_audit import knn_l1_exact

    ind, dist, _ = knn_l1_exact(m["Xtr"], q, 7, n_cand=m["n_cand"])
    ref = np.abs(q[:, None, :] - m["Xtr"][None]).sum(2)
    np.testing.assert_allclose(dist, np.sort(ref, axis=1)[:, :7], rtol=1e-5)


@pytest.mark.parametrize("body", [
    {"k": 0}, {"k": 301}, {"metric": "chebyshev"}, {"train_size": 10}, {"test_size": 99999}, {"train_size": 999999},
])
def test_knn_invalid_parameters(client, body):
    assert client.post("/api/knn/run", json=body).status_code == 422


def test_predict_validates_pixels(client):
    assert client.post("/api/knn/predict", json={"pixels": [0.0] * 10}).status_code == 422
    assert client.post("/api/mlp/predict", json={"pixels": [0.0] * 785}).status_code == 422


def test_mlp_streams_epochs_and_activates_model(client, digit):
    ev = sse(client, "/api/mlp/run", {"hidden_units": 64, "lr": 0.003, "epochs": 5, "batch_size": 256, "seed": 7,
                                       "train_size": 20000})
    names = [n for n, _ in ev]
    assert names[0] == "start" and names[-1] == "done" and "error" not in names and "phase" in names
    epochs = [d for n, d in ev if n == "epoch"]
    assert [e["epoch"] for e in epochs] == [1, 2, 3, 4, 5]
    for e in epochs:
        assert {"train_loss", "val_acc", "val_loss", "elapsed_s"} <= e.keys() and np.isfinite(e["train_loss"])
    assert epochs[-1]["train_loss"] < epochs[0]["train_loss"] and epochs[-1]["val_acc"] > epochs[0]["val_acc"]
    done = ev[-1][1]
    assert done["family"] == "mlp" and done["live"] is True and 0.6 < done["accuracy_test"] <= 1
    assert done["model_size_bytes"] == 4 * (784 * 64 + 64 + 64 * 47 + 47) and done["hyperparameters"]["tuned_on_test"] is False
    assert done["n_test_evaluated"] == 18800 and len(done["history"]) == 5 and done["top_confusions"]
    p = client.post("/api/mlp/predict", json={"pixels": digit}).json()
    probs = [t["prob"] for t in p["top5"]]
    assert len(probs) == 5 and probs == sorted(probs, reverse=True) and 0 < sum(probs) <= 1 + 1e-6
    assert p["pred_name"] == p["top5"][0]["name"] and p["id"] == done["id"]


def test_mlp_rejects_bad_params_and_divergence(client):
    for body in ({"hidden_units": 4}, {"lr": 0}, {"lr": 5}, {"epochs": 0}, {"epochs": 5001}, {"batch_size": 8}):
        assert client.post("/api/mlp/run", json=body).status_code == 422
    ev = sse(client, "/api/mlp/run", {"hidden_units": 32, "lr": 1.0, "epochs": 3, "batch_size": 64, "train_size": 1000})
    assert ev[-1][0] in {"done", "error"}  # lr=1.0 puede divergir: debe terminar con un evento, no colgarse


def test_mlp_cancel_and_busy(client):
    import server

    sup = server.app.state.sup
    import supervised_engine as se
    import threading

    cancel, seen = threading.Event(), []

    def emit(name, data):
        seen.append(name)
        if name == "epoch":
            cancel.set()

    with pytest.raises(se.Cancelled):
        sup.mlp_run({"hidden_units": 32, "lr": 1e-3, "epochs": 20, "batch_size": 128, "seed": 1, "train_size": 2000}, emit, cancel)
    assert "done" not in seen and seen.count("epoch") <= 2
    assert sup.lock.acquire(blocking=False)
    try:
        assert client.post("/api/knn/run", json={"k": 3, "train_size": 1000, "test_size": 100}).status_code == 409
        assert client.post("/api/mlp/run", json={"train_size": 1000}).status_code == 409
    finally:
        sup.lock.release()


# ------------------------------------------------- auditoría post-hoc de K-Means ---
def test_audit_live_kmeans_posthoc(client):
    ev = sse(client, "/api/kmeans/run", {"k": 30, "metric": "euclidean", "space": "pca_50d", "max_iter": 8, "seed": 5,
                                          "sample_size": 10000})
    run_id = ev[0][1]["id"]
    assert ev[-1][0] == "done" and ev[-1][1]["meta"]["labels_used"] is False
    r = client.post("/api/kmeans/audit-live", json={"run_id": run_id})
    assert r.status_code == 200
    a = r.json()["audit"]
    assert a["trained_with_labels"] is False and a["n_fit"] == 10000 and a["n_clusters_used"] <= 30
    assert 1 / 30 < a["purity_train"] <= 1 and 1 / 30 < a["purity_test"] <= 1
    assert 0 < a["nmi_train"] < 1 and 0 < a["ari_test"] < 1 and a["model_size_bytes"] > 30 * 50 * 4
    assert a["majority_vote_accuracy_test"] <= a["purity_test"] + 1e-9
    assert client.post("/api/kmeans/audit-live", json={"run_id": "live_999_nope"}).status_code == 404
