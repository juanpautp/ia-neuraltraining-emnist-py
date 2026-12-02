"""Pruebas del motor en vivo (Fase 6): backend/server.py + backend/engine.py.

Ejecutar: .venv/bin/python -m pytest ml -q

Regla académica: el backend solo lee X_train; estas pruebas verifican que ningún archivo de
backend/ nombre las etiquetas (los tokens se arman por partes para no activar el escaneo de ml/).
"""
from __future__ import annotations

import base64
import inspect
import json
import re
import sys
import threading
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
LABEL_TOKENS = re.compile(r"\b(" + "y_" + "train|" + "y_" + "test)\\b")


def test_backend_never_touches_labels():
    """Regla académica: ni server.py ni engine.py importan ni nombran las etiquetas.

    Única excepción (Fase 7): backend/supervised_engine.py, el motor KNN/MLP/auditoría.
    """
    files = sorted((ROOT / "backend").glob("*.py"))
    assert {f.name for f in files} >= {"server.py", "engine.py"}
    assert [f.name for f in files if f.name != "supervised_engine.py" and LABEL_TOKENS.search(f.read_text())] == []


def test_backend_signatures_take_only_X():
    import engine
    import kmeans_scratch as km

    assert "on_iter" in inspect.signature(km.fit).parameters
    for fn in (engine.own_distance, engine.davies_bouldin, engine.LiveEngine.run):
        assert not {"y", "labels_true", "target"} & set(inspect.signature(fn).parameters)


# --------------------------------------------------------------- endpoints ---
@pytest.fixture(scope="module")
def client():
    if not NPZ.exists():
        pytest.skip("falta data/emnist_balanced.npz (ejecuta ml/download_emnist.py)")
    import server

    with TestClient(server.app) as c:
        yield c


def stream(client, body: dict) -> list[tuple[str, dict]]:
    """Consume la respuesta SSE y devuelve [(evento, datos)]."""
    events, name = [], None
    with client.stream("POST", "/api/kmeans/run", json=body) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                events.append((name, json.loads(line[6:])))
    return events


def test_health_confirms_live_engine(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["engine"] == "live" and h["ready"] is True
    assert h["n_train"] == 112800 and h["labels_used"] is False and h["map_points"] == 6000
    assert h["limits"]["k"] == [2, 300]


@pytest.mark.parametrize("metric,space", [("euclidean", "raw_784d"), ("euclidean", "pca_50d"),
                                          ("cosine", "raw_784d"), ("manhattan", "raw_784d")])
def test_run_streams_iterations_and_returns_frontend_package(client, metric, space):
    k = 7
    ev = stream(client, {"k": k, "metric": metric, "space": space, "max_iter": 6, "seed": 3, "sample_size": 2000})
    names = [n for n, _ in ev]
    assert names[0] == "start" and names[-1] == "done" and names.count("done") == 1
    assert "error" not in names and "phase" in names
    iters = [d for n, d in ev if n == "iter"]
    assert [d["iter"] for d in iters] == list(range(len(iters))) and len(iters) >= 2
    for d in iters:
        assert {"iter", "inertia", "delta", "changed", "converged", "xy"} <= d.keys()
        assert np.array(d["xy"]).shape == (k, 2)
    inertia = [d["inertia"] for d in iters]
    assert all(b <= a * (1 + 1e-5) for a, b in zip(inertia, inertia[1:]))  # monótona no creciente

    pkg = ev[-1][1]
    meta, raw = pkg["meta"], base64.b64decode(pkg["bin_b64"])
    assert meta["k"] == k and meta["labels_used"] is False and meta["metric"] == metric and meta["space"] == space
    assert len(meta["clusters"]) == k and len(meta["history"]) == len(iters)
    assert meta["metrics"]["n_fit"] == 2000 and meta["live"]["n_fit"] == 2000
    for key in ("inertia_784d", "silhouette", "davies_bouldin", "n_iter", "converged"):
        assert meta["metrics"][key] is not None
    # el .bin respeta el layout que lee el frontend: 6 000 etiquetas y 6 vecinos reales por clúster
    sec = meta["bin"]["sections"]
    assert sec["sample_labels"]["shape"] == [6000] and sec["neighbors"]["shape"] == [k, 6, 784]
    assert sec["snapshots"]["shape"][1:] == [k, 784]
    lab = np.frombuffer(raw, np.uint8, 6000, sec["sample_labels"]["offset"])
    assert lab.max() < k
    assert sum(c["count"] for c in meta["clusters"]) == 2000
    assert all(len(c["neighbors_idx"]) == 6 for c in meta["clusters"])
    last_it = meta["snapshots"][-1]["iter"]
    assert last_it == iters[-1]["iter"] and np.array(meta["snapshots"][-1]["xy"]).shape == (k, 2)


def test_k_up_to_300_uses_uint16_labels(client):
    """K=300 (> 256) exige etiquetas uint16 en el .bin y mantiene el layout que lee el frontend."""
    ev = stream(client, {"k": 300, "metric": "euclidean", "space": "pca_50d", "max_iter": 5, "seed": 1, "sample_size": 10000})
    assert ev[-1][0] == "done"
    meta, raw = ev[-1][1]["meta"], base64.b64decode(ev[-1][1]["bin_b64"])
    sec = meta["bin"]["sections"]
    assert sec["sample_labels"]["dtype"] == "<u2" and len(meta["clusters"]) == 300
    lab = np.frombuffer(raw, "<u2", 6000, sec["sample_labels"]["offset"])
    assert lab.max() < 300 and lab.max() > 255
    assert sec["neighbors"]["shape"] == [300, 6, 784]


def test_full_run_reproduces_precomputed_artifact(client):
    """Con la muestra completa y seed=42 el motor en vivo reproduce artifacts/runs/raw_784d_k10."""
    ref_json = ROOT / "artifacts" / "runs" / "raw_784d_k10.json"
    if not ref_json.exists():
        pytest.skip("faltan artifacts/")
    ref = json.loads(ref_json.read_text())
    ev = stream(client, {"k": 10, "metric": "euclidean", "space": "raw_784d", "max_iter": 100, "seed": 42,
                         "sample_size": 112800})
    meta, raw = ev[-1][1]["meta"], base64.b64decode(ev[-1][1]["bin_b64"])
    assert meta["metrics"]["n_iter"] == ref["metrics"]["n_iter"]
    assert meta["metrics"]["inertia"] == pytest.approx(ref["metrics"]["inertia"], rel=1e-9)
    assert meta["metrics"]["silhouette"] == pytest.approx(ref["metrics"]["silhouette"], abs=1e-6)
    ref_bin = (ROOT / "artifacts" / "runs" / "raw_784d_k10.bin").read_bytes()
    a = np.frombuffer(ref_bin, np.uint8, 6000, ref["bin"]["sections"]["sample_labels"]["offset"])
    b = np.frombuffer(raw, np.uint8, 6000, meta["bin"]["sections"]["sample_labels"]["offset"])
    assert np.array_equal(a, b)
    assert meta["clusters"][0]["neighbors_idx"] == ref["clusters"][0]["neighbors_idx"]


@pytest.mark.parametrize("body", [
    {"k": 1}, {"k": 301}, {"k": 5, "max_iter": 4}, {"k": 5, "max_iter": 101}, {"k": 5, "metric": "chebyshev"},
    {"k": 5, "space": "umap"}, {"k": 5, "metric": "cosine", "space": "pca_50d"},
    {"k": 300, "sample_size": 1000, "metric": "euclidean", "max_iter": 5, "seed": -1},
    {"k": 5, "sample_size": 999999}, {"k": 5, "sample_size": 10},
])
def test_invalid_parameters_are_rejected(client, body):
    assert client.post("/api/kmeans/run", json=body).status_code == 422


def test_second_run_is_rejected_while_busy(client):
    import server

    assert server.app.state.engine.lock.acquire(blocking=False)
    try:
        r = client.post("/api/kmeans/run", json={"k": 5, "sample_size": 1000, "max_iter": 5})
        assert r.status_code == 409
    finally:
        server.app.state.engine.lock.release()
    assert client.post("/api/kmeans/run", json={"k": 5, "sample_size": 1000, "max_iter": 5}).status_code == 200


def test_cancel_aborts_fit(client):
    import engine
    import server

    eng = server.app.state.engine
    cancel, seen = threading.Event(), []

    def emit(name, data):
        seen.append(name)
        if name == "iter" and data["iter"] == 1:
            cancel.set()

    with pytest.raises(engine.Cancelled):
        eng.run({"k": 5, "metric": "euclidean", "space": "raw_784d", "max_iter": 50, "seed": 1,
                 "sample_size": 2000}, emit, cancel)
    assert "done" not in seen and seen.count("iter") <= 3
