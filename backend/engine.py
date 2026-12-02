"""Motor K-Means en vivo (Fase 6): carga X_train una sola vez y ajusta con parámetros del usuario.

Regla académica (CLAUDE.md): este módulo solo lee la clave X_train de data/emnist_balanced.npz.
El ajuste llama a `ml/kmeans_scratch.fit(X, ...)`, que no acepta etiquetas; nada de lo que se
calcula aquí (siembra, K, filtrado, métricas) usa información de clase.

El paquete final replica el formato de los artefactos de Fase 1 (`runs/*.json` + `.bin`) para que
el frontend lo trate igual que una corrida precalculada:
  meta  = JSON de la corrida (history, clusters, snapshots, metrics, layout del .bin)
  bin   = sample_labels u1[S] · sample_dist <f2[S] · snapshots u1[T,k,784] · neighbors u1[k,6,784]
Las etiquetas del mapa (S = 6 000 puntos de scatter_base) se obtienen asignando esos puntos a los
centroides finales; los vecinos reales y las estadísticas por clúster salen de la muestra de ajuste.
"""
from __future__ import annotations

import base64
import itertools
import json
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
import kmeans_scratch as km  # noqa: E402
from run_unsupervised_experiments import (  # noqa: E402
    ALGORITHM, FORMAT_VERSION, INIT, N_BINS, N_NEIGHBORS, BinWriter, inertia_in_pixels, r, to_u8,
)

NPZ = ROOT / "data" / "emnist_balanced.npz"
SCATTER_JSON = ROOT / "artifacts" / "scatter_base.json"
SPACES = ("raw_784d", "pca_50d")
K_RANGE = (2, 300)
ITER_RANGE = (5, 100)
SAMPLE_RANGE = (1000, 112800)
SNAPSHOT_BUDGET = 4_000_000  # bytes: snapshots densos (una por iteración) mientras quepan
SILHOUETTE_SAMPLE = {"euclidean": 10000, "cosine": 10000, "manhattan": 3000}  # L1 = O(n²·784)


class Cancelled(Exception):
    """El cliente cerró la conexión: se aborta el ajuste en la siguiente iteración."""


def own_distance(X: np.ndarray, C: np.ndarray, labels: np.ndarray, metric: str, chunk: int = 8192) -> np.ndarray:
    """Distancia de cada punto a SU centroide (no a los k): O(n·d), sin matriz n×k.

    euclidean -> ‖x − c‖₂ (no al cuadrado); cosine -> 1 − x̂·ĉ; manhattan -> ‖x − c‖₁.
    """
    out = np.empty(len(X), dtype=np.float32)
    Cn = km.normalize_rows(C) if metric == "cosine" else C
    for s in range(0, len(X), chunk):
        xb, c = X[s:s + chunk], Cn[labels[s:s + chunk]]
        if metric == "euclidean":
            d = xb - c
            out[s:s + chunk] = np.sqrt(np.einsum("ij,ij->i", d, d))
        elif metric == "manhattan":
            out[s:s + chunk] = np.abs(xb - c).sum(axis=1)
        else:
            out[s:s + chunk] = np.maximum(0.0, 1.0 - np.einsum("ij,ij->i", km.normalize_rows(xb), c))
    return out


def davies_bouldin(dist: np.ndarray, labels: np.ndarray, C: np.ndarray, metric: str) -> float:
    """Davies-Bouldin con la distancia de la variante: media_i max_j (S_i + S_j) / d(c_i, c_j)."""
    k = len(C)
    cnt = np.bincount(labels, minlength=k)
    S = np.bincount(labels, weights=dist.astype(np.float64), minlength=k) / np.maximum(cnt, 1)
    Cm = km.normalize_rows(C) if metric == "cosine" else C
    M = km.metric_dists(Cm, Cm, metric).astype(np.float64)
    if metric == "euclidean":
        M = np.sqrt(M)  # metric_dists devuelve L2²
    np.fill_diagonal(M, np.inf)
    return float(((S[:, None] + S[None, :]) / np.maximum(M, 1e-12)).max(axis=1).mean())


class LiveEngine:
    """Estado en memoria del motor: X_train, su proyección PCA(50) y el plano PCA(2) del mapa."""

    def __init__(self, npz: Path = NPZ, scatter_json: Path = SCATTER_JSON):
        t0 = time.perf_counter()
        z = np.load(npz)
        Xtr = z["X_train"]  # acceso perezoso: solo esta clave se lee del .npz
        self.X = Xtr.reshape(len(Xtr), -1).astype(np.float32) / 255.0
        self.n = len(self.X)

        # PCA 50D: misma configuración que ml/run_unsupervised_experiments.py (solo X_train)
        self.pca50 = PCA(n_components=50, svd_solver="covariance_eigh").fit(self.X)
        self.X50 = self.pca50.transform(self.X).astype(np.float32)
        self.var50 = float(self.pca50.explained_variance_ratio_.sum())
        self.mean_norm = float(np.linalg.norm(self.X, axis=1).mean())  # escala de centroides coseno

        # plano 2D exportado del mapa (scatter_base.json) y los 6 000 puntos fijos del mapa
        sb = json.loads(scatter_json.read_text())
        self.mean2 = np.asarray(sb["pca_2d_mean"], dtype=np.float64)
        self.comp2 = np.asarray(sb["pca_2d_components"], dtype=np.float64)
        sec = sb["bin"]["sections"]["sample_idx"]
        with open(scatter_json.parent / sb["bin"]["file"], "rb") as f:
            f.seek(sec["offset"])
            self.map_idx = np.frombuffer(f.read(4 * int(np.prod(sec["shape"]))), dtype="<u4").astype(np.int64)
        self.map_raw = self.X[self.map_idx]
        self.map_50 = self.X50[self.map_idx]

        self.load_s = time.perf_counter() - t0
        self.lock = threading.Lock()  # una sola corrida a la vez (el ajuste ya usa todos los hilos)
        # últimas corridas (centroides + asignación de la muestra) para la auditoría post-hoc (Comparativa)
        self.runs: OrderedDict[str, dict] = OrderedDict()
        self._counter = itertools.count(1)

    # --------------------------------------------------------------- utilidades
    def info(self) -> dict:
        return {"status": "ok", "engine": "live", "ready": True, "n_train": self.n, "dims": 784,
                "pca_50d_variance": round(self.var50, 5), "labels_used": False,
                "map_points": int(len(self.map_idx)), "load_s": round(self.load_s, 2),
                "limits": {"k": list(K_RANGE), "max_iter": list(ITER_RANGE),
                           "sample_size": [SAMPLE_RANGE[0], self.n]}}

    def _to_px(self, space: str, metric: str):
        if metric == "cosine":
            return lambda C: np.asarray(C) * self.mean_norm  # solo para ver/medir en píxeles
        return (lambda C: np.asarray(C)) if space == "raw_784d" else self.pca50.inverse_transform

    def _proj(self, P) -> np.ndarray:
        return (np.asarray(P, np.float64) - self.mean2) @ self.comp2.T

    # --------------------------------------------------------------- corrida
    def run(self, p: dict, emit: Callable[[str, dict], None], cancel: threading.Event) -> None:
        """Ajusta K-Means con `p` (k, metric, space, max_iter, seed, sample_size), emitiendo eventos."""
        k, metric, space = p["k"], p["metric"], p["space"]
        max_iter, seed = p["max_iter"], p["seed"]
        n_fit = min(p["sample_size"], self.n)
        if k > n_fit:
            raise ValueError("K no puede superar el tamaño de la muestra")
        if space == "pca_50d" and metric != "euclidean":
            raise ValueError("pca_50d solo está disponible con la métrica euclidean")
        t_all = time.perf_counter()

        full = n_fit >= self.n
        sub = np.arange(self.n) if full else np.sort(np.random.default_rng([seed, 7]).choice(self.n, n_fit, replace=False))
        Xpix = self.X if full else self.X[sub]
        Xs = Xpix if space == "raw_784d" else (self.X50 if full else self.X50[sub])
        to_px = self._to_px(space, metric)
        run_id = f"live_{next(self._counter):03d}_{space}_{metric}_k{k}"
        emit("start", {"id": run_id, "k": k, "metric": metric, "space": space, "max_iter": max_iter, "seed": seed,
                       "n_fit": int(n_fit), "algorithm": ALGORITHM[metric]})

        def on_iter(row: dict, C: np.ndarray) -> None:
            if cancel.is_set():
                raise Cancelled()
            emit("iter", {"iter": row["iter"], "inertia": row["inertia"], "delta": row["delta"],
                          "changed": row["changed"], "converged": row["converged"],
                          "xy": r(self._proj(to_px(C)), 3), "elapsed_s": round(time.perf_counter() - t_all, 3)})

        dense = (max_iter + 1) * k * 784 <= SNAPSHOT_BUDGET
        res = km.fit(Xs, k, seed=seed, n_init=1, max_iter=max_iter, tol=1e-4, metric=metric,
                     snapshot_iters=range(max_iter + 1) if dense else None, on_iter=on_iter)
        emit("phase", {"name": "metrics", "label": "Calculando métricas"})
        package = self._package(run_id, p, res, Xs, Xpix, sub, to_px, n_fit)
        self.runs[run_id] = {"space": space, "metric": metric, "k": k, "centers": res.centers.copy(),
                             "labels": res.labels.copy(), "sub": sub if not full else None, "n_fit": int(n_fit),
                             "fit_time_s": res.time_s, "n_iter": res.n_iter}
        while len(self.runs) > 8:
            self.runs.popitem(last=False)
        package["elapsed_s"] = round(time.perf_counter() - t_all, 3)
        emit("done", package)

    # --------------------------------------------------------------- empaquetado
    def _package(self, run_id, p, res: km.KMeansResult, Xs, Xpix, sub, to_px, n_fit) -> dict:
        k, metric, space = p["k"], p["metric"], p["space"]
        C = res.centers
        C_px = to_px(C).astype(np.float32)
        labels = res.labels
        dist = own_distance(Xs, C, labels, metric)

        # --- métricas no supervisadas (en el espacio y la métrica del ajuste) ---
        ss = min(SILHOUETTE_SAMPLE[metric], n_fit)
        try:
            sil = float(silhouette_score(Xs, labels, metric=metric, sample_size=ss, random_state=42,
                                         n_jobs=-1 if metric != "euclidean" else None)) if len(np.unique(labels)) > 1 else 0.0
        except ValueError:
            sil = 0.0
        dbi = davies_bouldin(dist, labels, C, metric) if k > 1 else 0.0
        metrics = {"inertia": res.inertia, "inertia_784d": inertia_in_pixels(Xpix, C_px, labels),
                   "silhouette": sil, "davies_bouldin": dbi, "n_iter": res.n_iter, "converged": res.converged,
                   "time_s": res.time_s, "test_inertia_per_point": None,
                   "silhouette_sample_size": int(ss), "n_fit": int(n_fit)}

        # --- puntos del mapa: se asignan a los centroides finales (no entran al ajuste si n_fit < n) ---
        Xmap = self.map_raw if space == "raw_784d" else self.map_50
        map_labels, map_d = km.predict(Xmap, C, metric=metric)
        map_dist = np.sqrt(map_d) if metric == "euclidean" else map_d

        # --- proyección 2D de los snapshots (mismo plano PCA que el mapa) ---
        by_iter = {h["iter"]: h for h in res.history}
        snaps = [{"iter": it, "inertia": by_iter[it]["inertia"], "xy": r(self._proj(to_px(Cs)), 4)}
                 for it, Cs in res.snapshots]

        # --- por clúster: histograma de distancias y 6 vecinos reales (de la muestra de ajuste) ---
        edges = np.linspace(0, float(np.percentile(dist, 99.5)), N_BINS + 1)
        if edges[-1] <= 0:
            edges[-1] = 1e-9
        cxy = self._proj(C_px)
        neigh_px = np.zeros((k, N_NEIGHBORS, 784), np.uint8)
        clusters = []
        for j in range(k):
            mem = np.flatnonzero(labels == j)
            d = dist[mem]
            order = mem[np.argsort(d)[:N_NEIGHBORS]]
            order = np.resize(order, N_NEIGHBORS) if len(order) else np.zeros(N_NEIGHBORS, int)
            gidx = sub[order]  # índices en X_train completo
            neigh_px[j] = to_u8(self.X[gidx])
            clusters.append({"id": j, "count": int(len(mem)), "pct": round(100 * len(mem) / n_fit, 3),
                             "dispersion_rms": round(float(np.sqrt((d ** 2).mean())) if len(d) else 0.0, 4),
                             "dist_mean": round(float(d.mean()) if len(d) else 0.0, 4),
                             "dist_p90": round(float(np.percentile(d, 90)) if len(d) else 0.0, 4),
                             "hist": np.histogram(np.minimum(d, edges[-1] - 1e-9), bins=edges)[0].tolist(),
                             "neighbors_idx": gidx.tolist(), "centroid_xy": r(cxy[j], 4)})

        bw = BinWriter()
        bw.add("sample_labels", map_labels, "u1" if k <= 256 else "<u2")  # K > 256 no cabe en uint8
        bw.add("sample_dist", map_dist, "<f2")
        bw.add("snapshots", np.stack([to_u8(to_px(Cs)) for _, Cs in res.snapshots]), "u1")
        bw.add("neighbors", neigh_px, "u1")
        raw = b"".join(bw.parts)

        meta = {"version": FORMAT_VERSION, "id": run_id, "space": space, "k": k, "metric": metric,
                "algorithm": ALGORITHM[metric], "seed": res.seed, "labels_used": False,
                "metrics": metrics, "history": res.history, "hist_edges": r(edges, 4),
                "clusters": clusters, "snapshots": snaps,
                "bin": {"file": f"{run_id}.bin", "sections": bw.sections},
                "live": {"init": INIT[metric], "max_iter": p["max_iter"], "sample_size": p["sample_size"],
                         "n_fit": int(n_fit), "n_train": self.n, "map_points": int(len(self.map_idx)),
                         "pca_50d_variance": round(self.var50, 5) if space == "pca_50d" else None}}
        return {"meta": meta, "bin_b64": base64.b64encode(raw).decode("ascii")}
