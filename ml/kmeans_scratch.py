"""K-Means propio, vectorizado en NumPy (100 % NO SUPERVISADO).

Regla académica (CLAUDE.md): este módulo solo conoce `X`. Ninguna función recibe,
lee ni menciona etiquetas; `ml/test_kmeans.py` lo verifica sobre la firma y el código.

Tres variantes según la métrica (`metric=`); cambiar la distancia exige cambiar el centroide,
porque cada actualización es el minimizador exacto de su propio objetivo:
  * "euclidean": K-Means clásico. d = ‖x − c‖₂², c = media aritmética.
  * "cosine":    Spherical K-Means (Dhillon & Modha, 2001). x̂ = x/‖x‖₂, d = 1 − x̂·ĉ,
                 ĉ = Σx̂ / ‖Σx̂‖₂ (media normalizada L2: maximiza Σ x̂·ĉ con ‖ĉ‖ = 1).
  * "manhattan": K-Medians. d = ‖x − c‖₁, c = mediana coordenada a coordenada
                 (minimiza Σ|xᵢ − cᵢ| en cada coordenada por separado).

Incluye:
  * K-Means++ (siembra D² con ensayos locales "greedy"); para coseno/L1 la siembra pondera
    por la distancia de la propia métrica (D¹, como en K-Medians++).
  * Distancias con ||x-c||² = ||x||² + ||c||² - 2 x·cᵀ (por bloques, sin bucles por punto);
    L1 por bloques acotados en memoria y repartidos en hilos (NumPy libera el GIL).
  * Lloyd full-batch y mini-batch (Sculley, 2010; solo euclídea).
  * Historial por iteración: iter, inertia, delta (relativo), delta_abs, changed, converged.
  * Snapshots de centroides en iteraciones clave (para animar la convergencia).

Convención de iteración: la iteración t asigna los puntos con los centroides vigentes y
registra inertia/changed; `iter=0` es la asignación con la siembra inicial. Los centroides
finales son los usados en la última asignación, por lo que (labels, inertia) son coherentes.
En modo mini-batch una "iteración" equivale a una época (n // batch_size pasos).
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

CHUNK = 16384  # filas por bloque en las distancias (acota memoria: CHUNK x k floats)
METRICS = ("euclidean", "cosine", "manhattan")
L1_BLOCK_ELEMS = 1 << 22  # ~16 MB float32 por bloque (filas x k x d) en las distancias L1
N_THREADS = max(1, min(12, os.cpu_count() or 1))


# --------------------------------------------------------------- distancias ---
def sq_dists(X: np.ndarray, C: np.ndarray, x_sq: np.ndarray | None = None) -> np.ndarray:
    """Matriz (n, k) de distancias euclídeas al cuadrado, vectorizada."""
    x_sq = np.einsum("ij,ij->i", X, X) if x_sq is None else x_sq
    c_sq = np.einsum("ij,ij->i", C, C)
    D = X @ C.T
    D *= -2.0
    D += x_sq[:, None]
    D += c_sq[None, :]
    np.maximum(D, 0.0, out=D)
    return D


def assign(X: np.ndarray, C: np.ndarray, x_sq: np.ndarray | None = None):
    """Etiqueta del centroide más cercano y distancia² mínima, por bloques."""
    n = len(X)
    x_sq = np.einsum("ij,ij->i", X, X) if x_sq is None else x_sq
    labels = np.empty(n, dtype=np.int32)
    mind = np.empty(n, dtype=X.dtype)
    for s in range(0, n, CHUNK):
        D = sq_dists(X[s:s + CHUNK], C, x_sq[s:s + CHUNK])
        labels[s:s + CHUNK] = D.argmin(axis=1)
        mind[s:s + CHUNK] = D[np.arange(len(D)), labels[s:s + CHUNK]]
    return labels, mind


def l1_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Matriz (n, k) de distancias L1, por bloques de memoria acotada y en paralelo."""
    n, d = X.shape
    k = len(C)
    rows = max(8, L1_BLOCK_ELEMS // max(1, k * d))
    out = np.empty((n, k), dtype=np.float32)

    def block(s):
        out[s:s + rows] = np.abs(X[s:s + rows, None, :] - C[None, :, :]).sum(axis=2)

    starts = range(0, n, rows)
    if n <= rows:
        block(0)
    else:
        with ThreadPoolExecutor(N_THREADS) as ex:
            list(ex.map(block, starts))
    return out


def normalize_rows(X: np.ndarray) -> np.ndarray:
    """x / ‖x‖₂ por fila (las filas nulas quedan en cero)."""
    nrm = np.sqrt(np.einsum("ij,ij->i", X, X, dtype=np.float64)).astype(X.dtype)
    return X / np.maximum(nrm, np.finfo(X.dtype).tiny)[:, None]


def metric_dists(X: np.ndarray, C: np.ndarray, metric: str, x_sq: np.ndarray | None = None) -> np.ndarray:
    """Distancias (n, k) en la métrica del objetivo: L2², 1 − cos (X y C ya normalizados) o L1."""
    if metric == "euclidean":
        return sq_dists(X, C, x_sq)
    if metric == "cosine":
        D = X @ C.T
        np.subtract(1.0, D, out=D)
        np.maximum(D, 0.0, out=D)
        return D
    if metric == "manhattan":
        return l1_dists(X, C)
    raise ValueError(f"métrica desconocida: {metric!r} (usa {METRICS})")


def assign_metric(X: np.ndarray, C: np.ndarray, metric: str, x_sq: np.ndarray | None = None):
    """Centroide más cercano y distancia mínima en la métrica dada, por bloques."""
    if metric == "euclidean":
        return assign(X, C, x_sq)
    n = len(X)
    labels = np.empty(n, dtype=np.int32)
    mind = np.empty(n, dtype=X.dtype)
    for s in range(0, n, CHUNK):
        D = metric_dists(X[s:s + CHUNK], C, metric)
        labels[s:s + CHUNK] = D.argmin(axis=1)
        mind[s:s + CHUNK] = D[np.arange(len(D)), labels[s:s + CHUNK]]
    return labels, mind


# ------------------------------------------------------------------ K-Means++ ---
def kmeans_plusplus(X: np.ndarray, k: int, rng: np.random.Generator,
                    x_sq: np.ndarray | None = None, n_local_trials: int | None = None) -> np.ndarray:
    """Siembra K-Means++ (Arthur & Vassilvitskii) con ensayos locales greedy."""
    n = len(X)
    if not 1 <= k <= n:
        raise ValueError("se requiere 1 <= k <= n")
    x_sq = np.einsum("ij,ij->i", X, X) if x_sq is None else x_sq
    trials = n_local_trials or 2 + int(np.log(k))
    centers = np.empty((k, X.shape[1]), dtype=X.dtype)
    centers[0] = X[rng.integers(n)]
    closest = sq_dists(X, centers[:1], x_sq)[:, 0]
    pot = float(closest.sum(dtype=np.float64))
    for c in range(1, k):
        cum = np.cumsum(closest, dtype=np.float64)
        cand = np.minimum(np.searchsorted(cum, rng.random(trials) * pot), n - 1)
        D = np.minimum(closest[:, None], sq_dists(X, X[cand], x_sq))
        pots = D.sum(axis=0, dtype=np.float64)
        b = int(pots.argmin())
        centers[c], closest, pot = X[cand[b]], D[:, b].copy(), float(pots[b])
    return centers


def plusplus_metric(X: np.ndarray, k: int, rng: np.random.Generator, metric: str,
                    n_local_trials: int | None = None) -> np.ndarray:
    """Siembra ++ para coseno/L1: muestreo proporcional a la distancia (D¹) con ensayos greedy."""
    n = len(X)
    if not 1 <= k <= n:
        raise ValueError("se requiere 1 <= k <= n")
    trials = n_local_trials or 2 + int(np.log(k))
    centers = np.empty((k, X.shape[1]), dtype=X.dtype)
    centers[0] = X[rng.integers(n)]
    closest = metric_dists(X, centers[:1], metric)[:, 0]
    pot = float(closest.sum(dtype=np.float64))
    for c in range(1, k):
        cum = np.cumsum(closest, dtype=np.float64)
        cand = np.minimum(np.searchsorted(cum, rng.random(trials) * pot), n - 1)
        D = np.minimum(closest[:, None], metric_dists(X, X[cand], metric))
        pots = D.sum(axis=0, dtype=np.float64)
        b = int(pots.argmin())
        centers[c], closest, pot = X[cand[b]], D[:, b].copy(), float(pots[b])
    return centers


# --------------------------------------------------------------- actualización ---
def _group_sums(X: np.ndarray, labels: np.ndarray, k: int):
    """Sumas y conteos por clúster mediante una matriz dispersa de pertenencia."""
    n = len(X)
    M = sparse.csr_matrix((np.ones(n, dtype=X.dtype), (labels, np.arange(n))), shape=(k, n))
    return M @ X, np.bincount(labels, minlength=k)


def _update_centers(X, labels, mind, C_old):
    """Medias por clúster; los clústeres vacíos se reinician en los puntos peor servidos."""
    k = len(C_old)
    sums, counts = _group_sums(X, labels, k)
    C = C_old.copy()
    ok = counts > 0
    C[ok] = sums[ok] / counts[ok, None]
    empty = np.flatnonzero(~ok)
    if len(empty):
        far = np.argpartition(mind, -len(empty))[-len(empty):]
        C[empty] = X[far]
    return C


def _update_spherical(X, labels, mind, C_old):
    """Spherical K-Means: media de los x̂ del clúster re-normalizada a ‖ĉ‖₂ = 1."""
    k = len(C_old)
    sums, counts = _group_sums(X, labels, k)
    C = C_old.copy()
    nrm = np.linalg.norm(sums, axis=1)
    ok = (counts > 0) & (nrm > 0)
    C[ok] = sums[ok] / nrm[ok, None]
    empty = np.flatnonzero(~ok)
    if len(empty):
        far = np.argpartition(mind, -len(empty))[-len(empty):]
        C[empty] = X[far]
    return C


def _update_medians(X, labels, mind, C_old):
    """K-Medians: mediana coordenada a coordenada por clúster (bloques = clústeres, en hilos)."""
    k = len(C_old)
    order = np.argsort(labels, kind="stable")
    counts = np.bincount(labels, minlength=k)
    bounds = np.concatenate([[0], np.cumsum(counts)])
    C = C_old.copy()

    def med(j):
        if counts[j]:
            C[j] = np.median(X[order[bounds[j]:bounds[j + 1]]], axis=0)

    with ThreadPoolExecutor(N_THREADS) as ex:
        list(ex.map(med, range(k)))
    empty = np.flatnonzero(counts == 0)
    if len(empty):
        far = np.argpartition(mind, -len(empty))[-len(empty):]
        C[empty] = X[far]
    return C


# ------------------------------------------------------------------- resultado ---
@dataclass
class KMeansResult:
    centers: np.ndarray            # (k, d) del espacio de ajuste
    labels: np.ndarray             # (n,) int32
    inertia: float
    n_iter: int
    converged: bool
    time_s: float
    seed: int
    history: list[dict] = field(default_factory=list)
    snapshots: list[tuple[int, np.ndarray]] = field(default_factory=list)  # (iter, centers)
    metric: str = "euclidean"


def default_snapshot_iters(max_iter: int) -> set[int]:
    """Iteraciones clave: densas al inicio (donde más cambia) y espaciadas después."""
    base = [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 100]
    return {i for i in base if i <= max_iter}


def _history_row(it, inertia, prev, changed, converged):
    delta_abs = None if prev is None else float(inertia - prev)
    delta = None if prev is None or prev == 0 else float((inertia - prev) / prev)
    return {"iter": it, "inertia": float(inertia), "delta": delta, "delta_abs": delta_abs,
            "changed": int(changed), "converged": bool(converged)}


# ------------------------------------------------------------------------ Lloyd ---
def _fit_once(X, k, rng, x_sq, max_iter, tol, batch_size, snap_iters, init_centers=None,
              metric="euclidean", on_iter=None):
    n = len(X)
    t0 = time.perf_counter()
    if init_centers is not None:
        C = np.asarray(init_centers, dtype=X.dtype).copy()
        if metric == "cosine":
            C = normalize_rows(C)
    elif metric == "euclidean":
        C = kmeans_plusplus(X, k, rng, x_sq)
    else:
        C = plusplus_metric(X, k, rng, metric)
    update = {"euclidean": _update_centers, "cosine": _update_spherical,
              "manhattan": _update_medians}[metric]
    prev_labels, prev_inertia = None, None
    history, snaps = [], []
    converged, calm = False, 0
    counts_mb = np.zeros(k, dtype=np.float64)
    steps = max(1, n // batch_size) if batch_size else 0

    for it in range(max_iter + 1):
        labels, mind = assign_metric(X, C, metric, x_sq)
        inertia = float(mind.sum(dtype=np.float64))
        changed = n if prev_labels is None else int(np.count_nonzero(labels != prev_labels))
        if it > 0:
            rel = abs(inertia - prev_inertia) / max(prev_inertia, 1e-30)
            calm = calm + 1 if rel < tol else 0
            # full-batch: punto fijo (changed==0) o mejora < tol; mini-batch: 2 épocas seguidas
            converged = changed == 0 or calm >= (2 if batch_size else 1)
        history.append(_history_row(it, inertia, prev_inertia, changed, converged))
        if on_iter is not None:  # transmisión en vivo; puede lanzar una excepción para abortar
            on_iter(history[-1], C)
        if it in snap_iters or converged or it == max_iter:
            snaps.append((it, C.copy()))
        if converged or it == max_iter:
            break
        prev_labels, prev_inertia = labels, inertia

        if batch_size:  # mini-batch: `steps` pasos sobre lotes aleatorios
            for _ in range(steps):
                b = rng.integers(0, n, size=min(batch_size, n))
                lb, _ = assign(X[b], C, x_sq[b])
                sums, cnt = _group_sums(X[b], lb, k)
                counts_mb += cnt
                hit = cnt > 0
                C[hit] += (sums[hit] - cnt[hit, None] * C[hit]) / counts_mb[hit, None]
        else:
            C = update(X, labels, mind, C)

    return KMeansResult(C, labels, inertia, history[-1]["iter"], converged,
                        time.perf_counter() - t0, -1, history, snaps, metric)


def fit(X: np.ndarray, k: int, *, seed: int = 0, n_init: int = 1, max_iter: int = 100,
        tol: float = 1e-4, batch_size: int | None = None, snapshot_iters=None,
        init_centers: np.ndarray | None = None, metric: str = "euclidean",
        on_iter=None) -> KMeansResult:
    """Ajusta K-Means sobre `X` (n, d). NO acepta etiquetas, por diseño.

    on_iter(row, centers): opcional; se invoca tras cada asignación con la fila del historial y los
    centroides vigentes (solo lectura: copiar si se conservan). Sirve para transmitir el progreso;
    si lanza una excepción, el ajuste se aborta. Con n_init > 1 se invoca en todas las siembras.

    metric: "euclidean" (K-Means), "cosine" (Spherical K-Means; X se normaliza por fila y los
    centroides devueltos tienen norma 1) o "manhattan" (K-Medians). La inercia es el objetivo
    de cada variante: Σ‖x−c‖₂², Σ(1 − x̂·ĉ) o Σ‖x−c‖₁.
    batch_size=None -> Lloyd full-batch; entero -> mini-batch (solo euclídea). Con n_init>1 se
    conserva la corrida de menor inercia (su historial y snapshots). `init_centers` fuerza la siembra.
    """
    if metric not in METRICS:
        raise ValueError(f"métrica desconocida: {metric!r} (usa {METRICS})")
    if batch_size and metric != "euclidean":
        raise ValueError("mini-batch solo está definido para la métrica euclídea")
    X = np.ascontiguousarray(X, dtype=np.float32)
    if metric == "cosine":
        X = normalize_rows(X)
    x_sq = np.einsum("ij,ij->i", X, X)
    snap = default_snapshot_iters(max_iter) if snapshot_iters is None else set(snapshot_iters)
    best = None
    for r in range(1 if init_centers is not None else n_init):
        s = seed + r
        res = _fit_once(X, k, np.random.default_rng(s), x_sq, max_iter, tol, batch_size, snap,
                        init_centers, metric, on_iter)
        res.seed = s
        if best is None or res.inertia < best.inertia:
            best = res
    return best


def predict(X: np.ndarray, centers: np.ndarray, metric: str = "euclidean"):
    """Asigna puntos nuevos a los centroides: (labels, distancia mínima en la métrica).

    euclidean -> distancia² (como la inercia); cosine -> 1 − x̂·ĉ; manhattan -> L1.
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    C = np.asarray(centers, dtype=np.float32)
    if metric == "cosine":
        X, C = normalize_rows(X), normalize_rows(C)
    return assign_metric(X, C, metric)
