"""K-Means propio, vectorizado en NumPy (100 % NO SUPERVISADO).

Regla académica (CLAUDE.md): este módulo solo conoce `X`. Ninguna función recibe,
lee ni menciona etiquetas; `ml/test_kmeans.py` lo verifica sobre la firma y el código.

Incluye:
  * K-Means++ (siembra D² con ensayos locales "greedy").
  * Distancias con ||x-c||² = ||x||² + ||c||² - 2 x·cᵀ (por bloques, sin bucles por punto).
  * Lloyd full-batch y mini-batch (Sculley, 2010).
  * Historial por iteración: iter, inertia, delta (relativo), delta_abs, changed, converged.
  * Snapshots de centroides en iteraciones clave (para animar la convergencia).

Convención de iteración: la iteración t asigna los puntos con los centroides vigentes y
registra inertia/changed; `iter=0` es la asignación con la siembra inicial. Los centroides
finales son los usados en la última asignación, por lo que (labels, inertia) son coherentes.
En modo mini-batch una "iteración" equivale a una época (n // batch_size pasos).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

CHUNK = 16384  # filas por bloque en las distancias (acota memoria: CHUNK x k floats)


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
def _fit_once(X, k, rng, x_sq, max_iter, tol, batch_size, snap_iters, init_centers=None):
    n = len(X)
    t0 = time.perf_counter()
    C = (kmeans_plusplus(X, k, rng, x_sq) if init_centers is None
         else np.asarray(init_centers, dtype=X.dtype).copy())
    prev_labels, prev_inertia = None, None
    history, snaps = [], []
    converged, calm = False, 0
    counts_mb = np.zeros(k, dtype=np.float64)
    steps = max(1, n // batch_size) if batch_size else 0

    for it in range(max_iter + 1):
        labels, mind = assign(X, C, x_sq)
        inertia = float(mind.sum(dtype=np.float64))
        changed = n if prev_labels is None else int(np.count_nonzero(labels != prev_labels))
        if it > 0:
            rel = abs(inertia - prev_inertia) / max(prev_inertia, 1e-30)
            calm = calm + 1 if rel < tol else 0
            # full-batch: punto fijo (changed==0) o mejora < tol; mini-batch: 2 épocas seguidas
            converged = changed == 0 or calm >= (2 if batch_size else 1)
        history.append(_history_row(it, inertia, prev_inertia, changed, converged))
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
            C = _update_centers(X, labels, mind, C)

    return KMeansResult(C, labels, inertia, history[-1]["iter"], converged,
                        time.perf_counter() - t0, -1, history, snaps)


def fit(X: np.ndarray, k: int, *, seed: int = 0, n_init: int = 1, max_iter: int = 100,
        tol: float = 1e-4, batch_size: int | None = None, snapshot_iters=None,
        init_centers: np.ndarray | None = None) -> KMeansResult:
    """Ajusta K-Means sobre `X` (n, d). NO acepta etiquetas, por diseño.

    batch_size=None -> Lloyd full-batch; entero -> mini-batch. Con n_init>1 se conserva la
    corrida de menor inercia (su historial y snapshots). `init_centers` fuerza la siembra.
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    x_sq = np.einsum("ij,ij->i", X, X)
    snap = default_snapshot_iters(max_iter) if snapshot_iters is None else set(snapshot_iters)
    best = None
    for r in range(1 if init_centers is not None else n_init):
        s = seed + r
        res = _fit_once(X, k, np.random.default_rng(s), x_sq, max_iter, tol, batch_size, snap,
                        init_centers)
        res.seed = s
        if best is None or res.inertia < best.inertia:
            best = res
    return best


def predict(X: np.ndarray, centers: np.ndarray):
    """Asigna puntos nuevos a los centroides: (labels, distancia² mínima)."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    return assign(X, np.asarray(centers, dtype=np.float32))
