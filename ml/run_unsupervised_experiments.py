"""Experimentos NO supervisados de K-Means sobre EMNIST balanced y exportación de artefactos.

Uso:
    .venv/bin/python ml/run_unsupervised_experiments.py [--ks 10 20 32 47 64]
        [--spaces raw_784d pca_50d] [--metrics euclidean cosine manhattan]
        [--seed 42] [--n-init 1] [--out artifacts]

Métricas: euclidean (K-Means, raw_784d y pca_50d), cosine (Spherical K-Means) y manhattan
(K-Medians); las dos últimas solo sobre raw_784d. Las corridas nuevas se FUSIONAN con las
ya registradas en manifest.json (mismo id -> se reemplaza), así que generar una métrica no
borra las demás. scatter_base.* solo se escribe si falta o con --rewrite-scatter.

Regla académica: solo se leen las claves X_train y X_test del .npz; las etiquetas
no se cargan en ningún punto de este módulo.

Artefactos (todo bajo --out, formato little-endian):
  manifest.json              índice: configuración, PCA, scatter y métricas de cada corrida
  scatter_base.json / .bin   mapa 2D: PCA(2) exportado (media + componentes) y submuestra fija
      .bin: sample_idx uint32[S] · xy float32[S,2] · thumbs uint8[S,784]  (offsets en el JSON)
  runs/{space}_k{k}.json     historial, clústeres, estelas de centroides y layout del .bin
                             (euclídea; coseno/L1: runs/{space}_{metric}_k{k}.json)
  runs/{space}_k{k}.bin      sample_labels uint8[S] · sample_dist float16[S]
                             · snapshots uint8[T,k,784] · neighbors uint8[k,6,784]
Los centroides están siempre en 784D (en pca_50d se reconstruyen) y en uint8 28x28.
En coseno los centroides tienen norma 1; para verlos como imagen (y para inertia_784d) se
escalan por la norma media de X_train: la dirección, que es lo único que usa la métrica, no cambia.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score

sys.path.insert(0, str(Path(__file__).parent))
import kmeans_scratch as km  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NPZ = ROOT / "data" / "emnist_balanced.npz"
SPACES = ("raw_784d", "pca_50d")
METRICS = km.METRICS
ALGORITHM = {"euclidean": "lloyd-full-batch", "cosine": "spherical-kmeans", "manhattan": "k-medians"}
INIT = {"euclidean": "k-means++", "cosine": "k-means++ (D¹ coseno)", "manhattan": "k-medians++ (D¹ L1)"}


def run_id(space: str, k: int, metric: str) -> str:
    """Ids de Fase 1 intactos para la euclídea; las demás métricas llevan sufijo."""
    return f"{space}_k{k}" if metric == "euclidean" else f"{space}_{metric}_k{k}"


def davies_bouldin_metric(X, labels, C, metric) -> float:
    """Davies-Bouldin generalizado con la distancia de la variante (no al cuadrado).

    S_i = media d(x, c_i) en el clúster i; M_ij = d(c_i, c_j); DB = media_i max_j (S_i+S_j)/M_ij.
    Con la euclídea coincide con sklearn; con coseno usa 1 − cos y con L1 la distancia L1.
    """
    k = len(C)
    _, d = km.predict(X, C, metric=metric)
    lab = labels
    S = np.bincount(lab, weights=d.astype(np.float64), minlength=k) / np.maximum(np.bincount(lab, minlength=k), 1)
    Cm = km.normalize_rows(C) if metric == "cosine" else C
    M = km.metric_dists(Cm, Cm, metric).astype(np.float64)
    np.fill_diagonal(M, np.inf)
    R = (S[:, None] + S[None, :]) / np.maximum(M, 1e-12)
    return float(R.max(axis=1).mean())
N_NEIGHBORS, N_BINS = 6, 16
FORMAT_VERSION = 1


# ------------------------------------------------------------------ utilidades ---
def load_unsupervised(limit: int | None):
    """Lee SOLO X_train y X_test, normalizados a [0, 1]."""
    z = np.load(NPZ)
    Xtr, Xte = z["X_train"], z["X_test"]
    if limit:
        Xtr = Xtr[np.random.default_rng(0).choice(len(Xtr), limit, replace=False)]
    f = lambda a: a.reshape(len(a), -1).astype(np.float32) / 255.0  # noqa: E731
    return f(Xtr), f(Xte)


def to_u8(C: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(C, 0, 1) * 255).astype(np.uint8)


def r(a, nd=4):
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def dump(path: Path, obj) -> int:
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))
    return path.stat().st_size


class BinWriter:
    """Concatena secciones tipadas y recuerda offset/dtype/shape para el JSON."""

    def __init__(self):
        self.parts, self.sections, self.pos = [], {}, 0

    def add(self, name: str, arr: np.ndarray, dtype: str):
        a = np.ascontiguousarray(arr.astype(dtype))
        pad = (-self.pos) % a.dtype.itemsize
        if pad:
            self.parts.append(b"\0" * pad)
            self.pos += pad
        self.sections[name] = {"offset": self.pos, "dtype": dtype, "shape": list(a.shape)}
        self.parts.append(a.tobytes())
        self.pos += a.nbytes

    def write(self, path: Path) -> int:
        path.write_bytes(b"".join(self.parts))
        return path.stat().st_size


def inertia_in_pixels(X, C_px, labels, chunk=8192) -> float:
    """Σ||x - c_label||² en el espacio de píxeles (comparable entre espacios)."""
    tot = 0.0
    for s in range(0, len(X), chunk):
        d = X[s:s + chunk] - C_px[labels[s:s + chunk]]
        tot += float(np.einsum("ij,ij->", d, d, dtype=np.float64))
    return tot


# -------------------------------------------------------------------- una corrida ---
def run_one(space, k, X, Xte, Xs, Xs_te, pca50, pca2, sample, args, out, metric="euclidean"):
    res = km.fit(Xs, k, seed=args.seed, n_init=args.n_init, max_iter=args.max_iter, tol=args.tol,
                 metric=metric)
    if metric == "cosine":
        scale = float(np.linalg.norm(X, axis=1).mean())  # solo para ver/medir en píxeles
        to_px = lambda C: np.asarray(C) * scale  # noqa: E731
    else:
        to_px = (lambda C: C) if space == "raw_784d" else pca50.inverse_transform
    if metric == "euclidean":
        labels, mind = km.assign(Xs, res.centers)
        dist = np.sqrt(mind)
    else:
        labels, mind = km.predict(Xs, res.centers, metric=metric)
        dist = mind  # 1 − cos o L1: ya es distancia
    C_px = to_px(res.centers).astype(np.float32)

    # --- métricas puramente no supervisadas (en el espacio y la métrica del ajuste) ---
    if metric == "euclidean":
        sil = float(silhouette_score(Xs, labels, sample_size=10000, random_state=42))
        dbi = float(davies_bouldin_score(Xs, labels))
    else:
        sil = float(silhouette_score(Xs, labels, metric=metric, sample_size=10000, random_state=42, n_jobs=-1))
        dbi = davies_bouldin_metric(Xs, labels, res.centers, metric)
    _, mind_te = km.predict(Xs_te, res.centers, metric=metric)
    metrics = {"inertia": res.inertia, "inertia_784d": inertia_in_pixels(X, C_px, labels),
               "silhouette": sil, "davies_bouldin": dbi, "n_iter": res.n_iter,
               "converged": res.converged, "time_s": res.time_s,
               "test_inertia_per_point": float(mind_te.mean(dtype=np.float64)),
               "silhouette_sample_size": 10000}

    # --- proyección 2D (mismo plano PCA que el mapa) ---
    mean2, comp2 = pca2.mean_.astype(np.float64), pca2.components_.astype(np.float64)
    proj = lambda P: (np.asarray(P, np.float64) - mean2) @ comp2.T  # noqa: E731
    idx = sample["idx"]
    hist_by_iter = {h["iter"]: h for h in res.history}
    snaps = [{"iter": it, "inertia": hist_by_iter[it]["inertia"], "xy": r(proj(to_px(C)), 4)}
             for it, C in res.snapshots]

    # --- por clúster ---
    edges = np.linspace(0, np.percentile(dist, 99.5), N_BINS + 1)
    cl, neigh_px, neigh_idx = [], np.zeros((k, N_NEIGHBORS, 784), np.uint8), []
    cxy = proj(C_px)
    for j in range(k):
        mem = np.flatnonzero(labels == j)
        d = dist[mem]
        order = mem[np.argsort(d)[:N_NEIGHBORS]]
        order = np.resize(order, N_NEIGHBORS) if len(order) else np.zeros(N_NEIGHBORS, int)
        neigh_px[j] = to_u8(X[order])
        neigh_idx.append(order.tolist())
        cl.append({"id": j, "count": int(len(mem)), "pct": round(100 * len(mem) / len(X), 3),
                   "dispersion_rms": round(float(np.sqrt((d ** 2).mean())) if len(d) else 0.0, 4),
                   "dist_mean": round(float(d.mean()) if len(d) else 0.0, 4),
                   "dist_p90": round(float(np.percentile(d, 90)) if len(d) else 0.0, 4),
                   "hist": np.histogram(np.minimum(d, edges[-1] - 1e-9), bins=edges)[0].tolist(),
                   "neighbors_idx": neigh_idx[j], "centroid_xy": r(cxy[j], 4)})

    # --- binario ---
    bw = BinWriter()
    bw.add("sample_labels", labels[idx], "u1")
    bw.add("sample_dist", dist[idx], "<f2")
    bw.add("snapshots", np.stack([to_u8(to_px(C)) for _, C in res.snapshots]), "u1")
    bw.add("neighbors", neigh_px, "u1")
    rid = run_id(space, k, metric)
    bin_bytes = bw.write(out / "runs" / f"{rid}.bin")

    doc = {"version": FORMAT_VERSION, "id": rid, "space": space, "k": k, "metric": metric,
           "algorithm": ALGORITHM[metric], "seed": res.seed,
           "labels_used": False, "metrics": metrics, "history": res.history,
           "hist_edges": r(edges, 4), "clusters": cl, "snapshots": snaps,
           "bin": {"file": f"{rid}.bin", "sections": bw.sections}}
    json_bytes = dump(out / "runs" / f"{rid}.json", doc)
    return metrics, json_bytes + bin_bytes


# ------------------------------------------------------------------------ main ---
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 20, 32, 47, 64])
    ap.add_argument("--spaces", nargs="+", choices=SPACES, default=list(SPACES))
    ap.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS),
                    help="coseno y L1 solo se ajustan sobre raw_784d")
    ap.add_argument("--rewrite-scatter", action="store_true", help="reescribir scatter_base.* aunque exista")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-init", type=int, default=1)
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--sample", type=int, default=6000, help="puntos del mapa 2D")
    ap.add_argument("--limit-train", type=int, default=None, help="submuestrear X_train (pruebas)")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts")
    args = ap.parse_args()

    out = args.out
    (out / "runs").mkdir(parents=True, exist_ok=True)
    X, Xte = load_unsupervised(args.limit_train)

    # PCA 50D (espacio de agrupamiento) y PCA 2D (mapa); ajustadas solo con X_train
    pca50 = PCA(n_components=50, svd_solver="covariance_eigh").fit(X)
    pca2 = PCA(n_components=2, svd_solver="covariance_eigh").fit(X)
    var50 = float(pca50.explained_variance_ratio_.sum())

    # submuestra fija para el mapa
    idx = np.sort(np.random.default_rng(args.seed).choice(len(X), min(args.sample, len(X)), replace=False))
    xy = pca2.transform(X[idx]).astype(np.float32)
    sb_bin = sb_json = 0
    if args.rewrite_scatter or not (out / "scatter_base.bin").exists():
        bw = BinWriter()
        bw.add("sample_idx", idx, "<u4")
        bw.add("xy", xy, "<f4")
        bw.add("thumbs", to_u8(X[idx]), "u1")
        sb_bin = bw.write(out / "scatter_base.bin")
        sb_json = dump(out / "scatter_base.json", {
            "version": FORMAT_VERSION, "n_points": len(idx), "seed": args.seed,
            "pca_2d_mean": r(pca2.mean_, 6), "pca_2d_components": r(pca2.components_, 6),
            "explained_variance_ratio": r(pca2.explained_variance_ratio_, 5),
            "extent": {"x": r([xy[:, 0].min(), xy[:, 0].max()], 4), "y": r([xy[:, 1].min(), xy[:, 1].max()], 4)},
            "bin": {"file": "scatter_base.bin", "sections": bw.sections}})
    sample = {"idx": idx}

    spaces_data = {"raw_784d": (X, Xte)}
    if "pca_50d" in args.spaces:
        spaces_data["pca_50d"] = (pca50.transform(X).astype(np.float32),
                                  pca50.transform(Xte).astype(np.float32))

    runs, total = [], sb_bin + sb_json
    for metric in args.metrics:
        for space in args.spaces:
            if metric != "euclidean" and space != "raw_784d":
                continue  # coseno y L1 se estudian sobre los píxeles crudos
            Xs, Xs_te = spaces_data[space]
            for k in args.ks:
                t0 = time.perf_counter()
                m, nbytes = run_one(space, k, X, Xte, Xs, Xs_te, pca50, pca2, sample, args, out, metric)
                total += nbytes
                rid = run_id(space, k, metric)
                runs.append({"id": rid, "space": space, "k": k, "metric": metric,
                             "algorithm": ALGORITHM[metric], "init": INIT[metric],
                             "json": f"runs/{rid}.json", "bin": f"runs/{rid}.bin",
                             "metrics": {a: (round(b, 6) if isinstance(b, float) else b) for a, b in m.items()}})
                print(f"{metric:9s} {space:9s} k={k:<3d} it={m['n_iter']:<3d} inertia={m['inertia']:.4g} "
                      f"sil={m['silhouette']:.4f} dbi={m['davies_bouldin']:.3f} fit={m['time_s']:.1f}s "
                      f"total={time.perf_counter() - t0:.1f}s")

    # fusión con el manifest previo: se conservan las corridas no regeneradas
    prev_path = out / "manifest.json"
    prev = json.loads(prev_path.read_text()) if prev_path.exists() else {"runs": []}
    new_ids = {r["id"] for r in runs}
    kept = [dict(r, metric=r.get("metric", "euclidean"),
                 algorithm=r.get("algorithm", ALGORITHM[r.get("metric", "euclidean")]),
                 init=r.get("init", INIT[r.get("metric", "euclidean")]))
            for r in prev["runs"] if r["id"] not in new_ids]
    order = {m: i for i, m in enumerate(METRICS)}
    runs = sorted(kept + runs, key=lambda r: (order[r["metric"]], SPACES.index(r["space"]), r["k"]))
    all_ks = sorted({r["k"] for r in runs})
    all_spaces = [s for s in SPACES if any(r["space"] == s for r in runs)]
    all_metrics = [m for m in METRICS if any(r["metric"] == m for r in runs)]

    manifest = {"version": FORMAT_VERSION, "dataset": "emnist-balanced", "labels_used": False,
                "n_train": len(X), "n_test": len(Xte), "image_shape": [28, 28], "scale": "pixels/255",
                "config": {"ks": all_ks, "spaces": all_spaces, "metrics": all_metrics, "seed": args.seed,
                           "n_init": args.n_init, "max_iter": args.max_iter, "tol": args.tol,
                           "init": "k-means++", "algorithm": "lloyd-full-batch",
                           "algorithms": {m: ALGORITHM[m] for m in all_metrics},
                           "metric_spaces": {m: [s for s in all_spaces if any(r["space"] == s and r["metric"] == m for r in runs)]
                                             for m in all_metrics}},
                "pca_50d": {"explained_variance_ratio": round(var50, 5)},
                "scatter": {"json": "scatter_base.json", "bin": "scatter_base.bin"},
                "runs": runs}
    total += dump(out / "manifest.json", manifest)
    print(f"OK corridas={len(runs)} var_pca50={var50:.3f} artifacts={total / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
