"""Fase 2: benchmark supervisado (MLP, KNN) y AUDITORÍA post-hoc de K-Means. Aislado.

*** Este es el ÚNICO módulo del proyecto autorizado a leer y_train / y_test. ***
K-Means nunca ve etiquetas al entrenar: aquí solo se usan DESPUÉS, para juzgar los
clústeres ya formados (pureza, ARI, NMI, composición real de cada clúster).

Uso:
    .venv/bin/python ml/benchmark_audit.py [--out artifacts/benchmark.json]

Salida: artifacts/benchmark.json (una línea de resumen por modelo en consola).

Métricas (Fase 5): KNN K=5 con distancia euclídea (L2), Manhattan (L1) y coseno, sobre el
test completo; y auditoría de Spherical K-Means (coseno) y K-Medians (L1) en K=47 y K=64.
La búsqueda L1 es exacta: poda con la cota ‖x−y‖₁ ≥ ‖x−y‖₂² (válida en [0, 1]) y L1 exacta
sobre los candidatos que sobreviven (ver `knn_l1_exact`).

Clústeres de K-Means: se reproducen con la configuración exacta de artifacts/manifest.json
(semilla, n_init, tol, max_iter; sin etiquetas) y se verifica que coinciden con los
guardados en Fase 1: inercia contra el manifest y etiquetas de los 6 000 puntos del mapa
contra runs/{id}.bin. Ese acuerdo queda registrado en los metadatos.
"""
from __future__ import annotations

import argparse
import json
import sys
import os
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (adjusted_rand_score, confusion_matrix, f1_score,
                             normalized_mutual_info_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).parent))
import kmeans_scratch as km  # noqa: E402  (solo recibe X)

ROOT = Path(__file__).resolve().parent.parent
NPZ = ROOT / "data" / "emnist_balanced.npz"
NIST_ZIP = ROOT / "data" / "nist" / "gzip.zip"
ART = ROOT / "artifacts"
N_CLASSES = 47
KMEANS_RUNS = [("raw_784d", 47, "euclidean"), ("raw_784d", 64, "euclidean"),
               ("pca_50d", 47, "euclidean"), ("pca_50d", 64, "euclidean"),
               ("raw_784d", 47, "cosine"), ("raw_784d", 64, "cosine"),
               ("raw_784d", 47, "manhattan"), ("raw_784d", 64, "manhattan")]
METRIC_LABEL = {"euclidean": "euclidiana L2", "cosine": "coseno", "manhattan": "manhattan L1"}
KM_NAME = {"euclidean": "K-Means", "cosine": "Spherical K-Means", "manhattan": "K-Medians"}
KM_ALGO = {"euclidean": "lloyd-full-batch", "cosine": "spherical-kmeans", "manhattan": "k-medians"}

# Grupos de caracteres visualmente casi idénticos (para elegir clústeres ilustrativos).
# En EMNIST balanced c/C, i/I, j/J, k/K, l/L, m/M, o/O, p/P, s/S, u/U, v/V, w/W, x/X, y/Y, z/Z
# ya vienen fusionados en una sola clase (p. ej. 'C' = c+C), por lo que esos pares no
# pueden aparecer como confusión entre clases: aparecen como clase única.
CONFUSABLE_GROUPS = {
    "0/O": ["0", "O"], "1/I/L": ["1", "I", "L"], "2/Z": ["2", "Z"], "5/S": ["5", "S"],
    "4/9": ["4", "9"], "6/G": ["6", "G"], "8/B": ["8", "B"], "9/q/g": ["9", "q", "g"],
    "U/V": ["U", "V"], "D/O": ["D", "O"], "6/b": ["6", "b"], "E/F": ["E", "F"],
    "f/t": ["f", "t"], "h/n": ["h", "n"], "A/R": ["A", "R"], "7/T": ["7", "T"],
}


# ------------------------------------------------------------------ carga ---
def load_data():
    """Única lectura de etiquetas del proyecto."""
    z = np.load(NPZ)
    f = lambda a: a.reshape(len(a), -1).astype(np.float32) / 255.0  # noqa: E731
    return f(z["X_train"]), z["y_train"].astype(np.int64), f(z["X_test"]), z["y_test"].astype(np.int64)


def class_names() -> list[str]:
    """Nombre legible por clase según el mapping oficial NIST (etiqueta -> código ASCII)."""
    with zipfile.ZipFile(NIST_ZIP) as z:
        rows = [ln.split() for ln in z.read("gzip/emnist-balanced-mapping.txt").decode().splitlines() if ln.strip()]
    return [chr(int(a)) for _, a in sorted((int(l), a) for l, a in rows)]


# ---------------------------------------------------------------- métricas ---
def top_confusions(y, pred, names, n=8):
    """Pares dirigidos (real -> predicho) más frecuentes fuera de la diagonal."""
    cm = confusion_matrix(y, pred, labels=range(N_CLASSES))
    support = cm.sum(1)
    np.fill_diagonal(cm, 0)
    out = []
    for flat in np.argsort(cm, axis=None)[::-1][:n]:
        t, p = divmod(int(flat), N_CLASSES)
        out.append({"true": names[t], "pred": names[p], "count": int(cm[t, p]),
                    "pct_of_true_class": round(100 * cm[t, p] / support[t], 2)})
    return out


def contingency(y, c, k):
    return np.bincount(c * N_CLASSES + y, minlength=k * N_CLASSES).reshape(k, N_CLASSES)


def purity(cont) -> float:
    return float(cont.max(axis=1).sum() / cont.sum())


def illustrative_clusters(cont, names, n=8):
    """Clústeres donde K-Means fusionó clases de un grupo visualmente casi idéntico."""
    idx = {nm: i for i, nm in enumerate(names)}
    sizes = cont.sum(1)
    shares = cont / np.maximum(sizes[:, None], 1)
    chosen: dict[int, dict] = {}
    for min_share, min_group in ((0.10, 0.45), (0.07, 0.35), (0.05, 0.25)):
        cand = []
        for j in range(len(cont)):
            if j in chosen or sizes[j] == 0:
                continue
            best = None
            for g, members in CONFUSABLE_GROUPS.items():
                s = np.array([shares[j, idx[m]] for m in members])
                if (s >= min_share).sum() < 2 or s.sum() < min_group:
                    continue
                top2 = np.sort(s)[::-1][:2]
                score = float(s.sum() * top2[1] / top2[0])  # grupo grande y mezcla equilibrada
                if best is None or score > best[0]:
                    best = (score, g, s)
            if best:
                cand.append((best[0], j, best[1]))
        for score, j, g in sorted(cand, reverse=True):
            if len(chosen) < n:
                top = np.argsort(shares[j])[::-1][:5]
                chosen[j] = {"cluster": int(j), "merged_group": g, "merge_score": round(score, 4),
                             "count": int(sizes[j]), "pct_of_train": round(100 * sizes[j] / cont.sum(), 3),
                             "group_composition_pct": {m: round(100 * float(shares[j, idx[m]]), 2)
                                                       for m in CONFUSABLE_GROUPS[g]},
                             "top_classes_pct": [{"class": names[c], "pct": round(100 * float(shares[j, c]), 2)}
                                                 for c in top],
                             "selection_thresholds": {"min_class_share": min_share, "min_group_share": min_group}}
        if len(chosen) >= n:
            break
    return sorted(chosen.values(), key=lambda d: -d["merge_score"])


# ----------------------------------------------------------------- modelos ---
def run_mlp(X, y, Xte, yte, names, seed):
    warnings.simplefilter("ignore", ConvergenceWarning)
    clf = MLPClassifier(hidden_layer_sizes=(256,), activation="logistic", solver="adam",
                        batch_size=256, learning_rate_init=1e-3, max_iter=40, tol=1e-4,
                        n_iter_no_change=5, random_state=seed, verbose=False)
    t0 = time.perf_counter()
    clf.fit(X, y)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = clf.predict(Xte)
    inf_s = time.perf_counter() - t0
    size = sum(a.nbytes for a in clf.coefs_ + clf.intercepts_)
    return {"id": "mlp_784_256_47", "name": "MLP 784→256→47", "learning": "supervised",
            "hyperparameters": {"hidden_layers": [256], "hidden_activation": "logistic (sigmoide)",
                                "output": "softmax + entropía cruzada", "optimizer": "adam",
                                "learning_rate_init": 1e-3, "batch_size": 256, "max_epochs": 40,
                                "tol": 1e-4, "n_iter_no_change": 5, "random_state": seed,
                                "epochs_run": int(clf.n_iter_), "n_parameters": int(sum(a.size for a in clf.coefs_ + clf.intercepts_)),
                                "tuned_on_test": False},
            "fit_time_s": fit_s, "inference_time_s": inf_s, "n_test_evaluated": len(yte),
            "model_size_bytes": int(size), "accuracy_test": float((pred == yte).mean()),
            "macro_f1_test": float(f1_score(yte, pred, average="macro")),
            "top_confusions": top_confusions(yte, pred, names)}


def run_knn(X, y, Xte, yte, names, ks=(3, 5)):
    kmax = max(ks)
    t0 = time.perf_counter()
    nn = NearestNeighbors(n_neighbors=kmax, algorithm="brute", metric="euclidean", n_jobs=-1).fit(X)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    _, ind = nn.kneighbors(Xte)  # exacto: 112 800 x 18 800, todo el test
    search_s = time.perf_counter() - t0
    out = []
    for k in ks:
        t0 = time.perf_counter()
        nb = y[ind[:, :k]]
        votes = np.zeros((len(Xte), N_CLASSES))
        for r in range(k):  # voto por mayoría; empate -> vecino más cercano
            np.add.at(votes, (np.arange(len(Xte)), nb[:, r]), 1.0 + 1e-3 / (r + 1))
        pred = votes.argmax(1)
        inf_s = search_s + (time.perf_counter() - t0)
        out.append({"id": f"knn_k{k}", "name": f"KNN K={k} (euclidiana)", "learning": "supervised",
                    "family": "knn", "metric": "euclidean",
                    "hyperparameters": {"k": k, "metric": "euclidean", "weights": "uniform",
                                        "search": "exacta (fuerza bruta)", "standardize": False},
                    "fit_time_s": fit_s, "inference_time_s": inf_s,
                    "inference_note": "incluye la búsqueda de vecinos (compartida entre K=3 y K=5, una sola pasada con K=5)",
                    "n_train_reference": len(X), "n_test_evaluated": len(yte),
                    "model_size_bytes": int(X.nbytes + y.nbytes),
                    "accuracy_test": float((pred == yte).mean()),
                    "macro_f1_test": float(f1_score(yte, pred, average="macro")),
                    "top_confusions": top_confusions(yte, pred, names)})
    return out


def vote(nb, k):
    """Voto por mayoría entre los k vecinos; empate -> el vecino más cercano."""
    votes = np.zeros((len(nb), N_CLASSES))
    for r in range(k):
        np.add.at(votes, (np.arange(len(nb)), nb[:, r]), 1.0 + 1e-3 / (r + 1))
    return votes.argmax(1)


def knn_l1_exact(X, Q, k=5, n_cand=48, block=256):
    """k vecinos L1 EXACTOS de cada fila de Q en X, con X y Q en [0, 1].

    Cota: |a−b| ≥ (a−b)² cuando |a−b| ≤ 1, luego ‖x−y‖₁ ≥ ‖x−y‖₂². Para cada consulta:
    1) ‖·‖₂² a todo X con un GEMM; 2) L1 exacta sobre los `n_cand` más cercanos en L2 da un
    umbral τ (k-ésima L1); 3) todo y con ‖q−y‖₂² > τ tiene ‖q−y‖₁ > τ y se descarta sin
    error; 4) L1 exacta sobre los supervivientes. Devuelve (índices, distancias L1) ordenados.
    """
    x_sq = np.einsum("ij,ij->i", X, X)
    ind = np.empty((len(Q), k), dtype=np.int64)
    dist = np.empty((len(Q), k), dtype=np.float32)
    survivors = np.empty(len(Q), dtype=np.int64)

    def run(s):
        q = Q[s:s + block]
        D2 = x_sq[None, :] - 2.0 * (q @ X.T) + np.einsum("ij,ij->i", q, q)[:, None]
        cand = np.argpartition(D2, n_cand, axis=1)[:, :n_cand]
        for i in range(len(q)):
            tau = np.partition(np.abs(X[cand[i]] - q[i]).sum(1), k - 1)[k - 1]
            S = np.flatnonzero(D2[i] <= tau + 1e-3)  # margen por redondeo de float32
            d = np.abs(X[S] - q[i]).sum(1)
            top = np.argpartition(d, k - 1)[:k]
            top = top[np.argsort(d[top], kind="stable")]
            ind[s + i], dist[s + i], survivors[s + i] = S[top], d[top], len(S)

    with ThreadPoolExecutor(max(1, min(12, os.cpu_count() or 1))) as ex:
        list(ex.map(run, range(0, len(Q), block)))
    return ind, dist, survivors


def run_knn_metric(X, y, Xte, yte, names, metric, k=5):
    """KNN K=5 con coseno (sklearn, fuerza bruta) o L1 (búsqueda exacta con poda)."""
    t0 = time.perf_counter()
    extra = {}
    if metric == "cosine":
        nn = NearestNeighbors(n_neighbors=k, algorithm="brute", metric="cosine", n_jobs=-1).fit(X)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        _, ind = nn.kneighbors(Xte)
        search = "exacta (fuerza bruta, 1 − cos)"
    else:
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        ind, _, surv = knn_l1_exact(X, Xte, k)
        search = "exacta (poda por cota ‖·‖₁ ≥ ‖·‖₂² y L1 exacta sobre los candidatos)"
        extra = {"pruning": {"median_candidates_per_query": int(np.median(surv)),
                             "p95_candidates_per_query": int(np.percentile(surv, 95)),
                             "train_size": len(X)}}
    search_s = time.perf_counter() - t0
    pred = vote(y[ind], k)
    return {"id": f"knn_k{k}_{metric}", "name": f"KNN K={k} ({METRIC_LABEL[metric]})",
            "learning": "supervised", "family": "knn", "metric": metric,
            "hyperparameters": {"k": k, "metric": metric, "weights": "uniform", "search": search,
                                "standardize": False, **extra},
            "fit_time_s": fit_s, "inference_time_s": search_s,
            "inference_note": "incluye la búsqueda exacta de vecinos sobre las 112 800 muestras de train",
            "n_train_reference": len(X), "n_test_evaluated": len(yte),
            "model_size_bytes": int(X.nbytes + y.nbytes),
            "accuracy_test": float((pred == yte).mean()),
            "macro_f1_test": float(f1_score(yte, pred, average="macro")),
            "top_confusions": top_confusions(yte, pred, names)}


def saved_sample_labels(rid):
    """Etiquetas de cluster de los 6 000 puntos del mapa y sus índices (artefactos de Fase 1)."""
    rj = json.loads((ART / "runs" / f"{rid}.json").read_text())
    sec = rj["bin"]["sections"]["sample_labels"]
    lab = np.fromfile(ART / "runs" / rj["bin"]["file"], dtype="u1", count=sec["shape"][0], offset=sec["offset"])
    sj = json.loads((ART / "scatter_base.json").read_text())
    s = sj["bin"]["sections"]["sample_idx"]
    idx = np.fromfile(ART / sj["bin"]["file"], dtype="<u4", count=s["shape"][0], offset=s["offset"])
    return idx, lab


def run_kmeans_audit(space, k, X, y, Xte, yte, names, cfg, pca50, manifest_run, metric="euclidean"):
    to_space = (lambda A: A) if space == "raw_784d" else (lambda A: pca50.transform(A).astype(np.float32))
    Xs, Xs_te = to_space(X), to_space(Xte)
    res = km.fit(Xs, k, seed=cfg["seed"], n_init=cfg["n_init"], max_iter=cfg["max_iter"], tol=cfg["tol"],
                 metric=metric)
    if metric == "euclidean":
        labels, _ = km.assign(Xs, res.centers)
    else:
        labels, _ = km.predict(Xs, res.centers, metric=metric)
    t0 = time.perf_counter()
    labels_te, _ = km.predict(to_space(Xte), res.centers, metric=metric)
    inf_s = time.perf_counter() - t0

    rid = manifest_run["id"]
    idx, saved = saved_sample_labels(rid)
    agree = float((labels[idx] == saved).mean())
    inertia_rel = abs(res.inertia - manifest_run["metrics"]["inertia"]) / manifest_run["metrics"]["inertia"]

    # --- auditoría post-hoc con etiquetas ---
    cont, cont_te = contingency(y, labels, k), contingency(yte, labels_te, k)
    vote = cont.argmax(1)  # clúster -> clase mayoritaria (mapeo aprendido SOLO con train)
    size = res.centers.nbytes + (0 if space == "raw_784d" else pca50.components_.nbytes + pca50.mean_.nbytes)
    name = f"K-Means K={k} · {space}" if metric == "euclidean" else f"{KM_NAME[metric]} K={k} · {METRIC_LABEL[metric]}"
    return {"id": f"kmeans_{rid}", "name": name, "learning": "unsupervised",
            "supervised_audit_only": True, "run_id": rid, "space": space, "k": k,
            "family": "kmeans", "metric": metric, "algorithm": KM_ALGO[metric],
            "hyperparameters": {"init": manifest_run.get("init", "k-means++"), "algorithm": KM_ALGO[metric], **{
                a: cfg[a] for a in ("seed", "n_init", "max_iter", "tol")}},
            "fit_time_s": res.time_s, "inference_time_s": inf_s, "n_iter": res.n_iter,
            "n_test_evaluated": len(yte), "model_size_bytes": int(size),
            "trained_with_labels": False,
            "cluster_source": {"method": "reproducción determinista con la config de manifest.json (sin etiquetas)",
                               "inertia_rel_diff_vs_manifest": inertia_rel,
                               "sample_label_agreement_vs_saved": agree, "sample_size": int(len(idx))},
            "audit": {"purity_train": purity(cont), "ari_train": float(adjusted_rand_score(y, labels)),
                      "nmi_train": float(normalized_mutual_info_score(y, labels)),
                      "purity_test": purity(cont_te), "ari_test": float(adjusted_rand_score(yte, labels_te)),
                      "nmi_test": float(normalized_mutual_info_score(yte, labels_te)),
                      "majority_vote_accuracy_test": float((vote[labels_te] == yte).mean()),
                      "n_clusters_used": int((cont.sum(1) > 0).sum())},
            "illustrative_clusters": illustrative_clusters(cont, names)}


# -------------------------------------------------------------------- main ---
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=ART / "benchmark.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    manifest = json.loads((ART / "manifest.json").read_text())
    cfg = manifest["config"]
    runs = {r["id"]: r for r in manifest["runs"]}
    X, y, Xte, yte = load_data()
    names = class_names()
    models = []

    m = run_mlp(X, y, Xte, yte, names, args.seed)
    models.append(m)
    print(f"{m['id']:<16s} acc={m['accuracy_test']:.4f} fit={m['fit_time_s']:.1f}s inf={m['inference_time_s']:.2f}s")
    for m in run_knn(X, y, Xte, yte, names):
        models.append(m)
        print(f"{m['id']:<16s} acc={m['accuracy_test']:.4f} fit={m['fit_time_s']:.2f}s inf={m['inference_time_s']:.1f}s")
    for metric in ("manhattan", "cosine"):
        m = run_knn_metric(X, y, Xte, yte, names, metric)
        models.append(m)
        print(f"{m['id']:<16s} acc={m['accuracy_test']:.4f} inf={m['inference_time_s']:.1f}s")

    pca50 = PCA(n_components=50, svd_solver="covariance_eigh").fit(X)  # idéntica a Fase 1 (solo X)
    for space, k, metric in KMEANS_RUNS:
        rid = f"{space}_k{k}" if metric == "euclidean" else f"{space}_{metric}_k{k}"
        m = run_kmeans_audit(space, k, X, y, Xte, yte, names, cfg, pca50, runs[rid], metric)
        models.append(m)
        a = m["audit"]
        print(f"{m['id']:<22s} purity={a['purity_test']:.4f} ari={a['ari_test']:.4f} nmi={a['nmi_test']:.4f} "
              f"agree={m['cluster_source']['sample_label_agreement_vs_saved']:.4f}")

    doc = {
        "version": 2,
        "supervised_audit_only": True,
        "governance": {
            "statement": ("Este archivo es una auditoría supervisada separada. K-Means se entrenó SIN etiquetas "
                          "(solo X); las etiquetas se usan únicamente después, para evaluar los clústeres ya "
                          "formados. MLP y KNN sí son supervisados y se muestran como referencia, no como "
                          "competidores del laboratorio no supervisado."),
            "kmeans_trained_with_labels": False,
            "labels_read_only_by": "ml/benchmark_audit.py"},
        "dataset": {"name": "EMNIST", "split": "balanced", "n_train": len(X), "n_test": len(Xte),
                    "n_classes": N_CLASSES, "class_names": names,
                    "class_names_source": "gzip/emnist-balanced-mapping.txt (NIST oficial: etiqueta -> ASCII)",
                    "note": "En balanced varias minúsculas se fusionan con su mayúscula (c/C, i/I, l/L, o/O, s/S, ...)."},
        "protocol": {
            "evaluation_set": "test completo (18 800 muestras) para todos los modelos; sin subconjunto",
            "hyperparameters_tuned_on_test": False,
            "preprocessing": "píxeles / 255 en [0, 1]; sin estandarización",
            "mlp_reference": ("Topología tomada de la referencia metodológica (solo .py del repo hermano de MNIST): "
                              "1 capa oculta ≤256, oculta sigmoide, salida softmax + entropía cruzada. "
                              "Cambia el optimizador (Adam por mini-lotes en vez de descenso de gradiente "
                              "completo) por tratarse de 47 clases."),
            "knn_reference": "Euclidiana exacta; K=5 de la referencia más K=3.",
            "knn_metrics": ("KNN K=5 con L2, L1 y coseno sobre el test completo. Las tres búsquedas son exactas; "
                            "la L1 poda con ‖x−y‖₁ ≥ ‖x−y‖₂² (píxeles en [0, 1]) y calcula L1 exacta en los candidatos."),
            "kmeans_clusters": ("K ∈ {47, 64}: K-Means en raw_784d y pca_50d (Fase 1, n_init=1); Spherical K-Means "
                                "(coseno) y K-Medians (L1) en raw_784d (Fase 5)."),
            "kmeans_metric_note": ("En K-Means la distancia y el centroide van juntos: la media minimiza Σ‖x−c‖₂², "
                                   "la media normalizada L2 maximiza Σ x̂·ĉ con ‖ĉ‖=1 (coseno) y la mediana por "
                                   "coordenada minimiza Σ‖x−c‖₁. Cambiar solo la distancia de asignación y "
                                   "conservar la media rompe la garantía de que cada paso no empeora el objetivo."),
            "timing_note": "tiempos de pared en CPU de una sola máquina; el KNN incluye la búsqueda exacta completa."},
        "models": models,
    }
    args.out.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
    print(f"OK modelos={len(models)} -> {args.out.relative_to(ROOT)} ({args.out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
