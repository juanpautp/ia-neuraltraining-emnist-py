"""Motor SUPERVISADO en vivo (Fase 7): KNN, MLP y auditoría post-hoc de K-Means. Aislado.

*** Con ml/benchmark_audit.py, este es el ÚNICO módulo autorizado a leer y_train / y_test. ***
backend/engine.py (K-Means) no importa este módulo ni conoce etiquetas: aquí las etiquetas se
usan para entrenar KNN/MLP (supervisados por definición) y, DESPUÉS del ajuste, para auditar
(pureza, ARI, NMI) una corrida de K-Means que se entrenó sin ellas.

  KNN  — búsqueda exacta: sklearn (fuerza bruta) para L2 y coseno; para L1 la poda de Fase 5
         (‖x−y‖₁ ≥ ‖x−y‖₂² en [0, 1]) con L1 exacta sobre los candidatos (`knn_l1_exact`).
  MLP  — 784 → H (ReLU) → 47 (softmax + entropía cruzada), Adam por mini-lotes, en NumPy float32.
         Se retiene el 10 % del pool de train como validación (val_acc por época): el test solo
         se evalúa al terminar, nunca se usa para decidir nada.

Los modelos activos (último KNN y último MLP) quedan en memoria para predecir trazos del lienzo.
"""
from __future__ import annotations

import base64
import itertools
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_audit as ba  # noqa: E402  (autorizado a leer etiquetas)
import kmeans_scratch as km  # noqa: E402
from engine import Cancelled  # noqa: E402

NPZ = ROOT / "data" / "emnist_balanced.npz"
N_CLASSES = ba.N_CLASSES
KNN_K_RANGE = (1, 300)
THUMBS_MAX = 20  # miniaturas devueltas por predicción (la UI no satura el DOM con K grande)
FALLBACK_NAMES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ") + list("abdefghnqrt")  # EMNIST balanced
METRIC_LABEL = ba.METRIC_LABEL


def class_names() -> list[str]:
    try:
        return ba.class_names()
    except Exception:  # noqa: BLE001 — sin data/nist/gzip.zip se usa el mapping fijo de balanced
        return FALLBACK_NAMES


def top_confusions(y: np.ndarray, pred: np.ndarray, names: list[str], n: int = 8) -> list[dict]:
    """Pares (real → predicho) más frecuentes fuera de la diagonal; solo con conteo > 0."""
    cm = np.bincount(y * N_CLASSES + pred, minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES)
    support = cm.sum(1)
    np.fill_diagonal(cm, 0)
    out = []
    for flat in np.argsort(cm, axis=None)[::-1][:n]:
        t, p = divmod(int(flat), N_CLASSES)
        if cm[t, p] == 0:
            break
        out.append({"true": names[t], "pred": names[p], "count": int(cm[t, p]),
                    "pct_of_true_class": round(100 * cm[t, p] / max(1, support[t]), 2)})
    return out


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(y, pred, average="macro", zero_division=0))


def _as_pixels(pixels) -> np.ndarray:
    x = np.asarray(pixels, dtype=np.float32).reshape(-1)
    if x.size != 784 or not np.isfinite(x).all():
        raise ValueError("pixels debe tener 784 valores finitos (28×28 en [0, 1])")
    return np.clip(x, 0.0, 1.0)


class SupervisedEngine:
    def __init__(self, X_train: np.ndarray, pca50, npz: Path = NPZ):
        z = np.load(npz)
        f = lambda a: a.reshape(len(a), -1).astype(np.float32) / 255.0  # noqa: E731
        self.X = X_train  # compartido con LiveEngine: no se duplica en memoria
        self.y = z["y_train"].astype(np.int64)
        self.Xte = f(z["X_test"])
        self.yte = z["y_test"].astype(np.int64)
        self.pca50 = pca50
        self.n, self.n_test = len(self.X), len(self.Xte)
        self.names = class_names()
        self.lock = threading.Lock()  # una corrida supervisada (KNN, MLP o auditoría) a la vez
        self.knn: dict | None = None
        self.mlp: dict | None = None
        self._counter = itertools.count(1)

    def info(self) -> dict:
        return {"n_test": self.n_test, "n_classes": N_CLASSES, "knn_active": self.knn is not None,
                "mlp_active": self.mlp is not None,
                "knn_model": None if self.knn is None else {k: self.knn[k] for k in ("id", "k", "metric", "train_size")},
                "mlp_model": None if self.mlp is None else {k: self.mlp[k] for k in ("id", "hidden_units", "epochs_run")}}

    def _subset(self, n_total: int, size: int, seed: int, salt: int) -> np.ndarray | None:
        """Índices ordenados de una submuestra reproducible; None = todo el conjunto."""
        if size >= n_total:
            return None
        return np.sort(np.random.default_rng([seed, salt]).choice(n_total, size, replace=False))

    # ============================================================ KNN
    def knn_run(self, k: int, metric: str, train_size: int, test_size: int, seed: int = 42) -> dict:
        if not KNN_K_RANGE[0] <= k <= KNN_K_RANGE[1]:
            raise ValueError("k fuera de rango")
        tr = self._subset(self.n, train_size, seed, 11)
        te = self._subset(self.n_test, test_size, seed, 12)
        Xtr, ytr = (self.X, self.y) if tr is None else (self.X[tr], self.y[tr])
        Xq, yq = (self.Xte, self.yte) if te is None else (self.Xte[te], self.yte[te])
        k = min(k, len(Xtr))

        t0 = time.perf_counter()
        nn = None
        if metric != "manhattan":
            nn = NearestNeighbors(n_neighbors=k, algorithm="brute", metric=metric, n_jobs=-1).fit(Xtr)
        fit_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        extra: dict = {}
        if metric == "manhattan":
            ind, _, surv = ba.knn_l1_exact(Xtr, Xq, k, n_cand=min(len(Xtr) - 1, max(48, 3 * k)))
            search = "exacta (poda ‖·‖₁ ≥ ‖·‖₂² y L1 exacta sobre los candidatos)"
            extra = {"pruning": {"median_candidates_per_query": int(np.median(surv)),
                                 "p95_candidates_per_query": int(np.percentile(surv, 95))}}
        else:
            _, ind = nn.kneighbors(Xq)
            search = "exacta (fuerza bruta)" + (" · 1 − cos" if metric == "cosine" else "")
        pred = ba.vote(ytr[ind], k)
        inf_s = time.perf_counter() - t0

        rid = f"knn_live_{next(self._counter):03d}_{metric}_k{k}"
        self.knn = {"id": rid, "k": k, "metric": metric, "Xtr": Xtr, "ytr": ytr, "nn": nn,
                    "tr": tr, "train_size": int(len(Xtr)), "n_cand": min(len(Xtr) - 1, max(48, 3 * k))}
        return {"id": rid, "name": f"KNN K={k} ({METRIC_LABEL[metric]})", "family": "knn", "learning": "supervised",
                "metric": metric, "live": True,
                "hyperparameters": {"k": k, "metric": metric, "weights": "uniform", "search": search,
                                    "train_size": int(len(Xtr)), "test_size": int(len(Xq)), **extra},
                "fit_time_s": fit_s, "inference_time_s": inf_s, "per_query_ms": 1000 * inf_s / len(Xq),
                "n_train": int(len(Xtr)), "n_test_evaluated": int(len(Xq)),
                "model_size_bytes": int(Xtr.nbytes + ytr.nbytes),
                "accuracy_test": float((pred == yq).mean()), "macro_f1_test": macro_f1(yq, pred),
                "top_confusions": top_confusions(yq, pred, self.names)}

    def knn_predict(self, pixels) -> dict:
        m = self.knn
        if m is None:
            raise LookupError("No hay un modelo KNN activo: ejecuta KNN en vivo primero")
        x = _as_pixels(pixels)[None, :]
        k, metric = m["k"], m["metric"]
        t0 = time.perf_counter()
        if metric == "manhattan":
            ind, dist, _ = ba.knn_l1_exact(m["Xtr"], x, k, n_cand=m["n_cand"])
        else:
            dist, ind = m["nn"].kneighbors(x)
        pred = int(ba.vote(m["ytr"][ind], k)[0])
        ms = 1000 * (time.perf_counter() - t0)
        ind, dist = ind[0], dist[0]
        labels = m["ytr"][ind]
        gidx = ind if m["tr"] is None else m["tr"][ind]
        counts = np.bincount(labels, minlength=N_CLASSES)
        votes = [{"name": self.names[c], "count": int(counts[c])} for c in np.argsort(counts)[::-1][:5] if counts[c]]
        shown = min(k, THUMBS_MAX)  # el voto usa los K vecinos; solo las más cercanas llevan miniatura
        thumbs = np.rint(m["Xtr"][ind[:shown]] * 255).astype(np.uint8)
        return {"pred": pred, "pred_name": self.names[pred], "k": k, "metric": metric, "ms": ms, "votes": votes,
                "neighbors": [{"index": int(g), "label": int(l), "name": self.names[int(l)], "dist": float(d)}
                              for g, l, d in zip(gidx, labels, dist)],
                "thumbs_shown": shown, "thumbs_b64": base64.b64encode(thumbs.tobytes()).decode("ascii")}

    # ============================================================ MLP
    @staticmethod
    def _forward(P: dict, X: np.ndarray):
        z1 = X @ P["W1"] + P["b1"]
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ P["W2"] + P["b2"]
        z2 -= z2.max(axis=1, keepdims=True)
        e = np.exp(z2)
        return z1, a1, e / e.sum(axis=1, keepdims=True)

    def mlp_run(self, p: dict, emit: Callable[[str, dict], None], cancel: threading.Event) -> None:
        H, lr, epochs, bs, seed = p["hidden_units"], p["lr"], p["epochs"], p["batch_size"], p["seed"]
        rng = np.random.default_rng(seed)
        pool = self._subset(self.n, p["train_size"], seed, 21)
        pool = np.arange(self.n) if pool is None else pool
        perm = rng.permutation(pool)
        n_val = max(200, len(perm) // 10)
        val_idx, fit_idx = np.sort(perm[:n_val]), perm[n_val:]
        Xf, yf = self.X[fit_idx], self.y[fit_idx]
        Xv, yv = self.X[val_idx], self.y[val_idx]
        rid = f"mlp_live_{next(self._counter):03d}_{H}"
        emit("start", {"id": rid, "hidden_units": H, "epochs": epochs, "n_fit": int(len(fit_idx)), "n_val": int(n_val),
                       "batch_size": bs, "lr": lr, "n_parameters": int(784 * H + H + H * N_CLASSES + N_CLASSES)})

        P = {"W1": (rng.standard_normal((784, H)) * np.sqrt(2.0 / 784)).astype(np.float32), "b1": np.zeros(H, np.float32),
             "W2": (rng.standard_normal((H, N_CLASSES)) * np.sqrt(2.0 / H)).astype(np.float32), "b2": np.zeros(N_CLASSES, np.float32)}
        M = {k: np.zeros_like(v) for k, v in P.items()}
        V = {k: np.zeros_like(v) for k, v in P.items()}
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
        t_all = time.perf_counter()
        hist = []
        for ep in range(1, epochs + 1):
            order = rng.permutation(len(fit_idx))
            loss_sum = 0.0
            for s in range(0, len(order), bs):
                if cancel.is_set():
                    raise Cancelled()
                b = order[s:s + bs]
                xb, yb = Xf[b], yf[b]
                z1, a1, prob = self._forward(P, xb)
                n = len(b)
                loss_sum += float(-np.log(np.maximum(prob[np.arange(n), yb], 1e-12)).sum())
                d2 = prob
                d2[np.arange(n), yb] -= 1.0
                d2 /= n
                g = {"W2": a1.T @ d2, "b2": d2.sum(0)}
                d1 = (d2 @ P["W2"].T) * (z1 > 0)
                g["W1"], g["b1"] = xb.T @ d1, d1.sum(0)
                step += 1
                c1, c2 = 1 - b1 ** step, 1 - b2 ** step
                for key in P:
                    M[key] = b1 * M[key] + (1 - b1) * g[key]
                    V[key] = b2 * V[key] + (1 - b2) * g[key] * g[key]
                    P[key] -= (lr * (M[key] / c1) / (np.sqrt(V[key] / c2) + eps)).astype(np.float32)
            _, _, pv = self._forward(P, Xv)
            val_acc = float((pv.argmax(1) == yv).mean())
            val_loss = float(-np.log(np.maximum(pv[np.arange(len(yv)), yv], 1e-12)).mean())
            row = {"epoch": ep, "train_loss": loss_sum / len(order), "val_loss": val_loss, "val_acc": val_acc,
                   "elapsed_s": round(time.perf_counter() - t_all, 3)}
            hist.append(row)
            if not np.isfinite(row["train_loss"]):
                raise ValueError("el entrenamiento divergió (loss no finita): baja el learning rate")
            emit("epoch", row)
        fit_s = time.perf_counter() - t_all

        emit("phase", {"name": "test", "label": "Evaluando en test"})
        t0 = time.perf_counter()
        _, _, pt = self._forward(P, self.Xte)
        pred = pt.argmax(1)
        inf_s = time.perf_counter() - t0
        n_par = int(sum(a.size for a in P.values()))
        self.mlp = {"id": rid, "params": P, "hidden_units": H, "epochs_run": epochs}
        emit("done", {"id": rid, "name": f"MLP 784→{H}→47", "family": "mlp", "learning": "supervised", "live": True,
                      "hyperparameters": {"hidden_units": H, "activation": "ReLU", "output": "softmax + entropía cruzada",
                                          "optimizer": "adam", "lr": lr, "batch_size": bs, "epochs": epochs, "seed": seed,
                                          "train_size": int(len(pool)), "n_fit": int(len(fit_idx)), "n_val": int(n_val),
                                          "n_parameters": n_par, "tuned_on_test": False},
                      "fit_time_s": fit_s, "inference_time_s": inf_s, "per_query_ms": 1000 * inf_s / len(self.Xte),
                      "n_test_evaluated": int(len(self.yte)), "model_size_bytes": int(sum(a.nbytes for a in P.values())),
                      "accuracy_test": float((pred == self.yte).mean()), "macro_f1_test": macro_f1(self.yte, pred),
                      "top_confusions": top_confusions(self.yte, pred, self.names), "history": hist})

    def mlp_predict(self, pixels) -> dict:
        m = self.mlp
        if m is None:
            raise LookupError("No hay un modelo MLP activo: entrena el MLP en vivo primero")
        x = _as_pixels(pixels)[None, :]
        t0 = time.perf_counter()
        _, _, prob = self._forward(m["params"], x)
        ms = 1000 * (time.perf_counter() - t0)
        p = prob[0].astype(np.float64)
        top = np.argsort(p)[::-1][:5]
        return {"pred": int(top[0]), "pred_name": self.names[int(top[0])], "ms": ms, "id": m["id"],
                "top5": [{"class": int(c), "name": self.names[int(c)], "prob": float(p[c])} for c in top]}

    # ============================================================ auditoría post-hoc de K-Means
    def audit_kmeans(self, run: dict) -> dict:
        """Pureza, ARI y NMI de una corrida en vivo ya entrenada SIN etiquetas (se usan solo aquí)."""
        k, metric, space = run["k"], run["metric"], run["space"]
        sub = run["sub"]
        y_fit = self.y if sub is None else self.y[sub]
        labels = run["labels"]
        cont = ba.contingency(y_fit, labels, k)
        vote = cont.argmax(1)  # clúster → clase mayoritaria (aprendida solo con la muestra de ajuste)
        Xte = self.Xte if space == "raw_784d" else self.pca50.transform(self.Xte).astype(np.float32)
        t0 = time.perf_counter()
        labels_te, _ = km.predict(Xte, run["centers"], metric=metric)
        inf_s = time.perf_counter() - t0
        cont_te = ba.contingency(self.yte, labels_te, k)
        size = run["centers"].nbytes + (0 if space == "raw_784d" else self.pca50.components_.nbytes + self.pca50.mean_.nbytes)
        return {"purity_train": ba.purity(cont), "ari_train": float(adjusted_rand_score(y_fit, labels)),
                "nmi_train": float(normalized_mutual_info_score(y_fit, labels)),
                "purity_test": ba.purity(cont_te), "ari_test": float(adjusted_rand_score(self.yte, labels_te)),
                "nmi_test": float(normalized_mutual_info_score(self.yte, labels_te)),
                "majority_vote_accuracy_test": float((vote[labels_te] == self.yte).mean()),
                "n_clusters_used": int((cont.sum(1) > 0).sum()), "n_fit": int(len(y_fit)),
                "inference_time_s": inf_s, "model_size_bytes": int(size), "fit_time_s": run["fit_time_s"],
                "n_iter": run["n_iter"], "n_test_evaluated": int(self.n_test), "trained_with_labels": False}
