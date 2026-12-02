"""Servidor del motor K-Means en vivo (Fase 6): FastAPI + SSE.

    .venv/bin/python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000

Regla académica (CLAUDE.md): el servidor solo conoce X. No lee, importa ni menciona las etiquetas
de EMNIST; el ajuste se delega en ml/kmeans_scratch.fit(X, ...), que no acepta etiquetas.

  GET  /api/health      -> {"status": "ok", "engine": "live", ...} cuando X_train ya está en memoria
  POST /api/kmeans/run  -> text/event-stream con los eventos:
        start   configuración efectiva (id, n_fit, algoritmo)
        iter    iter, inertia, delta, changed, converged, xy (centroides en el plano del mapa)
        phase   fase posterior al ajuste (métricas, vecinos)
        done    {meta, bin_b64}: paquete compatible con runs/*.json + .bin
        error / cancelled

Fase 7 (supervisado, aislado en backend/supervised_engine.py, el único con acceso a etiquetas):
  POST /api/knn/run            KNN exacto (L2, L1 con poda, coseno) -> JSON con métricas
  POST /api/knn/predict        trazo 28×28 -> clase y K vecinos reales (índices, etiquetas, miniaturas)
  POST /api/mlp/run            SSE: start, epoch (train_loss, val_acc, ...), phase, done
  POST /api/mlp/predict        trazo 28×28 -> top-5 de probabilidades softmax del MLP activo
  POST /api/kmeans/audit-live  pureza, ARI y NMI post-hoc de una corrida de K-Means en vivo
Este archivo no lee etiquetas: solo enruta hacia los motores.
"""
from __future__ import annotations

import asyncio
import json
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import ITER_RANGE, K_RANGE, SAMPLE_RANGE, Cancelled, LiveEngine  # noqa: E402
from supervised_engine import KNN_K_RANGE, SupervisedEngine  # noqa: E402


class RunParams(BaseModel):
    k: int = Field(ge=K_RANGE[0], le=K_RANGE[1], description="número de clústeres (libre, 2–300)")
    metric: Literal["euclidean", "cosine", "manhattan"] = "euclidean"
    space: Literal["raw_784d", "pca_50d"] = "raw_784d"
    max_iter: int = Field(default=40, ge=ITER_RANGE[0], le=ITER_RANGE[1])
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    sample_size: int = Field(default=30000, ge=SAMPLE_RANGE[0], le=SAMPLE_RANGE[1])

    @model_validator(mode="after")
    def _coherent(self) -> "RunParams":
        if self.space == "pca_50d" and self.metric != "euclidean":
            raise ValueError("pca_50d solo está disponible con la métrica euclidean")
        if self.k > self.sample_size:
            raise ValueError("k no puede superar sample_size")
        return self


class KnnParams(BaseModel):
    k: int = Field(default=5, ge=KNN_K_RANGE[0], le=KNN_K_RANGE[1])
    metric: Literal["euclidean", "manhattan", "cosine"] = "euclidean"
    train_size: int = Field(default=50000, ge=1000, le=112800)
    test_size: int = Field(default=5000, ge=100, le=18800)


class MlpParams(BaseModel):
    hidden_units: int = Field(default=256, ge=8, le=1024)
    lr: float = Field(default=1e-3, gt=0, le=1.0)
    epochs: int = Field(default=15, ge=1, le=5000)
    batch_size: int = Field(default=256, ge=16, le=4096)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    train_size: int = Field(default=50000, ge=1000, le=112800)


class PixelsBody(BaseModel):
    pixels: list[float] = Field(min_length=784, max_length=784, description="28×28 en [0, 1], fila a fila")


class AuditBody(BaseModel):
    run_id: str


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'), allow_nan=False)}\n\n"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = LiveEngine()  # una sola vez: X_train, PCA 50D y plano 2D del mapa
    app.state.sup = SupervisedEngine(app.state.engine.X, app.state.engine.pca50)  # etiquetas: solo aquí
    yield


app = FastAPI(title="Motor K-Means en vivo", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/api/health")
def health() -> dict:
    return {**app.state.engine.info(), "supervised": app.state.sup.info()}


def sse_response(lock: threading.Lock, job) -> StreamingResponse:
    """Ejecuta `job(emit, cancel)` en un hilo y lo transmite por SSE; el lock ya está tomado."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    cancel = threading.Event()

    def emit(event: str | None, data: dict | None = None) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, (event, data))

    def worker() -> None:
        try:
            job(emit, cancel)
        except Cancelled:
            emit("cancelled", {})
        except Exception as exc:  # noqa: BLE001 — se informa al cliente, no se propaga
            emit("error", {"message": f"{type(exc).__name__}: {exc}"})
        finally:
            lock.release()
            emit(None)

    threading.Thread(target=worker, name="live-job", daemon=True).start()

    async def stream():
        try:
            while True:
                event, data = await queue.get()
                if event is None:
                    break
                yield sse(event, data)
        finally:
            cancel.set()  # cliente desconectado o fin normal: el trabajo se aborta si sigue vivo

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def take(lock: threading.Lock, what: str) -> None:
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail=f"Ya hay {what} en curso")


@app.post("/api/kmeans/run")
async def run_kmeans(params: RunParams) -> StreamingResponse:
    engine: LiveEngine = app.state.engine
    take(engine.lock, "una corrida")
    return sse_response(engine.lock, lambda emit, cancel: engine.run(params.model_dump(), emit, cancel))


# ------------------------------------------------------------------ supervisado (Fase 7)
@app.post("/api/knn/run")
def run_knn(params: KnnParams) -> dict:
    sup: SupervisedEngine = app.state.sup
    take(sup.lock, "una corrida supervisada")
    try:
        return sup.knn_run(params.k, params.metric, params.train_size, params.test_size)
    finally:
        sup.lock.release()


@app.post("/api/knn/predict")
def predict_knn(body: PixelsBody) -> dict:
    try:
        return app.state.sup.knn_predict(body.pixels)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/mlp/run")
async def run_mlp(params: MlpParams) -> StreamingResponse:
    sup: SupervisedEngine = app.state.sup
    take(sup.lock, "una corrida supervisada")
    return sse_response(sup.lock, lambda emit, cancel: sup.mlp_run(params.model_dump(), emit, cancel))


@app.post("/api/mlp/predict")
def predict_mlp(body: PixelsBody) -> dict:
    try:
        return app.state.sup.mlp_predict(body.pixels)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/kmeans/audit-live")
def audit_kmeans_live(body: AuditBody) -> dict:
    """Auditoría post-hoc (con etiquetas) de una corrida de K-Means en vivo entrenada sin ellas."""
    run = app.state.engine.runs.get(body.run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Corrida no encontrada (el motor conserva las últimas 8)")
    sup: SupervisedEngine = app.state.sup
    take(sup.lock, "una corrida supervisada")
    try:
        return {"run_id": body.run_id, "k": run["k"], "metric": run["metric"], "space": run["space"],
                "audit": sup.audit_kmeans(run)}
    finally:
        sup.lock.release()
