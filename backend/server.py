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


class RunParams(BaseModel):
    k: int = Field(ge=K_RANGE[0], le=K_RANGE[1], description="número de clústeres (libre, 2–80)")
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


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'), allow_nan=False)}\n\n"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = LiveEngine()  # una sola vez: X_train, PCA 50D y plano 2D del mapa
    yield


app = FastAPI(title="Motor K-Means en vivo", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/api/health")
def health() -> dict:
    return app.state.engine.info()


@app.post("/api/kmeans/run")
async def run_kmeans(params: RunParams) -> StreamingResponse:
    engine: LiveEngine = app.state.engine
    if not engine.lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Ya hay una corrida en curso")
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    cancel = threading.Event()

    def emit(event: str | None, data: dict | None = None) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, (event, data))

    def worker() -> None:
        try:
            engine.run(params.model_dump(), emit, cancel)
        except Cancelled:
            emit("cancelled", {})
        except Exception as exc:  # noqa: BLE001 — se informa al cliente, no se propaga
            emit("error", {"message": f"{type(exc).__name__}: {exc}"})
        finally:
            engine.lock.release()
            emit(None)

    threading.Thread(target=worker, name="kmeans-live", daemon=True).start()

    async def stream():
        try:
            while True:
                event, data = await queue.get()
                if event is None:
                    break
                yield sse(event, data)
        finally:
            cancel.set()  # cliente desconectado o fin normal: el ajuste se aborta si sigue vivo

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
