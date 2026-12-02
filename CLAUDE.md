# CLAUDE.md — Laboratorio de clustering K-Means sobre EMNIST

Proyecto final universitario de IA: laboratorio visual interactivo de **clustering no supervisado (K-Means)** sobre EMNIST, más una sección **separada** de benchmark supervisado (MLP y KNN).

## Estructura

| Carpeta      | Contenido                                                              |
|--------------|------------------------------------------------------------------------|
| `ml/`        | Python: descarga, K-Means, evaluación, benchmark MLP/KNN.              |
| `backend/`   | Motor K-Means en vivo (FastAPI + SSE, Fase 6). Solo lee `X_train`.     |
| `frontend/`  | App web del laboratorio (consume `artifacts/`).                        |
| `artifacts/` | Salidas generadas (centroides, proyecciones 2D, métricas).             |
| `scripts/`   | Orquestación (build, export, capturas).                                |
| `data/`      | Dataset cacheado. Ignorado por git.                                    |

Entorno: `.venv/` con `uv` (Python 3.11); ejecutar con `.venv/bin/python`.
En vivo: `npm run dev:live` (backend :8000 + frontend :5173) o `.venv/bin/python -m uvicorn backend.server:app` aparte. Sin backend, la app usa `artifacts/` y muestra `MOTOR LOCAL: OFFLINE`.
Frontend: Vite + TypeScript sin framework (`npm --prefix frontend run dev` / `run build`). Lee `artifacts/` vía `/artifacts/*` (middleware en dev, copia a `dist/artifacts/` en build). Cada componente lleva `data-component="..."`.
Sistema visual: `DESIGN.md` es la fuente única de verdad.

## Reglas permanentes

### 1. Regla académica
- El entrenamiento de K-Means **NUNCA** puede recibir etiquetas `y`: ni como argumento, ni para inicializar centroides, ni para elegir `k`, ni para filtrar u ordenar datos. Las funciones de ajuste aceptan solo `X`; si una firma de entrenamiento incluye `y`, es un bug.
- Las etiquetas se usan únicamente **después** del ajuste y **solo para evaluar** (pureza, ARI, NMI, contingencia cluster→clase).
- **`ml/benchmark_audit.py` es el ÚNICO módulo autorizado a leer `y_train`/`y_test`** (benchmark MLP/KNN y auditoría post-hoc de K-Means). Ningún otro módulo puede nombrarlas; `ml/test_benchmark_audit.py` lo verifica. Su salida es `artifacts/benchmark.json` (`supervised_audit_only: true`) y se muestra en una sección de UI separada.
- `backend/` (motor en vivo) solo carga la clave `X_train` del `.npz`, jamás `y_train`/`y_test`; `ml/test_live_api.py` lo verifica.
- Fase 1 usa `n_init=1` por decisión del equipo; `artifacts/` se mantiene versionado en git para la demo/despliegue.

### 2. Regla de tokens
- Prohibido imprimir barras de progreso (`tqdm`, progreso de `torchvision`/`urllib`/`pip`). Usar modos silenciosos (`-q`, `--quiet`).
- Prohibido imprimir arrays grandes. Inspeccionar con `shape`, `dtype`, `min/max`, `mean`.
- Prohibido `cat`/`Read` completo de JSON en `artifacts/`. Verificar con resúmenes programáticos (claves, longitudes, bytes).
- Los scripts imprimen una línea de resumen por paso.

### 3. Regla de diseño
- Prohibido copiar estilos, layouts, componentes o paletas de repositorios anteriores (p. ej. `ia-neuraltraining-mnist-py`). No usarlos como referencia visual.
- Todo estilo sale de los tokens de `DESIGN.md`; nada de valores sueltos.
- Evitar estética genérica de "app de IA" (gradientes morado-azul, glassmorphism, emojis decorativos).

## Datos
- EMNIST crudo viene transpuesto (rotado 90° y espejado). `ml/download_emnist.py` lo normaliza al estilo MNIST; todo loader debe reutilizar esa lógica.
- Verificación visual: `ml/orientation_check.png`.

## Calidad de UI
- Todo cambio visual se cierra con `/jury` (`.claude/commands/jury.md`). Aprobación: todas las categorías ≥ 8/10.
