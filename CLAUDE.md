# CLAUDE.md — Laboratorio de clustering K-Means sobre EMNIST

Proyecto final universitario de IA: laboratorio visual interactivo de **clustering no supervisado (K-Means)** sobre EMNIST, más una sección **separada** de benchmark supervisado (MLP y KNN).

## Estructura

| Carpeta      | Contenido                                                              |
|--------------|------------------------------------------------------------------------|
| `ml/`        | Python: descarga, K-Means, evaluación, benchmark MLP/KNN.              |
| `frontend/`  | App web del laboratorio (consume `artifacts/`).                        |
| `artifacts/` | Salidas generadas (centroides, proyecciones 2D, métricas).             |
| `scripts/`   | Orquestación (build, export, capturas).                                |
| `data/`      | Dataset cacheado. Ignorado por git.                                    |

Entorno: `.venv/` con `uv` (Python 3.11); ejecutar con `.venv/bin/python`.
Sistema visual: `DESIGN.md` es la fuente única de verdad.

## Reglas permanentes

### 1. Regla académica
- El entrenamiento de K-Means **NUNCA** puede recibir etiquetas `y`: ni como argumento, ni para inicializar centroides, ni para elegir `k`, ni para filtrar u ordenar datos. Las funciones de ajuste aceptan solo `X`; si una firma de entrenamiento incluye `y`, es un bug.
- Las etiquetas se usan únicamente **después** del ajuste y **solo para evaluar** (pureza, ARI, NMI, contingencia cluster→clase), en módulos separados del entrenamiento.
- El benchmark supervisado (MLP, KNN) vive en su propio módulo y sección de UI; no comparte estado con K-Means.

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
