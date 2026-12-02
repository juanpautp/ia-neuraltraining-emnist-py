# Banco de ensayo · K-Means sobre EMNIST

Proyecto final de Inteligencia Artificial: un laboratorio visual e interactivo de **clustering no supervisado (K-Means)** sobre EMNIST *balanced* (112 800 imágenes de train, 18 800 de test, 47 clases), más una **auditoría supervisada separada** (MLP y KNN) que sirve solo como referencia.

Video de convergencia (1080p60, 10 s, datos reales): [`exports/convergence.mp4`](exports/convergence.mp4).

## Arquitectura

```
data/nist/gzip.zip ──► ml/download_emnist.py ──► data/emnist_balanced.npz
                                                        │
                    ┌───────────── solo X ──────────────┤
                    ▼                                   ▼
   ml/run_unsupervised_experiments.py         ml/benchmark_audit.py   (único lector de y)
   (ml/kmeans_scratch.py, NumPy)              MLP · KNN · auditoría post-hoc de K-Means
                    │                                   │
                    ▼                                   ▼
   artifacts/manifest.json                    artifacts/benchmark.json
   artifacts/scatter_base.{json,bin}          (supervised_audit_only: true)
   artifacts/runs/{space}_k{k}.{json,bin}               │
                    └──────────────┬────────────────────┘
                                   ▼
            frontend/  (Vite + TypeScript, sin framework de UI)
            scripts/jury_capture.mjs · scripts/render_convergence_video.mjs
```

| Carpeta | Contenido |
|---|---|
| `ml/` | Descarga y orientación de EMNIST, K-Means desde cero (K-Means++ y Lloyd), experimentos, benchmark y tests. |
| `artifacts/` | Salidas versionadas que consume la UI: centroides por snapshot, proyección 2D, métricas y auditoría. |
| `frontend/` | Laboratorio web. Lee `artifacts/` con un cargador perezoso: los `.bin` se leen con los offset, dtype y shape exactos del JSON. |
| `scripts/` | Capturas de auditoría visual (Playwright) y render del video de convergencia (Playwright + ffmpeg). |
| `exports/` | `convergence.mp4` para diapositivas. |

- **K-Means** (`ml/kmeans_scratch.py`): inicialización K-Means++ y Lloyd full-batch en NumPy, con historial por iteración (inercia, Δ y cambios de asignación) y snapshots de centroides. `n_init=1`, `seed=42`, `tol=1e-4`, `max_iter=100`.
- **Tres métricas** (`fit(X, k, metric=...)`). En K-Means la distancia y la regla del centroide van juntas: cada actualización es el minimizador exacto de su propio objetivo.

  | Métrica | Algoritmo | Distancia | Centroide |
  |---|---|---|---|
  | `euclidean` | K-Means (Lloyd) | ‖x − c‖₂² | media aritmética |
  | `cosine` | Spherical K-Means | 1 − x̂·ĉ, con x̂ = x/‖x‖₂ | Σx̂ / ‖Σx̂‖₂ (media normalizada L2) |
  | `manhattan` | K-Medians | ‖x − c‖₁ | mediana coordenada a coordenada |

  La distancia L1 se calcula en bloques de ~16 MB repartidos en hilos, y la mediana se calcula clúster por clúster. Coseno y L1 se ajustan sobre `raw_784d` con K ∈ {10, 20, 32, 47, 64} (`runs/raw_784d_{cosine|manhattan}_k{k}.*`).
- **Espacios**: `raw_784d` (píxeles / 255) y `pca_50d` (PCA ajustada solo con `X_train`; 85.4 % de la varianza). K ∈ {10, 20, 32, 47, 64}.
- **Métricas no supervisadas**: `inertia_784d` (siempre medida en píxeles, para comparar espacios y variantes en el mismo eje), Silhouette (muestra de 10 000) y Davies-Bouldin. Ambas usan la distancia de cada variante; para coseno y L1, Davies-Bouldin se generaliza a esa distancia.
- **Auditoría por métrica**: KNN K=5 con L2, L1 y coseno sobre el test completo. Las tres búsquedas son exactas. La L1 usa la cota ‖x−y‖₁ ≥ ‖x−y‖₂², válida con píxeles en [0, 1]: descarta candidatos con un GEMM y calcula la L1 exacta solo sobre los supervivientes (≈ 15 s en lugar de ≈ 160 s). También se auditan Spherical K-Means y K-Medians con K=47 y K=64.
- **Frontend**: tokens visuales literales de [`DESIGN.md`](DESIGN.md) ("Banco de ensayo"), Canvas 2D para 6 000 puntos y glifos 28×28, y SVG para ejes y curvas. El lienzo de dibujo asigna el clúster en JS puro, en menos de 1 ms.

## Garantía de aprendizaje 100 % no supervisado

1. **Las funciones de ajuste solo aceptan `X`.** `kmeans_scratch.fit(X, k, ...)` no tiene ningún parámetro de etiquetas. Las etiquetas no se usan para inicializar, elegir K, filtrar ni ordenar.
2. **Un único lector de etiquetas.** `ml/benchmark_audit.py` es el único módulo autorizado a leer `y_train`/`y_test`. Las usa *después* del ajuste para calcular pureza, ARI, NMI, la contingencia cluster→clase y entrenar MLP/KNN como referencia. Su salida (`benchmark.json`) lleva `supervised_audit_only: true` y se muestra en una sección de UI separada por una regla gruesa.
3. **Tests de gobernanza** (`pytest`):
   - `ml/test_benchmark_audit.py::test_only_benchmark_audit_reads_labels` recorre `ml/` y falla si un módulo no autorizado nombra `y_train` o `y_test`.
   - `ml/test_kmeans.py::test_no_labels_in_api` verifica que las firmas de ajuste no aceptan etiquetas.
   - `ml/test_kmeans.py::test_source_never_touches_labels` verifica que el código de K-Means nunca las referencia.
   - `ml/test_kmeans.py::test_variants_have_no_labels_and_converge_monotone[euclidean|cosine|manhattan]` comprueba, en las tres variantes, que la firma solo recibe `X`, que el objetivo es monótono no creciente y que la corrida converge. Otros tests verifican las reglas de actualización (centroides de norma 1 y medianas por coordenada en el punto fijo) y la exactitud de la búsqueda L1 con poda.
4. **Reproducción verificada.** La auditoría vuelve a entrenar K-Means sin etiquetas con la configuración de `manifest.json` y comprueba que coincide con los artefactos de la Fase 1 (diferencia relativa de inercia ≤ 1.3e-13 en las 4 corridas auditadas y 100 % de acuerdo en las 6 000 asignaciones del mapa).

## Reproducir el flujo completo

Requisitos: Python 3.11 con [`uv`](https://docs.astral.sh/uv/), Node ≥ 20 y `ffmpeg` (`brew install ffmpeg`).

```bash
uv venv --python 3.11 .venv && uv pip install -q -r requirements.txt
```

1. **Datos.** Coloca el zip oficial de NIST en `data/nist/gzip.zip` (https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip) y conviértelo. Corrige la transposición de EMNIST y genera `ml/orientation_check.png`.

```bash
.venv/bin/python ml/download_emnist.py --split balanced
```

2. **Experimentos no supervisados.** Genera `artifacts/manifest.json`, `scatter_base.*` y `runs/*` para las tres métricas. Las corridas nuevas se fusionan con las ya registradas en el manifest; si generas una sola métrica (`--metrics cosine manhattan`), las demás se conservan.

```bash
.venv/bin/python ml/run_unsupervised_experiments.py --ks 10 20 32 47 64 --metrics euclidean cosine manhattan
```

3. **Benchmark supervisado y auditoría post-hoc.** Genera `artifacts/benchmark.json`:

```bash
.venv/bin/python ml/benchmark_audit.py
```

4. **Tests:**

```bash
.venv/bin/python -m pytest ml -q
```

5. **Frontend.** En desarrollo, el middleware de Vite sirve `artifacts/` en `/artifacts/*`. En el build se copia a `dist/artifacts/`.

```bash
npm --prefix frontend install
```

```bash
npm --prefix frontend run dev
```

```bash
npm --prefix frontend run build && npm --prefix frontend run preview
```

6. **Video de convergencia** (1080p · 60 fps · 10 s, datos reales de `raw_784d_k20`). Genera `frontend/public/convergence.mp4` y `exports/convergence.mp4`:

```bash
npx --prefix frontend playwright install chromium
```

```bash
node scripts/render_convergence_video.mjs --run raw_784d_k20 --seconds 10 --fps 60
```

7. **Auditoría visual `/jury`** (opcional). Hace el build, levanta `vite preview`, captura desktop 1440×900, laptop 1024×768 y móvil 390×844, y comprueba consola, overflow, targets ≥ 44 px, `prefers-reduced-motion` y el modal del video. Escribe en `.jury/`:

```bash
node scripts/jury_capture.mjs
```

## Componentes de la UI (`data-component`)

Cada componente raíz lleva un atributo `data-component` estable. Así se puede seleccionar y probar variantes visuales A/B/C en vivo con el editor de **Impeccable** en el navegador, sin tocar el resto de la página:

| Selector | Qué contiene |
|---|---|
| `[data-component="instrument-header"]` | Cabecera: K, `raw_784d`/`pca_50d`, métrica (`Euclidiana L2` / `Coseno · Spherical` / `Manhattan · K-Medians`) con el visor de la fórmula activa y su regla de centroide (desplegable en móvil), y KPIs. |
| `[data-component="centroid-grid"]` | Grilla de centroides 28×28 (84 px / 56 px, `pixelated`) y panel lateral de inspección (histograma de distancias y 6 vecinos reales). |
| `[data-component="scatter-2d"]` | Mapa PCA(2) de 6 000 puntos con formas por clúster, centroides tipo diana con estela, brush/zoom, leyenda y tooltip con miniatura. |
| `[data-component="iteration-player"]` | Reproductor de iteraciones: pasos, velocidad 0.5×–4×, slider accesible, lectura ITER/INERCIA/Δ/CAMBIOS, sparkline y sello CONVERGIDO. |
| `[data-component="draw-probe"]` | Lienzo "Dibuja y agrupa": entrada 28×28 con el protocolo EMNIST, Top-3 de distancias con la fórmula de la métrica activa (L2, 1 − cos o L1), ejemplos reales y proyección en el mapa. |
| `[data-component="diagnostics"]` | Curvas del codo (`inertia_784d`), Silhouette y Davies-Bouldin por K y espacio. |
| `[data-component="benchmark-audit"]` | Auditoría supervisada separada: tabla MLP vs KNN vs K-Means con filtro por métrica, comparador de métricas (KNN L2/L1/coseno y K-Means vs Spherical vs K-Medians), confusiones y clústeres ilustrativos. |

El video de convergencia se abre desde un botón discreto en la cabecera del laboratorio. Se muestra en un `<dialog>`: no se descarga ni se reproduce hasta que se abre.

## Licencia de los datos

EMNIST © NIST (Cohen, Afshar, Tapson y van Schaik, 2017). El dataset no se versiona (`data/` está en `.gitignore`).
