# DESIGN.md — Sistema visual "Banco de ensayo"

**Concepto.** Un instrumento de precisión de laboratorio, no una app de IA. Superficie de papel técnico cálido, tinta casi negra, un único color de señal (bermellón) para lo que está "vivo", rejillas finas de medición, números siempre alineados en columnas. Los datos son los protagonistas; la interfaz es el marco de calibración.

**Prohibido:** gradientes (menos aún morado→azul), glassmorphism, sombras difusas, esquinas muy redondeadas, emojis, fondos oscuros "neón". Separar con líneas de 1px, no con sombras.

**Fuente de verdad:** todo valor visual sale de los tokens de abajo. Ver reglas en `CLAUDE.md`.

---

## 1. Tokens CSS

```css
:root {
  /* — Superficies — */
  --paper:        #F3F0E8;  /* fondo de página */
  --paper-raised: #FBF9F4;  /* paneles/tarjetas */
  --paper-sunken: #E8E4D9;  /* pozos, pistas de slider */
  --grid-line:    #D9D4C5;  /* rejillas y bordes tenues */
  --rule:         #14130F;  /* reglas fuertes, bordes de instrumento */

  /* — Tinta — */
  --ink:          #14130F;  /* texto principal (contraste 16:1 sobre --paper) */
  --ink-2:        #4A473E;  /* texto secundario (8:1) */
  --ink-3:        #7A766A;  /* etiquetas, ejes (4.6:1; mínimo 12px) */

  /* — Señal — */
  --signal:       #E2380B;  /* bermellón: selección, centroide activo, reproducción */
  --signal-ink:   #FFFFFF;  /* texto sobre --signal */
  --signal-wash:  #FBE3DA;  /* fondo de elemento seleccionado */
  --ok:           #1F7A4D;  /* convergencia, mejora */
  --warn:         #B7791F;  /* advertencia */

  /* — Rampa secuencial de intensidad (píxel/densidad), 0 → 1 — */
  --seq-0: #F3F0E8; --seq-1: #E9C9A6; --seq-2: #D98B52;
  --seq-3: #B8451E; --seq-4: #5E1E0E; --seq-5: #14130F;

  /* — Categórica para clusters (daltónico-segura, validada; sin morado/azul eléctrico) — */
  --c0:#E2380B; --c1:#0F7B8A; --c2:#C99A06; --c3:#2E5A3C; --c4:#B04A87;
  --c5:#6B4F2A; --c6:#3D7FC1; --c7:#8A8F1F; --c8:#D9783B; --c9:#4B5563;
  /* k > 10: reutilizar la paleta variando el MARCADOR (ver §6), nunca inventar colores nuevos */

  /* — Tipografía — */
  --font-ui:   "IBM Plex Sans", system-ui, sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, "SF Mono", monospace;

  --fs-micro: 0.6875rem;  /* 11px  etiquetas de eje, ticks (mono, mayúsculas, +0.08em) */
  --fs-xs:    0.75rem;    /* 12px  captions */
  --fs-sm:    0.875rem;   /* 14px  controles */
  --fs-md:    1rem;       /* 16px  cuerpo */
  --fs-lg:    1.25rem;    /* 20px  títulos de panel */
  --fs-xl:    1.75rem;    /* 28px  título de sección */
  --fs-2xl:   2.75rem;    /* 44px  titular / métrica héroe (mono) */
  --lh-tight: 1.1; --lh-body: 1.5;
  --fw-regular: 400; --fw-medium: 500; --fw-semi: 600;

  /* — Espaciado (base 4px) — */
  --s-1: 4px;  --s-2: 8px;  --s-3: 12px; --s-4: 16px;
  --s-5: 24px; --s-6: 32px; --s-7: 48px; --s-8: 64px; --s-9: 96px;

  /* — Forma — */
  --radius: 2px;          /* único radio permitido; 0 en tablas y lienzos */
  --hairline: 1px;
  --border: var(--hairline) solid var(--grid-line);
  --border-strong: var(--hairline) solid var(--rule);

  /* — Movimiento — */
  --ease: cubic-bezier(.2, 0, 0, 1);
  --t-fast: 90ms;  --t-base: 160ms;  --t-slow: 320ms;

  /* — Layout — */
  --page-max: 1360px;
  --gutter: var(--s-5);
  --focus-ring: 2px solid var(--signal);  /* outline-offset: 2px */
}

@media (prefers-reduced-motion: reduce) {
  :root { --t-fast: 0ms; --t-base: 0ms; --t-slow: 0ms; }
}
```

## 2. Tipografía

- **IBM Plex Sans** para interfaz y prosa; **IBM Plex Mono** para *todo número que sea medida*: inercia, iteración, k, accuracy, coordenadas, etiquetas de eje.
- Todo elemento numérico: `font-family: var(--font-mono); font-variant-numeric: tabular-nums slashed-zero;` para que las columnas no "bailen" al animar.
- Etiquetas de instrumento (`--fs-micro`): mono, MAYÚSCULAS, `letter-spacing: .08em`, `color: var(--ink-3)`.
- Títulos: Plex Sans 600, `line-height: var(--lh-tight)`, `letter-spacing: -0.01em`. Máximo 3 tamaños por pantalla.
- Cada métrica se presenta como par **etiqueta (micro) arriba / valor (mono) abajo**, con unidad en `--ink-3`.

## 3. Grilla de página y espaciado

- Desktop (≥1024px): 12 columnas, `gap: var(--gutter)`, contenedor `--page-max`, margen lateral `--s-6`.
- Tablet (640–1023px): 6 columnas, margen `--s-5`. Móvil (<640px): 1 columna, margen `--s-4`.
- Ritmo vertical entre secciones: `--s-8`; dentro de panel: `--s-4`/`--s-5`.
- Panel = `--paper-raised`, `border: var(--border-strong)` arriba (regla de 1px tinta) y `var(--border)` en el resto; cabecera con número de figura en mono (`FIG. 01`).
- Estructura de página (orden): cabecera de instrumento → **Laboratorio K-Means** (controles, dispersión 2D, reproductor, centroides, lienzo) → **Benchmark supervisado** (sección visualmente separada por regla gruesa y rótulo "REFERENCIA SUPERVISADA — no usa en K-Means").

## 4. Grilla de centroides 28×28

- Cada centroide es un `<canvas>` (o SVG `<image>`) de 28×28 px lógicos, escalado entero **sin suavizado** (`image-rendering: pixelated`), tamaño visual 84px desktop (×3) / 56px móvil (×2).
- Rampa de color: `--seq-0 → --seq-5` (papel → tinta), nunca escala de grises plana ni arcoíris.
- Rejilla: `grid-template-columns: repeat(auto-fill, minmax(96px, 1fr)); gap: var(--s-3)`.
- Celda: marco `--border`, bajo la imagen una barra de 3px del color `--c{i}` del cluster y debajo, en mono micro: `C07 · n=1 204 · 2.1%` (tabular).
- Estados: hover → borde `--rule`; seleccionada → borde 2px `--signal` + fondo `--signal-wash`, y resalta los puntos del cluster en el mapa 2D (resto al 15% de opacidad). Foco por teclado: `--focus-ring`; navegación con flechas.
- Durante la reproducción, los centroides que cambian pestañean un borde `--signal` de 1 frame; los estables quedan quietos.
- Si k > 24: contenedor con scroll vertical interno de altura fija y cabecera pegajosa; nunca crecer la página indefinidamente.

## 5. Mapa de dispersión 2D (proyección PCA/UMAP de las muestras)

- Lienzo cuadrado (aspect 1:1, máx. 640px) con **marco de instrumento**: borde `--rule`, rejilla de 10 divisiones en `--grid-line`, ticks mono micro en los bordes, ejes rotulados `PC1`/`PC2`.
- Puntos: radio 2.5px, opacidad .65, fill `--c{i}`; para k > 10 cambia el **marcador** por ciclo (círculo, cuadrado, rombo, triángulo, cruz) manteniendo el color de la paleta.
- Centroides: marcador grande (radio 9px) en cruz/diana, relleno `--paper`, trazo `--ink` 2px, con halo de 2px `--paper`; el seleccionado en `--signal`.
- Estela de movimiento: línea de 1px `--ink-3` que une la posición previa y actual de cada centroide durante la reproducción (máx. 5 pasos de cola, opacidad decreciente).
- Interacción: hover sobre un punto → tooltip mono (`idx`, cluster, distancia al centroide); *brush* rectangular para seleccionar región y mostrar su mezcla de clusters; doble clic restablece.
- Renderizado en `<canvas>` (>5 000 puntos); ejes y leyenda en SVG/HTML superpuesto. Submuestreo máx. 6 000 puntos.
- Leyenda: lista horizontal de chips (cuadrito de color + marcador + `C07`), clic para aislar/ocultar un cluster.

## 6. Reproductor de iteraciones

- Barra horizontal tipo cinta de laboratorio, `--paper-raised`, borde `--border-strong`, altura 64px (móvil: dos filas).
- Controles (botones cuadrados 44×44, radio `--radius`): `⏮ paso atrás`, `▶/⏸ reproducir` (primario: fondo `--ink`, texto `--paper`; en reproducción `--signal`), `⏭ paso adelante`, `↺ reiniciar`. Atajos: `Espacio`, `←`/`→`, `Home`.
- Línea de tiempo: slider de iteraciones con pista `--paper-sunken`, relleno `--ink`, marcas por iteración y el pulgar cuadrado de 14px `--signal`; `role="slider"` con `aria-valuetext="iteración 7 de 23"`.
- Velocidad: segmentado `0.5× 1× 2× 4×` (el activo en `--ink`/`--paper`).
- Lectura (mono, tabular, a la derecha): `ITER 07/23` · `INERCIA 1.284e6` · `Δ −0.8%` · `CAMBIOS 412`. El Δ en `--ok` si baja. Al converger aparece el sello `CONVERGIDO` (mono micro, borde `--ok`).
- Mini-gráfica de inercia (sparkline 120×32, trazo `--ink`, punto actual `--signal`) sincronizada con el slider.
- `prefers-reduced-motion`: sin autoplay animado; el avance es por pasos discretos.

## 7. Lienzo interactivo de dibujo

- Lienzo cuadrado 280×280 (móvil: ancho completo, máx. 320), fondo `--paper-raised`, borde `--rule` 1px, rejilla guía 28×28 en `--grid-line` al 40% (activable), esquinas con marcas de registro en L.
- Trazo: pincel redondo, grosor 20px lógico (equivale a ~2px en 28×28), color `--ink`; mientras se dibuja, `cursor: crosshair`. Soporte `pointer events` (ratón, táctil, lápiz) con `touch-action: none`.
- Botones: `Borrar` (secundario), `Asignar cluster` (primario). Atajo `Supr` borra.
- Preprocesado visible: al lado, una vista previa 28×28 pixelada (×4) de lo que realmente recibe el modelo (centrado por centro de masa, invertido a tinta sobre papel como EMNIST) con etiqueta `ENTRADA 28×28`.
- Resultado: cluster asignado con chip `--c{i}`, distancia euclídea (mono) a los 3 centroides más cercanos como barras horizontales, y el punto proyectado aparece en el mapa 2D como marcador `--signal` con anillo pulsante (una vez, 600ms).
- Estado vacío: texto `Dibuja un carácter` en `--ink-3`; `Asignar` deshabilitado hasta que haya trazo.

## 8. Controles y estados (comunes)

- Botón primario: `--ink` / `--paper`; hover `--signal`/`--signal-ink`; active `translateY(1px)`; disabled 40% opacidad + `cursor: not-allowed`.
- Botón secundario: transparente, borde `--rule`; hover fondo `--paper-sunken`.
- Slider de k y selectores: misma pista/pulgar que el reproductor; valor en mono a la derecha.
- Foco visible siempre: `outline: var(--focus-ring); outline-offset: 2px`. Targets táctiles ≥ 44px.
- Transiciones: solo `color, background, border-color, opacity, transform` con `--t-fast`/`--t-base` y `--ease`.
- Carga/vacío: esqueleto con rejilla de líneas `--grid-line` (nunca spinners genéricos).

## 9. Accesibilidad y responsive

- Contraste mínimo 4.5:1 para texto; los clusters nunca se distinguen solo por color (marcador + etiqueta).
- Landmarks: `header`, `main`, `section[aria-labelledby]`, `footer`. Visualizaciones con `role="img"` + `aria-label` descriptivo y una tabla/lista alternativa oculta visualmente.
- 390px: una columna; el mapa 2D ocupa el ancho completo, centroides en 3 columnas, reproductor en dos filas, sin scroll horizontal.
- Sección de benchmark: tabla densa (`--border`, números mono alineados a la derecha, mejor valor en negrita con subrayado `--signal`), siempre rotulada como **supervisada** y separada del laboratorio.

## 10. Diagnóstico no supervisado (FIG. 04)

- Tres gráficas (codo, Silhouette, Davies-Bouldin) con **marco de 272px de alto**, dibujadas al ancho real de su columna. Selector de vista en la cabecera: **3 columnas** (≥1200px; 2+1 entre 768–1199px) o **1 por fila ampliada** (marco de 380px, rótulos `--fs-sm`, trazos más gruesos) para proyectar. Por debajo de 768px siempre 1 por fila y sin selector.
- Curvas precalculadas: líneas de 1.5px diferenciadas por color y marcador (pca en trazos, L1 en trazo-punto). El **punteado redondo queda reservado a lo en vivo**.
- Corridas **en vivo**: se unen a la serie de su variante, con **su mismo color y marcador**; todo tramo que toque un punto en vivo es **punteado redondo** (2.5px). Nada de rótulos fijos dentro de las gráficas.
- **Anillo `--signal`** solo en la corrida activa (en vivo o precalculada).
- **Crosshair sincronizado**: línea `--rule` de 1px en el K más cercano en las tres gráficas, anillos finos en sus puntos y un tooltip `--paper-raised` con borde `--rule`: tabla serie × (codo, Silhouette, D-B), columna de la gráfica señalada en `--paper-sunken`, y bajo cada corrida en vivo `EN VIVO · N=…`. Teclado: gráfica enfocable, `←` `→` `Home` `End` `Esc`.
- El eje K se amplía para incluir las corridas en vivo; por encima de K=100 pasa a escala logarítmica, rotulada en el eje.
- Codo con ajuste en N < n_train: inercia media por muestra × n_train, valor precedido de `≈`; el tooltip indica la N y la inercia medida.
