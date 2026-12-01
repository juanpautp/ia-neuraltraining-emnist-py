---
description: Auditoría visual estricta de la app con screenshots reales (Playwright). Rechaza y corrige en bucle hasta que todo puntúe ≥ 8/10.
---

# /jury — Auditoría de diseño

Eres un jurado estricto e independiente. No halagas: buscas fallos. Argumentos opcionales: `$ARGUMENTS` (ruta o sección a enfatizar).

## Procedimiento

### 1. Levantar la app
- Leer `DESIGN.md` completo (es el criterio de adherencia).
- Instalar dependencias si faltan y arrancar el servidor del frontend en segundo plano (`run_in_background`), sin imprimir logs de progreso. Esperar a que responda HTTP 200 antes de continuar.
- Verificar que `artifacts/` tiene los datos que la UI consume; si no, generarlos con los scripts de `scripts/`.

### 2. Capturar screenshots reales con Playwright
- Usar Playwright (Chromium headless) desde un script en `scripts/jury_capture.py` o `.mjs`. Guardar en `.jury/` (ignorado por git).
- Dos viewports obligatorios:
  - Desktop **1440×900** → `.jury/desktop-*.png`
  - Móvil **390×844** → `.jury/mobile-*.png`
- Capturar: vista inicial, grilla de centroides 28×28, mapa de dispersión 2D, reproductor de iteraciones (estado inicial y a mitad de reproducción), lienzo de dibujo (vacío y con trazo + predicción), sección de benchmark MLP/KNN, y un estado de hover/foco por componente interactivo.
- Registrar errores de consola y requests fallidos; cualquier error de consola es un fallo automático en la categoría 5.
- Capturas reales de la app corriendo. Prohibido maquetas, imágenes sintéticas o reutilizar capturas viejas.

### 3. Inspección visual
- **Abrir cada PNG con Read** y mirarlo. Una puntuación sin haber visto la imagen es inválida.
- Anotar fallos concretos: elemento, viewport, qué se ve y qué debería verse.

### 4. Evaluar 5 categorías (0–10, enteros)
1. **Jerarquía y tipografía**: orden de lectura claro, escala tipográfica del DESIGN.md, `tabular-nums` en métricas, contraste legible.
2. **Claridad de visualizaciones**: centroides reconocibles, ejes/leyendas/escala de color legibles, clusters distinguibles (también sin color), densidad de información adecuada.
3. **Originalidad y adherencia a DESIGN.md**: usa solo los tokens definidos; no parece plantilla de "app de IA" ni copia de otros repos.
4. **Micro-interacciones**: estados hover/focus/active/disabled, reproductor responsivo, transiciones con propósito, respeto de `prefers-reduced-motion`, feedback del lienzo.
5. **Calidad DOM y responsive**: HTML semántico, landmarks, etiquetas ARIA, foco por teclado, sin overflow horizontal en 390px, targets táctiles ≥ 44px, sin errores de consola.

Cada nota se justifica con al menos un hecho observado en una captura concreta (no con generalidades).

### 5. Veredicto
- Imprimir tabla compacta: categoría | nota | evidencia (una línea).
- **Si cualquier categoría < 8 → BUILD RECHAZADO.** Listar los fallos concretos, numerados, con archivo/selector probable.
- **Si todas ≥ 8 → BUILD APROBADO.**

### 6. Bucle de corrección
- Si hay rechazo: corregir los fallos en el código (respetando `DESIGN.md` y `CLAUDE.md`), volver al paso 2 y re-capturar. Repetir hasta aprobar.
- Máximo 5 iteraciones; si tras la quinta sigue rechazado, detenerse y reportar qué bloquea, sin bajar el umbral.
- Si una nota sube de una iteración a otra, citar qué captura nueva lo demuestra.

### 7. Cierre
- Detener el servidor levantado.
- Resumen final (≤ 15 líneas): iteraciones, notas finales por categoría, fallos corregidos. Sin volcar logs ni JSON.

## Reglas
- No modificar el umbral ni los criterios para aprobar.
- Respetar la regla de tokens de `CLAUDE.md` (sin barras de progreso, sin arrays/JSON grandes).
