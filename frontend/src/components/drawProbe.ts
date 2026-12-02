/**
 * FIG. 03 — "Dibuja y Agrupa".
 * Preprocesado con el protocolo de EMNIST: caja del trazo → lado mayor a 24 px
 * (margen de 2 px), centrada en 28×28, tinta = 1 sobre papel = 0, escala [0, 1].
 * La asignación es K-Means puro en JS: argmin_j ‖x − c_j‖ sobre los K centroides finales.
 */
import { fitCanvas, h, panelHead } from "../lib/dom";
import { glyph, glyphCanvas, paintGlyph } from "../lib/glyph";
import { clusterName, clusterStyle, markerSVG, token } from "../lib/palette";
import { fixed } from "../lib/format";
import { project } from "../lib/project";
import { METRICS, distance } from "../lib/metrics";
import type { Metric } from "../data/types";
import { set, state, subscribe, type Probe } from "../lib/store";

const SIZE = 280;
const BRUSH = 22;
const FIT = 24;

/** Rasteriza el canvas de tinta a 28×28 por promedio de área (determinista). */
function preprocess(ink: HTMLCanvasElement): Float32Array | null {
  const ctx = ink.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;
  const { data } = ctx.getImageData(0, 0, SIZE, SIZE);
  let x0 = SIZE;
  let y0 = SIZE;
  let x1 = -1;
  let y1 = -1;
  for (let y = 0; y < SIZE; y++)
    for (let x = 0; x < SIZE; x++)
      if (data[(y * SIZE + x) * 4 + 3] > 8) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1;
  const hh = y1 - y0 + 1;
  const s = FIT / Math.max(w, hh);
  const ox = 14 - (w * s) / 2;
  const oy = 14 - (hh * s) / 2;
  const acc = new Float32Array(784);
  const area = s * s;
  for (let y = y0; y <= y1; y++) {
    const ty0 = oy + (y - y0) * s;
    for (let x = x0; x <= x1; x++) {
      const a = data[(y * SIZE + x) * 4 + 3] / 255;
      if (!a) continue;
      // reparte el píxel fuente entre las celdas destino que cubre
      const tx0 = ox + (x - x0) * s;
      const cx0 = Math.floor(tx0);
      const cy0 = Math.floor(ty0);
      const cx1 = Math.floor(tx0 + s - 1e-9);
      const cy1 = Math.floor(ty0 + s - 1e-9);
      for (let cy = cy0; cy <= cy1; cy++) {
        const fy = Math.min(ty0 + s, cy + 1) - Math.max(ty0, cy);
        for (let cx = cx0; cx <= cx1; cx++) {
          const fx = Math.min(tx0 + s, cx + 1) - Math.max(tx0, cx);
          if (cx >= 0 && cx < 28 && cy >= 0 && cy < 28) acc[cy * 28 + cx] += (a * fx * fy) / area;
        }
      }
    }
  }
  // suavizado 3×3 (EMNIST aplica desenfoque gaussiano) y normalización a máx. 1
  const out = new Float32Array(784);
  const k = [1, 2, 1];
  let max = 0;
  for (let y = 0; y < 28; y++)
    for (let x = 0; x < 28; x++) {
      let v = 0;
      let wsum = 0;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const yy = y + dy;
          const xx = x + dx;
          if (yy < 0 || yy > 27 || xx < 0 || xx > 27) continue;
          const wgt = k[dy + 1] * k[dx + 1];
          v += acc[yy * 28 + xx] * wgt;
          wsum += wgt;
        }
      out[y * 28 + x] = v / wsum;
      if (out[y * 28 + x] > max) max = out[y * 28 + x];
    }
  if (max <= 0) return null;
  for (let i = 0; i < 784; i++) out[i] = Math.min(1, (out[i] / max) * 1.15);
  return out;
}

function distances(metric: Metric, x: Float32Array, C: Float32Array, k: number, d: Float64Array): void {
  let xx = 0;
  for (let p = 0; p < 784; p++) xx += x[p] * x[p];
  const xNorm = Math.sqrt(xx);
  for (let j = 0; j < k; j++) d[j] = distance(metric, x, C, j, xNorm);
}

/** Asignación K-Means; el tiempo se promedia sobre REPS pasadas (resolución del reloj ≈ 0.1 ms). */
const REPS = 25;
function assign(metric: Metric, x: Float32Array, C: Float32Array, k: number): { top: { cluster: number; dist: number }[]; ms: number } {
  const d = new Float64Array(k);
  const t0 = performance.now();
  for (let r = 0; r < REPS; r++) distances(metric, x, C, k, d);
  const idx = Array.from({ length: k }, (_, j) => j).sort((a, b) => d[a] - d[b]);
  const ms = (performance.now() - t0) / REPS;
  return { top: idx.slice(0, 3).map((j) => ({ cluster: j, dist: d[j] })), ms };
}

export function mountDrawProbe(slot: HTMLElement): void {
  const view = h("canvas", { class: "draw__canvas", tabindex: 0, "aria-label": "Lienzo de dibujo de 280 por 280. Dibuja un carácter con el puntero; Supr borra." });
  const ink = document.createElement("canvas");
  ink.width = SIZE;
  ink.height = SIZE;
  const empty = h("p", { class: "draw__empty", text: "Dibuja un carácter" });
  const gridToggle = h("input", { type: "checkbox", id: "draw-grid", checked: true });
  const clearBtn = h("button", { type: "button", class: "btn btn--secondary", text: "Borrar" });
  const assignBtn = h("button", { type: "button", class: "btn btn--primary", text: "Asignar cluster", disabled: true });
  const preview = glyphCanvas("glyph glyph--preview");
  preview.setAttribute("role", "img");
  preview.setAttribute("aria-label", "Entrada 28 por 28 que recibe el modelo");
  const timing = h("span", { class: "num draw__timing", text: "— ms" });
  const result = h("div", { class: "draw__result", "aria-live": "polite" });
  const examples = h("ol", { class: "draw__examples" });
  const examplesCap = h("p", { class: "label", text: "Ejemplos reales del clúster asignado" });
  const runTag = h("span", { class: "readout num", text: "—" });
  const formulaNote = h("p", { class: "draw__formula num" });

  const panel = h(
    "section",
    { class: "panel panel--probe", "data-component": "draw-probe", "aria-labelledby": "fig3-title" },
    panelHead("FIG. 03", "Dibuja y agrupa", "fig3-title", runTag),
    h(
      "div",
      { class: "draw" },
      h(
        "div",
        { class: "draw__pad" },
        h("div", { class: "draw__frame" }, view, empty, h("span", { class: "reg reg--tl" }), h("span", { class: "reg reg--tr" }), h("span", { class: "reg reg--bl" }), h("span", { class: "reg reg--br" })),
        h(
          "div",
          { class: "draw__actions" },
          clearBtn,
          assignBtn,
          h("label", { class: "check", for: "draw-grid" }, gridToggle, h("span", { text: "Rejilla 28×28" })),
        ),
      ),
      h(
        "div",
        { class: "draw__input" },
        h("p", { class: "label", text: "Entrada 28×28" }),
        preview,
        h("p", { class: "panel__note", text: "Caja del trazo escalada a 24 px y centrada (protocolo EMNIST), tinta = 1, papel = 0." }),
        h("div", { class: "metric" }, h("span", { class: "label", text: "Cálculo JS" }), timing),
      ),
      h("div", { class: "draw__out" }, formulaNote, result, examplesCap, examples),
    ),
    h("p", { class: "panel__note draw__note" }),
  );
  const note = panel.querySelector<HTMLElement>(".draw__note");
  slot.append(panel);

  /* ------------------------------------------------------------ dibujo */
  let drawing = false;
  let last: { x: number; y: number } | null = null;
  let hasInk = false;
  let pending = 0;

  const repaint = () => {
    const ctx = fitCanvas(view, SIZE, SIZE);
    ctx.clearRect(0, 0, SIZE, SIZE);
    ctx.fillStyle = token("paper-raised");
    ctx.fillRect(0, 0, SIZE, SIZE);
    if (gridToggle.checked) {
      ctx.globalAlpha = 0.4;
      ctx.strokeStyle = token("grid-line");
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 1; i < 28; i++) {
        const p = Math.round((i * SIZE) / 28) + 0.5;
        ctx.moveTo(p, 0);
        ctx.lineTo(p, SIZE);
        ctx.moveTo(0, p);
        ctx.lineTo(SIZE, p);
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
      // caja útil de 24 px (margen EMNIST de 2 px)
      ctx.strokeStyle = token("ink-3");
      ctx.setLineDash([3, 4]);
      const m = (2 * SIZE) / 28;
      ctx.strokeRect(m + 0.5, m + 0.5, SIZE - 2 * m - 1, SIZE - 2 * m - 1);
      ctx.setLineDash([]);
    }
    // la tinta se pinta con el color --ink desde la máscara alfa
    ctx.save();
    ctx.drawImage(ink, 0, 0, SIZE, SIZE);
    ctx.restore();
  };

  const strokeTo = (p: { x: number; y: number }) => {
    const ctx = ink.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    ctx.strokeStyle = token("ink");
    ctx.fillStyle = token("ink");
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = BRUSH;
    ctx.beginPath();
    if (last) {
      ctx.moveTo(last.x, last.y);
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
    } else {
      ctx.arc(p.x, p.y, BRUSH / 2, 0, Math.PI * 2);
      ctx.fill();
    }
    last = p;
    hasInk = true;
  };

  const pos = (e: PointerEvent) => {
    const r = view.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * SIZE, y: ((e.clientY - r.top) / r.height) * SIZE };
  };

  const compute = (pulse: boolean) => {
    pending = 0;
    const run = state.run;
    const sc = state.scatter;
    const x = preprocess(ink);
    if (!x || !run || !sc) {
      set({ probe: null });
      return;
    }
    const { top, ms } = assign(run.metric, x, run.finalCentroids, run.meta.k);
    const probe: Probe = {
      input: x,
      xy: project(sc.meta, x),
      cluster: top[0].cluster,
      top,
      ms,
      pulseAt: pulse ? performance.now() : (state.probe?.pulseAt ?? -1e9),
    };
    set({ probe });
  };
  const schedule = () => {
    if (!pending) pending = requestAnimationFrame(() => compute(false));
  };

  view.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    try {
      view.setPointerCapture(e.pointerId);
    } catch {
      /* puntero sintético sin captura */
    }
    drawing = true;
    last = null;
    strokeTo(pos(e));
    repaint();
    schedule();
  });
  view.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    const coalesced = e.getCoalescedEvents?.() ?? [];
    for (const ev of coalesced.length ? coalesced : [e]) strokeTo(pos(ev));
    repaint();
    schedule();
  });
  const end = () => {
    if (!drawing) return;
    drawing = false;
    last = null;
    if (pending) cancelAnimationFrame(pending);
    compute(true);
  };
  view.addEventListener("pointerup", end);
  view.addEventListener("pointercancel", end);

  const clear = () => {
    ink.getContext("2d")?.clearRect(0, 0, SIZE, SIZE);
    hasInk = false;
    repaint();
    set({ probe: null });
  };
  clearBtn.addEventListener("click", clear);
  gridToggle.addEventListener("change", repaint);
  assignBtn.addEventListener("click", () => {
    if (state.probe) {
      set({ selected: state.probe.cluster, probe: { ...state.probe, pulseAt: performance.now() } });
    }
  });
  document.addEventListener("keydown", (e) => {
    if ((e.key === "Delete" || e.key === "Backspace") && (e.target === view || e.target === document.body)) {
      e.preventDefault();
      clear();
    }
  });

  /* ------------------------------------------------------------ resultado */
  const renderResult = () => {
    const run = state.run;
    const probe = state.probe;
    empty.hidden = hasInk;
    assignBtn.disabled = !probe;
    panel.classList.toggle("has-probe", !!probe);
    if (run) {
      const info = METRICS[run.metric];
      runTag.textContent = `${run.meta.space} · ${info.short} · K=${run.meta.k}${state.live ? " · EN VIVO" : ""}`;
      formulaNote.replaceChildren(h("span", { text: `${info.algorithm} · ` }), h("span", { class: "draw__formula-expr", text: info.distance }));
      if (note)
        note.textContent =
          run.metric === "euclidean"
            ? "Distancia euclídea en 784D contra los centroides finales (uint8 / 255). En pca_50d el centroide se reconstruye a píxeles: el argmin coincide con el de 50D, salvo el recorte y la cuantización a 8 bits."
            : run.metric === "cosine"
              ? "1 − cos entre la entrada y cada centroide de Spherical K-Means. El coseno ignora la escala: un trazo grueso o fino con la misma forma da la misma distancia."
              : "Distancia L1 (suma de diferencias absolutas por píxel) contra las medianas de K-Medians. La mediana descarta píxeles poco frecuentes: los centroides son más nítidos y la L1 penaliza cada píxel de tinta fuera de lugar.";
    }
    if (!probe || !run) {
      paintGlyph(preview, new Float32Array(784));
      timing.textContent = "— ms";
      result.replaceChildren(
        h("p", { class: "label", text: "Clúster asignado" }),
        h("p", { class: "draw__placeholder", text: "Sin trazo. El resultado aparece mientras dibujas." }),
      );
      examples.replaceChildren(...Array.from({ length: 6 }, () => h("li", { class: "draw__ex is-empty" })));
      return;
    }
    paintGlyph(preview, probe.input);
    timing.textContent = probe.ms < 0.001 ? "< 0.001 ms" : `${fixed(probe.ms, 3)} ms`;
    const win = probe.cluster;
    const info = run.meta.clusters[win];
    const st = clusterStyle(win);
    const maxD = Math.max(probe.top[2].dist, info.dist_p90) * 1.05;
    result.replaceChildren(
      h("p", { class: "label", text: "Clúster asignado" }),
      h(
        "div",
        { class: "winner" },
        h("span", { class: "winner__chip", style: `border-color:${st.colorVar}`, html: markerSVG(win, 16) }),
        h("span", { class: "winner__id num", text: clusterName(win) }),
        h("span", { class: "winner__meta num", text: `d = ${fixed(probe.top[0].dist, run.metric === "cosine" ? 4 : 3)} · típico μ ${fixed(info.dist_mean, run.metric === "cosine" ? 3 : 2)} / p90 ${fixed(info.dist_p90, run.metric === "cosine" ? 3 : 2)}` }),
      ),
      h(
        "ol",
        { class: "bars", "aria-label": "Tres centroides más cercanos" },
        ...probe.top.map((t, r) =>
          h(
            "li",
            { class: `bars__row${r === 0 ? " is-win" : ""}` },
            h("span", { class: "bars__id num", html: `${markerSVG(t.cluster, 10)}${clusterName(t.cluster)}` }),
            h("span", { class: "bars__track" }, h("span", { class: "bars__fill", style: `width:${((100 * t.dist) / maxD).toFixed(1)}%` })),
            h("span", { class: "bars__v num", text: fixed(t.dist, run.metric === "cosine" ? 4 : 3) }),
          ),
        ),
      ),
    );
    examples.replaceChildren(
      ...Array.from({ length: 6 }, (_, n) => {
        const g = glyph(run.neighbors, (win * 6 + n) * 784, "glyph glyph--cell");
        g.setAttribute("role", "img");
        g.setAttribute("aria-label", `Ejemplo real ${n + 1} de ${clusterName(win)}`);
        return h("li", { class: "draw__ex" }, g);
      }),
    );
    examplesCap.textContent = `6 ejemplos reales más cercanos a ${clusterName(win)}`;
  };

  subscribe((s, changed) => {
    if (changed.has("probe")) renderResult();
    if (changed.has("run")) {
      if (hasInk && s.run) compute(false);
      else renderResult();
    }
  });
  repaint();
  renderResult();
}
