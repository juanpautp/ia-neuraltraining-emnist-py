/**
 * FIG. 04 — Diagnóstico no supervisado: codo (inercia 784D), Silhouette y Davies-Bouldin.
 * Las corridas EN VIVO de la sesión se unen a la serie de su variante con tramos punteados del mismo color y
 * amplían el eje K (escala logarítmica cuando pasa de LOG_ABOVE). Un crosshair sincronizado en las tres
 * gráficas muestra los valores exactos de cada serie en el K más cercano (DESIGN.md §10).
 */
import type { Manifest, Metric, RunMetrics, Space } from "../data/types";
import { runMetric } from "../data/loader";
import { h, panelHead } from "../lib/dom";
import { fixed, int } from "../lib/format";
import { onSession, sessionRuns } from "../lib/session";
import { state, subscribe } from "../lib/store";
import { segmented, syncSegmented } from "./header";

type View = "cols" | "wide";
/** Geometría por vista, en px: `plot` es el alto del marco; el ancho es el real de la columna. */
const GEOMETRY = {
  cols: { plot: 272, l: 46, r: 14, t: 14, b: 34, charW: 7, r0: 4, ring: 10 },
  wide: { plot: 380, l: 62, r: 20, t: 18, b: 44, charW: 8.6, r0: 5.5, ring: 14 },
} as const;
const LOG_ABOVE = 100;
const INSET = 12;
/** Máximo de corridas en vivo de una misma serie y K listadas en el tooltip. */
const TIP_RUNS = 3;

type Metrics = Pick<RunMetrics, "inertia_784d" | "silhouette" | "davies_bouldin">;

interface LivePoint extends Metrics {
  id: string;
  k: number;
  space: Space;
  metric: Metric;
  n_fit: number;
  silhouette_sample_size: number;
  /** Es la corrida que muestran los demás paneles. */
  active: boolean;
}

interface Datum {
  k: number;
  m: Metrics;
  /** null = corrida precalculada. */
  live: LivePoint | null;
}

interface ChartDef {
  id: string;
  title: string;
  short: string;
  hint: string;
  value: (m: Metrics) => number;
  fmt: (v: number) => string;
  exact: (v: number) => string;
  scaleLabel: string;
  divisor: number;
  /** Métrica que crece con N (suma sobre las muestras): en vivo se reescala a n_train. */
  extensive?: boolean;
}

const DEFS: ChartDef[] = [
  {
    id: "d-elbow", title: "Método del codo", short: "Codo ×10⁶", hint: "Inercia 784D ×10⁶ · menor es mejor",
    value: (m) => m.inertia_784d, fmt: (v) => fixed(v, 2), exact: (v) => fixed(v, 4), scaleLabel: "×10⁶", divisor: 1e6, extensive: true,
  },
  {
    id: "d-sil", title: "Silhouette", short: "Silh.", hint: "Mayor es mejor · [−1, 1]",
    value: (m) => m.silhouette, fmt: (v) => fixed(v, 3), exact: (v) => fixed(v, 4), scaleLabel: "", divisor: 1,
  },
  {
    id: "d-db", title: "Davies-Bouldin", short: "D-B", hint: "Menor es mejor",
    value: (m) => m.davies_bouldin, fmt: (v) => fixed(v, 2), exact: (v) => fixed(v, 3), scaleLabel: "", divisor: 1,
  },
];

type Mark = "circle" | "square" | "diamond" | "triangle";
interface Series {
  space: Space;
  metric: Metric;
  label: string;
  cls: string;
  mark: Mark;
}
const SERIES: Series[] = [
  { space: "raw_784d", metric: "euclidean", label: "raw · L2", cls: "s-raw", mark: "circle" },
  { space: "pca_50d", metric: "euclidean", label: "pca · L2", cls: "s-pca", mark: "square" },
  { space: "raw_784d", metric: "cosine", label: "raw · coseno", cls: "s-cos", mark: "diamond" },
  { space: "raw_784d", metric: "manhattan", label: "raw · L1", cls: "s-l1", mark: "triangle" },
];

interface SeriesData {
  s: Series;
  base: Datum[];
  live: Datum[];
  /** Puntos por los que pasa la curva: precalculados y, en los K nuevos, la corrida en vivo (la activa o la última). */
  path: Datum[];
}

function mark(m: Mark, x: number, y: number, r: number, cls: string): string {
  if (m === "circle") return `<circle cx="${x}" cy="${y}" r="${r}" class="${cls}"/>`;
  if (m === "square") return `<rect x="${x - r * 0.9}" y="${y - r * 0.9}" width="${r * 1.8}" height="${r * 1.8}" class="${cls}"/>`;
  if (m === "diamond") return `<path d="M${x} ${y - r * 1.25}L${x + r * 1.25} ${y}L${x} ${y + r * 1.25}L${x - r * 1.25} ${y}Z" class="${cls}"/>`;
  return `<path d="M${x} ${y - r * 1.3}L${x + r * 1.2} ${y + r * 0.8}L${x - r * 1.2} ${y + r * 0.8}Z" class="${cls}"/>`;
}

const swatch = (s: Series): string =>
  `<svg width="28" height="14" aria-hidden="true"><line x1="0" x2="28" y1="7" y2="7" class="line ${s.cls}"/>${mark(s.mark, 14, 7, 4, `pt ${s.cls}`)}</svg>`;

function niceTicks(lo: number, hi: number, n: number): number[] {
  const span = hi - lo || 1;
  const raw = span / n;
  const p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? raw;
  const a = Math.floor(lo / step) * step;
  const out: number[] = [];
  // el último tick siempre cubre el máximo: ningún punto queda fuera del marco
  for (let v = a; out.length === 0 || out[out.length - 1] < hi - 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

/** Corridas K-Means en vivo de la sesión, más la activa si la sesión ya se limpió. La activa va al final (encima). */
function livePoints(): LivePoint[] {
  const meta = state.live ? state.run?.meta : undefined;
  const points: LivePoint[] = [];
  for (const e of sessionRuns()) if (e.family === "kmeans") points.push({ ...e, active: e.id === meta?.id });
  if (meta && state.run && !points.some((p) => p.active)) {
    const mm = meta.metrics;
    points.push({
      id: meta.id, k: meta.k, space: meta.space, metric: state.run.metric, n_fit: meta.live?.n_fit ?? mm.n_fit ?? 0,
      inertia_784d: mm.inertia_784d, silhouette: mm.silhouette, silhouette_sample_size: mm.silhouette_sample_size,
      davies_bouldin: mm.davies_bouldin, active: true,
    });
  }
  return points.sort((a, b) => Number(a.active) - Number(b.active));
}

function seriesData(manifest: Manifest, live: LivePoint[]): SeriesData[] {
  return SERIES.map((s) => {
    const base: Datum[] = manifest.config.ks
      .map((k) => manifest.runs.find((r) => r.space === s.space && r.k === k && runMetric(r) === s.metric))
      .filter((r): r is NonNullable<typeof r> => !!r)
      .map((r) => ({ k: r.k, m: r.metrics, live: null }));
    const mine: Datum[] = live.filter((p) => p.space === s.space && p.metric === s.metric).map((p) => ({ k: p.k, m: p, live: p }));
    const byK = new Map<number, Datum>(base.map((d) => [d.k, d]));
    for (const d of mine) if (!base.some((b) => b.k === d.k)) byK.set(d.k, d);
    return { s, base, live: mine, path: [...byK.values()].sort((a, b) => a.k - b.k) };
  }).filter((d) => d.base.length || d.live.length);
}

const isRescaled = (def: ChartDef, d: Datum, nTrain: number): boolean => !!def.extensive && !!d.live && d.live.n_fit > 0 && d.live.n_fit < nTrain;

/** Valor que se grafica (ya dividido por la escala del eje). */
const plotted = (def: ChartDef, d: Datum, nTrain: number): number =>
  (def.value(d.m) * (isRescaled(def, d, nTrain) ? nTrain / (d.live as LivePoint).n_fit : 1)) / def.divisor;

/** El punto que lleva el anillo: la corrida en vivo activa o, sin ella, la precalculada seleccionada. */
function isActive(s: Series, d: Datum): boolean {
  if (state.live) return !!d.live?.active;
  return !d.live && d.k === state.k && s.space === state.space && s.metric === state.metric;
}

/** Ticks de K: todos llevan marca; las etiquetas se ponen por prioridad sin pisarse. */
function kLabels(kks: number[], priority: number[], sx: (k: number) => number, charW: number): Set<number> {
  const taken: [number, number][] = [];
  const out = new Set<number>();
  for (const kk of [...priority, ...kks]) {
    if (out.has(kk) || !kks.includes(kk)) continue;
    const half = (String(kk).length * charW + 4) / 2;
    const x = sx(kk);
    if (taken.some(([a, b]) => x + half > a && x - half < b)) continue;
    taken.push([x - half, x + half]);
    out.add(kk);
  }
  return out;
}

interface Geo {
  sx: (k: number) => number;
  top: number;
  bottom: number;
  /** Posiciones de todos los puntos de cada K (para los anillos del crosshair). */
  at: Map<number, [number, number][]>;
}

function plot(def: ChartDef, data: SeriesData[], allKs: number[], nTrain: number, W: number, view: View): { svg: string; geo: Geo } {
  const g0 = GEOMETRY[view];
  const H = g0.t + g0.plot + g0.b;
  const iw = W - g0.l - g0.r;
  const ih = g0.plot;
  const lo = allKs[0];
  const hi = allKs[allKs.length - 1];
  const log = hi > LOG_ABOVE;
  const tx = log ? Math.log : (v: number) => v;
  const sx = (kk: number) => g0.l + INSET + ((tx(kk) - tx(lo)) / (tx(hi) - tx(lo))) * (iw - INSET * 2);
  const vals = data.flatMap((sd) => [...sd.base, ...sd.live].map((d) => plotted(def, d, nTrain)));
  const ticks = niceTicks(Math.min(...vals), Math.max(...vals), view === "wide" ? 7 : 6);
  const y0 = ticks[0];
  const y1 = ticks[ticks.length - 1];
  const sy = (v: number) => g0.t + (1 - (v - y0) / (y1 - y0)) * ih;
  const xy = (d: Datum): [number, number] => [+sx(d.k).toFixed(1), +sy(plotted(def, d, nTrain)).toFixed(1)];

  let g = "";
  for (const t of ticks) {
    g += `<line x1="${g0.l}" x2="${W - g0.r}" y1="${sy(t)}" y2="${sy(t)}" class="ax__grid"/>`;
    g += `<text x="${g0.l - 6}" y="${sy(t) + 4}" text-anchor="end" class="ax__label">${def.fmt(t)}</text>`;
  }
  const liveKs = data.flatMap((sd) => sd.live.map((d) => d.k));
  const labelled = kLabels(allKs, [state.k, ...[...liveKs].reverse(), lo, hi], sx, g0.charW);
  for (const kk of allKs) {
    g += `<line x1="${sx(kk)}" x2="${sx(kk)}" y1="${g0.t + ih}" y2="${g0.t + ih + 4}" class="ax__tick"/>`;
    if (labelled.has(kk)) g += `<text x="${sx(kk)}" y="${g0.t + ih + 18}" text-anchor="middle" class="ax__label${kk === state.k ? " is-current" : ""}">${kk}</text>`;
  }
  if (state.k >= lo && state.k <= hi) g += `<line x1="${sx(state.k)}" x2="${sx(state.k)}" y1="${g0.t}" y2="${g0.t + ih}" class="ax__cursor"/>`;
  g += `<line y1="${g0.t}" y2="${g0.t + ih}" class="ax__hover" visibility="hidden"/>`;
  g += `<rect x="${g0.l + 0.5}" y="${g0.t + 0.5}" width="${iw - 1}" height="${ih - 1}" class="ax__frame"/>`;
  g += `<text x="${W - g0.r}" y="${H - 4}" text-anchor="end" class="ax__title">${log ? "K · ESCALA LOG" : "K"}</text>`;

  // curvas: sólidas entre precalculados; punteadas (mismo color) en todo tramo que toque una corrida en vivo
  for (const { s, path } of data) {
    let d = "";
    let dotted = false;
    const flush = () => {
      if (d) g += `<path d="${d}" class="line ${s.cls}${dotted ? " is-live" : ""}"/>`;
      d = "";
    };
    for (let i = 1; i < path.length; i++) {
      const isDotted = !!(path[i - 1].live || path[i].live);
      if (isDotted !== dotted) flush();
      dotted = isDotted;
      if (!d) d = `M${xy(path[i - 1]).join(" ")}`;
      d += `L${xy(path[i]).join(" ")}`;
    }
    flush();
  }

  const at = new Map<number, [number, number][]>();
  let rings = "";
  for (const { s, base, live } of data) {
    for (const d of [...base, ...live]) {
      const [x, y] = xy(d);
      at.set(d.k, [...(at.get(d.k) ?? []), [x, y]]);
      g += mark(s.mark, x, y, d.live ? g0.r0 + 0.75 : g0.r0, `pt ${s.cls}${d.live ? " is-live" : ""}`);
      if (isActive(s, d)) rings += `<circle cx="${x}" cy="${y}" r="${g0.ring}" class="ring-active"/>`;
    }
  }

  const svg =
    `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" class="chart chart--diag" role="group" tabindex="0" data-chart="${def.id}" ` +
    `aria-label="${def.title} por K. Flechas izquierda y derecha para recorrer los valores.">${g}${rings}<g class="hover-dots"></g></svg>`;
  return { svg, geo: { sx, top: g0.t, bottom: g0.t + ih, at } };
}

/** Tabla alternativa para lectores de pantalla. */
function table(def: ChartDef, data: SeriesData[], ks: number[], nTrain: number): string {
  const rows = data
    .map(({ s, base }) => `<tr><th scope="row">${s.label}</th>${ks.map((k) => `<td>${base.filter((d) => d.k === k).map((d) => def.fmt(plotted(def, d, nTrain))).join("") || "—"}</td>`).join("")}</tr>`)
    .join("");
  const liveRows = data
    .flatMap(({ s, live }) => live.map((d) => `<tr><th scope="row">K=${d.k} · ${s.label}</th><td>${def.fmt(plotted(def, d, nTrain))}${isRescaled(def, d, nTrain) ? ` (reescalada desde N=${d.live?.n_fit})` : ""}</td></tr>`))
    .join("");
  // un <table> ignora el ancho de .sr-only y desbordaría en móvil: se oculta el contenedor
  return (
    `<div class="sr-only"><table><caption>${def.title} por K</caption><thead><tr><th>Serie</th>${ks.map((k) => `<th>K=${k}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>` +
    (liveRows ? `<table><caption>${def.title}: corridas en vivo</caption><tbody>${liveRows}</tbody></table>` : "") +
    "</div>"
  );
}

function figure(def: ChartDef, data: SeriesData[], nTrain: number): { el: HTMLElement; body: HTMLElement } {
  const current = data.flatMap((sd) => [...sd.base, ...sd.live].filter((d) => isActive(sd.s, d)).map((d) => ({ s: sd.s, d })))[0];
  let now = "—";
  let sub = `K=${state.k}`;
  if (current) {
    const { s, d } = current;
    const rescaled = isRescaled(def, d, nTrain);
    now = `${rescaled ? "≈ " : ""}${def.fmt(plotted(def, d, nTrain))}`;
    if (!d.live) sub = `Precalculada · K=${d.k} · ${s.label}`;
    else if (rescaled) sub = `En vivo · medida ${fixed(def.value(d.m) / def.divisor, 2)} ${def.scaleLabel} en N=${int(d.live.n_fit)}`;
    else sub = `En vivo · K=${d.k} · ${s.label} · N=${int(d.live.n_fit)}`;
  }
  const body = h("div", { class: "diag__plot" });
  const el = h(
    "figure",
    { class: "diag" },
    h(
      "figcaption",
      { class: "diag__cap" },
      h("span", { class: "diag__title", id: `${def.id}-t`, text: def.title }),
      h("span", { class: "diag__hint label", text: def.hint }),
      h("span", { class: "diag__now num" }, now, def.scaleLabel && now !== "—" ? h("span", { class: "diag__unit", text: ` ${def.scaleLabel}` }) : null),
      h("span", { class: `diag__sub num${current?.d.live ? " is-live" : ""}`, text: sub }),
    ),
    body,
  );
  return { el, body };
}

/** Contenido del tooltip: una fila por corrida en ese K, con las tres métricas; la gráfica señalada va resaltada. */
function tipContent(k: number, hot: string, data: SeriesData[], nTrain: number): Node[] {
  const hotCls = (def: ChartDef) => (def.id === hot ? "is-hot" : "");
  const rows: HTMLElement[] = [];
  const missing: string[] = [];
  let anyBase = false;
  let anyRescaled = false;
  for (const { s, base, live } of data) {
    const pre = base.filter((d) => d.k === k);
    const lives = live.filter((d) => d.k === k).reverse();
    if (!pre.length && !lives.length) {
      missing.push(s.label);
      continue;
    }
    anyBase ||= pre.length > 0;
    anyRescaled ||= lives.some((d) => d.live && d.live.n_fit < nTrain);
    for (const d of [...pre, ...lives.slice(0, TIP_RUNS)]) {
      rows.push(
        h(
          "tr",
          { class: d.live ? "dtip__run is-live" : "dtip__run" },
          h("th", { scope: "row" }, h("span", { class: "dtip__series", html: `${swatch(s)}${s.label}` })),
          ...DEFS.map((def) => h("td", { class: hotCls(def), text: `${isRescaled(def, d, nTrain) ? "≈ " : ""}${def.exact(plotted(def, d, nTrain))}` })),
        ),
      );
      if (!d.live) continue;
      const p = d.live;
      const notes = [`EN VIVO${p.active ? " · activa" : ""} · N=${int(p.n_fit)}`];
      if (p.n_fit < nTrain) notes.push(`codo medido ${fixed(p.inertia_784d / 1e6, 4)}`);
      if (p.silhouette_sample_size < Math.min(10000, p.n_fit)) notes.push(`silh. sobre ${int(p.silhouette_sample_size)}`);
      rows.push(h("tr", { class: "dtip__meta" }, h("td", { colspan: 4, text: notes.join(" · ") })));
    }
    if (lives.length > TIP_RUNS) rows.push(h("tr", { class: "dtip__meta" }, h("td", { colspan: 4, text: `+ ${lives.length - TIP_RUNS} corridas más de ${s.label} en este K` })));
  }
  const foot = [anyRescaled ? `≈ codo reescalado a N=${int(nTrain)}.` : "", anyBase ? `Sin marca: precalculada, N=${int(nTrain)}.` : "", missing.length ? `Sin corrida en este K: ${missing.join(", ")}.` : ""].filter(Boolean).join(" ");
  return [
    h("p", { class: "dtip__k", text: `K = ${k}` }),
    h(
      "table",
      { class: "dtip__table" },
      h("thead", {}, h("tr", {}, h("th", { scope: "col", text: "Serie" }), ...DEFS.map((def) => h("th", { scope: "col", class: hotCls(def), text: def.short })))),
      h("tbody", {}, ...rows),
    ),
    h("p", { class: "dtip__foot", text: foot }),
  ];
}

export function mountDiagnostics(slot: HTMLElement, manifest: Manifest): void {
  const nTrain = manifest.n_train;
  const charts = h("div", { class: "diag-grid" });
  const tip = h("div", { class: "dtip num", role: "tooltip", hidden: true });
  const announce = h("p", { class: "sr-only", "aria-live": "polite" });
  const host = h("div", { class: "diag-host" }, charts, tip, announce);
  const legend = h("div", { class: "diag-legend" });
  const roomy = window.matchMedia("(min-width: 768px)");
  let view: View = "cols";
  const viewSeg = segmented<View>(
    "Vista de las gráficas",
    [
      { value: "cols", label: "Columnas", html: `<span class="diag-view__3">3 columnas</span><span class="diag-view__2">Rejilla 2+1</span>`, title: "Las tres gráficas a la vez" },
      { value: "wide", label: "1 por fila, ampliada", html: "1 por fila · ampliada", title: "Gráficas grandes para proyectar" },
    ],
    view,
    (v) => {
      view = v;
      syncSegmented(viewSeg, v);
      render();
    },
  );
  // con html, `segmented` usaría el aria-label fijo; aquí el texto visible ya nombra la opción
  for (const b of viewSeg.querySelectorAll("button")) b.removeAttribute("aria-label");
  viewSeg.classList.add("seg--sm", "diag-view");

  const liveNote = h("p", { class: "panel__note panel__note--tech", hidden: true });
  liveNote.append(
    h("strong", { text: "Corridas en vivo. " }),
    `Cada una se une a la serie de su variante con un tramo punteado del mismo color (las líneas unen mediciones; no interpolan otros K) y el anillo bermellón marca la corrida activa. La inercia es una suma sobre las muestras: si el ajuste usó N < ${int(nTrain)}, el codo grafica la inercia media por muestra × ${int(nTrain)} (≈). Es una estimación: con pocas muestras por clúster tiende a salir algo baja. Silhouette y Davies-Bouldin se grafican tal como se midieron.`,
  );
  const panel = h(
    "section",
    { class: "panel panel--diag", "data-component": "diagnostics", "aria-labelledby": "fig4-title" },
    panelHead("FIG. 04", "Diagnóstico no supervisado", "fig4-title", viewSeg),
    legend,
    host,
    h(
      "p",
      { class: "panel__note panel__note--tech" },
      h("strong", { text: "Nota técnica. " }),
      "El codo usa inertia_784d: Σ‖x − c‖² medido siempre en el espacio de píxeles, con los centroides de pca_50d reconstruidos a 784D y los de Spherical K-Means (norma 1) reescalados por la norma media de X. Así todas las curvas comparten eje; la inercia nativa de cada variante (50D, 1 − cos o L1) no sería comparable. Silhouette (muestra de 10 000) y Davies-Bouldin usan la distancia de cada variante: compáralos a lo largo de una curva, no entre curvas. Ninguna métrica usa etiquetas.",
    ),
    liveNote,
  );
  slot.append(panel);

  let data: SeriesData[] = [];
  let allKs: number[] = [];
  let geos: Geo[] = [];
  let hoverK: number | null = null;
  const svgs = () => [...charts.querySelectorAll<SVGSVGElement>(".chart--diag")];

  const clearHover = (): void => {
    hoverK = null;
    tip.hidden = true;
    for (const svg of svgs()) {
      svg.querySelector(".ax__hover")?.setAttribute("visibility", "hidden");
      svg.querySelector(".hover-dots")?.replaceChildren();
    }
  };

  /** Línea guía en el mismo K en las tres gráficas y tooltip junto a la gráfica señalada. */
  const setHover = (k: number, index: number, pointerY?: number): void => {
    const list = svgs();
    list.forEach((svg, i) => {
      const geo = geos[i];
      const line = svg.querySelector(".ax__hover");
      const x = String(geo.sx(k));
      line?.setAttribute("x1", x);
      line?.setAttribute("x2", x);
      line?.setAttribute("visibility", "visible");
      const dots = svg.querySelector(".hover-dots");
      if (dots) dots.innerHTML = (geo.at.get(k) ?? []).map(([cx, cy]) => `<circle cx="${cx}" cy="${cy}" r="${GEOMETRY[view].r0 + 3.5}" class="ring-hover"/>`).join("");
    });
    const svg = list[index];
    if (!svg) return;
    if (k !== hoverK || tip.dataset.chart !== DEFS[index].id) {
      tip.replaceChildren(...tipContent(k, DEFS[index].id, data, nTrain));
      tip.dataset.chart = DEFS[index].id;
    }
    hoverK = k;
    tip.hidden = false;
    const geo = geos[index];
    const box = host.getBoundingClientRect();
    const r = svg.getBoundingClientRect();
    const x = r.left - box.left + geo.sx(k);
    const gap = 16;
    const fitsRight = x + gap + tip.offsetWidth <= box.width;
    const fitsLeft = x - gap - tip.offsetWidth >= 0;
    const frameTop = r.top - box.top + geo.top;
    const frameBottom = r.top - box.top + geo.bottom;
    if (fitsRight || fitsLeft) {
      // acompaña al puntero en vertical (así no queda bajo la cabecera fija al proyectar)
      const y = pointerY === undefined ? frameTop : Math.min(Math.max(pointerY - box.top - tip.offsetHeight / 2, frameTop), Math.max(frameTop, frameBottom - tip.offsetHeight));
      tip.style.left = `${fitsRight ? x + gap : x - gap - tip.offsetWidth}px`;
      tip.style.top = `${y}px`;
    } else {
      // pantalla estrecha: fuera del marco (debajo, o encima si no cabe en la ventana) para no tapar la curva
      const below = frameBottom + 28;
      const above = r.top - box.top - tip.offsetHeight;
      const overflows = box.top + below + tip.offsetHeight > window.innerHeight && box.top + above > 0;
      tip.style.left = `${Math.max(0, (box.width - tip.offsetWidth) / 2)}px`;
      tip.style.top = `${overflows ? above : below}px`;
    }
  };

  const nearestK = (index: number, px: number): number =>
    allKs.reduce((best, k) => (Math.abs(geos[index].sx(k) - px) < Math.abs(geos[index].sx(best) - px) ? k : best), allKs[0]);

  const onPointer = (e: PointerEvent): void => {
    const svg = (e.target as Element).closest<SVGSVGElement>(".chart--diag");
    if (!svg) {
      if (e.pointerType !== "touch") clearHover();
      return;
    }
    const index = svgs().indexOf(svg);
    setHover(nearestK(index, e.clientX - svg.getBoundingClientRect().left), index, e.clientY);
  };
  host.addEventListener("pointermove", onPointer);
  host.addEventListener("pointerdown", onPointer);
  host.addEventListener("pointercancel", clearHover);
  host.addEventListener("pointerleave", (e) => {
    if (e.pointerType !== "touch") clearHover();
  });
  // en táctil no hay pointerleave útil: tocar fuera de las gráficas cierra el tooltip
  document.addEventListener("pointerdown", (e) => {
    if (!host.contains(e.target as Node)) clearHover();
  });

  const speak = (): void => {
    announce.textContent = tip.hidden ? "" : [...tip.querySelectorAll(".dtip__k, tr, .dtip__foot")].map((n) => [...(n.children.length ? n.children : [n])].map((c) => c.textContent).join(" ")).join(". ");
  };
  host.addEventListener("keydown", (e) => {
    const svg = (e.target as Element).closest<SVGSVGElement>(".chart--diag");
    if (!svg) return;
    if (e.key === "Escape") {
      clearHover();
      return;
    }
    const at = allKs.indexOf(hoverK ?? state.k);
    const to = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: allKs.length - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    setHover(allKs[Math.min(Math.max(to, 0), allKs.length - 1)], svgs().indexOf(svg));
    speak();
  });
  host.addEventListener("focusin", (e) => {
    const svg = (e.target as Element).closest<SVGSVGElement>(".chart--diag");
    if (!svg?.matches(":focus-visible")) return;
    setHover(allKs.includes(state.k) ? state.k : allKs[0], svgs().indexOf(svg));
    speak();
  });
  host.addEventListener("focusout", clearHover);

  let lastW = 0;
  function render(): void {
    const live = livePoints();
    const shown: View = view === "wide" && roomy.matches ? "wide" : "cols";
    data = seriesData(manifest, live);
    allKs = [...new Set([...manifest.config.ks, ...live.map((p) => p.k)])].sort((a, b) => a - b);
    clearHover();
    legend.innerHTML = [
      ...data.map(({ s }) => `${swatch(s)}${s.label}`),
      `<svg width="14" height="14" aria-hidden="true"><line x1="7" x2="7" y1="0" y2="14" class="ax__cursor"/></svg>K actual`,
      `<svg width="22" height="22" aria-hidden="true"><circle cx="11" cy="11" r="9" class="ring-active"/><circle cx="11" cy="11" r="4" class="pt s-raw"/></svg>corrida activa`,
      ...(live.length ? [`<svg width="28" height="14" aria-hidden="true"><line x1="2" x2="28" y1="7" y2="7" class="line s-raw is-live"/></svg>tramo en vivo`] : []),
    ]
      .map((item) => `<span class="diag-legend__item">${item}</span>`)
      .join("");
    liveNote.hidden = !live.length;
    charts.classList.toggle("is-wide", shown === "wide");
    host.classList.toggle("is-wide", shown === "wide");
    const figs = DEFS.map((def) => figure(def, data, nTrain));
    charts.replaceChildren(...figs.map((f) => f.el));
    // el ancho se mide ya insertadas las columnas; con la vista oculta mide 0 y el ResizeObserver repinta al mostrarla
    geos = figs.map((f, i) => {
      const width = Math.floor(f.body.clientWidth) || 360;
      const out = plot(DEFS[i], data, allKs, nTrain, width, shown);
      f.body.innerHTML = out.svg + table(DEFS[i], data, manifest.config.ks, nTrain);
      return out.geo;
    });
  }

  render();
  let raf = 0;
  new ResizeObserver(() => {
    const w = Math.floor(charts.clientWidth);
    if (!w || w === lastW) return;
    lastW = w;
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(render);
  }).observe(charts);
  onSession(render);
  subscribe((_, changed) => {
    if (changed.has("k") || changed.has("space") || changed.has("metric") || changed.has("run") || changed.has("live")) render();
  });
}
