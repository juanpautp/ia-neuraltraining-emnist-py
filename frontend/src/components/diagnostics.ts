/**
 * FIG. 04 — Diagnóstico no supervisado: codo (inercia 784D), Silhouette y Davies-Bouldin.
 * Las curvas son las corridas precalculadas; las corridas EN VIVO de la sesión se superponen en bermellón
 * y amplían el eje K (escala logarítmica cuando pasa de LOG_ABOVE).
 */
import type { Manifest, Metric, RunMetrics, Space } from "../data/types";
import { runMetric } from "../data/loader";
import { h, panelHead } from "../lib/dom";
import { fixed, int, seconds } from "../lib/format";
import { esc } from "../lib/charts";
import { onSession, sessionRuns } from "../lib/session";
import { state, subscribe } from "../lib/store";

/** Alto de cada gráfica en px (DESIGN.md §10); el ancho es el real de su columna. */
const H = 288;
const LOG_ABOVE = 100;
/** Radio de captura del puntero alrededor de un punto en vivo (44 px de diámetro). */
const HIT = 22;

type Metrics = Pick<RunMetrics, "inertia_784d" | "silhouette" | "davies_bouldin">;

interface LivePoint extends Metrics {
  id: string;
  k: number;
  space: Space;
  metric: Metric;
  n_fit: number;
  n_iter: number;
  converged: boolean;
  fit_time_s: number;
  silhouette_sample_size: number;
  /** Es la corrida que muestran los demás paneles. */
  active: boolean;
}

interface Placed {
  x: number;
  y: number;
  tip: string;
}

interface ChartDef {
  id: string;
  title: string;
  hint: string;
  value: (m: Metrics) => number;
  fmt: (v: number) => string;
  scaleLabel: string;
  divisor: number;
  /** Métrica que crece con N (suma sobre las muestras): en vivo se reescala a n_train. */
  extensive?: boolean;
}

type Mark = "circle" | "square" | "diamond" | "triangle";
const SERIES: { space: Space; metric: Metric; label: string; cls: string; mark: Mark }[] = [
  { space: "raw_784d", metric: "euclidean", label: "raw · L2", cls: "s-raw", mark: "circle" },
  { space: "pca_50d", metric: "euclidean", label: "pca · L2", cls: "s-pca", mark: "square" },
  { space: "raw_784d", metric: "cosine", label: "raw · coseno", cls: "s-cos", mark: "diamond" },
  { space: "raw_784d", metric: "manhattan", label: "raw · L1", cls: "s-l1", mark: "triangle" },
];

function mark(m: Mark, x: number, y: number, r: number, cls: string): string {
  if (m === "circle") return `<circle cx="${x}" cy="${y}" r="${r}" class="${cls}"/>`;
  if (m === "square") return `<rect x="${x - r * 0.9}" y="${y - r * 0.9}" width="${r * 1.8}" height="${r * 1.8}" class="${cls}"/>`;
  if (m === "diamond") return `<path d="M${x} ${y - r * 1.25}L${x + r * 1.25} ${y}L${x} ${y + r * 1.25}L${x - r * 1.25} ${y}Z" class="${cls}"/>`;
  return `<path d="M${x} ${y - r * 1.3}L${x + r * 1.2} ${y + r * 0.8}L${x - r * 1.2} ${y + r * 0.8}Z" class="${cls}"/>`;
}

function niceTicks(lo: number, hi: number, n = 4): number[] {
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

const variantLabel = (space: Space, metric: Metric): string => SERIES.find((s) => s.space === space && s.metric === metric)?.label ?? `${space} · ${metric}`;
const variantMark = (space: Space, metric: Metric): Mark => SERIES.find((s) => s.space === space && s.metric === metric)?.mark ?? "circle";

/** Corridas K-Means en vivo de la sesión, más la activa si la sesión ya se limpió. La activa va al final (encima). */
function livePoints(): LivePoint[] {
  const meta = state.live ? state.run?.meta : undefined;
  const points: LivePoint[] = [];
  for (const e of sessionRuns()) if (e.family === "kmeans") points.push({ ...e, active: e.id === meta?.id });
  if (meta && state.run && !points.some((p) => p.active)) {
    const mm = meta.metrics;
    points.push({
      id: meta.id, k: meta.k, space: meta.space, metric: state.run.metric, n_fit: meta.live?.n_fit ?? mm.n_fit ?? 0,
      n_iter: mm.n_iter, converged: mm.converged, fit_time_s: mm.time_s, inertia_784d: mm.inertia_784d,
      silhouette: mm.silhouette, silhouette_sample_size: mm.silhouette_sample_size, davies_bouldin: mm.davies_bouldin, active: true,
    });
  }
  return points.sort((a, b) => Number(a.active) - Number(b.active));
}

const isRescaled = (def: ChartDef, p: LivePoint, nTrain: number): boolean => !!def.extensive && p.n_fit > 0 && p.n_fit < nTrain;

/** Valor que se grafica (ya dividido por la escala del eje). */
const plotted = (def: ChartDef, p: LivePoint, nTrain: number): number =>
  (def.value(p) * (isRescaled(def, p, nTrain) ? nTrain / p.n_fit : 1)) / def.divisor;

function liveTip(p: LivePoint, nTrain: number): string {
  const measured = fixed(p.inertia_784d / 1e6, 4);
  const inertia =
    p.n_fit < nTrain
      ? `Inercia 784D ≈ ${fixed((p.inertia_784d * (nTrain / p.n_fit)) / 1e6, 4)} ×10⁶ (reescalada a N=${int(nTrain)})\nMedida ${measured} ×10⁶ · N=${int(p.n_fit)} · escala diferente`
      : `Inercia 784D ${measured} ×10⁶ · N=${int(p.n_fit)}`;
  return [
    `K=${p.k} · EN VIVO${p.active ? " · activa" : ""}`,
    `${variantLabel(p.space, p.metric)} · ${p.n_iter} iter · ${p.converged ? "convergió" : "sin converger"} · ${seconds(p.fit_time_s)}`,
    inertia,
    `Silhouette ${fixed(p.silhouette, 4)} (muestra ${int(p.silhouette_sample_size)})`,
    `Davies-Bouldin ${fixed(p.davies_bouldin, 3)}`,
  ].join("\n");
}

type Box = [number, number, number, number];
const hits = (a: Box, b: Box): boolean => a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];
const around = (x: number, y: number, r: number): Box => [x - r, y - r, r * 2, r * 2];

/** Primera posición libre para la etiqueta de un punto: alrededor y, si hace falta, cada vez más lejos. */
function placeLabel(x: number, y: number, w: number, h: number, bounds: Box, obstacles: Box[]): Box | null {
  const cands: [number, number][] = [];
  for (const d of [10, 30, 50, 72]) {
    cands.push([x - w / 2, y - d - h], [x - w / 2, y + d], [x + d, y - h / 2], [x - d - w, y - h / 2]);
    cands.push([x + 6, y - d - h], [x - w - 6, y - d - h], [x + 6, y + d], [x - w - 6, y + d]);
  }
  for (const [cx, cy] of cands) {
    const box: Box = [cx, cy, w, h];
    if (cx < bounds[0] || cy < bounds[1] || cx + w > bounds[0] + bounds[2] || cy + h > bounds[1] + bounds[3]) continue;
    if (!obstacles.some((o) => hits(box, o))) return box;
  }
  return null;
}

/** Ticks de K: todos llevan marca; las etiquetas se ponen por prioridad sin pisarse. */
function kLabels(kks: number[], priority: number[], sx: (k: number) => number): Set<number> {
  const taken: [number, number][] = [];
  const out = new Set<number>();
  for (const kk of [...priority, ...kks]) {
    if (out.has(kk) || !kks.includes(kk)) continue;
    const half = (String(kk).length * 7 + 4) / 2;
    const x = sx(kk);
    if (taken.some(([a, b]) => x + half > a && x - half < b)) continue;
    taken.push([x - half, x + half]);
    out.add(kk);
  }
  return out;
}

function plot(def: ChartDef, manifest: Manifest, live: LivePoint[], W: number): { svg: string; placed: Placed[] } {
  const m = { l: 46, r: 12, t: 24, b: 34 };
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  const inset = 10;
  const { k, space, metric } = state;
  const ks = manifest.config.ks;
  const nTrain = manifest.n_train;
  const liveKs = live.map((p) => p.k);
  const lo = Math.min(ks[0], ...liveKs);
  const hi = Math.max(ks[ks.length - 1], ...liveKs);
  const log = hi > LOG_ABOVE;
  const tx = log ? Math.log : (v: number) => v;
  const sx = (kk: number) => m.l + inset + ((tx(kk) - tx(lo)) / (tx(hi) - tx(lo))) * (iw - inset * 2);
  const vals = manifest.runs.map((r) => def.value(r.metrics) / def.divisor).concat(live.map((p) => plotted(def, p, nTrain)));
  const ticks = niceTicks(Math.min(...vals), Math.max(...vals), 5);
  const y0 = ticks[0];
  const y1 = ticks[ticks.length - 1];
  const sy = (v: number) => m.t + (1 - (v - y0) / (y1 - y0)) * ih;

  let g = "";
  for (const t of ticks) {
    g += `<line x1="${m.l}" x2="${W - m.r}" y1="${sy(t)}" y2="${sy(t)}" class="ax__grid"/>`;
    g += `<text x="${m.l - 6}" y="${sy(t) + 3.5}" text-anchor="end" class="ax__label">${def.fmt(t)}</text>`;
  }
  const allKs = [...new Set([...ks, ...liveKs])].sort((a, b) => a - b);
  const labelled = kLabels(allKs, [k, ...[...live].reverse().map((p) => p.k), lo, hi], sx);
  for (const kk of allKs) {
    g += `<line x1="${sx(kk)}" x2="${sx(kk)}" y1="${m.t + ih}" y2="${m.t + ih + 4}" class="ax__tick"/>`;
    if (labelled.has(kk)) g += `<text x="${sx(kk)}" y="${m.t + ih + 16}" text-anchor="middle" class="ax__label${kk === k ? " is-current" : ""}">${kk}</text>`;
  }
  if (k >= lo && k <= hi) g += `<line x1="${sx(k)}" x2="${sx(k)}" y1="${m.t}" y2="${m.t + ih}" class="ax__cursor"/>`;
  g += `<rect x="${m.l + 0.5}" y="${m.t + 0.5}" width="${iw - 1}" height="${ih - 1}" class="ax__frame"/>`;
  g += `<text x="${W - m.r}" y="${H - 4}" text-anchor="end" class="ax__title">${log ? "K · ESCALA LOG" : "K"}</text>`;

  const obstacles: Box[] = [];
  for (const s of SERIES) {
    const pts = ks
      .map((kk) => manifest.runs.find((r) => r.space === s.space && r.k === kk && runMetric(r) === s.metric))
      .filter((r): r is NonNullable<typeof r> => !!r)
      .map((r) => ({ k: r.k, v: def.value(r.metrics) / def.divisor }));
    const d = pts.map((p, i) => `${i ? "L" : "M"}${sx(p.k).toFixed(1)} ${sy(p.v).toFixed(1)}`).join("");
    g += `<path d="${d}" class="line ${s.cls}"/>`;
    for (const p of pts) {
      const on = !state.live && p.k === k && s.space === space && s.metric === metric;
      g += mark(s.mark, sx(p.k), sy(p.v), on ? 5.5 : 4, `pt ${s.cls}${on ? " is-on" : ""}`);
      obstacles.push(around(sx(p.k), sy(p.v), 5));
    }
  }

  const spots = live.map((p) => ({ p, x: sx(p.k), y: sy(plotted(def, p, nTrain)) }));
  const markers = spots.map((s) => around(s.x, s.y, s.p.active ? 11 : 7));
  // etiquetas: primero la activa y luego las más recientes; si no hay hueco queda el tooltip
  const bounds: Box = [m.l + 2, m.t + 2, iw - 4, ih - 4];
  const done: { k: number; x: number; y: number }[] = [];
  const boxes: Box[] = [];
  let tags = "";
  for (const s of [...spots].reverse()) {
    if (done.some((d) => d.k === s.p.k && Math.hypot(d.x - s.x, d.y - s.y) < 14)) continue;
    const text = `K=${s.p.k} (EN VIVO)`;
    const w = text.length * 6.7 + 10;
    const box = placeLabel(s.x, s.y, w, 18, bounds, [...boxes, ...markers, ...obstacles]) ?? placeLabel(s.x, s.y, w, 18, bounds, [...boxes, ...markers]);
    if (!box) continue;
    boxes.push(box);
    done.push({ k: s.p.k, x: s.x, y: s.y });
    const ax = Math.min(Math.max(s.x, box[0]), box[0] + box[2]);
    const ay = Math.min(Math.max(s.y, box[1]), box[1] + box[3]);
    tags += `<line x1="${s.x}" y1="${s.y}" x2="${ax}" y2="${ay}" class="live-lead"/>`;
    tags += `<rect x="${box[0]}" y="${box[1]}" width="${box[2]}" height="${box[3]}" class="live-tag${s.p.active ? " is-active" : ""}"/>`;
    tags += `<text x="${box[0] + box[2] / 2}" y="${box[1] + 13}" text-anchor="middle" class="live-tag__text">${text}</text>`;
  }

  const placed: Placed[] = [];
  let dots = "";
  spots.forEach((s, i) => {
    const here = spots.filter((o) => Math.hypot(o.x - s.x, o.y - s.y) < 6).reverse();
    const tip = here.slice(0, 3).map((o) => liveTip(o.p, nTrain)).join("\n\n") + (here.length > 3 ? `\n\n+ ${here.length - 3} corridas en este punto` : "");
    placed.push({ x: s.x, y: s.y, tip });
    const cls = `live-pt${isRescaled(def, s.p, nTrain) ? " is-rescaled" : ""}`;
    dots += `<g class="live-mark" data-i="${i}" tabindex="0" role="img" aria-label="${esc(liveTip(s.p, nTrain).replace(/\n/g, ". "))}">`;
    if (s.p.active) dots += `<circle cx="${s.x}" cy="${s.y}" r="11" class="live-ring"/>`;
    dots += `${mark(variantMark(s.p.space, s.p.metric), s.x, s.y, s.p.active ? 6.5 : 5, cls)}</g>`;
  });

  const role = live.length ? "group" : "img";
  const svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" class="chart chart--diag" role="${role}" aria-labelledby="${def.id}-t">${g}${tags}${dots}</svg>`;
  return { svg, placed };
}

/** Tabla alternativa para lectores de pantalla. */
function table(def: ChartDef, manifest: Manifest, live: LivePoint[]): string {
  const ks = manifest.config.ks;
  const rows = SERIES.map((s) => {
    const cells = ks.map((kk) => manifest.runs.find((r) => r.space === s.space && r.k === kk && runMetric(r) === s.metric));
    return cells.some(Boolean) ? `<tr><th scope="row">${s.label}</th>${cells.map((r) => `<td>${r ? def.fmt(def.value(r.metrics) / def.divisor) : "—"}</td>`).join("")}</tr>` : "";
  }).join("");
  const liveRows = live
    .map((p) => `<tr><th scope="row">K=${p.k} · ${variantLabel(p.space, p.metric)}</th><td>${def.fmt(plotted(def, p, manifest.n_train))}${isRescaled(def, p, manifest.n_train) ? ` (reescalada desde N=${p.n_fit})` : ""}</td></tr>`)
    .join("");
  // un <table> ignora el ancho de .sr-only y desbordaría en móvil: se oculta el contenedor
  return (
    `<div class="sr-only"><table><caption>${def.title} por K</caption><thead><tr><th>Espacio</th>${ks.map((kk) => `<th>K=${kk}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>` +
    (live.length ? `<table><caption>${def.title}: corridas en vivo</caption><tbody>${liveRows}</tbody></table>` : "") +
    "</div>"
  );
}

function figure(def: ChartDef, manifest: Manifest, live: LivePoint[]): { el: HTMLElement; body: HTMLElement } {
  const { k, space, metric } = state;
  const nTrain = manifest.n_train;
  const active = live.find((p) => p.active);
  const cur = manifest.runs.find((r) => r.space === space && r.k === k && runMetric(r) === metric);
  let now = "—";
  let sub = `K=${k} · ${variantLabel(space, metric)}`;
  if (active) {
    const rescaled = isRescaled(def, active, nTrain);
    now = `${rescaled ? "≈ " : ""}${def.fmt(plotted(def, active, nTrain))}`;
    sub = rescaled
      ? `En vivo · medida ${fixed(active.inertia_784d / def.divisor, 2)} ${def.scaleLabel} en N=${int(active.n_fit)}`
      : `En vivo · K=${k} · N=${int(active.n_fit)}`;
  } else if (cur) {
    now = def.fmt(def.value(cur.metrics) / def.divisor);
    sub = `Precalculada · ${sub}`;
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
      h("span", { class: `diag__sub num${active ? " is-live" : ""}`, text: sub }),
    ),
    body,
  );
  return { el, body };
}

export function mountDiagnostics(slot: HTMLElement, manifest: Manifest): void {
  const defs: ChartDef[] = [
    {
      id: "d-elbow",
      title: "Método del codo",
      hint: "Inercia 784D ×10⁶ · menor es mejor",
      value: (mm) => mm.inertia_784d,
      fmt: (v) => fixed(v, 2),
      scaleLabel: "×10⁶",
      divisor: 1e6,
      extensive: true,
    },
    {
      id: "d-sil",
      title: "Silhouette",
      hint: "Mayor es mejor · [−1, 1]",
      value: (mm) => mm.silhouette,
      fmt: (v) => fixed(v, 3),
      scaleLabel: "",
      divisor: 1,
    },
    {
      id: "d-db",
      title: "Davies-Bouldin",
      hint: "Menor es mejor",
      value: (mm) => mm.davies_bouldin,
      fmt: (v) => fixed(v, 2),
      scaleLabel: "",
      divisor: 1,
    },
  ];
  const charts = h("div", { class: "diag-grid" });
  const tip = h("div", { class: "ctip", role: "tooltip", hidden: true });
  const host = h("div", { class: "diag-host" }, charts, tip);
  const legend = h("div", { class: "diag-legend" });
  const legendItem = (icon: string, text: string, width = 28) => `<span class="diag-legend__item"><svg width="${width}" height="14" aria-hidden="true">${icon}</svg>${text}</span>`;
  const liveNote = h("p", { class: "panel__note panel__note--tech", hidden: true });
  liveNote.append(
    h("strong", { text: "Corridas en vivo. " }),
    `La inercia es una suma sobre las muestras: si el ajuste usó N < ${int(manifest.n_train)}, el codo grafica (marcador hueco) la inercia media por muestra × ${int(manifest.n_train)}. Es una estimación: con pocas muestras por clúster tiende a salir algo baja. Silhouette y Davies-Bouldin se grafican tal como se midieron, sobre la muestra de cada corrida.`,
  );
  const panel = h(
    "section",
    { class: "panel panel--diag", "data-component": "diagnostics", "aria-labelledby": "fig4-title" },
    panelHead("FIG. 04", "Diagnóstico no supervisado", "fig4-title", legend),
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

  let placed: Placed[][] = [];
  let lastW = 0;
  const render = (): void => {
    const live = livePoints();
    tip.hidden = true;
    legend.innerHTML =
      SERIES.filter((se) => manifest.runs.some((r) => r.space === se.space && runMetric(r) === se.metric))
        .map((se) => legendItem(`<line x1="0" x2="28" y1="7" y2="7" class="line ${se.cls}"/>${mark(se.mark, 14, 7, 4, `pt ${se.cls}`)}`, se.label))
        .join("") +
      legendItem(`<line x1="7" x2="7" y1="0" y2="14" class="ax__cursor"/>`, "K actual", 14) +
      (live.length ? legendItem(mark("circle", 7, 7, 5, "live-pt"), "en vivo", 14) : "") +
      (live.some((p) => p.n_fit < manifest.n_train) ? legendItem(mark("circle", 7, 7, 5, "live-pt is-rescaled"), "codo reescalado", 14) : "");
    liveNote.hidden = !live.length;
    const figs = defs.map((d) => figure(d, manifest, live));
    charts.replaceChildren(...figs.map((f) => f.el));
    // el ancho se mide ya insertadas las columnas; con la vista oculta mide 0 y el ResizeObserver repinta al mostrarla
    placed = figs.map((f, i) => {
      const width = Math.floor(f.body.clientWidth) || 360;
      const out = plot(defs[i], manifest, live, width);
      f.body.innerHTML = out.svg + table(defs[i], manifest, live);
      return out.placed;
    });
  };

  const showTip = (p: Placed, svg: Element): void => {
    tip.textContent = p.tip;
    tip.hidden = false;
    const box = host.getBoundingClientRect();
    const r = svg.getBoundingClientRect();
    const x = r.left - box.left + p.x;
    const y = r.top - box.top + p.y;
    const left = x + 16 + tip.offsetWidth <= box.width ? x + 16 : x - 16 - tip.offsetWidth;
    tip.style.left = `${Math.min(Math.max(0, left), Math.max(0, box.width - tip.offsetWidth))}px`;
    tip.style.top = `${y - tip.offsetHeight - 12 >= -r.top + box.top ? y - tip.offsetHeight - 12 : y + 16}px`;
  };
  const chartIndex = (svg: Element): number => [...charts.querySelectorAll(".chart--diag")].indexOf(svg);
  /** El punto en vivo más cercano al puntero dentro del radio de captura. */
  const onPointer = (e: PointerEvent): void => {
    const svg = (e.target as Element).closest(".chart--diag");
    const list = svg ? placed[chartIndex(svg)] : undefined;
    if (!svg || !list) {
      tip.hidden = true;
      return;
    }
    const r = svg.getBoundingClientRect();
    let best: Placed | null = null;
    let dist = HIT;
    for (const p of list) {
      const d = Math.hypot(e.clientX - r.left - p.x, e.clientY - r.top - p.y);
      if (d <= dist) [best, dist] = [p, d];
    }
    if (best) showTip(best, svg);
    else tip.hidden = true;
  };
  host.addEventListener("pointermove", onPointer);
  host.addEventListener("pointerdown", onPointer);
  host.addEventListener("pointerleave", (e) => {
    if (e.pointerType !== "touch") tip.hidden = true;
  });
  host.addEventListener("focusin", (e) => {
    const g = (e.target as Element).closest<SVGGElement>(".live-mark");
    const svg = g?.closest(".chart--diag");
    const p = svg ? placed[chartIndex(svg)]?.[Number(g?.dataset.i)] : undefined;
    if (svg && p) showTip(p, svg);
  });
  host.addEventListener("focusout", () => (tip.hidden = true));
  // en táctil no hay pointerleave útil: tocar fuera de las gráficas cierra el tooltip
  document.addEventListener("pointerdown", (e) => {
    if (!host.contains(e.target as Node)) tip.hidden = true;
  });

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
