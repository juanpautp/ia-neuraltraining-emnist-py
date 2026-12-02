/** FIG. 04 — Diagnóstico no supervisado: codo (inercia 784D), Silhouette y Davies-Bouldin. */
import type { Manifest, Metric, RunMetrics, Space } from "../data/types";
import { runMetric } from "../data/loader";
import { h, panelHead } from "../lib/dom";
import { fixed } from "../lib/format";
import { state, subscribe } from "../lib/store";

interface ChartDef {
  id: string;
  title: string;
  hint: string;
  value: (m: RunMetrics) => number;
  fmt: (v: number) => string;
  scaleLabel: string;
  divisor: number;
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
  for (let v = a; v <= hi + step * 0.5; v += step) out.push(+v.toFixed(10));
  return out;
}

function chart(def: ChartDef, manifest: Manifest, k: number, space: Space, metric: Metric): HTMLElement {
  const W = 360;
  const H = 216;
  const m = { l: 46, r: 12, t: 14, b: 34 };
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  const ks = manifest.config.ks;
  const vals = manifest.runs.map((r) => def.value(r.metrics) / def.divisor);
  const ticks = niceTicks(Math.min(...vals), Math.max(...vals));
  const y0 = ticks[0];
  const y1 = ticks[ticks.length - 1];
  const sx = (kk: number) => m.l + ((kk - ks[0]) / (ks[ks.length - 1] - ks[0])) * iw;
  const sy = (v: number) => m.t + (1 - (v - y0) / (y1 - y0)) * ih;

  let g = "";
  for (const t of ticks) {
    g += `<line x1="${m.l}" x2="${W - m.r}" y1="${sy(t)}" y2="${sy(t)}" class="ax__grid"/>`;
    g += `<text x="${m.l - 6}" y="${sy(t) + 3.5}" text-anchor="end" class="ax__label">${def.fmt(t)}</text>`;
  }
  for (const kk of ks) {
    g += `<line x1="${sx(kk)}" x2="${sx(kk)}" y1="${m.t + ih}" y2="${m.t + ih + 4}" class="ax__tick"/>`;
    g += `<text x="${sx(kk)}" y="${m.t + ih + 16}" text-anchor="middle" class="ax__label${kk === k ? " is-current" : ""}">${kk}</text>`;
  }
  // K de una corrida en vivo fuera del rango precalculado: sin cursor (no hay curva donde apoyarlo)
  if (k >= ks[0] && k <= ks[ks.length - 1]) g += `<line x1="${sx(k)}" x2="${sx(k)}" y1="${m.t}" y2="${m.t + ih}" class="ax__cursor"/>`;
  g += `<rect x="${m.l + 0.5}" y="${m.t + 0.5}" width="${iw - 1}" height="${ih - 1}" class="ax__frame"/>`;
  g += `<text x="${W - m.r}" y="${H - 4}" text-anchor="end" class="ax__title">K</text>`;

  let rows = "";
  for (const s of SERIES) {
    const pts = ks
      .map((kk) => manifest.runs.find((r) => r.space === s.space && r.k === kk && runMetric(r) === s.metric))
      .filter((r): r is NonNullable<typeof r> => !!r)
      .map((r) => ({ k: r.k, v: def.value(r.metrics) / def.divisor }));
    const d = pts.map((p, i) => `${i ? "L" : "M"}${sx(p.k).toFixed(1)} ${sy(p.v).toFixed(1)}`).join("");
    g += `<path d="${d}" class="line ${s.cls}"/>`;
    if (!pts.length) continue;
    for (const p of pts) {
      const on = p.k === k && s.space === space && s.metric === metric;
      g += mark(s.mark, sx(p.k), sy(p.v), on ? 5 : 3.5, `pt ${s.cls}${on ? " is-on" : ""}`);
    }
    rows += `<tr><th scope="row">${s.label}</th>${pts.map((p) => `<td>${def.fmt(p.v)}</td>`).join("")}</tr>`;
  }

  const svg = `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-labelledby="${def.id}-t">${g}</svg>`;
  const table = `<table class="sr-only"><caption>${def.title} por K</caption><thead><tr><th>Espacio</th>${ks.map((kk) => `<th>K=${kk}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>`;
  const cur = manifest.runs.find((r) => r.space === space && r.k === k && runMetric(r) === metric);
  return h(
    "figure",
    { class: "diag" },
    h(
      "figcaption",
      { class: "diag__cap" },
      h("span", { class: "diag__title", id: `${def.id}-t`, text: def.title }),
      h("span", { class: "diag__hint label", text: def.hint }),
      h(
        "span",
        { class: "diag__now num" },
        cur ? def.fmt(def.value(cur.metrics) / def.divisor) : "—",
        def.scaleLabel ? h("span", { class: "diag__unit", text: ` ${def.scaleLabel}` }) : null,
      ),
    ),
    h("div", { html: svg + table }),
  );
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
  const legend = h("div", {
    class: "diag-legend",
    html:
      SERIES.filter((se) => manifest.runs.some((r) => r.space === se.space && runMetric(r) === se.metric))
        .map((se) => `<span class="diag-legend__item"><svg width="28" height="12" aria-hidden="true"><line x1="0" x2="28" y1="6" y2="6" class="line ${se.cls}"/>${mark(se.mark, 14, 6, 3.5, `pt ${se.cls}`)}</svg>${se.label}</span>`)
        .join("") +
      `<span class="diag-legend__item"><svg width="14" height="12" aria-hidden="true"><line x1="7" x2="7" y1="0" y2="12" class="ax__cursor"/></svg>K actual</span>`,
  });
  const panel = h(
    "section",
    { class: "panel panel--diag", "data-component": "diagnostics", "aria-labelledby": "fig4-title" },
    panelHead("FIG. 04", "Diagnóstico no supervisado", "fig4-title", legend),
    charts,
    h(
      "p",
      { class: "panel__note panel__note--tech" },
      h("strong", { text: "Nota técnica. " }),
      "El codo usa inertia_784d: Σ‖x − c‖² medido siempre en el espacio de píxeles, con los centroides de pca_50d reconstruidos a 784D y los de Spherical K-Means (norma 1) reescalados por la norma media de X. Así todas las curvas comparten eje; la inercia nativa de cada variante (50D, 1 − cos o L1) no sería comparable. Silhouette (muestra de 10 000) y Davies-Bouldin usan la distancia de cada variante: compáralos a lo largo de una curva, no entre curvas. Ninguna métrica usa etiquetas.",
    ),
  );
  slot.append(panel);
  const render = () => charts.replaceChildren(...defs.map((d) => chart(d, manifest, state.k, state.space, state.metric)));
  render();
  subscribe((_, changed) => {
    if (changed.has("k") || changed.has("space") || changed.has("metric")) render();
  });
}
