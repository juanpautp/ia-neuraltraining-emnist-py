/**
 * Módulo 04 · Comparativa. FIG. 05-A tabla unificada y FIG. 05-B/C/D gráficas.
 * Reúne artifacts/benchmark.json (precalculado, test completo) y TODAS las corridas en vivo de la sesión
 * (K-Means, KNN, MLP), etiquetadas EN VIVO. La pureza/ARI/NMI de un K-Means en vivo se calcula post-hoc
 * con «Auditar» (POST /api/kmeans/audit-live): el modelo se entrenó sin etiquetas.
 */
import { engine, onEngine } from "../data/engine";
import { loadBenchmark } from "../data/loader";
import { auditKmeans } from "../data/supervised";
import type { Benchmark, BenchmarkModel, Metric } from "../data/types";
import { esc, linScale, logScale, decades, niceLinear } from "../lib/charts";
import { h, skeleton } from "../lib/dom";
import { bytes, fixed, seconds } from "../lib/format";
import { METRICS } from "../lib/metrics";
import { clearSession, onSession, sessionRuns, updateKmeans, type KmeansEntry } from "../lib/session";
import { segmented, syncSegmented } from "./header";

type Family = "kmeans" | "knn" | "mlp";

interface Row {
  id: string;
  name: string;
  family: Family;
  metric: Metric | null;
  live: boolean;
  /** Accuracy (supervisado) o pureza (K-Means), siempre en test; null = sin auditar. */
  score: number | null;
  f1: number | null;
  ari: number | null;
  nmi: number | null;
  fitS: number | null;
  infS: number | null;
  /** Microsegundos por muestra de test. */
  perSampleUs: number | null;
  size: number | null;
  /** Corrida de K-Means en vivo pendiente de auditar. */
  pending?: KmeansEntry;
}

const FAMILY_LABEL: Record<Family, string> = { kmeans: "K-Means", knn: "KNN", mlp: "MLP" };
const FAMILIES: Family[] = ["kmeans", "knn", "mlp"];
const SHAPE: Record<Family, "circle" | "square" | "diamond"> = { kmeans: "circle", knn: "square", mlp: "diamond" };

function marker(shape: "circle" | "square" | "diamond", x: number, y: number, r: number): string {
  if (shape === "circle") return `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0`;
  if (shape === "square") return `M${x - r * 0.9} ${y - r * 0.9}h${r * 1.8}v${r * 1.8}h${-r * 1.8}Z`;
  const s = r * 1.3;
  return `M${x} ${y - s}L${x + s} ${y}L${x} ${y + s}L${x - s} ${y}Z`;
}

/** Nombre compacto para las etiquetas de las gráficas (el nombre completo va en el tooltip). */
const shortName = (r: { name: string; live: boolean }): string =>
  r.name
    .replace("Spherical K-Means", "Spherical")
    .replace(" · raw_784d", " · raw")
    .replace(" · pca_50d", " · pca")
    .replace(" · coseno", " · cos")
    .replace(" · manhattan L1", " · L1")
    .replace(/\((euclidiana L2|euclidiana)\)/, "L2")
    .replace("(manhattan L1)", "L1")
    .replace("(coseno)", "cos") + (r.live ? " (vivo)" : "");

/** Recorta la etiqueta al ancho disponible (mono 11 px ≈ 6.8 px por carácter). */
const fitLabel = (full: string, labelW: number): string => {
  const max = Math.floor((labelW - 12) / 6.8);
  return full.length > max ? `${full.slice(0, max - 1)}…` : full;
};

const metricOfModel = (m: BenchmarkModel): Metric | null => m.metric ?? (m.learning === "unsupervised" || m.id.startsWith("knn") ? "euclidean" : null);
const familyOf = (m: BenchmarkModel): Family => (m.learning === "unsupervised" ? "kmeans" : m.family === "knn" || m.id.startsWith("knn") ? "knn" : "mlp");

function benchmarkRow(m: BenchmarkModel): Row {
  const sup = m.learning === "supervised";
  return {
    id: m.id, name: m.name, family: familyOf(m), metric: metricOfModel(m), live: false,
    score: sup ? (m.accuracy_test ?? null) : (m.audit?.purity_test ?? null),
    f1: m.macro_f1_test ?? null, ari: m.audit?.ari_test ?? null, nmi: m.audit?.nmi_test ?? null,
    fitS: m.fit_time_s, infS: m.inference_time_s, perSampleUs: (1e6 * m.inference_time_s) / m.n_test_evaluated, size: m.model_size_bytes,
  };
}

function sessionRow(): Row[] {
  return sessionRuns().map((e): Row => {
    if (e.family === "kmeans") {
      const a = e.audit;
      return {
        id: e.id, name: e.name, family: "kmeans", metric: e.metric, live: true, score: a?.purity_test ?? null, f1: null,
        ari: a?.ari_test ?? null, nmi: a?.nmi_test ?? null, fitS: e.fit_time_s, infS: a?.inference_time_s ?? null,
        perSampleUs: a ? (1e6 * a.inference_time_s) / a.n_test_evaluated : null, size: a?.model_size_bytes ?? e.model_size_bytes,
        pending: a ? undefined : e,
      };
    }
    const m = e.model;
    return {
      id: m.id, name: m.name, family: e.family, metric: m.metric ?? null, live: true, score: m.accuracy_test, f1: m.macro_f1_test, ari: null, nmi: null,
      fitS: m.fit_time_s, infS: m.inference_time_s, perSampleUs: (1e6 * m.inference_time_s) / m.n_test_evaluated, size: m.model_size_bytes,
    };
  });
}

type FamFilter = "all" | Family;
type MetFilter = "all" | Metric;
type OriginFilter = "all" | "bench" | "live";

export function mountComparison(slot: HTMLElement): void {
  slot.append(skeleton("Cargando benchmark.json…"));
  loadBenchmark()
    .then((b) => build(slot, b))
    .catch((err: unknown) => slot.replaceChildren(h("p", { class: "error", text: `No se pudo cargar benchmark.json: ${String(err)}` })));
}

function build(slot: HTMLElement, bench: Benchmark): void {
  const benchRows = bench.models.map(benchmarkRow);
  let fam: FamFilter = "all";
  let met: MetFilter = "all";
  let origin: OriginFilter = "all";
  const hidden = new Set<Family>();
  let auditing: string | null = null;
  let auditMsg = "";

  const famSeg = segmented<FamFilter>("Filtrar por algoritmo", [{ value: "all", label: "Todos" }, ...FAMILIES.map((f) => ({ value: f as FamFilter, label: FAMILY_LABEL[f] }))], fam, (v) => {
    fam = v;
    syncSegmented(famSeg, v);
    render();
  });
  const metSeg = segmented<MetFilter>("Filtrar por métrica", [{ value: "all", label: "Todas" }, ...(["euclidean", "manhattan", "cosine"] as Metric[]).map((m) => ({ value: m as MetFilter, label: METRICS[m].short }))], met, (v) => {
    met = v;
    syncSegmented(metSeg, v);
    render();
  });
  const originSeg = segmented<OriginFilter>("Filtrar por origen", [{ value: "all", label: "Todo" }, { value: "bench", label: "Precalculado" }, { value: "live", label: "En vivo" }], origin, (v) => {
    origin = v;
    syncSegmented(originSeg, v);
    render();
  });
  for (const s of [famSeg, metSeg, originSeg]) s.classList.add("seg--sm");

  const clearBtn = h("button", { type: "button", class: "btn btn--secondary btn--sm", text: "Limpiar corridas de la sesión" });
  const sessionNote = h("p", { class: "cmp__session num", role: "status", "aria-live": "polite" });
  clearBtn.addEventListener("click", () => {
    clearSession();
    auditMsg = "";
  });

  const tableSlot = h("div");
  const table = h(
    "section",
    { class: "panel panel--audit", "data-component": "comparison-table", "aria-labelledby": "fig5a-title" },
    h("div", { class: "panel__head" }, h("span", { class: "panel__fig", text: "FIG. 05-A" }), h("h3", { class: "panel__title", id: "fig5a-title", text: "MLP vs KNN vs K-Means" }), h("div", { class: "panel__aside" }, clearBtn)),
    h("div", { class: "cmp__filters" }, h("span", { class: "label", text: "Algoritmo" }), famSeg, h("span", { class: "label", text: "Métrica" }), metSeg, h("span", { class: "label", text: "Origen" }), originSeg),
    sessionNote,
    h("p", { class: "label table-hint", text: "Desliza la tabla en horizontal · columna de modelo fija" }),
    tableSlot,
    h(
      "p",
      { class: "panel__note" },
      h("span", { class: "dnote" }, "A = accuracy de un clasificador supervisado. P = pureza de K-Means en test, calculada post-hoc con etiquetas: no son la misma tarea. ARI y NMI solo aplican a K-Means; el MLP no usa distancias y aparece en todos los filtros de métrica. Los modelos EN VIVO se ajustaron con la muestra elegida; los precalculados, con las 112 800 imágenes. Negrita subrayada = mejor valor de la columna entre las filas visibles."),
      h("span", { class: "dnote", text: `Tiempos: ${String(bench.protocol.timing_note ?? "")}` }),
    ),
  );

  const legend = h("div", { class: "cmp__legend", role: "group", "aria-label": "Mostrar u ocultar algoritmos en las gráficas" });
  const chartsHost = h("div", { class: "cmp__charts" });
  const charts = h(
    "section",
    { class: "panel panel--audit", "data-component": "comparison-charts", "aria-labelledby": "fig5b-title" },
    h("div", { class: "panel__head" }, h("span", { class: "panel__fig", text: "FIG. 05-B" }), h("h3", { class: "panel__title", id: "fig5b-title", text: "Gráficas comparativas" }), h("div", { class: "panel__aside" }, legend)),
    chartsHost,
    h("p", { class: "panel__note panel__note--tech" }, h("strong", { text: "Lectura. " }), "Las gráficas siguen los filtros de la tabla. Anillo bermellón = corrida en vivo de esta sesión. Pureza y accuracy comparten eje, pero miden tareas distintas; la velocidad es el tiempo de inferencia por muestra de test (KNN incluye la búsqueda exacta completa)."),
  );
  slot.replaceChildren(table, charts);

  /* ------------------------------------------------------------ filas visibles */
  const visible = (): Row[] => {
    const all = [...(origin === "live" ? [] : benchRows), ...(origin === "bench" ? [] : sessionRow())];
    return all.filter((r) => (fam === "all" || r.family === fam) && (met === "all" || r.metric === met || r.metric === null));
  };

  /* ------------------------------------------------------------ tabla */
  const COLS: { key: string; label: string; better: "max" | "min"; get: (r: Row) => number | null; fmt: (v: number) => string }[] = [
    { key: "score", label: "Accuracy · Pureza", better: "max", get: (r) => r.score, fmt: (v) => `${fixed(v * 100, 1)}%` },
    { key: "f1", label: "F1 macro", better: "max", get: (r) => r.f1, fmt: (v) => fixed(v, 3) },
    { key: "ari", label: "ARI", better: "max", get: (r) => r.ari, fmt: (v) => fixed(v, 3) },
    { key: "nmi", label: "NMI", better: "max", get: (r) => r.nmi, fmt: (v) => fixed(v, 3) },
    { key: "fit", label: "Ajuste", better: "min", get: (r) => r.fitS, fmt: seconds },
    { key: "inf", label: "Inferencia", better: "min", get: (r) => r.infS, fmt: seconds },
    { key: "size", label: "Tamaño", better: "min", get: (r) => r.size, fmt: bytes },
  ];

  async function audit(r: Row): Promise<void> {
    if (!r.pending || auditing) return;
    auditing = r.id;
    auditMsg = `Auditando ${r.name} con etiquetas (post-hoc)…`;
    render();
    try {
      const res = await auditKmeans(r.id);
      updateKmeans(r.id, { audit: res.audit });
      auditMsg = `${r.name}: pureza ${fixed(res.audit.purity_test * 100, 1)}% · ARI ${fixed(res.audit.ari_test, 3)} · NMI ${fixed(res.audit.nmi_test, 3)} (test). El entrenamiento no usó etiquetas.`;
    } catch (err) {
      auditMsg = err instanceof Error ? err.message : String(err);
    } finally {
      auditing = null;
      render();
    }
  }

  function renderTable(rows: Row[]): void {
    const best = new Map<string, number>();
    for (const c of COLS) {
      const vals = rows.map(c.get).filter((v): v is number => v !== null);
      if (vals.length) best.set(c.key, c.better === "max" ? Math.max(...vals) : Math.min(...vals));
    }
    const online = engine().status === "online";
    const body = rows.map((r) =>
      h(
        "tr",
        { class: `${r.family === "kmeans" ? "is-unsup" : "is-sup"}${r.live ? " is-live" : ""}` },
        h("th", { scope: "row", class: "model" }, h("span", { class: "model__name", text: r.name }), r.live ? h("span", { class: "tag tag--live", text: "EN VIVO" }) : null),
        h("td", {}, h("span", { class: `tag ${r.family === "kmeans" ? "tag--unsup" : "tag--sup"}`, text: r.family === "kmeans" ? "No supervisado" : "Supervisado" })),
        h("td", { class: "metric-cell num", text: r.metric ? METRICS[r.metric].short : "—" }),
        ...COLS.map((c) => {
          const v = c.get(r);
          if (v === null) {
            if (c.key === "score" && r.pending) {
              const b = h("button", { type: "button", class: "btn btn--ghost btn--sm", text: auditing === r.id ? "Auditando…" : "Auditar", disabled: !online || auditing !== null, title: online ? "Pureza, ARI y NMI post-hoc con etiquetas (el entrenamiento no las usó)" : "Requiere el motor local" });
              b.addEventListener("click", () => void audit(r));
              return h("td", { class: "is-num" }, b);
            }
            return h("td", { class: "is-num is-na", title: "No aplica o sin auditar", text: "—" });
          }
          const isBest = Math.abs(v - (best.get(c.key) ?? Number.NaN)) < 1e-12;
          const suffix = c.key === "score" ? (r.family === "kmeans" ? " P" : " A") : "";
          return h("td", { class: `is-num${isBest ? " is-best" : ""}` }, c.fmt(v), suffix ? h("span", { class: "unit", text: suffix }) : null);
        }),
      ),
    );
    tableSlot.replaceChildren(
      h(
        "div",
        { class: "table-wrap", tabindex: 0, role: "region", "aria-label": "Tabla comparativa desplazable" },
        h(
          "table",
          { class: "dtable" },
          h("caption", { class: "sr-only", text: "Comparación unificada de K-Means, KNN y MLP: precalculados y en vivo" }),
          h("thead", {}, h("tr", {}, h("th", { scope: "col", text: "Modelo" }), h("th", { scope: "col", text: "Aprendizaje" }), h("th", { scope: "col", text: "Métrica" }), ...COLS.map((c) => h("th", { scope: "col", class: "is-num", text: c.label })))),
          h("tbody", {}, ...body),
        ),
      ),
    );
    const live = sessionRuns().length;
    clearBtn.disabled = live === 0;
    sessionNote.textContent = auditMsg || (live ? `${live} corrida${live === 1 ? "" : "s"} en vivo en esta sesión (solo en memoria: recargar la página las descarta).` : "Sin corridas en vivo: ejecuta K-Means, KNN o MLP en sus módulos y aparecerán aquí.");
  }

  /* ------------------------------------------------------------ gráficas */
  const tip = h("div", { class: "ctip", role: "tooltip", hidden: true });
  chartsHost.addEventListener("pointermove", (e) => showTip(e.target as Element, e));
  chartsHost.addEventListener("pointerleave", () => (tip.hidden = true));
  chartsHost.addEventListener("focusin", (e) => showTip(e.target as Element));
  chartsHost.addEventListener("focusout", () => (tip.hidden = true));
  function showTip(el: Element, e?: PointerEvent): void {
    const t = el.closest<SVGElement>("[data-tip]");
    if (!t) {
      tip.hidden = true;
      return;
    }
    tip.textContent = t.getAttribute("data-tip") ?? "";
    tip.hidden = false;
    const host = chartsHost.getBoundingClientRect();
    const r = t.getBoundingClientRect();
    const x = (e ? e.clientX : r.left + r.width / 2) - host.left;
    const y = (e ? e.clientY : r.top) - host.top;
    tip.style.left = `${Math.min(Math.max(8, x + 12), Math.max(8, host.width - tip.offsetWidth - 8))}px`;
    tip.style.top = `${Math.max(4, y - tip.offsetHeight - 10)}px`;
  }

  const rowTip = (r: Row) =>
    `${r.name}${r.live ? " · EN VIVO" : ""}\n${r.family === "kmeans" ? "Pureza" : "Accuracy"} ${r.score === null ? "—" : `${fixed(r.score * 100, 2)}%`} · ${r.perSampleUs === null ? "inferencia —" : `${fixed(r.perSampleUs, r.perSampleUs < 10 ? 2 : 0)} µs/muestra`} · ${r.size === null ? "tamaño —" : bytes(r.size)}`;

  function famClass(r: Row): string {
    return `mk mk--${r.family}${r.live ? " is-live" : ""}`;
  }

  /** (a) Accuracy / pureza por modelo: barras horizontales ordenadas. */
  function barsScore(rows: Row[], W: number): string {
    const data = rows.filter((r) => r.score !== null && !hidden.has(r.family)).sort((a, b) => (b.score ?? 0) - (a.score ?? 0));
    const labelW = W < 480 ? 128 : 200;
    const m = { l: labelW, r: 50, t: 8, b: 26 };
    const rowH = 24;
    const H = m.t + data.length * rowH + m.b;
    const x = linScale(0, 1, m.l, W - m.r);
    let g = "";
    for (const t of [0, 0.25, 0.5, 0.75, 1]) g += `<line x1="${x(t)}" x2="${x(t)}" y1="${m.t}" y2="${H - m.b}" class="ax__grid"/><text x="${x(t)}" y="${H - m.b + 15}" text-anchor="middle" class="ax__label">${fixed(t * 100, 0)}%</text>`;
    data.forEach((r, i) => {
      const y = m.t + i * rowH;
      const name = fitLabel(shortName(r), labelW);
      g += `<g data-tip="${esc(rowTip(r))}" tabindex="0" role="img" aria-label="${esc(rowTip(r).replace("\n", ". "))}">`;
      g += `<text x="${m.l - 8}" y="${y + rowH / 2 + 3.5}" text-anchor="end" class="ax__label ax__label--row${r.live ? " is-live" : ""}">${esc(name)}</text>`;
      g += `<rect x="${m.l}" y="${y + 4}" width="${Math.max(1, x(r.score ?? 0) - m.l)}" height="${rowH - 9}" class="${famClass(r)} bar"/>`;
      g += `<text x="${W - m.r + 6}" y="${y + rowH / 2 + 3.5}" class="ax__label ax__label--val">${fixed((r.score ?? 0) * 100, 1)}%</text></g>`;
    });
    g += `<rect x="${m.l + 0.5}" y="${m.t + 0.5}" width="${W - m.r - m.l - 1}" height="${H - m.b - m.t - 1}" class="ax__frame"/>`;
    return svgWrap(g, W, H, "Accuracy o pureza en test por modelo", data.length ? data.map((r) => `${r.name}: ${fixed((r.score ?? 0) * 100, 1)}%`).join("; ") : "Sin datos");
  }

  /** (b) Trade-off velocidad de inferencia vs precisión. */
  function tradeoff(rows: Row[], W: number): string {
    const data = rows.filter((r) => r.score !== null && r.perSampleUs !== null && !hidden.has(r.family));
    const H = 280;
    const m = { l: 44, r: 14, t: 24, b: 40 };
    const xs = data.map((r) => r.perSampleUs as number);
    const lo = xs.length ? Math.min(...xs) : 1;
    const hi = xs.length ? Math.max(...xs) : 10;
    const dec = decades(Math.max(1e-3, lo), Math.max(hi, lo * 10));
    const x = logScale(dec[0], dec[dec.length - 1], m.l, W - m.r);
    const sc = data.map((r) => r.score as number);
    const y0 = sc.length ? Math.max(0, Math.floor(Math.min(...sc) * 20 - 1) / 20) : 0;
    const y = linScale(y0, 1, H - m.b, m.t);
    let g = "";
    for (const t of niceLinear(y0, 1, 4)) if (t >= y0 && t <= 1) g += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}" class="ax__grid"/><text x="${m.l - 6}" y="${y(t) + 3.5}" text-anchor="end" class="ax__label">${fixed(t * 100, 0)}%</text>`;
    for (const d of dec) {
      const lbl = d >= 1000 ? `${fixed(d / 1000, 0)} ms` : d >= 1 ? `${fixed(d, 0)} µs` : `${fixed(d, 2)} µs`;
      g += `<line x1="${x(d)}" x2="${x(d)}" y1="${H - m.b}" y2="${H - m.b + 4}" class="ax__tick"/><text x="${x(d)}" y="${H - m.b + 16}" text-anchor="middle" class="ax__label">${lbl}</text>`;
    }
    g += `<rect x="${m.l + 0.5}" y="${m.t + 0.5}" width="${W - m.r - m.l - 1}" height="${H - m.b - m.t - 1}" class="ax__frame"/>`;
    g += `<text x="${W - m.r}" y="${H - 4}" text-anchor="end" class="ax__title">INFERENCIA POR MUESTRA · ESCALA LOG →</text><text x="${m.l}" y="${m.t - 3}" class="ax__title">ACCURACY · PUREZA ↑</text>`;
    for (const r of data) {
      const px = x(r.perSampleUs as number);
      const py = y(r.score as number);
      g += `<g data-tip="${esc(rowTip(r))}" tabindex="0" role="img" aria-label="${esc(rowTip(r).replace("\n", ". "))}"><path d="${marker(SHAPE[r.family], px, py, r.live ? 6.5 : 5.5)}" class="${famClass(r)} dot"/></g>`;
    }
    return svgWrap(g, W, H, "Trade-off entre velocidad de inferencia y precisión", data.length ? data.map((r) => `${r.name}: ${fixed((r.score ?? 0) * 100, 1)}% a ${fixed(r.perSampleUs ?? 0, 2)} µs por muestra`).join("; ") : "Sin datos");
  }

  /** (c) Peso del modelo en memoria (escala log). */
  function sizes(rows: Row[], W: number): string {
    const data = rows.filter((r) => r.size !== null && !hidden.has(r.family)).sort((a, b) => (a.size ?? 0) - (b.size ?? 0));
    const labelW = W < 480 ? 128 : 200;
    const m = { l: labelW, r: 66, t: 8, b: 26 };
    const rowH = 24;
    const H = m.t + data.length * rowH + m.b;
    const vals = data.map((r) => r.size as number);
    const dec = decades(vals.length ? Math.min(...vals) / 2 : 1e3, vals.length ? Math.max(...vals) : 1e6);
    const x = logScale(dec[0], dec[dec.length - 1], m.l, W - m.r);
    let g = "";
    const every = (W - m.l - m.r) / dec.length < 56 ? 2 : 1; // evita que se pisen las etiquetas en pantallas angostas
    dec.forEach((d, i) => {
      g += `<line x1="${x(d)}" x2="${x(d)}" y1="${m.t}" y2="${H - m.b}" class="ax__grid"/>`;
      if (i % every === 0) g += `<text x="${x(d)}" y="${H - m.b + 15}" text-anchor="middle" class="ax__label">${bytes(d)}</text>`;
    });
    data.forEach((r, i) => {
      const yy = m.t + i * rowH;
      const name = fitLabel(shortName(r), labelW);
      g += `<g data-tip="${esc(rowTip(r))}" tabindex="0" role="img" aria-label="${esc(rowTip(r).replace("\n", ". "))}">`;
      g += `<text x="${m.l - 8}" y="${yy + rowH / 2 + 3.5}" text-anchor="end" class="ax__label ax__label--row${r.live ? " is-live" : ""}">${esc(name)}</text>`;
      g += `<rect x="${m.l}" y="${yy + 4}" width="${Math.max(1, x(r.size as number) - m.l)}" height="${rowH - 9}" class="${famClass(r)} bar"/>`;
      g += `<text x="${W - m.r + 6}" y="${yy + rowH / 2 + 3.5}" class="ax__label ax__label--val">${bytes(r.size as number)}</text></g>`;
    });
    g += `<rect x="${m.l + 0.5}" y="${m.t + 0.5}" width="${W - m.r - m.l - 1}" height="${H - m.b - m.t - 1}" class="ax__frame"/>`;
    return svgWrap(g, W, H, "Peso del modelo en memoria (escala logarítmica)", data.length ? data.map((r) => `${r.name}: ${bytes(r.size ?? 0)}`).join("; ") : "Sin datos");
  }

  function svgWrap(inner: string, W: number, H: number, title: string, summary: string): string {
    return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" class="chart chart--cmp" role="img" aria-label="${esc(`${title}. ${summary}`)}">${inner}</svg>`;
  }

  const figure = (id: string, title: string, sub: string, body: string) =>
    h("figure", { class: "cfig", "aria-labelledby": id }, h("figcaption", { class: "cfig__cap" }, h("span", { class: "cfig__title", id, text: title }), h("span", { class: "cfig__sub label", text: sub })), h("div", { class: "cfig__plot", html: body }));

  function renderCharts(rows: Row[]): void {
    const W = Math.max(300, Math.min(760, Math.floor(chartsHost.clientWidth || 640)));
    const wide = W >= 700;
    legend.replaceChildren(
      ...FAMILIES.map((f) => {
        const b = h("button", { type: "button", class: `chip cmp__chip${hidden.has(f) ? " is-off" : ""}`, "aria-pressed": String(!hidden.has(f)), html: `<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="${marker(SHAPE[f], 6, 6, 4)}" class="mk mk--${f}"/></svg>${FAMILY_LABEL[f]}` });
        b.addEventListener("click", () => {
          if (hidden.has(f)) hidden.delete(f);
          else hidden.add(f);
          render();
        });
        return b;
      }),
    );
    chartsHost.replaceChildren(
      figure("cfa", "Accuracy · Pureza por modelo", "mayor es mejor · test", barsScore(rows, W)),
      figure("cfb", "Velocidad vs precisión", "arriba y a la izquierda es mejor", tradeoff(rows, W)),
      figure("cfc", "Peso del modelo en memoria", "menor es mejor · escala log", sizes(rows, W)),
      tip,
    );
    chartsHost.classList.toggle("is-wide", wide);
  }

  function render(): void {
    const rows = visible();
    renderTable(rows);
    renderCharts(rows);
  }

  let raf = 0;
  let lastW = 0;
  new ResizeObserver(() => {
    const w = Math.floor(chartsHost.clientWidth);
    if (w === lastW || !w) return;
    lastW = w;
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(() => renderCharts(visible()));
  }).observe(chartsHost);

  onSession(render);
  onEngine(render);
  render();
}

