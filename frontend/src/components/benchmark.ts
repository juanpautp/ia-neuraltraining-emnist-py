/**
 * § 2 — Auditoría supervisada (separada del laboratorio).
 * Solo consume artifacts/benchmark.json (supervised_audit_only: true). Las etiquetas
 * se usaron post-hoc en ml/benchmark_audit.py; K-Means nunca las vio.
 */
import type { Benchmark, BenchmarkModel, Metric, Space } from "../data/types";
import { loadBenchmark, loadRun } from "../data/loader";
import { h, skeleton } from "../lib/dom";
import { glyph } from "../lib/glyph";
import { clusterName, markerSVG } from "../lib/palette";
import { bytes, fixed, int, seconds } from "../lib/format";
import { METRICS } from "../lib/metrics";
import { segmented, syncSegmented } from "./header";

const CONFUSIONS: [string, string][] = [
  ["F", "f"],
  ["0", "O"],
  ["L", "1"],
  ["q", "9"],
  ["I", "1"],
];

const metricOf = (m: BenchmarkModel): Metric | null =>
  m.metric ?? (m.learning === "unsupervised" || m.id.startsWith("knn") ? "euclidean" : null);

interface Col {
  key: string;
  label: string;
  better: "max" | "min";
  get: (m: BenchmarkModel) => number | null;
  fmt: (v: number) => string;
}

const COLS: Col[] = [
  {
    key: "acc",
    label: "Accuracy · Pureza",
    better: "max",
    get: (m) => (m.learning === "supervised" ? (m.accuracy_test ?? null) : (m.audit?.purity_test ?? null)),
    fmt: (v) => `${fixed(v * 100, 1)}%`,
  },
  { key: "ari", label: "ARI", better: "max", get: (m) => m.audit?.ari_test ?? null, fmt: (v) => fixed(v, 3) },
  { key: "nmi", label: "NMI", better: "max", get: (m) => m.audit?.nmi_test ?? null, fmt: (v) => fixed(v, 3) },
  { key: "fit", label: "Ajuste", better: "min", get: (m) => m.fit_time_s, fmt: seconds },
  { key: "inf", label: "Inferencia", better: "min", get: (m) => m.inference_time_s, fmt: seconds },
  { key: "size", label: "Tamaño", better: "min", get: (m) => m.model_size_bytes, fmt: bytes },
];

type Filter = "all" | Metric;

function comparisonTable(b: Benchmark, filter: Filter): HTMLElement {
  const rows = b.models.filter((m) => filter === "all" || metricOf(m) === filter || metricOf(m) === null);
  const best = new Map<string, number>();
  for (const c of COLS) {
    const vals = rows.map(c.get).filter((v): v is number => v !== null);
    if (vals.length) best.set(c.key, c.better === "max" ? Math.max(...vals) : Math.min(...vals));
  }
  const head = h(
    "tr",
    {},
    h("th", { scope: "col", text: "Modelo" }),
    h("th", { scope: "col", text: "Aprendizaje" }),
    h("th", { scope: "col", text: "Métrica" }),
    ...COLS.map((c) => h("th", { scope: "col", class: "is-num", text: c.label })),
  );
  const body = rows.map((m) => {
    const sup = m.learning === "supervised";
    const met = metricOf(m);
    return h(
      "tr",
      { class: sup ? "is-sup" : "is-unsup" },
      h("th", { scope: "row", class: "model" }, h("span", { class: "model__name", text: m.name }), m.id === "knn_k3" || m.id === "knn_k5" ? h("span", { class: "model__note", text: "búsqueda exacta compartida K=3/K=5" }) : null),
      h("td", {}, h("span", { class: `tag ${sup ? "tag--sup" : "tag--unsup"}`, text: sup ? "Supervisado" : "No supervisado" })),
      h("td", { class: "metric-cell num", text: met ? METRICS[met].short : "—" }),
      ...COLS.map((c) => {
        const v = c.get(m);
        if (v === null) return h("td", { class: "is-num is-na", title: "No aplica a un clasificador supervisado", text: "—" });
        const isBest = Math.abs(v - (best.get(c.key) ?? Number.NaN)) < 1e-12;
        const suffix = c.key === "acc" ? (sup ? " A" : " P") : "";
        return h("td", { class: `is-num${isBest ? " is-best" : ""}` }, c.fmt(v), suffix ? h("span", { class: "unit", text: suffix }) : null);
      }),
    );
  });
  return h(
    "div",
    { class: "table-wrap", tabindex: 0, role: "region", "aria-label": "Tabla comparativa desplazable" },
    h(
      "table",
      { class: "dtable" },
      h("caption", { class: "sr-only", text: "Comparación MLP, KNN y K-Means por métrica sobre el test completo de EMNIST balanced" }),
      h("thead", {}, head),
      h("tbody", {}, ...body),
    ),
  );
}

/* ------------------------------------------------------------ comparador de métricas */
function bar(value: number, max: number, cls = ""): HTMLElement {
  return h("span", { class: "mbar__track" }, h("span", { class: `mbar__fill ${cls}`, style: `width:${Math.max(0, Math.min(100, (100 * value) / max)).toFixed(1)}%` }));
}

function knnComparator(b: Benchmark): HTMLElement {
  const knn = (["euclidean", "manhattan", "cosine"] as Metric[])
    .map((mt) => b.models.find((m) => m.family === "knn" && m.metric === mt && m.hyperparameters.k === 5) ?? (mt === "euclidean" ? b.models.find((m) => m.id === "knn_k5") : undefined))
    .filter((m): m is BenchmarkModel => !!m);
  const base = knn.find((m) => metricOf(m) === "euclidean")?.accuracy_test ?? 0;
  const top = Math.max(...knn.map((m) => m.accuracy_test ?? 0));
  return h(
    "div",
    { class: "cmp" },
    h("h4", { class: "cmp__title", text: "KNN K=5 · accuracy en test (18 800)" }),
    h(
      "ol",
      { class: "mbars" },
      ...knn.map((m) => {
        const acc = m.accuracy_test ?? 0;
        const met = metricOf(m) as Metric;
        const d = (acc - base) * 100;
        return h(
          "li",
          { class: `mbars__row${acc === top ? " is-top" : ""}` },
          h("span", { class: "mbars__k num", text: METRICS[met].long.replace(" · Spherical", "").replace(" · K-Medians", " L1") }),
          bar(acc, 1, acc === top ? "is-top" : ""),
          h("span", { class: "mbars__v num", text: `${fixed(acc * 100, 2)}%` }),
          h("span", { class: `mbars__d num${d > 0 ? " is-up" : d < 0 ? " is-down" : ""}`, text: met === "euclidean" ? "ref." : `${d > 0 ? "+" : d < 0 ? "−" : "±"}${fixed(Math.abs(d), 2)} pp` }),
        );
      }),
    ),
    h("p", { class: "panel__note", text: "Mismo K, mismo voto por mayoría y mismo train; solo cambia la distancia. Las tres búsquedas son exactas (L1 con poda ‖·‖₁ ≥ ‖·‖₂², sin aproximación)." }),
  );
}

function kmeansComparator(b: Benchmark): HTMLElement {
  const variants: { metric: Metric; label: string }[] = [
    { metric: "euclidean", label: "K-Means · L2 · media" },
    { metric: "cosine", label: "Spherical · coseno · media norm. L2" },
    { metric: "manhattan", label: "K-Medians · L1 · mediana" },
  ];
  const ks = [...new Set(b.models.filter((m) => m.family === "kmeans" || m.learning === "unsupervised").map((m) => m.k as number))].sort((a, c) => a - c);
  let k = ks.includes(47) ? 47 : ks[0];
  const slot = h("div", { class: "table-wrap", tabindex: 0, role: "region", "aria-label": "Comparación de variantes de K-Means" });
  const render = () => {
    const rows = variants
      .map((v) => ({ v, m: b.models.find((m) => m.learning === "unsupervised" && m.space === "raw_784d" && m.k === k && metricOf(m) === v.metric) }))
      .filter((r): r is { v: (typeof variants)[number]; m: BenchmarkModel } => !!r.m);
    const cols: { key: string; label: string; get: (m: BenchmarkModel) => number; fmt: (v: number) => string; better: "max" | "min" }[] = [
      { key: "p", label: "Pureza", get: (m) => m.audit?.purity_test ?? 0, fmt: (v) => `${fixed(v * 100, 1)}%`, better: "max" },
      { key: "ari", label: "ARI", get: (m) => m.audit?.ari_test ?? 0, fmt: (v) => fixed(v, 3), better: "max" },
      { key: "nmi", label: "NMI", get: (m) => m.audit?.nmi_test ?? 0, fmt: (v) => fixed(v, 3), better: "max" },
      { key: "fit", label: "Ajuste", get: (m) => m.fit_time_s, fmt: seconds, better: "min" },
      { key: "inf", label: "Inferencia", get: (m) => m.inference_time_s, fmt: seconds, better: "min" },
      { key: "it", label: "Iter.", get: (m) => m.n_iter ?? 0, fmt: (v) => String(v), better: "min" },
    ];
    const ranked = new Set(["p", "ari", "nmi", "fit", "inf"]); // las iteraciones no son una medida de calidad
    const best = new Map(cols.filter((c) => ranked.has(c.key)).map((c) => [c.key, c.better === "max" ? Math.max(...rows.map((r) => c.get(r.m))) : Math.min(...rows.map((r) => c.get(r.m)))]));
    const pmax = Math.max(...rows.map((r) => r.m.audit?.purity_test ?? 0));
    slot.replaceChildren(
      h(
        "table",
        { class: "dtable dtable--cmp" },
        h("caption", { class: "sr-only", text: `Variantes de K-Means con K=${k} sobre raw_784d (test)` }),
        h("thead", {}, h("tr", {}, h("th", { scope: "col", text: "Variante · centroide" }), ...cols.map((c) => h("th", { scope: "col", class: "is-num", text: c.label })))),
        h(
          "tbody",
          {},
          ...rows.map(({ v, m }) =>
            h(
              "tr",
              {},
              h("th", { scope: "row", class: "model" }, h("span", { class: "model__name", text: v.label }), bar(m.audit?.purity_test ?? 0, pmax || 1, "is-thin")),
              ...cols.map((c) => {
                const val = c.get(m);
                return h("td", { class: `is-num${Math.abs(val - (best.get(c.key) ?? Number.NaN)) < 1e-12 ? " is-best" : ""}`, text: c.fmt(val) });
              }),
            ),
          ),
        ),
      ),
    );
  };
  const seg = segmented("K de la comparación", ks.map((kk) => ({ value: kk, label: `K=${kk}` })), k, (kk) => {
    k = kk;
    syncSegmented(seg, kk);
    render();
  });
  seg.classList.add("seg--sm");
  render();
  return h(
    "div",
    { class: "cmp" },
    h("div", { class: "cmp__head" }, h("h4", { class: "cmp__title", text: "K-Means vs Spherical vs K-Medians · raw_784d" }), seg),
    slot,
  );
}

function confusionsTable(b: Benchmark): HTMLElement {
  const sup = b.models.filter((m) => m.learning === "supervised" && m.id !== "knn_k3");
  const short = (m: BenchmarkModel) => (m.family === "knn" || m.id.startsWith("knn") ? `KNN ${METRICS[metricOf(m) as Metric].short}` : "MLP");
  return h(
    "div",
    { class: "table-wrap", tabindex: 0, role: "region", "aria-label": "Tabla de confusiones desplazable" },
    h(
      "table",
      { class: "dtable dtable--conf" },
      h("caption", { class: "sr-only", text: "Confusiones principales en test, por modelo supervisado" }),
      h("thead", {}, h("tr", {}, h("th", { scope: "col", text: "Real → pred." }), ...sup.map((m) => h("th", { scope: "col", class: "is-num", title: m.name, text: short(m) })))),
      h(
        "tbody",
        {},
        ...CONFUSIONS.map(([t, p]) =>
          h(
            "tr",
            {},
            h("th", { scope: "row", class: "pair num" }, h("span", { class: "pair__a", text: t }), h("span", { class: "pair__arrow", "aria-label": "confundido con", text: "→" }), h("span", { class: "pair__b", text: p })),
            ...sup.map((m) => {
              const c = m.top_confusions?.find((x) => x.true === t && x.pred === p);
              if (!c) return h("td", { class: "is-num is-na", title: "fuera de las 8 confusiones principales de este modelo", text: "—" });
              return h(
                "td",
                { class: "is-num" },
                h("span", { class: "conf" }, h("span", { class: "conf__track" }, h("span", { class: "conf__fill", style: `width:${Math.min(100, c.pct_of_true_class * 2)}%` })), h("span", { class: "conf__v", text: `${fixed(c.pct_of_true_class, 1)}%` })),
                h("span", { class: "conf__n", text: `n=${int(c.count)}` }),
              );
            }),
          ),
        ),
      ),
    ),
  );
}

async function clusterCards(m: BenchmarkModel, into: HTMLElement): Promise<void> {
  into.replaceChildren(skeleton("Cargando centroides de la corrida…", "skeleton--cards"));
  const run = await loadRun(m.space as Space, m.k as number, metricOf(m) ?? "euclidean");
  const T = run.meta.bin.sections.snapshots.shape[0];
  const k = run.meta.k;
  const cards = (m.illustrative_clusters ?? []).map((c) => {
    const g = glyph(run.snapshots, ((T - 1) * k + c.cluster) * 784, "glyph glyph--cell");
    g.setAttribute("role", "img");
    g.setAttribute("aria-label", `Centroide ${clusterName(c.cluster)}`);
    const bars = c.top_classes_pct.map((t) =>
      h(
        "li",
        { class: "comp__row" },
        h("span", { class: "comp__cls num", text: t.class }),
        h("span", { class: "comp__track" }, h("span", { class: `comp__fill${c.merged_group.split("/").includes(t.class) ? " is-group" : ""}`, style: `width:${t.pct}%` })),
        h("span", { class: "comp__v num", text: `${fixed(t.pct, 1)}%` }),
      ),
    );
    return h(
      "article",
      { class: "icard" },
      h("div", { class: "icard__top" }, g, h("div", { class: "icard__id" }, h("span", { class: "icard__c num", html: `${markerSVG(c.cluster, 10)}${clusterName(c.cluster)}` }), h("span", { class: "icard__group num", text: c.merged_group }), h("span", { class: "icard__n num", text: `n=${int(c.count)} · ${fixed(c.pct_of_train, 2)}%` }))),
      h("ol", { class: "comp", "aria-label": `Composición por clase de ${clusterName(c.cluster)}` }, ...bars),
    );
  });
  into.replaceChildren(...cards);
}

export function mountBenchmark(root: HTMLElement): void {
  root.append(skeleton("Auditoría supervisada en espera"));
  let started = false;
  const start = async () => {
    if (started) return;
    started = true;
    const b = await loadBenchmark();
    const kms = b.models.filter((m) => m.learning === "unsupervised");

    /* tabla con filtro de métrica */
    const metricsPresent = (["euclidean", "manhattan", "cosine"] as Metric[]).filter((mt) => b.models.some((m) => metricOf(m) === mt));
    let filter: Filter = "all";
    const tableSlot = h("div");
    const renderTable = () => tableSlot.replaceChildren(comparisonTable(b, filter));
    const filterSeg = segmented<Filter>(
      "Filtrar la tabla por métrica",
      [{ value: "all", label: "Todas" }, ...metricsPresent.map((mt) => ({ value: mt as Filter, label: METRICS[mt].short }))],
      filter,
      (f) => {
        filter = f;
        syncSegmented(filterSeg, f);
        renderTable();
      },
    );
    filterSeg.classList.add("seg--sm");
    renderTable();

    /* clústeres ilustrativos: variante + K */
    const variants = [
      { value: "euclidean|raw_784d", label: "L2 · raw" },
      { value: "euclidean|pca_50d", label: "L2 · pca" },
      { value: "cosine|raw_784d", label: "Coseno" },
      { value: "manhattan|raw_784d", label: "L1" },
    ].filter((v) => kms.some((m) => `${metricOf(m)}|${m.space}` === v.value));
    const kOpts = [...new Set(kms.map((m) => m.k as number))].sort((a, c) => a - c);
    let variant = variants[0].value;
    let kSel = kOpts[0];
    const cardsSlot = h("div", { class: "icards", "aria-live": "polite" });
    const caption = h("p", { class: "panel__note" });
    const showModel = () => {
      const m = kms.find((x) => `${metricOf(x)}|${x.space}` === variant && x.k === kSel) ?? kms[0];
      caption.textContent = `${m.name} · pureza test ${fixed((m.audit?.purity_test ?? 0) * 100, 1)}% · ARI ${fixed(m.audit?.ari_test ?? 0, 3)}. Los 8 clústeres se eligieron por mezclar clases visualmente parecidas.`;
      clusterCards(m, cardsSlot).catch(() => cardsSlot.replaceChildren(h("p", { class: "error", text: "No se pudo cargar la corrida." })));
    };
    const varSeg = segmented("Variante de K-Means auditada", variants, variant, (v) => {
      variant = v;
      syncSegmented(varSeg, v);
      showModel();
    });
    const kSeg = segmented("K de la corrida auditada", kOpts.map((kk) => ({ value: kk, label: `K=${kk}` })), kSel, (kk) => {
      kSel = kk;
      syncSegmented(kSeg, kk);
      showModel();
    });
    varSeg.classList.add("seg--sm");
    kSeg.classList.add("seg--sm");

    const note = String(b.protocol.kmeans_metric_note ?? "");
    root.replaceChildren(
      h(
        "div",
        { class: "audit__banner" },
        h("span", { class: "audit__rule-label", text: "Referencia supervisada — no se usa en K-Means" }),
        h("span", { class: "audit__flag num", text: `supervised_audit_only: ${String(b.supervised_audit_only)}` }),
      ),
      h(
        "div",
        { class: "section-head" },
        h("span", { class: "section-head__num", text: "§ 2" }),
        h("h2", { class: "section-head__title", id: "audit-title", text: "Auditoría supervisada" }),
        h("p", { class: "section-head__note", html: `Etiquetas <span class="num">y</span> leídas solo por <span class="num">${b.governance.labels_read_only_by}</span>, después del ajuste` }),
      ),
      h(
        "div",
        { class: "govern" },
        h("p", { class: "label", text: "Gobernanza de etiquetas" }),
        h("p", { class: "govern__text", text: b.governance.statement }),
        h(
          "dl",
          { class: "govern__facts" },
          h("div", {}, h("dt", { class: "label", text: "K-Means entrenado con y" }), h("dd", { class: "num", text: String(b.governance.kmeans_trained_with_labels) })),
          h("div", {}, h("dt", { class: "label", text: "Evaluación" }), h("dd", { class: "num", text: `test completo · ${int(b.dataset.n_test)}` })),
          h("div", {}, h("dt", { class: "label", text: "Clases" }), h("dd", { class: "num", text: `${b.dataset.n_classes} · ${b.dataset.split}` })),
          h("div", {}, h("dt", { class: "label", text: "Hiperparámetros sobre test" }), h("dd", { class: "num", text: String(b.protocol.hyperparameters_tuned_on_test) })),
        ),
      ),
      h(
        "section",
        { class: "panel panel--audit", "aria-labelledby": "fig5-title" },
        h("div", { class: "panel__head" }, h("span", { class: "panel__fig", text: "FIG. 05" }), h("h3", { class: "panel__title", id: "fig5-title", text: "MLP vs KNN vs K-Means" }), h("div", { class: "panel__aside" }, h("span", { class: "label", text: "Métrica" }), filterSeg)),
        h("p", { class: "label table-hint", text: "Desliza la tabla en horizontal · columna de modelo fija" }),
        tableSlot,
        h(
          "p",
          { class: "panel__note" },
          h("span", { class: "dnote" }, "A = accuracy de un clasificador supervisado. P = pureza de K-Means en test: fracción de muestras que pertenecen a la clase mayoritaria de su clúster, calculada post-hoc. No son la misma tarea. ARI y NMI solo aplican a particiones de K-Means. El MLP no usa distancias y aparece en todos los filtros como referencia. Negrita subrayada = mejor valor de la columna entre las filas visibles."),
          h("span", { class: "dnote", text: `Tiempos: ${String(b.protocol.timing_note ?? "")}` }),
        ),
      ),
      h(
        "section",
        { class: "panel panel--audit", "aria-labelledby": "fig6-title" },
        h("div", { class: "panel__head" }, h("span", { class: "panel__fig", text: "FIG. 06" }), h("h3", { class: "panel__title", id: "fig6-title", text: "Comparador de métricas" })),
        h("div", { class: "cmp-grid" }, knnComparator(b), kmeansComparator(b)),
        h(
          "p",
          { class: "panel__note panel__note--tech" },
          h("strong", { text: "Nota técnica. " }),
          note ||
            "En K-Means la distancia y el centroide van juntos: la media minimiza Σ‖x−c‖₂², la media normalizada L2 maximiza Σ x̂·ĉ y la mediana por coordenada minimiza Σ‖x−c‖₁.",
          " En KNN, en cambio, no hay centroide: cambiar la métrica solo cambia quiénes son los vecinos.",
        ),
      ),
      h(
        "div",
        { class: "audit-grid" },
        h(
          "section",
          { class: "panel", "aria-labelledby": "fig7-title" },
          h("div", { class: "panel__head" }, h("span", { class: "panel__fig", text: "FIG. 07" }), h("h3", { class: "panel__title", id: "fig7-title", text: "Confusiones principales" })),
          confusionsTable(b),
          h("p", { class: "panel__note", text: `% de la clase real que el modelo asigna a la otra (test); KNN con K=5. ${b.dataset.note}` }),
        ),
        h(
          "section",
          { class: "panel", "aria-labelledby": "fig8-title" },
          h("div", { class: "panel__head" }, h("span", { class: "panel__fig", text: "FIG. 08" }), h("h3", { class: "panel__title", id: "fig8-title", text: "Clústeres ilustrativos" })),
          h("div", { class: "icards__controls" }, varSeg, kSeg),
          caption,
          cardsSlot,
          h("p", { class: "panel__note", text: "Centroide final de la corrida (sin etiquetas). Composición por clase calculada después con y_train; resaltadas las clases del grupo fusionado." }),
        ),
      ),
    );
    showModel();
  };

  // Carga perezosa: el benchmark y sus .bin se piden al acercarse a la sección.
  const io = new IntersectionObserver(
    (entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        io.disconnect();
        start().catch((err: unknown) => {
          root.replaceChildren(h("p", { class: "error", text: `No se pudo cargar benchmark.json: ${String(err)}` }));
        });
      }
    },
    { rootMargin: "600px 0px" },
  );
  io.observe(root);
}
