/**
 * § 2 — Auditoría supervisada (separada del laboratorio).
 * Solo consume artifacts/benchmark.json (supervised_audit_only: true). Las etiquetas
 * se usaron post-hoc en ml/benchmark_audit.py; K-Means nunca las vio.
 */
import type { Benchmark, BenchmarkModel, Space } from "../data/types";
import { loadBenchmark, loadRun } from "../data/loader";
import { h, skeleton } from "../lib/dom";
import { glyph } from "../lib/glyph";
import { clusterName, markerSVG } from "../lib/palette";
import { bytes, fixed, int, seconds } from "../lib/format";
import { segmented, syncSegmented } from "./header";

const CONFUSIONS: [string, string][] = [
  ["F", "f"],
  ["0", "O"],
  ["L", "1"],
  ["q", "9"],
  ["I", "1"],
];

interface Col {
  key: string;
  label: string;
  unit?: string;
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
  { key: "inf", label: "Inferencia", unit: "test", better: "min", get: (m) => m.inference_time_s, fmt: seconds },
  { key: "size", label: "Tamaño", better: "min", get: (m) => m.model_size_bytes, fmt: bytes },
];

function comparisonTable(b: Benchmark): HTMLElement {
  const best = new Map<string, number>();
  for (const c of COLS) {
    const vals = b.models.map(c.get).filter((v): v is number => v !== null);
    best.set(c.key, c.better === "max" ? Math.max(...vals) : Math.min(...vals));
  }
  const head = h(
    "tr",
    {},
    h("th", { scope: "col", text: "Modelo" }),
    h("th", { scope: "col", text: "Aprendizaje" }),
    ...COLS.map((c) => h("th", { scope: "col", class: "is-num", text: c.label })),
  );
  const rows = b.models.map((m) => {
    const sup = m.learning === "supervised";
    return h(
      "tr",
      { class: sup ? "is-sup" : "is-unsup" },
      h("th", { scope: "row", class: "model" }, h("span", { class: "model__name", text: m.name }), m.inference_note ? h("span", { class: "model__note", text: "búsqueda exacta compartida K=3/K=5" }) : null),
      h("td", {}, h("span", { class: `tag ${sup ? "tag--sup" : "tag--unsup"}`, text: sup ? "Supervisado" : "No supervisado" })),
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
      h("caption", { class: "sr-only", text: "Comparación MLP, KNN y K-Means sobre el test completo de EMNIST balanced" }),
      h("thead", {}, head),
      h("tbody", {}, ...rows),
    ),
  );
}

function confusionsTable(b: Benchmark): HTMLElement {
  const sup = b.models.filter((m) => m.learning === "supervised");
  const short = (m: BenchmarkModel) => m.name.replace(" (euclidiana)", "").replace(/ 784→256→47$/, "");
  return h(
    "div",
    { class: "table-wrap", tabindex: 0, role: "region", "aria-label": "Tabla de confusiones desplazable" },
    h(
    "table",
    { class: "dtable dtable--conf" },
    h("caption", { class: "sr-only", text: "Confusiones principales en test, por modelo supervisado" }),
    h("thead", {}, h("tr", {}, h("th", { scope: "col", text: "Real → predicho" }), ...sup.map((m) => h("th", { scope: "col", class: "is-num", title: m.name, text: short(m) })))),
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
            if (!c) return h("td", { class: "is-num is-na", text: "—" });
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
  const run = await loadRun(m.space as Space, m.k as number);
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
    const cardsSlot = h("div", { class: "icards", "aria-live": "polite" });
    const caption = h("p", { class: "panel__note" });
    let current = kms[0];
    const showModel = (id: string) => {
      const m = kms.find((x) => x.id === id) ?? kms[0];
      current = m;
      syncSegmented(seg, m.id);
      caption.textContent = `${m.name} · pureza test ${fixed((m.audit?.purity_test ?? 0) * 100, 1)}% · ARI ${fixed(m.audit?.ari_test ?? 0, 3)}. Los 8 clústeres se eligieron por mezclar clases visualmente parecidas (≥ 45% del clúster en el grupo, ≥ 10% por clase).`;
      clusterCards(m, cardsSlot).catch(() => cardsSlot.replaceChildren(h("p", { class: "error", text: "No se pudo cargar la corrida." })));
    };
    const seg = segmented(
      "Corrida de K-Means auditada",
      kms.map((m) => ({ value: m.id, label: `K=${m.k} · ${m.space}` })),
      current.id,
      showModel,
    );
    seg.classList.add("seg--sm", "seg--wrap");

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
        h("div", { class: "panel__head" }, h("span", { class: "panel__fig", text: "FIG. 05" }), h("h3", { class: "panel__title", id: "fig5-title", text: "MLP vs KNN vs K-Means" })),
        h("p", { class: "label table-hint", text: "Desliza la tabla en horizontal · columna de modelo fija" }),
        comparisonTable(b),
        h(
          "p",
          { class: "panel__note" },
          h("span", { class: "dnote" }, "A = accuracy de un clasificador supervisado. P = pureza de K-Means en test: fracción de muestras que pertenecen a la clase mayoritaria de su clúster, calculada post-hoc. No son la misma tarea: la pureza mide cuánto se parecen los clústeres a las clases, no es un clasificador entrenado. ARI y NMI solo aplican a particiones de K-Means. Negrita subrayada = mejor valor de la columna."),
          h("span", { class: "dnote", text: `Tiempos: ${String(b.protocol.timing_note ?? "")}` }),
        ),
      ),
      h(
        "div",
        { class: "audit-grid" },
        h(
          "section",
          { class: "panel", "aria-labelledby": "fig6-title" },
          h("div", { class: "panel__head" }, h("span", { class: "panel__fig", text: "FIG. 06" }), h("h3", { class: "panel__title", id: "fig6-title", text: "Confusiones principales" })),
          confusionsTable(b),
          h("p", { class: "panel__note", text: `% de la clase real que el modelo asigna a la otra (test). ${b.dataset.note}` }),
        ),
        h(
          "section",
          { class: "panel", "aria-labelledby": "fig7-title" },
          h("div", { class: "panel__head" }, h("span", { class: "panel__fig", text: "FIG. 07" }), h("h3", { class: "panel__title", id: "fig7-title", text: "Clústeres ilustrativos" }), h("div", { class: "panel__aside" }, seg)),
          caption,
          cardsSlot,
          h("p", { class: "panel__note", text: "Centroide final de la corrida (sin etiquetas). Composición por clase calculada después con y_train; resaltadas las clases del grupo fusionado." }),
        ),
      ),
    );
    showModel(current.id);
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
