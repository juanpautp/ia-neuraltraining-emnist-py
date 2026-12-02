/**
 * FIG. 00 — Cabecera de instrumento: K, espacio, métrica (con su fórmula) y KPIs no supervisados.
 * Cada control es hijo directo de la rejilla de la cabecera (el grupo usa display: contents),
 * así desktop, laptop y móvil reordenan sin duplicar DOM.
 */
import type { Manifest, Metric, Space } from "../data/types";
import { runMetric } from "../data/loader";
import { fixed, int, sci } from "../lib/format";
import { h } from "../lib/dom";
import { METRICS, METRIC_ORDER } from "../lib/metrics";
import { state, subscribe } from "../lib/store";

export interface HeaderHandlers {
  onSelect: (space: Space, k: number, metric: Metric) => void;
}

const SPACE_HINT: Record<Space, string> = {
  raw_784d: "píxeles crudos, 784 dimensiones",
  pca_50d: "proyección PCA de 50 componentes",
};

export interface SegOption<T> {
  value: T;
  label: string;
  /** HTML opcional (p. ej. etiqueta larga/corta); `label` sigue siendo el nombre accesible. */
  html?: string;
  title?: string;
}

/** Grupo segmentado accesible (radiogroup con flechas; omite opciones deshabilitadas). */
export function segmented<T extends string | number>(
  name: string,
  options: SegOption<T>[],
  current: T,
  onChange: (v: T) => void,
): HTMLElement {
  const group = h("div", { class: "seg", role: "radiogroup", "aria-label": name });
  const buttons = options.map((o) => {
    const b = h("button", {
      type: "button",
      class: "seg__opt",
      role: "radio",
      "aria-checked": String(o.value === current),
      "aria-label": o.html ? o.label : undefined,
      tabindex: o.value === current ? 0 : -1,
      title: o.title,
      "data-value": String(o.value),
      html: o.html,
      text: o.html ? undefined : o.label,
    });
    b.addEventListener("click", () => {
      if (!b.disabled) onChange(o.value);
    });
    b.addEventListener("keydown", (e) => {
      const step = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
      if (!step) return;
      e.preventDefault();
      let j = buttons.indexOf(b);
      for (let n = 0; n < buttons.length; n++) {
        j = (j + step + buttons.length) % buttons.length;
        if (!buttons[j].disabled) break;
      }
      buttons[j].focus();
      onChange(options[j].value);
    });
    group.append(b);
    return b;
  });
  return group;
}

export function syncSegmented(group: HTMLElement, value: string | number, disabled: Set<string> = new Set()): void {
  const opts = [...group.querySelectorAll<HTMLButtonElement>(".seg__opt")];
  for (const b of opts) {
    const on = b.dataset.value === String(value);
    b.setAttribute("aria-checked", String(on));
    b.tabIndex = on ? 0 : -1;
    b.disabled = disabled.has(b.dataset.value ?? "");
  }
  // sin opción marcada (p. ej. K=15 de una corrida en vivo): el grupo conserva una parada de tabulador
  if (!opts.some((b) => b.tabIndex === 0)) {
    const first = opts.find((b) => !b.disabled);
    if (first) first.tabIndex = 0;
  }
}

function kpi(label: string, id: string): HTMLElement {
  return h(
    "div",
    { class: "kpi" },
    h("dt", { class: "kpi__label", text: label }),
    h("dd", { class: "kpi__value num", id }, h("span", { class: "kpi__num", text: "—" })),
  );
}

export function mountHeader(root: HTMLElement, manifest: Manifest, handlers: HeaderHandlers): void {
  const metricsAvail = METRIC_ORDER.filter((m) => manifest.runs.some((r) => runMetric(r) === m));
  const spacesFor = (m: Metric) => new Set(manifest.runs.filter((r) => runMetric(r) === m).map((r) => r.space));
  const ksFor = (m: Metric, s: Space) => new Set(manifest.runs.filter((r) => runMetric(r) === m && r.space === s).map((r) => r.k));

  const kSeg = segmented(
    "Número de clústeres K",
    manifest.config.ks.map((k) => ({ value: k, label: String(k) })),
    state.k,
    (k) => handlers.onSelect(state.space, k, state.metric),
  );
  const spaceSeg = segmented(
    "Espacio de agrupamiento",
    manifest.config.spaces.map((s) => ({ value: s, label: s, title: SPACE_HINT[s] })),
    state.space,
    (s) => handlers.onSelect(s, state.k, state.metric),
  );
  const metricSeg = segmented(
    "Métrica de distancia",
    metricsAvail.map((m) => ({
      value: m,
      label: `${METRICS[m].long} (${METRICS[m].algorithm})`,
      html: (() => {
        const [base, suffix] = METRICS[m].long.split(" · ");
        return `<span class="seg__long">${base}${suffix ? `<span class="seg__suffix"> · ${suffix}</span>` : ""}</span><span class="seg__short">${METRICS[m].short}</span>`;
      })(),
      title: `${METRICS[m].algorithm} · centroide = ${METRICS[m].updateName}`,
    })),
    state.metric,
    (m) => {
      const space = spacesFor(m).has(state.space) ? state.space : "raw_784d";
      handlers.onSelect(space, state.k, m);
    },
  );
  metricSeg.classList.add("seg--metric");

  // Visor técnico de la fórmula activa. En móvil es un desplegable (cerrado por defecto).
  const fDist = h("code", { class: "formula__expr" });
  const fUpd = h("code", { class: "formula__expr" });
  const fAlgo = h("span", { class: "formula__algo" });
  const formula = h(
    "details",
    { class: "formula" },
    h("summary", { class: "formula__toggle", "aria-label": "Fórmula de la métrica activa" }, h("span", { class: "formula__f", text: "ƒ" }), h("span", { class: "formula__toggle-label", text: "Fórmula" })),
    h(
      "div",
      { class: "formula__body", "aria-live": "polite" },
      fAlgo,
      h("div", { class: "formula__row" }, h("span", { class: "formula__k", text: "Distancia" }), fDist),
      h("div", { class: "formula__row" }, h("span", { class: "formula__k", text: "Centroide" }), fUpd),
    ),
  );
  const desktopFormula = window.matchMedia("(min-width: 640px)");
  const syncOpen = () => {
    formula.open = desktopFormula.matches;
  };
  syncOpen();
  desktopFormula.addEventListener("change", syncOpen);
  formula.addEventListener("toggle", () => root.classList.toggle("has-formula-open", formula.open && !desktopFormula.matches));

  const subtitle = h("span", { class: "instrument__sub label", text: `K-Means · ${manifest.dataset}` });
  const kpis = h(
    "dl",
    { class: "instrument__kpis", "aria-live": "polite" },
    kpi("Inercia 784D", "kpi-inertia"),
    kpi("Silhouette", "kpi-sil"),
    kpi("Davies-Bouldin", "kpi-db"),
    kpi("Iteraciones", "kpi-iter"),
  );

  const control = (cls: string, label: string, id: string, seg: HTMLElement) => {
    seg.setAttribute("aria-labelledby", id);
    return h("div", { class: `control ${cls}` }, h("span", { class: "control__label label", id, text: label }), seg);
  };

  root.append(
    h(
      "div",
      { class: "instrument__inner" },
      h(
        "div",
        { class: "instrument__id" },
        h("span", { class: "instrument__mark", "aria-hidden": "true" }),
        h(
          "p",
          { class: "instrument__name" },
          h("span", { class: "instrument__title", text: "Banco de ensayo" }),
          subtitle,
        ),
      ),
      h(
        "div",
        { class: "instrument__controls", role: "group", "aria-label": "Controles del experimento" },
        control("control--k", "K", "lbl-k", kSeg),
        control("control--space", "Espacio", "lbl-space", spaceSeg),
        control("control--metric", "Métrica", "lbl-metric", metricSeg),
      ),
      formula,
      kpis,
    ),
  );

  const setKpi = (id: string, value: string, title?: string) => {
    const el = root.querySelector<HTMLElement>(`#${id} .kpi__num`);
    if (!el) return;
    el.textContent = value;
    if (title) el.parentElement?.setAttribute("title", title);
  };

  const render = () => {
    syncSegmented(kSeg, state.k, new Set(manifest.config.ks.filter((k) => !ksFor(state.metric, state.space).has(k)).map(String)));
    syncSegmented(spaceSeg, state.space, new Set(manifest.config.spaces.filter((s) => !spacesFor(state.metric).has(s))));
    syncSegmented(metricSeg, state.metric);
    const info = METRICS[state.metric];
    fAlgo.textContent = `${info.algorithm} · ${info.updateName}`;
    fDist.textContent = info.distance;
    fUpd.textContent = info.update;
    root.classList.toggle("is-loading", state.loading);
    const live = state.live && state.run ? state.run.meta : null;
    root.classList.toggle("is-live", !!live);
    subtitle.textContent = live ? `K-Means · corrida en vivo · n=${int(live.live?.n_fit ?? 0)}` : `K-Means · ${manifest.dataset}`;
    const entry = manifest.runs.find((r) => r.space === state.space && r.k === state.k && runMetric(r) === state.metric);
    const m = live ? live.metrics : entry?.metrics;
    if (!m) return;
    const dist = state.metric === "euclidean" ? "euclídea" : state.metric === "cosine" ? "1 − cos" : "L1";
    const scope = live ? `; suma sobre la muestra de ajuste (${int(m.n_fit ?? 0)} puntos)` : "";
    setKpi("kpi-inertia", sci(m.inertia_784d), `${int(m.inertia_784d)} (Σ‖x − c‖² en píxeles${live ? "" : ", comparable entre métricas"})${scope}`);
    setKpi("kpi-sil", fixed(m.silhouette, 4), `distancia ${dist}; muestra de ${int(m.silhouette_sample_size)} puntos; mayor es mejor`);
    setKpi("kpi-db", fixed(m.davies_bouldin, 3), `distancia ${dist}; menor es mejor`);
    setKpi("kpi-iter", `${m.n_iter}${m.converged ? "" : "+"}`, m.converged ? "convergió" : "alcanzó max_iter");
  };
  render();
  subscribe((_, changed) => {
    if (changed.has("k") || changed.has("space") || changed.has("metric") || changed.has("loading") || changed.has("live") || changed.has("run")) render();
  });
}
