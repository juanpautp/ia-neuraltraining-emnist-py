/** FIG. 00 — Cabecera de instrumento: selector de K, espacio y KPIs no supervisados. */
import type { Manifest, Space } from "../data/types";
import { fixed, int, sci } from "../lib/format";
import { h } from "../lib/dom";
import { state, subscribe } from "../lib/store";

export interface HeaderHandlers {
  onSelect: (space: Space, k: number) => void;
}

const SPACE_LABEL: Record<Space, string> = { raw_784d: "raw_784d", pca_50d: "pca_50d" };
const SPACE_HINT: Record<Space, string> = {
  raw_784d: "píxeles crudos, 784 dimensiones",
  pca_50d: "proyección PCA de 50 componentes",
};

/** Grupo segmentado accesible (radiogroup con flechas). */
export function segmented<T extends string | number>(
  name: string,
  options: { value: T; label: string; title?: string }[],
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
      tabindex: o.value === current ? 0 : -1,
      title: o.title,
      "data-value": String(o.value),
      text: o.label,
    });
    b.addEventListener("click", () => onChange(o.value));
    b.addEventListener("keydown", (e) => {
      const i = buttons.indexOf(b);
      let j = -1;
      if (e.key === "ArrowRight" || e.key === "ArrowDown") j = (i + 1) % buttons.length;
      if (e.key === "ArrowLeft" || e.key === "ArrowUp") j = (i - 1 + buttons.length) % buttons.length;
      if (j >= 0) {
        e.preventDefault();
        buttons[j].focus();
        onChange(options[j].value);
      }
    });
    group.append(b);
    return b;
  });
  return group;
}

export function syncSegmented(group: HTMLElement, value: string | number): void {
  for (const b of group.querySelectorAll<HTMLButtonElement>(".seg__opt")) {
    const on = b.dataset.value === String(value);
    b.setAttribute("aria-checked", String(on));
    b.tabIndex = on ? 0 : -1;
  }
}

function kpi(label: string, id: string, unit = ""): HTMLElement {
  return h(
    "div",
    { class: "kpi" },
    h("dt", { class: "kpi__label", text: label }),
    h("dd", { class: "kpi__value num", id }, h("span", { class: "kpi__num", text: "—" }), unit ? h("span", { class: "kpi__unit", text: unit }) : null),
  );
}

export function mountHeader(root: HTMLElement, manifest: Manifest, handlers: HeaderHandlers): void {
  const kSeg = segmented(
    "Número de clústeres K",
    manifest.config.ks.map((k) => ({ value: k, label: String(k) })),
    state.k,
    (k) => handlers.onSelect(state.space, k),
  );
  const spaceSeg = segmented(
    "Espacio de agrupamiento",
    manifest.config.spaces.map((s) => ({ value: s, label: SPACE_LABEL[s], title: SPACE_HINT[s] })),
    state.space,
    (s) => handlers.onSelect(s, state.k),
  );

  const kpis = h(
    "dl",
    { class: "instrument__kpis", "aria-live": "polite" },
    kpi("Inercia 784D", "kpi-inertia"),
    kpi("Silhouette", "kpi-sil"),
    kpi("Davies-Bouldin", "kpi-db"),
    kpi("Iteraciones", "kpi-iter"),
  );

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
          h("span", { class: "instrument__sub label", text: `K-Means · ${manifest.dataset}` }),
        ),
      ),
      h(
        "div",
        { class: "instrument__controls" },
        h("div", { class: "control" }, h("span", { class: "control__label label", id: "lbl-k", text: "K" }), kSeg),
        h("div", { class: "control" }, h("span", { class: "control__label label", text: "Espacio" }), spaceSeg),
      ),
      kpis,
    ),
  );
  kSeg.setAttribute("aria-labelledby", "lbl-k");

  const setKpi = (id: string, value: string, title?: string) => {
    const el = root.querySelector<HTMLElement>(`#${id} .kpi__num`);
    if (!el) return;
    el.textContent = value;
    if (title) el.parentElement?.setAttribute("title", title);
  };

  const render = () => {
    syncSegmented(kSeg, state.k);
    syncSegmented(spaceSeg, state.space);
    root.classList.toggle("is-loading", state.loading);
    const entry = manifest.runs.find((r) => r.space === state.space && r.k === state.k);
    if (!entry) return;
    const m = entry.metrics;
    setKpi("kpi-inertia", sci(m.inertia_784d), `${int(m.inertia_784d)} (Σ‖x − c‖² en píxeles)`);
    setKpi("kpi-sil", fixed(m.silhouette, 4), `muestra de ${int(m.silhouette_sample_size)} puntos; mayor es mejor`);
    setKpi("kpi-db", fixed(m.davies_bouldin, 3), "menor es mejor");
    setKpi("kpi-iter", `${m.n_iter}${m.converged ? "" : "+"}`, m.converged ? "convergió" : "alcanzó max_iter");
  };
  render();
  subscribe((_, changed) => {
    if (changed.has("k") || changed.has("space") || changed.has("loading")) render();
  });
}
