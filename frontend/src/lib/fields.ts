/** Piezas de formulario de instrumento compartidas por los módulos en vivo (DESIGN.md §8). */
import { h } from "./dom";

export function field(label: string, id: string, control: HTMLElement, cls = ""): HTMLElement {
  return h("div", { class: `field ${cls}`.trim() }, h("label", { class: "field__label label", for: id, text: label }), control);
}

/** Campo cuyo control es un grupo segmentado (se etiqueta con aria-labelledby). */
export function group(label: string, id: string, control: HTMLElement, cls = ""): HTMLElement {
  control.setAttribute("aria-labelledby", id);
  return h("div", { class: `field ${cls}`.trim() }, h("span", { class: "field__label label", id, text: label }), control);
}

export interface NumberOpts {
  id: string;
  min: number;
  max: number;
  value: number;
  step?: number | "any";
  hint: string;
}

/** Entrada numérica de 44 px con su rango en mono a la derecha. */
export function numberField(label: string, o: NumberOpts, cls = ""): { el: HTMLElement; input: HTMLInputElement } {
  const input = h("input", {
    class: "field__input num",
    id: o.id,
    type: "number",
    inputmode: o.step === "any" ? "decimal" : "numeric",
    min: o.min,
    max: o.max,
    step: o.step ?? 1,
    value: o.value,
    required: true,
    "aria-describedby": `${o.id}-hint`,
  });
  const el = field(label, o.id, h("div", { class: "field__wrap" }, input, h("span", { class: "field__hint num", id: `${o.id}-hint`, text: o.hint })), cls);
  return { el, input };
}

export interface Kpi {
  label: string;
  value: string;
  title?: string;
}

/** Rejilla de KPIs: etiqueta (micro) arriba, valor (mono) abajo (DESIGN.md §2). */
export function kpiList(items: Kpi[], cls = ""): HTMLElement {
  return h(
    "dl",
    { class: `kpis ${cls}`.trim(), "aria-live": "polite" },
    ...items.map((k) => h("div", { class: "kpi", title: k.title }, h("dt", { class: "kpi__label", text: k.label }), h("dd", { class: "kpi__value num" }, h("span", { class: "kpi__num", text: k.value })))),
  );
}
