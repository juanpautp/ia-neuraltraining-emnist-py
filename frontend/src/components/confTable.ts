/** Tabla de confusiones principales (real → predicho) de un modelo supervisado. */
import type { Confusion } from "../data/supervised";
import { h } from "../lib/dom";
import { fixed, int } from "../lib/format";

export function confTable(rows: Confusion[], caption: string): HTMLElement {
  if (!rows.length) return h("p", { class: "panel__note", text: "Sin confusiones en la muestra evaluada." });
  const max = Math.max(...rows.map((r) => r.pct_of_true_class), 1);
  return h(
    "div",
    { class: "table-wrap", tabindex: 0, role: "region", "aria-label": "Tabla de confusiones principales" },
    h(
      "table",
      { class: "dtable dtable--conf2" },
      h("caption", { class: "sr-only", text: caption }),
      h("thead", {}, h("tr", {}, h("th", { scope: "col", text: "Real → pred." }), h("th", { scope: "col", class: "is-num", text: "Casos" }), h("th", { scope: "col", class: "is-num", text: "% de la clase real" }))),
      h(
        "tbody",
        {},
        ...rows.map((r) =>
          h(
            "tr",
            {},
            h("th", { scope: "row", class: "pair num" }, h("span", { class: "pair__a", text: r.true }), h("span", { class: "pair__arrow", "aria-label": "confundido con", text: "→" }), h("span", { class: "pair__b", text: r.pred })),
            h("td", { class: "is-num", text: int(r.count) }),
            h("td", { class: "is-num" }, h("span", { class: "conf" }, h("span", { class: "conf__track" }, h("span", { class: "conf__fill", style: `width:${((100 * r.pct_of_true_class) / max).toFixed(1)}%` })), h("span", { class: "conf__v", text: `${fixed(r.pct_of_true_class, 1)}%` }))),
          ),
        ),
      ),
    ),
  );
}
