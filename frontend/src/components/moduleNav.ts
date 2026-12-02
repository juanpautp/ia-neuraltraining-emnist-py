/**
 * Barra de navegación de instrumento (FIG. 00-A): los 4 módulos por hash (#/kmeans, #/knn, #/mlp,
 * #/comparativa) y el indicador del motor local. Vive dentro de la cabecera `.instrument`.
 */
import { engine, onEngine } from "../data/engine";
import { h } from "../lib/dom";
import { pad2 } from "../lib/format";
import { ROUTES, routeHref, type Route } from "../lib/router";

export interface ModuleNav {
  setActive: (route: Route) => void;
}

export function mountModuleNav(header: HTMLElement): ModuleNav {
  const links = ROUTES.map((r, i) =>
    h("a", { class: "modnav__link", href: routeHref(r.id), "data-route": r.id, title: r.title }, h("span", { class: "modnav__num num", text: pad2(i + 1) }), h("span", { class: "modnav__label", text: r.label })),
  );
  const dot = h("span", { class: "engine__dot", "aria-hidden": "true" });
  const text = h("span", { class: "engine__text", text: "MOTOR LOCAL: …" });
  const status = h("p", { class: "engine label", "data-component": "engine-status", role: "status", "data-engine": "unknown" }, dot, text);

  const nav = h(
    "nav",
    { class: "modnav", "data-component": "module-nav", "aria-label": "Módulos del laboratorio" },
    h(
      "div",
      { class: "modnav__inner" },
      h("p", { class: "modnav__brand" }, h("span", { class: "instrument__mark", "aria-hidden": "true" }), h("span", { class: "instrument__title", text: "Banco de ensayo" })),
      h("div", { class: "modnav__links" }, ...links),
      status,
    ),
  );
  header.prepend(nav);

  const renderStatus = () => {
    const { status: st, busy } = engine();
    const kind = busy > 0 ? "running" : st;
    status.dataset.engine = kind;
    text.textContent = kind === "running" ? "MOTOR LOCAL: EJECUTANDO" : kind === "online" ? "MOTOR LOCAL: ACTIVO" : kind === "offline" ? "MOTOR LOCAL: OFFLINE (MODO ARTEFACTOS)" : "MOTOR LOCAL: …";
  };
  onEngine(renderStatus);
  renderStatus();

  return {
    setActive: (route) => {
      for (const a of links) {
        if (a.dataset.route === route) a.setAttribute("aria-current", "page");
        else a.removeAttribute("aria-current");
      }
      header.dataset.route = route;
    },
  };
}
