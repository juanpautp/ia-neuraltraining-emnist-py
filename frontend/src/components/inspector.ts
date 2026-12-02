/** FIG. 02-A — Panel lateral de inspección de un centroide. */
import { glyph } from "../lib/glyph";
import { h } from "../lib/dom";
import { clusterName, clusterStyle, markerSVG } from "../lib/palette";
import { fixed, int } from "../lib/format";
import { set, snapshotIndex, state, subscribe } from "../lib/store";
import { cellFor } from "./centroidGrid";
import type { RunData } from "../data/types";

function histogram(run: RunData, i: number): SVGSVGElement {
  const info = run.meta.clusters[i];
  const edges = run.meta.hist_edges;
  const W = 320;
  const H = 142;
  const m = { l: 8, r: 8, t: 20, b: 26 };
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  const max = Math.max(1, ...info.hist);
  const x0 = edges[0];
  const x1 = edges[edges.length - 1];
  const sx = (v: number) => m.l + ((v - x0) / (x1 - x0)) * iw;
  const bw = iw / info.hist.length;
  let bars = "";
  info.hist.forEach((c, b) => {
    const bh = (c / max) * ih;
    bars += `<rect x="${(m.l + b * bw + 0.5).toFixed(1)}" y="${(m.t + ih - bh).toFixed(1)}" width="${(bw - 1).toFixed(1)}" height="${bh.toFixed(1)}" class="hist__bar"/>`;
  });
  const marks = [
    { v: info.dist_mean, label: "μ" },
    { v: info.dist_p90, label: "p90" },
  ]
    .map(
      (mk) =>
        `<line x1="${sx(mk.v).toFixed(1)}" x2="${sx(mk.v).toFixed(1)}" y1="${m.t - 6}" y2="${m.t + ih}" class="hist__mark"/>` +
        `<text x="${sx(mk.v).toFixed(1)}" y="${m.t - 9}" text-anchor="${mk.label === "μ" ? "end" : "start"}" class="hist__marklabel">${mk.label === "μ" ? "μ " : " p90"}</text>`,
    )
    .join("");
  const ticks = [0, 4, 8, 12, 16]
    .map((b) => {
      const v = edges[b];
      return `<line x1="${sx(v)}" x2="${sx(v)}" y1="${m.t + ih}" y2="${m.t + ih + 4}" class="hist__tick"/><text x="${sx(v)}" y="${H - 8}" class="hist__ticklabel" text-anchor="${b === 0 ? "start" : b === 16 ? "end" : "middle"}">${fixed(v, 1)}</text>`;
    })
    .join("");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "hist");
  svg.setAttribute("role", "img");
  svg.setAttribute(
    "aria-label",
    `Histograma de distancias al centroide ${clusterName(i)}: media ${fixed(info.dist_mean, 2)}, percentil 90 ${fixed(info.dist_p90, 2)}`,
  );
  svg.innerHTML = `<line x1="${m.l}" x2="${W - m.r}" y1="${m.t + ih}" y2="${m.t + ih}" class="hist__axis"/>${bars}${marks}${ticks}`;
  return svg;
}

export function mountInspector(root: HTMLElement): void {
  let lastFocus: HTMLElement | null = null;

  const close = () => set({ selected: null });

  const render = () => {
    const run = state.run;
    const i = state.selected;
    if (!run || i === null || i >= run.meta.k) {
      root.classList.remove("is-open");
      root.hidden = true;
      root.replaceChildren();
      return;
    }
    const info = run.meta.clusters[i];
    const k = run.meta.k;
    const st = clusterStyle(i);
    const snap = snapshotIndex(run, state.iter);
    const iterLabel = run.meta.snapshots[snap].iter;

    const closeBtn = h("button", { type: "button", class: "btn btn--ghost btn--sm", "aria-label": "Cerrar inspección (Esc)", text: "Cerrar" });
    closeBtn.addEventListener("click", close);
    const prev = h("button", { type: "button", class: "btn btn--ghost btn--sm num", "aria-label": `Clúster anterior ${clusterName((i - 1 + k) % k)}`, text: `‹ ${clusterName((i - 1 + k) % k)}` });
    const next = h("button", { type: "button", class: "btn btn--ghost btn--sm num", "aria-label": `Clúster siguiente ${clusterName((i + 1) % k)}`, text: `${clusterName((i + 1) % k)} ›` });
    prev.addEventListener("click", () => set({ selected: (i - 1 + k) % k }));
    next.addEventListener("click", () => set({ selected: (i + 1) % k }));

    const big = glyph(run.snapshots, (snap * k + i) * 784, "glyph glyph--big");
    big.setAttribute("role", "img");
    big.setAttribute("aria-label", `Centroide ${clusterName(i)} en la iteración ${iterLabel}`);

    const neigh = h("ol", { class: "neighbors" });
    for (let n = 0; n < 6; n++) {
      const g = glyph(run.neighbors, (i * 6 + n) * 784, "glyph glyph--cell");
      g.setAttribute("role", "img");
      g.setAttribute("aria-label", `Muestra real ${n + 1}, índice ${info.neighbors_idx[n]}`);
      neigh.append(
        h("li", { class: "neighbors__item" }, g, h("span", { class: "neighbors__cap num", text: `${n + 1} · #${int(info.neighbors_idx[n])}` })),
      );
    }

    const metric = (label: string, value: string, unit = "") =>
      h("div", { class: "metric" }, h("dt", { class: "label", text: label }), h("dd", { class: "metric__value num" }, value, unit ? h("span", { class: "metric__unit", text: ` ${unit}` }) : null));

    root.replaceChildren(
      h(
        "div",
        { class: "inspector__head" },
        h("span", { class: "panel__fig", text: "FIG. 02-A" }),
        h("h2", { class: "inspector__title", id: "inspector-title", tabindex: -1, html: `${markerSVG(i, 14)}<span>Centroide ${clusterName(i)}</span>` }),
        closeBtn,
      ),
      h("div", { class: "inspector__bar", style: `background:${st.colorVar}` }),
      h(
        "div",
        { class: "inspector__body" },
        h(
          "div",
          { class: "inspector__hero" },
          big,
          h(
            "dl",
            { class: "metrics" },
            metric("Muestras", int(info.count)),
            metric("Del train", fixed(info.pct, 2), "%"),
            metric("Dispersión RMS", fixed(info.dispersion_rms, 3)),
            metric("Dist. media", fixed(info.dist_mean, 3)),
            metric("Dist. p90", fixed(info.dist_p90, 3)),
          ),
        ),
        h("p", { class: "label inspector__cap", text: `Imagen del snapshot de la iteración ${iterLabel}` }),
        h("h3", { class: "inspector__sub", text: "Distancias al centroide" }),
        histogram(run, i),
        h("p", {
          class: "panel__note",
          text: `${run.metric === "euclidean" ? "Distancia euclídea" : run.metric === "cosine" ? "Distancia 1 − cos" : "Distancia L1"} en el espacio de agrupamiento; 16 intervalos compartidos por todos los clústeres.`,
        }),
        h("h3", { class: "inspector__sub", text: "6 caracteres reales más cercanos" }),
        neigh,
        h("p", { class: "panel__note", text: "Se marcan como anillos numerados en el mapa 2D (FIG. 01), proyectados con la misma PCA." }),
        h("div", { class: "inspector__nav" }, prev, next),
      ),
    );
    const wasOpen = !root.hidden;
    root.hidden = false;
    if (!wasOpen) {
      lastFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      requestAnimationFrame(() => root.classList.add("is-open"));
      root.querySelector<HTMLElement>("#inspector-title")?.focus({ preventScroll: true });
    } else {
      root.classList.add("is-open");
    }
  };

  root.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.stopPropagation();
      const sel = state.selected;
      close();
      (sel !== null ? cellFor(sel) : lastFocus)?.focus({ preventScroll: true });
    }
  });

  let lastSnap = -1;
  subscribe((s, changed) => {
    if (changed.has("selected") || changed.has("run")) {
      lastSnap = s.run ? snapshotIndex(s.run, s.iter) : -1;
      render();
    } else if (changed.has("iter") && s.run && s.selected !== null) {
      const snap = snapshotIndex(s.run, s.iter);
      if (snap !== lastSnap) {
        lastSnap = snap;
        render();
      }
    }
  });
}
