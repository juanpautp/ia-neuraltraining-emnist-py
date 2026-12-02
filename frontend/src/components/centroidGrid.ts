/** FIG. 02 — Grilla de centroides 28×28 sincronizada con el reproductor. */
import { glyphCanvas, paintGlyph } from "../lib/glyph";
import { h, panelHead } from "../lib/dom";
import { clusterName, clusterStyle, markerSVG } from "../lib/palette";
import { fixed, int, pad2 } from "../lib/format";
import { set, snapshotIndex, state, subscribe } from "../lib/store";

export function mountCentroidGrid(slot: HTMLElement): void {
  const status = h("span", { class: "readout num", text: "—" });
  const list = h("div", { class: "cgrid", role: "listbox", "aria-label": "Centroides del clúster", "aria-orientation": "horizontal" });
  const scroller = h("div", { class: "cgrid-scroll" }, list);
  const panel = h(
    "section",
    { class: "panel panel--grid", "data-component": "centroid-grid", "aria-labelledby": "fig2-title" },
    panelHead("FIG. 02", "Centroides 28×28", "fig2-title", status),
    scroller,
    h("p", { class: "panel__note", text: "Clic o Enter abre la inspección. Flechas para recorrer. n y % son de la asignación final." }),
  );
  slot.append(panel);

  let cells: HTMLButtonElement[] = [];
  let canvases: HTMLCanvasElement[] = [];
  let shownRun = "";
  let shownSnap = -1;
  let focusIdx = 0;

  const build = () => {
    const run = state.run;
    list.replaceChildren();
    cells = [];
    canvases = [];
    if (!run) return;
    const k = run.meta.k;
    scroller.classList.toggle("is-scroll", k > 24);
    for (let i = 0; i < k; i++) {
      const info = run.meta.clusters[i];
      const st = clusterStyle(i);
      const cv = glyphCanvas("glyph glyph--cell");
      const cell = h(
        "button",
        {
          type: "button",
          class: "ccell",
          role: "option",
          "aria-selected": "false",
          tabindex: i === 0 ? 0 : -1,
          "data-cluster": i,
          "aria-label": `${clusterName(i)}: ${int(info.count)} muestras, ${fixed(info.pct, 1)} por ciento`,
        },
        cv,
        h("span", { class: "ccell__bar", style: `background:${st.colorVar}` }),
        h(
          "span",
          { class: "ccell__foot num" },
          h("span", { class: "ccell__id", html: `${markerSVG(i, 10)}${clusterName(i)}` }),
          h("span", { class: "ccell__pct", text: `${fixed(info.pct, 1)}%` }),
          h("span", { class: "ccell__n", text: `n=${int(info.count)}` }),
        ),
      );
      cell.addEventListener("click", () => {
        focusIdx = i;
        set({ selected: state.selected === i ? null : i });
      });
      cell.addEventListener("focus", () => (focusIdx = i));
      list.append(cell);
      cells.push(cell);
      canvases.push(cv);
    }
    shownSnap = -1;
    focusIdx = 0;
  };

  const paint = () => {
    const run = state.run;
    if (!run) return;
    const k = run.meta.k;
    const s = snapshotIndex(run, state.iter);
    if (s === shownSnap) return;
    const base = s * k * 784;
    const prevBase = shownSnap >= 0 ? shownSnap * k * 784 : -1;
    for (let i = 0; i < k; i++) {
      paintGlyph(canvases[i], run.snapshots, base + i * 784);
      if (prevBase >= 0) {
        let diff = 0;
        const a = base + i * 784;
        const b = prevBase + i * 784;
        for (let p = 0; p < 784; p++) diff += Math.abs(run.snapshots[a + p] - run.snapshots[b + p]);
        if (diff / 784 > 0.5) {
          const c = cells[i];
          c.classList.remove("is-changed");
          void c.offsetWidth;
          c.classList.add("is-changed");
        }
      }
    }
    shownSnap = s;
    const snap = run.meta.snapshots[s];
    status.textContent = `SNAPSHOT ITER ${pad2(snap.iter)} · K=${k}`;
  };

  const syncSelection = () => {
    cells.forEach((c, i) => {
      const on = state.selected === i;
      c.setAttribute("aria-selected", String(on));
      c.classList.toggle("is-dim", state.isolated.size > 0 && !state.isolated.has(i));
    });
  };

  list.addEventListener("keydown", (e) => {
    if (!cells.length) return;
    const cols = Math.max(1, cells.filter((c) => c.offsetTop === cells[0].offsetTop).length);
    let j = focusIdx;
    if (e.key === "ArrowRight") j++;
    else if (e.key === "ArrowLeft") j--;
    else if (e.key === "ArrowDown") j += cols;
    else if (e.key === "ArrowUp") j -= cols;
    else if (e.key === "Home") j = 0;
    else if (e.key === "End") j = cells.length - 1;
    else return;
    e.preventDefault();
    j = Math.max(0, Math.min(cells.length - 1, j));
    cells[focusIdx].tabIndex = -1;
    cells[j].tabIndex = 0;
    cells[j].focus();
    focusIdx = j;
  });

  subscribe((s, changed) => {
    if (changed.has("run") && s.run && s.run.meta.id !== shownRun) {
      shownRun = s.run.meta.id;
      build();
      paint();
      syncSelection();
    }
    if (changed.has("iter")) paint();
    if (changed.has("selected") || changed.has("isolated")) syncSelection();
    if (changed.has("loading")) panel.classList.toggle("is-loading", s.loading);
  });
}

/** Devuelve el botón de una celda (para devolver el foco al cerrar el inspector). */
export function cellFor(i: number): HTMLButtonElement | null {
  return document.querySelector<HTMLButtonElement>(`.ccell[data-cluster="${i}"]`);
}
