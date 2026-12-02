/**
 * FIG. 03 — "Dibuja y Agrupa".
 * Preprocesado con el protocolo de EMNIST: caja del trazo → lado mayor a 24 px
 * (margen de 2 px), centrada en 28×28, tinta = 1 sobre papel = 0, escala [0, 1].
 * La asignación es K-Means puro en JS: argmin_j ‖x − c_j‖ sobre los K centroides finales.
 */
import { h, panelHead } from "../lib/dom";
import { glyph, paintGlyph } from "../lib/glyph";
import { clusterName, clusterStyle, markerSVG } from "../lib/palette";
import { fixed } from "../lib/format";
import { project } from "../lib/project";
import { METRICS, distance } from "../lib/metrics";
import type { Metric } from "../data/types";
import { set, state, subscribe, type Probe } from "../lib/store";
import { createDrawPad } from "./drawPad";

function distances(metric: Metric, x: Float32Array, C: Float32Array, k: number, d: Float64Array): void {
  let xx = 0;
  for (let p = 0; p < 784; p++) xx += x[p] * x[p];
  const xNorm = Math.sqrt(xx);
  for (let j = 0; j < k; j++) d[j] = distance(metric, x, C, j, xNorm);
}

/** Asignación K-Means; el tiempo se promedia sobre REPS pasadas (resolución del reloj ≈ 0.1 ms). */
const REPS = 25;
function assign(metric: Metric, x: Float32Array, C: Float32Array, k: number): { top: { cluster: number; dist: number }[]; ms: number } {
  const d = new Float64Array(k);
  const t0 = performance.now();
  for (let r = 0; r < REPS; r++) distances(metric, x, C, k, d);
  const idx = Array.from({ length: k }, (_, j) => j).sort((a, b) => d[a] - d[b]);
  const ms = (performance.now() - t0) / REPS;
  return { top: idx.slice(0, 3).map((j) => ({ cluster: j, dist: d[j] })), ms };
}

export function mountDrawProbe(slot: HTMLElement): void {
  const assignBtn = h("button", { type: "button", class: "btn btn--primary", text: "Asignar cluster", disabled: true });
  const pad = createDrawPad({ id: "draw-grid", actions: [assignBtn], onInk: (x, final) => compute(x, final) });
  const { preview } = pad;
  const timing = h("span", { class: "num draw__timing", text: "— ms" });
  const result = h("div", { class: "draw__result", "aria-live": "polite" });
  const examples = h("ol", { class: "draw__examples" });
  const examplesCap = h("p", { class: "label", text: "Ejemplos reales del clúster asignado" });
  const runTag = h("span", { class: "readout num", text: "—" });
  const formulaNote = h("p", { class: "draw__formula num" });
  pad.input.append(
    h("p", { class: "panel__note", text: "Caja del trazo escalada a 24 px y centrada (protocolo EMNIST), tinta = 1, papel = 0." }),
    h("div", { class: "metric" }, h("span", { class: "label", text: "Cálculo JS" }), timing),
  );

  const panel = h(
    "section",
    { class: "panel panel--probe", "data-component": "draw-probe", "aria-labelledby": "fig3-title" },
    panelHead("FIG. 03", "Dibuja y agrupa", "fig3-title", runTag),
    h("div", { class: "draw" }, pad.pad, pad.input, h("div", { class: "draw__out" }, formulaNote, result, examplesCap, examples)),
    h("p", { class: "panel__note draw__note" }),
  );
  const note = panel.querySelector<HTMLElement>(".draw__note");
  slot.append(panel);

  /** Asignación K-Means con la entrada 28×28 del lienzo (null = lienzo vacío). */
  const compute = (x: Float32Array | null, pulse: boolean) => {
    const run = state.run;
    const sc = state.scatter;
    if (!x || !run || !sc) {
      set({ probe: null });
      return;
    }
    const { top, ms } = assign(run.metric, x, run.finalCentroids, run.meta.k);
    const probe: Probe = {
      input: x,
      xy: project(sc.meta, x),
      cluster: top[0].cluster,
      top,
      ms,
      pulseAt: pulse ? performance.now() : (state.probe?.pulseAt ?? -1e9),
    };
    set({ probe });
  };
  assignBtn.addEventListener("click", () => {
    if (state.probe) {
      set({ selected: state.probe.cluster, probe: { ...state.probe, pulseAt: performance.now() } });
    }
  });

  /* ------------------------------------------------------------ resultado */
  const renderResult = () => {
    const run = state.run;
    const probe = state.probe;
    assignBtn.disabled = !probe;
    panel.classList.toggle("has-probe", !!probe);
    if (run) {
      const info = METRICS[run.metric];
      runTag.textContent = `${run.meta.space} · ${info.short} · K=${run.meta.k}${state.live ? " · EN VIVO" : ""}`;
      formulaNote.replaceChildren(h("span", { text: `${info.algorithm} · ` }), h("span", { class: "draw__formula-expr", text: info.distance }));
      if (note)
        note.textContent =
          run.metric === "euclidean"
            ? "Distancia euclídea en 784D contra los centroides finales (uint8 / 255). En pca_50d el centroide se reconstruye a píxeles: el argmin coincide con el de 50D, salvo el recorte y la cuantización a 8 bits."
            : run.metric === "cosine"
              ? "1 − cos entre la entrada y cada centroide de Spherical K-Means. El coseno ignora la escala: un trazo grueso o fino con la misma forma da la misma distancia."
              : "Distancia L1 (suma de diferencias absolutas por píxel) contra las medianas de K-Medians. La mediana descarta píxeles poco frecuentes: los centroides son más nítidos y la L1 penaliza cada píxel de tinta fuera de lugar.";
    }
    if (!probe || !run) {
      paintGlyph(preview, new Float32Array(784));
      timing.textContent = "— ms";
      result.replaceChildren(
        h("p", { class: "label", text: "Clúster asignado" }),
        h("p", { class: "draw__placeholder", text: "Sin trazo. El resultado aparece mientras dibujas." }),
      );
      examples.replaceChildren(...Array.from({ length: 6 }, () => h("li", { class: "draw__ex is-empty" })));
      return;
    }
    paintGlyph(preview, probe.input);
    timing.textContent = probe.ms < 0.001 ? "< 0.001 ms" : `${fixed(probe.ms, 3)} ms`;
    const win = probe.cluster;
    const info = run.meta.clusters[win];
    const st = clusterStyle(win);
    const maxD = Math.max(probe.top[2].dist, info.dist_p90) * 1.05;
    result.replaceChildren(
      h("p", { class: "label", text: "Clúster asignado" }),
      h(
        "div",
        { class: "winner" },
        h("span", { class: "winner__chip", style: `border-color:${st.colorVar}`, html: markerSVG(win, 16) }),
        h("span", { class: "winner__id num", text: clusterName(win) }),
        h("span", { class: "winner__meta num", text: `d = ${fixed(probe.top[0].dist, run.metric === "cosine" ? 4 : 3)} · típico μ ${fixed(info.dist_mean, run.metric === "cosine" ? 3 : 2)} / p90 ${fixed(info.dist_p90, run.metric === "cosine" ? 3 : 2)}` }),
      ),
      h(
        "ol",
        { class: "bars", "aria-label": "Tres centroides más cercanos" },
        ...probe.top.map((t, r) =>
          h(
            "li",
            { class: `bars__row${r === 0 ? " is-win" : ""}` },
            h("span", { class: "bars__id num", html: `${markerSVG(t.cluster, 10)}${clusterName(t.cluster)}` }),
            h("span", { class: "bars__track" }, h("span", { class: "bars__fill", style: `width:${((100 * t.dist) / maxD).toFixed(1)}%` })),
            h("span", { class: "bars__v num", text: fixed(t.dist, run.metric === "cosine" ? 4 : 3) }),
          ),
        ),
      ),
    );
    examples.replaceChildren(
      ...Array.from({ length: 6 }, (_, n) => {
        const g = glyph(run.neighbors, (win * 6 + n) * 784, "glyph glyph--cell");
        g.setAttribute("role", "img");
        g.setAttribute("aria-label", `Ejemplo real ${n + 1} de ${clusterName(win)}`);
        return h("li", { class: "draw__ex" }, g);
      }),
    );
    examplesCap.textContent = `6 ejemplos reales más cercanos a ${clusterName(win)}`;
  };

  subscribe((s, changed) => {
    if (changed.has("probe")) renderResult();
    if (changed.has("run")) {
      if (pad.hasInk() && s.run) compute(pad.read(), false);
      else renderResult();
    }
  });
  renderResult();
}
