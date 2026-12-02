/**
 * FIG. 00-B — "Ejecutar en vivo" (Fase 6).
 * Entrena K-Means en el motor local (backend/server.py) con los parámetros del formulario y
 * muestra cada iteración a medida que llega por SSE. Al terminar entrega la corrida a main.ts,
 * que la inyecta en centroid-grid, scatter-2d, iteration-player y draw-probe.
 *
 * Sin backend el panel permanece oculto y solo se ve el indicador `engine-status`; el resto de la
 * app trabaja con artifacts/ como siempre.
 */
import { LIVE_DEFAULTS, LIVE_SAMPLE_SIZES, probeEngine, runLive, type LiveHealth, type LiveParams, type LiveResult } from "../data/live";
import type { Metric, Space } from "../data/types";
import { h, panelHead } from "../lib/dom";
import { int, pad2, sci, seconds, signedPct } from "../lib/format";
import { METRICS, METRIC_ORDER } from "../lib/metrics";
import { state, subscribe } from "../lib/store";
import { segmented, syncSegmented } from "./header";

export interface LiveRunnerHandlers {
  onResult: (result: LiveResult) => void;
  onBack: () => void;
}

const SPACE_HINT: Record<Space, string> = {
  raw_784d: "píxeles crudos, 784 dimensiones",
  pca_50d: "proyección PCA de 50 componentes (solo euclidiana)",
};

type Phase = "offline" | "idle" | "running";

export function mountLiveRunner(statusSlot: HTMLElement, panelSlot: HTMLElement, handlers: LiveRunnerHandlers): void {
  /* ------------------------------------------------------------ indicador del motor */
  const dot = h("span", { class: "engine__dot", "aria-hidden": "true" });
  const statusText = h("span", { class: "engine__text", text: "MOTOR LOCAL: …" });
  const status = h("p", { class: "engine label", "data-component": "engine-status", role: "status", "data-engine": "unknown" }, dot, statusText);
  statusSlot.append(status);

  /* ------------------------------------------------------------ formulario */
  const params: LiveParams = { ...LIVE_DEFAULTS };
  let health: LiveHealth | null = null;
  let phase: Phase = "offline";
  let abort: AbortController | null = null;

  const field = (label: string, id: string, control: HTMLElement, cls = "") =>
    h("div", { class: `field ${cls}`.trim() }, h("label", { class: "field__label label", for: id, text: label }), control);
  const group = (label: string, id: string, control: HTMLElement, cls = "") => {
    control.setAttribute("aria-labelledby", id);
    return h("div", { class: `field ${cls}`.trim() }, h("span", { class: "field__label label", id, text: label }), control);
  };
  const number = (id: string, min: number, max: number, value: number, hint: string) =>
    h("input", { class: "field__input num", id, type: "number", inputmode: "numeric", min, max, step: 1, value, required: true, "aria-describedby": hint });

  const kIn = number("live-k", 2, 80, params.k, "live-k-hint");
  const iterIn = number("live-iter", 5, 100, params.max_iter, "live-iter-hint");
  const seedIn = number("live-seed", 0, 2147483647, params.seed, "live-seed-hint");

  const metricSeg = segmented<Metric>(
    "Métrica de distancia (en vivo)",
    METRIC_ORDER.map((m) => ({ value: m, label: METRICS[m].short, title: `${METRICS[m].long} · ${METRICS[m].algorithm}` })),
    params.metric,
    (m) => {
      params.metric = m;
      if (m !== "euclidean") params.space = "raw_784d";
      syncForm();
    },
  );
  const spaceSeg = segmented<Space>(
    "Espacio de agrupamiento (en vivo)",
    (["raw_784d", "pca_50d"] as Space[]).map((s) => ({ value: s, label: s, title: SPACE_HINT[s] })),
    params.space,
    (s) => {
      params.space = s;
      syncForm();
    },
  );
  const sampleSeg = segmented<number>(
    "Tamaño de la muestra de ajuste",
    LIVE_SAMPLE_SIZES.map((n) => ({ value: n, label: int(n), title: n >= 112800 ? "EMNIST balanced completo" : `${int(n)} imágenes aleatorias de X_train` })),
    params.sample_size,
    (n) => {
      params.sample_size = n;
      syncForm();
    },
  );
  metricSeg.classList.add("seg--sm");
  spaceSeg.classList.add("seg--sm");
  sampleSeg.classList.add("seg--sm");

  const runBtn = h("button", { type: "submit", class: "btn btn--primary live__run", text: "Ejecutar K-Means" });
  const stopBtn = h("button", { type: "button", class: "btn btn--secondary live__stop", text: "Detener", hidden: true });
  const backBtn = h("button", { type: "button", class: "btn btn--ghost live__back", text: "Volver a precalculados", disabled: true });
  const message = h("p", { class: "live__msg", role: "status", "aria-live": "polite" });

  const form = h(
    "form",
    { class: "live__form", novalidate: true, "aria-label": "Parámetros de la corrida en vivo" },
    h(
      "div",
      { class: "live__fields" },
      field("K", "live-k", h("div", { class: "field__wrap" }, kIn, h("span", { class: "field__hint num", id: "live-k-hint", text: "2–80" })), "field--k"),
      group("Métrica", "live-lbl-metric", metricSeg, "field--metric"),
      group("Espacio", "live-lbl-space", spaceSeg, "field--space"),
      field("Iter. máx.", "live-iter", h("div", { class: "field__wrap" }, iterIn, h("span", { class: "field__hint num", id: "live-iter-hint", text: "5–100" })), "field--iter"),
      field("Semilla", "live-seed", h("div", { class: "field__wrap" }, seedIn, h("span", { class: "field__hint num", id: "live-seed-hint", text: "entero" })), "field--seed"),
      group("Muestra (puntos)", "live-lbl-sample", sampleSeg, "field--sample"),
    ),
    h("div", { class: "live__actions" }, runBtn, stopBtn, backBtn, message),
  );

  /* ------------------------------------------------------------ progreso */
  const barFill = h("div", { class: "progress__fill" });
  const bar = h("div", { class: "progress", role: "progressbar", "aria-label": "Progreso de la corrida", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": 0 }, barFill);
  const rIter = h("span", { class: "read__v num", text: "—" });
  const rInertia = h("span", { class: "read__v num", text: "—" });
  const rDelta = h("span", { class: "read__v num", text: "—" });
  const rChanged = h("span", { class: "read__v num", text: "—" });
  const rTime = h("span", { class: "read__v num", text: "—" });
  const stamp = h("span", { class: "stamp num is-off", text: "Convergido", "aria-hidden": "true" });
  const read = (label: string, v: HTMLElement) => h("div", { class: "read" }, h("span", { class: "read__k", text: label }), v);
  const spark = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  spark.setAttribute("class", "spark");
  spark.setAttribute("viewBox", "0 0 120 32");
  spark.setAttribute("role", "img");
  spark.setAttribute("aria-label", "Inercia por iteración de la corrida en vivo");
  const progress = h(
    "div",
    { class: "live__progress", "aria-live": "off" },
    bar,
    h("div", { class: "live__readout" }, read("Iter", rIter), read("Inercia", rInertia), read("Δ", rDelta), read("Cambios", rChanged), read("Tiempo", rTime), spark, stamp),
  );

  const readout = h("span", { class: "readout num", text: "" });
  const panel = h(
    "section",
    { class: "panel panel--live", "data-component": "live-runner", "aria-labelledby": "fig0b-title", hidden: true },
    panelHead("FIG. 00-B", "Ejecutar en vivo", "fig0b-title", readout),
    form,
    progress,
    h("p", { class: "panel__note live__note" }, h("strong", { text: "Sin etiquetas. " }), "El motor local ajusta ml/kmeans_scratch.py solo con X_train; el resultado reemplaza los paneles del laboratorio. Manhattan (K-Medians) cuesta O(n·k·784) por iteración: con 10 000–30 000 puntos termina en pocos segundos."),
  );
  panelSlot.append(panel);

  /* ------------------------------------------------------------ estado visual */
  const setStatus = (kind: "unknown" | "online" | "offline" | "running") => {
    status.dataset.engine = kind;
    statusText.textContent =
      kind === "online" ? "MOTOR LOCAL: ACTIVO" : kind === "running" ? "MOTOR LOCAL: EJECUTANDO" : kind === "offline" ? "MOTOR LOCAL: OFFLINE (MODO ARTEFACTOS)" : "MOTOR LOCAL: …";
  };

  const syncForm = () => {
    const running = phase === "running";
    syncSegmented(metricSeg, params.metric);
    syncSegmented(spaceSeg, params.space, new Set(params.metric === "euclidean" ? [] : ["pca_50d"]));
    syncSegmented(sampleSeg, params.sample_size);
    for (const b of form.querySelectorAll<HTMLButtonElement>(".seg__opt")) if (running) b.disabled = true;
    for (const i of [kIn, iterIn, seedIn]) i.disabled = running;
    runBtn.disabled = running;
    stopBtn.hidden = !running;
    backBtn.disabled = running || !state.live;
    panel.classList.toggle("is-running", running);
    readout.textContent = health ? `n_train=${int(health.n_train)} · sin etiquetas` : "";
  };

  const resetProgress = () => {
    barFill.style.width = "0%";
    bar.setAttribute("aria-valuenow", "0");
    for (const el of [rIter, rInertia, rDelta, rChanged, rTime]) el.textContent = "—";
    rDelta.classList.remove("is-ok");
    stamp.classList.add("is-off");
    spark.replaceChildren();
  };

  // TS estrecha `phase` tras las guardas de `execute`; el estado real puede cambiar durante el await
  const currentPhase = (): Phase => phase;
  const setPhase = (next: Phase) => {
    phase = next;
    panel.hidden = next === "offline";
    setStatus(next === "offline" ? "offline" : next === "running" ? "running" : "online");
    syncForm();
  };

  const say = (text: string, kind: "" | "ok" | "error" = "") => {
    message.textContent = text;
    message.className = `live__msg${kind ? ` is-${kind}` : ""}`;
  };

  /* ------------------------------------------------------------ validación */
  const readParams = (): LiveParams | string => {
    const lim = health?.limits;
    const k = Number(kIn.value);
    const it = Number(iterIn.value);
    const seed = Number(seedIn.value);
    const [kLo, kHi] = lim?.k ?? [2, 80];
    const [iLo, iHi] = lim?.max_iter ?? [5, 100];
    if (!Number.isInteger(k) || k < kLo || k > kHi) return `K debe ser un entero entre ${kLo} y ${kHi}.`;
    if (!Number.isInteger(it) || it < iLo || it > iHi) return `Iteraciones máx. debe ser un entero entre ${iLo} y ${iHi}.`;
    if (!Number.isInteger(seed) || seed < 0 || seed > 2147483647) return "La semilla debe ser un entero entre 0 y 2 147 483 647.";
    return { ...params, k, max_iter: it, seed };
  };

  /* ------------------------------------------------------------ ejecución */
  const hist: number[] = [];
  const drawSpark = () => {
    if (hist.length < 2) return;
    const lo = Math.min(...hist);
    const hi = Math.max(...hist);
    const n = hist.length - 1;
    const px = (i: number) => 2 + (116 * i) / n;
    const py = (v: number) => 3 + 26 * (1 - (v - lo) / Math.max(1e-9, hi - lo));
    const d = hist.map((v, i) => `${i ? "L" : "M"}${px(i).toFixed(1)} ${py(v).toFixed(1)}`).join("");
    spark.innerHTML = `<path d="${d}" class="spark__line"/><circle r="2.5" class="spark__dot" cx="${px(n).toFixed(1)}" cy="${py(hist[n]).toFixed(1)}"/>`;
  };

  async function execute(): Promise<void> {
    if (phase !== "idle") return;
    const p = readParams();
    if (typeof p === "string") {
      say(p, "error");
      return;
    }
    Object.assign(params, p);
    resetProgress();
    hist.length = 0;
    say("");
    abort = new AbortController();
    setPhase("running");
    let maxIter: number = p.max_iter;
    try {
      const result = await runLive(
        p,
        {
          onStart: (s) => {
            maxIter = s.max_iter;
            say(`${s.algorithm} · n=${int(s.n_fit)} · K=${s.k}`);
          },
          onIter: (it) => {
            const pctDone = it.converged ? 100 : (100 * it.iter) / maxIter;
            barFill.style.width = `${pctDone}%`;
            bar.setAttribute("aria-valuenow", String(Math.round(pctDone)));
            rIter.textContent = `${pad2(it.iter)}/${pad2(maxIter)}`;
            rInertia.textContent = sci(it.inertia);
            rDelta.textContent = signedPct(it.delta);
            rDelta.classList.toggle("is-ok", it.delta !== null && it.delta < 0);
            rChanged.textContent = int(it.changed);
            rTime.textContent = seconds(it.elapsed_s);
            hist.push(it.inertia);
            drawSpark();
          },
          onPhase: (label) => say(`${label}…`),
        },
        abort.signal,
      );
      barFill.style.width = "100%";
      stamp.classList.toggle("is-off", !result.run.meta.metrics.converged);
      rTime.textContent = seconds(result.elapsedS);
      const m = result.run.meta.metrics;
      say(`Corrida ${result.run.meta.id} · ${m.converged ? "convergió" : "alcanzó max_iter"} en ${m.n_iter} iteraciones · ${seconds(result.elapsedS)}. Mostrada en el laboratorio.`, "ok");
      handlers.onResult(result);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") say("Corrida detenida. El laboratorio conserva la vista anterior.");
      else {
        say(err instanceof Error ? err.message : String(err), "error");
        void refreshHealth(); // si el motor cayó, vuelve al modo artefactos
      }
    } finally {
      abort = null;
      if (currentPhase() === "running") setPhase("idle");
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    void execute();
  });
  stopBtn.addEventListener("click", () => abort?.abort());
  backBtn.addEventListener("click", () => {
    handlers.onBack();
    say("Mostrando las corridas precalculadas de artifacts/.");
  });

  /* ------------------------------------------------------------ sondeo del motor */
  async function refreshHealth(): Promise<void> {
    if (phase === "running") return;
    const hlth = await probeEngine();
    health = hlth;
    if (hlth) {
      if (phase === "offline") setPhase("idle");
      else syncForm();
    } else {
      if (phase !== "offline") say("");
      setPhase("offline");
    }
  }

  setPhase("offline");
  setStatus("unknown");
  void refreshHealth();
  // al volver a la pestaña (p. ej. tras levantar el backend en otra terminal) se vuelve a consultar
  window.addEventListener("focus", () => void refreshHealth());
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) void refreshHealth();
  });
  subscribe((_, changed) => {
    if (changed.has("live")) syncForm();
  });
}
