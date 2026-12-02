/**
 * Módulo 03 · MLP (supervisado). FIG. 12 «MLP en vivo» (curva de aprendizaje por época) y
 * FIG. 13 «Dibuja y clasifica» (Top-5 softmax). El entrenamiento corre en backend/supervised_engine.py
 * y llega por SSE: cada época trae `train_loss`, `val_loss` y `val_acc` (validación = 10 % retenido del
 * pool de train; el test solo se evalúa al terminar). Sin motor local se muestra la referencia de
 * artifacts/benchmark.json (MLP 784→256→47) y el lienzo queda desactivado.
 */
import { beginJob, engine, onEngine, refreshEngine } from "../data/engine";
import { loadBenchmark } from "../data/loader";
import { predictMlp, runMlp, type EpochRow, type MlpPrediction, type SupModel } from "../data/supervised";
import type { BenchmarkModel } from "../data/types";
import { esc, linScale, niceLinear } from "../lib/charts";
import { h, panelHead } from "../lib/dom";
import { group, kpiList, numberField } from "../lib/fields";
import { bytes, fixed, int, pad2, seconds } from "../lib/format";
import { addRun } from "../lib/session";
import { confTable } from "./confTable";
import { createDrawPad } from "./drawPad";
import { segmented, syncSegmented } from "./header";

const HIDDEN = [64, 128, 256, 512];
const BATCH = [64, 128, 256, 512];
const TRAIN_SIZES = [20000, 50000, 112800];

/** Curva de aprendizaje: pérdida (eje izquierdo) y accuracy de validación (eje derecho) por época. */
/** Con miles de épocas el SVG se submuestrea (≤ MAX_POINTS puntos, siempre con la primera y la última). */
const MAX_POINTS = 300;
export function sampleRows(rows: EpochRow[], max = MAX_POINTS): EpochRow[] {
  if (rows.length <= max) return rows;
  const out: EpochRow[] = [];
  for (let i = 0; i < max; i++) out.push(rows[Math.round((i * (rows.length - 1)) / (max - 1))]);
  return out;
}

function curveSVG(all: EpochRow[], total: number): string {
  const rows = sampleRows(all);
  const W = 640;
  const H = 260;
  const m = { l: 48, r: 48, t: 16, b: 36 };
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  const x = linScale(1, Math.max(2, total), m.l, m.l + iw);
  const losses = rows.flatMap((r) => [r.train_loss, r.val_loss]);
  const lmax = rows.length ? Math.max(...losses) * 1.05 : 4;
  const lmin = rows.length ? Math.max(0, Math.min(...losses) * 0.9) : 0;
  const yL = linScale(lmin, lmax, m.t + ih, m.t);
  const accLo = rows.length ? Math.max(0, Math.floor(Math.min(...rows.map((r) => r.val_acc)) * 10 - 1) / 10) : 0;
  const yA = linScale(accLo, 1, m.t + ih, m.t);
  let g = "";
  for (const t of niceLinear(lmin, lmax, 4)) {
    if (t < lmin || t > lmax) continue;
    g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${yL(t)}" y2="${yL(t)}" class="ax__grid"/><text x="${m.l - 6}" y="${yL(t) + 3.5}" text-anchor="end" class="ax__label">${fixed(t, 2)}</text>`;
  }
  for (const t of niceLinear(accLo, 1, 4)) {
    if (t < accLo || t > 1) continue;
    g += `<text x="${m.l + iw + 6}" y="${yA(t) + 3.5}" class="ax__label ax__label--r">${fixed(t * 100, 0)}%</text>`;
  }
  const step = Math.max(1, Math.ceil(total / 10));
  for (let e = 1; e <= total; e += step) {
    g += `<line x1="${x(e)}" x2="${x(e)}" y1="${m.t + ih}" y2="${m.t + ih + 4}" class="ax__tick"/><text x="${x(e)}" y="${m.t + ih + 16}" text-anchor="middle" class="ax__label">${e}</text>`;
  }
  g += `<rect x="${m.l + 0.5}" y="${m.t + 0.5}" width="${iw - 1}" height="${ih - 1}" class="ax__frame"/>`;
  g += `<text x="${m.l + iw}" y="${H - 4}" text-anchor="end" class="ax__title">ÉPOCA</text>`;
  g += `<text x="${m.l}" y="${m.t - 4}" class="ax__title">LOSS</text><text x="${m.l + iw}" y="${m.t - 4}" text-anchor="end" class="ax__title">VAL ACC</text>`;
  const path = (get: (r: EpochRow) => number, sy: (v: number) => number, cls: string) =>
    rows.length ? `<path d="${rows.map((r, i) => `${i ? "L" : "M"}${x(r.epoch).toFixed(1)} ${sy(get(r)).toFixed(1)}`).join("")}" class="line ${cls}"/>` : "";
  g += path((r) => r.val_loss, yL, "line--val");
  g += path((r) => r.train_loss, yL, "line--loss");
  g += path((r) => r.val_acc, yA, "line--acc");
  const last = rows[rows.length - 1];
  if (last) {
    g += `<circle cx="${x(last.epoch)}" cy="${yL(last.train_loss)}" r="3.5" class="pt pt--loss"/><circle cx="${x(last.epoch)}" cy="${yA(last.val_acc)}" r="3.5" class="pt pt--acc"/>`;
  }
  const label = last
    ? `Curva de aprendizaje${all.length > rows.length ? ` (${rows.length} de ${all.length} épocas)` : ""}: época ${last.epoch} de ${total}, pérdida de entrenamiento ${fixed(last.train_loss, 3)}, accuracy de validación ${fixed(last.val_acc * 100, 1)} por ciento.`
    : "Curva de aprendizaje vacía: aparece al entrenar.";
  const table = rows.length
    ? `<div class="sr-only"><table><caption>Pérdida y accuracy por época</caption><thead><tr><th>Época</th><th>Loss entrenamiento</th><th>Loss validación</th><th>Accuracy validación</th></tr></thead><tbody>${rows
        .map((r) => `<tr><td>${r.epoch}</td><td>${fixed(r.train_loss, 4)}</td><td>${fixed(r.val_loss, 4)}</td><td>${fixed(r.val_acc, 4)}</td></tr>`)
        .join("")}</tbody></table></div>`
    : "";
  return `<svg viewBox="0 0 ${W} ${H}" class="chart chart--curve" role="img" aria-label="${esc(label)}">${g}</svg>${table}`;
}

const fromBenchmark = (m: BenchmarkModel) => ({
  live: false,
  name: m.name,
  accuracy: m.accuracy_test ?? 0,
  f1: m.macro_f1_test ?? 0,
  fitS: m.fit_time_s,
  infS: m.inference_time_s,
  perQueryMs: (1000 * m.inference_time_s) / m.n_test_evaluated,
  size: m.model_size_bytes,
  params: Number(m.hyperparameters.n_parameters ?? 0),
  epochs: Number(m.hyperparameters.epochs_run ?? 0),
  conf: m.top_confusions ?? [],
});

export function mountMlp(slot: HTMLElement): void {
  const p = { hidden_units: 256, lr: 0.001, epochs: 15, batch_size: 256, seed: 42, train_size: 50000 };
  let bench: BenchmarkModel | null = null;
  let live: SupModel | null = null;
  let running = false;
  let abort: AbortController | null = null;
  let rows: EpochRow[] = [];
  let totalEpochs = p.epochs;

  /* ------------------------------------------------------------ FIG. 12 · entrenamiento */
  const hiddenSeg = segmented<number>("Neuronas ocultas", HIDDEN.map((n) => ({ value: n, label: String(n) })), p.hidden_units, (n) => {
    p.hidden_units = n;
    sync();
  });
  const batchSeg = segmented<number>("Tamaño de lote", BATCH.map((n) => ({ value: n, label: String(n) })), p.batch_size, (n) => {
    p.batch_size = n;
    sync();
  });
  const trainSeg = segmented<number>("Muestras de entrenamiento", TRAIN_SIZES.map((n) => ({ value: n, label: int(n), title: n >= 112800 ? "EMNIST balanced completo (10 % para validación)" : `${int(n)} imágenes aleatorias` })), p.train_size, (n) => {
    p.train_size = n;
    sync();
  });
  for (const s of [hiddenSeg, batchSeg, trainSeg]) s.classList.add("seg--sm");
  const lr = numberField("Learning rate", { id: "mlp-lr", min: 0.00001, max: 1, step: "any", value: p.lr, hint: "1e-5–1" }, "field--lr");
  const epochs = numberField("Épocas", { id: "mlp-epochs", min: 1, max: 5000, value: p.epochs, hint: "1–5000" }, "field--iter");
  const seed = numberField("Semilla", { id: "mlp-seed", min: 0, max: 2147483647, value: p.seed, hint: "entero" }, "field--seed");

  const runBtn = h("button", { type: "submit", class: "btn btn--primary", text: "Entrenar en vivo" });
  const stopBtn = h("button", { type: "button", class: "btn btn--secondary", text: "Detener", hidden: true });
  const message = h("p", { class: "live__msg", role: "status", "aria-live": "polite" });
  const form = h(
    "form",
    { class: "live__form", novalidate: true, "aria-label": "Hiperparámetros del MLP en vivo" },
    h("div", { class: "live__fields" }, group("Neuronas ocultas", "mlp-lbl-h", hiddenSeg), lr.el, epochs.el, group("Lote", "mlp-lbl-b", batchSeg), seed.el, group("Muestras (puntos)", "mlp-lbl-t", trainSeg)),
    h("p", { class: "draw__formula num", text: "784 → H (ReLU) → 47 (softmax) · entropía cruzada · Adam por mini-lotes" }),
    h("div", { class: "live__actions" }, runBtn, stopBtn, message),
  );

  const barFill = h("div", { class: "progress__fill" });
  const bar = h("div", { class: "progress", role: "progressbar", "aria-label": "Progreso del entrenamiento", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": 0 }, barFill);
  const rEpoch = h("span", { class: "read__v num", text: "—" });
  const rLoss = h("span", { class: "read__v num", text: "—" });
  const rAcc = h("span", { class: "read__v num", text: "—" });
  const rTime = h("span", { class: "read__v num", text: "—" });
  const read = (label: string, v: HTMLElement) => h("div", { class: "read" }, h("span", { class: "read__k", text: label }), v);
  const chart = h("figure", { class: "curve" });
  const legend = h(
    "p",
    { class: "curve__legend label" },
    h("span", { class: "curve__key curve__key--loss", text: "Loss entrenamiento" }),
    h("span", { class: "curve__key curve__key--val", text: "Loss validación" }),
    h("span", { class: "curve__key curve__key--acc", text: "Accuracy validación" }),
  );
  const source = h("span", { class: "tag tag--ref", text: "Precalculado" });
  const kpis = h("div", { class: "kpis-slot" });
  const confSlot = h("div", { class: "conf-slot" });
  const note = h("p", { class: "panel__note" });

  const runner = h(
    "section",
    { class: "panel panel--live", "data-component": "mlp-runner", "aria-labelledby": "fig12-title" },
    panelHead("FIG. 12", "MLP en vivo", "fig12-title", h("span", { class: "readout num", text: "supervisado · Adam" })),
    form,
    h("div", { class: "live__progress" }, bar, h("div", { class: "live__readout" }, read("Época", rEpoch), read("Loss", rLoss), read("Val acc", rAcc), read("Tiempo", rTime)), legend, chart),
    h("div", { class: "live__progress" }, h("div", { class: "live__resulthead" }, h("p", { class: "label", text: "Resultado en test" }), source), kpis, confSlot),
    note,
  );

  /* ------------------------------------------------------------ FIG. 13 · lienzo */
  const timing = h("span", { class: "num draw__timing", text: "— ms" });
  const tag = h("span", { class: "readout num", text: "sin modelo activo" });
  const result = h("div", { class: "draw__result", "aria-live": "polite" });
  const pad = createDrawPad({ id: "mlp-grid", onInk: (x) => onInk(x) });
  pad.input.append(h("p", { class: "panel__note", text: "Misma entrada 28×28 que K-Means y KNN." }), h("div", { class: "metric" }, h("span", { class: "label", text: "Inferencia" }), timing));
  const probe = h(
    "section",
    { class: "panel panel--probe", "data-component": "mlp-probe", "aria-labelledby": "fig13-title" },
    panelHead("FIG. 13", "Dibuja y clasifica", "fig13-title", tag),
    h("div", { class: "draw" }, pad.pad, pad.input, h("div", { class: "draw__out" }, result)),
  );
  slot.append(runner, probe);

  /* ------------------------------------------------------------ render */
  const say = (t: string, kind: "" | "ok" | "error" = "") => {
    message.textContent = t;
    message.className = `live__msg${kind ? ` is-${kind}` : ""}`;
  };

  function renderChart(): void {
    chart.innerHTML = curveSVG(rows, totalEpochs);
  }
  // con épocas muy rápidas se pinta como mucho una vez por fotograma (la lectura numérica sí es por época)
  let chartFrame = 0;
  function scheduleChart(): void {
    if (!chartFrame) {
      chartFrame = requestAnimationFrame(() => {
        chartFrame = 0;
        renderChart();
      });
    }
  }

  function renderResult(): void {
    const s = live
      ? { live: true, name: live.name, accuracy: live.accuracy_test, f1: live.macro_f1_test, fitS: live.fit_time_s, infS: live.inference_time_s, perQueryMs: live.per_query_ms, size: live.model_size_bytes, params: Number(live.hyperparameters.n_parameters ?? 0), epochs: Number(live.hyperparameters.epochs ?? 0), conf: live.top_confusions }
      : bench
        ? fromBenchmark(bench)
        : null;
    source.textContent = s?.live ? "EN VIVO" : "Precalculado";
    source.classList.toggle("tag--live", !!s?.live);
    if (!s) {
      kpis.replaceChildren(h("p", { class: "panel__note", text: "Cargando referencia…" }));
      confSlot.replaceChildren();
      return;
    }
    kpis.replaceChildren(
      kpiList([
        { label: "Accuracy", value: `${fixed(s.accuracy * 100, 2)}%`, title: "sobre el test completo (18 800)" },
        { label: "F1 macro", value: fixed(s.f1, 4) },
        { label: "Entrenamiento", value: seconds(s.fitS), title: `${s.epochs} épocas` },
        { label: "Inferencia", value: seconds(s.infS), title: `${fixed(s.perQueryMs, 4)} ms por muestra` },
        { label: "Peso", value: bytes(s.size), title: `${int(s.params)} parámetros float32` },
        { label: "Parámetros", value: int(s.params) },
      ]),
    );
    confSlot.replaceChildren(confTable(s.conf, `Confusiones principales de ${s.name}`));
    note.textContent = s.live
      ? `${s.name}: la validación es el 10 % retenido del pool de entrenamiento; el test (18 800) se evalúa una sola vez al terminar, sin ajustar nada con él.`
      : "Referencia precalculada de benchmark.json (MLP 784→256→47, sigmoide + Adam, test completo). Entrena en vivo para elegir los hiperparámetros.";
  }

  function sync(): void {
    const online = engine().status === "online";
    syncSegmented(hiddenSeg, p.hidden_units);
    syncSegmented(batchSeg, p.batch_size);
    syncSegmented(trainSeg, p.train_size);
    for (const b of form.querySelectorAll<HTMLButtonElement>(".seg__opt")) if (running || !online) b.disabled = true;
    for (const i of [lr.input, epochs.input, seed.input]) i.disabled = running || !online;
    runBtn.disabled = running || !online;
    stopBtn.hidden = !running;
    if (!online && !running) say("Motor local sin conexión: se muestra la referencia precalculada. Levántalo con npm run dev:live.");
    const active = engine().health?.supervised?.mlp_model;
    pad.setDisabled(!live && !active, online ? "Entrena el MLP en vivo para activar el lienzo" : "Requiere el motor local");
    tag.textContent = live ? live.name : active ? `MLP 784→${active.hidden_units}→47` : "sin modelo activo";
  }

  /* ------------------------------------------------------------ entrenar */
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    void execute();
  });
  stopBtn.addEventListener("click", () => abort?.abort());

  function readParams(): typeof p | string {
    const l = Number(lr.input.value);
    const ep = Number(epochs.input.value);
    const sd = Number(seed.input.value);
    if (!(l >= 0.00001 && l <= 1)) return "El learning rate debe estar entre 1e-5 y 1.";
    if (!Number.isInteger(ep) || ep < 1 || ep > 5000) return "Las épocas deben ser un entero entre 1 y 5000.";
    if (!Number.isInteger(sd) || sd < 0 || sd > 2147483647) return "La semilla debe ser un entero entre 0 y 2 147 483 647.";
    return { ...p, lr: l, epochs: ep, seed: sd };
  }

  async function execute(): Promise<void> {
    if (running || engine().status !== "online") return;
    const q = readParams();
    if (typeof q === "string") {
      say(q, "error");
      return;
    }
    Object.assign(p, q);
    rows = [];
    totalEpochs = q.epochs;
    renderChart();
    for (const el of [rEpoch, rLoss, rAcc, rTime]) el.textContent = "—";
    barFill.style.width = "0%";
    running = true;
    abort = new AbortController();
    const end = beginJob();
    say("Iniciando entrenamiento…");
    sync();
    try {
      const m = await runMlp(
        q,
        {
          onStart: (s) => say(`MLP 784→${q.hidden_units}→47 · ${int(s.n_parameters)} parámetros · ${int(s.n_fit)} para ajustar, ${int(s.n_val)} para validar`),
          onEpoch: (e) => {
            rows.push(e);
            const pct = (100 * e.epoch) / totalEpochs;
            barFill.style.width = `${pct}%`;
            bar.setAttribute("aria-valuenow", String(Math.round(pct)));
            rEpoch.textContent = `${pad2(e.epoch)}/${pad2(totalEpochs)}`;
            rLoss.textContent = fixed(e.train_loss, 4);
            rAcc.textContent = `${fixed(e.val_acc * 100, 2)}%`;
            rTime.textContent = seconds(e.elapsed_s);
            scheduleChart();
          },
          onPhase: (label) => say(`${label}…`),
        },
        abort.signal,
      );
      live = m;
      addRun({ id: m.id, family: "mlp", at: Date.now(), model: m });
      say(`${m.name} · test ${fixed(m.accuracy_test * 100, 2)}% · ${seconds(m.fit_time_s)} de entrenamiento. Lienzo activo con este modelo.`, "ok");
      pad.clear();
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") say("Entrenamiento detenido. Se conserva el último modelo completo.");
      else say(err instanceof Error ? err.message : String(err), "error");
    } finally {
      abort = null;
      running = false;
      end();
      cancelAnimationFrame(chartFrame);
      chartFrame = 0;
      renderChart();
      await refreshEngine();
      sync();
      renderResult();
    }
  }

  /* ------------------------------------------------------------ predicción del trazo */
  let latest: Float32Array | null = null;
  let predicting = false;
  function onInk(x: Float32Array | null): void {
    pad.setPreview(x);
    latest = x;
    if (!x) {
      renderPrediction(null);
      return;
    }
    void predictLoop();
  }
  async function predictLoop(): Promise<void> {
    if (predicting) return;
    predicting = true;
    try {
      let last: Float32Array | null = null;
      while (latest !== null && latest !== last) {
        const x: Float32Array = latest;
        last = x;
        const r = await predictMlp(x);
        if (!latest) break;
        renderPrediction(r);
      }
    } catch (err) {
      result.replaceChildren(h("p", { class: "draw__placeholder", text: err instanceof Error ? err.message : String(err) }));
    } finally {
      predicting = false;
    }
  }

  function renderPrediction(r: MlpPrediction | null): void {
    if (!r) {
      timing.textContent = "— ms";
      result.replaceChildren(h("p", { class: "label", text: "Top-5 de probabilidades" }), h("p", { class: "draw__placeholder", text: "Sin trazo. El resultado aparece mientras dibujas." }));
      return;
    }
    timing.textContent = `${fixed(r.ms, 3)} ms`;
    result.replaceChildren(
      h("p", { class: "label", text: "Clase predicha" }),
      h("div", { class: "winner" }, h("span", { class: "winner__id num", text: r.pred_name }), h("span", { class: "winner__meta num", text: `p = ${fixed(r.top5[0].prob * 100, 1)}% · softmax` })),
      h("p", { class: "label", text: "Top-5 de probabilidades" }),
      h(
        "ol",
        { class: "bars bars--top5", "aria-label": "Cinco clases más probables" },
        ...r.top5.map((t, i) =>
          h("li", { class: `bars__row${i === 0 ? " is-win" : ""}` }, h("span", { class: "bars__id num", text: t.name }), h("span", { class: "bars__track" }, h("span", { class: "bars__fill", style: `width:${(100 * t.prob).toFixed(1)}%` })), h("span", { class: "bars__v num", text: `${fixed(t.prob * 100, 1)}%` })),
        ),
      ),
    );
  }

  onEngine(sync);
  sync();
  renderChart();
  renderResult();
  renderPrediction(null);
  loadBenchmark()
    .then((b) => {
      bench = b.models.find((m) => m.id.startsWith("mlp")) ?? null;
      renderResult();
    })
    .catch(() => note.replaceChildren(h("span", { class: "error", text: "No se pudo cargar benchmark.json" })));
}
