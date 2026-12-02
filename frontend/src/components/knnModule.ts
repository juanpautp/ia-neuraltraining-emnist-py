/**
 * Módulo 02 · KNN (supervisado). FIG. 10 «KNN en vivo» y FIG. 11 «Dibuja y vota».
 * Las etiquetas viven solo en backend/supervised_engine.py; aquí se configura la corrida, se muestran
 * sus métricas y se predice un trazo 28×28 con sus K vecinos reales. Sin motor local, los KPIs salen de
 * artifacts/benchmark.json (K=5, test completo) y el lienzo queda desactivado.
 */
import { beginJob, engine, onEngine, refreshEngine } from "../data/engine";
import { loadBenchmark } from "../data/loader";
import { decodeThumbs, predictKnn, runKnn, type KnnPrediction, type SupModel } from "../data/supervised";
import type { BenchmarkModel, Metric } from "../data/types";
import { h, panelHead } from "../lib/dom";
import { group, kpiList, numberField } from "../lib/fields";
import { bytes, fixed, int, seconds } from "../lib/format";
import { glyph } from "../lib/glyph";
import { METRICS } from "../lib/metrics";
import { addRun } from "../lib/session";
import { confTable } from "./confTable";
import { createDrawPad } from "./drawPad";
import { segmented, syncSegmented } from "./header";

const METRIC_ORDER: Metric[] = ["euclidean", "manhattan", "cosine"];
const METRIC_LABEL: Record<Metric, string> = { euclidean: "Euclidiana L2", manhattan: "Manhattan L1", cosine: "Coseno" };
const TRAIN_SIZES = [20000, 50000, 112800];
const TEST_SIZES = [2000, 5000, 18800];
const REF_ID: Record<Metric, string> = { euclidean: "knn_k5", manhattan: "knn_k5_manhattan", cosine: "knn_k5_cosine" };

interface Shown {
  live: boolean;
  name: string;
  accuracy: number;
  f1: number;
  inferenceS: number;
  perQueryMs: number;
  sizeBytes: number;
  nTrain: number;
  nTest: number;
  confusions: SupModel["top_confusions"];
}

const fromBenchmark = (m: BenchmarkModel): Shown => ({
  live: false,
  name: m.name,
  accuracy: m.accuracy_test ?? 0,
  f1: m.macro_f1_test ?? 0,
  inferenceS: m.inference_time_s,
  perQueryMs: (1000 * m.inference_time_s) / m.n_test_evaluated,
  sizeBytes: m.model_size_bytes,
  nTrain: (m as BenchmarkModel & { n_train_reference?: number }).n_train_reference ?? 112800,
  nTest: m.n_test_evaluated,
  confusions: m.top_confusions ?? [],
});

const fromLive = (m: SupModel): Shown => ({
  live: true,
  name: m.name,
  accuracy: m.accuracy_test,
  f1: m.macro_f1_test,
  inferenceS: m.inference_time_s,
  perQueryMs: m.per_query_ms,
  sizeBytes: m.model_size_bytes,
  nTrain: m.n_train ?? Number(m.hyperparameters.train_size ?? 0),
  nTest: m.n_test_evaluated,
  confusions: m.top_confusions,
});

export function mountKnn(slot: HTMLElement): void {
  const params = { k: 5, metric: "euclidean" as Metric, train_size: 50000, test_size: 5000 };
  let bench: BenchmarkModel[] = [];
  let live: SupModel | null = null;
  let running = false;
  let abort: AbortController | null = null;
  let timer = 0;

  /* ------------------------------------------------------------ FIG. 10 · corrida */
  const k = numberField("K vecinos", { id: "knn-k", min: 1, max: 300, value: params.k, hint: "1–300" }, "field--k");
  const metricSeg = segmented<Metric>(
    "Métrica de distancia del KNN",
    METRIC_ORDER.map((m) => ({ value: m, label: METRIC_LABEL[m], html: `<span class="seg__long">${METRIC_LABEL[m]}</span><span class="seg__short">${METRICS[m].short}</span>`, title: `${METRICS[m].long}` })),
    params.metric,
    (m) => {
      params.metric = m;
      sync();
      renderResult();
    },
  );
  const trainSeg = segmented<number>("Muestras de entrenamiento (referencia)", TRAIN_SIZES.map((n) => ({ value: n, label: int(n), title: n >= 112800 ? "EMNIST balanced completo" : `${int(n)} imágenes aleatorias` })), params.train_size, (n) => {
    params.train_size = n;
    sync();
  });
  const testSeg = segmented<number>("Muestras de prueba", TEST_SIZES.map((n) => ({ value: n, label: int(n), title: n >= 18800 ? "Test completo" : `${int(n)} imágenes aleatorias de test` })), params.test_size, (n) => {
    params.test_size = n;
    sync();
  });
  for (const s of [metricSeg, trainSeg, testSeg]) s.classList.add("seg--sm");

  const runBtn = h("button", { type: "submit", class: "btn btn--primary", text: "Ejecutar en vivo" });
  const message = h("p", { class: "live__msg", role: "status", "aria-live": "polite" });
  const formula = h("p", { class: "draw__formula num" });
  const form = h(
    "form",
    { class: "live__form", novalidate: true, "aria-label": "Parámetros de KNN en vivo" },
    h("div", { class: "live__fields" }, k.el, group("Métrica", "knn-lbl-metric", metricSeg, "field--metric"), group("Entrenamiento", "knn-lbl-train", trainSeg), group("Prueba", "knn-lbl-test", testSeg)),
    formula,
    h("div", { class: "live__actions" }, runBtn, message),
  );

  const source = h("span", { class: "tag tag--ref", text: "Precalculado" });
  const kpis = h("div", { class: "kpis-slot" });
  const confSlot = h("div", { class: "conf-slot" });
  const note = h("p", { class: "panel__note" });
  const runner = h(
    "section",
    { class: "panel panel--live", "data-component": "knn-runner", "aria-labelledby": "fig10-title" },
    panelHead("FIG. 10", "KNN en vivo", "fig10-title", h("span", { class: "readout num", text: "supervisado · búsqueda exacta" })),
    form,
    h("div", { class: "live__progress" }, h("div", { class: "live__resulthead" }, h("p", { class: "label", text: "Resultado" }), source), kpis, confSlot),
    note,
  );

  /* ------------------------------------------------------------ FIG. 11 · lienzo */
  const timing = h("span", { class: "num draw__timing", text: "— ms" });
  const tag = h("span", { class: "readout num", text: "sin modelo activo" });
  const result = h("div", { class: "draw__result", "aria-live": "polite" });
  const nbrs = h("ol", { class: "nbrs", "aria-label": "Vecinos reales más cercanos" });
  const nbrsCap = h("p", { class: "label", text: "Vecinos reales más cercanos" });
  const pad = createDrawPad({ id: "knn-grid", onInk: (x) => onInk(x) });
  pad.input.append(h("p", { class: "panel__note", text: "Misma entrada 28×28 que K-Means (protocolo EMNIST)." }), h("div", { class: "metric" }, h("span", { class: "label", text: "Búsqueda" }), timing));
  const probe = h(
    "section",
    { class: "panel panel--probe", "data-component": "knn-probe", "aria-labelledby": "fig11-title" },
    panelHead("FIG. 11", "Dibuja y vota", "fig11-title", tag),
    h("div", { class: "draw" }, pad.pad, pad.input, h("div", { class: "draw__out" }, result, nbrsCap, nbrs)),
  );
  slot.append(runner, probe);

  /* ------------------------------------------------------------ render */
  const shown = (): Shown | null => {
    if (live && live.metric === params.metric) return fromLive(live);
    const ref = bench.find((m) => m.id === REF_ID[params.metric]);
    return ref ? fromBenchmark(ref) : null;
  };

  function renderResult(): void {
    const s = shown();
    source.textContent = s?.live ? "EN VIVO" : "Precalculado";
    source.classList.toggle("tag--live", !!s?.live);
    if (!s) {
      kpis.replaceChildren(h("p", { class: "panel__note", text: "Cargando referencia…" }));
      confSlot.replaceChildren();
      return;
    }
    kpis.replaceChildren(
      kpiList([
        { label: "Accuracy", value: `${fixed(s.accuracy * 100, 2)}%`, title: `sobre ${int(s.nTest)} muestras de test` },
        { label: "F1 macro", value: fixed(s.f1, 4) },
        { label: "Búsqueda", value: seconds(s.inferenceS), title: `${fixed(s.perQueryMs, 3)} ms por consulta` },
        { label: "Por consulta", value: `${fixed(s.perQueryMs, 3)} ms` },
        { label: "Tamaño", value: bytes(s.sizeBytes), title: "Muestras de entrenamiento + etiquetas en memoria" },
        { label: "Train · Test", value: `${int(s.nTrain)} · ${int(s.nTest)}` },
      ]),
    );
    confSlot.replaceChildren(confTable(s.confusions, `Confusiones principales de ${s.name}`));
    note.textContent = s.live
      ? `${s.name}: búsqueda exacta (L1 con poda ‖·‖₁ ≥ ‖·‖₂²). El tiempo incluye buscar los K vecinos de las ${int(s.nTest)} muestras de prueba; el tamaño es lo que KNN debe conservar en RAM.`
      : "Referencia precalculada de benchmark.json (K=5, 112 800 train, 18 800 test). Ejecuta en vivo para elegir K, métrica y tamaños.";
  }

  function sync(): void {
    const online = engine().status === "online";
    syncSegmented(metricSeg, params.metric);
    syncSegmented(trainSeg, params.train_size);
    syncSegmented(testSeg, params.test_size);
    for (const b of form.querySelectorAll<HTMLButtonElement>(".seg__opt")) if (running || !online) b.disabled = true;
    k.input.disabled = running || !online;
    runBtn.disabled = running || !online;
    runBtn.textContent = running ? "Calculando…" : "Ejecutar en vivo";
    formula.textContent = `${METRICS[params.metric].distance} · voto por mayoría de los ${params.k} vecinos (empate → el más cercano)`;
    if (!online && !running) say("Motor local sin conexión: se muestran las referencias precalculadas. Levántalo con npm run dev:live.");
    const active = engine().health?.supervised?.knn_model;
    const ready = !!live || !!active;
    pad.setDisabled(!ready, online ? "Ejecuta KNN en vivo para activar el lienzo" : "Requiere el motor local");
    tag.textContent = live ? `${live.name} · ${int(live.n_train ?? 0)} train` : active ? `K=${active.k} · ${METRICS[active.metric].short} · ${int(active.train_size)} train` : "sin modelo activo";
  }

  const say = (t: string, kind: "" | "ok" | "error" = "") => {
    message.textContent = t;
    message.className = `live__msg${kind ? ` is-${kind}` : ""}`;
  };

  /* ------------------------------------------------------------ ejecutar */
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    void execute();
  });

  async function execute(): Promise<void> {
    if (running || engine().status !== "online") return;
    const kv = Number(k.input.value);
    if (!Number.isInteger(kv) || kv < 1 || kv > 300) {
      say("K debe ser un entero entre 1 y 300.", "error");
      return;
    }
    params.k = kv;
    running = true;
    abort = new AbortController();
    const end = beginJob();
    const t0 = performance.now();
    say("Buscando vecinos exactos… 0.0 s");
    timer = window.setInterval(() => say(`Buscando vecinos exactos… ${fixed((performance.now() - t0) / 1000, 1)} s`), 200);
    sync();
    try {
      const m = await runKnn(params, abort.signal);
      live = m;
      addRun({ id: m.id, family: "knn", at: Date.now(), model: m });
      say(`${m.name} · accuracy ${fixed(m.accuracy_test * 100, 2)}% · ${seconds(m.inference_time_s)}. Lienzo activo con este modelo.`, "ok");
      pad.clear();
    } catch (err) {
      say(err instanceof Error ? err.message : String(err), "error");
    } finally {
      window.clearInterval(timer);
      abort = null;
      running = false;
      end();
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
        const r = await predictKnn(x);
        if (!latest) break; // se borró el lienzo mientras se esperaba la respuesta
        renderPrediction(r);
      }
    } catch (err) {
      result.replaceChildren(h("p", { class: "draw__placeholder", text: err instanceof Error ? err.message : String(err) }));
    } finally {
      predicting = false;
    }
  }

  function renderPrediction(p: KnnPrediction | null): void {
    if (!p) {
      timing.textContent = "— ms";
      result.replaceChildren(h("p", { class: "label", text: "Clase predicha" }), h("p", { class: "draw__placeholder", text: "Sin trazo. El resultado aparece mientras dibujas." }));
      nbrs.replaceChildren();
      nbrsCap.textContent = "Vecinos reales más cercanos";
      return;
    }
    timing.textContent = `${fixed(p.ms, 2)} ms`;
    const maxVotes = Math.max(...p.votes.map((v) => v.count), 1);
    result.replaceChildren(
      h("p", { class: "label", text: "Clase predicha" }),
      h("div", { class: "winner" }, h("span", { class: "winner__id num", text: p.pred_name }), h("span", { class: "winner__meta num", text: `voto de ${p.k} vecinos · ${METRICS[p.metric].short} · d₁ = ${fixed(p.neighbors[0]?.dist ?? 0, p.metric === "cosine" ? 4 : 3)}` })),
      h(
        "ol",
        { class: "bars", "aria-label": "Votos por clase entre los vecinos" },
        ...p.votes.map((v, i) =>
          h("li", { class: `bars__row${i === 0 ? " is-win" : ""}` }, h("span", { class: "bars__id num", text: v.name }), h("span", { class: "bars__track" }, h("span", { class: "bars__fill", style: `width:${((100 * v.count) / maxVotes).toFixed(1)}%` })), h("span", { class: "bars__v num", text: `${v.count}/${p.k}` })),
        ),
      ),
    );
    const thumbs = decodeThumbs(p.thumbs_b64);
    const shown = Math.min(p.thumbs_shown, p.neighbors.length);
    nbrsCap.textContent = shown < p.k ? `Mostrando ${shown} de ${p.k} vecinos reales · etiqueta y distancia (el voto usa los ${p.k})` : `${p.k} vecinos reales de EMNIST · etiqueta y distancia`;
    nbrs.classList.toggle("is-scroll", shown > 12);
    nbrs.replaceChildren(
      ...p.neighbors.slice(0, shown).map((n, i) => {
        const g = glyph(thumbs, i * 784, "glyph glyph--cell");
        g.setAttribute("role", "img");
        g.setAttribute("aria-label", `Vecino ${i + 1}: ${n.name}, índice ${n.index}`);
        return h("li", { class: `nbr${n.name === p.pred_name ? " is-vote" : ""}` }, g, h("span", { class: "nbr__cap num" }, h("strong", { text: n.name }), ` ${fixed(n.dist, p.metric === "cosine" ? 3 : 2)}`));
      }),
    );
  }

  onEngine(sync);
  sync();
  renderResult();
  renderPrediction(null);
  loadBenchmark()
    .then((b) => {
      bench = b.models;
      renderResult();
    })
    .catch(() => note.replaceChildren(h("span", { class: "error", text: "No se pudo cargar benchmark.json" })));
}
