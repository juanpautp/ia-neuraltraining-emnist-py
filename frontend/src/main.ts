import "@fontsource/ibm-plex-sans/latin-400.css";
import "@fontsource/ibm-plex-sans/latin-500.css";
import "@fontsource/ibm-plex-sans/latin-600.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "@fontsource/ibm-plex-mono/latin-500.css";
import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/lab.css";
import "./styles/audit.css";
import "./styles/live.css";
import "./styles/modules.css";

import type { Manifest, Metric, Space } from "./data/types";
import { loadManifest, loadRun, loadScatter, prefetchRun } from "./data/loader";
import { h, qs } from "./lib/dom";
import { fixed, int } from "./lib/format";
import { lastIter, set, state } from "./lib/store";
import { mountHeader } from "./components/header";
import { mountCentroidGrid } from "./components/centroidGrid";
import { mountInspector } from "./components/inspector";
import { mountScatter } from "./components/scatter";
import { mountPlayer } from "./components/player";
import { mountDrawProbe } from "./components/drawProbe";
import { mountDiagnostics } from "./components/diagnostics";
import { mountBenchmark } from "./components/benchmark";
import { mountVideoModal } from "./components/videoModal";
import { mountLiveRunner } from "./components/liveRunner";
import { mountModuleNav } from "./components/moduleNav";
import { initEngine } from "./data/engine";
import { ROUTES, onRoute, type Route } from "./lib/router";
import { addRun, kmeansBytes } from "./lib/session";
import type { LiveResult } from "./data/live";

let requestSeq = 0;
/** Última selección precalculada (a la que vuelve «Volver a precalculados»). */
const precomputed = { space: state.space, k: state.k, metric: state.metric };

async function selectRun(space: Space, k: number, metric: Metric = state.metric): Promise<void> {
  const seq = ++requestSeq;
  Object.assign(precomputed, { space, k, metric });
  set({ space, k, metric, loading: true, playing: false, error: null });
  try {
    const run = await loadRun(space, k, metric);
    if (seq !== requestSeq) return;
    const keepSel = state.selected !== null && state.selected < run.meta.k ? state.selected : null;
    const isolated = new Set([...state.isolated].filter((c) => c < run.meta.k));
    set({ run, live: null, iter: lastIter(run), selected: keepSel, isolated, loading: false });
    // precarga la alternativa más probable durante la demo: otra métrica con el mismo K
    if (metric === "euclidean") prefetchRun(space === "raw_784d" ? "pca_50d" : "raw_784d", k);
    for (const m of ["euclidean", "cosine", "manhattan"] as Metric[]) if (m !== metric) prefetchRun("raw_784d", k, m);
  } catch (err) {
    if (seq === requestSeq) set({ loading: false, error: String(err) });
  }
}

/** Inyecta una corrida del motor en vivo: mismos paneles que una precalculada, marcada como EN VIVO. */
function showLive({ run, params, elapsedS }: LiveResult): void {
  const m = run.meta;
  addRun({
    id: m.id, family: "kmeans", at: Date.now(), metric: run.metric, space: m.space, k: m.k,
    name: `${m.algorithm === "k-medians" ? "K-Medians" : m.algorithm === "spherical-kmeans" ? "Spherical K-Means" : "K-Means"} K=${m.k} · ${m.space}`,
    n_fit: m.live?.n_fit ?? 0, fit_time_s: m.metrics.time_s, n_iter: m.metrics.n_iter, converged: m.metrics.converged,
    inertia_784d: m.metrics.inertia_784d, silhouette: m.metrics.silhouette, silhouette_sample_size: m.metrics.silhouette_sample_size,
    davies_bouldin: m.metrics.davies_bouldin, model_size_bytes: kmeansBytes(m.k, m.space), audit: null,
  });
  requestSeq++; // cancela cualquier carga precalculada que siga en vuelo
  set({
    space: run.meta.space,
    k: run.meta.k,
    metric: run.metric,
    run,
    live: { params, elapsedS },
    iter: lastIter(run),
    playing: false,
    selected: null,
    isolated: new Set(),
    loading: false,
    error: null,
  });
}

function colophon(root: HTMLElement, m: Manifest): void {
  const c = m.config;
  root.append(
    h(
      "div",
      { class: "colophon__inner" },
      h("p", { class: "label", text: "Procedencia de los datos" }),
      h(
        "dl",
        { class: "colophon__facts num" },
        ...[
          ["Dataset", `${m.dataset} · ${int(m.n_train)} train · ${int(m.n_test)} test`],
          ["Escala", `${m.scale} · ${m.image_shape.join("×")}`],
          ["Inicialización", `${c.init} · n_init=${c.n_init} · seed=${c.seed}`],
          ["Algoritmos", `${Object.values(c.algorithms ?? { euclidean: c.algorithm }).join(" · ")} · max_iter=${c.max_iter} · tol=${c.tol}`],
          ["PCA 50D", `${fixed(m.pca_50d.explained_variance_ratio * 100, 1)}% de varianza`],
          ["Etiquetas en K-Means", String(m.labels_used)],
        ].map(([k, v]) => h("div", {}, h("dt", { text: k }), h("dd", { text: v }))),
      ),
      h("p", { class: "panel__note", text: "Todos los valores se leen de artifacts/ (manifest.json, scatter_base.*, runs/*, benchmark.json). Ningún dato de esta página es simulado." }),
    ),
  );
}

const mounted = new Set<Route>();

/** Los módulos KNN, MLP y Comparativa se montan la primera vez que se visitan (importación dinámica). */
async function mountRoute(route: Route): Promise<void> {
  if (mounted.has(route)) return;
  mounted.add(route);
  if (route === "knn") (await import("./components/knnModule")).mountKnn(qs("#slot-knn"));
  else if (route === "mlp") (await import("./components/mlpModule")).mountMlp(qs("#slot-mlp"));
  else if (route === "comparativa") {
    (await import("./components/comparison")).mountComparison(qs("#slot-compare"));
    mountBenchmark(qs("#audit"));
  }
}

async function boot(): Promise<void> {
  initEngine();
  const header = qs("#instrument");
  const slots = {
    player: qs("#slot-player"),
    scatter: qs("#slot-scatter"),
    grid: qs("#slot-grid"),
    probe: qs("#slot-probe"),
    diag: qs("#slot-diagnostics"),
  };
  const manifest = await loadManifest();
  const nav = mountModuleNav(header);
  mountHeader(header, manifest, { onSelect: (s, k, m) => void selectRun(s, k, m) });
  mountScatter(slots.scatter);
  mountPlayer(slots.player);
  mountCentroidGrid(slots.grid);
  mountInspector(qs("#inspector"));
  mountDrawProbe(slots.probe);
  mountDiagnostics(slots.diag, manifest);
  mountVideoModal(qs("#slot-video"));
  // si el backend no responde, el panel queda oculto y todo sigue desde artifacts/
  mountLiveRunner(qs("#slot-live"), {
    onResult: showLive,
    onBack: () => void selectRun(precomputed.space, precomputed.k, precomputed.metric),
  });
  colophon(qs("#colophon"), manifest);

  onRoute((route, previous) => {
    for (const view of document.querySelectorAll<HTMLElement>("[data-route-view]")) view.hidden = view.dataset.routeView !== route;
    nav.setActive(route);
    document.title = `${ROUTES.find((r) => r.id === route)?.label ?? ""} · Banco de ensayo · EMNIST`;
    void mountRoute(route);
    if (previous !== null) {
      window.scrollTo(0, 0);
      document.querySelector<HTMLElement>(`[data-route-view="${route}"] h1`)?.focus({ preventScroll: true });
    }
  });
  document.querySelector(".skip-link")?.addEventListener("click", (e) => {
    e.preventDefault();
    document.querySelector<HTMLElement>("[data-route-view]:not([hidden]) h1")?.focus();
  });

  await Promise.all([loadScatter().then((scatter) => set({ scatter })), selectRun(state.space, state.k)]);
}

boot().catch((err: unknown) => {
  const main = document.getElementById("main");
  main?.prepend(h("p", { class: "error", role: "alert", text: `No se pudieron cargar los artefactos: ${String(err)}` }));
});
