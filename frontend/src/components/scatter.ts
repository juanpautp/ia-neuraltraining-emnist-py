/** FIG. 01 — Mapa de dispersión 2D (PCA) de 6 000 muestras con centroides animados. */
import { fitCanvas, h, panelHead, skeleton } from "../lib/dom";
import { glyph } from "../lib/glyph";
import { clusterName, clusterStyle, markerSVG, shapePath, token } from "../lib/palette";
import { fixed, int } from "../lib/format";
import { project } from "../lib/project";
import { METRICS } from "../lib/metrics";
import { reducedMotion, set, snapshotIndex, state, subscribe } from "../lib/store";

type XY = [number, number];
interface View {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

const M = { l: 44, r: 10, t: 10, b: 34 };
const MAX_PLOT = 640;
const POINT_R = 2.5;
const TRAIL = 5;
const PULSE_MS = 600;

function niceStep(span: number): number {
  const raw = span / 10;
  const p = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= raw) return m * p;
  return 10 * p;
}

export function mountScatter(slot: HTMLElement): void {
  const readout = h("span", { class: "readout num", text: "—" });
  const loadingSk = skeleton("Cargando 6 000 puntos y miniaturas…", "skeleton--plot");
  const axes = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  axes.setAttribute("class", "plot__axes");
  axes.setAttribute("aria-hidden", "true");
  const points = h("canvas", { class: "plot__layer" });
  const overlay = h("canvas", { class: "plot__layer plot__layer--top" });
  const tooltip = h("div", { class: "tooltip", role: "tooltip", hidden: true });
  const plot = h("div", { class: "plot", role: "img", "aria-label": "Mapa de dispersión" }, axes, points, overlay, tooltip);
  const resetBtn = h("button", { type: "button", class: "btn btn--ghost btn--sm", text: "Restablecer vista", hidden: true });
  const brushBar = h("div", { class: "brushbar", "aria-live": "polite", hidden: true });
  const legend = h("div", { class: "legend", role: "group", "aria-label": "Leyenda: aislar clústeres" });
  const legendHead = h("div", { class: "legend__head" });
  const srTable = h("table");
  const panel = h(
    "section",
    { class: "panel panel--map", "data-component": "scatter-2d", "aria-labelledby": "fig1-title" },
    panelHead("FIG. 01", "Mapa de dispersión 2D", "fig1-title", readout),
    h("div", { class: "plot-wrap" }, plot, loadingSk),
    h("div", { class: "plot-tools" }, h("p", { class: "plot-tools__hint", text: "Arrastra para seleccionar región · doble clic restablece" }), resetBtn),
    brushBar,
    legendHead,
    legend,
    // un <table> ignora el alto de .sr-only y alargaba la página con K grande: se oculta el contenedor
    h("div", { class: "sr-only" }, srTable),
    h("p", {
      class: "panel__note",
      text: "Puntos coloreados por su asignación final; los centroides (dianas) siguen al reproductor con una estela de hasta 5 snapshots. Plano PCA(2) ajustado solo con X_train.",
    }),
  );
  slot.append(panel);

  /* ------------------------------------------------------------ estado local */
  let base: View = { x0: -1, x1: 1, y0: -1, y1: 1 };
  let view: View = base;
  let S = 400;
  let byCluster: Int32Array[] = [];
  let shown: XY[] = [];
  let from: XY[] = [];
  let to: XY[] = [];
  let tweenStart = 0;
  let snapShown = -1;
  let neighborsXY: XY[] = [];
  let hoverPoint = -1;
  let hoverCentroid = -1;
  let brush: { a: XY; b: XY } | null = null;
  let dragStart: { x: number; y: number } | null = null;
  let rafId = 0;

  const sx = (x: number) => M.l + ((x - view.x0) / (view.x1 - view.x0)) * S;
  const sy = (y: number) => M.t + (1 - (y - view.y0) / (view.y1 - view.y0)) * S;
  const ix = (px: number) => view.x0 + ((px - M.l) / S) * (view.x1 - view.x0);
  const iy = (py: number) => view.y0 + (1 - (py - M.t) / S) * (view.y1 - view.y0);
  const visible = (c: number) => state.isolated.size === 0 || state.isolated.has(c);

  function computeBase(): void {
    const sc = state.scatter;
    if (!sc) return;
    const { x, y } = sc.meta.extent;
    // Dominio cuadrado de 10 divisiones con paso "redondo" que contenga todos los puntos.
    let step = niceStep(Math.max(x[1] - x[0], y[1] - y[0]) * 1.04);
    const start = (lo: number, hi: number) => {
      let a = Math.floor(((lo + hi) / 2 - 5 * step) / step) * step;
      if (a + 10 * step < hi) a += step;
      return a;
    };
    for (let guard = 0; guard < 8; guard++) {
      const ax = start(x[0], x[1]);
      const ay = start(y[0], y[1]);
      if (ax <= x[0] && ax + 10 * step >= x[1] && ay <= y[0] && ay + 10 * step >= y[1]) {
        base = { x0: ax, x1: ax + 10 * step, y0: ay, y1: ay + 10 * step };
        break;
      }
      step = niceStep(step * 10.5);
    }
    view = base;
  }

  /* ------------------------------------------------------------ geometría */
  function layout(): void {
    const w = plot.parentElement?.clientWidth ?? 400;
    S = Math.max(200, Math.min(MAX_PLOT, Math.floor(w - M.l - M.r)));
    const W = S + M.l + M.r;
    const H = S + M.t + M.b;
    plot.style.width = `${W}px`;
    plot.style.height = `${H}px`;
    axes.setAttribute("viewBox", `0 0 ${W} ${H}`);
    axes.setAttribute("width", String(W));
    axes.setAttribute("height", String(H));
    fitCanvas(points, W, H);
    fitCanvas(overlay, W, H);
    drawAxes();
    drawPoints();
    requestOverlay();
  }

  function drawAxes(): void {
    const sc = state.scatter;
    // decimales justos para las etiquetas mayores (cada 2 divisiones)
    const major = ((view.x1 - view.x0) / 10) * 2;
    let dec = 0;
    while (dec < 3 && Math.abs(Math.round(major * 10 ** dec) - major * 10 ** dec) > 1e-6) dec++;
    const isMul = (v: number) => Math.abs(v / major - Math.round(v / major)) < 1e-6;
    const px0 = isMul(view.x0) ? 0 : 1;
    const py0 = isMul(view.y1) ? 0 : 1;
    let g = "";
    for (let i = 0; i <= 10; i++) {
      const px = M.l + (i / 10) * S;
      const py = M.t + (i / 10) * S;
      const vx = view.x0 + (i / 10) * (view.x1 - view.x0);
      const vy = view.y1 - (i / 10) * (view.y1 - view.y0);
      // marca mayor = múltiplo de 2 divisiones (etiquetas redondas aunque el origen no lo sea)
      const mx = (i + px0) % 2 === 0;
      const my = (i + py0) % 2 === 0;
      if (i > 0 && i < 10) {
        g += `<line x1="${px}" x2="${px}" y1="${M.t}" y2="${M.t + S}" class="ax__grid"/>`;
        g += `<line x1="${M.l}" x2="${M.l + S}" y1="${py}" y2="${py}" class="ax__grid"/>`;
      }
      g += `<line x1="${px}" x2="${px}" y1="${M.t + S}" y2="${M.t + S + (mx ? 5 : 3)}" class="ax__tick"/>`;
      g += `<line x1="${M.l - (my ? 5 : 3)}" x2="${M.l}" y1="${py}" y2="${py}" class="ax__tick"/>`;
      if (mx) g += `<text x="${px}" y="${M.t + S + 17}" text-anchor="middle" class="ax__label">${fixed(vx, dec)}</text>`;
      if (my) g += `<text x="${M.l - 8}" y="${py + 3.5}" text-anchor="end" class="ax__label">${fixed(vy, dec)}</text>`;
    }
    // ejes cero
    if (view.x0 < 0 && view.x1 > 0) g += `<line x1="${sx(0)}" x2="${sx(0)}" y1="${M.t}" y2="${M.t + S}" class="ax__zero"/>`;
    if (view.y0 < 0 && view.y1 > 0) g += `<line x1="${M.l}" x2="${M.l + S}" y1="${sy(0)}" y2="${sy(0)}" class="ax__zero"/>`;
    g += `<rect x="${M.l + 0.5}" y="${M.t + 0.5}" width="${S - 1}" height="${S - 1}" class="ax__frame"/>`;
    const ev = sc?.meta.explained_variance_ratio ?? [0, 0];
    g += `<text x="${M.l + S}" y="${M.t + S + 30}" text-anchor="end" class="ax__title">PC1 · ${fixed(ev[0] * 100, 1)}% var</text>`;
    g += `<text transform="translate(11 ${M.t}) rotate(-90)" text-anchor="end" class="ax__title">PC2 · ${fixed(ev[1] * 100, 1)}% var</text>`;
    axes.innerHTML = g;
  }

  /* ------------------------------------------------------------ puntos */
  function indexClusters(): void {
    const run = state.run;
    const sc = state.scatter;
    if (!run || !sc) return;
    const k = run.meta.k;
    const counts = new Int32Array(k);
    for (const l of run.labels) counts[l]++;
    byCluster = Array.from({ length: k }, (_, c) => new Int32Array(counts[c]));
    const fill = new Int32Array(k);
    run.labels.forEach((l, i) => (byCluster[l][fill[l]++] = i));
    // tabla alternativa accesible
    srTable.innerHTML =
      `<caption>Puntos del mapa por clúster (muestra de ${int(run.labels.length)})</caption><thead><tr><th>Clúster</th><th>Puntos</th></tr></thead><tbody>` +
      Array.from(counts, (c, i) => `<tr><td>${clusterName(i)}</td><td>${c}</td></tr>`).join("") +
      "</tbody>";
    plot.setAttribute(
      "aria-label",
      `Mapa de dispersión PCA de ${int(run.labels.length)} muestras de EMNIST coloreadas por ${k} clústeres de K-Means (${run.meta.space}). Tabla equivalente a continuación.`,
    );
  }

  function drawPoints(): void {
    const ctx = points.getContext("2d");
    const sc = state.scatter;
    if (!ctx || !sc || !byCluster.length) return;
    const W = S + M.l + M.r;
    const H = S + M.t + M.b;
    ctx.clearRect(0, 0, W, H);
    ctx.save();
    ctx.beginPath();
    ctx.rect(M.l, M.t, S, S);
    ctx.clip();
    const sel = state.selected;
    const order = byCluster.map((_, c) => c).filter(visible);
    if (sel !== null && visible(sel)) {
      order.splice(order.indexOf(sel), 1);
      order.push(sel);
    }
    const xy = sc.xy;
    for (const c of order) {
      const st = clusterStyle(c);
      const path = new Path2D();
      for (const i of byCluster[c]) {
        const x = xy[i * 2];
        const y = xy[i * 2 + 1];
        if (x < view.x0 || x > view.x1 || y < view.y0 || y > view.y1) continue;
        shapePath(path, st.shape, sx(x), sy(y), POINT_R);
      }
      ctx.globalAlpha = sel === null ? 0.65 : c === sel ? 0.9 : 0.15;
      if (st.hollow) {
        ctx.strokeStyle = st.color;
        ctx.lineWidth = 1;
        ctx.stroke(path);
      } else {
        ctx.fillStyle = st.color;
        ctx.fill(path);
      }
    }
    ctx.restore();
  }

  /* ------------------------------------------------------------ superposición */
  function requestOverlay(): void {
    if (!rafId) rafId = requestAnimationFrame(drawOverlay);
  }

  function targetPositions(): XY[] {
    const run = state.run;
    if (!run) return [];
    return run.meta.snapshots[snapshotIndex(run, state.iter)].xy.map((p) => [p[0], p[1]] as XY);
  }

  function syncCentroids(animate: boolean): void {
    const run = state.run;
    if (!run) return;
    const s = snapshotIndex(run, state.iter);
    if (s === snapShown) return;
    const next = targetPositions();
    if (!animate || reducedMotion() || shown.length !== next.length) {
      shown = next;
      from = next;
      to = next;
      tweenStart = 0;
    } else {
      from = shown.map((p) => [p[0], p[1]] as XY);
      to = next;
      tweenStart = performance.now();
    }
    snapShown = s;
    requestOverlay();
  }

  function drawOverlay(now: number): void {
    rafId = 0;
    const ctx = overlay.getContext("2d");
    const run = state.run;
    if (!ctx) return;
    const W = S + M.l + M.r;
    const H = S + M.t + M.b;
    ctx.clearRect(0, 0, W, H);
    if (!run) return;
    let animating = false;

    // tween de centroides
    if (tweenStart) {
      const dur = 320;
      const t = Math.min(1, (now - tweenStart) / dur);
      const e = 1 - (1 - t) ** 3;
      shown = to.map((p, i) => [from[i][0] + (p[0] - from[i][0]) * e, from[i][1] + (p[1] - from[i][1]) * e] as XY);
      if (t < 1) animating = true;
      else tweenStart = 0;
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(M.l, M.t, S, S);
    ctx.clip();

    // estelas: hasta 5 snapshots previos, opacidad decreciente
    const sIdx = snapshotIndex(run, state.iter);
    const snaps = run.meta.snapshots;
    const first = Math.max(0, sIdx - TRAIL);
    ctx.strokeStyle = token("ink-3");
    ctx.lineWidth = 1;
    for (let c = 0; c < run.meta.k; c++) {
      if (!visible(c)) continue;
      for (let s = first; s < sIdx; s++) {
        const a = snaps[s].xy[c];
        const b = s + 1 === sIdx ? shown[c] : snaps[s + 1].xy[c];
        ctx.globalAlpha = 0.25 + (0.6 * (s - first + 1)) / (sIdx - first);
        ctx.beginPath();
        ctx.moveTo(sx(a[0]), sy(a[1]));
        ctx.lineTo(sx(b[0]), sy(b[1]));
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // vecinos del clúster seleccionado
    neighborsXY.forEach((p, n) => {
      const x = sx(p[0]);
      const y = sy(p[1]);
      ctx.beginPath();
      ctx.arc(x, y, 8, 0, Math.PI * 2);
      ctx.lineWidth = 5;
      ctx.strokeStyle = token("paper");
      ctx.stroke();
      ctx.lineWidth = 2;
      ctx.strokeStyle = token("signal");
      ctx.stroke();
      ctx.font = `500 10px ${getComputedStyle(document.documentElement).getPropertyValue("--font-mono")}`;
      ctx.fillStyle = token("signal");
      ctx.fillRect(x + 7, y - 19, 12, 13);
      ctx.fillStyle = token("signal-ink");
      ctx.fillText(String(n + 1), x + 10, y - 9);
    });

    // centroides (dianas)
    const sel = state.selected;
    const drawCentroid = (c: number) => {
      const p = shown[c];
      if (!p) return;
      const x = sx(p[0]);
      const y = sy(p[1]);
      const isSel = c === sel;
      const hot = isSel || c === hoverCentroid;
      ctx.globalAlpha = sel !== null && !hot ? 0.3 : 1;
      // radio 9 px del DESIGN en el lienzo completo; se reduce en lienzos estrechos (móvil)
      // con K > 64 (hasta 300 del motor en vivo) las dianas se encogen para no tapar los puntos
      const kScale = run.meta.k <= 64 ? 1 : run.meta.k <= 150 ? 0.72 : 0.52;
      const r = Math.max(hot ? 5 : 3.5, Math.min(9, S / 64) * kScale);
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = token("paper");
      ctx.fill();
      ctx.lineWidth = r < 9 ? 4 : 6;
      ctx.strokeStyle = token("paper");
      ctx.stroke();
      ctx.lineWidth = r < 9 ? 1.5 : 2;
      ctx.strokeStyle = isSel ? token("signal") : token("ink");
      ctx.stroke();
      ctx.lineWidth = 1;
      ctx.beginPath();
      const arm = hot ? r + 5 : r * 0.55;
      ctx.moveTo(x - arm, y);
      ctx.lineTo(x + arm, y);
      ctx.moveTo(x, y - arm);
      ctx.lineTo(x, y + arm);
      ctx.stroke();
      const st = clusterStyle(c);
      const dot = new Path2D();
      shapePath(dot, st.shape, x, y, r * 0.29);
      if (st.hollow) {
        ctx.strokeStyle = st.color;
        ctx.stroke(dot);
      } else {
        ctx.fillStyle = st.color;
        ctx.fill(dot);
      }
      if (hot) {
        ctx.font = `500 11px ${getComputedStyle(document.documentElement).getPropertyValue("--font-mono")}`;
        const label = clusterName(c);
        const tw = ctx.measureText(label).width;
        ctx.fillStyle = isSel ? token("signal") : token("ink");
        ctx.fillRect(x + 12, y - 20, tw + 8, 15);
        ctx.fillStyle = isSel ? token("signal-ink") : token("paper");
        ctx.fillText(label, x + 16, y - 9);
      }
    };
    for (let c = 0; c < run.meta.k; c++) if (visible(c) && c !== sel) drawCentroid(c);
    if (sel !== null && visible(sel)) drawCentroid(sel);
    ctx.globalAlpha = 1;

    // punto bajo el cursor
    const sc = state.scatter;
    if (hoverPoint >= 0 && sc) {
      ctx.beginPath();
      ctx.arc(sx(sc.xy[hoverPoint * 2]), sy(sc.xy[hoverPoint * 2 + 1]), 5.5, 0, Math.PI * 2);
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = token("ink");
      ctx.stroke();
    }

    // trazo del lienzo proyectado
    const probe = state.probe;
    if (probe) {
      const x = sx(probe.xy[0]);
      const y = sy(probe.xy[1]);
      const age = now - probe.pulseAt;
      if (age >= 0 && age < PULSE_MS && !reducedMotion()) {
        const t = age / PULSE_MS;
        ctx.beginPath();
        ctx.arc(x, y, 7 + 20 * t, 0, Math.PI * 2);
        ctx.globalAlpha = 1 - t;
        ctx.lineWidth = 2;
        ctx.strokeStyle = token("signal");
        ctx.stroke();
        ctx.globalAlpha = 1;
        animating = true;
      }
      const d = new Path2D();
      shapePath(d, "diamond", x, y, 8);
      ctx.lineWidth = 5;
      ctx.strokeStyle = token("paper");
      ctx.stroke(d);
      ctx.fillStyle = token("signal");
      ctx.fill(d);
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = token("ink");
      ctx.stroke(d);
      ctx.font = `500 11px ${getComputedStyle(document.documentElement).getPropertyValue("--font-mono")}`;
      const label = `TRAZO → ${clusterName(probe.cluster)}`;
      const tw = ctx.measureText(label).width;
      const lx = x + 14 + tw + 8 > M.l + S ? x - 14 - tw - 8 : x + 14;
      ctx.fillStyle = token("signal");
      ctx.fillRect(lx, y - 8, tw + 8, 16);
      ctx.fillStyle = token("signal-ink");
      ctx.fillText(label, lx + 4, y + 4);
    }

    // brush
    if (brush) {
      const x = Math.min(sx(brush.a[0]), sx(brush.b[0]));
      const y = Math.min(sy(brush.a[1]), sy(brush.b[1]));
      const w = Math.abs(sx(brush.a[0]) - sx(brush.b[0]));
      const hh = Math.abs(sy(brush.a[1]) - sy(brush.b[1]));
      ctx.globalAlpha = 0.55;
      ctx.fillStyle = token("signal-wash");
      ctx.fillRect(x, y, w, hh);
      ctx.globalAlpha = 1;
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = token("signal");
      ctx.setLineDash([6, 3]);
      ctx.strokeRect(x + 0.5, y + 0.5, w, hh);
      ctx.setLineDash([]);
    }
    ctx.restore();
    if (animating) requestOverlay();
  }

  /* ------------------------------------------------------------ interacción */
  const local = (e: PointerEvent | MouseEvent) => {
    const r = overlay.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const inPlot = (p: { x: number; y: number }) => p.x >= M.l && p.x <= M.l + S && p.y >= M.t && p.y <= M.t + S;

  function hitTest(p: { x: number; y: number }): void {
    const run = state.run;
    const sc = state.scatter;
    hoverPoint = -1;
    hoverCentroid = -1;
    if (!run || !sc || !inPlot(p)) return;
    let best = 12 * 12;
    shown.forEach((c, i) => {
      if (!visible(i)) return;
      const d = (sx(c[0]) - p.x) ** 2 + (sy(c[1]) - p.y) ** 2;
      if (d < best) {
        best = d;
        hoverCentroid = i;
      }
    });
    if (hoverCentroid >= 0) return;
    best = 7 * 7;
    const xy = sc.xy;
    const sel = state.selected;
    for (let i = 0; i < run.labels.length; i++) {
      const c = run.labels[i];
      if (!visible(c) || (sel !== null && c !== sel)) continue;
      const d = (sx(xy[i * 2]) - p.x) ** 2 + (sy(xy[i * 2 + 1]) - p.y) ** 2;
      if (d < best) {
        best = d;
        hoverPoint = i;
      }
    }
  }

  function showTooltip(p: { x: number; y: number }): void {
    const run = state.run;
    const sc = state.scatter;
    if (!run || !sc || (hoverPoint < 0 && hoverCentroid < 0)) {
      tooltip.hidden = true;
      return;
    }
    if (hoverPoint >= 0) {
      const i = hoverPoint;
      const c = run.labels[i];
      tooltip.replaceChildren(
        glyph(sc.thumbs, i * 784, "glyph glyph--tip"),
        h(
          "dl",
          { class: "tooltip__data num" },
          h("dt", { text: "IDX" }),
          h("dd", { text: int(sc.sampleIdx[i]) }),
          h("dt", { text: "CLÚSTER" }),
          h("dd", { html: `${markerSVG(c, 10)} ${clusterName(c)}` }),
          h("dt", { text: `DIST ${METRICS[run.metric].short}` }),
          h("dd", { text: fixed(run.dist[i], run.metric === "cosine" ? 4 : 3) }),
          h("dt", { text: "PC1·PC2" }),
          h("dd", { text: `${fixed(sc.xy[i * 2], 2)} · ${fixed(sc.xy[i * 2 + 1], 2)}` }),
        ),
      );
    } else {
      const c = hoverCentroid;
      const info = run.meta.clusters[c];
      tooltip.replaceChildren(
        h(
          "dl",
          { class: "tooltip__data num" },
          h("dt", { text: "CENTROIDE" }),
          h("dd", { html: `${markerSVG(c, 10)} ${clusterName(c)}` }),
          h("dt", { text: "N" }),
          h("dd", { text: int(info.count) }),
          h("dt", { text: "RMS" }),
          h("dd", { text: fixed(info.dispersion_rms, 3) }),
        ),
        h("p", { class: "tooltip__hint", text: "Clic para inspeccionar" }),
      );
    }
    tooltip.hidden = false;
    const W = S + M.l + M.r;
    const tw = tooltip.offsetWidth;
    const th = tooltip.offsetHeight;
    let x = p.x + 14;
    let y = p.y + 14;
    if (x + tw > W) x = p.x - tw - 14;
    if (y + th > S + M.t + M.b) y = p.y - th - 14;
    tooltip.style.transform = `translate(${Math.max(0, x)}px, ${Math.max(0, y)}px)`;
  }

  function finishBrush(): void {
    const run = state.run;
    const sc = state.scatter;
    if (!brush || !run || !sc) return;
    const xa = Math.min(brush.a[0], brush.b[0]);
    const xb = Math.max(brush.a[0], brush.b[0]);
    const ya = Math.min(brush.a[1], brush.b[1]);
    const yb = Math.max(brush.a[1], brush.b[1]);
    const counts = new Map<number, number>();
    let total = 0;
    for (let i = 0; i < run.labels.length; i++) {
      const c = run.labels[i];
      if (!visible(c)) continue;
      const x = sc.xy[i * 2];
      const y = sc.xy[i * 2 + 1];
      if (x >= xa && x <= xb && y >= ya && y <= yb) {
        counts.set(c, (counts.get(c) ?? 0) + 1);
        total++;
      }
    }
    const top = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6);
    const zoom = h("button", { type: "button", class: "btn btn--primary btn--sm", text: "Zoom a la región", disabled: total === 0 });
    const clear = h("button", { type: "button", class: "btn btn--ghost btn--sm", text: "Limpiar" });
    zoom.addEventListener("click", () => {
      const cx = (xa + xb) / 2;
      const cy = (ya + yb) / 2;
      const half = Math.max(xb - xa, yb - ya) / 2;
      view = { x0: cx - half, x1: cx + half, y0: cy - half, y1: cy + half };
      clearBrush();
      resetBtn.hidden = false;
      drawAxes();
      drawPoints();
    });
    clear.addEventListener("click", clearBrush);
    brushBar.replaceChildren(
      h("span", { class: "label", text: "Selección" }),
      h("span", { class: "brushbar__total num", text: `${int(total)} pts` }),
      h(
        "ul",
        { class: "mix" },
        ...top.map(([c, n]) =>
          h("li", { class: "mix__item num", html: `${markerSVG(c, 10)}${clusterName(c)} <b>${fixed((100 * n) / total, 0)}%</b>` }),
        ),
      ),
      h("div", { class: "brushbar__actions" }, zoom, clear),
    );
    brushBar.hidden = false;
  }

  function clearBrush(): void {
    brush = null;
    brushBar.hidden = true;
    requestOverlay();
  }

  overlay.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    const p = local(e);
    if (!inPlot(p)) return;
    dragStart = p;
    try {
      overlay.setPointerCapture(e.pointerId);
    } catch {
      /* puntero sin captura (sintético) */
    }
  });
  overlay.addEventListener("pointermove", (e) => {
    const p = local(e);
    if (dragStart && (Math.abs(p.x - dragStart.x) > 4 || Math.abs(p.y - dragStart.y) > 4)) {
      const cx = (v: number) => Math.max(M.l, Math.min(M.l + S, v));
      const cy = (v: number) => Math.max(M.t, Math.min(M.t + S, v));
      brush = { a: [ix(cx(dragStart.x)), iy(cy(dragStart.y))], b: [ix(cx(p.x)), iy(cy(p.y))] };
      tooltip.hidden = true;
      hoverPoint = hoverCentroid = -1;
      requestOverlay();
      return;
    }
    hitTest(p);
    overlay.style.cursor = hoverCentroid >= 0 ? "pointer" : "crosshair";
    showTooltip(p);
    requestOverlay();
  });
  overlay.addEventListener("pointerup", (e) => {
    const p = local(e);
    const wasDrag = brush && dragStart && (Math.abs(p.x - dragStart.x) > 4 || Math.abs(p.y - dragStart.y) > 4);
    dragStart = null;
    if (wasDrag) {
      finishBrush();
      return;
    }
    hitTest(p);
    if (hoverCentroid >= 0) set({ selected: hoverCentroid });
    else if (hoverPoint >= 0 && state.run) set({ selected: state.run.labels[hoverPoint] });
  });
  overlay.addEventListener("pointerleave", () => {
    hoverPoint = hoverCentroid = -1;
    tooltip.hidden = true;
    requestOverlay();
  });
  const resetView = () => {
    view = base;
    resetBtn.hidden = true;
    clearBrush();
    drawAxes();
    drawPoints();
  };
  overlay.addEventListener("dblclick", resetView);
  resetBtn.addEventListener("click", resetView);
  panel.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && brush) clearBrush();
  });

  /* ------------------------------------------------------------ leyenda */
  function buildLegend(): void {
    const run = state.run;
    if (!run) return;
    const all = h("button", { type: "button", class: "chip chip--all", "aria-pressed": "false", text: "Todos" });
    all.addEventListener("click", () => set({ isolated: new Set() }));
    const count = h("span", { class: "legend__count label num" });
    legendHead.replaceChildren(h("span", { class: "label", text: "Leyenda · clic para aislar" }), count, all);
    legend.replaceChildren(
      ...run.meta.clusters.map((_, c) => {
        const b = h("button", { type: "button", class: "chip num", "aria-pressed": "false", "data-cluster": c, html: `${markerSVG(c, 10)}${clusterName(c)}` });
        b.addEventListener("click", () => {
          const next = new Set(state.isolated);
          if (next.has(c)) next.delete(c);
          else next.add(c);
          set({ isolated: next.size === run.meta.k ? new Set() : next });
        });
        return b;
      }),
    );
    syncLegend();
  }
  function syncLegend(): void {
    const k = state.run?.meta.k ?? 0;
    for (const b of legend.querySelectorAll<HTMLButtonElement>(".chip")) {
      const c = Number(b.dataset.cluster);
      b.setAttribute("aria-pressed", String(state.isolated.has(c)));
      b.classList.toggle("is-off", state.isolated.size > 0 && !state.isolated.has(c));
    }
    const cnt = legendHead.querySelector(".legend__count");
    if (cnt) cnt.textContent = state.isolated.size ? `${state.isolated.size}/${k} aislados` : `${k}/${k} visibles`;
  }

  /* ------------------------------------------------------------ suscripciones */
  function updateNeighbors(): void {
    const run = state.run;
    const sc = state.scatter;
    neighborsXY = [];
    if (!run || !sc || state.selected === null) return;
    for (let n = 0; n < 6; n++) neighborsXY.push(project(sc.meta, run.neighbors, (state.selected * 6 + n) * 784));
  }

  function updateReadout(): void {
    const sc = state.scatter;
    const run = state.run;
    if (!sc || !run) return;
    readout.textContent = `${int(sc.meta.n_points)} PTS · ${run.meta.space} · ${METRICS[run.metric].short} · K=${run.meta.k}${state.live ? " · EN VIVO" : ""}`;
  }

  new ResizeObserver(() => layout()).observe(plot.parentElement as HTMLElement);

  subscribe((s, changed) => {
    if (changed.has("scatter") && s.scatter) {
      loadingSk.remove();
      computeBase();
      if (s.run) {
        indexClusters();
        updateNeighbors();
        updateReadout();
      }
      layout();
    }
    if (changed.has("run") && s.run) {
      indexClusters();
      buildLegend();
      snapShown = -1;
      syncCentroids(false);
      clearBrush();
      updateNeighbors();
      updateReadout();
      drawPoints();
    }
    if (changed.has("iter")) syncCentroids(true);
    if (changed.has("selected")) {
      updateNeighbors();
      drawPoints();
      requestOverlay();
    }
    if (changed.has("isolated")) {
      syncLegend();
      drawPoints();
      requestOverlay();
    }
    if (changed.has("probe")) requestOverlay();
  });
}
