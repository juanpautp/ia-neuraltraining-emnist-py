#!/usr/bin/env node
/**
 * Pieza de motion design "Banco de ensayo": convergencia real de K-Means (Lloyd) en 1080p60.
 *
 *   node scripts/render_convergence_video.mjs [--run raw_784d_k20] [--seconds 10] [--fps 60]
 *
 * - Datos 100 % reales de artifacts/: puntos PCA(2) de scatter_base, asignación final,
 *   historial de inercia y snapshots de centroides (posiciones 2D e imágenes 28×28).
 * - Render determinista: cada fotograma es una función pura de t (Canvas 2D en Chromium headless),
 *   capturado con Playwright y codificado por ffmpeg (H.264, yuv420p, faststart).
 * - El ruido inicial de la matriz de centroides es solo una transición visual de entrada
 *   (0.6–1.8 s); a partir de ahí cada imagen es el snapshot real interpolado por iteración.
 * Salida: frontend/public/convergence.mp4 (+ convergence-poster.jpg) y exports/convergence.mp4.
 * Una línea por paso.
 */
import { spawn, spawnSync } from "node:child_process";
import { copyFileSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const FRONT = join(ROOT, "frontend");
const ART = join(ROOT, "artifacts");
const require = createRequire(join(FRONT, "package.json"));
const { chromium } = require("playwright");
const log = (m) => console.log(`[video] ${m}`);

const argv = process.argv.slice(2);
const opt = (name, def) => (argv.includes(name) ? argv[argv.indexOf(name) + 1] : def);
const RUN = opt("--run", "raw_784d_k20");
const SECONDS = Number(opt("--seconds", 10));
const FPS = Number(opt("--fps", 60));
const W = 1920;
const H = 1080;
const OUT_PUBLIC = join(FRONT, "public", "convergence.mp4");
const OUT_EXPORT = join(ROOT, "exports", "convergence.mp4");
const OUT_POSTER = join(FRONT, "public", "convergence-poster.jpg");

/* ------------------------------------------------------------ ffmpeg */
if (spawnSync("ffmpeg", ["-version"]).status !== 0) {
  console.error("ffmpeg no está instalado. Instálalo con:  brew install ffmpeg");
  process.exit(1);
}

/* ------------------------------------------------------------ datos reales */
function section(buf, sec) {
  const n = sec.shape.reduce((a, b) => a * b, 1);
  const ab = buf.buffer.slice(buf.byteOffset + sec.offset, buf.byteOffset + sec.offset + n * { u1: 1, "<u4": 4, "<f4": 4, "<f2": 2 }[sec.dtype]);
  return { u1: () => new Uint8Array(ab), "<u4": () => new Uint32Array(ab), "<f4": () => new Float32Array(ab) }[sec.dtype]();
}
const manifest = JSON.parse(readFileSync(join(ART, "manifest.json"), "utf8"));
const entry = manifest.runs.find((r) => r.id === RUN);
if (!entry) throw new Error(`Corrida ${RUN} no existe en manifest.json`);
const sj = JSON.parse(readFileSync(join(ART, manifest.scatter.json), "utf8"));
const sb = readFileSync(join(ART, manifest.scatter.bin));
const rj = JSON.parse(readFileSync(join(ART, entry.json), "utf8"));
const rb = readFileSync(join(ART, entry.bin));
const xy = section(sb, sj.bin.sections.xy);
const labels = section(rb, rj.bin.sections.sample_labels);
const snapImgs = section(rb, rj.bin.sections.snapshots);
const k = rj.k;
// 12 centroides para la matriz: los de mayor población final (criterio sin etiquetas)
const pick = rj.clusters
  .map((c) => c.id)
  .sort((a, b) => rj.clusters[b].count - rj.clusters[a].count)
  .slice(0, 12)
  .sort((a, b) => a - b);
const data = {
  run: RUN,
  space: rj.space,
  k,
  seed: rj.seed,
  nTrain: manifest.n_train,
  ev: sj.explained_variance_ratio,
  extent: sj.extent,
  xy: Array.from(xy, (v) => Math.round(v * 1000) / 1000),
  labels: Array.from(labels),
  history: rj.history.map((h) => ({ iter: h.iter, inertia: h.inertia, delta: h.delta, changed: h.changed, converged: h.converged })),
  snaps: rj.snapshots.map((s) => ({ iter: s.iter, xy: s.xy })),
  imgs: Buffer.from(snapImgs).toString("base64"),
  pick,
  counts: rj.clusters.map((c) => c.count),
};
log(`datos: ${RUN} · k=${k} · ${data.history.length - 1} iteraciones · ${data.snaps.length} snapshots · ${labels.length} puntos`);

/* ------------------------------------------------------------ fuentes (IBM Plex, embebidas) */
const font = (pkg, file) =>
  readFileSync(join(FRONT, "node_modules", "@fontsource", pkg, "files", file)).toString("base64");
const FONTS = {
  mono400: font("ibm-plex-mono", "ibm-plex-mono-latin-400-normal.woff2"),
  mono500: font("ibm-plex-mono", "ibm-plex-mono-latin-500-normal.woff2"),
  sans600: font("ibm-plex-sans", "ibm-plex-sans-latin-600-normal.woff2"),
};

/* ------------------------------------------------------------ escena */
const SCENE = String.raw`
const T = { paper:"#F3F0E8", raised:"#FBF9F4", sunken:"#E8E4D9", grid:"#D9D4C5", ink:"#14130F", ink2:"#4A473E", ink3:"#7A766A",
  signal:"#E2380B", signalInk:"#FFFFFF", wash:"#FBE3DA", ok:"#1F7A4D",
  seq:["#F3F0E8","#E9C9A6","#D98B52","#B8451E","#5E1E0E","#14130F"],
  c:["#E2380B","#0F7B8A","#C99A06","#2E5A3C","#B04A87","#6B4F2A","#3D7FC1","#8A8F1F","#D9783B","#4B5563"] };
const MONO = '"Plex Mono", monospace', SANS = '"Plex Sans", sans-serif';
let D, imgs, ctx, lut, tile, tctx, noise;
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const ease = (u) => (u < 0.5 ? 4 * u * u * u : 1 - (-2 * u + 2) ** 3 / 2);
const out = (u) => 1 - (1 - u) ** 3;
const seg = (t, a, b) => clamp((t - a) / (b - a));
const hex = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
const fmtSci = (n) => { const e = Math.floor(Math.log10(n)); return (n / 10 ** e).toFixed(3) + "e" + e; };
const fmtInt = (n) => String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, " ");
const pad = (n) => String(n).padStart(2, "0");

window.init = async (data) => {
  D = data;
  const bin = atob(D.imgs); imgs = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) imgs[i] = bin.charCodeAt(i);
  const cv = document.getElementById("c"); ctx = cv.getContext("2d");
  tile = document.createElement("canvas"); tile.width = tile.height = 28; tctx = tile.getContext("2d");
  const stops = T.seq.map(hex); lut = new Uint8ClampedArray(256 * 3);
  for (let v = 0; v < 256; v++) { const t = (v / 255) * 5, i = Math.min(4, Math.floor(t)), f = t - i;
    for (let c = 0; c < 3; c++) lut[v * 3 + c] = stops[i][c] + (stops[i + 1][c] - stops[i][c]) * f; }
  let s = 1234567; noise = new Uint8Array(12 * 784);
  for (let i = 0; i < noise.length; i++) { s = (s * 1103515245 + 12345) & 0x7fffffff; noise[i] = (s >> 8) & 255; }
  await document.fonts.ready;
};

// ---------------------------------------------------------- tiempo → iteración
const N = () => D.history.length - 1;
const ITER_A = 1.8, ITER_B = 8.4;
const iterAt = (t) => N() * Math.pow(seg(t, ITER_A, ITER_B), 1.45);
function snapPos(it) {
  const S = D.snaps; let a = 0;
  for (let i = 0; i < S.length; i++) if (S[i].iter <= it) a = i;
  const b = Math.min(S.length - 1, a + 1);
  const f = b === a ? 0 : clamp((it - S[a].iter) / (S[b].iter - S[a].iter));
  return { a, b, f };
}
function centroidXY(c, it) {
  const { a, b, f } = snapPos(it), A = D.snaps[a].xy[c], B = D.snaps[b].xy[c];
  return [A[0] + (B[0] - A[0]) * f, A[1] + (B[1] - A[1]) * f];
}

// ---------------------------------------------------------- geometría del mapa
const MAP = { x: 80, y: 180, s: 800 };
let dom;
function domain() {
  if (dom) return dom;
  const { x, y } = D.extent; const span = Math.max(x[1] - x[0], y[1] - y[0]) * 1.06;
  const cx = (x[0] + x[1]) / 2, cy = (y[0] + y[1]) / 2;
  return (dom = { x0: cx - span / 2, x1: cx + span / 2, y0: cy - span / 2, y1: cy + span / 2 });
}
const px = (v) => MAP.x + ((v - domain().x0) / (domain().x1 - domain().x0)) * MAP.s;
const py = (v) => MAP.y + (1 - (v - domain().y0) / (domain().y1 - domain().y0)) * MAP.s;

function shape(i, x, y, r) {
  const sh = Math.floor(i / 10) % 5;
  if (sh === 0) { ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, Math.PI * 2); }
  else if (sh === 1) { const s = r * 0.9; ctx.rect(x - s, y - s, 2 * s, 2 * s); }
  else if (sh === 2) { const s = r * 1.25; ctx.moveTo(x, y - s); ctx.lineTo(x + s, y); ctx.lineTo(x, y + s); ctx.lineTo(x - s, y); ctx.closePath(); }
  else if (sh === 3) { const s = r * 1.3; ctx.moveTo(x, y - s); ctx.lineTo(x + s * 0.94, y + s * 0.62); ctx.lineTo(x - s * 0.94, y + s * 0.62); ctx.closePath(); }
  else { const a = r * 1.2, b = r * 0.42; ctx.rect(x - b, y - a, 2 * b, 2 * a); ctx.rect(x - a, y - b, 2 * a, 2 * b); }
}

function label(text, x, y, opts = {}) {
  ctx.font = (opts.weight || 400) + " " + (opts.size || 15) + "px " + (opts.font || MONO);
  ctx.fillStyle = opts.color || T.ink3; ctx.textAlign = opts.align || "left"; ctx.textBaseline = "alphabetic";
  if (opts.spacing !== undefined) ctx.letterSpacing = opts.spacing + "px"; else ctx.letterSpacing = "0px";
  ctx.fillText(text, x, y);
  ctx.letterSpacing = "0px";
}

// ---------------------------------------------------------- fotograma
window.renderFrame = (t) => {
  ctx.fillStyle = T.paper; ctx.fillRect(0, 0, 1920, 1080);
  const intro = out(seg(t, 0, 0.9));
  const it = iterAt(t), iInt = Math.min(N(), Math.floor(it + 1e-6));
  const prog = it / N();
  const done = t >= ITER_B + 0.05;

  // cabecera
  ctx.globalAlpha = intro;
  ctx.beginPath(); ctx.arc(98, 92, 14, 0, Math.PI * 2); ctx.lineWidth = 3; ctx.strokeStyle = T.ink; ctx.stroke();
  ctx.beginPath(); ctx.arc(98, 92, 7, 0, Math.PI * 2); ctx.fillStyle = T.signal; ctx.fill();
  label("Banco de ensayo", 128, 101, { font: SANS, weight: 600, size: 30, color: T.ink });
  label("K-MEANS · EMNIST BALANCED · " + D.space + " · K=" + D.k + " · SEED " + D.seed, 380, 100, { size: 15, spacing: 1.6 });
  label("FIG. V1 · CONVERGENCIA DE LLOYD", 1840, 100, { size: 15, spacing: 1.6, align: "right" });
  ctx.globalAlpha = 1;
  ctx.fillStyle = T.ink; ctx.fillRect(80, 136, 1760 * intro, 2);

  // marco del mapa
  const fr = out(seg(t, 0.2, 1.1));
  ctx.save(); ctx.globalAlpha = fr;
  ctx.fillStyle = T.raised; ctx.fillRect(MAP.x, MAP.y, MAP.s, MAP.s);
  ctx.strokeStyle = T.grid; ctx.lineWidth = 1; ctx.beginPath();
  for (let i = 1; i < 10; i++) { const p = Math.round(MAP.x + (i / 10) * MAP.s) + 0.5, q = Math.round(MAP.y + (i / 10) * MAP.s) + 0.5;
    ctx.moveTo(p, MAP.y); ctx.lineTo(p, MAP.y + MAP.s * fr); ctx.moveTo(MAP.x, q); ctx.lineTo(MAP.x + MAP.s * fr, q); }
  ctx.stroke();
  ctx.strokeStyle = T.ink; ctx.lineWidth = 1.5; ctx.strokeRect(MAP.x + 0.75, MAP.y + 0.75, MAP.s - 1.5, MAP.s - 1.5);
  label("PC1 · " + (D.ev[0] * 100).toFixed(1) + "% var", MAP.x + MAP.s, MAP.y + MAP.s + 30, { size: 14, spacing: 1.4, align: "right" });
  ctx.save(); ctx.translate(MAP.x - 14, MAP.y); ctx.rotate(-Math.PI / 2);
  label("PC2 · " + (D.ev[1] * 100).toFixed(1) + "% var", 0, 0, { size: 14, spacing: 1.4, align: "right" }); ctx.restore();
  label("6 000 MUESTRAS · PLANO PCA(2) DE X_TRAIN", MAP.x, MAP.y + MAP.s + 30, { size: 14, spacing: 1.4 });
  ctx.restore();

  // puntos: neutros → color de su clúster a medida que converge
  ctx.save(); ctx.beginPath(); ctx.rect(MAP.x, MAP.y, MAP.s, MAP.s); ctx.clip();
  const pa = out(seg(t, 0.5, 1.6));
  const colorMix = ease(clamp(prog * 1.15));
  if (pa > 0) {
    ctx.globalAlpha = pa * 0.35 * (1 - colorMix); ctx.fillStyle = T.ink3; ctx.beginPath();
    for (let i = 0; i < D.labels.length; i++) { const x = px(D.xy[2 * i]), y = py(D.xy[2 * i + 1]); ctx.moveTo(x + 2.4, y); ctx.arc(x, y, 2.4, 0, Math.PI * 2); }
    ctx.fill();
    for (let c = 0; c < D.k; c++) {
      ctx.globalAlpha = pa * 0.7 * colorMix; ctx.fillStyle = T.c[c % 10]; ctx.beginPath();
      for (let i = 0; i < D.labels.length; i++) if (D.labels[i] === c) shape(c, px(D.xy[2 * i]), py(D.xy[2 * i + 1]), 3);
      ctx.fill();
    }
  }
  ctx.globalAlpha = 1;

  // estelas + centroides
  const ca = out(seg(t, 1.2, 1.9));
  if (ca > 0) {
    const tail = 26, dt = 1 / 60 * 2.2;
    for (let c = 0; c < D.k; c++) {
      for (let j = tail; j > 0; j--) {
        const t0 = Math.max(ITER_A, t - j * dt), t1 = Math.max(ITER_A, t - (j - 1) * dt);
        const a = centroidXY(c, iterAt(t0)), b = centroidXY(c, iterAt(t1));
        ctx.globalAlpha = ca * (1 - j / tail) * 0.85; ctx.strokeStyle = T.ink2; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(px(a[0]), py(a[1])); ctx.lineTo(px(b[0]), py(b[1])); ctx.stroke();
      }
    }
    ctx.globalAlpha = ca;
    for (let c = 0; c < D.k; c++) {
      const p = centroidXY(c, it), x = px(p[0]), y = py(p[1]);
      const hot = D.pick.includes(c);
      ctx.beginPath(); ctx.arc(x, y, 12, 0, Math.PI * 2); ctx.fillStyle = T.paper; ctx.fill();
      ctx.lineWidth = 7; ctx.strokeStyle = T.paper; ctx.stroke();
      ctx.lineWidth = 2.5; ctx.strokeStyle = done ? T.ink : T.ink; ctx.stroke();
      ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x - 7, y); ctx.lineTo(x + 7, y); ctx.moveTo(x, y - 7); ctx.lineTo(x, y + 7); ctx.stroke();
      ctx.beginPath(); shape(c, x, y, 3.6); ctx.fillStyle = T.c[c % 10]; ctx.fill();
      if (hot && ca > 0.9) label("C" + pad(c), x + 16, y - 12, { size: 13, color: T.ink2, weight: 500 });
    }
  }
  ctx.restore(); ctx.globalAlpha = 1;

  // lectura mono
  const RX = 1060;
  const ra = out(seg(t, 0.6, 1.4));
  ctx.globalAlpha = ra;
  const row = D.history[iInt];
  const reads = [
    ["ITER", pad(iInt) + "/" + pad(N())],
    ["INERCIA", fmtSci(row.inertia)],
    ["Δ", row.delta === null ? "—" : (row.delta * 100 < 0 ? "−" : "+") + Math.abs(row.delta * 100).toFixed(Math.abs(row.delta * 100) < 0.1 ? 3 : 1) + "%"],
    ["CAMBIOS", fmtInt(row.changed)],
  ];
  reads.forEach(([k, v], i) => {
    const x = RX + i * 195;
    label(k, x, 196, { size: 15, spacing: 1.6 });
    label(v, x, 246, { size: 40, weight: 500, color: k === "Δ" && row.delta !== null && row.delta < 0 ? T.ok : T.ink });
    if (i) { ctx.fillStyle = T.grid; ctx.fillRect(x - 20, 178, 1, 76); }
  });

  // sparkline de inercia
  const SX = RX, SY = 290, SW = 780, SH = 70;
  // eje Y desde la iteración 1: la caída 0→1 (siembra k-means++) aplastaría el resto de la curva
  const hs = D.history.map((h) => h.inertia), lo = Math.min(...hs), hi = Math.max(...hs.slice(1));
  const sxp = (i) => SX + (i / N()) * SW, syp = (v) => Math.max(SY + 2, SY + 6 + (1 - (v - lo) / (hi - lo)) * (SH - 12));
  ctx.strokeStyle = T.grid; ctx.lineWidth = 1; ctx.strokeRect(SX + 0.5, SY + 0.5, SW, SH);
  ctx.strokeStyle = T.ink; ctx.lineWidth = 2; ctx.beginPath();
  const upto = Math.min(N(), it);
  for (let i = 0; i <= Math.floor(upto); i++) { const X = sxp(i), Y = syp(hs[i]); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
  if (upto < N()) { const f = upto - Math.floor(upto), a = hs[Math.floor(upto)], b = hs[Math.floor(upto) + 1]; ctx.lineTo(sxp(upto), syp(a + (b - a) * f)); }
  ctx.stroke();
  { const f = upto - Math.floor(upto), a = hs[Math.floor(upto)], b = hs[Math.min(N(), Math.floor(upto) + 1)];
    ctx.beginPath(); ctx.arc(sxp(upto), syp(a + (b - a) * f), 5, 0, Math.PI * 2); ctx.fillStyle = T.signal; ctx.fill(); }
  label("INERCIA Σ‖x − c‖² POR ITERACIÓN · EJE Y DESDE ITER 1", SX, SY + SH + 26, { size: 14, spacing: 1.4 });
  ctx.globalAlpha = 1;

  // matriz de 12 centroides 28×28
  const MX = RX + 66, MY = 446, CS = 128, GX = 44, GY = 56;
  label("CENTROIDES 28×28 · 12 DE " + D.k + " · SNAPSHOT ITER " + pad(D.snaps[snapPos(it).a].iter), RX, MY - 26, { size: 15, spacing: 1.6, color: T.ink2 });
  const reveal = seg(t, 0.6, 1.8);
  const { a, b, f } = snapPos(it);
  const img = tctx.createImageData(28, 28);
  D.pick.forEach((c, n) => {
    const col = n % 4, rowi = Math.floor(n / 4);
    const x = MX + col * (CS + GX), y = MY + rowi * (CS + GY);
    const appear = out(seg(t, 0.6 + n * 0.04, 1.2 + n * 0.04));
    if (appear <= 0) return;
    ctx.globalAlpha = appear;
    const oa = (a * D.k + c) * 784, ob = (b * D.k + c) * 784;
    const nz = 1 - ease(clamp(reveal * 1.05 - n * 0.015));
    for (let p = 0; p < 784; p++) {
      let v = imgs[oa + p] + (imgs[ob + p] - imgs[oa + p]) * f;
      v = v * (1 - nz) + noise[n * 784 + p] * nz;
      const q = Math.max(0, Math.min(255, Math.round(v))) * 3;
      img.data[p * 4] = lut[q]; img.data[p * 4 + 1] = lut[q + 1]; img.data[p * 4 + 2] = lut[q + 2]; img.data[p * 4 + 3] = 255;
    }
    tctx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tile, x, y, CS, CS);
    ctx.strokeStyle = T.grid; ctx.lineWidth = 1; ctx.strokeRect(x - 0.5, y - 0.5, CS + 1, CS + 1);
    ctx.fillStyle = T.c[c % 10]; ctx.fillRect(x, y + CS + 6, CS, 4);
    ctx.beginPath(); shape(c, x + 6, y + CS + 28, 5); ctx.fill();
    label("C" + pad(c), x + 18, y + CS + 33, { size: 15, weight: 500, color: T.ink });
    label("n=" + fmtInt(D.counts[c]), x + CS, y + CS + 33, { size: 13, align: "right" });
  });
  ctx.globalAlpha = 1;

  // cinta de iteraciones
  const TX = 80, TY = 1030, TW = 1760;
  ctx.fillStyle = T.sunken; ctx.fillRect(TX, TY - 3, TW, 6);
  ctx.fillStyle = T.ink; ctx.fillRect(TX, TY - 3, TW * (it / N()), 6);
  for (let i = 0; i <= N(); i++) { const X = Math.round(TX + (i / N()) * TW) + 0.5, snap = D.snaps.some((s) => s.iter === i);
    ctx.fillStyle = snap ? T.ink3 : T.grid; ctx.fillRect(X - 0.5, TY - 16, 1, snap ? 9 : 6); }
  const thx = TX + (it / N()) * TW;
  ctx.fillStyle = T.signal; ctx.fillRect(thx - 9, TY - 9, 18, 18);
  ctx.strokeStyle = T.raised; ctx.lineWidth = 2; ctx.strokeRect(thx - 8, TY - 8, 16, 16);
  label("ITERACIÓN", TX, TY + 34, { size: 13, spacing: 1.4 });
  label("LLOYD FULL-BATCH · K-MEANS++ · n_init=1 · TOL 1e-4", TX + TW, TY + 34, { size: 13, spacing: 1.4, align: "right" });

  // sello CONVERGIDO + pie
  if (done && D.history[N()].converged) {
    const s = out(seg(t, ITER_B + 0.05, ITER_B + 0.45));
    ctx.save(); ctx.globalAlpha = s;
    const sx = RX + 600, sy = SY + SH + 2;
    ctx.translate(sx + 90, sy + 22); ctx.scale(1.25 - 0.25 * s, 1.25 - 0.25 * s); ctx.translate(-(sx + 90), -(sy + 22));
    ctx.strokeStyle = T.ok; ctx.lineWidth = 2; ctx.strokeRect(sx, sy, 180, 40);
    label("CONVERGIDO", sx + 90, sy + 27, { size: 17, weight: 500, color: T.ok, align: "center", spacing: 2.4 });
    ctx.restore();
    const e = out(seg(t, ITER_B + 0.4, ITER_B + 1.0));
    ctx.globalAlpha = e;
    ctx.fillStyle = T.raised; ctx.fillRect(MAP.x + 120, MAP.y + MAP.s - 64, MAP.s - 240, 56);
    ctx.strokeStyle = T.ink; ctx.lineWidth = 1; ctx.strokeRect(MAP.x + 120.5, MAP.y + MAP.s - 63.5, MAP.s - 241, 55);
    label(fmtInt(D.nTrain) + " muestras · 784 píxeles · 0 etiquetas", MAP.x + MAP.s / 2, MAP.y + MAP.s - 24, { font: SANS, weight: 600, size: 26, color: T.ink, align: "center" });
    ctx.globalAlpha = 1;
  }
};
`;

const HTML = `<!doctype html><html><head><meta charset="utf-8"><style>
@font-face{font-family:"Plex Mono";font-weight:400;src:url(data:font/woff2;base64,${FONTS.mono400}) format("woff2")}
@font-face{font-family:"Plex Mono";font-weight:500;src:url(data:font/woff2;base64,${FONTS.mono500}) format("woff2")}
@font-face{font-family:"Plex Sans";font-weight:600;src:url(data:font/woff2;base64,${FONTS.sans600}) format("woff2")}
html,body{margin:0;background:#F3F0E8}canvas{display:block}
body{font-variant-numeric:tabular-nums slashed-zero}
</style></head><body><canvas id="c" width="${W}" height="${H}"></canvas>
<span style="font:400 1px 'Plex Mono';position:absolute;opacity:0">0</span><span style="font:500 1px 'Plex Mono';position:absolute;opacity:0">0</span><span style="font:600 1px 'Plex Sans';position:absolute;opacity:0">0</span>
<script>${SCENE}</script></body></html>`;

/* ------------------------------------------------------------ render */
mkdirSync(dirname(OUT_PUBLIC), { recursive: true });
mkdirSync(dirname(OUT_EXPORT), { recursive: true });
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
await page.setContent(HTML);
await page.evaluate((d) => window.init(d), data);
await page.evaluate(() => document.fonts.ready);

// Modo revisión: --stills 0.5,2,5,9.5 [--stills-dir ruta] guarda PNG de esos instantes y termina.
const stills = opt("--stills", "");
if (stills) {
  const dir = opt("--stills-dir", join(ROOT, ".jury"));
  mkdirSync(dir, { recursive: true });
  for (const s of stills.split(",").map(Number)) {
    await page.evaluate((t) => window.renderFrame(t), s);
    await page.screenshot({ path: join(dir, `video-t${s.toFixed(2)}.png`), clip: { x: 0, y: 0, width: W, height: H } });
  }
  await browser.close();
  if (errors.length) throw new Error(`errores en la escena: ${errors.join(" | ")}`);
  log(`fotogramas de revisión: ${stills} → ${dir}`);
  process.exit(0);
}

const ff = spawn(
  "ffmpeg",
  ["-y", "-loglevel", "error", "-nostats", "-f", "image2pipe", "-framerate", String(FPS), "-i", "-",
    "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-tune", "animation", "-pix_fmt", "yuv420p",
    "-movflags", "+faststart", "-r", String(FPS), OUT_PUBLIC],
  { stdio: ["pipe", "ignore", "inherit"] },
);
const done = new Promise((res, rej) => ff.on("close", (c) => (c === 0 ? res() : rej(new Error(`ffmpeg salió con ${c}`)))));

const frames = Math.round(SECONDS * FPS);
const t0 = Date.now();
for (let f = 0; f < frames; f++) {
  await page.evaluate((t) => window.renderFrame(t), f / FPS);
  const png = await page.screenshot({ type: "png", clip: { x: 0, y: 0, width: W, height: H } });
  if (!ff.stdin.write(png)) await new Promise((r) => ff.stdin.once("drain", r));
}
ff.stdin.end();
await done;
await browser.close();
if (errors.length) throw new Error(`errores en la escena: ${errors.join(" | ")}`);

copyFileSync(OUT_PUBLIC, OUT_EXPORT);
// póster del modal: último fotograma (estado CONVERGIDO), JPEG ligero a 1280 px
spawnSync("ffmpeg", ["-y", "-loglevel", "error", "-sseof", "-0.1", "-i", OUT_PUBLIC, "-frames:v", "1", "-vf", "scale=1280:-2", "-q:v", "4", OUT_POSTER]);
const mb = (statSync(OUT_PUBLIC).size / 1e6).toFixed(2);
log(`render: ${frames} fotogramas ${W}×${H} @ ${FPS} fps en ${((Date.now() - t0) / 1000).toFixed(1)} s · ${mb} MB`);
log(`salida: frontend/public/convergence.mp4 (+ póster) · copia: exports/convergence.mp4`);
