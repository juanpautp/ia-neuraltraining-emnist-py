/**
 * Lienzo de dibujo 280×280 reutilizable (DESIGN.md §7): K-Means, KNN y MLP comparten el mismo
 * preprocesado EMNIST (caja del trazo → lado mayor a 24 px, centrada en 28×28, tinta = 1, papel = 0).
 * El componente solo produce la entrada 28×28; cada módulo decide qué hacer con ella.
 */
import { fitCanvas, h } from "../lib/dom";
import { glyphCanvas, paintGlyph } from "../lib/glyph";
import { token } from "../lib/palette";

export const SIZE = 280;
const BRUSH = 22;
const FIT = 24;

export /** Rasteriza el canvas de tinta a 28×28 por promedio de área (determinista). */
function preprocess(ink: HTMLCanvasElement): Float32Array | null {
  const ctx = ink.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;
  const { data } = ctx.getImageData(0, 0, SIZE, SIZE);
  let x0 = SIZE;
  let y0 = SIZE;
  let x1 = -1;
  let y1 = -1;
  for (let y = 0; y < SIZE; y++)
    for (let x = 0; x < SIZE; x++)
      if (data[(y * SIZE + x) * 4 + 3] > 8) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1;
  const hh = y1 - y0 + 1;
  const s = FIT / Math.max(w, hh);
  const ox = 14 - (w * s) / 2;
  const oy = 14 - (hh * s) / 2;
  const acc = new Float32Array(784);
  const area = s * s;
  for (let y = y0; y <= y1; y++) {
    const ty0 = oy + (y - y0) * s;
    for (let x = x0; x <= x1; x++) {
      const a = data[(y * SIZE + x) * 4 + 3] / 255;
      if (!a) continue;
      // reparte el píxel fuente entre las celdas destino que cubre
      const tx0 = ox + (x - x0) * s;
      const cx0 = Math.floor(tx0);
      const cy0 = Math.floor(ty0);
      const cx1 = Math.floor(tx0 + s - 1e-9);
      const cy1 = Math.floor(ty0 + s - 1e-9);
      for (let cy = cy0; cy <= cy1; cy++) {
        const fy = Math.min(ty0 + s, cy + 1) - Math.max(ty0, cy);
        for (let cx = cx0; cx <= cx1; cx++) {
          const fx = Math.min(tx0 + s, cx + 1) - Math.max(tx0, cx);
          if (cx >= 0 && cx < 28 && cy >= 0 && cy < 28) acc[cy * 28 + cx] += (a * fx * fy) / area;
        }
      }
    }
  }
  // suavizado 3×3 (EMNIST aplica desenfoque gaussiano) y normalización a máx. 1
  const out = new Float32Array(784);
  const k = [1, 2, 1];
  let max = 0;
  for (let y = 0; y < 28; y++)
    for (let x = 0; x < 28; x++) {
      let v = 0;
      let wsum = 0;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const yy = y + dy;
          const xx = x + dx;
          if (yy < 0 || yy > 27 || xx < 0 || xx > 27) continue;
          const wgt = k[dy + 1] * k[dx + 1];
          v += acc[yy * 28 + xx] * wgt;
          wsum += wgt;
        }
      out[y * 28 + x] = v / wsum;
      if (out[y * 28 + x] > max) max = out[y * 28 + x];
    }
  if (max <= 0) return null;
  for (let i = 0; i < 784; i++) out[i] = Math.min(1, (out[i] / max) * 1.15);
  return out;
}

export interface DrawPadOptions {
  /** Id único del interruptor de rejilla (hay varios lienzos en la página). */
  id: string;
  /** Entrada 28×28 (null = lienzo vacío). `final` = el trazo terminó o se borró. */
  onInk: (x: Float32Array | null, final: boolean) => void;
  /** Botones extra junto a «Borrar» (p. ej. «Asignar cluster»). */
  actions?: HTMLElement[];
}

export interface DrawPad {
  /** Marco del lienzo + acciones (`.draw__pad`). */
  pad: HTMLElement;
  /** Vista previa 28×28 (`.draw__input`), sin la nota de cálculo: cada módulo añade la suya. */
  input: HTMLElement;
  preview: HTMLCanvasElement;
  view: HTMLCanvasElement;
  read: () => Float32Array | null;
  hasInk: () => boolean;
  clear: () => void;
  setPreview: (x: Float32Array | null) => void;
  /** Bloquea/desbloquea el dibujo (p. ej. sin modelo activo). */
  setDisabled: (disabled: boolean, reason?: string) => void;
}

export function createDrawPad(opts: DrawPadOptions): DrawPad {
  const view = h("canvas", { class: "draw__canvas", tabindex: 0, "aria-label": "Lienzo de dibujo de 280 por 280. Dibuja un carácter con el puntero; Supr borra." });
  const ink = document.createElement("canvas");
  ink.width = SIZE;
  ink.height = SIZE;
  const empty = h("p", { class: "draw__empty", text: "Dibuja un carácter" });
  const gridToggle = h("input", { type: "checkbox", id: opts.id, checked: true });
  const clearBtn = h("button", { type: "button", class: "btn btn--secondary", text: "Borrar" });
  const preview = glyphCanvas("glyph glyph--preview");
  preview.setAttribute("role", "img");
  preview.setAttribute("aria-label", "Entrada 28 por 28 que recibe el modelo");

  const pad = h(
    "div",
    { class: "draw__pad" },
    h("div", { class: "draw__frame" }, view, empty, h("span", { class: "reg reg--tl" }), h("span", { class: "reg reg--tr" }), h("span", { class: "reg reg--bl" }), h("span", { class: "reg reg--br" })),
    h("div", { class: "draw__actions" }, clearBtn, ...(opts.actions ?? []), h("label", { class: "check", for: opts.id }, gridToggle, h("span", { text: "Rejilla 28×28" }))),
  );
  const input = h("div", { class: "draw__input" }, h("p", { class: "label", text: "Entrada 28×28" }), preview);

  let drawing = false;
  let disabled = false;
  let last: { x: number; y: number } | null = null;
  let hasInk = false;
  let pending = 0;

  const repaint = () => {
    const ctx = fitCanvas(view, SIZE, SIZE);
    ctx.clearRect(0, 0, SIZE, SIZE);
    ctx.fillStyle = token("paper-raised");
    ctx.fillRect(0, 0, SIZE, SIZE);
    if (gridToggle.checked) {
      ctx.globalAlpha = 0.4;
      ctx.strokeStyle = token("grid-line");
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 1; i < 28; i++) {
        const p = Math.round((i * SIZE) / 28) + 0.5;
        ctx.moveTo(p, 0);
        ctx.lineTo(p, SIZE);
        ctx.moveTo(0, p);
        ctx.lineTo(SIZE, p);
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
      // caja útil de 24 px (margen EMNIST de 2 px)
      ctx.strokeStyle = token("ink-3");
      ctx.setLineDash([3, 4]);
      const m = (2 * SIZE) / 28;
      ctx.strokeRect(m + 0.5, m + 0.5, SIZE - 2 * m - 1, SIZE - 2 * m - 1);
      ctx.setLineDash([]);
    }
    ctx.drawImage(ink, 0, 0, SIZE, SIZE);
    empty.hidden = hasInk;
  };

  const strokeTo = (p: { x: number; y: number }) => {
    const ctx = ink.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    ctx.strokeStyle = token("ink");
    ctx.fillStyle = token("ink");
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = BRUSH;
    ctx.beginPath();
    if (last) {
      ctx.moveTo(last.x, last.y);
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
    } else {
      ctx.arc(p.x, p.y, BRUSH / 2, 0, Math.PI * 2);
      ctx.fill();
    }
    last = p;
    hasInk = true;
  };

  const pos = (e: PointerEvent) => {
    const r = view.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * SIZE, y: ((e.clientY - r.top) / r.height) * SIZE };
  };
  const read = () => (hasInk ? preprocess(ink) : null);
  const emit = (final: boolean) => {
    pending = 0;
    opts.onInk(read(), final);
  };
  const schedule = () => {
    if (!pending) pending = requestAnimationFrame(() => emit(false));
  };

  view.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || disabled) return;
    try {
      view.setPointerCapture(e.pointerId);
    } catch {
      /* puntero sintético sin captura */
    }
    drawing = true;
    last = null;
    strokeTo(pos(e));
    repaint();
    schedule();
  });
  view.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    const coalesced = e.getCoalescedEvents?.() ?? [];
    for (const ev of coalesced.length ? coalesced : [e]) strokeTo(pos(ev));
    repaint();
    schedule();
  });
  const end = () => {
    if (!drawing) return;
    drawing = false;
    last = null;
    if (pending) cancelAnimationFrame(pending);
    emit(true);
  };
  view.addEventListener("pointerup", end);
  view.addEventListener("pointercancel", end);

  const clear = () => {
    ink.getContext("2d")?.clearRect(0, 0, SIZE, SIZE);
    hasInk = false;
    repaint();
    if (pending) cancelAnimationFrame(pending);
    pending = 0;
    opts.onInk(null, true);
  };
  clearBtn.addEventListener("click", clear);
  gridToggle.addEventListener("change", repaint);
  document.addEventListener("keydown", (e) => {
    // solo el lienzo visible reacciona a Supr (hay uno por módulo)
    if ((e.key === "Delete" || e.key === "Backspace") && (e.target === view || (e.target === document.body && view.offsetParent !== null))) {
      e.preventDefault();
      clear();
    }
  });

  repaint();
  return {
    pad,
    input,
    preview,
    view,
    read,
    hasInk: () => hasInk,
    clear,
    setPreview: (x) => paintGlyph(preview, x ?? new Float32Array(784)),
    setDisabled: (d, reason) => {
      disabled = d;
      pad.classList.toggle("is-disabled", d);
      view.setAttribute("aria-disabled", String(d));
      empty.textContent = d ? (reason ?? "Lienzo desactivado") : "Dibuja un carácter";
      empty.hidden = hasInk;
    },
  };
}
