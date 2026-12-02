/**
 * Render de imágenes 28×28 con la rampa secuencial --seq-0 → --seq-5
 * (papel → tinta). Nunca escala de grises plana ni arcoíris (DESIGN.md §4).
 */
import { token } from "./palette";

let lut: Uint8ClampedArray | null = null;

function hex(c: string): [number, number, number] {
  const h = c.replace("#", "");
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)) as [number, number, number];
}

/** Tabla de 256 colores RGBA interpolando linealmente las 6 paradas. */
function ramp(): Uint8ClampedArray {
  if (lut) return lut;
  const stops = [0, 1, 2, 3, 4, 5].map((i) => hex(token(`seq-${i}`)));
  lut = new Uint8ClampedArray(256 * 4);
  for (let v = 0; v < 256; v++) {
    const t = (v / 255) * 5;
    const i = Math.min(4, Math.floor(t));
    const f = t - i;
    for (let c = 0; c < 3; c++) lut[v * 4 + c] = stops[i][c] + (stops[i + 1][c] - stops[i][c]) * f;
    lut[v * 4 + 3] = 255;
  }
  return lut;
}

/** Crea un <canvas> 28×28 lógico; el tamaño visual lo fija CSS (escala entera). */
export function glyphCanvas(className = "glyph"): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = 28;
  c.height = 28;
  c.className = className;
  return c;
}

/** Pinta 784 valores uint8 (o float en [0,1]) desde `offset`. */
export function paintGlyph(
  canvas: HTMLCanvasElement,
  data: Uint8Array | Float32Array,
  offset = 0,
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const img = ctx.createImageData(28, 28);
  const table = ramp();
  const isFloat = data instanceof Float32Array;
  for (let p = 0; p < 784; p++) {
    const raw = data[offset + p];
    const v = isFloat ? Math.max(0, Math.min(255, Math.round(raw * 255))) : raw;
    img.data[p * 4] = table[v * 4];
    img.data[p * 4 + 1] = table[v * 4 + 1];
    img.data[p * 4 + 2] = table[v * 4 + 2];
    img.data[p * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

export function glyph(data: Uint8Array | Float32Array, offset = 0, className = "glyph"): HTMLCanvasElement {
  const c = glyphCanvas(className);
  paintGlyph(c, data, offset);
  return c;
}
