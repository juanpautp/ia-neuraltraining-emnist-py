/** Utilidades de gráficas SVG de la Comparativa (escalas log/lineal, ticks y formato). Solo tokens CSS. */
export const NS = "http://www.w3.org/2000/svg";

export function linScale(d0: number, d1: number, r0: number, r1: number) {
  return (v: number) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
}

export function logScale(d0: number, d1: number, r0: number, r1: number) {
  const a = Math.log10(d0);
  const b = Math.log10(d1);
  return (v: number) => r0 + ((Math.log10(Math.max(v, d0)) - a) / (b - a || 1)) * (r1 - r0);
}

/** Décadas de d0 a d1 (potencias de 10 enteras que caben en el rango, ampliado a décadas completas). */
export function decades(lo: number, hi: number): number[] {
  const a = Math.floor(Math.log10(lo));
  const b = Math.ceil(Math.log10(hi));
  return Array.from({ length: Math.max(1, b - a) + 1 }, (_, i) => 10 ** (a + i));
}

export function niceLinear(lo: number, hi: number, n = 5): number[] {
  const span = hi - lo || 1;
  const raw = span / n;
  const p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toFixed(10));
  return out;
}

export const esc = (s: string): string => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c] ?? c);
