/** Formato numérico de instrumento: separador de miles fino, signo menos real. */
const NNBSP = " ";
const MINUS = "−";

const sign = (s: string) => s.replace(/^-/, MINUS);

export function int(n: number): string {
  return sign(Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, NNBSP));
}

export function fixed(n: number, d: number): string {
  return sign(n.toFixed(d));
}

/** 6010462 → "6.010e6" */
export function sci(n: number, d = 3): string {
  if (n === 0) return "0";
  const e = Math.floor(Math.log10(Math.abs(n)));
  return `${sign((n / 10 ** e).toFixed(d))}e${sign(String(e))}`;
}

export function pct(fraction: number, d = 1): string {
  return `${fixed(fraction * 100, d)}%`;
}

export function signedPct(fraction: number | null, d = 1): string {
  if (fraction === null) return "—";
  // cambios diminutos (cerca de la convergencia) con más decimales para no mostrar "−0.0%"
  const digits = Math.abs(fraction) > 0 && Math.abs(fraction * 100) < 10 ** -d ? d + 2 : d;
  const s = fixed(fraction * 100, digits);
  return `${fraction > 0 ? "+" : ""}${s}%`;
}

export function seconds(s: number): string {
  if (s < 0.01) return `${fixed(s * 1000, 1)} ms`;
  if (s < 10) return `${fixed(s, 2)} s`;
  return `${fixed(s, 1)} s`;
}

export function bytes(b: number): string {
  if (b >= 1e6) return `${fixed(b / 1e6, 1)} MB`;
  return `${fixed(b / 1e3, 0)} kB`;
}

export const pad2 = (n: number) => String(n).padStart(2, "0");
