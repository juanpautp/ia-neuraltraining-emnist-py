/**
 * Codificación de clústeres (DESIGN.md §1 y §5):
 * color = --c{i mod 10}; marcador = ciclo de 5 formas cada 10 clústeres.
 * Con k = 64 hay más clústeres que combinaciones (10 × 5 = 50): a partir de C50
 * el marcador se dibuja hueco (solo trazo). Nunca se inventan colores nuevos.
 */
export type Shape = "circle" | "square" | "diamond" | "triangle" | "cross";
export const SHAPES: Shape[] = ["circle", "square", "diamond", "triangle", "cross"];

export interface ClusterStyle {
  color: string;
  colorVar: string;
  shape: Shape;
  hollow: boolean;
}

let tokens: Record<string, string> | null = null;

/** Lee los tokens de DESIGN.md desde :root (fuente única de verdad). */
export function token(name: string): string {
  if (!tokens) {
    tokens = {};
    const cs = getComputedStyle(document.documentElement);
    const names = [
      "paper", "paper-raised", "paper-sunken", "grid-line", "rule", "ink", "ink-2", "ink-3",
      "signal", "signal-ink", "signal-wash", "ok", "warn",
      "seq-0", "seq-1", "seq-2", "seq-3", "seq-4", "seq-5",
      ...Array.from({ length: 10 }, (_, i) => `c${i}`),
    ];
    for (const n of names) tokens[n] = cs.getPropertyValue(`--${n}`).trim();
  }
  return tokens[name] ?? "";
}

export function clusterStyle(i: number): ClusterStyle {
  const c = i % 10;
  return {
    color: token(`c${c}`),
    colorVar: `var(--c${c})`,
    shape: SHAPES[Math.floor(i / 10) % SHAPES.length],
    // 50 combinaciones color×forma; cada 50 clústeres alterna relleno/hueco y luego repite (K hasta 300)
    hollow: Math.floor(i / 50) % 2 === 1,
  };
}

export const clusterName = (i: number) => `C${String(i).padStart(2, "0")}`;

/** Traza la forma (sin rellenar) centrada en (x, y) con "radio" r. */
export function shapePath(ctx: CanvasRenderingContext2D | Path2D, shape: Shape, x: number, y: number, r: number): void {
  switch (shape) {
    case "circle":
      ctx.moveTo(x + r, y);
      ctx.arc(x, y, r, 0, Math.PI * 2);
      break;
    case "square": {
      const s = r * 0.9;
      ctx.rect(x - s, y - s, s * 2, s * 2);
      break;
    }
    case "diamond": {
      const s = r * 1.25;
      ctx.moveTo(x, y - s);
      ctx.lineTo(x + s, y);
      ctx.lineTo(x, y + s);
      ctx.lineTo(x - s, y);
      ctx.closePath();
      break;
    }
    case "triangle": {
      const s = r * 1.3;
      ctx.moveTo(x, y - s);
      ctx.lineTo(x + s * 0.94, y + s * 0.62);
      ctx.lineTo(x - s * 0.94, y + s * 0.62);
      ctx.closePath();
      break;
    }
    case "cross": {
      const a = r * 1.2;
      const b = r * 0.42;
      ctx.moveTo(x - b, y - a);
      ctx.lineTo(x + b, y - a);
      ctx.lineTo(x + b, y - b);
      ctx.lineTo(x + a, y - b);
      ctx.lineTo(x + a, y + b);
      ctx.lineTo(x + b, y + b);
      ctx.lineTo(x + b, y + a);
      ctx.lineTo(x - b, y + a);
      ctx.lineTo(x - b, y + b);
      ctx.lineTo(x - a, y + b);
      ctx.lineTo(x - a, y - b);
      ctx.lineTo(x - b, y - b);
      ctx.closePath();
      break;
    }
  }
}

/** Marcador SVG inline (leyendas, grilla, tablas). */
export function markerSVG(i: number, size = 12): string {
  const st = clusterStyle(i);
  const r = size * 0.36;
  const c = size / 2;
  const p = new Path2DString();
  shapePath(p as unknown as Path2D, st.shape, c, c, r);
  const paint = st.hollow
    ? `fill="none" stroke="${st.colorVar}" stroke-width="1.5"`
    : `fill="${st.colorVar}"`;
  return `<svg class="marker" width="${size}" height="${size}" viewBox="0 0 ${size} ${size}" aria-hidden="true"><path d="${p.d}" ${paint}/></svg>`;
}

/** Acumula comandos de trazado como string `d` de SVG (mismo API que Path2D). */
class Path2DString {
  d = "";
  private f = (n: number) => +n.toFixed(2);
  moveTo(x: number, y: number) {
    this.d += `M${this.f(x)} ${this.f(y)}`;
  }
  lineTo(x: number, y: number) {
    this.d += `L${this.f(x)} ${this.f(y)}`;
  }
  rect(x: number, y: number, w: number, h: number) {
    this.d += `M${this.f(x)} ${this.f(y)}h${this.f(w)}v${this.f(h)}h${this.f(-w)}Z`;
  }
  arc(x: number, y: number, r: number) {
    this.d += `M${this.f(x - r)} ${this.f(y)}a${this.f(r)} ${this.f(r)} 0 1 0 ${this.f(2 * r)} 0a${this.f(r)} ${this.f(r)} 0 1 0 ${this.f(-2 * r)} 0`;
  }
  closePath() {
    this.d += "Z";
  }
}
