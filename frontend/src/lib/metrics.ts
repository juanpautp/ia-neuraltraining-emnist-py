/**
 * Las tres métricas del laboratorio: nombre, fórmula exacta y regla del centroide.
 * La fórmula del visor y la distancia del lienzo salen de aquí (una sola fuente).
 */
import type { Metric } from "../data/types";

export interface MetricInfo {
  id: Metric;
  /** Etiqueta completa (desktop) y corta (móvil). */
  long: string;
  short: string;
  algorithm: string;
  distance: string;
  update: string;
  updateName: string;
  /** Unidad de la distancia que muestra la UI. */
  symbol: string;
}

export const METRICS: Record<Metric, MetricInfo> = {
  euclidean: {
    id: "euclidean",
    long: "Euclidiana L2",
    short: "L2",
    algorithm: "K-Means (Lloyd)",
    distance: "d(x, c) = ‖x − c‖₂ = √Σᵢ (xᵢ − cᵢ)²",
    update: "cⱼ ← (1/|Cⱼ|) Σ x,  x ∈ Cⱼ",
    updateName: "media aritmética",
    symbol: "‖·‖₂",
  },
  cosine: {
    id: "cosine",
    long: "Coseno · Spherical",
    short: "Coseno",
    algorithm: "Spherical K-Means",
    distance: "d(x, c) = 1 − x̂·ĉ,  x̂ = x / ‖x‖₂",
    update: "ĉⱼ ← Σ x̂ / ‖Σ x̂‖₂,  x ∈ Cⱼ",
    updateName: "media normalizada L2",
    symbol: "1 − cos",
  },
  manhattan: {
    id: "manhattan",
    long: "Manhattan · K-Medians",
    short: "L1",
    algorithm: "K-Medians",
    distance: "d(x, c) = ‖x − c‖₁ = Σᵢ |xᵢ − cᵢ|",
    update: "cⱼᵢ ← mediana{xᵢ : x ∈ Cⱼ}",
    updateName: "mediana coordenada a coordenada",
    symbol: "‖·‖₁",
  },
};

export const METRIC_ORDER: Metric[] = ["euclidean", "cosine", "manhattan"];

/**
 * Distancia entre x (784 en [0,1]) y el centroide j de C (k × 784, [0,1]) con la fórmula exacta.
 * Coseno: 1 − x·c / (‖x‖‖c‖) — invariante a la escala con la que se guardó el centroide.
 */
export function distance(metric: Metric, x: Float32Array, C: Float32Array, j: number, xNorm: number): number {
  const o = j * 784;
  if (metric === "euclidean") {
    let s = 0;
    for (let p = 0; p < 784; p++) {
      const v = x[p] - C[o + p];
      s += v * v;
    }
    return Math.sqrt(s);
  }
  if (metric === "manhattan") {
    let s = 0;
    for (let p = 0; p < 784; p++) s += Math.abs(x[p] - C[o + p]);
    return s;
  }
  let dot = 0;
  let cc = 0;
  for (let p = 0; p < 784; p++) {
    dot += x[p] * C[o + p];
    cc += C[o + p] * C[o + p];
  }
  return 1 - dot / Math.max(1e-12, xNorm * Math.sqrt(cc));
}
