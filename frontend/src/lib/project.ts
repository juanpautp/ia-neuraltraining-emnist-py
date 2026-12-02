import type { ScatterJSON } from "../data/types";

/**
 * Proyección al plano del mapa con la PCA(2) exportada en scatter_base.json:
 * xy = (x − μ) · Wᵀ, con x en [0, 1] (píxeles / 255).
 */
export function project(
  meta: ScatterJSON,
  data: Uint8Array | Float32Array,
  offset = 0,
): [number, number] {
  const mean = meta.pca_2d_mean;
  const [w1, w2] = meta.pca_2d_components;
  const scale = data instanceof Float32Array ? 1 : 1 / 255;
  let a = 0;
  let b = 0;
  for (let p = 0; p < 784; p++) {
    const v = data[offset + p] * scale - mean[p];
    a += v * w1[p];
    b += v * w2[p];
  }
  return [a, b];
}
