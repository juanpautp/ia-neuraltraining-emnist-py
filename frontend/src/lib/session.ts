/**
 * Corridas EN VIVO de la sesión (K-Means, KNN, MLP): alimentan la Comparativa junto con benchmark.json.
 * Solo en memoria: recargar la página las descarta (y el motor conserva únicamente sus últimas 8 de K-Means).
 */
import type { KmeansAudit, SupModel } from "../data/supervised";
import type { Metric, Space } from "../data/types";

export interface KmeansEntry {
  id: string;
  family: "kmeans";
  name: string;
  metric: Metric;
  space: Space;
  k: number;
  at: number;
  n_fit: number;
  fit_time_s: number;
  n_iter: number;
  converged: boolean;
  /** Σ‖x − c‖² en píxeles sobre las `n_fit` muestras del ajuste (FIG. 04). */
  inertia_784d: number;
  silhouette: number;
  silhouette_sample_size: number;
  davies_bouldin: number;
  /** Bytes del modelo: centroides (+ PCA 50D si el espacio es pca_50d). */
  model_size_bytes: number;
  audit: KmeansAudit | null;
}

export interface SupEntry {
  id: string;
  family: "knn" | "mlp";
  at: number;
  model: SupModel;
}

export type SessionEntry = KmeansEntry | SupEntry;

let entries: SessionEntry[] = [];
const listeners = new Set<() => void>();
const emit = () => {
  for (const fn of listeners) fn();
};

export const sessionRuns = (): readonly SessionEntry[] => entries;
export const onSession = (fn: () => void): (() => void) => {
  listeners.add(fn);
  return () => listeners.delete(fn);
};

export function addRun(e: SessionEntry): void {
  entries = [...entries.filter((x) => x.id !== e.id), e];
  emit();
}

export function updateKmeans(id: string, patch: Partial<KmeansEntry>): void {
  entries = entries.map((e) => (e.id === id && e.family === "kmeans" ? { ...e, ...patch } : e));
  emit();
}

export function clearSession(): void {
  entries = [];
  emit();
}

/** Tamaño de los centroides (float32) y, en pca_50d, de la proyección PCA necesaria para usarlos. */
export const kmeansBytes = (k: number, space: Space): number => 4 * k * (space === "raw_784d" ? 784 : 50) + (space === "raw_784d" ? 0 : 4 * (50 * 784 + 784));
