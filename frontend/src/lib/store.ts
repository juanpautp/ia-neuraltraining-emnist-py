import type { LiveParams } from "../data/live";
import type { Metric, RunData, ScatterData, Space } from "../data/types";

export interface Probe {
  /** Entrada 28×28 normalizada en [0, 1]. */
  input: Float32Array;
  xy: [number, number];
  cluster: number;
  /** Top-3 (cluster, distancia euclídea en 784D). */
  top: { cluster: number; dist: number }[];
  ms: number;
  /** Marca de tiempo del último trazo terminado (dispara el anillo pulsante). */
  pulseAt: number;
}

/** Corrida en vivo (Fase 6) que se está mostrando; null = corrida precalculada de artifacts/. */
export interface LiveInfo {
  params: LiveParams;
  elapsedS: number;
}

export interface State {
  space: Space;
  metric: Metric;
  k: number;
  run: RunData | null;
  live: LiveInfo | null;
  scatter: ScatterData | null;
  loading: boolean;
  error: string | null;
  /** Iteración visible en el reproductor (índice en history). */
  iter: number;
  playing: boolean;
  speed: number;
  selected: number | null;
  /** Clústeres aislados desde la leyenda (vacío = todos visibles). */
  isolated: Set<number>;
  probe: Probe | null;
}

type Key = keyof State;
type Listener = (s: State, changed: Set<Key>) => void;

const listeners = new Set<Listener>();

export const state: State = {
  space: "raw_784d",
  metric: "euclidean",
  k: 47,
  run: null,
  live: null,
  scatter: null,
  loading: true,
  error: null,
  iter: 0,
  playing: false,
  speed: 1,
  selected: null,
  isolated: new Set(),
  probe: null,
};

export function set(patch: Partial<State>): void {
  const changed = new Set<Key>();
  for (const key of Object.keys(patch) as Key[]) {
    if (state[key] !== patch[key]) {
      (state as unknown as Record<Key, unknown>)[key] = patch[key];
      changed.add(key);
    }
  }
  if (changed.size) for (const fn of listeners) fn(state, changed);
}

export function subscribe(fn: Listener): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

/** Índice del snapshot vigente en una iteración (último con iter ≤ it). */
export function snapshotIndex(run: RunData, iter: number): number {
  const snaps = run.meta.snapshots;
  let idx = 0;
  for (let i = 0; i < snaps.length; i++) if (snaps[i].iter <= iter) idx = i;
  return idx;
}

export function lastIter(run: RunData): number {
  return run.meta.history.length - 1;
}

export const reducedMotion = (): boolean =>
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;
