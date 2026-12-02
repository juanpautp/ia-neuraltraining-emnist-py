/** Reproductor de iteraciones de Lloyd: cinta de laboratorio con lectura en vivo. */
import { h } from "../lib/dom";
import { int, pad2, sci, signedPct } from "../lib/format";
import { lastIter, reducedMotion, set, state, subscribe } from "../lib/store";
import { segmented, syncSegmented } from "./header";

const SPEEDS = [0.5, 1, 2, 4];
const BASE_MS = 700;

/** Iconos geométricos dibujados en SVG (sin emojis ni fuentes de iconos). */
const ICON = {
  back: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 3v10" stroke="currentColor" stroke-width="1.6"/><path d="M13 3 6 8l7 5z" fill="currentColor"/></svg>`,
  fwd: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M12 3v10" stroke="currentColor" stroke-width="1.6"/><path d="M3 3l7 5-7 5z" fill="currentColor"/></svg>`,
  play: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5 13.5 8 4 13.5z" fill="currentColor"/></svg>`,
  pause: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 3h3v10H4zM9 3h3v10H9z" fill="currentColor"/></svg>`,
  reset: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8a4.5 4.5 0 1 0 1.4-3.3" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M2.5 2.5v3.6h3.6z" fill="currentColor"/></svg>`,
};

export function mountPlayer(slot: HTMLElement): void {
  const btn = (label: string, icon: string, cls = "btn--ghost") =>
    h("button", { type: "button", class: `btn btn--icon ${cls}`, "aria-label": label, title: label, html: icon });
  const back = btn("Paso atrás (←)", ICON.back);
  const play = btn("Reproducir (Espacio)", ICON.play, "btn--primary");
  const fwd = btn("Paso adelante (→)", ICON.fwd);
  const reset = btn("Reiniciar (Inicio)", ICON.reset);

  const fill = h("div", { class: "slider__fill" });
  const ticks = h("div", { class: "slider__ticks", "aria-hidden": "true" });
  const thumb = h("div", { class: "slider__thumb" });
  const slider = h(
    "div",
    { class: "slider", role: "slider", tabindex: 0, "aria-label": "Iteración", "aria-valuemin": 0, "aria-valuemax": 0, "aria-valuenow": 0 },
    h("div", { class: "slider__track" }, ticks, fill),
    thumb,
  );

  const speed = segmented(
    "Velocidad de reproducción",
    SPEEDS.map((s) => ({ value: String(s), label: `${s === 0.5 ? "0.5" : s}×` })),
    String(state.speed),
    (v) => set({ speed: Number(v) }),
  );
  speed.classList.add("seg--sm");

  const rIter = h("span", { class: "read__v num" });
  const rInertia = h("span", { class: "read__v num" });
  const rDelta = h("span", { class: "read__v num" });
  const rChanged = h("span", { class: "read__v num" });
  const stamp = h("span", { class: "stamp num is-off", text: "Convergido", "aria-hidden": "true" });
  const read = (label: string, v: HTMLElement) => h("div", { class: "read" }, h("span", { class: "read__k", text: label }), v);

  const spark = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  spark.setAttribute("class", "spark");
  spark.setAttribute("viewBox", "0 0 120 32");
  spark.setAttribute("role", "img");

  const root = h(
    "section",
    { class: "player", "data-component": "iteration-player", "aria-label": "Reproductor de iteraciones de K-Means" },
    h("div", { class: "player__buttons" }, back, play, fwd, reset),
    h("div", { class: "player__timeline" }, h("span", { class: "label player__tl-label", text: "Iteración" }), slider, speed),
    h("div", { class: "player__readout", "aria-live": "off" }, read("Iter", rIter), read("Inercia", rInertia), read("Δ", rDelta), read("Cambios", rChanged), spark, stamp),
  );
  slot.append(root);

  /* ------------------------------------------------------------ reproducción */
  let timer = 0;
  const stop = () => {
    window.clearTimeout(timer);
    timer = 0;
  };
  const schedule = () => {
    stop();
    if (!state.playing || !state.run) return;
    timer = window.setTimeout(() => {
      const run = state.run;
      if (!run) return;
      if (state.iter >= lastIter(run)) set({ playing: false });
      else set({ iter: state.iter + 1 });
      schedule();
    }, BASE_MS / state.speed);
  };
  const go = (i: number) => {
    const run = state.run;
    if (!run) return;
    set({ iter: Math.max(0, Math.min(lastIter(run), i)) });
  };
  const toggle = () => {
    const run = state.run;
    if (!run) return;
    if (state.playing) set({ playing: false });
    else set({ playing: true, iter: state.iter >= lastIter(run) ? 0 : state.iter });
  };
  back.addEventListener("click", () => {
    set({ playing: false });
    go(state.iter - 1);
  });
  fwd.addEventListener("click", () => {
    set({ playing: false });
    go(state.iter + 1);
  });
  reset.addEventListener("click", () => {
    set({ playing: false });
    go(0);
  });
  play.addEventListener("click", toggle);

  /* ------------------------------------------------------------ slider */
  const fromPointer = (e: PointerEvent) => {
    const run = state.run;
    if (!run) return;
    const r = slider.getBoundingClientRect();
    const t = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    go(Math.round(t * lastIter(run)));
  };
  slider.addEventListener("pointerdown", (e) => {
    try {
      slider.setPointerCapture(e.pointerId);
    } catch {
      /* puntero sin captura (sintético) */
    }
    set({ playing: false });
    fromPointer(e);
  });
  slider.addEventListener("pointermove", (e) => {
    if (slider.hasPointerCapture(e.pointerId)) fromPointer(e);
  });
  slider.addEventListener("keydown", (e) => {
    const run = state.run;
    if (!run) return;
    const map: Record<string, number> = {
      ArrowRight: state.iter + 1,
      ArrowUp: state.iter + 1,
      ArrowLeft: state.iter - 1,
      ArrowDown: state.iter - 1,
      PageUp: state.iter + 5,
      PageDown: state.iter - 5,
      Home: 0,
      End: lastIter(run),
    };
    if (e.key in map) {
      e.preventDefault();
      e.stopPropagation();
      set({ playing: false });
      go(map[e.key]);
    }
  });

  /* ------------------------------------------------------------ atajos globales */
  document.addEventListener("keydown", (e) => {
    const t = e.target as HTMLElement;
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
    if (t.closest("input, textarea, select, [role=slider], [role=radio], [role=option], .chip, .inspector")) return;
    if (t.tagName === "BUTTON" && (e.key === " " || e.key === "Enter")) return;
    if (e.key === " ") {
      e.preventDefault();
      toggle();
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      set({ playing: false });
      go(state.iter + 1);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      set({ playing: false });
      go(state.iter - 1);
    } else if (e.key === "Home") {
      e.preventDefault();
      set({ playing: false });
      go(0);
    }
  });

  /* ------------------------------------------------------------ render */
  let px = (_i: number) => 0;
  let py = (_v: number) => 0;
  const buildStatic = () => {
    const run = state.run;
    if (!run) return;
    const n = lastIter(run);
    slider.setAttribute("aria-valuemax", String(n));
    ticks.replaceChildren(
      ...run.meta.history.map((r) => {
        const snap = run.meta.snapshots.some((s) => s.iter === r.iter);
        return h("span", { class: `slider__tick${snap ? " is-snap" : ""}`, style: `left:${(100 * r.iter) / Math.max(1, n)}%` });
      }),
    );
    const hist = run.meta.history;
    const lo = Math.min(...hist.map((r) => r.inertia));
    const hi = Math.max(...hist.map((r) => r.inertia));
    px = (i: number) => 2 + (116 * i) / Math.max(1, n);
    py = (v: number) => 3 + 26 * (1 - (v - lo) / Math.max(1e-9, hi - lo));
    const d = hist.map((r, i) => `${i ? "L" : "M"}${px(i).toFixed(1)} ${py(r.inertia).toFixed(1)}`).join("");
    spark.innerHTML = `<path d="${d}" class="spark__line"/><circle r="2.5" class="spark__dot"/>`;
    spark.setAttribute("aria-label", `Inercia por iteración: de ${sci(hi)} a ${sci(lo)}`);
  };

  const render = () => {
    const run = state.run;
    if (!run) return;
    const n = lastIter(run);
    const row = run.meta.history[state.iter];
    const pct = (100 * state.iter) / Math.max(1, n);
    fill.style.width = `${pct}%`;
    thumb.style.left = `${pct}%`;
    slider.setAttribute("aria-valuenow", String(state.iter));
    slider.setAttribute("aria-valuetext", `iteración ${state.iter} de ${n}`);
    rIter.textContent = `${pad2(state.iter)}/${pad2(n)}`;
    rInertia.textContent = sci(row.inertia);
    rDelta.textContent = signedPct(row.delta);
    rDelta.classList.toggle("is-ok", row.delta !== null && row.delta < 0);
    rChanged.textContent = int(row.changed);
    const conv = row.converged && state.iter === n;
    stamp.classList.toggle("is-off", !conv);
    stamp.setAttribute("aria-hidden", String(!conv));
    back.disabled = state.iter === 0;
    fwd.disabled = state.iter === n;
    const dot = spark.querySelector("circle");
    if (dot) {
      dot.setAttribute("cx", px(state.iter).toFixed(1));
      dot.setAttribute("cy", py(row.inertia).toFixed(1));
    }
  };

  const renderPlay = () => {
    play.innerHTML = state.playing ? ICON.pause : ICON.play;
    const label = state.playing ? "Pausar (Espacio)" : "Reproducir (Espacio)";
    play.setAttribute("aria-label", label);
    play.title = label;
    play.classList.toggle("is-playing", state.playing);
    root.classList.toggle("is-playing", state.playing);
  };

  subscribe((s, changed) => {
    if (changed.has("run")) {
      stop();
      buildStatic();
      render();
    }
    if (changed.has("iter")) render();
    if (changed.has("playing")) {
      renderPlay();
      if (s.playing) schedule();
      else stop();
    }
    if (changed.has("speed")) {
      syncSegmented(speed, String(s.speed));
      if (s.playing) schedule();
    }
  });
  if (reducedMotion()) root.classList.add("is-reduced");
  renderPlay();
}
