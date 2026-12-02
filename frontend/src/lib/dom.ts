/** Helpers mínimos de DOM (sin framework). */
type Attrs = Record<string, string | number | boolean | undefined>;

export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Attrs = {},
  ...children: (Node | string | null | undefined)[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === false) continue;
    if (k === "class") el.className = String(v);
    else if (k === "text") el.textContent = String(v);
    else if (k === "html") el.innerHTML = String(v);
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children) if (c !== null && c !== undefined) el.append(c);
  return el;
}

export function qs<T extends Element = HTMLElement>(sel: string, root: ParentNode = document): T {
  const el = root.querySelector<T & Element>(sel);
  if (!el) throw new Error(`Elemento ${sel} no encontrado`);
  return el as T;
}

/** Ajusta un canvas al tamaño CSS × devicePixelRatio y devuelve el contexto escalado. */
export function fitCanvas(canvas: HTMLCanvasElement, w: number, h: number): CanvasRenderingContext2D {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.round(w * dpr);
  const H = Math.round(h * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D no disponible");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

/** Esqueleto de carga: rejilla de líneas --grid-line (DESIGN.md §8), sin spinners. */
let skeletonSeq = 0;
export function skeleton(label: string, cls = ""): HTMLElement {
  const id = `sk-${++skeletonSeq}`;
  const wrap = h("div", { class: `skeleton ${cls}`, role: "status", "aria-live": "polite" });
  wrap.innerHTML =
    `<svg class="skeleton__grid" aria-hidden="true" preserveAspectRatio="none"><defs>` +
    `<pattern id="${id}" width="24" height="24" patternUnits="userSpaceOnUse">` +
    `<path d="M24 0H0V24" fill="none" stroke="var(--grid-line)" stroke-width="1"/></pattern></defs>` +
    `<rect width="100%" height="100%" fill="url(#${id})"/></svg>` +
    `<span class="skeleton__label">${label}</span>`;
  return wrap;
}

/** Cabecera de panel con número de figura en mono (DESIGN.md §3). */
export function panelHead(fig: string, title: string, id: string, aside?: Node | string): HTMLElement {
  return h(
    "div",
    { class: "panel__head" },
    h("span", { class: "panel__fig", text: fig }),
    h("h3", { class: "panel__title", id, text: title }),
    aside ? h("div", { class: "panel__aside" }, aside) : null,
  );
}
