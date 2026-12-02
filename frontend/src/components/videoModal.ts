/**
 * Botón discreto + <dialog> con el video de convergencia (scripts/render_convergence_video.mjs).
 * - No carga nada hasta abrirse: el <video> se crea con preload="none" y src al abrir.
 * - Sin autoplay: el usuario pulsa reproducir. Al cerrar se pausa y se libera el src.
 */
import { h } from "../lib/dom";

const SRC = `${import.meta.env.BASE_URL}convergence.mp4`;
const POSTER = `${import.meta.env.BASE_URL}convergence-poster.jpg`;
const ICON = `<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><rect x="1.5" y="3" width="13" height="10" fill="none" stroke="currentColor" stroke-width="1.4"/><path d="M6.5 5.8v4.4L10.2 8z" fill="currentColor"/></svg>`;

export function mountVideoModal(slot: HTMLElement): void {
  const open = h("button", {
    type: "button",
    class: "btn btn--ghost btn--sm video-open",
    "aria-haspopup": "dialog",
    html: `${ICON}<span>Video de convergencia</span><span class="video-open__meta num">10 s</span>`,
  });
  const close = h("button", { type: "button", class: "btn btn--ghost btn--sm", text: "Cerrar" });
  const frame = h("div", { class: "video-modal__frame" });
  const dialog = h(
    "dialog",
    { class: "video-modal", "aria-labelledby": "video-title" },
    h(
      "div",
      { class: "video-modal__head" },
      h("span", { class: "panel__fig", text: "FIG. V1" }),
      h("h2", { class: "panel__title", id: "video-title", text: "Convergencia de Lloyd" }),
      close,
    ),
    frame,
    h("p", {
      class: "panel__note",
      text: "raw_784d · K=20 · 1080p60. Puntos, estelas, inercia y centroides salen de artifacts/; el ruido de los primeros segundos en la matriz es solo una transición visual. Generado con scripts/render_convergence_video.mjs.",
    }),
  );
  slot.append(open);
  document.body.append(dialog);

  open.addEventListener("click", () => {
    const video = h("video", {
      class: "video-modal__video",
      controls: true,
      preload: "none",
      poster: POSTER,
      playsinline: true,
      src: SRC,
      "aria-label": "Video: convergencia de K-Means con K=20 en raw_784d",
    });
    frame.replaceChildren(video);
    dialog.showModal();
    close.focus();
  });
  const shut = () => dialog.close();
  close.addEventListener("click", shut);
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) shut();
  });
  dialog.addEventListener("close", () => {
    const video = frame.querySelector("video");
    if (video) {
      video.pause();
      video.removeAttribute("src");
      video.load();
    }
    frame.replaceChildren();
    open.focus();
  });
}
