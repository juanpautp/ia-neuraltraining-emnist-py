#!/usr/bin/env node
/**
 * Capturas reales para /jury (Playwright + Chromium headless) sobre el build de producción.
 *
 *   node scripts/jury_capture.mjs [--no-build] [--port 4173]
 *
 * 1. `npm run build` en frontend/ (salvo --no-build) y `vite preview` en segundo plano.
 * 2. Desktop 1440×900, laptop 1024×768 y móvil 390×844: capturas de cada componente y estado.
 * 3. Registra errores de consola, requests fallidos, overflow horizontal y targets < 44 px.
 * Salida: .jury/*.png y .jury/report.json. Una línea de resumen por paso (sin logs de progreso).
 */
import { spawn, spawnSync } from "node:child_process";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const FRONT = join(ROOT, "frontend");
const OUT = join(ROOT, ".jury");
const require = createRequire(join(FRONT, "package.json"));
const { chromium } = require("playwright");

const args = process.argv.slice(2);
const PORT = Number(args[args.indexOf("--port") + 1]) || 4173;
const URL = `http://127.0.0.1:${PORT}/`;
const log = (msg) => console.log(`[jury] ${msg}`);

/* ------------------------------------------------------------ servidor */
if (!args.includes("--no-build")) {
  const b = spawnSync("npm", ["run", "build", "--silent"], { cwd: FRONT, encoding: "utf8" });
  const warn = `${b.stdout}\n${b.stderr}`.split("\n").filter((l) => /error|warn/i.test(l) && !/always-auth/.test(l));
  if (b.status !== 0) {
    console.error(warn.join("\n"));
    process.exit(1);
  }
  log(`build OK · avisos: ${warn.length}`);
}
const server = spawn("npx", ["vite", "preview", "--port", String(PORT), "--strictPort", "--host", "127.0.0.1"], {
  cwd: FRONT,
  stdio: "ignore",
  detached: true,
});
const stopServer = () => {
  try {
    process.kill(-server.pid, "SIGTERM");
  } catch {
    /* ya terminado */
  }
};
process.on("exit", stopServer);

async function waitHttp(url, ms = 20000) {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) {
    try {
      const r = await fetch(url);
      if (r.status === 200) return;
    } catch {
      /* aún no arranca */
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`vite preview no respondió en ${url}`);
}
await waitHttp(URL);
log(`vite preview HTTP 200 en ${URL}`);

rmSync(OUT, { recursive: true, force: true });
mkdirSync(OUT, { recursive: true });

/* ------------------------------------------------------------ utilidades */
const report = { url: URL, viewports: {}, console_errors: [], failed_requests: [] };

async function ready(page) {
  await page.waitForSelector(".ccell", { timeout: 20000 });
  await page.waitForFunction(() => !document.querySelector(".skeleton--plot") && document.querySelector(".plot__layer"));
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(400);
}

async function scrollTo(page, sel, offset = 0) {
  await page.evaluate(
    ([s, o]) => {
      const el = document.querySelector(s);
      const header = document.querySelector(".instrument");
      const sticky = header && getComputedStyle(header).position === "sticky" ? header.offsetHeight : 0;
      if (el) window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - sticky - 12 + o);
    },
    [sel, offset],
  );
  await page.waitForTimeout(250);
}

async function shot(page, name, opts = {}) {
  await page.screenshot({ path: join(OUT, `${name}.png`), ...opts });
}
async function shotEl(page, sel, name) {
  await page.locator(sel).first().screenshot({ path: join(OUT, `${name}.png`) });
}

/** Trazo real con el ratón/puntero sobre el lienzo (coordenadas en el espacio 280×280). */
async function drawStroke(page, strokes) {
  const box = await page.locator(".draw__canvas").boundingBox();
  const s = box.width / 280;
  for (const pts of strokes) {
    await page.mouse.move(box.x + pts[0][0] * s, box.y + pts[0][1] * s);
    await page.mouse.down();
    for (const [x, y] of pts.slice(1)) await page.mouse.move(box.x + x * s, box.y + y * s, { steps: 8 });
    await page.mouse.up();
  }
  await page.waitForTimeout(250);
}

async function audit(page) {
  return page.evaluate(() => {
    const vw = document.documentElement.clientWidth;
    const overflow = document.documentElement.scrollWidth - vw;
    const small = [...document.querySelectorAll("button, [role=slider], [role=radio], a[href], input, .chip")]
      .filter((e) => {
        if (e.closest("[hidden]") || e.closest(".sr-only")) return false;
        const t = e.matches("input[type=checkbox]") ? e.closest("label") ?? e : e;
        const r = t.getBoundingClientRect();
        return r.width > 0 && (r.width < 44 || r.height < 44);
      })
      .map((e) => `${e.tagName.toLowerCase()}.${[...e.classList].join(".")}`);
    const landmarks = ["header", "main", "footer"].filter((s) => document.querySelector(s)).length;
    const clipped = [...document.querySelectorAll(".instrument .seg__opt, .instrument .kpi, .formula__toggle")]
      .filter((e) => e.getBoundingClientRect().width > 0 && e.getBoundingClientRect().right > vw + 1).length;
    const header_px = Math.round(document.querySelector(".instrument")?.getBoundingClientRect().height ?? 0);
    const wrapped = [...document.querySelectorAll(".panel__title, .section-head__title, .instrument__title, .inspector__title")]
      .filter((e) => e.getBoundingClientRect().width > 0)
      .filter((e) => e.getBoundingClientRect().height > parseFloat(getComputedStyle(e).lineHeight || "20") * 1.6)
      .map((e) => e.textContent?.trim().slice(0, 30));
    return { overflow_px: overflow, header_clipped: clipped, small_targets: small.length, small_sample: [...new Set(small)].slice(0, 5), landmarks, header_px, wrapped_titles: wrapped };
  });
}

const A = [[[92, 236], [140, 46], [188, 236]], [[110, 168], [170, 168]]];
const SEVEN = [[[66, 58], [212, 58], [150, 226]]];

/* ------------------------------------------------------------ escenarios */
async function desktop(browser) {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  hook(page, "desktop");
  const videoHits = [];
  page.on("request", (r) => {
    if (r.url().includes("/convergence")) videoHits.push(r.url());
  });
  await page.goto(URL);
  await ready(page);
  await shot(page, "desktop-01-inicial");

  await scrollTo(page, "#lab");
  await shot(page, "desktop-02-lab-final");

  // reproductor: estado inicial (iter 0) y a mitad de reproducción
  await page.click("[data-component=iteration-player] [aria-label^='Reiniciar']");
  await page.waitForTimeout(450);
  await shot(page, "desktop-03-player-iter0");
  await page.click("[data-component=iteration-player] .btn--primary");
  await page.waitForTimeout(5200);
  await shot(page, "desktop-04-player-reproduciendo");
  await page.click("[data-component=iteration-player] .btn--primary");
  await page.focus("[role=slider]");
  await page.keyboard.press("End");
  await page.waitForTimeout(450);

  // hover sobre el mapa (tooltip con miniatura real)
  await scrollTo(page, "#lab");
  const plot = await page.locator(".plot__layer--top").boundingBox();
  let tipShown = false;
  for (let dy = 0; dy < 200 && !tipShown; dy += 6) {
    await page.mouse.move(plot.x + plot.width * 0.62, plot.y + plot.height * 0.32 + dy);
    tipShown = await page.evaluate(() => {
      const t = document.querySelector(".tooltip");
      return !!t && !t.hidden && !!t.querySelector("canvas");
    });
  }
  await shotEl(page, "[data-component=scatter-2d] .plot-wrap", "desktop-05-mapa-hover");
  await page.mouse.move(5, 5);

  // brush
  await page.mouse.move(plot.x + plot.width * 0.3, plot.y + plot.height * 0.3);
  await page.mouse.down();
  await page.mouse.move(plot.x + plot.width * 0.55, plot.y + plot.height * 0.55, { steps: 10 });
  await page.mouse.up();
  await page.waitForTimeout(200);
  await shotEl(page, "[data-component=scatter-2d]", "desktop-06-mapa-brush");
  await page.click(".brushbar .btn--ghost");

  // hover en celda + foco por teclado en la grilla
  await page.hover(".ccell[data-cluster='2']");
  await page.waitForTimeout(150);
  await shotEl(page, "[data-component=centroid-grid]", "desktop-07-grilla-hover");

  // inspector abierto con anillos numerados
  await page.click(".ccell[data-cluster='5']");
  await page.waitForTimeout(450);
  await shot(page, "desktop-08-inspector");
  await page.keyboard.press("Escape");
  await page.waitForTimeout(250);

  // foco visible en el selector de K (teclado)
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.focus(".instrument .seg__opt[aria-checked=true]");
  await page.keyboard.press("ArrowRight");
  await page.waitForTimeout(700);
  await shotEl(page, ".instrument", "desktop-09-header-foco-k64");
  await page.keyboard.press("ArrowLeft");
  await page.waitForTimeout(700);

  // lienzo vacío y con trazo
  await scrollTo(page, "#slot-probe");
  await shotEl(page, "[data-component=draw-probe]", "desktop-10-lienzo-vacio");
  await drawStroke(page, A);
  await shotEl(page, "[data-component=draw-probe]", "desktop-11-lienzo-trazo");
  // mismo trazo, tres métricas: la distancia y el ganador se recalculan con la fórmula activa
  report.metric_probe = {};
  for (const [metric, tag] of [["cosine", "coseno"], ["manhattan", "l1"], ["euclidean", "l2"]]) {
    await page.click(`.instrument [data-value="${metric}"]`);
    await page.waitForFunction((m) => document.querySelector("[data-component=draw-probe] .readout")?.textContent?.includes(m), metric === "euclidean" ? "L2" : metric === "cosine" ? "Coseno" : "L1");
    await page.waitForTimeout(400);
    report.metric_probe[metric] = await page.evaluate(() => document.querySelector(".winner")?.textContent?.replace(/\s+/g, " ").trim());
    if (metric !== "euclidean") {
      await shotEl(page, "[data-component=draw-probe]", `desktop-11${metric === "cosine" ? "b" : "c"}-lienzo-${tag}`);
      await shotEl(page, ".instrument", `desktop-09${metric === "cosine" ? "b" : "c"}-header-${tag}`);
    }
  }
  await scrollTo(page, "#lab");
  await shotEl(page, "[data-component=scatter-2d] .plot-wrap", "desktop-12-mapa-trazo-proyectado");

  await scrollTo(page, "#slot-diagnostics");
  await shotEl(page, "[data-component=diagnostics]", "desktop-13-diagnostico");

  await scrollTo(page, "#audit");
  await page.waitForSelector(".dtable", { timeout: 15000 });
  await page.waitForSelector(".icard", { timeout: 15000 });
  await page.waitForTimeout(300);
  await shot(page, "desktop-14-auditoria");
  await scrollTo(page, "#fig6-title", -40);
  await shotEl(page, "[aria-labelledby=fig6-title]", "desktop-15-comparador-metricas");
  await page.click("[aria-labelledby=fig5-title] .seg__opt[data-value=cosine]");
  await page.waitForTimeout(200);
  await shotEl(page, "[aria-labelledby=fig5-title]", "desktop-15b-tabla-filtro-coseno");
  await page.click("[aria-labelledby=fig5-title] .seg__opt[data-value=all]");
  await scrollTo(page, "#fig7-title", -40);
  await shot(page, "desktop-15c-auditoria-clusteres");

  // video: no debe descargarse antes de abrir el modal; sin autoplay
  report.video = { requested_before_open: videoHits.length > 0 };
  await scrollTo(page, "#lab");
  await page.click(".video-open");
  await page.waitForTimeout(600);
  report.video.dialog_open = await page.evaluate(() => document.querySelector(".video-modal")?.open ?? false);
  report.video.autoplay = await page.evaluate(() => {
    const v = document.querySelector(".video-modal video");
    return !!v && (v.autoplay || !v.paused);
  });
  await shot(page, "desktop-16-video-modal");
  await page.keyboard.press("Escape");
  await page.waitForTimeout(300);
  report.video.closed_by_esc = await page.evaluate(() => !document.querySelector(".video-modal")?.open);
  report.viewports.desktop = await audit(page);
  await ctx.close();
}

async function laptop(browser) {
  const ctx = await browser.newContext({ viewport: { width: 1024, height: 768 }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  hook(page, "laptop");
  await page.goto(URL);
  await ready(page);
  await shot(page, "laptop-01-inicial");
  await shotEl(page, ".instrument", "laptop-01b-header");
  await scrollTo(page, "#lab");
  await shot(page, "laptop-02-lab");
  await scrollTo(page, "#slot-probe");
  await drawStroke(page, SEVEN);
  await shot(page, "laptop-03-lienzo");
  await scrollTo(page, "#audit");
  await page.waitForSelector(".dtable", { timeout: 15000 });
  await page.waitForTimeout(300);
  await shot(page, "laptop-04-auditoria");
  report.viewports.laptop = await audit(page);
  await ctx.close();
}

async function mobile(browser) {
  const ctx = await browser.newContext({
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 2,
    isMobile: true,
    hasTouch: true,
  });
  const page = await ctx.newPage();
  hook(page, "mobile");
  await page.goto(URL);
  await ready(page);
  await shot(page, "mobile-01-inicial");
  await page.tap(".formula__toggle");
  await page.waitForTimeout(200);
  await shot(page, "mobile-01b-formula-abierta");
  await page.tap(".formula__toggle");
  await scrollTo(page, "#lab");
  await shot(page, "mobile-02-mapa");
  await scrollTo(page, "#slot-player");
  await page.tap("[data-component=iteration-player] .btn--primary");
  await page.waitForTimeout(2500);
  await shot(page, "mobile-03-reproductor");
  await page.tap("[data-component=iteration-player] .btn--primary");
  await scrollTo(page, "#slot-grid");
  await shot(page, "mobile-04-grilla");
  await page.tap(".ccell[data-cluster='3']");
  await page.waitForTimeout(450);
  await shot(page, "mobile-05-inspector");
  await page.tap(".inspector .btn--ghost");
  await page.waitForTimeout(300);
  await scrollTo(page, "#slot-probe");
  await drawStroke(page, A);
  await shot(page, "mobile-06-lienzo");
  await scrollTo(page, ".draw__out");
  await shot(page, "mobile-07-lienzo-resultado");
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.tap('.instrument [data-value="manhattan"]');
  await page.waitForTimeout(900);
  await scrollTo(page, ".draw__out");
  await shot(page, "mobile-07b-lienzo-l1");
  await scrollTo(page, "#audit");
  await page.waitForSelector(".dtable", { timeout: 15000 });
  await page.waitForTimeout(300);
  await shot(page, "mobile-08-auditoria");
  report.viewports.mobile = await audit(page);
  await ctx.close();
}

async function reducedMotion(browser) {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: "reduce" });
  const page = await ctx.newPage();
  hook(page, "reduced");
  await page.goto(URL);
  await ready(page);
  report.reduced_motion = await page.evaluate(() => ({
    t_base: getComputedStyle(document.documentElement).getPropertyValue("--t-base").trim(),
    player_reduced: document.querySelector(".player")?.classList.contains("is-reduced") ?? false,
  }));
  await ctx.close();
}

function hook(page, tag) {
  page.on("console", (m) => {
    if (m.type() === "error") report.console_errors.push(`${tag}: ${m.text().slice(0, 200)}`);
  });
  page.on("pageerror", (e) => report.console_errors.push(`${tag}: ${String(e).slice(0, 200)}`));
  page.on("requestfailed", (r) => report.failed_requests.push(`${tag}: ${r.url()} ${r.failure()?.errorText ?? ""}`));
  page.on("response", (r) => {
    if (r.status() >= 400) report.failed_requests.push(`${tag}: ${r.url()} HTTP ${r.status()}`);
  });
}

/* ------------------------------------------------------------ main */
const browser = await chromium.launch();
try {
  for (const [name, fn] of [["desktop 1440×900", desktop], ["laptop 1024×768", laptop], ["móvil 390×844", mobile], ["reduced-motion", reducedMotion]]) {
    await fn(browser);
    log(`${name}: capturas OK`);
  }
} finally {
  await browser.close();
  stopServer();
}
writeFileSync(join(OUT, "report.json"), JSON.stringify(report, null, 2));
const v = report.viewports;
log(
  `errores consola: ${report.console_errors.length} · requests fallidos: ${report.failed_requests.length} · ` +
    `overflow px d/l/m: ${v.desktop?.overflow_px}/${v.laptop?.overflow_px}/${v.mobile?.overflow_px} · ` +
    `targets<44 d/l/m: ${v.desktop?.small_targets}/${v.laptop?.small_targets}/${v.mobile?.small_targets} · ` +
    `reduced-motion --t-base=${report.reduced_motion?.t_base} · video precargado: ${report.video?.requested_before_open} · ` +
    `modal: ${report.video?.dialog_open} · autoplay: ${report.video?.autoplay} · Esc cierra: ${report.video?.closed_by_esc} · ` +
    `cabecera px d/l/m: ${v.desktop?.header_px}/${v.laptop?.header_px}/${v.mobile?.header_px} · ` +
    `controles recortados d/l/m: ${v.desktop?.header_clipped}/${v.laptop?.header_clipped}/${v.mobile?.header_clipped} · ` +
    `títulos partidos: ${[...(v.desktop?.wrapped_titles ?? []), ...(v.laptop?.wrapped_titles ?? []), ...(v.mobile?.wrapped_titles ?? [])].length}`,
);
process.exit(report.console_errors.length ? 2 : 0);
