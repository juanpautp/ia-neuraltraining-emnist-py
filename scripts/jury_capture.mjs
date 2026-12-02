#!/usr/bin/env node
/**
 * Capturas reales para /jury (Playwright + Chromium headless) sobre el build de producción.
 *
 *   node scripts/jury_capture.mjs [--no-build] [--port 4173] [--live]
 *
 * 1. `npm run build` en frontend/ (salvo --no-build) y `vite preview` en segundo plano.
 * 2. Desktop 1440×900, laptop 1024×768 y móvil 390×844: capturas de cada componente y estado.
 * 3. Registra errores de consola, requests fallidos, overflow horizontal y targets < 44 px.
 * 4. Motor en vivo (Fase 6): con el backend apagado verifica el modo artefactos (indicador OFFLINE, panel
 *    oculto, sin errores); con el backend activo (o `--live`, que lo exige) ejecuta K=15 desde el panel
 *    y comprueba que centroid-grid, scatter-2d, iteration-player y draw-probe reciben la corrida.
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
const REQUIRE_LIVE = args.includes("--live");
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

/** Cambia de módulo por hash (#/kmeans, #/knn, #/mlp, #/comparativa) y espera a que su vista esté visible. */
async function gotoRoute(page, route) {
  await page.evaluate((r) => {
    location.hash = `#/${r}`;
  }, route);
  await page.waitForFunction((r) => document.querySelector(`[data-route-view="${r}"]`)?.hidden === false, route);
  await page.waitForTimeout(350);
}

/** Trazo real con el ratón/puntero sobre el lienzo (coordenadas en el espacio 280×280). */
async function drawStroke(page, strokes, sel = ".draw__canvas") {
  const box = await page.locator(sel).first().boundingBox();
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
    // espacio desplazable por debajo del pie (p. ej. contenido oculto que aún ocupa alto)
    const extra_px = Math.max(0, Math.round(document.documentElement.scrollHeight - Math.max(innerHeight, document.querySelector("footer").getBoundingClientRect().bottom + scrollY)));
    const landmarks = ["header", "main", "footer"].filter((s) => document.querySelector(s)).length;
    const clipped = [...document.querySelectorAll(".instrument .seg__opt, .instrument .kpi, .formula__toggle")]
      .filter((e) => e.getBoundingClientRect().width > 0 && e.getBoundingClientRect().right > vw + 1).length;
    const header_px = Math.round(document.querySelector(".instrument")?.getBoundingClientRect().height ?? 0);
    const wrapped = [...document.querySelectorAll(".panel__title, .section-head__title, .instrument__title, .inspector__title")]
      .filter((e) => e.getBoundingClientRect().width > 0)
      .filter((e) => e.getBoundingClientRect().height > parseFloat(getComputedStyle(e).lineHeight || "20") * 1.6)
      .map((e) => e.textContent?.trim().slice(0, 30));
    return { overflow_px: overflow, extra_px, header_clipped: clipped, small_targets: small.length, small_sample: [...new Set(small)].slice(0, 5), landmarks, header_px, wrapped_titles: wrapped };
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

  // hover sobre el mapa (tooltip con miniatura real); con el panel en vivo arriba, el mapa queda más abajo
  await scrollTo(page, "#slot-scatter");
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

  await gotoRoute(page, "comparativa");
  await scrollTo(page, "#audit");
  await page.waitForSelector(".dtable", { timeout: 15000 });
  await page.waitForSelector(".icard", { timeout: 15000 });
  await page.waitForTimeout(300);
  await shot(page, "desktop-14-auditoria");
  await scrollTo(page, "#fig6-title", -40);
  await shotEl(page, "[aria-labelledby=fig6-title]", "desktop-15-comparador-metricas");
  await scrollTo(page, "#fig5a-title", -40);
  await page.click('[data-component=comparison-table] [aria-label="Filtrar por métrica"] [data-value=cosine]');
  await page.waitForTimeout(200);
  await shotEl(page, "[data-component=comparison-table]", "desktop-15b-tabla-filtro-coseno");
  await page.click('[data-component=comparison-table] [aria-label="Filtrar por métrica"] [data-value=all]');
  await scrollTo(page, "#fig7-title", -40);
  await shot(page, "desktop-15c-auditoria-clusteres");

  // video: no debe descargarse antes de abrir el modal; sin autoplay
  report.video = { requested_before_open: videoHits.length > 0 };
  await gotoRoute(page, "kmeans");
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
  await gotoRoute(page, "comparativa");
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
  await scrollTo(page, "#slot-scatter");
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
  await gotoRoute(page, "comparativa");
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


/* ------------------------------------------------------------ motor en vivo (Fase 6) */
async function engineMode() {
  try {
    const r = await fetch(`${URL}api/health`, { headers: { Accept: "application/json" } });
    const j = await r.json();
    return j.engine === "live" ? "live" : "offline";
  } catch {
    return "offline";
  }
}

async function engine(browser) {
  const mode = await engineMode();
  report.engine = { mode };
  if (REQUIRE_LIVE && mode !== "live") throw new Error("--live exige el backend en 127.0.0.1:8000 (npm run dev:backend)");
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  hook(page, "engine");
  await page.goto(URL);
  await ready(page);
  const status = () => page.locator("[data-component=engine-status]").innerText();
  const panelVisible = () => page.locator("[data-component=live-runner]").isVisible();
  const lab = async () =>
    page.evaluate(() => ({
      cells: document.querySelectorAll(".ccell").length,
      map: document.querySelector("[data-component=scatter-2d] .readout")?.textContent?.trim() ?? "",
      iter: document.querySelector("[data-component=iteration-player] .read__v")?.textContent?.trim() ?? "",
      sub: document.querySelector(".instrument__sub")?.textContent?.trim() ?? "",
      tag: document.querySelector("[data-component=draw-probe] .panel__aside")?.textContent?.trim() ?? "",
    }));

  if (mode === "offline") {
    await page.waitForFunction(() => /OFFLINE/.test(document.querySelector("[data-component=engine-status]")?.textContent ?? ""));
    report.engine.status = await status();
    report.engine.panel_visible = await panelVisible();
    report.engine.lab = await lab();
    await scrollTo(page, "#lab");
    await shotEl(page, "#lab .section-head", "desktop-17-motor-offline");
    await ctx.close();
    return;
  }

  // --- en vivo: K=15 desde el panel ---
  await page.waitForSelector("[data-component=live-runner]:not([hidden])", { timeout: 10000 });
  report.engine.status = await status();
  await scrollTo(page, "#lab");
  await shotEl(page, "[data-component=live-runner]", "desktop-17-live-reposo");
  await page.fill("#live-k", "15");
  await page.click("[data-component=live-runner] .live__run");
  await page.waitForSelector(".live__msg.is-ok", { timeout: 120000 });
  await page.waitForTimeout(500);
  report.engine.k15 = await lab();
  report.engine.k15_msg = await page.locator(".live__msg").innerText();
  report.engine.k15_player_rows = await page.evaluate(() => document.querySelectorAll(".slider__tick").length);
  await scrollTo(page, "#lab");
  await shot(page, "desktop-18-live-resultado");
  await shotEl(page, "[data-component=live-runner]", "desktop-18b-live-panel");

  // el lienzo dibuja contra los centroides nuevos (14 dígitos del trazo = clúster de la corrida en vivo)
  await scrollTo(page, "#slot-probe");
  await drawStroke(page, A);
  await page.waitForFunction(() => /EN VIVO/.test(document.querySelector("[data-component=draw-probe] .panel__aside")?.textContent ?? ""));
  report.engine.probe = await page.evaluate(() => document.querySelector(".winner")?.textContent?.replace(/\s+/g, " ").trim());
  await shotEl(page, "[data-component=draw-probe]", "desktop-19-live-lienzo");

  // reproductor sobre la corrida en vivo
  await scrollTo(page, "#slot-player");
  await page.click("[data-component=iteration-player] [aria-label^='Reiniciar']");
  await page.waitForTimeout(300);
  await shotEl(page, "[data-component=iteration-player]", "desktop-19b-live-player-iter0");

  // segunda corrida (Manhattan, 10 000 puntos): se captura a mitad del avance
  await scrollTo(page, "#lab");
  await page.click("[data-component=live-runner] [data-value=manhattan]");
  await page.click("[data-component=live-runner] [data-value='10000']");
  await page.click("[data-component=live-runner] .live__run");
  await page.waitForFunction(() => /^0[1-9]\//.test(document.querySelector(".live__readout .read__v")?.textContent ?? ""), null, { timeout: 60000 });
  report.engine.running_text = await status();
  await shotEl(page, "[data-component=live-runner]", "desktop-20-live-en-curso");
  await page.waitForSelector(".live__msg.is-ok", { timeout: 180000 });
  report.engine.manhattan = await lab();

  // validación de entradas y cancelación
  await page.fill("#live-k", "301");
  await page.click("[data-component=live-runner] .live__run");
  report.engine.invalid_msg = await page.locator(".live__msg").innerText();
  await page.fill("#live-k", "20");
  await page.click("[data-component=live-runner] [data-value=raw_784d]");
  await page.click("[data-component=live-runner] [data-value=euclidean]");
  await page.click("[data-component=live-runner] [data-value='112800']");
  await page.fill("#live-iter", "100");
  await page.click("[data-component=live-runner] .live__run");
  await page.waitForSelector(".live__stop:not([hidden])");
  await page.waitForTimeout(400);
  await page.click(".live__stop");
  await page.waitForFunction(() => /detenida/.test(document.querySelector(".live__msg")?.textContent ?? ""), null, { timeout: 30000 });
  report.engine.cancel_msg = await page.locator(".live__msg").innerText();
  report.engine.after_cancel = await lab(); // sigue la corrida Manhattan anterior

  // K=300 (límite ampliado en Fase 7): grilla con scroll interno, mapa y leyenda sin desbordar
  await scrollTo(page, "#lab");
  await page.fill("#live-k", "300");
  await page.click("[data-component=live-runner] [data-value=euclidean]");
  await page.click("[data-component=live-runner] [data-value='10000']");
  await page.fill("#live-iter", "12");
  await page.click("[data-component=live-runner] .live__run");
  await page.waitForSelector(".live__msg.is-ok", { timeout: 120000 });
  await page.waitForTimeout(600);
  report.engine.k300 = await lab();
  report.engine.k300.extra_px = (await audit(page)).extra_px;
  report.engine.k300.legend = await page.evaluate(() => document.querySelectorAll(".legend .chip").length);
  report.engine.k300.grid_scroll = await page.evaluate(() => {
    const g = document.querySelector(".cgrid-scroll");
    return { scrolls: g.scrollHeight > g.clientHeight, client_h: g.clientHeight, page_h: document.documentElement.scrollHeight };
  });
  await scrollTo(page, "#slot-scatter");
  await shot(page, "desktop-18c-live-k300");
  await page.evaluate(() => { document.querySelector(".cgrid-scroll").scrollTop = 6000; });
  await page.waitForTimeout(250);
  await shotEl(page, "[data-component=centroid-grid]", "desktop-18d-live-k300-grilla");
  await scrollTo(page, "#slot-diagnostics");
  await shotEl(page, "[data-component=diagnostics]", "desktop-18e-live-diagnostico");
  // crosshair sincronizado en el extremo derecho (K=300) y vista ampliada
  const first = await page.locator("[data-component=diagnostics] .chart--diag").first().boundingBox();
  await page.mouse.move(first.x + first.width - 20, first.y + first.height / 2);
  report.engine.diag_tip = await page.locator("[data-component=diagnostics] .dtip").innerText();
  report.engine.diag_guides = await page.locator("[data-component=diagnostics] .ax__hover[visibility=visible]").count();
  await shotEl(page, "[data-component=diagnostics]", "desktop-18f-live-diagnostico-crosshair");
  await page.click("[data-component=diagnostics] [data-value=wide]");
  await page.waitForTimeout(250);
  await shotEl(page, "[data-component=diagnostics]", "desktop-18g-live-diagnostico-ampliado");
  await page.click("[data-component=diagnostics] [data-value=cols]");

  // volver a precalculados
  await page.click(".live__back");
  await page.waitForFunction(() => document.querySelectorAll(".ccell").length === 47, null, { timeout: 20000 });
  report.engine.back = await lab();
  await page.waitForTimeout(300);
  report.viewports.engine_desktop = await audit(page);
  await ctx.close();

  // móvil: panel en vivo sin overflow y con targets ≥ 44 px
  const mctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
  const m = await mctx.newPage();
  hook(m, "engine-mobile");
  await m.goto(URL);
  await ready(m);
  await m.waitForSelector("[data-component=live-runner]:not([hidden])");
  await scrollTo(m, "#lab");
  await shotEl(m, "[data-component=live-runner]", "mobile-09-live-reposo");
  await m.tap("[data-component=live-runner] [data-value='10000']");
  await m.tap("[data-component=live-runner] .live__run");
  await m.waitForSelector(".live__msg.is-ok", { timeout: 120000 });
  await scrollTo(m, "#lab");
  await shotEl(m, "[data-component=live-runner]", "mobile-10-live-resultado");
  await scrollTo(m, "#slot-grid");
  await shot(m, "mobile-11-live-grilla");
  await scrollTo(m, "#slot-diagnostics");
  await shotEl(m, "[data-component=diagnostics]", "mobile-12-live-diagnostico");
  await m.locator("[data-component=diagnostics] .chart--diag").first().tap();
  report.engine.diag_tip_mobile = await m.locator("[data-component=diagnostics] .dtip").innerText();
  await shotEl(m, "[data-component=diagnostics]", "mobile-13-live-diagnostico-crosshair");
  report.viewports.engine_mobile = await audit(m);
  await mctx.close();
}

/* ------------------------------------------------------------ módulos (Fase 7) */
const ROUTES = ["kmeans", "knn", "mlp", "comparativa"];

async function modules(browser) {
  const mode = await engineMode();
  report.modules = { mode, desktop: {}, mobile: {} };
  const viewports = [
    ["desktop", { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 }],
    ["mobile", { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true }],
  ];
  for (const [vp, opts] of viewports) {
    const out = report.modules[vp];
    const ctx = await browser.newContext(opts);
    const page = await ctx.newPage();
    hook(page, `modules-${vp}`);
    // enlace directo a #/mlp: la vista K-Means (oculta al montar) debe seguir sana al volver
    await page.goto(`${URL}#/mlp`);
    await page.waitForSelector("[data-component=mlp-runner]", { timeout: 15000 });
    await page.waitForFunction(() => !document.querySelector(".skeleton--plot") && document.querySelector(".plot__layer"));
    await page.evaluate(() => document.fonts.ready);
    out.deep_link = await page.evaluate(() => ({ hash: location.hash, current: document.querySelector(".modnav__link[aria-current=page]")?.dataset.route, title: document.title }));

    for (const route of ROUTES) {
      await gotoRoute(page, route);
      if (route === "knn") await page.waitForSelector("[data-component=knn-runner] .kpi", { timeout: 15000 });
      if (route === "mlp") await page.waitForSelector("[data-component=mlp-runner] .kpi", { timeout: 15000 });
      if (route === "comparativa") await page.waitForSelector("[data-component=comparison-charts] svg", { timeout: 15000 });
      out[route] = await page.evaluate((r) => ({
        current: document.querySelector(".modnav__link[aria-current=page]")?.dataset.route,
        h1: document.querySelector(`[data-route-view="${r}"] h1`)?.textContent?.trim().slice(0, 40),
        visible_views: [...document.querySelectorAll("[data-route-view]")].filter((v) => !v.hidden).length,
        header_rows: document.querySelector(".instrument__inner") ? getComputedStyle(document.querySelector(".instrument__inner")).display : "none",
        plot_w: document.querySelector(".plot__layer")?.getBoundingClientRect().width ?? 0,
      }), route);
      out[route].audit = await audit(page);
      await shot(page, `${vp}-m-${route}`);
    }

    if (mode === "offline") {
      await gotoRoute(page, "knn");
      out.offline = await page.evaluate(() => ({
        engine: document.querySelector("[data-component=engine-status]")?.textContent,
        knn_kpis: document.querySelectorAll("[data-component=knn-runner] .kpi").length,
        knn_run_disabled: document.querySelector("[data-component=knn-runner] button[type=submit]")?.disabled,
        knn_canvas: document.querySelector("[data-component=knn-probe] .draw__empty")?.textContent,
        mlp_run_disabled: document.querySelector("[data-component=mlp-runner] button[type=submit]")?.disabled,
      }));
      await ctx.close();
      continue;
    }

    // --- en vivo: K-Means K=100 → KNN → MLP → Comparativa (con auditoría post-hoc) ---
    await gotoRoute(page, "kmeans");
    await page.waitForSelector("[data-component=live-runner]:not([hidden])", { timeout: 10000 });
    await page.fill("#live-k", "100");
    await page.click("[data-component=live-runner] [data-value='10000']");
    await page.click("[data-component=live-runner] .live__run");
    await page.waitForSelector(".live__msg.is-ok", { timeout: 120000 });
    out.kmeans_live = await page.evaluate(() => ({ cells: document.querySelectorAll(".ccell").length, map: document.querySelector("[data-component=scatter-2d] .readout")?.textContent?.trim() }));

    await gotoRoute(page, "knn");
    await page.fill("#knn-k", "7");
    await page.click("[data-component=knn-runner] [data-value='20000']");
    await page.click("[data-component=knn-runner] [data-value='2000']");
    await page.click("[data-component=knn-runner] button[type=submit]");
    await page.waitForSelector("[data-component=knn-runner] .live__msg.is-ok", { timeout: 120000 });
    await scrollTo(page, "[data-component=knn-probe]");
    await drawStroke(page, SEVEN, "[data-component=knn-probe] .draw__canvas");
    await page.waitForFunction(() => document.querySelectorAll("[data-component=knn-probe] .nbr").length === 7, null, { timeout: 15000 });
    out.knn_live = await page.evaluate(() => ({
      kpis: [...document.querySelectorAll("[data-component=knn-runner] .kpi")].map((k) => k.textContent.replace(/\s+/g, " ")),
      source: document.querySelector("[data-component=knn-runner] .tag--live")?.textContent,
      winner: document.querySelector("[data-component=knn-probe] .winner")?.textContent?.replace(/\s+/g, " ").trim(),
      neighbors: document.querySelectorAll("[data-component=knn-probe] .nbr").length,
    }));
    await shot(page, `${vp}-m-knn-live`);
    out.knn_live.audit = await audit(page);

    await gotoRoute(page, "mlp");
    await page.fill("#mlp-epochs", "10");
    await page.click("[data-component=mlp-runner] [data-value='20000']");
    await page.click("[data-component=mlp-runner] button[type=submit]");
    await page.waitForSelector("[data-component=mlp-runner] .live__msg.is-ok", { timeout: 180000 });
    await scrollTo(page, "[data-component=mlp-probe]");
    await drawStroke(page, A, "[data-component=mlp-probe] .draw__canvas");
    await page.waitForFunction(() => document.querySelectorAll("[data-component=mlp-probe] .bars--top5 .bars__row").length === 5, null, { timeout: 15000 });
    out.mlp_live = await page.evaluate(() => ({
      kpis: [...document.querySelectorAll("[data-component=mlp-runner] .kpi")].map((k) => k.textContent.replace(/\s+/g, " ")),
      curve_points: document.querySelectorAll("[data-component=mlp-runner] .chart--curve .line--acc").length,
      epochs_read: document.querySelector("[data-component=mlp-runner] .live__readout .read__v")?.textContent,
      top1: document.querySelector("[data-component=mlp-probe] .bars__row.is-win")?.textContent?.replace(/\s+/g, " ").trim(),
    }));
    await scrollTo(page, "[data-component=mlp-runner]");
    await shotEl(page, "[data-component=mlp-runner]", `${vp}-m-mlp-live-curva`);
    await shotEl(page, "[data-component=mlp-probe]", `${vp}-m-mlp-live-probe`);
    out.mlp_live.audit = await audit(page);

    await gotoRoute(page, "comparativa");
    await page.waitForFunction(() => document.querySelectorAll("[data-component=comparison-table] tr.is-live").length === 3, null, { timeout: 10000 });
    await scrollTo(page, "[data-component=comparison-table]");
    await page.locator("[data-component=comparison-table] tr.is-live button", { hasText: "Auditar" }).click();
    await page.waitForFunction(() => !document.querySelector("[data-component=comparison-table] tr.is-live button"), null, { timeout: 60000 });
    out.comparativa_live = await page.evaluate(() => ({
      live_rows: document.querySelectorAll("[data-component=comparison-table] tr.is-live").length,
      live_markers: document.querySelectorAll("[data-component=comparison-charts] .mk.is-live").length,
      session_note: document.querySelector(".cmp__session")?.textContent?.slice(0, 120),
      kmeans_live_row: document.querySelector("[data-component=comparison-table] tr.is-live")?.textContent?.replace(/\s+/g, " ").trim().slice(0, 160),
    }));
    await shot(page, `${vp}-m-comparativa-live`);
    await shotEl(page, "[data-component=comparison-charts]", `${vp}-m-comparativa-graficas`);
    out.comparativa_live.audit = await audit(page);
    // filtros y limpieza de la sesión
    await page.click('[data-component=comparison-table] [aria-label="Filtrar por algoritmo"] [data-value=knn]');
    out.comparativa_live.knn_only_rows = await page.evaluate(() => document.querySelectorAll("[data-component=comparison-table] tbody tr").length);
    await page.click('[data-component=comparison-table] [aria-label="Filtrar por algoritmo"] [data-value=all]');
    await page.click("[data-component=comparison-table] .btn--secondary");
    out.comparativa_live.after_clear = await page.evaluate(() => document.querySelectorAll("[data-component=comparison-table] tr.is-live").length);
    await ctx.close();
  }
}

function hook(page, tag) {
  page.on("console", (m) => {
    if (m.type() === "error") report.console_errors.push(`${tag}: ${m.text().slice(0, 200)}`);
  });
  page.on("pageerror", (e) => report.console_errors.push(`${tag}: ${String(e).slice(0, 200)}`));
  page.on("requestfailed", (r) => {
    // «Detener» cancela a propósito el flujo SSE de la corrida en vivo
    if (r.url().includes("/api/kmeans/run") && r.failure()?.errorText === "net::ERR_ABORTED") return;
    report.failed_requests.push(`${tag}: ${r.url()} ${r.failure()?.errorText ?? ""}`);
  });
  page.on("response", (r) => {
    if (r.status() >= 400) report.failed_requests.push(`${tag}: ${r.url()} HTTP ${r.status()}`);
  });
}

/* ------------------------------------------------------------ main */
const browser = await chromium.launch();
try {
  for (const [name, fn] of [["desktop 1440×900", desktop], ["laptop 1024×768", laptop], ["móvil 390×844", mobile], ["reduced-motion", reducedMotion], ["motor en vivo", engine], ["módulos", modules]]) {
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
    `espacio sobrante px d/m/K300/rutas: ${v.desktop?.extra_px}/${v.mobile?.extra_px}/${report.engine?.k300?.extra_px}/${Math.max(0, ...Object.values(report.modules ?? {}).flatMap((d) => Object.values(d).map((r) => r?.audit?.extra_px ?? 0)))} · ` +
    `overflow px d/l/m: ${v.desktop?.overflow_px}/${v.laptop?.overflow_px}/${v.mobile?.overflow_px} · ` +
    `targets<44 d/l/m: ${v.desktop?.small_targets}/${v.laptop?.small_targets}/${v.mobile?.small_targets} · ` +
    `reduced-motion --t-base=${report.reduced_motion?.t_base} · video precargado: ${report.video?.requested_before_open} · ` +
    `modal: ${report.video?.dialog_open} · autoplay: ${report.video?.autoplay} · Esc cierra: ${report.video?.closed_by_esc} · ` +
    `cabecera px d/l/m: ${v.desktop?.header_px}/${v.laptop?.header_px}/${v.mobile?.header_px} · ` +
    `controles recortados d/l/m: ${v.desktop?.header_clipped}/${v.laptop?.header_clipped}/${v.mobile?.header_clipped} · ` +
    `motor: ${report.engine?.mode} · rutas: ${ROUTES.filter((r) => report.modules?.desktop?.[r]?.audit?.overflow_px === 0 && report.modules?.mobile?.[r]?.audit?.overflow_px === 0).length}/4 sin overflow · ` +
    `títulos partidos: ${[...(v.desktop?.wrapped_titles ?? []), ...(v.laptop?.wrapped_titles ?? []), ...(v.mobile?.wrapped_titles ?? [])].length}`,
);
process.exit(report.console_errors.length ? 2 : 0);
