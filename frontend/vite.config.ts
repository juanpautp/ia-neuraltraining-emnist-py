import { cpSync, createReadStream, existsSync, statSync } from "node:fs";
import { extname, join, normalize, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";

/**
 * Los artefactos viven en ../artifacts (versionados en git, generados por ml/).
 * - dev:   se sirven tal cual bajo /artifacts/* (sin copiarlos a public/).
 * - build: se copian a dist/artifacts/ al cerrar el bundle.
 * El frontend siempre los pide con rutas relativas a BASE_URL.
 */
const ARTIFACTS = fileURLToPath(new URL("../artifacts", import.meta.url));
const MIME: Record<string, string> = {
  ".json": "application/json; charset=utf-8",
  ".bin": "application/octet-stream",
};

function artifacts(): Plugin {
  let outDir = "";
  return {
    name: "emnist-artifacts",
    configResolved(cfg) {
      outDir = resolve(cfg.root, cfg.build.outDir);
    },
    configureServer(server) {
      server.middlewares.use("/artifacts", (req, res, next) => {
        const rel = decodeURIComponent((req.url ?? "/").split("?")[0]);
        const file = normalize(join(ARTIFACTS, rel));
        if (!file.startsWith(ARTIFACTS + sep) || !existsSync(file) || !statSync(file).isFile()) {
          next();
          return;
        }
        res.setHeader("Content-Type", MIME[extname(file)] ?? "application/octet-stream");
        res.setHeader("Content-Length", String(statSync(file).size));
        res.setHeader("Cache-Control", "no-cache");
        createReadStream(file).pipe(res);
      });
    },
    closeBundle() {
      cpSync(ARTIFACTS, join(outDir, "artifacts"), {
        recursive: true,
        filter: (src) => !src.endsWith(".gitkeep"),
      });
    },
  };
}

/**
 * Motor K-Means en vivo (Fase 6): FastAPI en 127.0.0.1:8000 (override: LIVE_API).
 * - /api/* se reenvía tal cual (incluido el flujo SSE de POST /api/kmeans/run), en dev y en preview.
 * - /api/health lo atiende antes el plugin: si el backend no responde contesta 200 {engine:"offline"},
 *   así la app detecta el modo artefactos sin dejar errores de red en la consola del navegador.
 */
const LIVE_API = process.env.LIVE_API ?? "http://127.0.0.1:8000";

function liveHealth(): Plugin {
  const middleware = async (_req: unknown, res: import("node:http").ServerResponse) => {
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.setHeader("Cache-Control", "no-store");
    try {
      const upstream = await fetch(`${LIVE_API}/api/health`, { signal: AbortSignal.timeout(1500) });
      res.statusCode = upstream.status;
      res.end(await upstream.text());
    } catch {
      res.statusCode = 200;
      res.end(JSON.stringify({ status: "offline", engine: "offline" }));
    }
  };
  return {
    name: "emnist-live-health",
    configureServer(server) {
      server.middlewares.use("/api/health", middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use("/api/health", middleware);
    },
  };
}

const apiProxy = { "/api": { target: LIVE_API, changeOrigin: false } };

export default defineConfig({
  base: "./",
  plugins: [artifacts(), liveHealth()],
  server: { port: 5173, strictPort: false, proxy: apiProxy },
  preview: { proxy: apiProxy },
  build: { target: "es2022", assetsInlineLimit: 0 },
});
