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

export default defineConfig({
  base: "./",
  plugins: [artifacts()],
  server: { port: 5173, strictPort: false },
  build: { target: "es2022", assetsInlineLimit: 0 },
});
