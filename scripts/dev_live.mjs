#!/usr/bin/env node
/**
 * Levanta el motor en vivo (FastAPI, :8000) y el frontend (Vite, :5173) juntos.
 *
 *   npm run dev:live            (desde la raíz)   ·   npm --prefix frontend run dev:live
 *   node scripts/dev_live.mjs [--preview] [--backend]
 *     --preview  build de producción + vite preview en :4173 (en vez de vite dev)
 *     --backend  solo el motor FastAPI (el frontend ya corre aparte)
 *
 * Ctrl+C detiene ambos; si uno muere, se detiene el otro. Vite reenvía /api al backend (vite.config.ts).
 */
import { spawn, spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const FRONT = join(ROOT, "frontend");
const PY = join(ROOT, ".venv", "bin", "python");
const preview = process.argv.includes("--preview");
const backendOnly = process.argv.includes("--backend");
const log = (m) => console.log(`[dev:live] ${m}`);

if (!existsSync(PY)) {
  console.error("[dev:live] falta .venv: uv venv --python 3.11 .venv && uv pip install -q -r requirements.txt");
  process.exit(1);
}
if (!existsSync(join(ROOT, "data", "emnist_balanced.npz"))) {
  console.error("[dev:live] falta data/emnist_balanced.npz (ejecuta ml/download_emnist.py)");
  process.exit(1);
}
if (spawnSync(PY, ["-c", "import fastapi, uvicorn"], { stdio: "ignore" }).status !== 0) {
  console.error("[dev:live] faltan fastapi/uvicorn: uv pip install -q -r requirements.txt");
  process.exit(1);
}

const children = [];
let closing = false;
function stopAll(code) {
  if (closing) return;
  closing = true;
  for (const c of children) {
    try {
      c.kill("SIGTERM");
    } catch {
      /* ya terminado */
    }
  }
  setTimeout(() => process.exit(code), 300);
}
function start(name, cmd, args, cwd) {
  const c = spawn(cmd, args, { cwd, stdio: "inherit" });
  c.on("exit", (code, sig) => {
    if (!closing) log(`${name} terminó (${sig ?? code}); deteniendo el resto`);
    stopAll(code ?? 1);
  });
  children.push(c);
}

if (preview && !backendOnly) {
  const b = spawnSync("npm", ["run", "build", "--silent"], { cwd: FRONT, stdio: "inherit" });
  if (b.status !== 0) process.exit(b.status ?? 1);
}
start("backend", PY, ["-m", "uvicorn", "backend.server:app", "--host", "127.0.0.1", "--port", "8000", "--log-level", "warning"], ROOT);
if (!backendOnly) start("frontend", "npx", ["vite", ...(preview ? ["preview", "--port", "4173"] : [])], FRONT);
log(`backend http://127.0.0.1:8000/api/health${backendOnly ? "" : ` · frontend ${preview ? "http://localhost:4173" : "http://localhost:5173"}`} (Ctrl+C detiene ${backendOnly ? "el motor" : "ambos"})`);
process.on("SIGINT", () => stopAll(0));
process.on("SIGTERM", () => stopAll(0));
