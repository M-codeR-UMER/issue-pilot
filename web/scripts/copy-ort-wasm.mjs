import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "..");
const srcDir = path.join(root, "node_modules", "onnxruntime-web", "dist");
const dstDir = path.join(root, "public", "ort");

if (!fs.existsSync(srcDir)) {
  console.log("[copy-ort-wasm] onnxruntime-web/dist not found yet, skipping.");
  process.exit(0);
}

fs.mkdirSync(dstDir, { recursive: true });

const files = fs
  .readdirSync(srcDir)
  .filter((name) => name.startsWith("ort-wasm") && (name.endsWith(".wasm") || name.endsWith(".mjs")));

for (const file of files) {
  fs.copyFileSync(path.join(srcDir, file), path.join(dstDir, file));
}

console.log(`[copy-ort-wasm] Copied ${files.length} ONNX Runtime Web assets to public/ort/`);
