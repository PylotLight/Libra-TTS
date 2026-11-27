import { createReadStream, existsSync, readdirSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

const REPO = 'models--Ekam--Libra-TTS';
const WASM_DIST = resolve('node_modules', 'onnxruntime-web', 'dist');
// Quantized graphs are build artifacts, deliberately outside the git repo.
// process.cwd() is poc/webgpu-probe, so ../../../ is the repo's parent directory.
// Place the copied quant folder there (sibling of libra-tts-poc), or set LIBRA_QUANT_DIR.
const QUANT_ROOT = process.env.LIBRA_QUANT_DIR || resolve('../../../libra-quant');

function newestHfSnapshot() {
  const base = join(homedir(), '.cache', 'huggingface', 'hub', REPO, 'snapshots');
  if (!existsSync(base)) return null;
  return readdirSync(base)
    .map((name) => {
      const p = join(base, name);
      return { p, mtime: statSync(p).mtimeMs };
    })
    .sort((a, b) => b.mtime - a.mtime)[0]?.p ?? null;
}

function modelRoot() {
  if (process.env.LIBRA_MODEL_DIR) return resolve(process.env.LIBRA_MODEL_DIR);
  return newestHfSnapshot() ?? resolve('public/models');
}

function streamFile(req, res, file) {
  if (!existsSync(file) || !statSync(file).isFile()) {
    res.statusCode = 404;
    res.setHeader('Content-Type', 'text/plain');
    res.end(`Not found: ${file}`);
    return;
  }
  const size = statSync(file).size;
  res.setHeader('Content-Length', String(size));
  res.setHeader('Accept-Ranges', 'bytes');
  if (req.method === 'HEAD') {
    res.statusCode = 200;
    res.end();
    return;
  }
  createReadStream(file).pipe(res);
}

function libraModels() {
  const root = modelRoot();
  console.log(`[libra-probe] model root: ${root}`);
  const middleware = (req, res, next) => {
    const match = req.url?.match(/^\/models\/(onnx\/[A-Za-z0-9_.-]+\.onnx|config\.json|tokenizer\.json|frontend\/[A-Za-z0-9_.-]+)(\?.*)?$/);
    if (!match) return next();
    const name = match[1];
    res.setHeader('Content-Type', name.endsWith('.json')
      ? 'application/json; charset=utf-8'
      : name.endsWith('.txt') || name.endsWith('.tsv')
        ? 'text/plain; charset=utf-8'
        : 'application/octet-stream');
    streamFile(req, res, join(root, match[1]));
  };
  return {
    name: 'libra-model-files',
    configureServer(server) { server.middlewares.use(middleware); },
    configurePreviewServer(server) { server.middlewares.use(middleware); },
  };
}

function goldenFixtures() {
  const file = resolve('../golden/golden.json');
  const middleware = (req, res, next) => {
    if (req.url?.split('?')[0] !== '/golden.json') return next();
    res.setHeader('Content-Type', 'application/json');
    streamFile(req, res, file);
  };
  return {
    name: 'libra-golden',
    configureServer(server) { server.middlewares.use(middleware); },
    configurePreviewServer(server) { server.middlewares.use(middleware); },
  };
}

function benchVersions() {
  const file = resolve('../bench/versions.json');
  const middleware = (req, res, next) => {
    if (req.url?.split('?')[0] !== '/bench-versions.json') return next();
    res.setHeader('Content-Type', 'application/json');
    streamFile(req, res, file);
  };
  return {
    name: 'libra-bench-versions',
    configureServer(server) { server.middlewares.use(middleware); },
    configurePreviewServer(server) { server.middlewares.use(middleware); },
  };
}

function quantModels() {
  console.log(`[libra-probe] quant root: ${QUANT_ROOT}`);
  const middleware = (req, res, next) => {
    // Accept both /quant/fp16/talker.onnx and /quant/fp16/talker.fp16.onnx —
    // src/weights.js emits the latter, and a mismatch fell through to Vite's
    // SPA fallback (HTML), which ORT reported as "protobuf parsing failed".
    const match = req.url?.match(/^\/quant\/(fp16|int8)\/(talker|predictor|decoder)(?:\.\1)?\.onnx(\?.*)?$/);
    if (!match) return next();
    res.setHeader('Content-Type', 'application/octet-stream');
    streamFile(req, res, join(QUANT_ROOT, match[1], `${match[2]}.${match[1]}.onnx`));
  };
  return {
    name: 'libra-quant-models',
    configureServer(server) { server.middlewares.use(middleware); },
    configurePreviewServer(server) { server.middlewares.use(middleware); },
  };
}

function jaAccentWasm() {
  // Vite's dep prebundler rewrites wasm-bindgen's new URL('frontend_bg.wasm', import.meta.url)
  // to /node_modules/.vite/deps/frontend_bg.wasm, which is not a real file in dev. The
  // browser then gets the SPA HTML fallback (starts with "<!doctype") and instantiation fails.
  // Production builds emit the wasm correctly, so this only patches the dev server.
  const file = resolve('node_modules/@yomiscript/ja-accent/wasm/pkg/frontend_bg.wasm');
  const middleware = (req, res, next) => {
    if (req.url?.split('?')[0] !== '/node_modules/.vite/deps/frontend_bg.wasm') return next();
    res.setHeader('Content-Type', 'application/wasm');
    streamFile(req, res, file);
  };
  return {
    name: 'libra-ja-accent-wasm',
    configureServer(server) { server.middlewares.use(middleware); },
  };
}

function libraWasm() {
  console.log(`[libra-probe] wasm source: ${WASM_DIST}`);
  const middleware = (req, res, next) => {
    const match = req.url?.match(/^\/ortwasm\/([A-Za-z0-9_.-]+\.(?:mjs|wasm))(\?.*)?$/);
    if (!match) return next();
    res.setHeader('Content-Type', match[1].endsWith('.mjs') ? 'text/javascript' : 'application/wasm');
    streamFile(req, res, join(WASM_DIST, match[1]));
  };
  return {
    name: 'libra-ort-wasm',
    configureServer(server) { server.middlewares.use(middleware); },
    configurePreviewServer(server) { server.middlewares.use(middleware); },
  };
}

export default defineConfig({
  // Let ORT-web load its own ESM/wasm at runtime instead of prebundling it.
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  plugins: [libraModels(), libraWasm(), goldenFixtures(), jaAccentWasm(), quantModels(), benchVersions()],
  build: {
    rollupOptions: {
      input: {
        probe: fileURLToPath(new URL('./index.html', import.meta.url)),
        engine: fileURLToPath(new URL('./engine.html', import.meta.url)),
        synth: fileURLToPath(new URL('./synth.html', import.meta.url)),
        g3: fileURLToPath(new URL('./g3.html', import.meta.url)),
        matrix: fileURLToPath(new URL('./matrix.html', import.meta.url)),
        bench: fileURLToPath(new URL('./bench.html', import.meta.url)),
      },
    },
  },
});
