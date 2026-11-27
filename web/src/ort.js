import * as ort from 'onnxruntime-web/webgpu';

const IS_NODE = typeof window === 'undefined';
const BASE = (import.meta.env?.BASE_URL || '/').replace(/\/$/, '');

// Vite refuses to resolve a JS import() of a file in public/, so the wasm modules are
// streamed by vite.config.js from node_modules under /ortwasm/. Absolute URLs keep
// Vite's module resolver out of the way. The webgpu bundle hardcodes asyncify.
// In Node the package loads its own embedded wasm, so no paths override is needed.
if (!IS_NODE) {
  const WASM_BASE = `${window.location.origin}${BASE}/ortwasm/`;
  ort.env.wasm.wasmPaths = {
    mjs: `${WASM_BASE}ort-wasm-simd-threaded.asyncify.mjs`,
    wasm: `${WASM_BASE}ort-wasm-simd-threaded.asyncify.wasm`,
  };
}
ort.env.wasm.simd = true;
// Threads require COOP/COEP headers for SharedArrayBuffer; keep the dev tools simple.
ort.env.wasm.numThreads = 1;

function url(path) {
  const p = path.replace(/^\//, '');
  if (IS_NODE && process.env.LIBRA_MODEL_DIR) {
    // In the browser the middleware strips the /models prefix; do the same here.
    const rel = p.startsWith('models/') ? p.slice('models/'.length) : p;
    return `${process.env.LIBRA_MODEL_DIR.replace(/\/$/, '')}/${rel}`;
  }
  return `${BASE}/${p}`;
}

function sessionOptions(ep) {
  const options = { executionProviders: [ep], graphOptimizationLevel: 'all' };
  if (ep === 'webgpu') options.preferredOutputLocation = 'cpu';
  return options;
}

export { ort, BASE, url, sessionOptions };
