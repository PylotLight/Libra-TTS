// Dev-only: headless end-to-end check (text -> PCM) against the golden fixture.
// Usage: LIBRA_MODEL_DIR=<hf snapshot> bun scripts/synth-node.mjs
import { readFileSync } from 'node:fs';
import { ort, sessionOptions } from '../src/ort.js';
import { createSynth } from '../src/synthesize.js';

const root = process.env.LIBRA_MODEL_DIR;
if (!root) throw new Error('Set LIBRA_MODEL_DIR to an HF snapshot');

// In the browser these URLs are served by vite.config.js middleware.
globalThis.fetch = async (input) => {
  const raw = String(input).replace(/^http:\/\/localhost:\d+/, '');
  const file = raw.startsWith('/') ? raw : `${root}/${raw.replace(/^models\//, '')}`;
  const body = readFileSync(file);
  return new Response(body, { status: 200 });
};

const golden = JSON.parse(readFileSync(new URL('../../golden/golden.json', import.meta.url), 'utf8'));
const c = golden.cases[0];
const sessions = {};
for (const name of ['talker', 'predictor', 'decoder']) {
  const bytes = new Uint8Array(readFileSync(`${root}/onnx/${name}.onnx`));
  sessions[name] = await ort.InferenceSession.create(bytes, sessionOptions('wasm'));
  console.log(`${name} loaded`);
}

const eng = await createSynth({ backend: 'wasm', sessions, onLog: (s) => console.log(`  ${s}`) });
const chunks = [];
let first = null;
const t0 = performance.now();
for await (const pcm of eng.synthesize(c.text, {
  lang: 'en', voice: 'nina', seed: 0, maxFrames: 12,
})) {
  if (first === null) first = performance.now() - t0;
  chunks.push(pcm);
}
const wave = new Float32Array(chunks.reduce((a, c) => a + c.length, 0));
let p = 0;
for (const c2 of chunks) { wave.set(c2, p); p += c2.length; }
let maxDiff = 0;
for (let i = 0; i < Math.min(1024, wave.length); i++) maxDiff = Math.max(maxDiff, Math.abs(wave[i] - c.wave_first_1024[i]));
console.log(`chunks ${chunks.length}, samples ${wave.length}, first chunk ${Math.round(first)} ms`);
console.log(`wave max abs diff vs golden: ${maxDiff}`);
console.log(maxDiff < 1e-4 ? 'SYNTH: PASS' : 'SYNTH: FAIL');
