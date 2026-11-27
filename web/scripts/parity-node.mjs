// Dev-only: verify G2 parity headlessly on this box (no browser/GPU needed).
// Usage:
//   LIBRA_MODEL_DIR=~/.cache/huggingface/hub/models--Ekam--Libra-TTS/snapshots/<sha> \
//     bun scripts/parity-node.mjs [caseIndex]
import { readFileSync } from 'node:fs';
import { ort, sessionOptions } from '../src/ort.js';
import { generate, decode, sha256Float32 } from '../src/engine.js';

const root = process.env.LIBRA_MODEL_DIR;
if (!root) throw new Error('Set LIBRA_MODEL_DIR to an HF snapshot containing onnx/ and config.json');

// Dev correctness reference stays fp32; the app/pages default to fp16.
const mode = process.env.WEIGHTS_MODE || 'fp32';
const spec = process.env.WEIGHTS_SPEC;
const quantRoot = process.env.LIBRA_QUANT_DIR || '/Data/files/libra-quant';
const LEVELS = ['fp32', 'fp16', 'int8'];
const levelFor = (name) => {
  if (!spec) return mode;
  if (LEVELS.includes(spec)) return spec; // e.g. WEIGHTS_SPEC=int8, not a graph=level pair
  const found = spec.split(',').map((s) => s.trim().split('=')).find(([g]) => g === name);
  return found?.[1] || mode;
};
const graphPath = (name) => {
  const level = levelFor(name);
  return level === 'fp32'
    ? `${root}/onnx/${name}.onnx`
    : `${quantRoot}/${level}/${name}.${level}.onnx`;
};
console.log(`weights: ${spec || mode}`);
const cfg = JSON.parse(readFileSync(`${root}/config.json`, 'utf8'));
const golden = JSON.parse(readFileSync(new URL('../../golden/golden.json', import.meta.url), 'utf8'));
const idx = Number(process.argv[2] ?? 0);
const c = golden.cases[idx];

const log = (s) => console.log(`  ${s}`);
console.log(`case #${idx} ${c.lang}: ${c.utterance.slice(0, 64)}`);
const sessions = {};
for (const name of ['talker', 'predictor', 'decoder']) {
  const t = performance.now();
  // Bun reports itself as a browser to ORT-web, so pass bytes instead of a path.
  const bytes = new Uint8Array(readFileSync(graphPath(name)));
  sessions[name] = await ort.InferenceSession.create(bytes, sessionOptions('wasm'));
  log(`${name} session ${Math.round(performance.now() - t)} ms`);
}

const maxFrames = Math.min(c.codes.length, 12);
const t0 = performance.now();
const frames = await generate(sessions, cfg, c.prompt, c.seed, maxFrames, log);
const genMs = performance.now() - t0;
const mine = frames.flat();
const theirs = c.codes.flat();
let matched = 0;
let firstBad = -1;
for (let i = 0; i < Math.min(mine.length, theirs.length); i++) {
  if (mine[i] === theirs[i]) matched++;
  else if (firstBad < 0) firstBad = i;
}
log(`codes ${matched}/${theirs.length}, first mismatch ${firstBad < 0 ? 'none' : firstBad}`);
for (let f = 0; f < frames.length; f++) {
  const ok = frames[f].every((v, g) => v === c.codes[f][g]);
  const bad = frames[f].map((v, g) => v === c.codes[f][g] ? null : `${g}:${v}≠${c.codes[f][g]}`).filter(Boolean);
  log(`frame ${f}: ${ok ? 'exact' : `diff ${bad.slice(0, 5).join(' ')}`}`);
}
log(`generate ${Math.round(genMs)} ms`);

const t1 = performance.now();
const wave = await decode(sessions.decoder, frames.slice(0, 8));
const hash = await sha256Float32(wave);
log(`decode 8 frames ${Math.round(performance.now() - t1)} ms`);
log(`wave sha ${hash.slice(0, 16)}… golden ${c.wave_sha256.slice(0, 16)}…`);
const gw = c.wave_first_1024;
let maxDiff = 0;
let nDiff = 0;
for (let i = 0; i < Math.min(gw.length, wave.length); i++) {
  const d = Math.abs(gw[i] - wave[i]);
  if (d) nDiff++;
  maxDiff = Math.max(maxDiff, d);
}
log(`wave first 10 js   ${[...wave.slice(0, 10)].map((v) => v.toFixed(5)).join(' ')}`);
log(`wave first 10 py   ${gw.slice(0, 10).map((v) => Number(v).toFixed(5)).join(' ')}`);
log(`max abs diff (first 1024): ${maxDiff} (${nDiff} samples differ)`);
console.log(matched === theirs.length && maxDiff < 1e-4 ? 'PARITY: PASS' : 'PARITY: FAIL');
