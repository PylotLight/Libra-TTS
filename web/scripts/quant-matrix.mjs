// Dev-only: measure every per-graph precision combination headlessly (ORT-web WASM).
// Usage: LIBRA_MODEL_DIR=<hf snapshot> bun scripts/quant-matrix.mjs
// Writes ../../poc/quant/matrix-results.json. No Mac/GPU required.
import { readFileSync, statSync, writeFileSync } from 'node:fs';
import { ort, sessionOptions } from '../src/ort.js';
import { generate, decode } from '../src/engine.js';

const root = process.env.LIBRA_MODEL_DIR;
if (!root) throw new Error('Set LIBRA_MODEL_DIR to an HF snapshot');
const quantRoot = process.env.LIBRA_QUANT_DIR || '/Data/files/libra-quant';
const GRAPHS = ['talker', 'predictor', 'decoder'];
const LEVELS = ['fp32', 'fp16', 'int8'];

const cfg = JSON.parse(readFileSync(`${root}/config.json`, 'utf8'));
const golden = JSON.parse(readFileSync(new URL('../../golden/golden.json', import.meta.url), 'utf8'));
const c = golden.cases[0];

function pathFor(graph, level) {
  return level === 'fp32'
    ? `${root}/onnx/${graph}.onnx`
    : `${quantRoot}/${level}/${graph}.${level}.onnx`;
}

// Do not cache sessions across combinations: 9 simultaneously loaded graphs exhaust
// the WASM heap (std::bad_alloc). Create and release per combination instead.
async function sessionFor(graph, level) {
  return ort.InferenceSession.create(
    new Uint8Array(readFileSync(pathFor(graph, level))), sessionOptions('wasm'),
  );
}

const results = [];
const combos = LEVELS.flatMap((t) => LEVELS.flatMap((p) => LEVELS.map((d) => ({ talker: t, predictor: p, decoder: d }))));

for (const combo of combos) {
  const label = GRAPHS.map((g) => `${g}=${combo[g]}`).join(',');
  let sessions = null;
  try {
    sessions = {
      talker: await sessionFor('talker', combo.talker),
      predictor: await sessionFor('predictor', combo.predictor),
      decoder: await sessionFor('decoder', combo.decoder),
    };
    // First pass warms kernels; second pass is the steady-state timing.
    await generate(sessions, cfg, c.prompt, c.seed, 12, () => {});
    const t0 = performance.now();
    const frames = await generate(sessions, cfg, c.prompt, c.seed, 12, () => {});
    const genMs = performance.now() - t0;
    const t1 = performance.now();
    const wave = await decode(sessions.decoder, frames.slice(0, 8));
    const decMs = performance.now() - t1;

    const mine = frames.flat();
    const theirs = c.codes.flat();
    let matched = 0;
    for (let i = 0; i < Math.min(mine.length, theirs.length); i++) if (mine[i] === theirs[i]) matched++;
    let waveDiff = 0;
    for (let i = 0; i < Math.min(1024, wave.length); i++) waveDiff = Math.max(waveDiff, Math.abs(wave[i] - c.wave_first_1024[i]));
    const bytes = GRAPHS.reduce((a, g) => a + statSync(pathFor(g, combo[g])).size, 0);
    const audioMs = (12 / cfg.frame_rate) * 1000;
    const totalMs = genMs + decMs * (12 / 8);
    results.push({
      ...combo, label, bytes, mb: +(bytes / 1e6).toFixed(0),
      codes: `${matched}/${theirs.length}`, codeOk: matched === theirs.length,
      waveDiff: +waveDiff.toExponential(3), waveOk: waveDiff < 1e-4,
      genMs: Math.round(genMs), decMs: Math.round(decMs), rtf: +(audioMs / totalMs).toFixed(2),
    });
    console.log(`${label.padEnd(48)} ${String(results.at(-1).mb).padStart(4)} MB  codes ${results.at(-1).codes.padEnd(7)} wave ${results.at(-1).waveDiff} gen ${results.at(-1).genMs} dec ${results.at(-1).decMs}`);
  } catch (err) {
    results.push({ ...combo, label, error: String(err?.message || err).slice(0, 200) });
    console.log(`${label.padEnd(48)} ERROR ${String(err?.message || err).slice(0, 100)}`);
  } finally {
    if (sessions) for (const s of Object.values(sessions)) s.release?.();
  }
}

const out = new URL('../quant/matrix-results.json', import.meta.url);
writeFileSync(out, JSON.stringify({ host: 'linux-wasm', generated: new Date().toISOString(), results }, null, 2));
console.log(`wrote ${out.pathname}`);
