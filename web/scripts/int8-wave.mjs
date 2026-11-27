// Dev-only: compare decoder precision by waveform SNR, not just max abs diff.
import { readFileSync } from 'node:fs';
import { ort, sessionOptions } from '../src/ort.js';
import { generate, decode } from '../src/engine.js';

const root = process.env.LIBRA_MODEL_DIR;
const cfg = JSON.parse(readFileSync(`${root}/config.json`, 'utf8'));
const golden = JSON.parse(readFileSync(new URL('../../golden/golden.json', import.meta.url), 'utf8'));
const c = golden.cases[0];
const gw = c.wave_first_1024;
const path = (level, name) => `${process.env.LIBRA_QUANT_DIR}/${level}/${name}.${level}.onnx`;
const session = async (file, ep) => ort.InferenceSession.create(
  new Uint8Array(readFileSync(file)), sessionOptions(ep),
);

const talker = await session(path('fp16', 'talker'), 'wasm');
const predictor = await session(path('fp16', 'predictor'), 'wasm');
const frames = await generate({ talker, predictor }, cfg, c.prompt, c.seed, 12, () => {});
for (const level of ['fp16', 'int8']) {
  try {
    const decoder = await session(path(level, 'decoder'), 'wasm');
    const wave = await decode(decoder, frames.slice(0, 8));
    let sig = 0, err = 0, max = 0;
    for (let i = 0; i < Math.min(gw.length, wave.length); i++) {
      sig += gw[i] * gw[i];
      const d = gw[i] - wave[i];
      err += d * d;
      max = Math.max(max, Math.abs(d));
    }
    const n = Math.min(gw.length, wave.length);
    const snr = 10 * Math.log10(sig / Math.max(err, 1e-30));
    console.log(`${level}: rms(signal)=${Math.sqrt(sig / n).toExponential(3)} rms(err)=${Math.sqrt(err / n).toExponential(3)} max=${max.toExponential(3)} SNR=${snr.toFixed(1)} dB`);
  } catch (e) {
    console.log(`${level}: ERROR ${e.message}`);
  }
}
