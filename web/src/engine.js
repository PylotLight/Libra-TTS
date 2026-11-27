// Dev parity engine: mirrors upstream libra_tts/onnx_backend.py exactly.
// Given a golden prompt + seed, it runs talker -> predictor (16x/frame) -> decoder
// and reports code/waveform agreement. No tokenizer/frontend needed for this gate.

import { ort, sessionOptions } from './ort.js';
import { modelUrl, WEIGHTS_LABEL } from './weights.js';
import { firstCode, residualCode, sample } from './sampling.js';

const CHUNK = 8;

function metaOf(session) {
  const raw = session.inputMetadata;
  const entries = Array.isArray(raw)
    ? raw.filter((m) => m && m.isTensor !== false).map((m) => [m.name, m])
    : Object.entries(raw || {});
  return entries.map(([name, m]) => ({
    name,
    type: m.type || m.dataType || 'float32',
    dims: m.shape || m.dims || [],
  }));
}

function zeros(dims) {
  const d = dims.map((x) => (typeof x === 'string' ? 0 : Number(x) || 0));
  return new ort.Tensor('float32', new Float32Array(d.reduce((a, b) => a * b, 1)), d);
}

function i64(values, dims) {
  return new ort.Tensor('int64', BigInt64Array.from(values.map(BigInt)), dims);
}

function out(res, names, suffix) {
  const name = names.find((n) => n === suffix) || names.find((n) => n.endsWith(suffix));
  if (!name || !res[name]) throw new Error(`missing output '${suffix}'; got ${names.join(',')}`);
  return res[name];
}

export async function createSession(name, ep, onLog = () => {}) {
  const t0 = performance.now();
  const session = await ort.InferenceSession.create(modelUrl(name), sessionOptions(ep));
  onLog(`${name} (${ep}, ${WEIGHTS_LABEL}): session ${Math.round(performance.now() - t0)} ms`);
  return session;
}

// Measured on Apple Silicon: WebGPU loses on the 193-call autoregressive loop but
// wins ~15x on the decoder's single conv/upsample pass. Keep the loop on WASM and
// run only the decoder on WebGPU.
export function sessionsFor(backend) {
  if (backend === 'hybrid') return { loop: 'wasm', decoder: 'webgpu' };
  return { loop: backend, decoder: backend };
}

export async function loadConfig() {
  const res = await fetch(url('models/config.json'));
  if (!res.ok) throw new Error(`config.json: HTTP ${res.status}`);
  return res.json();
}

export async function* generateFrames({ talker, predictor }, cfg, prompt, seed, maxFrames, onLog = () => {}) {
  const t = cfg.talker;
  const p = cfg.predictor;
  const s = {
    temperature: cfg.sampling.temperature,
    topK: cfg.sampling.top_k,
    repetitionPenalty: cfg.sampling.repetition_penalty,
    minNewFrames: cfg.sampling.min_new_frames,
    subTemperature: cfg.sampling.sub_temperature,
    subTopK: cfg.sampling.sub_top_k,
  };
  const eos = cfg.codec_ids.eos;
  const suppressed = cfg.suppressed_code0;
  const zT = zeros([t.layers, 1, t.kv_heads, 0, t.head_dim]);
  const zP = zeros([p.layers, 1, p.kv_heads, 0, p.head_dim]);
  const tn = talker.outputNames;
  const pn = predictor.outputNames;

  const runTalker = async (pText, codes, k, v) => {
    const n = pText ? pText.text_ids.length : 0;
    const feeds = {
      text_ids: i64(pText ? pText.text_ids : [], [1, n]),
      text_mask: new ort.Tensor('float32', Float32Array.from(pText ? pText.text_mask : []), [1, n]),
      codec_ids: i64(pText ? pText.codec_ids : [], [1, n]),
      codec_mask: new ort.Tensor('float32', Float32Array.from(pText ? pText.codec_mask : []), [1, n]),
      codes: codes ? i64(codes, [1, 1, codes.length]) : i64([], [1, 0, cfg.num_code_groups]),
      past_k: k,
      past_v: v,
    };
    const res = await talker.run(feeds);
    return [out(res, tn, 'h'), out(res, tn, 'logits'), out(res, tn, 'present_k'), out(res, tn, 'present_v')];
  };

  let [h, lg, k, v] = await runTalker(prompt, null, zT, zT);
  const seen = new Uint8Array(lg.data.length);

  for (let f = 0; f < maxFrames; f++) {
    const c0 = sample(firstCode(lg.data, seen, f, s, eos, suppressed), seed, f, 0);
    if (c0 === eos) break;
    seen[c0] = 1;

    // 16 residual predictor calls per frame: first call consumes code0, then g=1..15.
    let pk = zP;
    let pv = zP;
    let res = await predictor.run({ h, code: i64([c0], [1]), past_k: pk, past_v: pv });
    let plg = out(res, pn, 'logits');
    pk = out(res, pn, 'present_k');
    pv = out(res, pn, 'present_v');
    const codes = [c0];
    let code = c0;
    for (let g = 1; g < cfg.num_code_groups; g++) {
      res = await predictor.run({ h, code: i64([code], [1]), past_k: pk, past_v: pv });
      plg = out(res, pn, 'logits');
      pk = out(res, pn, 'present_k');
      pv = out(res, pn, 'present_v');
      code = sample(residualCode(plg.data, s), seed, f, g);
      codes.push(code);
    }
    if ((f + 1) % 8 === 0) onLog(`frame ${f + 1}/${maxFrames}`);
    // Yield before advancing the talker: the consumer can decode this frame while
    // the generator is paused, which is how first-audio streaming works.
    yield codes;
    if (f + 1 < maxFrames) {
      [h, lg, k, v] = await runTalker(null, codes, k, v);
    }
  }
}

export async function generate(...args) {
  const frames = [];
  for await (const f of generateFrames(...args)) frames.push(f);
  return frames;
}

// Stateful decoder: any chunk size works because the graph carries explicit state.
export function createDecoderStream(decoder) {
  const metas = metaOf(decoder);
  const state = {};
  for (const m of metas) {
    if (m.name !== 'codes' && m.name !== 'start') state[m.name] = zeros(m.dims);
  }
  let offset = 0;
  return {
    get offset() { return offset; },
    async push(frames) {
      const chunks = [];
      for (let i = 0; i < frames.length; i += CHUNK) {
        const part = frames.slice(i, i + CHUNK);
        const res = await decoder.run({
          codes: i64(part.flat(), [1, part.length, cfgGroups(part)]),
          start: i64([offset], [1]),
          ...state,
        });
        chunks.push(res.wave.data);
        offset += part.length;
        for (const name of Object.keys(state)) {
          const next = res[`new_${name}`];
          if (!next) throw new Error(`decoder output 'new_${name}' missing`);
          state[name] = next;
        }
      }
      if (!chunks.length) return new Float32Array(0);
      const total = chunks.reduce((a, c) => a + c.length, 0);
      const wave = new Float32Array(total);
      let p = 0;
      for (const c of chunks) { wave.set(c, p); p += c.length; }
      return wave;
    },
  };
}

export async function decode(decoder, frames) {
  return createDecoderStream(decoder).push(frames);
}

function cfgGroups(part) {
  return part[0]?.length ?? 16;
}

export async function sha256Float32(wave) {
  const buf = new ArrayBuffer(wave.length * 4);
  new Float32Array(buf).set(wave);
  const digest = await crypto.subtle.digest('SHA-256', buf);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}
