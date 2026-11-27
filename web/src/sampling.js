// Exact JS port of upstream libra_tts/sampling.py (Apache 2.0).
// All arithmetic that numpy does in float32/uint32 is fround'd / masked here: a
// single precision or wraparound difference changes the Gumbel argmax and thus every code.

const K_SEED = 0x9e3779b1;
const K_STEP = 0x85ebca77;
const K_GROUP = 0xc2b2ae3d;
const K_TOK = 0x27d4eb2f;

function fmix32(h) {
  h = (h ^ (h >>> 16)) >>> 0;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h = (h ^ (h >>> 13)) >>> 0;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

// Uniform (0,1] float32 [n_tok], counter-based on (seed, frame, group, token).
export function hashUniform(seed, frame, group, nTok) {
  const base = (Math.imul(seed, K_SEED) + Math.imul(frame, K_STEP) + Math.imul(group, K_GROUP)) >>> 0;
  const h0 = fmix32(base);
  const u = new Float32Array(nTok);
  for (let t = 0; t < nTok; t++) {
    let h = fmix32((h0 ^ Math.imul(t, K_TOK)) >>> 0);
    h = fmix32((h + 0x6a09e667) >>> 0);
    u[t] = Math.fround((Math.fround(h >>> 8) + 0.5) / 16777216);
  }
  return u;
}

export function topKMask(x, k) {
  const n = x.length;
  if (k <= 0 || k >= n) return x;
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((a, b) => x[b] - x[a]); // np.partition(x, -k)[-k] = k-th largest
  const kth = x[idx[k - 1]];
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = x[i] < kth ? -Infinity : x[i];
  return out;
}

export function sample(x, seed, frame, group) {
  const u = hashUniform(seed, frame, group, x.length);
  let best = -Infinity;
  let bestI = 0;
  for (let i = 0; i < x.length; i++) {
    // np.log on float32 arrays is float32; fround each step to match.
    const logU = Math.fround(Math.log(u[i]));
    const negLogU = Math.fround(-logU);
    const logNegLogU = Math.fround(Math.log(negLogU));
    // upstream: y = x - np.log(-np.log(u)); logNegLogU is already that log.
    let y = Math.fround(x[i] - logNegLogU);
    if (Number.isNaN(y)) y = -Infinity; // masked token with u == 1 is never chosen
    if (y > best) { best = y; bestI = i; } // np.argmax keeps the first maximum
  }
  return bestI;
}

export function firstCode(logits, seen, frame, s, eos, suppressed) {
  const x = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    let v = Math.fround(logits[i]);
    if (s.repetitionPenalty !== 1 && seen[i]) {
      v = Math.fround(v < 0 ? Math.fround(v * s.repetitionPenalty) : Math.fround(v / s.repetitionPenalty));
    }
    x[i] = v;
  }
  const keep = frame >= s.minNewFrames ? x[eos] : -Infinity;
  const [lo, hi] = suppressed;
  for (let i = Math.max(0, lo); i < Math.min(x.length, hi); i++) x[i] = -Infinity;
  x[eos] = keep;
  for (let i = 0; i < x.length; i++) x[i] = Math.fround(x[i] / s.temperature);
  return topKMask(x, s.topK);
}

export function residualCode(logits, s) {
  const x = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) x[i] = Math.fround(Math.fround(logits[i]) / s.subTemperature);
  return topKMask(x, s.subTopK);
}
