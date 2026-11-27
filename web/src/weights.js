// Per-graph weight precision. fp16 is the shipped default (872 MB total, exact codes);
// fp32 comes from the HF cache as a correctness reference. INT8 was investigated and
// removed (see quant/INT8-INVESTIGATION.md) but the parser accepts it for local dev.
// fp16 graphs are served from LIBRA_QUANT_DIR (default: ../../../libra-quant).
// Query form: ?weights=fp32  or  ?weights=talker=fp16,predictor=fp16,decoder=fp32
// Unspecified graphs in a custom spec default to fp16.
import { url } from './ort.js';

const GRAPHS = ['talker', 'predictor', 'decoder'];
const LEVELS = ['fp32', 'fp16', 'int8'];

export function parseWeights(spec) {
  const all = (v) => Object.fromEntries(GRAPHS.map((g) => [g, v]));
  if (!spec) return all('fp16');
  if (spec === 'fp32') return all('fp32');
  if (LEVELS.includes(spec)) return all(spec);
  const out = all('fp16');
  for (const part of String(spec).split(',')) {
    const [g, p] = part.split('=').map((s) => s?.trim());
    if (GRAPHS.includes(g) && LEVELS.includes(p)) out[g] = p;
  }
  return out;
}

const requested = typeof location === 'undefined'
  ? process.env.WEIGHTS_SPEC : new URLSearchParams(location.search).get('weights');
export const WEIGHTS = parseWeights(requested);
export const WEIGHTS_LABEL = GRAPHS.map((g) => `${g[0]}:${WEIGHTS[g]}`).join(' ');

export function modelUrlFor(graph, level) {
  return level === 'fp32'
    ? url(`models/onnx/${graph}.onnx`)
    : url(`quant/${level}/${graph}.${level}.onnx`);
}

export function modelUrl(graph) {
  return modelUrlFor(graph, WEIGHTS[graph]);
}
