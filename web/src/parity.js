import { url } from './ort.js';
import { createSession, loadConfig, generate, decode, sha256Float32, sessionsFor } from './engine.js';

const epEl = document.getElementById('ep');
const caseEl = document.getElementById('case');
const warmEl = document.getElementById('warm');
const weightsEl = document.getElementById('weights');
const statusEl = document.getElementById('status');
const logEl = document.getElementById('log');
const resultsEl = document.getElementById('results');
const query = new URLSearchParams(location.search);
const epFilter = query.get('ep');
if (epFilter) epEl.value = epFilter;
const weightsValue = query.get('weights') || 'fp16';
if (![...weightsEl.options].some((o) => o.value === weightsValue)) {
  weightsEl.add(new Option(weightsValue, weightsValue, true, true));
}
weightsEl.value = weightsValue;
weightsEl.addEventListener('change', () => {
  const p = new URLSearchParams(location.search);
  p.set('weights', weightsEl.value);
  location.search = p.toString();
});

let golden = null;

function log(line) {
  logEl.textContent += `${line}\n`;
}

function cell(ok, text) {
  return `<span class="${ok ? 'ok' : 'fail'}">${ok ? 'ok' : 'FAIL'}</span> ${text}`;
}

async function init() {
  const res = await fetch(url('golden.json'));
  if (!res.ok) throw new Error(`golden.json: HTTP ${res.status}`);
  golden = await res.json();
  caseEl.innerHTML = golden.cases.map((c, i) =>
    `<option value="${i}">#${i} ${c.lang} — ${c.utterance.slice(0, 48)}</option>`).join('');
  statusEl.textContent = `${golden.cases.length} golden cases loaded.`;
}

async function run() {
  statusEl.textContent = 'Loading sessions…';
  logEl.textContent = '';
  resultsEl.innerHTML = '';
  const ep = epEl.value;
  const c = golden.cases[Number(caseEl.value)];
  try {
    const cfg = await loadConfig();
    const eps = sessionsFor(ep);
    const talker = await createSession('talker', eps.loop, log);
    const predictor = await createSession('predictor', eps.loop, log);
    const decoder = await createSession('decoder', eps.decoder, log);

    const maxFrames = Math.min(c.codes.length, 12);
    log(`generating ${maxFrames} frames, seed ${c.seed}, prompt ${c.prompt.text_ids.length} positions`);
    const t0 = performance.now();
    const frames = await generate({ talker, predictor }, cfg, c.prompt, c.seed, maxFrames, log);
    const genMs = performance.now() - t0;

    const mine = frames.flat();
    const theirs = c.codes.flat();
    let matched = 0;
    let firstBad = -1;
    for (let i = 0; i < Math.min(mine.length, theirs.length); i++) {
      if (mine[i] === theirs[i]) matched++;
      else if (firstBad < 0) firstBad = i;
    }

    const t1 = performance.now();
    const wave = await decode(decoder, frames.slice(0, 8));
    const decMs = performance.now() - t1;
    const hash = await sha256Float32(wave);
    const codesOk = matched === theirs.length && mine.length === theirs.length;
    // ORT CPU and ORT-web WASM/WebGPU use different kernels: waveform floats differ by ~1e-8.
    // Compare the committed first 1024 samples with a tolerance; the hash is informational only.
    let waveDiff = 0;
    const gw = c.wave_first_1024 || [];
    for (let i = 0; i < Math.min(gw.length, wave.length); i++) {
      waveDiff = Math.max(waveDiff, Math.abs(gw[i] - wave[i]));
    }
    const waveOk = waveDiff < 1e-4;

    // Cold numbers include shader compilation. A second pass on the same sessions
    // separates that from steady-state cost — crucial for choosing the loop backend.
    let warmGenMs = null;
    let warmDecMs = null;
    if (warmEl.checked) {
      log('warm pass — same sessions, same prompt');
      const t2 = performance.now();
      const warmFrames = await generate({ talker, predictor }, cfg, c.prompt, c.seed, maxFrames, () => {});
      warmGenMs = performance.now() - t2;
      const t3 = performance.now();
      await decode(decoder, warmFrames.slice(0, 8));
      warmDecMs = performance.now() - t3;
    }

    // 12 frames of audio = 12 / frame_rate seconds. Decode was timed on 8 frames,
    // so extrapolate linearly for an approximate real-time factor.
    const genForRtf = warmGenMs === null ? genMs : warmGenMs;
    const decForRtf = warmDecMs === null ? decMs : warmDecMs;
    const audioMs = (frames.length / cfg.frame_rate) * 1000;
    const totalMs = genForRtf + decForRtf * (frames.length / 8);
    const rtf = audioMs / totalMs;

    const rows = [
      ['codes compared', `${matched}/${theirs.length}`],
      ['first code mismatch', firstBad < 0 ? 'none' : `index ${firstBad} (frame ${Math.floor(firstBad / 16)}, group ${firstBad % 16})`],
      ['exact code parity', cell(codesOk, '')],
      ['wave max abs diff', cell(waveOk, `${waveDiff.toExponential(2)} over first ${gw.length} samples`)],
      ['wave SHA256 (informational)', `${hash.slice(0, 16)}… golden ${c.wave_sha256.slice(0, 16)}…`],
      ['generate (cold)', `${Math.round(genMs)} ms — ${(frames.length / (genMs / 1000)).toFixed(1)} frames/s`],
      ['generate (warm)', warmGenMs === null ? '—' : `${Math.round(warmGenMs)} ms — ${(frames.length / (warmGenMs / 1000)).toFixed(1)} frames/s`],
      ['decode 8 frames (cold)', `${Math.round(decMs)} ms`],
      ['decode 8 frames (warm)', warmDecMs === null ? '—' : `${Math.round(warmDecMs)} ms`],
      ['est. RTF (12 frames)', `${rtf.toFixed(2)}× (decode extrapolated from 8 frames)`],
      ['backend', ep === 'hybrid' ? 'hybrid — talker/predictor wasm, decoder webgpu' : ep],
    ];
    resultsEl.innerHTML = `<h2>Result — case #${c.index} (${c.lang})</h2><table><tbody>${rows.map(
      ([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('')}</tbody></table>`;
    statusEl.textContent = codesOk && waveOk ? 'G2 PASS — exact codes, waveform within tolerance.' : 'G2 not yet passing — see table.';

    talker.release?.();
    predictor.release?.();
    decoder.release?.();
  } catch (err) {
    statusEl.textContent = `Failed: ${err?.message || err}`;
    log(`ERROR: ${err?.stack || err}`);
  }
}

document.getElementById('run').addEventListener('click', run);
init().catch((e) => { statusEl.textContent = `Init failed: ${e?.message || e}`; });
