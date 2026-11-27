// Runs all fp32/fp16 per-graph precision combinations (8) in the browser, using the selected
// backend. On Apple Silicon use `hybrid`: the 193-call loop stays on WASM and the
// decoder runs on WebGPU, which is far faster than this box's WASM-only run.

import { ort, sessionOptions, url } from './ort.js';
import { modelUrlFor } from './weights.js';
import { sessionsFor, generate, decode } from './engine.js';

const GRAPHS = ['talker', 'predictor', 'decoder'];
const LEVELS = ['fp32', 'fp16'];
const COMBOS = LEVELS.flatMap((t) => LEVELS.flatMap((p) => LEVELS.map((d) => ({
  talker: t, predictor: p, decoder: d,
}))));

const epEl = document.getElementById('ep');
const caseEl = document.getElementById('case');
const statusEl = document.getElementById('status');
const logEl = document.getElementById('log');
const resultsEl = document.getElementById('results');
const progressEl = document.getElementById('progress');
const exportEl = document.getElementById('export');
let golden = null;
let results = [];
let running = false;

const log = (s) => { logEl.textContent += `${s}\n`; };
const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]);

async function init() {
  const res = await fetch(url('golden.json'));
  if (!res.ok) throw new Error(`golden.json: HTTP ${res.status}`);
  golden = await res.json();
  caseEl.innerHTML = golden.cases.map((c, i) =>
    `<option value="${i}">#${i} ${c.lang} — ${c.utterance.slice(0, 40)}</option>`).join('');
  statusEl.textContent = 'Ready — 8 combinations (INT8 removed; historical 27-combo data is in quant/matrix-mac-hybrid.json).';
}

async function checkAssets() {
  const el = document.getElementById('assets');
  el.innerHTML = '<p class="muted">Checking all 9 graph files…</p>';
  const rows = [];
  for (const g of GRAPHS) {
    for (const l of LEVELS) {
      try {
        const res = await fetch(modelUrlFor(g, l));
        // Read only the first chunk: the dev middleware ignores Range and would
        // otherwise hand us the whole 500 MB file for each of the 9 probes.
        let head = '';
        const reader = res.body?.getReader();
        if (reader) {
          const { value } = await reader.read();
          head = new TextDecoder().decode(value || new Uint8Array()).replace(/[^\x20-\x7e]/g, '.');
          await reader.cancel();
        }
        const len = Number(res.headers.get('content-length') || 0);
        const ok = res.ok && !head.startsWith('<!do') && len > 1000;
        rows.push({ g, l, ok, detail: `${res.status} · ${len} bytes · first bytes: ${head.slice(0, 12)}` });
      } catch (err) {
        rows.push({ g, l, ok: false, detail: String(err?.message || err) });
      }
    }
  }
  el.innerHTML = `<table><thead><tr><th>graph</th><th>level</th><th>status</th><th>detail</th></tr></thead><tbody>${
    rows.map((r) => `<tr><td>${r.g}</td><td>${r.l}</td><td class="${r.ok ? 'ok' : 'fail'}">${r.ok ? 'ok' : 'FAIL'}</td><td>${esc(r.detail)}</td></tr>`).join('')
  }</tbody></table>`;
}

async function fileSize(graph, level) {
  const res = await fetch(modelUrlFor(graph, level), { method: 'HEAD' });
  if (!res.ok) throw new Error(`${graph}/${level}: HTTP ${res.status}`);
  return Number(res.headers.get('content-length') || 0);
}

async function createSession(graph, level, ep) {
  const s = await ort.InferenceSession.create(modelUrlFor(graph, level), sessionOptions(ep));
  return s;
}

function render() {
  if (!results.length) return;
  const maxMs = Math.max(...results.filter((r) => !r.error).map((r) => r.genMs + r.decMs), 1);
  const rows = results.map((r) => {
    if (r.error) {
      return `<tr><td>${esc(r.label)}</td><td colspan="8" class="fail">${esc(r.error)}</td></tr>`;
    }
    const ok = r.codeOk && r.waveOk;
    return `<tr>
      <td>${esc(r.label)}</td>
      <td class="num">${r.mb}</td>
      <td class="${r.codeOk ? 'ok' : 'fail'}">${r.codes}</td>
      <td class="${r.waveOk ? 'ok' : 'fail'}">${r.waveDiff}</td>
      <td class="num">${r.genMs}</td><td class="num">${r.decMs}</td>
      <td class="num">${r.rtf}×</td>
      <td><div class="bar"><span style="width:${Math.round(100 * (r.genMs + r.decMs) / maxMs)}%"></span></div></td>
      <td class="${ok ? 'ok' : 'fail'}">${ok ? 'usable' : 'lossy'}</td>
    </tr>`;
  });
  resultsEl.innerHTML = `<table><thead><tr>
    <th>combination</th><th>MB</th><th>codes</th><th>wave diff</th>
    <th>gen ms</th><th>dec ms</th><th>RTF</th><th>time</th><th>status</th>
    </tr></thead><tbody>${rows.join('')}</tbody></table>`;
}

async function run() {
  if (running) return;
  running = true;
  exportEl.disabled = true;
  results = [];
  logEl.textContent = '';
  render();
  const started = performance.now();
  const ep = epEl.value;
  const eps = sessionsFor(ep);
  const c = golden.cases[Number(caseEl.value)];
  try {
    const cfg = await (await fetch(url('models/config.json'))).json();
    const sizes = {};
    for (const g of GRAPHS) for (const l of LEVELS) sizes[`${g}/${l}`] = await fileSize(g, l);

    for (let i = 0; i < COMBOS.length; i++) {
      const combo = COMBOS[i];
      const label = GRAPHS.map((g) => `${g}=${combo[g]}`).join(',');
      progressEl.style.width = `${Math.round(100 * i / COMBOS.length)}%`;
      statusEl.textContent = `Running ${i + 1}/${COMBOS.length}: ${label}`;
      let sessions = null;
      try {
        // Assign each session as soon as it exists: if a later one fails, `finally`
        // must still release the earlier ones, or each failed combo leaks ~1.3 GB
        // and the next ones die with std::bad_alloc.
        sessions = {};
        sessions.talker = await createSession('talker', combo.talker, eps.loop);
        sessions.predictor = await createSession('predictor', combo.predictor, eps.loop);
        sessions.decoder = await createSession('decoder', combo.decoder, eps.decoder);
        // Warm kernels, then measure one clean pass.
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
        for (let k = 0; k < Math.min(mine.length, theirs.length); k++) if (mine[k] === theirs[k]) matched++;
        let waveDiff = 0;
        const gw = c.wave_first_1024 || [];
        for (let k = 0; k < Math.min(gw.length, wave.length); k++) waveDiff = Math.max(waveDiff, Math.abs(gw[k] - wave[k]));
        const mb = Math.round(GRAPHS.reduce((a, g) => a + sizes[`${g}/${combo[g]}`], 0) / 1e6);
        const audioMs = (12 / cfg.frame_rate) * 1000;
        const rtf = audioMs / (genMs + decMs * (12 / 8));
        results.push({
          ...combo, label, mb, codes: `${matched}/${theirs.length}`,
          codeOk: matched === theirs.length,
          waveDiff: +waveDiff.toExponential(3), waveOk: waveDiff < 1e-4,
          genMs: Math.round(genMs), decMs: Math.round(decMs), rtf: +rtf.toFixed(2),
        });
        log(`${label.padEnd(48)} ${mb} MB  ${matched}/${theirs.length}  ${waveDiff.toExponential(2)}`);
      } catch (err) {
        results.push({ ...combo, label, error: String(err?.message || err).slice(0, 200) });
        log(`${label} ERROR ${err?.message || err}`);
      } finally {
        if (sessions) for (const s of Object.values(sessions)) s.release?.();
      }
      render();
    }
    progressEl.style.width = '100%';
    statusEl.textContent = `Done in ${Math.round(performance.now() - started)} ms — ${results.filter((r) => r.codeOk && r.waveOk).length}/${COMBOS.length} usable.`;
    exportEl.disabled = false;
  } finally {
    running = false;
  }
}

exportEl.addEventListener('click', () => {
  const blob = new Blob([JSON.stringify({ host: 'mac-browser', backend: epEl.value, results }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `matrix-${epEl.value}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
});
document.getElementById('check').addEventListener('click', () => checkAssets().catch((e) => {
  statusEl.textContent = `Asset check failed: ${e?.message || e}`;
}));
document.getElementById('run').addEventListener('click', run);
init().catch((e) => { statusEl.textContent = `Init failed: ${e?.message || e}`; });
