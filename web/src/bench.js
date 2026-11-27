// Version-aware benchmark. Each entry in poc/bench/versions.json is one "version":
// a weights spec + backend + optional model URL overrides (for a finetune). The
// runner measures cold/warm generation, first-frame and first-audio latency, decode,
// RTF, and golden code/waveform agreement, then exports a JSON the offline report
// generator (poc/bench/report.mjs) turns into standalone charts.
import { ort, sessionOptions, url } from './ort.js';
import { modelUrlFor, parseWeights } from './weights.js';
import { loadConfig, generate, generateFrames, decode, sessionsFor } from './engine.js';

const caseEl = document.getElementById('case');
const statusEl = document.getElementById('status');
const logEl = document.getElementById('log');
const resultsEl = document.getElementById('results');
const chartsEl = document.getElementById('charts');
const progressEl = document.getElementById('progress');
const exportEl = document.getElementById('export');
const warmEl = document.getElementById('warm');
const versionsEl = document.getElementById('versions');
let golden = null;
let versionConfig = null;
let cfg = null;
let gpuInfo = null;
let results = [];
let running = false;

const log = (s) => { logEl.textContent += `${s}\n`; };
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const mean = (a) => a.length ? a.reduce((x, y) => x + y, 0) / a.length : null;
const round = (v, n = 0) => v === null || v === undefined ? '—' : Number(v).toFixed(n);

async function init() {
  const [g, v, c] = await Promise.all([
    fetch(url('golden.json')), fetch(url('bench-versions.json')), loadConfig(),
  ]);
  if (!g.ok) throw new Error(`golden.json: HTTP ${g.status}`);
  if (!v.ok) throw new Error(`bench-versions.json: HTTP ${v.status}`);
  golden = await g.json();
  versionConfig = await v.json();
  cfg = c;
  caseEl.innerHTML = `<option value="all">All ${golden.cases.length} cases</option>` +
    golden.cases.map((x, i) => `<option value="${i}">#${i} ${x.lang} — ${x.utterance.slice(0, 44)}</option>`).join('');
  versionsEl.textContent = versionConfig.versions.map((x) =>
    `${x.id}: ${esc(x.label)} (${x.backend}, ${x.weights})`).join(' · ');
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    gpuInfo = adapter?.info ? `${adapter.info.vendor} / ${adapter.info.architecture}` : 'unknown';
  } catch { gpuInfo = 'unavailable'; }
  statusEl.textContent = `Ready — ${versionConfig.versions.length} versions, ${golden.cases.length} cases, GPU ${gpuInfo}.`;
}

function sessionUrl(version, graph, level) {
  const override = version.models?.[graph];
  if (!override) return modelUrlFor(graph, level);
  return /^https?:\/\//.test(override) ? override : url(override);
}

async function fileMb(version, levels) {
  let total = 0;
  for (const g of ['talker', 'predictor', 'decoder']) {
    const res = await fetch(sessionUrl(version, g, levels[g]), { method: 'HEAD' });
    if (!res.ok) throw new Error(`${g}: HTTP ${res.status}`);
    total += Number(res.headers.get('content-length') || 0);
  }
  return Math.round(total / 1e6);
}

async function measureCase(sessions, c, warm) {
  const maxFrames = Math.min(c.codes.length, 12);
  const t0 = performance.now();
  const it = generateFrames(sessions, cfg, c.prompt, c.seed, maxFrames, () => {});
  let step = await it.next();
  const firstFrameMs = step.done ? null : performance.now() - t0;
  const frames = [];
  while (!step.done) { frames.push(step.value); step = await it.next(); }
  const genMs = performance.now() - t0;

  const t2 = performance.now();
  await decode(sessions.decoder, frames.slice(0, 2));
  const firstChunkMs = performance.now() - t2;

  const t3 = performance.now();
  const wave = await decode(sessions.decoder, frames.slice(0, 8));
  const decMs = performance.now() - t3;

  const mine = frames.flat();
  const theirs = c.codes.flat();
  let matched = 0;
  for (let i = 0; i < Math.min(mine.length, theirs.length); i++) if (mine[i] === theirs[i]) matched++;
  let waveDiff = 0;
  const gw = c.wave_first_1024 || [];
  for (let i = 0; i < Math.min(gw.length, wave.length); i++) waveDiff = Math.max(waveDiff, Math.abs(gw[i] - wave[i]));

  let warmGenMs = null;
  let warmDecMs = null;
  if (warm) {
    const t4 = performance.now();
    const wf = await generate(sessions, cfg, c.prompt, c.seed, maxFrames, () => {});
    warmGenMs = performance.now() - t4;
    const t5 = performance.now();
    await decode(sessions.decoder, wf.slice(0, 8));
    warmDecMs = performance.now() - t5;
  }
  const audioMs = (frames.length / cfg.frame_rate) * 1000;
  const totalMs = (warmGenMs ?? genMs) + (warmDecMs ?? decMs) * (frames.length / 8);
  return {
    caseIndex: c.index ?? golden.cases.indexOf(c), lang: c.lang, utterance: c.utterance,
    frames: frames.length,
    genMs: Math.round(genMs), warmGenMs: warmGenMs === null ? null : Math.round(warmGenMs),
    decMs: Math.round(decMs), warmDecMs: warmDecMs === null ? null : Math.round(warmDecMs),
    firstFrameMs: firstFrameMs === null ? null : Math.round(firstFrameMs),
    firstChunkMs: Math.round(firstChunkMs),
    firstAudioMs: firstFrameMs === null ? null : Math.round(firstFrameMs + firstChunkMs),
    codes: `${matched}/${theirs.length}`, codeOk: matched === theirs.length && mine.length === theirs.length,
    waveDiff: +waveDiff.toExponential(3), waveOk: waveDiff < 1e-4,
    rtf: +(audioMs / totalMs).toFixed(2),
    genFps: +(frames.length / (genMs / 1000)).toFixed(1),
  };
}

function chartSvg(title, rows, unit, formatter = String) {
  const width = 520, rowH = 25, left = 168, right = 78;
  const height = rows.length * rowH + 36;
  const max = Math.max(...rows.map((r) => r.value ?? 0), 1e-9);
  const bars = rows.map((r, i) => {
    const y = 26 + i * rowH;
    const w = Math.max(1, Math.round((width - left - right) * ((r.value ?? 0) / max)));
    const color = r.usable === false ? '#c62828' : r.usable === true ? '#16794c' : '#4c7ddb';
    return `<text x="${left - 8}" y="${y + 12}" text-anchor="end" font-size="11" font-family="system-ui">${esc(r.label)}</text>` +
      `<rect x="${left}" y="${y + 2}" width="${w}" height="15" rx="2" fill="${color}" opacity="0.85"/>` +
      `<text x="${left + w + 6}" y="${y + 13}" font-size="11" font-family="system-ui">${esc(formatter(r.value))}</text>`;
  }).join('');
  return `<div><h3>${esc(title)} <span class="muted">(${esc(unit)})</span></h3>` +
    `<svg width="${width}" height="${height}" role="img" aria-label="${esc(title)}">${bars}</svg></div>`;
}

function render() {
  if (!results.length) return;
  const agg = results.map((r) => {
    const cs = r.cases;
    return {
      label: r.id, usable: cs.every((x) => x.codeOk && x.waveOk),
      mb: r.mb, gen: mean(cs.map((x) => x.warmGenMs ?? x.genMs)),
      dec: mean(cs.map((x) => x.warmDecMs ?? x.decMs)),
      firstAudio: mean(cs.map((x) => x.firstAudioMs).filter((x) => x !== null)),
      rtf: mean(cs.map((x) => x.rtf)),
    };
  });
  chartsEl.innerHTML = [
    chartSvg('Download size', agg.map((a) => ({ label: a.label, value: a.mb, usable: a.usable })), 'MB', (v) => round(v)),
    chartSvg('Generate (warm)', agg.map((a) => ({ label: a.label, value: a.gen, usable: a.usable })), 'ms', (v) => round(v)),
    chartSvg('First audio', agg.map((a) => ({ label: a.label, value: a.firstAudio, usable: a.usable })), 'ms', (v) => round(v)),
    chartSvg('Decode 8 frames (warm)', agg.map((a) => ({ label: a.label, value: a.dec, usable: a.usable })), 'ms', (v) => round(v)),
    chartSvg('RTF (higher = faster)', agg.map((a) => ({ label: a.label, value: a.rtf, usable: a.usable })), '×', (v) => round(v, 2)),
  ].join('');
  const rows = results.map((r) => {
    const ok = r.cases.every((x) => x.codeOk && x.waveOk);
    const codes = [...new Set(r.cases.map((x) => x.codes))].join(', ');
    return `<tr><td>${esc(r.id)}</td><td class="num">${r.mb}</td><td class="${ok ? 'ok' : 'fail'}">${esc(codes)}</td>` +
      `<td class="num">${round(mean(r.cases.map((x) => x.warmGenMs ?? x.genMs)))}</td>` +
      `<td class="num">${round(mean(r.cases.map((x) => x.firstAudioMs).filter((x) => x !== null)))}</td>` +
      `<td class="num">${round(mean(r.cases.map((x) => x.warmDecMs ?? x.decMs)))}</td>` +
      `<td class="num">${round(mean(r.cases.map((x) => x.rtf)), 2)}</td>` +
      `<td class="${ok ? 'ok' : 'fail'}">${ok ? 'usable' : 'lossy'}</td></tr>`;
  });
  resultsEl.innerHTML = `<table><thead><tr><th>version</th><th>MB</th><th>codes</th><th>gen ms</th>` +
    `<th>first audio ms</th><th>dec ms</th><th>RTF</th><th>status</th></tr></thead><tbody>${rows.join('')}</tbody></table>`;
}

async function run() {
  if (running) return;
  running = true;
  exportEl.disabled = true;
  results = [];
  logEl.textContent = '';
  render();
  const selected = caseEl.value === 'all' ? golden.cases : [golden.cases[Number(caseEl.value)]];
  const versions = versionConfig.versions;
  try {
    for (let i = 0; i < versions.length; i++) {
      const v = versions[i];
      const label = `${v.id} (${v.backend}, ${v.weights})`;
      progressEl.style.width = `${Math.round(100 * i / versions.length)}%`;
      statusEl.textContent = `Benchmarking ${i + 1}/${versions.length}: ${label}`;
      log(label);
      let sessions = null;
      try {
        const levels = parseWeights(v.weights);
        const mb = await fileMb(v, levels);
        const eps = sessionsFor(v.backend);
        sessions = {
          talker: await ort.InferenceSession.create(sessionUrl(v, 'talker', levels.talker), sessionOptions(eps.loop)),
          predictor: await ort.InferenceSession.create(sessionUrl(v, 'predictor', levels.predictor), sessionOptions(eps.loop)),
          decoder: await ort.InferenceSession.create(sessionUrl(v, 'decoder', levels.decoder), sessionOptions(eps.decoder)),
        };
        const cases = [];
        for (const c of selected) {
          cases.push(await measureCase(sessions, c, warmEl.checked));
          statusEl.textContent = `${label} — case ${cases.length}/${selected.length}`;
        }
        results.push({
          ...v, mb, backend: v.backend, weights: v.weights, cases,
        });
        log(`  ${mb} MB, ${cases.length} cases, ${cases.every((x) => x.codeOk && x.waveOk) ? 'usable' : 'lossy'}`);
      } catch (err) {
        results.push({ ...v, mb: 0, cases: [], error: String(err?.message || err).slice(0, 200) });
        log(`  ERROR ${err?.message || err}`);
      } finally {
        if (sessions) for (const s of Object.values(sessions)) s.release?.();
      }
      render();
    }
    progressEl.style.width = '100%';
    statusEl.textContent = `Done — ${results.filter((r) => r.cases.length && r.cases.every((x) => x.codeOk && x.waveOk)).length}/${versions.length} usable. Export JSON, then generate charts with poc/bench/report.mjs.`;
    exportEl.disabled = false;
  } finally {
    running = false;
  }
}

exportEl.addEventListener('click', () => {
  const payload = {
    schema: 'libra-bench/1',
    generated: new Date().toISOString(),
    host: { userAgent: navigator.userAgent, platform: navigator.platform, gpu: gpuInfo },
    config: { frameRate: cfg.frame_rate, numCodeGroups: cfg.num_code_groups, cases: selectedCount() },
    versions: results,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'bench-results.json';
  a.click();
  URL.revokeObjectURL(a.href);
});
function selectedCount() {
  return caseEl.value === 'all' ? golden.cases.length : 1;
}
document.getElementById('run').addEventListener('click', run);
init().catch((e) => { statusEl.textContent = `Init failed: ${e?.message || e}`; });
