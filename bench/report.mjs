// Dev-only: turn one or more benchmark JSON files into a standalone HTML chart
// report (inline SVG, no CDN, no dependencies). Accepts libra-bench/1 exports
// from /bench.html and the older matrix-hybrid.json schema.
// Usage: bun poc/bench/report.mjs results/bench-results.json [-o report.html]
import { readFileSync, writeFileSync } from 'node:fs';

const args = process.argv.slice(2);
let out = 'report.html';
const files = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === '-o' || args[i] === '--out') out = args[++i];
  else files.push(args[i]);
}
if (!files.length) {
  throw new Error('usage: bun poc/bench/report.mjs <results.json> [...] [-o report.html]');
}

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
));
const num = (v, n = 0) => v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toFixed(n);
const mean = (a) => a.length ? a.reduce((x, y) => x + y, 0) / a.length : null;
const short = (level) => level === 'fp32' ? '32' : level === 'fp16' ? '16' : '8';

function normalize(doc, file) {
  if (doc.schema === 'libra-bench/1' && Array.isArray(doc.versions)) {
    return {
      source: file, generated: doc.generated, host: doc.host,
      versions: doc.versions.map((v) => ({
        id: v.id, label: v.label || v.id, notes: v.notes, error: v.error,
        mb: v.mb || null, cases: v.cases || [],
      })),
    };
  }
  if (Array.isArray(doc.results)) {
    return {
      source: file, generated: doc.generated, host: { backend: doc.backend },
      versions: doc.results.map((r) => ({
        id: `${short(r.t)}-${short(r.p)}-${short(r.d)}`, label: r.label, notes: r.error,
        error: r.error, mb: r.mb || null,
        cases: r.error ? [] : [{
          codes: r.codes, codeOk: !!r.codeOk, waveDiff: r.waveDiff, waveOk: !!r.waveOk,
          genMs: r.genMs, warmGenMs: r.genMs, decMs: r.decMs, warmDecMs: r.decMs,
          rtf: r.rtf, firstAudioMs: null,
        }],
      })),
    };
  }
  throw new Error(`unrecognised schema in ${file}`);
}

function aggregate(v) {
  const cs = v.cases || [];
  if (!cs.length) return null;
  return {
    mb: v.mb,
    codes: [...new Set(cs.map((c) => c.codes).filter(Boolean))].join(', ') || '—',
    codeOk: cs.every((c) => c.codeOk),
    waveOk: cs.every((c) => c.waveOk),
    waveDiff: Math.max(...cs.map((c) => c.waveDiff || 0)),
    gen: mean(cs.map((c) => c.warmGenMs ?? c.genMs).filter((x) => x !== null)),
    dec: mean(cs.map((c) => c.warmDecMs ?? c.decMs).filter((x) => x !== null)),
    rtf: mean(cs.map((c) => c.rtf).filter((x) => x !== null)),
    firstAudio: mean(cs.map((c) => c.firstAudioMs).filter((x) => x !== null && x !== undefined)),
    usable: cs.every((c) => c.codeOk && c.waveOk),
  };
}

function bars(title, rows, unit, formatter = num, log = false) {
  const width = 720, rowH = 27, left = 190, right = 90;
  const height = rows.length * rowH + 40;
  const vals = rows.map((r) => r.value).filter((v) => v !== null && v !== undefined && !Number.isNaN(v));
  const toAxis = (v) => log ? Math.log10(Math.max(v ?? 1e-12, 1e-12)) : (v ?? 0);
  const min = Math.min(...vals.map(toAxis), log ? -12 : 0);
  const max = Math.max(...vals.map(toAxis), log ? -11 : 1e-9);
  const span = max - min || 1;
  const body = rows.map((r, i) => {
    const y = 30 + i * rowH;
    const w = r.value === null || r.value === undefined
      ? 0
      : Math.max(1, Math.round((width - left - right) * ((toAxis(r.value) - min) / span)));
    const color = r.usable === false ? '#c62828' : r.usable === true ? '#16794c' : '#1565c0';
    return `<text x="${left - 8}" y="${y + 12}" text-anchor="end" font-size="12" font-family="system-ui,sans-serif">${esc(r.label)}</text>` +
      `<rect x="${left}" y="${y + 1}" width="${w}" height="17" rx="2" fill="${color}" opacity="0.85"/>` +
      `<text x="${left + w + 7}" y="${y + 13}" font-size="12" font-family="system-ui,sans-serif">${esc(formatter(r.value))}</text>`;
  }).join('');
  return `<section><h2>${esc(title)} <span class="muted">(${esc(unit)})</span></h2>` +
    `<svg width="${width}" height="${height}" role="img" aria-label="${esc(title)}">${body}</svg></section>`;
}

const docs = files.map((f) => normalize(JSON.parse(readFileSync(f, 'utf8')), f));
const versions = docs.flatMap((d) => d.versions);
const seen = new Map();
for (const v of versions) {
  const n = (seen.get(v.id) || 0) + 1;
  seen.set(v.id, n);
  if (n > 1) v.id = `${v.id}#${n}`;
}
const agg = versions.map((v) => ({ v, a: aggregate(v) }));
const chartRows = (pick) => agg.filter((x) => x.a).map((x) => ({
  label: x.v.id, value: pick(x.a), usable: x.a.usable,
}));
const charts = [
  bars('Download size', chartRows((a) => a.mb), 'MB', (v) => num(v)),
  bars('Generate, warm', chartRows((a) => a.gen), 'ms', (v) => num(v)),
  bars('First audio', chartRows((a) => a.firstAudio), 'ms', (v) => num(v)),
  bars('Decode 8 frames, warm', chartRows((a) => a.dec), 'ms', (v) => num(v)),
  bars('Real-time factor (higher is faster)', chartRows((a) => a.rtf), '×', (v) => num(v, 2)),
  bars('Waveform max abs diff (log scale)', chartRows((a) => a.waveDiff), 'linear', (v) => v === null ? '—' : Number(v).toExponential(1), true),
].join('\n');

const tableRows = agg.map(({ v, a }) => {
  if (!a) return `<tr><td>${esc(v.id)}</td><td colspan="8" class="fail">${esc(v.error || 'no data')}</td></tr>`;
  const ok = a.usable;
  return `<tr><td>${esc(v.id)}</td><td class="num">${num(a.mb)}</td>` +
    `<td class="${a.codeOk ? 'ok' : 'fail'}">${esc(a.codes)}</td>` +
    `<td class="${a.waveOk ? 'ok' : 'fail'}">${esc(Number(a.waveDiff).toExponential(2))}</td>` +
    `<td class="num">${num(a.gen)}</td><td class="num">${num(a.firstAudio)}</td>` +
    `<td class="num">${num(a.dec)}</td><td class="num">${num(a.rtf, 2)}</td>` +
    `<td class="${ok ? 'ok' : 'fail'}">${ok ? 'usable' : 'lossy'}</td></tr>`;
}).join('');

const notes = versions.filter((v) => v.notes).map((v) => `<li><b>${esc(v.id)}</b>: ${esc(v.notes)}</li>`).join('');
const sources = docs.map((d) => `${esc(d.source)}${d.generated ? ` — ${esc(d.generated)}` : ''}${d.host?.backend ? ` — ${esc(d.host.backend)}` : ''}`).join('<br>');
const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Libra-TTS benchmark report</title>
<style>
body{font:14px/1.5 system-ui,sans-serif;color:#222;max-width:900px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.4rem}h2{font-size:1.05rem;margin-top:1.6rem}.muted{color:#666;font-weight:400}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{border:1px solid #ddd;padding:.35rem .45rem;text-align:left;white-space:nowrap}
th{background:#f7f7f7}.num{text-align:right;font-variant-numeric:tabular-nums}
.ok{color:#16794c;font-weight:600}.fail{color:#a4262c;font-weight:600}
section{overflow-x:auto}svg{max-width:100%}footer{margin-top:2rem;color:#666;font-size:12px}
</style></head><body>
<h1>Libra-TTS benchmark report</h1>
<p class="muted">Generated ${esc(new Date().toISOString())} from ${versions.length} versions / ${docs.length} source file(s).</p>
<table><thead><tr><th>version</th><th>MB</th><th>codes</th><th>wave diff</th><th>gen ms</th><th>first audio ms</th><th>dec ms</th><th>RTF</th><th>status</th></tr></thead>
<tbody>${tableRows}</tbody></table>
${charts}
${notes ? `<h2>Version notes</h2><ul>${notes}</ul>` : ''}
<footer>Sources: ${sources}<br>Red bars are lossy versions (code or waveform tolerance failed). Charts are inline SVG; this file works offline.</footer>
</body></html>
`;
writeFileSync(out, html);
console.log(`wrote ${out} (${versions.length} versions, ${bytes(html)} bytes)`);
function bytes(s) { return Buffer.byteLength(s); }
