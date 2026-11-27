import { ort, url, sessionOptions } from './ort.js';

const GRAPHS = ['talker', 'predictor', 'decoder'];
// Probe one EP per page load with ?ep=wasm or ?ep=webgpu. This avoids piling a 1.1 GB
// WebGPU session on top of WASM sessions in the same page (std::bad_alloc).
const EP_FILTER = new URLSearchParams(location.search).get('ep');
const EPS = EP_FILTER ? [EP_FILTER] : ['wasm', 'webgpu']; // wasm first: failed initWasm() poisons later sessions

const statusEl = document.getElementById('status');
const resultsEl = document.getElementById('results');
document.getElementById('run').addEventListener('click', runAll);

// Realistic first-call shapes: prompt length 8, one generated frame, empty KV cache.
// Decoder state shapes come from the graph metadata.
const EXPLICIT = {
  talker: {
    text_ids: [1, 8], text_mask: [1, 8], codec_ids: [1, 8], codec_mask: [1, 8],
    codes: [1, 1, 16], past_k: [14, 1, 8, 0, 128], past_v: [14, 1, 8, 0, 128],
  },
  predictor: {
    h: [1, 2048], code: [1], past_k: [5, 1, 8, 0, 128], past_v: [5, 1, 8, 0, 128],
  },
  decoder: {
    codes: [1, 8, 16], start: [1],
  },
};

// ORT-web 1.31 exposes inputMetadata as an array of
//   { name, isTensor, type, shape }   (non-tensor inputs: { name, isTensor: false }).
// Older versions use an object keyed by name with { dataType, dims }. Accept both.
function inputMetas(session) {
  const raw = session.inputMetadata;
  const entries = Array.isArray(raw)
    ? raw.filter((m) => m && m.isTensor !== false).map((m) => [m.name, m])
    : Object.entries(raw || {});
  return entries.map(([name, m]) => ({
    name,
    dataType: m.type || m.dataType || 'float32',
    dims: m.shape || m.dims || [],
  }));
}

function dimsFor(graph, name, metaDims) {
  const explicit = EXPLICIT[graph]?.[name];
  if (explicit) return explicit;
  if (!metaDims.length) return [1]; // scalar/unknown fallback
  return metaDims.map((d) => (typeof d === 'string' || d === 0 ? 1 : Number(d) || 1));
}

function makeTensor(graph, meta) {
  const dims = dimsFor(graph, meta.name, meta.dims);
  const n = dims.reduce((a, b) => a * b, 1);
  let data;
  switch (meta.dataType) {
    case 'int64': {
      data = new BigInt64Array(n);
      if (meta.name === 'start') data[0] = 0n;
      if (meta.name === 'codes' && graph === 'decoder') {
        for (let i = 0; i < n; i++) data[i] = BigInt(i % 16);
      }
      if (meta.name === 'text_ids' || meta.name === 'codec_ids') {
        for (let i = 0; i < n; i++) data[i] = BigInt(i % 100);
      }
      break;
    }
    case 'float32':
      data = new Float32Array(n);
      if (meta.name === 'text_mask' || meta.name === 'codec_mask') data.fill(1);
      break;
    case 'int32':
      data = new Int32Array(n);
      for (let i = 0; i < n; i++) data[i] = i % 100;
      break;
    case 'bool':
      data = new Uint8Array(n);
      data.fill(1);
      break;
    case 'float16':
      data = new Uint16Array(n);
      break;
    default:
      data = new Float32Array(n);
  }
  const type = ['int64', 'int32', 'float32', 'float16', 'bool'].includes(meta.dataType)
    ? meta.dataType : 'float32';
  return new ort.Tensor(type, data, dims);
}

function outputStats(outputs) {
  return Object.entries(outputs).map(([name, tensor]) => {
    const values = tensor.data;
    let finite = true;
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < values.length; i++) {
      const v = Number(values[i]);
      if (!Number.isFinite(v)) { finite = false; break; }
      if (v < min) min = v;
      if (v > max) max = v;
    }
    return {
      name,
      dims: (tensor.dims || []).join('x'),
      finite,
      min: finite ? Number(min.toFixed(4)) : null,
      max: finite ? Number(max.toFixed(4)) : null,
    };
  });
}

async function gpuInfo() {
  if (!navigator.gpu) return 'navigator.gpu unavailable';
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return 'no WebGPU adapter';
    const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
    const label = [info.vendor, info.architecture, info.description].filter(Boolean).join(' / ') || 'adapter (no info)';
    const mb = (n) => n ? `${(n / 2 ** 20).toFixed(0)} MB` : 'n/a';
    const limits = adapter.limits;
    return `${label} — maxBufferSize=${mb(limits?.maxBufferSize)}, maxStorageBufferBindingSize=${mb(limits?.maxStorageBufferBindingSize)}`;
  } catch (err) {
    return `adapter query failed: ${err?.message || err}`;
  }
}

async function preflight() {
  const rows = [];
  for (const graph of GRAPHS) {
    const target = url(`models/onnx/${graph}.onnx`);
    try {
      const res = await fetch(target, { method: 'HEAD' });
      const len = res.headers.get('content-length');
      rows.push({
        graph,
        ok: res.ok,
        detail: res.ok ? (len ? `${(Number(len) / 1e6).toFixed(0)} MB` : 'ok (dev server did not report size)') : `HTTP ${res.status}`,
        url: target,
      });
    } catch (err) {
      rows.push({ graph, ok: false, detail: `fetch error: ${err?.message || err}`, url: target });
    }
  }
  return rows;
}

function errText(err) {
  return String(err?.message || err).slice(0, 600);
}

async function wasmAssets() {
  const names = ['ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm'];
  const rows = [];
  for (const name of names) {
    const target = url(`ortwasm/${name}`);
    try {
      const res = await fetch(target, { method: 'HEAD' });
      rows.push({ name, ok: res.ok, detail: res.ok ? 'served' : `HTTP ${res.status}` });
    } catch (err) {
      rows.push({ name, ok: false, detail: `fetch error: ${errText(err)}` });
    }
  }
  return rows;
}

async function probeEp(ep) {
  const rows = [];
  for (const graph of GRAPHS) {
    const row = { graph, sessionOk: false, initMs: 0, runOk: false, runMs: 0, error: '', inputs: [], outputs: [] };
    try {
      const started = performance.now();
      const session = await ort.InferenceSession.create(url(`models/onnx/${graph}.onnx`), sessionOptions(ep));
      row.sessionOk = true;
      row.initMs = performance.now() - started;
      const metas = inputMetas(session);
      row.inputs = metas.map((m) => `${m.name}:${m.dataType}[${m.dims.join(',')}]`);

      try {
        const feeds = {};
        for (const meta of metas) {
          feeds[meta.name] = makeTensor(graph, meta);
        }
        const runStarted = performance.now();
        const outputs = await session.run(feeds);
        row.runOk = true;
        row.runMs = performance.now() - runStarted;
        row.outputs = outputStats(outputs);
      } catch (err) {
        row.error = `RUN: ${errText(err)}`;
      }
      session.release?.();
    } catch (err) {
      row.error = `SESSION: ${errText(err)}`;
    }
    rows.push(row);
  }
  return rows;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function render(gpu, files, wasm, allRows) {
  const html = [`<p><strong>WebGPU adapter:</strong> ${escapeHtml(gpu)}</p>`];
  html.push('<h2>Model files (HEAD request)</h2><table><thead><tr><th>file</th><th>status</th><th>detail</th></tr></thead><tbody>');
  for (const f of files) {
    html.push(`<tr><td>${escapeHtml(f.graph)}</td><td>${f.ok ? '<span class="ok">ok</span>' : '<span class="fail">FAIL</span>'}</td><td>${escapeHtml(f.detail)}</td></tr>`);
  }
  html.push('</tbody></table>');
  html.push('<h2>WASM assets (HEAD request)</h2><table><thead><tr><th>file</th><th>status</th><th>detail</th></tr></thead><tbody>');
  for (const w of wasm) {
    html.push(`<tr><td>${escapeHtml(w.name)}</td><td>${w.ok ? '<span class="ok">ok</span>' : '<span class="fail">FAIL</span>'}</td><td>${escapeHtml(w.detail)}</td></tr>`);
  }
  html.push('</tbody></table>');

  for (const [ep, rows] of Object.entries(allRows)) {
    html.push(`<h2>${escapeHtml(ep)}</h2><table><thead><tr>
      <th>graph</th><th>session</th><th>run</th><th>init ms</th><th>run ms</th><th>inputs / outputs / errors</th>
      </tr></thead><tbody>`);
    for (const r of rows) {
      html.push(`<tr>
        <td>${escapeHtml(r.graph)}</td>
        <td>${r.sessionOk ? '<span class="ok">ok</span>' : '<span class="fail">FAIL</span>'}</td>
        <td>${r.runOk ? '<span class="ok">ok</span>' : (r.sessionOk ? '<span class="fail">FAIL</span>' : '—')}</td>
        <td>${r.initMs.toFixed(0)}</td><td>${r.runOk ? r.runMs.toFixed(0) : '—'}</td>
        <td><code>${escapeHtml(r.inputs.join('<br>'))}</code><br>
            ${r.outputs.map((o) => `${escapeHtml(o.name)} [${escapeHtml(o.dims)}] finite=${o.finite}`).join('<br>')}
            ${r.error ? `<br><span class="fail">${escapeHtml(r.error)}</span>` : ''}
        </td></tr>`);
    }
    html.push('</tbody></table>');
  }
  html.push('<p class="muted">Pass criteria: all files ok; all sessions created; all runs ok on at least one EP. Watch the console for silent CPU-fallback warnings.</p>');
  resultsEl.innerHTML = html.join('');
}

async function runAll() {
  statusEl.textContent = 'Probing…';
  resultsEl.innerHTML = '';
  try {
    const gpu = await gpuInfo();
    const files = await preflight();
    const wasm = await wasmAssets();
    const allRows = {};
    for (const ep of EPS) allRows[ep] = await probeEp(ep);
    render(gpu, files, wasm, allRows);
    statusEl.textContent = 'Done — paste the whole table (and any console warnings) back to me.';
  } catch (err) {
    statusEl.textContent = `Probe failed: ${errText(err)}`;
  }
}
