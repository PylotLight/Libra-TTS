import { createSynth } from './synthesize.js';
import { parseOverrides } from './frontend.js';
import { loadKanaFn } from './ja-g2p.js';

const textEl = document.getElementById('text');
const langEl = document.getElementById('lang');
const voiceEl = document.getElementById('voice');
const epEl = document.getElementById('ep');
const weightsEl = document.getElementById('weights');
const latencyEl = document.getElementById('latency');
const gaplessEl = document.getElementById('gapless');
const kanaEl = document.getElementById('kana');
const preferJaEl = document.getElementById('preferja');
const overridesEl = document.getElementById('overrides');
const statusEl = document.getElementById('status');
const logEl = document.getElementById('log');
const saveEl = document.getElementById('save');

const weightsValue = new URLSearchParams(location.search).get('weights') || 'fp16';
if (![...weightsEl.options].some((o) => o.value === weightsValue)) {
  weightsEl.add(new Option(weightsValue, weightsValue, true, true));
}
weightsEl.value = weightsValue;
weightsEl.addEventListener('change', () => {
  const p = new URLSearchParams(location.search);
  p.set('weights', weightsEl.value);
  location.search = p.toString();
});

let engine = null;
let lastWav = null;
let playing = false;

function log(line) {
  logEl.textContent += `${line}\n`;
}

function wavBlob(chunks, sampleRate) {
  const total = chunks.reduce((a, c) => a + c.length, 0);
  const buf = new ArrayBuffer(44 + total * 2);
  const view = new DataView(buf);
  const str = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); view.setUint32(4, 36 + total * 2, true);
  str(8, 'WAVE'); str(12, 'fmt '); view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  str(36, 'data'); view.setUint32(40, total * 2, true);
  let off = 44;
  for (const c of chunks) {
    for (let i = 0; i < c.length; i++, off += 2) {
      const v = Math.max(-1, Math.min(1, c[i]));
      view.setInt16(off, v < 0 ? v * 0x8000 : v * 0x7fff, true);
    }
  }
  return new Blob([buf], { type: 'audio/wav' });
}

async function ensureEngine() {
  if (engine) return engine;
  statusEl.textContent = 'Loading tokenizer, frontend and graphs…';
  engine = await createSynth({ backend: epEl.value, onLog: log });
  voiceEl.innerHTML = engine.cfg.voices.map((v) =>
    `<option value="${v.name}"${v.name === engine.cfg.default_voice ? ' selected' : ''}>${v.name}</option>`).join('');
  await engine.warmup();
  return engine;
}

async function run() {
  if (playing) return;
  playing = true;
  saveEl.disabled = true;
  logEl.textContent = '';
  const started = performance.now();
  try {
    const eng = await ensureEngine();
    eng.setOverrides(parseOverrides(overridesEl.value));
    if (kanaEl.checked && (langEl.value === 'ja' || langEl.value === 'auto')) {
      statusEl.textContent = 'Loading Japanese dictionary (first load ~28 MB)…';
      eng.setKanaFn(await loadKanaFn());
    }
    const ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: eng.cfg.sample_rate });
    await ctx.resume();
    const sr = eng.cfg.sample_rate;
    // Buffer a short pre-roll before starting playback. Without it, generation takes
    // longer than the first chunk's audio duration, so later start() calls land in the
    // past and sources overlap — audible as choppy/janky playback.
    const gapless = gaplessEl.checked;
    const PRESETS = {
      smooth: { preRoll: 0.5, firstChunk: 2 },
      balanced: { preRoll: 0.25, firstChunk: 2 },
      fast: { preRoll: 0.1, firstChunk: 1 },
    };
    const preset = PRESETS[latencyEl.value] || PRESETS.smooth;
    const PRE_ROLL_SEC = preset.preRoll;
    let playAt = null;
    let bufferedSec = 0;
    let queued = [];
    const chunks = [];
    statusEl.textContent = 'Synthesizing…';
    for await (const pcm of eng.synthesize(textEl.value, {
      lang: langEl.value,
      voice: voiceEl.value || eng.cfg.default_voice,
      preferJa: preferJaEl.checked,
      firstChunk: preset.firstChunk,
      onFrame: (n) => { if (n === 1) log(`first frame generated at ${Math.round(performance.now() - started)} ms`); },
    })) {
      chunks.push(pcm);
      if (gapless) continue; // play one contiguous buffer after generation finishes
      queued.push(pcm);
      bufferedSec += pcm.length / sr;
      if (playAt === null && bufferedSec < PRE_ROLL_SEC) continue;
      if (playAt === null) {
        playAt = ctx.currentTime + 0.05;
        statusEl.innerHTML = `<span class="ok">first audio in ${Math.round(performance.now() - started)} ms</span> — playing…`;
      }
      while (queued.length) {
        const chunk = queued.shift();
        // Never schedule in the past: a past start() fires immediately and overlaps.
        playAt = Math.max(playAt, ctx.currentTime + 0.03);
        const buf = ctx.createBuffer(1, chunk.length, sr);
        buf.copyToChannel(chunk, 0);
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.connect(ctx.destination);
        src.start(playAt);
        playAt += chunk.length / sr;
      }
    }
    if (gapless) {
      // One contiguous buffer: guaranteed no boundary artefacts, at the cost of
      // waiting for all frames before the first sound.
      const total = chunks.reduce((a, c) => a + c.length, 0);
      const all = new Float32Array(total);
      let p = 0;
      for (const chunk of chunks) { all.set(chunk, p); p += chunk.length; }
      const buf = ctx.createBuffer(1, all.length, sr);
      buf.copyToChannel(all, 0);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      src.start(ctx.currentTime + 0.05);
      statusEl.innerHTML = `<span class="ok">first audio in ${Math.round(performance.now() - started)} ms</span> — playing (gapless)…`;
    } else if (queued.length) {
      // Any tail that never reached the pre-roll threshold still needs playing.
      playAt = Math.max(playAt ?? ctx.currentTime + 0.03, ctx.currentTime + 0.03);
      for (const chunk of queued) {
        const buf = ctx.createBuffer(1, chunk.length, sr);
        buf.copyToChannel(chunk, 0);
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.connect(ctx.destination);
        src.start(playAt);
        playAt += chunk.length / sr;
      }
    }
    const seconds = chunks.reduce((a, c) => a + c.length, 0) / eng.cfg.sample_rate;
    log(`total ${Math.round(performance.now() - started)} ms for ${seconds.toFixed(2)} s audio`);
    log(`RTF ≈ ${(seconds * 1000 / (performance.now() - started)).toFixed(2)}×`);
    lastWav = wavBlob(chunks, eng.cfg.sample_rate);
    saveEl.disabled = false;
    statusEl.textContent = 'Done.';
  } catch (err) {
    statusEl.textContent = `Failed: ${err?.message || err}`;
    log(`ERROR: ${err?.stack || err}`);
  } finally {
    playing = false;
  }
}

document.getElementById('run').addEventListener('click', run);
saveEl.addEventListener('click', () => {
  if (!lastWav) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(lastWav);
  a.download = 'libra.wav';
  a.click();
  URL.revokeObjectURL(a.href);
});
ensureEngine().catch((e) => { statusEl.textContent = `Init failed: ${e?.message || e}`; });
