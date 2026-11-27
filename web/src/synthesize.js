// End-to-end front half: text -> utterances -> prompts -> codes -> PCM chunks.
// Uses the hybrid backend by default. No Python, no server-side anything.

import { Tokenizer, FrontEnd, buildPrompt, languageRuns } from './frontend.js';
import { createSession, sessionsFor, loadConfig, generateFrames, createDecoderStream } from './engine.js';
import { url } from './ort.js';

function styleText(cfg, style, pace = null) {
  if (style === null || style === undefined) {
    if (pace !== null) throw new Error('pace needs a style');
    return null;
  }
  let s = String(style).trim().toLowerCase();
  if (cfg.styles?.[s]) s = cfg.styles[s][0];
  else if (!Object.values(cfg.styles || {}).some((ph) => ph.includes(s))) throw new Error(`unknown style ${style}`);
  if (pace !== null) {
    if (!cfg.paces?.[pace]) throw new Error(`unknown pace ${pace}`);
    s += `, ${cfg.paces[pace]}`;
  }
  return s;
}

function seedFor(text, base = 0) {
  let h = 2166136261 ^ base;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) & 0x7fffffff;
}

async function textFile(path) {
  const res = await fetch(url(`models/frontend/${path}`));
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.text();
}

export async function createSynth({ backend = 'hybrid', kanaFn = null, overrides = {}, onLog = () => {}, sessions: injected = null } = {}) {
  const cfg = await loadConfig();
  const eps = sessionsFor(backend);
  const talker = injected?.talker ?? await createSession('talker', eps.loop, onLog);
  const predictor = injected?.predictor ?? await createSession('predictor', eps.loop, onLog);
  const decoder = injected?.decoder ?? await createSession('decoder', eps.decoder, onLog);

  const tok = await Tokenizer.load();
  const [enLexicon, enAcronyms, zhRare] = await Promise.all([
    textFile('en_lexicon.tsv'), textFile('en_acronyms.txt'),
    fetch(url('models/frontend/zh_rare_tokens.json')).then((r) => r.json()),
  ]);
  const front = new FrontEnd(cfg, tok, { enLexicon, enAcronyms, zhRare }, kanaFn, overrides);
  const decodeStream = createDecoderStream(decoder);

  async function* synthesize(text, {
    lang = null, voice = cfg.default_voice, style = null, pace = null,
    maxFrames = cfg.max_frames, seed = null, preferJa = false,
    firstChunk = 2, chunk = 8, onFrame = () => {},
  } = {}) {
    const lng = lang || 'auto';
    const runs = lng === 'auto' ? languageRuns(text, preferJa) : [[lng, text]];
    const styleIds = styleText(cfg, style, pace) ? tok.encodeStyle(styleText(cfg, style, pace)) : null;
    let uIndex = 0;
    for (const [lg, part] of runs) {
      for (const utterance of front.utterances(part, lg)) {
        const ids = front.encode(utterance, lg);
        const prompt = buildPrompt(cfg, ids, voice, lg, styleIds);
        const cps = cfg.languages[lg].chars_per_second;
        const cap = Math.min(cfg.max_frames, Math.floor(utterance.length / cps * cfg.frame_rate * 2.5) + 75);
        const framesToUse = Math.min(cap, maxFrames);
        const s = seed === null ? seedFor(utterance, uIndex) : (seed * 1000003 + 7919 * uIndex) & 0x7fffffff;
        uIndex++;
        onLog(`utterance ${uIndex} (${lg}): ${framesToUse} frames, seed ${s}`);

        let pending = [];
        let frameNo = 0;
        for await (const frame of generateFrames({ talker, predictor }, cfg, prompt, s, framesToUse)) {
          pending.push(frame);
          frameNo++;
          onFrame(frameNo, framesToUse);
          // Small first chunk for fast audio, then larger chunks for efficiency.
          const first = pending.length === firstChunk;
          const later = pending.length > firstChunk && (pending.length - firstChunk) % chunk === 0;
          if (first || later) {
            yield await decodeStream.push(pending);
            pending = [];
          }
        }
        if (pending.length) yield await decodeStream.push(pending);
      }
    }
  }

  return {
    cfg,
    synthesize,
    setKanaFn(fn) { front.kanaFn = fn; },
    setOverrides(map) { front.overrides = map; },
    async warmup() {
      const t = performance.now();
      for await (const _ of synthesize('a', { lang: 'en', maxFrames: 1 })) break;
      onLog(`warm-up ${Math.round(performance.now() - t)} ms`);
    },
    release() {
      if (injected) return; // caller owns injected sessions
      talker.release?.();
      predictor.release?.();
      decoder.release?.();
    },
  };
}
