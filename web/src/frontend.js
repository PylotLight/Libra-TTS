// Front half of Libra-TTS: tokenizer + prompt + text frontend.
// Direct ports of upstream prompt.py / frontend.py (Apache 2.0). No Python at runtime.
// Japanese kana conversion is injected (G3); the default is upstream's pass-through fallback.

import { Tokenizer as HFTokenizer } from '@huggingface/tokenizers';
import { url } from './ort.js';

const TAG = /<[^<>]{1,40}>/g;

export class Tokenizer {
  constructor(json, config = {}) {
    this.tok = new HFTokenizer(json, config);
  }

  static async load() {
    const json = await (await fetch(url('models/tokenizer.json'))).json();
    return new Tokenizer(json);
  }

  encode(text) {
    return this.tok.encode(
      `<|im_start|>assistant\n${text}<|im_end|>\n<|im_start|>assistant\n`,
      { add_special_tokens: false },
    ).ids;
  }

  encodeStyle(instruction) {
    return this.tok.encode(`<|im_start|>user\n${instruction}<|im_end|>\n`, { add_special_tokens: false }).ids;
  }

  tokenText(id) {
    return this.tok.decode([id]);
  }

  pieceIds(s) {
    return this.tok.encode(s, { add_special_tokens: false }).ids;
  }
}

// prompt.py — exact two-channel layout.
export function buildPrompt(cfg, ids, voice, lang, styleIds = null) {
  const T = cfg.tokens;
  const C = cfg.codec_ids;
  const a = [...ids];
  if (a[0] !== T.im_start || a[a.length - 5] !== T.im_end) {
    throw new Error('unexpected tokenizer template');
  }
  const role = [...(styleIds || []), ...a.slice(0, 3)];
  const text = a.slice(3, -5);
  const codecCtrl = [
    C.think, C.think_bos, cfg.languages[lang].id, C.think_eos,
    cfg.voices.find((v) => v.name === voice).id, C.pad,
  ];
  const textCtrl = Array(codecCtrl.length - 1).fill(T.tts_pad).concat(T.tts_bos);
  const textIds = [...role, ...textCtrl, ...text, T.tts_eos, T.tts_pad];
  const codecIds = [
    ...Array(role.length).fill(0), ...codecCtrl,
    ...Array(text.length + 1).fill(C.pad), C.bos,
  ];
  const codecMask = [
    ...Array(role.length).fill(0),
    ...Array(codecIds.length - role.length).fill(1),
  ];
  return {
    text_ids: textIds,
    text_mask: Array(textIds.length).fill(1),
    codec_ids: codecIds,
    codec_mask: codecMask,
  };
}

// ------------------------------------------------------------------ English
const ARPA_IPA = {
  AA: 'ɑ', AE: 'æ', AH: 'ʌ', AO: 'ɔ', AW: 'aʊ', AY: 'aɪ', EH: 'ɛ', ER: 'ɜɹ', EY: 'eɪ',
  IH: 'ɪ', IY: 'i', OW: 'oʊ', OY: 'ɔɪ', UH: 'ʊ', UW: 'u',
  B: 'b', CH: 'tʃ', D: 'd', DH: 'ð', F: 'f', G: 'g', HH: 'h', JH: 'dʒ', K: 'k', L: 'l',
  M: 'm', N: 'n', NG: 'ŋ', P: 'p', R: 'ɹ', S: 's', SH: 'ʃ', T: 't', TH: 'θ', V: 'v',
  W: 'w', Y: 'j', Z: 'z', ZH: 'ʒ',
};
const UNSTRESSED = { AH: 'ə', ER: 'əɹ' };
const STRESS = { 1: 'ˈ', 2: 'ˌ', 0: '' };
const VOWELS = new Set(['AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW']);
const LETTER_ARPA = {
  A: 'EY', B: 'B IY', C: 'S IY', D: 'D IY', E: 'IY', F: 'EH F', G: 'JH IY', H: 'EY CH',
  I: 'AY', J: 'JH EY', K: 'K EY', L: 'EH L', M: 'EH M', N: 'EN', O: 'OW', P: 'P IY',
  Q: 'K Y UW', R: 'AA R', S: 'EH S', T: 'T IY', U: 'Y UW', V: 'V IY', W: 'D AH B AH L Y UW',
  X: 'EH K S', Y: 'W AY', Z: 'Z IY',
};
const LEX_WORD = /[^\W\d_]+(?:['’][^\W\d_]+)*/g;
const LEX_GAP = /^[ \-‐]$/;
const ACRONYM = /^([A-Z]{2,6})((?:['’]?s)?)$/;

function outsideTags(text, fn) {
  const out = [];
  let p = 0;
  for (const m of text.matchAll(TAG)) {
    out.push(fn(text.slice(p, m.index)), m[0]);
    p = m.index + m[0].length;
  }
  out.push(fn(text.slice(p)));
  return out.join('');
}

function arpaToIpa(pron) {
  return pron.split(' ').map((ph) => {
    const base = ph.replace(/[012]$/, '');
    const st = ph.slice(base.length);
    return (STRESS[st] || '') + (st === '0' && UNSTRESSED[base] !== undefined ? UNSTRESSED[base] : ARPA_IPA[base] || base);
  }).join('');
}

function spellArpa(letters, suffix = '') {
  const out = [];
  for (let i = 0; i < letters.length; i++) {
    const ph = LETTER_ARPA[letters[i]].split(' ');
    const v = ph.findIndex((x) => VOWELS.has(x));
    for (let j = 0; j < ph.length; j++) {
      out.push(VOWELS.has(ph[j])
        ? ph[j] + (i === letters.length - 1 && j === v ? '1' : j === v ? '2' : '0')
        : ph[j]);
    }
  }
  if (suffix) out.push('Z');
  return out.join(' ');
}

function fold(w) {
  return w.replace(/’/g, "'").normalize('NFKD').replace(/[\u0300-\u036f]/g, '')
    .replace(/[^\x00-\x7f]/g, '').toLowerCase();
}

class EnglishLexicon {
  constructor(lexicon, acronyms) {
    const acronymSet = new Set(acronyms.split('\n').map((l) => l.trim()).filter((l) => l && !l.startsWith('#')));
    acronymSet.delete('TTS');
    this.acronyms = acronymSet;
    this.entries = new Map();
    let longest = 0;
    for (const line of lexicon.split('\n')) {
      if (!line.trim() || line.startsWith('#')) continue;
      const [name, arpa, mode] = line.split('\t');
      const words = [...name.matchAll(LEX_WORD)].map((m) => m[0]);
      const key = (mode === 'exact' ? ['exact', ...words] : words.map(fold)).join('\u0000');
      this.entries.set(key, arpa.split('|').map((p) => p.split(' ')));
      longest = Math.max(longest, words.length);
    }
    this.longest = longest;
  }

  apply(text) {
    return outsideTags(text, (t) => this._apply(t));
  }

  _apply(text) {
    text = text.replace(/\blibra(\s+)tts\b/gi, 'Libra$1TTS').replace(/\btts\b/gi, 'TTS');
    const toks = [...text.matchAll(LEX_WORD)];
    const out = [];
    let pos = 0;
    let i = 0;
    while (i < toks.length) {
      let chosen = null;
      for (let n = Math.min(this.longest, toks.length - i); n > 0; n--) {
        const seq = toks.slice(i, i + n);
        const gaps = seq.slice(1).every((t, j) => LEX_GAP.test(text.slice(seq[j].index + seq[j][0].length, t.index)));
        if (!gaps) continue;
        const key = seq.map((t) => t[0]).join('\u0000');
        const ipa = this.entries.get(key) || this.entries.get(['exact', ...seq.map((t) => t[0])].join('\u0000'));
        if (ipa) { chosen = { seq, ipa }; break; }
        if (n === 1) {
          const m = ACRONYM.exec(seq[0][0]);
          if (m && this.acronyms.has(m[1])) {
            const letters = [...text].filter((c) => /[A-Za-z]/.test(c));
            if (!letters.length || letters.filter((c) => c === c.toUpperCase()).length / letters.length <= 0.5) {
              chosen = { seq, ipa: [arpaToIpa(spellArpa(m[1], m[2])).split(' ')] };
              break;
            }
          }
        }
      }
      if (!chosen) { i++; continue; }
      out.push(text.slice(pos, chosen.seq[0].index));
      if (chosen.seq.length === 1) {
        out.push(chosen.ipa.map((p) => `/${arpaToIpa(p.join(' '))}/`).join(' '));
      } else {
        chosen.seq.forEach((t, j) => {
          if (j) out.push(text.slice(chosen.seq[j - 1].index + chosen.seq[j - 1][0].length, t.index));
          out.push(`/${arpaToIpa(chosen.ipa[j].join(' '))}/`);
        });
      }
      pos = chosen.seq[chosen.seq.length - 1].index + chosen.seq[chosen.seq.length - 1][0].length;
      i += chosen.seq.length;
    }
    return out.join('') + text.slice(pos);
  }
}

// ------------------------------------------------------------------ Japanese
const NUM = /^[０-９．]+$/;
const HALF = Object.fromEntries([
  ...Array.from({ length: 10 }, (_, i) => [String.fromCharCode(0xff10 + i), String.fromCharCode(0x30 + i)]),
  ...Array.from({ length: 26 }, (_, i) => [String.fromCharCode(0xff21 + i), String.fromCharCode(0x41 + i)]),
  ...Array.from({ length: 26 }, (_, i) => [String.fromCharCode(0xff41 + i), String.fromCharCode(0x61 + i)]),
]);
const HAN = /[㐀-鿿豈-﫿々]/;
const JA_RUN = /[぀-ヿㇰ-ㇿ㐀-鿿豈-﫿々〆〇ー0-9０-９.．,，、。・「」『』（）！？〜…%％]+/g;

function hira(s) {
  return [...s].map((c) => (c >= 'ァ' && c <= 'ヶ' ? String.fromCharCode(c.charCodeAt(0) - 0x60) : c)).join('');
}

function reading(read, pron) {
  pron = pron.replace(/’/g, '');
  if (read.length === pron.length && [...read].every((r, i) => r === pron[i] || pron[i] === 'ー')) return read;
  return pron;
}

function kanaRun(run, kanaFn) {
  const nf = (x) => x.normalize('NFKC');
  const nodes = kanaFn(run);
  let p = 0;
  const out = [];
  for (const n of nodes) {
    const s = n.string;
    const orig = p >= 0 && nf(run.slice(p, p + s.length)) === nf(s) ? run.slice(p, p + s.length) : null;
    p = orig !== null ? p + s.length : -1;
    if ((HAN.test(s) || NUM.test(s)) && n.read && n.read !== '*' && n.read !== '、') {
      out.push(hira(reading(n.read, n.pron || n.read)));
    } else {
      out.push(orig !== null ? orig : [...s].map((c) => HALF[c] ?? c).join(''));
    }
  }
  return out.join('');
}

function toKana(text, kanaFn) {
  if (!kanaFn) return text; // upstream fallback when pyopenjtalk is absent
  return outsideTags(text, (t) => t.replace(JA_RUN, (run) => {
    if (!HAN.test(run) && !/[0-9０-９]/.test(run)) return run;
    let out = '';
    let i = 0;
    while (i < run.length) {
      let k = Math.min(300, run.length - i);
      if (k < run.length - i) {
        const cut = Math.max(...[...'。！？、'].map((c) => run.indexOf(c, i + k - 1) >= 0 ? run.indexOf(c, i + k - 1) : -1));
        k = cut + 1 || k;
      }
      out += kanaRun(run.slice(i, i + k), kanaFn);
      i += k;
    }
    return out;
  }));
}

// ------------------------------------------------------------------ Chinese
class ChineseSplit {
  constructor(json, tok) {
    this.rare = new Set(json.ids);
    this.tok = tok;
    this.pieces = new Map();
  }

  apply(ids) {
    const a = [...ids];
    const out = [];
    for (const t of a.slice(3, -5)) {
      if (this.rare.has(t)) {
        if (!this.pieces.has(t)) {
          const s = this.tok.tokenText(t);
          const isHan = s.length > 1 && [...s].every((c) => c >= '一' && c <= '鿿');
          this.pieces.set(t, isHan ? [...s].flatMap((c) => this.tok.pieceIds(c)) : null);
        }
        const p = this.pieces.get(t);
        if (p) { out.push(...p); continue; }
      }
      out.push(t);
    }
    return [...a.slice(0, 3), ...out, ...a.slice(-5)];
  }
}

// ------------------------------------------------------------------ splitting
const SCRIPTS = [
  ['ja', /[぀-ヿ]/], ['ko', /[가-힯ᄀ-ᇿ]/], ['zh', HAN], ['hi', /[ऀ-ॣ०-ॿ]/],
  ['pa', /[਀-੿]/], ['bn', /[ঀ-৿]/], ['ur', /[ٹڈڑںےۓہھ]/], ['ar', /[؀-ۿ]/], ['ru', /[Ѐ-ӿ]/],
];
const ABBREV = new Set(['mr', 'mrs', 'ms', 'dr', 'st', 'prof', 'sr', 'jr', 'vs', 'etc', 'e.g', 'i.e', 'no', 'fig', 'vol', 'mt', 'approx']);
const SENT = /.+?(?:[.!?…]+["'”’)\]]*(?=\s|$)|[。！？؟।॥]+[」』”’)）]*|$)/gs;
const LATIN = /[A-Za-zÀ-ɏ]/;

function sentences(text) {
  const out = [];
  for (const m of text.trim().matchAll(SENT)) {
    let s = m[0].trim();
    if (!s) continue;
    if (out.length && /\.+$/.test(out[out.length - 1])) {
      const w = out[out.length - 1].split(/\s+/).pop().slice(0, -1);
      if ((w.length === 1 && w === w.toUpperCase()) || ABBREV.has(w.toLowerCase()) ||
          (w.includes('.') && w.split('.').every((x) => x.length === 1))) {
        out[out.length - 1] += ` ${s}`;
        continue;
      }
    }
    out.push(s);
  }
  return out;
}

function detectLanguage(text) {
  for (const [lang, rx] of SCRIPTS) if (rx.test(text)) return lang;
  return 'en';
}

function sentenceLanguage(s, ja, ur) {
  const sc = Object.fromEntries(SCRIPTS);
  const n = {};
  for (const l of ['ko', 'hi', 'pa', 'bn', 'ar', 'ru']) n[l] = (s.match(new RegExp(sc[l].source, 'g')) || []).length;
  const kana = (s.match(/[぀-ヿ]/g) || []).length;
  const lang = kana || ja ? 'ja' : 'zh';
  n[lang] = kana + (s.match(new RegExp(HAN.source, 'g')) || []).length;
  n.en = (s.match(new RegExp(LATIN.source, 'g')) || []).length;
  const best = Object.keys(n).reduce((a, b) => n[b] > n[a] ? b : a);
  if (!n[best]) return null;
  return best === 'ar' && ur ? 'ur' : best;
}

export function languageRuns(text, preferJa = false) {
  const sc = Object.fromEntries(SCRIPTS);
  // Upstream treats Han without any kana as Chinese. For a Japanese-first app that
  // misreads bare kanji like "三本", so allow forcing ja in auto mode.
  const ja = /[぀-ヿ]/.test(text) || preferJa;
  const ur = /[ٹڈڑںےۓہھ]/.test(text);
  const runs = [];
  let lead = [];
  for (const line of text.split('\n')) {
    for (const s of sentences(line)) {
      const lang = sentenceLanguage(s, ja, ur);
      if (lang === null && !runs.length) lead.push(s);
      else if (runs.length && (lang === null || lang === runs[runs.length - 1][0])) runs[runs.length - 1][1].push(s);
      else { runs.push([lang, [...lead, s]]); lead = []; }
    }
  }
  if (runs.length <= 1) {
    return runs.length ? [[runs[0][0], text]] : (text.trim() ? [[detectLanguage(text), text]] : []);
  }
  return runs.map(([lang, parts]) => [lang, parts.join(lang === 'ja' || lang === 'zh' ? '' : ' ')]);
}

function pieces(s, budget) {
  if (s.length <= budget) return [s];
  const parts = s.split(/(?<=[,;:，、；：])\s*/).filter(Boolean);
  if (parts.length === 1) {
    const words = s.includes(' ') ? s.split(' ') : [...s];
    const joiner = s.includes(' ') ? ' ' : '';
    const out = [];
    let cur = '';
    for (const w of words) {
      if (cur && cur.length + w.length + 1 > budget) { out.push(cur); cur = w; }
      else cur = cur ? cur + joiner + w : w;
    }
    return [...out, ...(cur ? [cur] : [])];
  }
  return parts.flatMap((p) => pieces(p, budget));
}

function splitUtterances(text, cps) {
  const budget = Math.max(20, Math.floor(cps * 20));
  const units = sentences(text).flatMap((s) => pieces(s, budget));
  const out = [];
  let cur = '';
  for (const u of units) {
    const sep = /^[぀-ヿ㐀-鿿]/.test(u) ? '' : ' ';
    if (cur && cur.length + sep.length + u.length > budget) { out.push(cur); cur = u; }
    else cur = cur ? cur + sep + u : u;
  }
  return [...out, ...(cur ? [cur] : [])];
}

// Lines like `三本=さんぼん`. Longest key first so overlapping entries behave predictably.
export function parseOverrides(text) {
  const out = {};
  for (const line of String(text || '').split('\n')) {
    const m = line.trim().match(/^(\S+)\s*[=:]\s*(\S+)$/);
    if (m) out[m[1]] = m[2];
  }
  return out;
}

function applyOverrides(text, overrides) {
  let out = text;
  for (const key of Object.keys(overrides).sort((a, b) => b.length - a.length)) {
    out = out.split(key).join(overrides[key]);
  }
  return out;
}

export class FrontEnd {
  constructor(cfg, tok, files, kanaFn = null, overrides = {}) {
    this.cfg = cfg;
    this.tok = tok;
    this.en = new EnglishLexicon(files.enLexicon, files.enAcronyms);
    this.zh = new ChineseSplit(files.zhRare, tok);
    this.kanaFn = kanaFn;
    this.overrides = overrides;
  }

  utterances(text, lang) {
    const cps = this.cfg.languages[lang].chars_per_second;
    const known = new Set(this.cfg.tags || []);
    const unknown = [...text.matchAll(TAG)].map((m) => m[0]).filter((t) => !known.has(t));
    if (unknown.length) console.warn('tags the model was not trained on:', unknown.join(' '));
    text = text.replace(/(<[^<>]{1,40}>)(?=\S)/g, '$1 ');
    const prepared = lang === 'ja' || lang === 'zh' ? text.trim() : text.replace(/\s+/g, ' ').trim();
    let out = splitUtterances(prepared, cps).map((u) =>
      lang === 'en' ? this.en.apply(u) : lang === 'ja' ? toKana(u, this.kanaFn) : u);
    if (Object.keys(this.overrides || {}).length) {
      out = out.map((u) => applyOverrides(u, this.overrides));
    }
    return out;
  }

  encode(utterance, lang) {
    const ids = this.tok.encode(utterance);
    return lang === 'zh' ? this.zh.apply(ids) : ids;
  }
}
