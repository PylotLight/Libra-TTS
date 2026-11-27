import { FrontEnd, Tokenizer } from './frontend.js';
import { loadKanaFn } from './ja-g2p.js';
import { url } from './ort.js';

const REGRESSION = [
  '今日は良い天気ですね。駅で三本の電車を待ちました。',
  '価格は1,234円です。文書を三冊買いました。',
  '明日は大雪でしょう。',
  '彼は日本に行きました。',
  '三本の pencil と三冊の本。',
  '東京駅で新幹線を待っています。',
];

const statusEl = document.getElementById('status');
let pass = null;
let wasm = null;

function escapeHtml(s) {
  return String(s).replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]);
}

async function frontEnds() {
  if (pass && wasm) return;
  statusEl.textContent = 'Loading config, tokenizer and frontend data…';
  const cfg = await (await fetch(url('models/config.json'))).json();
  const tok = await Tokenizer.load();
  const [enLexicon, enAcronyms, zhRare] = await Promise.all([
    fetch(url('models/frontend/en_lexicon.tsv')).then((r) => r.text()),
    fetch(url('models/frontend/en_acronyms.txt')).then((r) => r.text()),
    fetch(url('models/frontend/zh_rare_tokens.json')).then((r) => r.json()),
  ]);
  const files = { enLexicon, enAcronyms, zhRare };
  pass = new FrontEnd(cfg, tok, files, null);
  statusEl.textContent = 'Loading Japanese dictionary (~28 MB on first load)…';
  const kanaFn = await loadKanaFn();
  wasm = new FrontEnd(cfg, tok, files, kanaFn);
  statusEl.innerHTML = '<span class="ok">ready</span>';
}

function table(text) {
  const rows = [
    ['input', text],
    ['pass-through (current fallback)', pass.utterances(text, 'ja').join('\n')],
    ['WASM OpenJTalk', wasm.utterances(text, 'ja').join('\n')],
  ];
  return `<table><tbody>${rows.map(([k, v]) =>
    `<tr><td>${k}</td><td>${escapeHtml(v)}</td></tr>`).join('')}</tbody></table>`;
}

async function run(text) {
  try {
    await frontEnds();
    document.getElementById('results').innerHTML = table(text);
  } catch (err) {
    statusEl.textContent = `Failed: ${err?.message || err}`;
  }
}

document.getElementById('check').addEventListener('click', () => run(document.getElementById('custom').value));

(async () => {
  await frontEnds();
  document.getElementById('regression').innerHTML = REGRESSION.map((s) =>
    `<h3>${escapeHtml(s)}</h3>${table(s)}`).join('');
})();
