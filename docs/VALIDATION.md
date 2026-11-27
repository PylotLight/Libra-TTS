# PoC validation gates (do these in order)

Each gate has a go/no-go. Don't build the full engine before G1–G3 pass.

## G0 — License decision (5 min, no code)

- [ ] Confirm Libra's Apache 2.0 is acceptable (it is; code + weights).
- [ ] Decide whether Supertonic 3's OpenRAIL-M is acceptable for your app. If not, Libra is the only base.
- Keep Supertonic as the benchmark either way.

## G1 — ORT-web session + WebGPU op coverage (half a day, Mac)

Run `web` (`/`). **Result: PASSED on 2026-11-27, Apple Silicon Chrome/Metal-3.**

- [x] `navigator.gpu` reports an adapter (`apple / metal-3`).
- [x] All three sessions (`talker`, `predictor`, `decoder`) create with `executionProviders: ['webgpu']` and run dummy inputs with finite outputs. *Confirm no silent CPU fallback by watching the console in Electron's Chromium version.*
- [x] No unsupported-op warnings/errors on decoder conv/upsample or dynamic KV `Gather` in this browser/ORT version.
- [x] Same three sessions also create/run with `wasm` (fallback path works).
- [x] Recorded init and first-run times (WASM: talker 2690/112 ms, predictor 484/4 ms, decoder 1196/846 ms; WebGPU isolated run: talker 2233/657 ms, predictor 484/129 ms, decoder 1119/434 ms). These are first-run numbers; WebGPU needs warm runs before it can be compared for latency.

**If G1 fails:** WebGPU path is out → go native (`tract` with Metal, or `ort`/`onnxruntime-node` CPU) and re-scope. WASM-only is likely too slow for Libra's autoregressive loop.

## G2 — Golden parity (half a day, dev-only Python)

Fixtures are committed at `golden/golden.json` (5 utterances: EN, JA, JA-numbers, mixed; 12 frames each). Regenerate only if upstream changes:

```bash
uv venv /tmp/libra-py && uv pip install /tmp/libra-py/bin/python "libra-tts[onnx,ja] @ https://github.com/ekambrar100/Libra-TTS/archive/refs/heads/main.zip"
python golden/dump_golden.py --out golden/golden.json --frames 12
```

Then open `http://localhost:5173/engine.html`, select a case and backend, click **Run parity**. The page runs `src/sampling.js` (exact port of `sampling.py`) and `src/engine.js` (port of `onnx_backend.py`), and compares codes frame-for-frame plus waveform tolerance. With "also time a warm repeat" checked it runs a second pass on the same sessions, separating shader compilation from steady-state cost.

- [x] Golden JSON exists with prompt ids, seeds, codes, and waveform checksums.
- [x] The JS tokenizer + frontend + prompt builder reproduce every golden prompt exactly (`src/frontend.js`; verified for all 5 cases headlessly, including auto language runs and the English IPA lexicon).
- [x] End-to-end `src/synthesize.js` turns raw text into PCM chunks matching the golden waveform within 1e-8 (`bun scripts/synth-node.mjs`).
- [x] JS engine reproduces all 12 frames of codes **exactly** for all 5 cases headlessly (`bun scripts/parity-node.mjs <i>`, 192/192 each) **and on the Mac in `/engine.html` with both WASM and WebGPU** (case #0 confirmed, 192/192 on each).
- [x] Waveform of the first 8 frames matches the golden first 1024 samples within 1e-4 (WASM ~1e-8, WebGPU ~4e-8; exact SHA256 is not expected across ORT kernels).
- [ ] `hash_uniform` / Gumbel sampling uses `Math.imul`/`Math.fround` (JS) or equivalent 32-bit/float32 semantics; a mismatch here changes all codes.

**If G2 fails:** debug prompt construction or sampling before touching performance.

## G3 — Japanese G2P parity (half a day, Mac, dev-only Python reference)

Implemented in `src/ja-g2p.js`: `@yomiscript/ja-accent` (jpreprocess + NAIST-JDIC in WASM, 28 MB dictionary fetched from HF on first use). Its `analyze().njd` rows are CSV with `string` at index 0, `read` at 8, `pron` at 9 — exactly upstream's `pyopenjtalk.run_frontend` layout — so `src/frontend.js`'s `_kana_run` port consumes it unchanged. `/synth.html` has a "WASM Japanese readings" checkbox (on by default); `/g3.html` shows pass-through vs WASM readings for a regression set plus a custom sentence.

- [x] A WASM OpenJTalk frontend returns node spans with `string`, `read`, `pron` compatible with upstream `_kana_run`. Verified locally with the Node analyzer: `三本 → さんぼん`, `三冊 → さんさつ`, `1,234円 → せんにひゃくさんじゅうよえん`.
- [ ] On the test sentences, its hiragana output matches `pyopenjtalk` for kanji/numbers/counters, or the differences are listed and accepted. **Requires the Mac**: pyopenjtalk has no prebuilt wheel on this Linux box and there is no C/C++ compiler to build it. Open `/g3.html`, paste a sentence, and compare with a dev-only Python `pyopenjtalk` reference if available.
- [x] Licence recorded: code `@yomiscript/ja-accent` is Apache-2.0; the `yomiscript-ja-dict` dictionary is BSD-3-Clause with NAIST-JDIC notices. Include both in the app's licence screen.
- [x] Language-selection fix: upstream's `auto` detects bare kanji (`三本`, `1,234円`) as Chinese, which made those runs sound Chinese. `/synth.html` now has "auto: treat bare kanji as Japanese" (on by default) via `languageRuns(text, preferJa)`; selecting `ja` in the language dropdown also forces Japanese for the whole text.
- [x] User reading overrides: `/synth.html` has a `word=kana` textarea; `src/frontend.js`'s `applyOverrides` runs after G2P, longest key first. Use for names, proper nouns and domain terms.

**If G3 fails:** ship upstream's pass-through behaviour (kana/kanji as written) plus user reading overrides, and treat JA quality as a known gap.

## G4 — Quantization quality (1 day)

**Conversion is done on the NAS/Linux box; only validation needs the Mac.** Output lives outside the git repo at `/Data/files/libra-quant/<mode>/`. On the Mac, copy the `libra-quant` folder to the **parent of the repo** (`~/repos/Personal/libra-quant/` when the repo is `~/repos/Personal/libra-tts-poc`), or set `LIBRA_QUANT_DIR` to its absolute path and restart the dev server. Pages accept `?weights=fp16`; `src/weights.js` selects the URL and vite.config.js serves it. `/matrix.html` has a **Check assets** button that reports the HTTP status, size and first bytes of all 9 graph files — use it first if sessions fail with `protobuf parsing failed`.

```bash
# on the NAS, once
uv pip install onnx onnxruntime numpy
python quant/quantize.py --input <hf-snapshot> --out /Data/files/libra-quant/fp16 --mode fp16
# headless parity check (no Mac needed); parity-node keeps fp32 as the correctness reference
bun scripts/parity-node.mjs 0
WEIGHTS_SPEC=fp16 bun scripts/parity-node.mjs 0
WEIGHTS_SPEC=talker=fp16,predictor=fp32,decoder=fp32 bun scripts/parity-node.mjs 0
```

For the fp32/fp16 perf/loss matrix (8 combinations) use **`/matrix.html` on the Mac** with backend `hybrid`. The historical 27-combination run, including the removed INT8 build, is kept at `quant/matrix-mac-hybrid.json`. The page creates/releases sessions per combination, warms kernels, measures a clean pass, and exports JSON.

Whole-graph fp16 conversion produced invalid mixed-type nodes (`Range`, `Mul`) in ORT-web, so `fp16` now stores only large initializers as float16 and inserts `Cast` nodes back to fp32 at consumers. This halves the download while keeping op types unchanged; it is a size optimisation, not a compute optimisation.

- [x] fp16 graphs load in ORT-web and reproduce golden codes **exactly** for cases #0 and #1 (192/192 each); waveform diff ~6e-6 (EN) / ~1.8e-5 (JA), within the 1e-4 tolerance. Confirmed on the Mac in `/matrix.html` with `hybrid`: fp16 on any/all graphs keeps 192/192 codes.
- [x] Full 27-combination Mac `hybrid` matrix (case #0) saved at `quant/matrix-mac-hybrid.json`: **8/27 usable** — exactly the combos where talker and predictor are fp32/fp16 and decoder is fp32/fp16.
- [x] INT8 was investigated and **removed** — see `quant/INT8-INVESTIGATION.md`. The published per-tensor build gave 1/192 codes; per-channel (1/192), logits-head-excluded (1/192) and per-channel weights-only dequant (39/192, generation 2.4× slower) did not fix it. Decoder-only INT8 kept the codes but measured 21.6 dB waveform SNR vs 58.2 dB for fp16 (audible), and dynamic INT8 decoder took 1.8–3.0 s. No INT8 build is published.
- [x] Decision: ship **weights-only fp16 on all three graphs** — 872 MB (−50% vs fp32), 192/192 exact codes, 6.6e-6 waveform diff, gen 900 ms / decode 70 ms / RTF 0.95× (all within noise of fp32). Keep fp32 as the correctness reference. For bit-identical waveform to fp32 use `?weights=talker=fp16,predictor=fp16,decoder=fp32` (1100 MB, 4.47e-8 diff).
- [x] Download size: 1742 MB fp32 → **872 MB fp16**. No INT8 build is published.
- [x] bf16 considered and not needed here: it is 2 bytes/weight like fp16 (no download win), fp16 already has more mantissa (10 vs 7 bits) and passes exact code parity, and ORT-web's JS `Tensor.DataTypeMap` has `float16` but no `bfloat16` (`onnxruntime-common` 1.31.1), so a bf16 + `Cast` graph would rely on kernels the web runtime does not expose. Upstream's `model.safetensors` is already bf16 for the MLX/Python path, which this fork leaves unchanged.

## G5 — Latency / resource budget (1 day, Mac)

**Measured, Apple Silicon, warm repeat on the same sessions (case #1, JA, 12 frames):**

| Backend | generate (warm) | decode 8 frames (warm) | est. RTF for 12 frames |
|---|---:|---:|---:|
| wasm | 811 ms (14.8 fr/s) | 751 ms | ~0.5× |
| webgpu | 1834 ms (6.5 fr/s) | 48 ms | ~0.5× |
| hybrid (wasm loop + webgpu decoder) | 811 ms | 48 ms | ~1.1× |

Cold numbers are close to warm, so this is a steady-state difference: WebGPU's 193 small `session.run` calls are dominated by per-call CPU↔GPU round-trips, while its decoder's single conv/upsample pass is 15× faster than WASM's. **Decision: hybrid engine.** `sessionsFor('hybrid')` in `src/engine.js` creates talker+predictor on WASM and the decoder on WebGPU; `/engine.html` exposes it as a third backend. Revisit a single-WebGPU engine only if GPU IO binding / graph capture removes the per-call overhead.

Based on the Voxtonic discussion (HF `Supertone/supertonic-3` discussion #29):

- [x] Warm all sessions **at app launch**, not on first synthesis tap: `createSynth()` now runs a 1-frame warm-up. `/synth.html` has a latency preset (`smooth` 0.5 s / 2 frames, `balanced` 0.25 s, `fast` 0.1 s / 1 frame), a first-frame timing log, and configurable first-chunk size in `synthesize()`.
- [ ] Pin inference threads to performance cores (avoid big.LITTLE scheduling jitter); on Apple Silicon use quality cores for the vocoder/decoder.
- [ ] Measure first-audio latency with 1–2 frame decode chunks vs 8-frame chunks.
- [ ] Measure sustained RTF, peak memory, and cold-start cost separately.
- [ ] Targets: first audio < ~0.5 s after prompt eval; sustained RTF ≥ 1× (aim ≥ 4×); no Python process.

Playback note: naive `AudioBufferSourceNode.start(playAt)` scheduling produced overlapping chunks (choppy/janky audio on every backend) because generation is slower than the first chunk's audio duration. `/synth.html` now buffers a 0.5 s pre-roll, clamps every start time to the future, and offers a "buffer all before playing" checkbox. Decoder chunk boundaries were verified clean (max sample difference 9e-7 between chunked and single-pass decode).

## G6 — Packaging / no-Python (1 day)

- [ ] `npm install && npm run dev` works on a clean Mac; no pip, no venv, no Python binary in the app.
- [ ] Model assets download on first launch with progress + SHA256 verification, cached in `~/Library/Application Support/<App>/Models/`, outside `asar`.
- [ ] Auto-fallback WebGPU → WASM → native (if shipped) is implemented and tested.
- [ ] Code signature / notarization passes if a native helper/addon is included.

## Phone-class stretch (not a first milestone)

Supertonic 3 was proven on Android with Flutter + ONNX Runtime CPU (~400 MB, offline). For Libra that means roughly:

- [ ] Quantized weights ≤ ~500 MB — **not met**: INT8 was removed, so fp16 (872 MB) is the smallest usable build here. A phone build needs a different runtime/quantization study.
- [ ] A mobile-friendly runtime path (ORT Mobile with CoreML/NNAPI, or tract) that supports the explicit KV cache.
- [ ] The 16 residual predictor calls/frame simplified or fused; otherwise CPU latency will be poor.
- [ ] Warm-up at launch and CPU thread pinning, as above.

Treat Supertonic's non-autoregressive graph as the realistic phone baseline; Libra-on-phone is aspirational until G1–G4 establish the numbers.
