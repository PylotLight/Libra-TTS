# Libra-TTS on macOS / Electron — research + plan

Scope agreed: **Libra only**, **macOS only**, **research + plan only**. Priorities: low latency / streaming, one-command packaging, Japanese text quality, and **no Python at runtime** — ideally no sidecar at all (WebGPU / ONNX in-process).

Date: 2026-11-26. All claims below are verified against the actual repos at that date; links at the end.

---

## 1. What Libra actually is (verified)

- Repo `ekambrar100/Libra-TTS`, HF `Ekam/Libra-TTS`. Created 2026-11-19, Apache 2.0 throughout (code + weights). Very new (7 GitHub stars, 1 open issue) — treat APIs as unstable.
- Distilled from Qwen3-TTS-12Hz-1.7B-CustomVoice via SVD (14-layer low-rank talker, 5-layer residual predictor) + the Qwen3 12 Hz codec decoder.
- 0.3B params; 16 languages incl. Japanese; 8 fixed voices; 12 styles + 22 inline tags. **No voice cloning.**
- Self-reported WER: 1.64% English, 1.77% 10-language average (Japanese 3.84%). These are from Libra's own README, not an independent leaderboard.
- Speed (M5 Max, MLX): 7.7× real time one sentence at a time, 2.0 GB peak; 44× on long text batched 64 utterances, 4 GB peak. ONNX on Mac CPU: 2.4× real time.

### Files and sizes (matters for packaging)

| Asset | Size | Use |
|---|---:|---|
| `model.safetensors` | 614 MB | talker + residual predictor, bf16 |
| `codec.safetensors` | 373 MB | codec decoder, fp32 head / fp16 body |
| `tokenizer.json` | 11.4 MB | HuggingFace tokenizer |
| `frontend/*` | small | en lexicon/acronyms, zh rare tokens |
| `onnx/talker.onnx` | 1,110 MB | fp32 |
| `onnx/predictor.onnx` | 175 MB | fp32 |
| `onnx/decoder.onnx` | 456 MB | fp32 |

MLX bundle ≈ **1.0 GB**; ONNX bundle ≈ **1.74 GB** (fp32). Download on first launch; keep outside `app.asar`.

### Inference contract (this is what makes a no-Python port feasible)

`onnx_backend.py` is only ~120 lines and uses exactly three graphs with **explicit state** — no custom ops, no hidden Python-side math:

- `talker.onnx`: in `text_ids`, `text_mask`, `codec_ids`, `codec_mask`, `codes`, `past_k`, `past_v`; out `h` [1,2048], `logits` [1,3072], `present_k/v`, shape `[14,1,8,N,128]` (N grows by one per frame).
- `predictor.onnx`: in `h`, `code`, `past_k/v`; out residual logits [1,2048] + present state, shape `[5,1,8,N,128]`. Called **16× per frame** (code 0 from talker, then 15 residuals).
- `decoder.onnx`: in `codes` [1,CHUNK,16] int64, `start` [1] int64, plus named float32 state tensors; out `wave` [CHUNK×1920] float32 at 24 kHz + new state. **Any chunking is equivalent** because state is carried.
- `config.json`: `frame_rate = 12.5` → **80 ms per frame**, 16 codes/frame, upsample 1920 samples/frame, `max_frames = 1200` (96 s).
- `sampling.py`: counter-based hash (fmix32) Gumbel-max, top-k 50, temperature 0.5, repetition penalty 1.05, min 2 frames, sub-temperature 0.5, sub-top-k 50. Pure integer/float ops — port to TS with `Math.imul` / `Math.fround`.
- `prompt.py`: builds the two-channel prompt (style, role, 6 control positions, text + tts_eos, codec bos). Pure array construction.

**Conclusion:** a JS/TS engine = tokenizer + frontend + prompt + sampling (~500 lines) + the 3 ONNX sessions. No Python needed at all.

### The Python-only pieces that must be replaced

| Python piece | Replacement for JS runtime | Difficulty |
|---|---|---|
| `tokenizers` (HF Rust binding) | `@huggingface/tokenizers` 0.2.0 — pure JS/TS, loads `tokenizer.json` | Low |
| `frontend.py` en/zh logic (lexicon, acronyms, sentence splitting) | direct TS port: regex + TSV lookups | Low–medium (~17 KB Python) |
| `frontend.py` Japanese `to_kana()` via `pyopenjtalk` | WASM OpenJTalk frontend, or pre-generated reading table | Medium — see §4 |
| `huggingface_hub.snapshot_download` | plain `fetch` of HF resolve URLs + checksum cache | Low |
| `soundfile` | write WAV header yourself / feed AudioContext | Low |
| `mlx` / `torch` backends | ONNX sessions (see §3) or MLX Swift port | Medium–high |

---

## 2. Runtime options (macOS, no Python)

| Option | Where it runs | GPU | No sidecar | Effort | Main risk |
|---|---|---|---|---|---|
| **A. ONNX Runtime Web — WebGPU** | Renderer / Web Worker (`navigator.gpu`) | Apple GPU via Metal | ✅ | Medium | Op coverage + perf unproven for these graphs; WebGPU only in renderer context |
| **B. ONNX Runtime Web — WASM** | Renderer worker or utility process | ❌ CPU | ✅ | Low | Slower than native ORT (Python README's 2.4× is native CPU); 1.74 GB fp32 load |
| **C. ONNX Runtime Node** | Main / utility process (N-API) | ❌ CPU (CoreML EP unconfirmed in prebuilt) | ✅ (no extra process) | Low | CPU-only; keep UI responsive via utility process |
| **D. MLX Swift helper** | Bundled native helper, Metal | ✅ best (7.7×, ~1 GB weights) | ❌ native helper process (still no Python) | High | Port ~21 KB `mlx_backend.py` to Swift; IPC + code signing |
| **E. CoreML (.mlmodelc) + Swift** | Native helper | ✅ Apple Neural Engine/GPU | ❌ native helper | High | CoreML dislikes stateful KV-loop; conversion step needs Python at build time |
| **F. Transformers.js custom pipeline** | Renderer | WASM/WebGPU via ORT-web | ✅ | Medium | Wraps option A/B; no Libra pipeline upstream — you write it anyway |
| **G. Rust candle / tract / GGUF / llama.cpp / TVM-MLC** | Native or WASM | varies | varies | High | No Libra support anywhere; custom port required — not recommended |

### Notes on the two most plausible choices

**A — ORT Web + WebGPU (recommended first attempt).** `onnxruntime-web@1.31.1` ships an `./webgpu` export; docs describe `preferredOutputLocation: 'gpu-buffer'` and GPU IO binding, which is exactly what an autoregressive KV-cache loop needs (keep `present_k/v` on GPU, feed back as `past_k/v` without a CPU round-trip). Electron's own ORT-web dev deps include Electron 41 + karma-electron, so the combination is exercised upstream. Caveats: WebGPU is a renderer capability, so the engine belongs in a Web Worker in the renderer and must talk to main via `contextBridge`/IPC; verify op coverage and dynamic-dim support on all three graphs before committing.

**B — ORT Web WASM (safe fallback).** Works in Node/utility process too (`ort.node.min.js`), no GPU flags needed. Use as the correctness reference and the low-end fallback; compare its output frame-for-frame against the Python backend on a few sentences.

**D — MLX Swift (performance fallback).** `mlx-swift` is mature (0.10+), supports custom models and has documented guidelines for porting MLX Python models; it uses the smaller bf16 weights (~1 GB vs 1.74 GB ONNX). A Swift helper + MessagePort IPC is still "no Python for the user", but it's a real native-engine project. Choose this if WebGPU can't hit the latency target.

**E/CoreML and G** are deferred. CoreML's static-graph model fits the decoder but not the 16-calls-per-frame KV loop well.

---

## 3. Latency improvements worth making (independent of runtime)

Current Python flow: split into utterances → generate *all* frames → decode *all* frames → play. First audio waits for a whole sentence.

1. **Interleave generation and decoding.** The decoder accepts any chunk size with carried state. Decode the first 1–2 frames as soon as they exist (80–160 ms after prompt eval) for fast first audio, then switch to 8-frame chunks for efficiency. Push PCM to an `AudioWorklet` ring buffer in the renderer.
2. **Prefix KV caching.** The style/role/control prefix is identical for every utterance with the same `(voice, style, lang)`. Compute `talker` prompt KV **once**, reuse for all utterances. Cheap and a real speedup for long text.
3. **Two-speed scheduling.** Synthesize the first clause alone for latency; batch subsequent clauses/utterances (up to 64) for throughput, as upstream already does on GPU.
4. **Clause-level splitting.** Upstream splits at sentence end (up to 20 s). For interactive use, split on `、，, ; :` with a small lookahead so you can start speaking sooner; keep sentence-level fallback.
5. **Interrupt/cancel.** Abortable generation token; drain/reset the audio ring buffer on cancel. Essential for assistant-style UI.
6. **Residual-step fusion (higher risk).** 16 sequential predictor calls/frame is the hot path. A fused graph or custom WebGPU kernel for those 16 steps could cut latency substantially; worth a spike after the basic port works. (Retraining a 16-code single-pass head is out of scope.)
7. **Audio output.** Stream Float32 24 kHz chunks; build the WAV header yourself if saving. No `soundfile`.

---

## 4. Japanese text quality without Python

`frontend.py` uses `pyopenjtalk.run_frontend(run)` to convert kanji/numbers to hiragana readings, with special handling for counters (三本 → さんぼん) and a long-vowel rule. Without it, quality degrades ("more kanji misreadings", per upstream warning).

Options, in order of preference:

1. **WASM OpenJTalk frontend.** npm has candidates: `@yomiscript/ja-accent` 0.1.7 (Apache-2.0, OpenJTalk frontend via `jpreprocess` + NAIST-JDIC in WASM), `kanji2koe-openjtalk` 0.1.0 (MIT, text → AquesTalk phonemes), `@keanu-thakalath/openjtalkjs` (N-API, pyopenjtalk-style). Need to verify which exposes node spans equivalent to `{string, read, pron}` — that is what `_kana_run` needs. Prefer a pure-WASM one so it works in the renderer worker.
2. **Pre-generated reading table (build-time only).** Run `pyopenjtalk` once during development over a curated lexicon and ship a compact JSON of word → hiragana; use JS segmentation at runtime. No Python for users, but coverage is limited to the curated set.
3. **Fallback** (as upstream does): pass kana/kanji through as written. Acceptable for kana-heavy text, not for general kanji.

Additional quality improvements to add on top:

- User-editable **reading overrides** (word/kanji → kana) — the cheapest high-value fix for names, proper nouns, and domain terms.
- NFKC normalization of full-width digits/latin (`HALF` map in upstream), preserved inline tags (`<laugh>`, `<short pause>`, …), and `_reading` long-vowel logic.
- A small JA regression set (20–50 sentences with known readings) compared against the Python output before/after; measure WER with an ASR if available, else human spot-check.

Licensing check required: OpenJTalk code is permissive, but NAIST-JDIC dictionary terms need attribution in the bundled app. Verify for whichever WASM package is chosen.

---

## 5. Packaging / one-command story

Target developer experience: `npm install && npm run dev` on an Apple Silicon Mac. No `pip`, no venv, no Python binary in the app.

- Bundle code, tokenizer.json, `frontend/*` in the app; fetch model weights on first launch to `~/Library/Application Support/<App>/Models/` with a progress UI and SHA256 verification.
- Keep models **outside `asar`** (`asarUnpack` or Resources) so ORT/WASM can memory-map or stream them; fp32 ONNX loads are large.
- Consider shipping a quantized/fp16 ONNX variant later (build-time conversion only) to cut 1.74 GB → ~0.9 GB; validate quality and WebGPU kernel support first — WebGPU EP is most comfortable with fp32. **Resolved in G4:** fp16 passes on Mac WebGPU/hybrid and is now the default; see `docs/VALIDATION.md`.
- After first launch, model loading should be lazy and cached; show explicit "downloading 1.0/1.7 GB" state.
- Code-sign + notarize; if a native helper is used, embed and sign it too.

---

## 6. Phased implementation plan

**Phase 0 — feasibility gates (do these first, on the Mac; ~1–2 days)**
1. Load `talker/predictor/decoder.onnx` in ORT-web WebGPU from Electron renderer + worker; check op support, dynamic KV dims, IO binding, and memory.
2. Run one prompt of 5–10 frames; dump logits/codes; compare to the Python ONNX backend. If parity fails → try WASM, then MLX Swift.
3. Benchmark first-audio latency and sustained RTF for A, B, D before choosing the engine.

**Phase 1 — core engine (no Python)**
4. TS ports: `config`, `sampling`, `prompt`, `frontend` (en + splitting), tokenizer via `@huggingface/tokenizers`, HF downloader with cache/checksum.
5. Engine loop: three ORT sessions, explicit KV/state tensors, Gumbel sampling, chunked decode. Golden tests against Python outputs.
6. JA G2P WASM adapter + reading overrides.

**Phase 2 — Electron integration + latency**
7. Web Worker owns the engine; `MessagePort` → preload → renderer; `AudioWorklet` ring buffer for playback; cancel/interrupt.
8. Stream-first scheduling (1–2 frame first chunk, then 8), prefix KV caching, clause splitting, later-utterance batching.
9. Demo UI: text, language/voice/style, first-audio and RTF meters, cancel, download progress.

**Phase 3 — polish**
10. First-launch download UX, quantization experiment, notarization, error states (no WebGPU → WASM auto-fallback), license/attribution screen.

**Go/no-go criteria:** first audio < ~0.5 s after prompt eval for a short sentence; sustained RTF ≥ 1× (target ≥ 4×); Japanese readings match the Python baseline on the regression set; zero Python processes in the shipped app.

---

## 7. Open risks / questions

- Exact WebGPU operator coverage for these three graphs (especially decoder conv/upsample and dynamic Gather on KV cache) — **unverified**.
- Electron version-specific WebGPU flags/GPU process behaviour on macOS — verify on the target Electron version.
- `onnxruntime-node` CoreML availability in official prebuilt binaries — unverified; assume CPU-only.
- WASM Japanese G2P API compatibility with upstream's node-span logic — verify; may need an adapter or a small custom WASM build.
- Quality of fp16/int8 ONNX vs original bf16/fp32 — measure before shipping a smaller download.
- Libra is ~1 week old; upstream may add streaming or JS bindings soon — re-check before heavy investment.

---

## Sources

- Libra model card: https://huggingface.co/Ekam/Libra-TTS
- Libra code: https://github.com/ekambrar100/Libra-TTS (`api.py`, `onnx_backend.py`, `sampling.py`, `prompt.py`, `frontend.py`, `config.py`, `pyproject.toml`)
- HF file sizes: https://huggingface.co/api/models/Ekam/Libra-TTS/tree/main?blobs=true
- ORT Web WebGPU: https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html
- ORT Web npm: https://registry.npmjs.org/onnxruntime-web/latest
- MLX Swift: https://github.com/ml-explore/mlx-swift
- HF tokenizers.js: https://registry.npmjs.org/@huggingface/tokenizers/latest
- Japanese G2P candidates: https://www.npmjs.com/package/@yomiscript/ja-accent , https://www.npmjs.com/package/kanji2koe-openjtalk
- Electron local AI / utility process pattern: https://github.com/electron/electron/blob/main/docs/tutorial/local-ai-handler.md
