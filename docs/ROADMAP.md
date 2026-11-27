# Roadmap / working environment

## Where to do what

| Task | This Linux box | Your Mac (arm64) |
|---|---|---|
| Write docs, TS/Rust code, scripts | ✅ | ✅ |
| Syntax-check Python, inspect ONNX metadata | ✅ | ✅ |
| Run dev-only ONNX CPU quantization / golden dump | ✅ (install `onnxruntime`) | ✅ |
| WebGPU / WASM probe | ❌ no Node/GPU | ✅ |
| MLX / MPS validation | ❌ | ✅ |
| Electron UI + IPC | ❌ | ✅ |
| Native addon build / signing | ❌ | ✅ Xcode |

## Ideal Mac dev environment

- macOS on Apple Silicon, Xcode Command Line Tools (Xcode itself if you build an MLX Swift helper).
- Node 20+ / npm, Electron 41-ish. (User runs Bun only for dev.)
- Rust via `rustup` if going the `tract`/`ort` + `napi-rs` route.
- Python 3.11–3.13 **dev only** (golden fixtures, quantization, upstream reference).
- ~5 GB free for model downloads.
- Git clone of this repo; download the config/tokenizer and fp32 reference graphs once into the HF cache with `hf download Ekam/Libra-TTS --include "onnx/*" "config.json" "tokenizer.json"`, and copy the prebuilt fp16 graphs to the repo's parent (`../libra-quant/`). Both live outside the repo; `git pull` never touches them. Dev-only Python is optional: golden fixtures are committed.

## Next steps, in order

1. **G0–G1 — DONE**: WebGPU/WASM sessions and dummy runs pass on Apple Silicon. Engine stays in-process (WebGPU primary, WASM fallback).
2. **G2 — engine core DONE**: exact `sampling.py`/`onnx_backend.py` port in `web/src/`, all 5 golden cases reproduce 192/192 codes headlessly and on the Mac with WASM, WebGPU and hybrid.
3. **G3 — Japanese G2P**: adapter implemented (`@yomiscript/ja-accent`, 28 MB NAIST-JDIC on first use) and wired into `/synth.html`; `/g3.html` shows pass-through vs WASM readings. Remaining: compare against `pyopenjtalk` on the Mac regression set and add user reading overrides.
4. **Engine skeleton — mostly DONE**: tokenizer (`@huggingface/tokenizers`), en/zh frontend, prompt builder, hybrid sessions, streaming 2-then-8-frame decode and AudioContext playback are in `src/frontend.js`, `src/synthesize.js`, `src/synth.js`. Remaining: cancel token, Web Worker wrapper, JA kana adapter (G3).
5. **Latency work**: interleaved 1–2 frame first chunk → 8-frame chunks; prefix KV caching for `(voice, style, lang)`; clause splitting; batch later utterances.
6. **Quantization DONE — ship fp16 everywhere**: weights-only fp16 on all three graphs is the default (872 MB, 192/192 codes, 6.6e-6 wave diff, RTF 0.95× on Mac hybrid); historical 27-combo matrix in `quant/matrix-mac-hybrid.json`. INT8 was investigated and removed (`quant/INT8-INVESTIGATION.md`). fp32 remains available as `?weights=fp32`.
7. **Benchmark/eval loop**: `/bench.html` measures every version (quant mixes, backends, finetune URLs) on all golden cases; `bun bench/report.mjs <json>` turns the export into standalone charts. HF card draft and upload steps are in `hf/README.md` and `docs/HF-PUBLISH.md`.
8. **Electron integration**: utility-process/worker ↔ preload ↔ renderer, AudioWorklet ring buffer, streaming PCM, download UX, auto-fallback. Download defaults: fp16 graphs into `~/Library/Application Support/<App>/Models/`, never inside `asar`.
9. **Package**: no Python, signed/notarized, assets outside `asar`.
10. **Only then** consider the phone-class goal (see `VALIDATION.md`).

## Decision points that change the plan

- **WebGPU wins on decoder but loses on the autoregressive loop — CONFIRMED with warm repeats** → hybrid engine: WASM for talker+predictor, WebGPU for decoder. Implemented as `sessionsFor('hybrid')` and validated on the Mac; wire it into the worker next.
- **WebGPU fails G1** → native `tract`/`ort`/MLX Swift helper; the JS-only plan is dead but the app is still Python-free.
- **JA G2P fails G3** → ship pass-through + reading overrides; accept a quality gap.
- **INT8 fails G4 — CONFIRMED and removed** → fp16 everywhere is the default; spend effort on engine latency instead.
- **License view changes** → switch to Supertonic 3, where most of this work is already done upstream (Node/Web/Rust/Swift examples).

## Notes from the Supertonic Android discussion (#29)

- Cold start dominates: load/warm all graphs at app launch, not on first tap.
- On CPU, thread affinity matters more than graph-level tweaks: ONNX Runtime's defaults can place the vocoder on little cores; pin to performance cores.
- Text normalization across languages was most of the app work — mirror that expectation for Libra's `frontend.py` port, especially Japanese.
