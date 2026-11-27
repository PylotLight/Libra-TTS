# Hybrid engine (added on top of upstream Libra-TTS)

Upstream Libra-TTS is kept intact. This fork adds an **in-process, Python-free browser/Electron inference path** plus the tooling to measure it.

## What was added

| Path | Contents |
|---|---|
| `web/` | Vite app: session probe, golden parity, end-to-end synth/playback, Japanese G2P comparison, 27-combination precision matrix, version benchmark |
| `golden/` | Committed golden fixtures and the dev-only Python dumper (no Python needed to run the engine) |
| `bench/` | Version definitions (`versions.json`) and `report.mjs`, which turns benchmark JSON into standalone SVG chart reports |
| `quant/` | Dev-only fp16/INT8 conversion script and the full Mac precision matrix |
| `docs/VALIDATION.md`, `docs/ROADMAP.md` | Gates, measurements and next steps |

## Runtime decisions

- **Backend: hybrid** — talker + predictor run on ORT-web WASM (193 small `session.run` calls per frame; WebGPU loses there), decoder runs on WebGPU (~15× faster than WASM).
- **Weights: weights-only fp16 on all three graphs** — 872 MB vs 1742 MB fp32, 192/192 exact golden codes, 6.59e-6 waveform diff, RTF 0.95× on Apple Silicon. INT8 is rejected: 1–10/192 codes in the loop, and decoder-only INT8 has 7.5e-3 wave diff with ~1.9 s decode.
- **No Python at runtime.** Python is dev-only (golden dump, quantization, optional reference comparison).

## Weights

Model weights are **not** in this repo. They live in the duplicated HF model at
`https://huggingface.co/pylotlight/Libra-TTS`, which contains the upstream fp32 graphs plus:

- `quant/fp16/{talker,predictor,decoder}.fp16.onnx`
- `quant/int8/{talker,predictor,decoder}.int8.onnx` (experiment only)
- `eval/matrix-mac-hybrid.json` and `eval/report.html`

## Run the dev app

```bash
hf download pylotlight/Libra-TTS --include "config.json" "tokenizer.json" "frontend/*"
hf download pylotlight/Libra-TTS --include "quant/fp16/*" --local-dir ../libra-quant-hf
cd web
bun install
# point the dev server at the downloaded folder (its parent must contain fp16/):
LIBRA_QUANT_DIR=../libra-quant-hf/quant bun run dev
```

Open `/synth.html` (fp16 + hybrid by default), `/engine.html` for parity, `/bench.html` to benchmark every configured version and export JSON. Generate charts with:

```bash
bun bench/report.mjs bench-results.json -o report.html
```

See `docs/VALIDATION.md` for gate status and `docs/ROADMAP.md` for what is left before Electron packaging.
