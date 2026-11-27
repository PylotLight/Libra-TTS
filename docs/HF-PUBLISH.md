# Publishing to Hugging Face (dev-only)

Published target: [`pylotlight/Libra-TTS`](https://huggingface.co/pylotlight/Libra-TTS) — duplicate of `Ekam/Libra-TTS`, plus `quant/fp16`, `eval/`, and an extended card. Weights stay out of this GitHub repo. The `hf` CLI is authenticated as `pylotlight` and `gh` as `PylotLight` on the dev box.

## Layout on HF

| HF path | Meaning |
|---|---|
| `onnx/`, `config.json`, `tokenizer.json`, `frontend/`, `*.safetensors`, `samples/` | upstream files (unchanged) |
| `quant/fp16/*.onnx` | shipping weights-only fp16 build |
| `eval/matrix-mac-hybrid.json` | historical 27-combination matrix (INT8 rows are from the removed build) |
| `eval/report.html` | standalone SVG charts |
| `README.md` | upstream card + hybrid-engine/eval section |

## Regenerate and upload fp16

```bash
uv venv /tmp/opencode/libra-quant-env
uv pip install --python /tmp/opencode/libra-quant-env/bin/python onnx onnxruntime numpy
SNAP=~/.cache/huggingface/hub/models--Ekam--Libra-TTS/snapshots/<sha>
python quantize.py --input $SNAP --out /path/to/libra-quant/fp16 --mode fp16

export HF_REPO=pylotlight/Libra-TTS
export QUANT_DIR=/absolute/path/to/libra-quant   # contains fp16/
hf upload "$HF_REPO" "$QUANT_DIR/fp16" quant/fp16
bun bench/report.mjs quant/matrix-mac-hybrid.json -o report.html
hf upload "$HF_REPO" quant/matrix-mac-hybrid.json eval/matrix-mac-hybrid.json
hf upload "$HF_REPO" report.html eval/report.html
```

`quant/` prefix means a downloaded repo root can be passed directly as `LIBRA_QUANT_DIR`:

```bash
hf download "$HF_REPO" --include "quant/fp16/*" "config.json" "tokenizer.json" --local-dir ./hf-model
cd web && LIBRA_QUANT_DIR=../hf-model/quant bun run dev
```

## Adding a finetune later

Put converted graphs in `finetune/<name>/` with the same `talker|predictor|decoder` naming, add a `models` override to `bench/versions.json`, run `/bench.html`, then upload the folder and its eval report. No finetune is published yet.

## INT8

No INT8 build is published. It was tested and removed — see `quant/INT8-INVESTIGATION.md`.

## Licensing

Derived from Libra-TTS, Apache 2.0. Keep upstream attribution; no stricter terms on derived weights.
