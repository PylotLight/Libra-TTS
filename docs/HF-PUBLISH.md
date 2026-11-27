# Publishing to the duplicated Hugging Face model

The model repo is [`pylotlight/Libra-TTS`](https://huggingface.co/pylotlight/Libra-TTS) — a duplicate of `Ekam/Libra-TTS` with the fp32 originals, plus the quantized builds and eval artifacts. Weights stay out of this GitHub repo.

## Layout on HF

| HF path | Meaning |
|---|---|
| `onnx/`, `config.json`, `tokenizer.json`, `frontend/`, `*.safetensors`, `samples/` | upstream files (unchanged) |
| `quant/fp16/*.onnx` | shipping weights-only fp16 build |
| `quant/int8/*.onnx` | rejected INT8 experiment, kept for reproducibility |
| `eval/matrix-mac-hybrid.json` | all 27 per-graph precision combinations |
| `eval/report.html` | standalone SVG charts |
| `README.md` | upstream card + hybrid-engine/eval section |

## Upload (dev-only `hf` CLI, already authenticated as pylotlight)

```bash
export HF_REPO=pylotlight/Libra-TTS
export QUANT_DIR=/absolute/path/to/libra-quant   # contains fp16/ and int8/

hf upload "$HF_REPO" "$QUANT_DIR/fp16" quant/fp16
hf upload "$HF_REPO" "$QUANT_DIR/int8" quant/int8
hf upload "$HF_REPO" quant/matrix-mac-hybrid.json eval/matrix-mac-hybrid.json
bun bench/report.mjs quant/matrix-mac-hybrid.json -o report.html
hf upload "$HF_REPO" report.html eval/report.html
# then upload the updated README.md from the HF repo checkout
```

The `quant/` prefix means a downloaded repo root can be passed directly as `LIBRA_QUANT_DIR`:

```bash
hf download "$HF_REPO" --include "quant/fp16/*" "config.json" "tokenizer.json" --local-dir ./hf-model
cd web && LIBRA_QUANT_DIR=../hf-model/quant bun run dev
```

## Adding a finetune

Put converted graphs in `finetune/<name>/` with the same `talker|predictor|decoder` naming, add a `models` override to `bench/versions.json`, run `/bench.html`, and upload:

```bash
hf upload "$HF_REPO" finetune/<name> finetune/<name>
```

Update the README eval table with the new numbers. Licence stays Apache 2.0 with upstream attribution.
