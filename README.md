> **Hybrid engine in this fork:** [HYBRID.md](HYBRID.md) documents the Python-free ORT-web path (WASM loop + WebGPU decoder), fp16 weights and the benchmark tooling under `web/` / `bench/`. Quantized weights are published at https://huggingface.co/pylotlight/Libra-TTS.

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
  <img src="assets/banner.png" alt="Libra TTS: 16 languages, 8 voices, 0.3B parameters, faster than real time on a Mac or a PC" width="100%">
</picture>

**Multilingual text-to-speech model with 16 languages and 8 voices in 0.3B parameters, running faster than real time**

[![Try it live](https://img.shields.io/badge/Try%20it-live%20demo-2F64CF?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/spaces/Ekam/Libra-TTS)
[![Model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/Ekam/Libra-TTS)
[![Listen to 13 samples](https://img.shields.io/badge/%E2%96%B6%20Listen-13%20samples-8B7BFF?style=for-the-badge)](https://huggingface.co/Ekam/Libra-TTS#samples)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-2F80ED)](LICENSE)
![Apple silicon: MLX](https://img.shields.io/badge/Apple%20silicon-MLX-111111?logo=apple&logoColor=white)
![NVIDIA: CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900?logo=nvidia&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/CPU-ONNX%20Runtime-005CED?logo=onnx&logoColor=white)
![Runs on macOS, Windows and Linux](https://img.shields.io/badge/runs%20on-macOS%20%7C%20Windows%20%7C%20Linux-555555)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![16 languages](https://img.shields.io/badge/languages-16-2EA44F)
[![Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FEkam%2FLibra-TTS&query=%24.downloads&label=downloads&color=FFD21E&logo=huggingface&logoColor=black)](https://huggingface.co/Ekam/Libra-TTS)

</div>

## Two runtimes in this fork

| | MLX / PyTorch (upstream, unchanged) | Hybrid ORT-web (added here) |
|---|---|---|
| Use case | Python CLI / service, maximum throughput | Electron app on Apple Silicon, no Python sidecar |
| Runtime | `libra_tts` in Python — MLX, CUDA or ORT CPU | TypeScript/JS + `onnxruntime-web` in the renderer |
| Weights | ~1.0 GB bf16 safetensors, or 1.74 GB fp32 ONNX | **872 MB weights-only fp16 ONNX** |
| Warm perf | 7.7× real time (M5 Max, one sentence) | RTF 0.95× for 12 frames; ~0.9 s to first frame |
| Platforms | macOS / Windows / Linux | macOS Apple Silicon (WebGPU + WASM) |

The upstream Python/MLX path below is untouched. This fork adds a second path for apps that cannot ship Python.

## Hybrid engine — no Python at runtime

`web/` is the Vite/Bun dev app and reference engine; `bench/`, `golden/`, `quant/` and `docs/` are the supporting tooling. Inference is entirely JS/TS + WASM — Python is **dev-only** (golden fixtures, quantization, optional reference comparison).

### Architecture

1. `@huggingface/tokenizers` + a JS port of upstream's `frontend.py` build the prompt; a WASM OpenJTalk adapter (`@yomiscript/ja-accent`, 28 MB NAIST-JDIC on first use) supplies Japanese readings, with pass-through fallback and `word=kana` user overrides. Bare kanji is read as Japanese in `auto` mode.
2. **Talker + residual-code predictor on ORT-web WASM.** The autoregressive loop makes 193 small `session.run` calls per frame; WebGPU loses there because of CPU↔GPU round-trips (1834 ms vs 811 ms warm for 12 frames).
3. **Decoder on WebGPU.** One conv/upsample pass costs ~50–70 ms versus ~750–1000 ms on WASM. This split (`sessionsFor('hybrid')`) is what makes the engine near real time.
4. Streaming PCM is scheduled into an `AudioContext` with a 0.5 s pre-roll and future-clamped start times (prevents choppy audio when generation is slower than the first chunk). Latency presets: `smooth` 0.5 s / 2 frames, `balanced` 0.25 s, `fast` 0.1 s / 1 frame. WAV download is included; sessions are warmed at launch.

### Dev runtime

```bash
git clone https://github.com/PylotLight/Libra-TTS && cd Libra-TTS
hf download pylotlight/Libra-TTS --include "config.json" "tokenizer.json" "frontend/*"
hf download pylotlight/Libra-TTS --include "quant/fp16/*" --local-dir ./hf-model
cd web
bun install
LIBRA_QUANT_DIR=../hf-model/quant bun run dev
```

- `/` — session/run probe (gate G1) · `/engine.html` — golden parity (G2) · `/synth.html` — end-to-end synth/playback · `/g3.html` — Japanese readings · `/matrix.html` — 27-combination precision matrix · `/bench.html` — version benchmark.
- Dependencies at inference time: `onnxruntime-web` (WASM asyncify assets streamed from `node_modules`), `@huggingface/tokenizers`, `@yomiscript/ja-accent`. `numThreads = 1`, so no COOP/COEP headers are needed. WebGPU reports `apple / metal-3` on the tested Mac.
- Weights never live in the repo: config/tokenizer come from the HF cache (`LIBRA_MODEL_DIR`), quantized graphs from `LIBRA_QUANT_DIR`. `git pull` never touches them.
- For Electron: run the engine in a renderer Web Worker (WebGPU needs `navigator.gpu`) or a utility process (WASM/native); stream PCM to an AudioWorklet ring buffer; download weights on first launch into `~/Library/Application Support/<App>/Models/`, outside `asar`. Auto-fallback WebGPU → WASM → native.

Status: G1 (sessions), G2 (exact codes) and G4 (quantization) pass; G3 needs a `pyopenjtalk` reference comparison on the Mac; G5 first-audio <0.5 s, thread pinning and the worker wrapper are still open. Details in [docs/VALIDATION.md](docs/VALIDATION.md) and [HYBRID.md](HYBRID.md).

## Quantized weights

| Build | Size | Codes vs golden | Wave max abs diff | Status |
|---|---:|---:|---:|---|
| fp32 ONNX | 1742 MB | 192/192 | 4.47e-8 | correctness reference (`?weights=fp32`) |
| **fp16, weights only** | **872 MB** | **192/192** | **6.59e-6** | **shipping default** |
| INT8 | 437 MB | 1–10/192 | ~6e-3 | rejected |

Whole-graph fp16 produced invalid mixed-type nodes in ORT-web, so the converter stores large initializers as float16 and inserts `Cast` back to fp32 at every consumer — a download-size optimisation, not a compute one. INT8 keeps codes only on the decoder (7.5e-3 wave diff, and WebGPU decode 1.8–2.0 s), and destroys code parity in the loop (talker 10/192, predictor 5/192, both 1/192).

Precision is selectable per graph: `?weights=fp16`, `?weights=fp32`, `?weights=int8`, or `?weights=talker=fp16,predictor=fp16,decoder=fp32` (bit-identical waveform to fp32, 1100 MB). Only 8 of 27 combinations are usable — talker/predictor must stay fp32/fp16 and the decoder fp32/fp16. The published files live at [`quant/fp16`](https://huggingface.co/pylotlight/Libra-TTS/tree/main/quant/fp16) and [`quant/int8`](https://huggingface.co/pylotlight/Libra-TTS/tree/main/quant/int8); conversion is dev-only (`quant/quantize.py`).

## Highlights

- **Lowest English error rate of the open models we tested**: 1.64% WER, ahead of Magpie-357M, Kokoro-82M and both Qwen3-TTS models (2.74% at 1.7B, 3.21% at 0.6B).
- **16 languages**, English, Chinese, Japanese, Korean,
German, French, Spanish, Italian, Portuguese, Russian, Arabic, Hindi, Punjabi, Bengali, Urdu and Indonesian.
- **Fast**: one sentence at a time 7.7x faster than real time on a MacBook Pro and 8.7x on an RTX 3090; 44x
  reading long text on a MacBook Pro and 72x on an RTX 3090; 2.4x on a CPU with ONNX.
- **Runs everywhere**: Apple silicon (MLX), NVIDIA GPUs on Windows and Linux (PyTorch with CUDA graphs) and any
  CPU (ONNX Runtime); the live demo reads on a GPU.

## Quick start (Mac, Apple silicon)

```bash
pip install "libra-tts[ja] @ git+https://github.com/ekambrar100/Libra-TTS"
libra-tts "Some days, the smallest moments are the ones we remember." -o hello.wav
```

```python
from libra_tts import LibraTTS

tts = LibraTTS()                     # downloads the weights once (~1 GB)
audio = tts.synthesize("Hello from Libra.", voice="nina")
tts.save("hello.wav", audio)

tts.synthesize("今天天气很好，我们去公园散步吧。", voice="aliya")   # language detected from the script
tts.synthesize("Hola, ¿qué tal?", voice="jon", lang="es")           # Latin-script languages: pass lang
```

Long text is split at sentence ends and read up to 64 utterances at a time. By default each sentence is read in the
language of its script, so one text can mix languages (English with Punjabi, say). On Apple silicon Libra runs on the
GPU through [MLX](https://github.com/ml-explore/mlx).

## Windows and Linux

**With an NVIDIA graphics card** (GeForce RTX 20-series or newer). On Windows, first install PyTorch with GPU support
(a plain `pip install torch` on Windows has none):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

Then, on Windows or Linux:

```bash
pip install "libra-tts[cuda,ja] @ https://github.com/ekambrar100/Libra-TTS/archive/refs/heads/main.zip"
libra-tts "Hello from Libra." -o hello.wav
```

Libra finds the GPU by itself. On an RTX 3090 it reads one sentence at a time 8.7x faster than real time, and long
text 72x (11 minutes of audio in 9 seconds, 3.6 GB of GPU memory). On Linux, `LibraTTS()` also compiles its layers
when it loads (torch.compile: about 6 seconds more, cached on disk), which reads one sentence at a time about 15%
faster (RTX 4090: 10.9x to 12.6x); `compile=False` skips it, as the command line does.

**On the CPU** (any PC, Intel Macs), with ONNX Runtime:

```bash
pip install "libra-tts[onnx,ja] @ https://github.com/ekambrar100/Libra-TTS/archive/refs/heads/main.zip"
```

On Windows, use Python 3.10 or newer from python.org and run these commands in PowerShell.

## Voices and languages

| voice | | voice | |
|---|---|---|---|
| `nina` (default) | female, warm | `omar` | male, deep |
| `sofia` | female, gentle | `jon` | male, clear |
| `aliya` | female, rich | `bob` | male, storyteller |
| `maya` | female, cozy | `sam` | male |

Every voice speaks every language: `en zh ja ko de fr es it pt ru ar hi pa bn ur id`.

`lang="auto"` (the default) picks the language from the script; Latin-script text is read as English unless you pass
`lang`. Options: `seed` (same text + seed = same audio), `sampling=Sampling(temperature=...)`, `gap` (pause between
sentences, 0.3 s).

## Styles

```python
tts.synthesize("It can keep a secret.", voice="nina", style="whispering")
tts.synthesize("Okay, you win.", voice="jon", style="wry")
tts.synthesize("Tomorrow? Light rain.", voice="aliya", style="calm", pace="slow")
```

```bash
libra-tts "Good news, everyone!" --style excited -o news.wav
```

Styles: `warm cheerful excited sad frightened calm serious wry tender whispering dramatic documentary`, with
`pace="slow"` or `"fast"`. 


## Benchmarks

Error rate of a speech recognizer on the generated audio (Whisper-large-v3; Paraformer-zh for Chinese; Omnilingual
ASR for Punjabi, Bengali, Urdu), seed-tts-eval scoring, lower is better. Every model ran with its own default settings
and text processing on the same sentences, one read each. Parameters are each model's own weights as released, without a separate audio decoder (Libra and Qwen3-TTS use the
same Qwen3-TTS codec decoder; Kokoro and KittenTTS have theirs built in). Qwen3-TTS's names count only the language
model it grew from; its released weights are 1.9B (1.7B) and 0.9B (0.6B).

### Hybrid engine: precision / latency (this fork)

Apple Silicon, Chrome (WebGPU `apple / metal-3`), hybrid backend, 12 frames ≈ 0.96 s of audio, warm repeat:

| talker / predictor / decoder | MB | codes | wave max abs diff | gen ms | decode ms | RTF | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| fp32 / fp32 / fp32 | 1742 | 192/192 | 4.47e-8 | 880 | 72 | 0.97 | reference |
| fp32 / fp32 / fp16 | 1514 | 192/192 | 6.59e-6 | 881 | 61 | 0.99 | usable |
| fp32 / fp16 / fp16 | 1427 | 192/192 | 6.59e-6 | 888 | 57 | 0.99 | usable |
| fp16 / fp32 / fp32 | 1187 | 192/192 | 4.47e-8 | 892 | 60 | 0.98 | usable |
| fp16 / fp32 / fp16 | 959 | 192/192 | 6.59e-6 | 901 | 74 | 0.95 | usable |
| fp16 / fp16 / fp32 | 1100 | 192/192 | 4.47e-8 | 902 | 68 | 0.96 | bit-identical wave |
| **fp16 / fp16 / fp16** | **872** | **192/192** | **6.59e-6** | **900** | **70** | **0.95** | **default** |
| any graph = int8 | 437–1400 | 1–10/192 or 7.5e-3 wave | — | — | 1800–1990 (decoder) | 0.23–0.26 | rejected |

Only 8 of 27 combinations pass both code parity and the 1e-4 waveform tolerance. Quantization here buys download size, not loop speed: generation stays ~880–900 ms for 12 frames. WebGPU is ~15× faster than WASM on the decoder but much slower on the 193-call autoregressive loop, hence the hybrid split. First-audio latency and sustained RTF for long text are still being optimized (see `docs/ROADMAP.md`).

Reproduce with `/matrix.html` (all 27 combos, exports JSON) or `/bench.html` (all golden cases, per-version first-audio/RTF, exports `bench-results.json`). Charts are generated offline with no dependencies:

```bash
bun bench/report.mjs bench-results.json -o report.html
# or from the published matrix:
bun bench/report.mjs quant/matrix-mac-hybrid.json -o report.html
```

Published: [matrix JSON](https://huggingface.co/pylotlight/Libra-TTS/resolve/main/eval/matrix-mac-hybrid.json) · [chart report](https://huggingface.co/pylotlight/Libra-TTS/resolve/main/eval/report.html).

### Model quality (upstream numbers)

| model | parameters | English WER | 10-language average |
|---|---:|---:|---:|
| **Libra TTS** | 0.3B | **1.64%** | **1.77%** |
| Qwen3-TTS 1.7B | 1.9B | 2.74% | 2.75% |
| Qwen3-TTS 0.6B | 0.9B | 3.21% | 2.62% |
| Magpie-357M | 357M | 1.77% | – |
| Kokoro-82M | 82M | 1.80% | – |
| MOSS-TTS-Nano | 100M | 3.06% | 8.83% |
| Soprano-1.1 | 80M | 3.45% | – |
| PocketTTS | 100M | 3.81% | – |
| KittenTTS mini 0.8 | 74M | 4.33% | – |

English: Seed-TTS-eval test-en + LibriSpeech-PC test-clean, 2,215 sentences. Ten languages: the MiniMax multilingual
test set, 100 sentences per language ("–": the model does not cover all ten). Libra vs Qwen3-TTS on the average:
−0.98 points vs 1.7B and −0.85 vs 0.6B (95% CIs exclude zero).

| error % | parameters | en | zh | ja | ko | de | fr | es | it | pt | ru |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Libra TTS** | **0.3B** | 1.07 | 0.98 | 3.84 | 2.08 | **0.50** | **2.74** | **0.60** | **1.00** | **1.07** | **3.85** |
| Qwen3-TTS 1.7B | 1.9B | **0.94** | **0.75** | **3.47** | 4.87 | 2.39 | 4.71 | 1.47 | 2.05 | 2.18 | 4.69 |
| Qwen3-TTS 0.6B | 0.9B | 1.25 | 1.15 | 6.02 | **1.92** | 0.90 | 4.11 | 1.55 | 1.74 | 2.33 | 5.26 |



## Speed

| MacBook Pro, M5 Max | Libra TTS | Qwen3-TTS 0.6B size | Qwen3-TTS 1.7B size |
|---|---:|---:|---:|
| GPU (MLX), one sentence at a time | **7.7x** real time | 5.1x | 3.6x |
| peak memory | **2.0 GB** | 3.8 GB | 5.8 GB |

20 English sentences of 5-25 s, end to end (text in, 24 kHz audio out); all three on the same MLX engine. Long text
is read up to 64 utterances at a time: 15 minutes of audio in 20 seconds (44x real time, 4 GB peak). ONNX Runtime on the
same Mac's CPU: 2.4x real time.

| NVIDIA RTX 3090 (PyTorch, CUDA) | Libra TTS |
|---|---:|
| one sentence at a time (the same 20 sentences) | **8.7x** real time, 2.4 GB of GPU memory |
| long text, 64 utterances at a time | **72x** real time, 3.6 GB |

## How it was made

Libra TTS is distilled from a fine-tuned [Qwen3-TTS-12Hz-1.7B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)
teacher. It has a 14-layer low-rank talker and a 5-layer residual-code predictor (307M parameters) built from the teacher's own
weights through SVD (and then trained on over 9,000 hours of the teacher's speech) and the Qwen3-TTS 12 Hz codec decoder (114M). A final
round of online reinforcement learning (GRPO) on the model's own readings in all 16 languages and lowered its error rate (ten-language average 1.93% to 1.77%).

## License

Apache 2.0
