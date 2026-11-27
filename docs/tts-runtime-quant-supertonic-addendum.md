# Addendum: Rust embedding, WebGPU vs WASM, quantization, Supertonic 3

Follow-up to `libra-tts-macos-research-plan.md`. Verified 2026-11-26 against the live repos/cards.

---

## 1. "Rust or whatever easier to embed than Python" — options ranked

| Option | What it is | macOS GPU | Embed into Electron | Work needed for Libra |
|---|---|---|---|---|
| **tract** (Rust) | ONNX/NNEF inference engine; Apple **Metal** runtime, CPU SIMD, WASM; has *pulsification* for streaming models | ✅ Metal | Native addon (napi-rs) or small sidecar binary | Load the 3 ONNX graphs; loop + sampling in Rust; validate ops |
| **`ort`** (Rust) | Rust wrapper around ONNX Runtime 1.31, hardware EPs, also pure-Rust backends | via ORT EPs (verify CoreML on mac) | Native addon or sidecar | Same 3 graphs; less code than tract if ORT works |
| **onnxruntime-node** (JS) | N-API binding shipped by Microsoft; no Python, no Rust | CPU in prebuilt (CoreML unverified) | Runs directly in main/utility process | Port frontend/sampling/loop to TS; easiest path |
| **candle** (Rust) | PyTorch-like Rust ML; safetensors, quantized llama.cpp types, WASM | documented backends: CPU+Accelerate, CUDA, WASM — **no Metal listed** | Native addon | Port model code from Python to Rust; loses MLX GPU edge |
| **MLX Swift helper** | Native Swift on Apple GPU, ~1 GB bf16 weights | ✅ best measured perf | Bundled helper + IPC | Port ~21 KB `mlx_backend.py` to Swift |

Practical read:

- **Fastest to a no-Python app:** `onnxruntime-node` in an Electron utility process (or `onnxruntime-web` WASM in a worker). No native build chain.
- **Best "Rust library you can embed anywhere" answer:** `tract` — it has an explicit Apple Metal runtime and first-class streaming/pulsification, and its "translate once, ship tiny runtime" workflow (ONNX → NNEF at build time) is a good fit for shipping Libra's fixed graphs. `ort` is the lower-effort alternative if you want to stay on ORT operators/EPs.
- **Candle is not the Mac GPU answer** — its documented backends are CPU/Accelerate, CUDA and WASM. It is attractive for a pure-Rust CPU/WASM build, not for beating MLX.
- Any native route still needs `napi-rs`/Node-API glue (or a spawned binary with stdio/socket IPC), plus code signing/notarization and arm64/x86_64 builds. It is very doable, but it's more pipeline work than a JS-only engine.

Supertonic's upstream repo already ships **Rust, Node.js, Web (WebGPU/WASM), Swift, C++, C#, Go, Java, Flutter** examples — proof that this class of model embeds cleanly without Python.

---

## 2. WebGPU vs WASM for these graphs

| | **WebGPU** | **WASM (SIMD/threads)** |
|---|---|---|
| Where it runs | Renderer / renderer worker only (`navigator.gpu`) | Renderer worker, main, utility process, Node |
| GPU | Apple GPU via Metal | none |
| Operator coverage | Limited; unsupported ops fall back to CPU with stalls | effectively ORT CPU coverage |
| Datatype | fp32-centric (fp16/int8 support must be validated per version) | fp32/fp16/int8 all available |
| Memory | model + KV buffers on GPU; 1.74 GB fp32 Libra is a real budget | system RAM; 1.74 GB load is fine but slow to start |
| Performance on Libra | promising for the big talker matmuls; 16 predictor calls/frame still sync-bound | native ORT CPU is 2.4× RT; WASM will be slower — likely too slow for interactive first-audio |
| Performance on Supertonic | optional; 398 MB small graphs | native CPU RTF 0.172; WASM plausibly acceptable |
| Packaging | pure JS, no native binary | pure JS + ~1–2 MB wasm |

**Recommendation:** for **Libra**, try WebGPU first (it is the only in-process path with a chance at low latency), keep WASM as correctness fallback and auto-fallback when WebGPU is unavailable. For **Supertonic**, start with WASM/ORT-web or `onnxruntime-node` — it's already fast enough on CPU and avoids WebGPU op risk. A native Rust/MLX engine beats both when you need guaranteed low latency and can accept a signed helper/addon.

One constraint to remember: WebGPU lives in the renderer, so the engine runs in a Web Worker and streams PCM to main via IPC/preload; a native addon can live in the main/utility process.

---

## 3. Quantization / shrinking for TTS — yes, it's a real lever

What's actually available and applicable:

1. **fp32 → fp16 conversion** — ~2× smaller with usually negligible quality loss. Libra ONNX 1.74 GB → ~0.9 GB; keep the codec decoder head in fp32 if needed. Validate WebGPU fp16 kernel support per ORT version; on WASM/native it's straightforward.
2. **INT8 post-training quantization** — ORT supports dynamic (recommended for transformer/RNN-like graphs — Libra talker/predictor) and static/calibrated (CNN-like decoder/vocoder) in QDQ S8S8 format; QAT only if accuracy drops too much. Expect Libra ONNX ~0.5 GB. Risk: top-k/Gumbel sampling on residual-code logits is sensitive; measure WER/CER and speaker similarity, and consider leaving the residual predictor and codec head unquantized.
3. **INT4 weight-only (MatMulNBits / GatherBlockQuantized; RTN, GPTQ, HQQ, AWQ)** — ORT supports weight-only 4-bit MatMul/Gather. Best for the 1.1 GB talker; likely native CPU only, not WebGPU initially. Could bring Libra toward ~0.3–0.4 GB.
4. **Graph slimming** — OnnxSlim / ORT graph optimizations (constant folding, op fusion). Supertonic upstream already published OnnxSlim-optimized models. ORT docs note its optimizer refuses to output models >2 GB — Libra's individual graphs (1.11 GB max) are under that, so optimize per-graph.
5. **Distillation / low-rank pruning** — the biggest structural lever, but needs training data. Libra is *already* the product of SVD compression + distillation from Qwen3-TTS-1.7B; repeating that is a research project, not a conversion step.
6. **Community proof:** `supertonic-mnn` ships Supertonic v3 in fp32/fp16/int8 MNN format and reports RTF ≈0.07 on CPU — quantization plus an efficient runtime can be a large win for flow-based TTS too.

Practical order for Libra: fp16 first (cheap, safe), then INT8 on talker while keeping predictor/decoder higher precision, measure quality; only then try INT4 weight-only for the talker. Don't bundle 1.74 GB fp32 if the target is an Electron app.

---

## 4. Supertonic 3 comparison (verified)

| | **Libra-TTS** | **Supertonic 3** |
|---|---|---|
| License | **Apache 2.0** (code + weights) | Code **MIT**; weights **BigScience OpenRAIL-M** (use-based restrictions, must be passed to users; attribution + license copy required) |
| Status | Brand new (2026-11-19), 1 author, unstable | Released 2026-04/05, **archived July 2026** — stable API, no support/updates |
| Params | ~307M (0.3B) | ~99M |
| Download size | 1.74 GB ONNX fp32 / 0.99 GB MLX bf16 | **398 MB ONNX** (256 MB vector estimator + 101 MB vocoder + 36 MB text encoder + 3.7 MB duration predictor) |
| Languages | 16 incl. Japanese | 31 incl. Japanese; `lang="na"` language-agnostic mode |
| Voices / cloning | 8 preset voices, 12 styles, 22 tags; **no cloning** | 10 preset styles (F1–F5, M1–M5), 10 expression tags; **no official open-weight cloning** (Voice Builder service ended) |
| Audio | 24 kHz | 44.1 kHz, 16-bit WAV |
| Architecture | autoregressive 12.5 Hz multi-codebook LM (16 codes/frame) + codec decoder | non-autoregressive: text encoder + duration predictor + flow-matching vector estimator + vocoder |
| Speed (self-reported) | 7.7× RT on M5 Max MLX (2.0 GB peak); ONNX CPU 2.4× RT; long text 44× batched | CPU mean **RTF 0.172** (~5.8× RT), **2.0 GiB peak** (upstream benchmark chart) |
| Reading accuracy (self-reported, **different benchmarks**) | en WER 1.64%, 10-lang avg 1.77%, ja WER 3.84% | en WER 2.06%, ja **CER** 4.61%, ko CER 3.26% on MiniMax-MLS (21 languages listed) |
| Embedding ecosystem | Python only upstream | Rust, Node.js, Web(WebGPU/WASM), Swift/iOS, C++, C#, Go, Java, Flutter, Python examples |
| Quantized variants | none published | community MNN fp32/fp16/int8 builds (RTF ≈0.07 CPU) |
| Japanese G2P | pyopenjtalk needed for kanji readings | built-in multilingual text handling (upstream showcases numbers/currencies/units) |

Speed/quality numbers are each project's own benchmark; **do not treat them as head-to-head**. Japanese WER vs CER is not comparable.

**What each gives you:**
- Supertonic: a small, CPU-fast, multi-runtime, flow-based TTS with 31 languages and 44.1 kHz out — almost all the embedding work is already done. Cost: OpenRAIL-M with flow-down use restrictions (not a plain permissive license), archived upstream, weaker self-reported accuracy than Libra, and cloning is only via a now-discontinued hosted service.
- Libra: the best self-reported accuracy, a clean Apache 2.0 license, native Apple GPU path, and a tiny 0.3B model — but an immature ecosystem, no JS/Rust binding, 1.74 GB fp32 ONNX, and an autoregressive loop with 16 predictor calls/frame that is the latency hot path.

---

## 5. Where to spend effort — recommendation

**Gate 0 (legal, decide first): can your app ship OpenRAIL-M weights and pass its use-based restrictions to end users?**
- If **no** → Libra is the only viable base. Fund the Rust/tract or MLX Swift engine, fp16/int8 conversion, and JA G2P work. Budget several weeks; the existing plan applies unchanged, with tract/`ort` as the preferred Rust binding.
- If **yes** → put the main effort into **Supertonic 3**, not Libra. It is already 398 MB, CPU-fast, non-autoregressive (latency is predictable — no 16-step sampling loop), ships a Node.js + Web WebGPU/WASM + Rust example, and has 31 languages. The work is mostly packaging: turn the upstream `nodejs/` or `web/` example into an Electron utility-process/worker engine with streaming PCM, IPC, cancel, first-launch download, and a signed native option if needed. Keep Libra as an Apache-2.0 quality benchmark and a fallback if the license review fails.

Do **not** split deep engine work across both. If you want both voices, ship Supertonic first and add Libra later only if the quality difference is audible on your JA/EN test set.

**Highest-value improvements by model:**
- Supertonic: Electron wrapper + streaming playback, voice-style presets UI, optional int8 (MNN-style) build, longer-form stability checks (repeat/skip).
- Libra: WebGPU validation of the 3 ONNX graphs, fp16/int8 checkpoints, streaming interleaved decode + prefix KV cache, pure-JS JA G2P, Rust/Node binding.

---

## Sources
- Supertonic 3 card: https://huggingface.co/Supertone/supertonic-3 and file sizes via `.../api/models/Supertone/supertonic-3?blobs=true`
- Supertonic archived repo (Rust/Node/Web/Swift examples, benchmarks, WER table): https://github.com/supertone-oss-archive/supertonic
- OpenRAIL-M text: https://huggingface.co/Supertone/supertonic-3/raw/main/LICENSE
- Supertonic MNN (fp32/fp16/int8, RTF 0.07): https://github.com/vra/supertonic-mnn
- ONNX Runtime quantization docs: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- tract (Rust ONNX + Metal + pulsification): https://github.com/sonos/tract
- `ort` Rust ONNX Runtime bindings: https://github.com/pykeio/ort
- candle (Rust ML, CPU/Accelerate/CUDA/WASM): https://github.com/huggingface/candle
