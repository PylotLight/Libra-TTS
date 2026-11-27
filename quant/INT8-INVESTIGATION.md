# INT8 investigation (dev-only, 2026-11-27)

**Result: no INT8 build is published.** The earlier 437 MB build was removed from Hugging Face after further testing. All numbers below are headless ORT-web WASM, case #0 unless noted.

| Variant | Size | Codes | Wave max abs diff | SNR vs golden | Gen ms | Decode 8f ms |
|---|---:|---:|---:|---:|---:|---:|
| fp16 (reference build) | 872 MB | 192/192 | 6.6e-6 | 58.2 dB | 2486 | 1046 |
| original per-tensor dynamic QInt8 | 437 MB | 1/192 | 5.6e-3 | — | 2438 | 2990 |
| per-channel dynamic QInt8 | 440 MB | 1/192 | 5.8e-3 | — | 2507 | 2972 |
| per-channel, logits MatMul kept fp32 | 459 MB | 1/192 | 5.8e-3 | — | 2549 | 3042 |
| per-channel weights-only I8 + `DequantizeLinear(axis=0)` back to fp32 | 440 MB | 39/192 | 6.6e-3 | — | 5861 | 1083 |
| decoder-only per-channel dequant (fp16 loop) | 421 MB | 192/192 | 6.0e-4 | 21.6 dB | 2513 | 1118 |
| decoder-only per-channel dynamic (fp16 loop) | 421 MB | 192/192 | 5.1e-3 | — | 2510 | 3071 |

## Why it fails

- **The loop is sampling-chaotic.** INT8 shifts logits enough to flip an early code; one wrong code cascades through the KV cache, so 1/192 codes means completely different audio. Per-channel scales and keeping the logits head in fp32 did not help.
- **The dequantize variant avoids integer kernels** (decode back to ~1.1 s like fp16) but adds a `DequantizeLinear` node per weight tensor, making generation 2.4× slower — and still only 39/192 codes.
- **Decoder-only INT8 keeps the codes** (the loop stays fp16) but the waveform is 21.6 dB SNR versus 58.2 dB for fp16 — audible degradation. Dynamic INT8 on the decoder is both worse and ~3× slower on WebGPU.

## Cross-checks on Hugging Face

- `idle-intelligence/pocket-tts-int8` ships per-output-channel I8 with BF16 scales, dequantized at load time in a Candle/WASM engine — a browser-friendly design, but it still does not solve the code-parity problem here.
- `REALBITS/MOSS-TTS-Nano-100M-ONNX-int8` quantizes the language model and explicitly **rolls back INT8 on the codec**, reporting 2× slowdown for Conv-only quantization with negligible size win — the same decoder result we measured.
- `sivasub987/Qwen3-TTS-0.6B-ONNX-INT8` uses dynamic INT8 with ORT's CPU provider, not WebGPU; our slowdown is web-runtime specific.

## Reproduce

`int8_experiments.py` generates the three alternative conversions into `LIBRA_QUANT_DIR/variants/<mode>/`. `scripts/int8-wave.mjs` reports waveform SNR. Note: `parity-node.mjs` originally treated a bare `WEIGHTS_SPEC=int8` as fp32 (only `graph=level` pairs were parsed); this was fixed, and the early "all INT8 variants pass" results were invalid.

**Conclusion:** fp16 is the only supported quantization. Keep INT8 out of the shipped build and out of the HF repo. Further work would need block-wise/GPTQ-style quantization with a WER/listening study, not code parity — a separate project.
