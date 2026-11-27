# Quantization / shrinking (dev-only)

Baseline ONNX graphs: 1,110 + 175 + 456 MB ≈ **1.74 GB** fp32.

```bash
pip install onnx onnxruntime onnxconverter-common
python quantize.py --input /path/to/Ekam-Libra-TTS --out ./out --mode fp16
```

Expected rough size: fp16 ≈ 0.9 GB. Also worth trying OnnxSlim (graph cleanup) before quantization; Supertonic upstream used it. INT8 experiments live in `int8_experiments.py` and their outcome is recorded in `INT8-INVESTIGATION.md`.

**Result (G4, Mac hybrid, 2026-11-27):** ship weights-only fp16 on all three graphs — 872 MB total, 192/192 exact codes, 6.59e-6 waveform diff, gen 900 ms / decode 70 ms / RTF 0.95×. Historical 27-combination matrix: `matrix-mac-hybrid.json`. INT8 was investigated (per-channel, logits-excluded, dequant-to-fp32, decoder-only) and removed — see `INT8-INVESTIGATION.md`.

**Do not assume quality parity.** After each conversion:

1. Load the converted graphs in the engine and re-run `golden` code comparison.
2. Run WER/CER on your EN/JA set and a listening check for repeat/skip/robot voice.
3. If a future quantization degrades quality, keep the residual predictor and codec decoder at higher precision and measure waveform SNR and WER — code parity alone was insufficient for INT8.
4. INT4 weight-only (`MatMulNBits`, RTN/GPTQ/AWQ/HQQ) is a later step; likely native/CPU only, not WebGPU.

ORT docs note its optimizer refuses to produce models >2 GB. Libra's largest single graph is 1.11 GB, so convert/optimize per graph rather than merging them.
