# Quantization / shrinking (dev-only)

Baseline ONNX graphs: 1,110 + 175 + 456 MB ≈ **1.74 GB** fp32.

```bash
pip install onnx onnxruntime onnxconverter-common
python quantize.py --input /path/to/Ekam-Libra-TTS --out ./out --mode fp16
python quantize.py --input /path/to/Ekam-Libra-TTS --out ./out --mode int8
```

Expected rough sizes: fp16 ≈ 0.9 GB, INT8 ≈ 0.5 GB. Also worth trying OnnxSlim (graph cleanup) before quantization; Supertonic upstream used it.

**Result (G4, Mac hybrid, 2026-11-27):** ship weights-only fp16 on all three graphs — 872 MB total, 192/192 exact codes, 6.59e-6 waveform diff, gen 900 ms / decode 70 ms / RTF 0.95×. Full 27-combination matrix: `matrix-mac-hybrid.json`. INT8 is rejected: talker 10/192 codes, predictor 5/192, both 1/192; even decoder-only INT8 has 7.5e-3 wave diff and 1.8–2.0 s WebGPU decode (RTF 0.25).

**Do not assume quality parity.** After each conversion:

1. Load the converted graphs in the engine and re-run `poc/golden` code comparison.
2. Run WER/CER on your EN/JA set and a listening check for repeat/skip/robot voice.
3. If INT8 degrades, keep the residual predictor and codec decoder at fp16/fp32 and quantize only the talker.
4. INT4 weight-only (`MatMulNBits`, RTN/GPTQ/AWQ/HQQ) is a later step; likely native/CPU only, not WebGPU.

ORT docs note its optimizer refuses to produce models >2 GB. Libra's largest single graph is 1.11 GB, so convert/optimize per graph rather than merging them.
