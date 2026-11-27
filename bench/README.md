# Benchmark / eval harness

Measures **versions** (weights precision, backend, or a finetune's model URLs) on the same golden cases, exports versioned JSON, and generates standalone chart reports.

## 1. Run on the Mac

Versions are defined in `versions.json` (one entry = id, label, weights spec, backend, revision, notes, optional `models` URL overrides). Edit it to add a finetune or a new quant build.

```bash
cd web && bun run dev    # restart after changing vite.config.js
# open http://localhost:5173/bench.html
```

Pick a case (or **All**), click **Run benchmark**, then **Export JSON** → `bench-results.json`. The page shows live bar charts for size, generation, first audio, decode and RTF; green = usable (exact codes + wave within 1e-4), red = lossy.

What is measured per case: session init, first-frame time, first-audio estimate (first frame + 2-frame decode), cold/warm generation, cold/warm 8-frame decode, RTF for 12 frames, code agreement and waveform max abs diff against the committed golden fixtures.

## 2. Generate charts

```bash
bun bench/report.mjs path/to/bench-results.json -o eval/report.html
```

Accepts multiple JSON files (e.g. different hosts or finetunes) and also the older `matrix-hybrid.json` schema:

```bash
bun bench/report.mjs quant/matrix-mac-hybrid.json bench-results.json -o eval/report.html
```

Output is a single offline HTML file with inline SVG charts and a summary table — suitable for attaching to an HF model card. No dependencies.

## 3. Publish

See `docs/HF-PUBLISH.md`.
