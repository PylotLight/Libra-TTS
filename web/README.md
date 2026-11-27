# ORT-web session probe

## Model weights (do NOT put them in the repo)

`vite.config.js` serves `/models/...` from the **Hugging Face cache** or an explicit directory. It picks the newest snapshot under `~/.cache/huggingface/hub/models--Ekam--Libra-TTS/snapshots/` automatically.

```bash
# once, on the Mac — downloads into ~/.cache/huggingface/hub, outside the repo
hf download Ekam/Libra-TTS --include "onnx/*" "config.json"

# or point at any snapshot dir explicitly:
LIBRA_MODEL_DIR=/path/to/models--Ekam--Libra-TTS/snapshots/<sha> bun run dev
```

Startup logs `[libra-probe] model root: ...`. If no HF snapshot exists, it falls back to `public/models/` (legacy; gitignored). Because weights are outside the repo, `git pull` never touches them.

The app defaults to **weights-only fp16** on all three graphs (872 MB total, exact golden codes). Those files are served from `LIBRA_QUANT_DIR` or the repo's parent directory (`../libra-quant/` when the repo is `~/repos/Personal/libra-tts-poc`), not from the HF cache:

```bash
cp -R /path/to/libra-quant ../libra-quant
# or: LIBRA_QUANT_DIR=/absolute/path/to/libra-quant bun run dev
```

Restart the dev server after changing `LIBRA_QUANT_DIR` or pulling a change to `vite.config.js`. Use `/matrix.html` → **Check assets** if sessions fail with `protobuf parsing failed`: all 9 rows must show ONNX magic bytes, not `<!doctype`. `?weights=fp32` selects the HF-cache reference graphs; `?weights=int8` and `?weights=hybrid16-8` are rejected experiments kept for comparison.

## ORT wasm assets

No copying needed. `vite.config.js` streams the ORT wasm modules directly from `node_modules/onnxruntime-web/dist` under `/ortwasm/`, and the page pins absolute URLs to the `asyncify` pair (which the WebGPU bundle imports). Vite is configured with `optimizeDeps.exclude: ['onnxruntime-web']` so it doesn't prebundle the runtime.

If you previously copied files into `web/public/wasm/`, you can delete that folder — it is no longer used.

## Run

```bash
bun install
bun run dev
```

`npm install && npm run dev` works too. Restart the dev server after pulling a change to `vite.config.js`.

WASM is probed first. If a session ever fails with `previous call to 'initWasm()' failed`, **reload the page** before re-running — ORT caches the failed init promise for the page lifetime.

By default both backends are probed in one page load. If WebGPU fails with `std::bad_alloc` (the 1110 MB talker graph competing with the WASM sessions), probe one backend per page: open `http://localhost:5173/?ep=webgpu` or `?ep=wasm`. The adapter line now also reports `maxBufferSize` and `maxStorageBufferBindingSize`, which decide whether a 1 GB model can be uploaded to WebGPU at all.

## Pages

- `/` — session/run probe (gate G1).
- `/engine.html` — golden parity engine (gate G2). It serves `../golden/golden.json` at `/golden.json`, runs the exact upstream sampling + ONNX loop, and reports code agreement and waveform SHA256 per case. Pick `wasm` or `webgpu` and a case, then click **Run parity**.

## What it reports

1. HEAD status for each model file, plus the resolved model root in the dev-server log.
2. HEAD status for the asyncify wasm assets under `/ortwasm/`.
3. WebGPU adapter availability.
4. For each EP: whether the **session was created**, whether a dummy **run** succeeded, init/run timings, input metadata, output finiteness, and the actual error text.

Common causes of failure:

- Model files 404 → check the `[libra-probe] model root` log and `LIBRA_MODEL_DIR`.
- `/ortwasm/...asyncify.mjs` 404 → check the `[libra-probe] wasm source` log; `bun install` must have installed `onnxruntime-web`.
- Vite overlay says the file is in `/public` → you are running an older commit; `git pull` and restart the dev server.
- WebGPU unavailable → the `webgpu` rows fail but `wasm` rows should still pass.
- Unsupported ops or zero-sized tensor issues → session passes, run fails; the error text names the op.

When reporting results, paste the full table and any console warnings — the distinction between SESSION and RUN failures is the key diagnostic.
