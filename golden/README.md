# Golden parity fixtures (dev-only)

Python is used here **only as the reference implementation**, never in the app.

```bash
pip install "libra-tts[onnx,ja] @ https://github.com/ekambrar100/Libra-TTS/archive/refs/heads/main.zip"
python dump_golden.py --out golden.json
```

Outputs `golden.json` with, per utterance:

- `prompt`: the exact text/codec id arrays and masks that go into `talker.onnx`
- `seed`, `cap`: generation inputs
- `codes`: first N frames, each with 16 residual codes
- `wave_first_1024` / `wave_sha256`: decoded audio check

Use this in gate G2 (`docs/VALIDATION.md`): your JS/Rust engine must reproduce the codes for seed 0 exactly. The seeded sampling in upstream is integer/float32-sensitive (`Math.imul`, `Math.fround` in JS); a small mismatch there diverges all frames.

Do not commit generated `golden.json` if it gets large; it is ignored by git.
