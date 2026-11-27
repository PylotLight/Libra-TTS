"""Dev-only: dump deterministic parity fixtures from upstream Libra's ONNX backend.

NOT part of the shipped app. Install upstream (Python is fine on a dev machine):

    pip install "libra-tts[onnx,ja] @ https://github.com/ekambrar100/Libra-TTS/archive/refs/heads/main.zip"

First run downloads ~1.74 GB of ONNX weights via huggingface_hub. Then:

    python dump_golden.py --out golden.json

The JSON contains, for each case: the exact two-channel prompt arrays, seed, frame cap,
the first N generated code frames, and a waveform checksum. A JS/Rust engine should
reproduce the codes for seed 0 exactly; use the checksum only after the codes match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

from libra_tts import LibraTTS
from libra_tts.frontend import language_runs
from libra_tts.prompt import build_prompt

# (language, text) — deliberately covers kanji, counters, digits, and mixed script.
CASES = [
    ("en", "The train was delayed at 4:45 PM on Wed, Apr 3, 2024 due to track maintenance."),
    ("ja", "今日は良い天気ですね。駅で三本の電車を待ちました。"),
    ("ja", "価格は1,234円です。文書を三冊買いました。"),
    ("auto", "Hello、今日は良い日です。Let's go to the station at 9:30."),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="local model dir or HF repo id")
    ap.add_argument("--out", default="golden.json")
    ap.add_argument("--voice", default="nina")
    ap.add_argument("--frames", type=int, default=12, help="max frames to generate per utterance")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tts = LibraTTS(model=args.model, backend="onnx")
    s = tts.cfg.sampling
    style = tts.cfg.style_text(None, None)
    style_ids = tts.tok.encode_style(style) if style else None

    out = {
        "source": "Ekam/Libra-TTS onnx backend",
        "config": {
            "sample_rate": tts.cfg.sample_rate,
            "frame_rate": tts.cfg.frame_rate,
            "num_groups": tts.cfg.num_groups,
            "codebook_size": tts.cfg.codebook_size,
            "suppressed": list(tts.cfg.suppressed),
            "eos": tts.cfg.codec_ids["eos"],
            "sampling": {
                "temperature": s.temperature,
                "top_k": s.top_k,
                "repetition_penalty": s.repetition_penalty,
                "min_new_frames": s.min_new_frames,
                "sub_temperature": s.sub_temperature,
                "sub_top_k": s.sub_top_k,
            },
        },
        "voice": args.voice,
        "cases": [],
    }

    for i, (lang, text) in enumerate(CASES):
        runs = language_runs(text) if lang == "auto" else [(lang, text)]
        for lg, part in runs:
            utterances = tts.front.utterances(part, lg)
            for u in utterances:
                ids = tts.front.encode(u, lg)
                prompt = build_prompt(tts.cfg, ids, args.voice, lg, style_ids)
                cps = tts.cfg.language(lg)["chars_per_second"]
                cap = min(tts.cfg.max_frames, int(len(u) / cps * tts.cfg.frame_rate * 2.5) + 75)
                seed = (args.seed * 1000003 + 7919 * i) & 0x7FFFFFFF

                codes = tts.backend.generate(prompt, seed, min(cap, args.frames), s)
                wave = tts.backend.decode(codes[:8]) if len(codes) else np.zeros(0, np.float32)

                out["cases"].append({
                    "index": i,
                    "text": text,
                    "lang": lg,
                    "utterance": u,
                    "seed": seed,
                    "cap": cap,
                    "prompt": {
                        "text_ids": prompt.text_ids.astype(int).tolist(),
                        "text_mask": prompt.text_mask.astype(int).tolist(),
                        "codec_ids": prompt.codec_ids.astype(int).tolist(),
                        "codec_mask": prompt.codec_mask.astype(int).tolist(),
                    },
                    "codes": codes.astype(int).tolist(),  # [T, 16]
                    "wave_first_1024": np.asarray(wave[:1024], np.float32).tolist(),
                    "wave_sha256": hashlib.sha256(np.asarray(wave, "<f4").tobytes()).hexdigest(),
                })

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"wrote {args.out}: {len(out['cases'])} utterance(s)")
    print("head:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
