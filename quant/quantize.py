"""Dev-only: convert Libra's fp32 ONNX graphs to fp16 (weights only) or INT8.

NOT part of the shipped app. Install conversion tools on a dev machine:

    uv pip install onnx onnxruntime onnxconverter-common

Usage:

    python quantize.py --input /path/to/Ekam-Libra-TTS --out ./quantized --mode fp16
    python quantize.py --input /path/to/Ekam-Libra-TTS --out ./quantized --mode int8

fp16 mode stores the large weight initializers as float16 and inserts a Cast back to
float32 at every consumer. That halves the download (~1.74 GB -> ~0.87 GB) while
keeping the graph's op types untouched — whole-graph fp16 conversion produced
invalid mixed-type Mul/Range nodes in ORT-web. The Cast can be fused away by a
future WebGPU-specific pass; until then this is a size optimisation, not a speed one.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

GRAPHS = ["talker", "predictor", "decoder"]
MIN_BYTES = 64 * 1024  # only bother with real weights, not biases/constants


def fp16(src: Path, dst: Path) -> None:
    model = onnx.load(str(src))
    graph = model.graph

    # Remove large fp32 initializers from the graph input list if present, so their
    # type change does not conflict with the declared graph input type.
    input_names = {i.name for i in graph.input}
    for init in list(graph.initializer):
        if init.data_type != TensorProto.FLOAT or len(init.raw_data) < MIN_BYTES:
            continue
        if init.name in input_names:
            graph.input[:] = [i for i in graph.input if i.name != init.name]

    casts: dict[str, str] = {}
    for init in list(graph.initializer):
        if init.data_type != TensorProto.FLOAT or len(init.raw_data) < MIN_BYTES:
            continue
        values = numpy_helper.to_array(init)
        small = numpy_helper.from_array(values.astype(np.float16), init.name)
        init.CopyFrom(small)
        casts[init.name] = f"{init.name}_fp32"

    if casts:
        for node in graph.node:
            for i, name in enumerate(node.input):
                if name in casts:
                    node.input[i] = casts[name]
        for name, out in casts.items():
            graph.node.insert(0, helper.make_node("Cast", [name], [out], to=TensorProto.FLOAT))

    onnx.save(model, str(dst))


def int8(src: Path, dst: Path) -> None:
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, per_channel=False, reduce_range=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="model dir containing onnx/*.onnx")
    ap.add_argument("--out", required=True, help="output dir")
    ap.add_argument("--mode", choices=["fp16", "int8"], required=True)
    ap.add_argument("--graphs", nargs="+", default=GRAPHS)
    args = ap.parse_args()

    src_dir = Path(args.input) / "onnx"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in args.graphs:
        src = src_dir / f"{name}.onnx"
        dst = out_dir / f"{name}.{args.mode}.onnx"
        if not src.exists():
            raise SystemExit(f"missing {src}")
        print(f"[{args.mode}] {name}: {src.stat().st_size / 1e6:.0f} MB -> ", end="", flush=True)
        (fp16 if args.mode == "fp16" else int8)(src, dst)
        print(f"{dst.stat().st_size / 1e6:.0f} MB  {dst}")

    total = sum((out_dir / f"{g}.{args.mode}.onnx").stat().st_size for g in args.graphs)
    print(f"total: {total / 1e6:.0f} MB (baseline fp32: ~1741 MB)")


if __name__ == "__main__":
    main()
