"""Dev-only experiments: better INT8 variants for Libra's ONNX graphs.

Variants:
  int8-pc      per-channel dynamic quantization (one scale per output channel)
  int8-pc-nohead   same, but keep the logits MatMul in fp32
  int8-w       weights-only INT8 with per-channel DequantizeLinear back to fp32
               (small file, but ordinary fp32 kernels at runtime)

Output files keep the .int8.onnx suffix so scripts/parity-node.mjs can load them
from a LIBRA_QUANT_DIR whose `int8/` folder points at the variant.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

MIN_BYTES = 64 * 1024
HEADS = {"talker": "/head/MatMul", "predictor": "/MatMul_2"}


def dynamic(src: Path, dst: Path, per_channel: bool, exclude: list[str]) -> None:
    quantize_dynamic(
        str(src), str(dst),
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        reduce_range=False,
        nodes_to_exclude=exclude,
    )


def weights_only(src: Path, dst: Path) -> None:
    """Store large weights as int8 + per-channel scale, dequantize to fp32 in-graph.

    Same idea as the fp16 build: keep every operator's type unchanged so ORT-web
    does not need integer kernels. Only the initializers shrink.
    """
    model = onnx.load(str(src))
    graph = model.graph
    input_names = {i.name for i in graph.input}
    new_inits = []
    deqs = []
    for init in list(graph.initializer):
        if init.data_type != TensorProto.FLOAT or len(init.raw_data) < MIN_BYTES:
            continue
        values = numpy_helper.to_array(init)
        # Per-output-channel: a 1D scale with axis=0. ORT requires a 1D scale for
        # per-axis DQ; a 2D [out,1] scale is rejected at run time.
        maxv = (np.max(np.abs(values), axis=tuple(range(1, values.ndim)))
                if values.ndim >= 2 else np.array(np.max(np.abs(values))))
        scale = (np.atleast_1d(maxv) / 127.0).astype(np.float32)
        scale = np.where(scale == 0, np.float32(1e-12), scale)
        broadcast = scale.reshape((-1,) + (1,) * (values.ndim - 1))
        q = np.clip(np.round(values / broadcast), -127, 127).astype(np.int8)
        zp = np.zeros(scale.shape, dtype=np.int8)

        name = init.name
        q_name, s_name, z_name, d_name = name, f"{name}_scale", f"{name}_zp", f"{name}_deq"
        new_inits.extend([
            numpy_helper.from_array(q, q_name),
            numpy_helper.from_array(scale, s_name),
            numpy_helper.from_array(zp, z_name),
        ])
        deqs.append(helper.make_node("DequantizeLinear", [q_name, s_name, z_name], [d_name], axis=0))
        for node in graph.node:
            for i, inp in enumerate(node.input):
                if inp == name:
                    node.input[i] = d_name

    # Proto repeated fields do not support slice assignment; delete by index.
    replaced = {i.name for i in new_inits if i.data_type == TensorProto.INT8}
    for field in (graph.initializer, graph.input):
        for i in reversed(range(len(field))):
            if field[i].name in replaced:
                del field[i]
    graph.initializer.extend(new_inits)
    for node in reversed(deqs):
        graph.node.insert(0, node)
    onnx.save(model, str(dst))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", required=True, choices=["int8-pc", "int8-pc-nohead", "int8-w"])
    ap.add_argument("--graphs", nargs="+", default=["talker", "predictor", "decoder"])
    args = ap.parse_args()

    src_dir = Path(args.input) / "onnx"
    out_dir = Path(args.out) / "int8"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.graphs:
        src = src_dir / f"{name}.onnx"
        dst = out_dir / f"{name}.int8.onnx"
        if args.mode == "int8-pc":
            dynamic(src, dst, True, [])
        elif args.mode == "int8-pc-nohead":
            head = HEADS.get(name)
            dynamic(src, dst, True, [head] if head else [])
        else:
            weights_only(src, dst)
        print(f"[{args.mode}] {name}: {src.stat().st_size/1e6:.0f} -> {dst.stat().st_size/1e6:.0f} MB")
    total = sum((out_dir / f"{g}.int8.onnx").stat().st_size for g in args.graphs)
    print(f"total {total/1e6:.0f} MB")


if __name__ == "__main__":
    main()
