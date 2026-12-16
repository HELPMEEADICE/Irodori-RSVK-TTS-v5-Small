"""Offline test of possible BF16 reduction orders on an observed projection.

These are arithmetic hypotheses, not an instruction trace or an inference path.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 32767 + ((u >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def rtz(x):
    rounded = x.astype(np.float32)
    return np.where(abs(rounded) > abs(x), np.nextafter(rounded, np.float32(0)), rounded)


def simulate(x, w, row, col, group, lanes, bias=None):
    # BF16 products for these captures are exact in FP32. Align each group
    # and the incoming accumulator to their largest exponent. Vary the number
    # of independent FP32 accumulators, then merge and round once to BF16.
    sums = np.zeros((lanes, len(row)), dtype=np.float32)
    for i in range(0, x.shape[1], group):
        v = x[row, i:i + group] * w[col, i:i + group]
        lane = (i // group) % lanes
        previous = sums[lane]
        e = np.frexp(np.maximum(abs(v).max(axis=1), abs(previous)))[1]
        scale = np.ldexp(1., 26 - e)
        partial = np.trunc(v * scale[:, None]).sum(axis=1) + np.trunc(previous * scale)
        sums[lane] = rtz(partial / scale)
    z = sums.sum(axis=0)
    return bf16(z if bias is None else z + bias[col])


def audit_prefix(args, model):
    m = json.loads((args.golden / "manifest.json").read_text("utf8"))
    if m["precision"] != "bf16":
        raise ValueError("expected BF16 continuation trace")

    def read(name, width):
        key = "prefix_" + name + "_0"
        values = np.fromfile(args.golden / (key + ".f32"), "<f4")
        if hashlib.sha256(values).hexdigest() != m["tensors"][key]["sha256"]:
            raise ValueError(f"corrupt {key}")
        return values.reshape(-1, width)

    for layer in (("w2",) if args.w2 else ("w1", "w3", "w2")):
        key = f"prefix_encoder.blocks.0.mlp.{layer}.weight"
        w = model.get_tensor(key).bfloat16().float().numpy()
        n, k = w.shape
        x = read("swiglu" if layer == "w2" else "mlp_norm", k)
        if args.w2:
            expected = np.fromfile(args.w2, "<f4").reshape(-1, n)
            x = x[:len(expected)]
        else:
            expected = read(layer, n)
        if (not len(x) or len(x) != len(expected) or not np.isfinite(expected).all()
                or np.any(expected.view(np.uint32) & 0xffff)):
            raise ValueError("expected one BF16 output row per input row")
        row, col = np.divmod(np.arange(expected.size), n)
        errors = {}
        for width in (args.widths if layer == "w2" else [0]):
            partial = np.zeros(len(row), dtype="f")
            step = width or k
            for start in range(0, k, step):
                part = slice(start, start + step)
                partial += simulate(x[:, part], w[:, part], row, col, 16, 1)
            errors[width] = int(np.count_nonzero(bf16(partial).view(np.uint32) != expected.ravel().view(np.uint32)))
        print(layer, expected.size, "items, differences by K interval", errors)
        if args.export_weights:
            with (args.golden / f"prefix_{layer}_weight_0.f32").open("xb") as out:
                w.tofile(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--golden", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rust", type=Path)
    mode.add_argument("--prefix", action="store_true", help="audit prefix MLP instead of comparing a Rust trace")
    p.add_argument("--widths", type=int, nargs="+", default=(0, 256), help="W2 split intervals, 0 for unsplit")
    p.add_argument("--w2", type=Path, help="audit alternative W2 output from probe_dit.py --prefix")
    p.add_argument("--export-weights", action="store_true", help="write W1/W2/W3 fixtures for GPU tests")
    p.add_argument("--input", default="text_attn_norm_0")
    p.add_argument("--input-root", type=Path, help="separate directory containing the Python input")
    p.add_argument("--output", default="text_qkv_0")
    p.add_argument("--weight", default="pretrained_text_backbone.backbone.layers.0.attn.Wqkv.weight")
    p.add_argument("--bias", help="optional BF16 bias added in FP32 after the projection")
    p.add_argument("--all", action="store_true", help="include equal outputs as a separate cross-check")
    args = p.parse_args()
    if any(x < 0 or x % 16 for x in args.widths) or ((args.w2 or args.export_weights) and not args.prefix):
        p.error("use nonnegative multiples of 16 for widths and --prefix for W2 or export")
    if args.export_weights and args.golden.resolve().is_relative_to(args.models.resolve()):
        p.error("export only outside the model tree")
    from safetensors import safe_open
    with safe_open(args.models / "Irodori-TTS-v5-Small/model.safetensors", framework="pt", device="cpu") as model:
        if args.prefix:
            return audit_prefix(args, model)
        w = model.get_tensor(args.weight).bfloat16().float().numpy()
        b = model.get_tensor(args.bias).bfloat16().float().numpy() if args.bias else None
    n, k = w.shape
    if k % 32:
        p.error("expected input width divisible by 32")

    def load(root, name, width):
        x = np.fromfile(root / f"{name}.f32", "<f4").reshape(-1, width)
        if not np.isfinite(x).all() or np.any(x.view(np.uint32) & 0xffff):
            raise ValueError(f"expected finite BF16 values in {name}")
        return x

    x = load(args.input_root or args.golden, args.input, k)
    if not np.array_equal(x.view(np.uint32), load(args.rust, args.input, k).view(np.uint32)):
        # A single-step replay records the pre-injection state on disk. Only
        # accept a mismatch when its injection report proves the source digest.
        path = args.rust / "report.json"
        report = json.loads(path.read_text("utf8")) if path.exists() else {}
        if (report.get("injected") != args.input or
                report["pairs"][args.input]["reference"]["sha256"] != hashlib.sha256(x).hexdigest()):
            p.error("different inputs, isolate this projection first")
    ref = load(args.golden, args.output, n)
    rust = load(args.rust, args.output, n)
    if ref.shape != rust.shape or len(ref) != len(x):
        p.error("input and output shapes do not match")
    mask = ref.view(np.uint32) != rust.view(np.uint32)
    ids = np.arange(ref.size) if args.all else np.flatnonzero(mask)
    print(f"Different {mask.sum()} / {mask.size}. Checked {len(ids)}.")
    for group, lanes in ((8, 1), (16, 1), (16, 2)):
        matched = [0, 0]
        for start in range(0, len(ids), 16384):
            row, col = np.divmod(ids[start:start + 16384], n)
            y = simulate(x, w, row, col, group, lanes, b)
            for j, expected in enumerate((ref, rust)):
                matched[j] += int(np.count_nonzero(y.view(np.uint32) == expected[row, col].view(np.uint32)))
        print(f"K{group} lanes={lanes} matches python={matched[0]}, rust={matched[1]}")


if __name__ == "__main__":
    main()
