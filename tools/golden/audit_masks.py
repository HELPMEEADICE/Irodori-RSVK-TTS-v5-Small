"""Audit observed condition masks and compare full vs compact continuation SDPA on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np


def read(root, key, manifest=None):
    a = np.fromfile(root / (key + ".f32"), dtype="<f4")
    if not len(a) or not np.isfinite(a).all():
        raise ValueError(f"empty or nonfinite {key}")
    if manifest is not None and hashlib.sha256(a).hexdigest() != manifest["tensors"][key]["sha256"]:
        raise ValueError(f"corrupt {key}")
    return a


def differences(a, b):
    if a.shape != b.shape:
        raise ValueError(f"different shapes {a.shape} vs {b.shape}")
    return int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))


def mask(a):
    if not np.isin(a, (0, 1)).all():
        raise ValueError("nonbinary mask")
    return a.astype(bool)


def load(root):
    return json.loads((root / "manifest.json").read_text("utf8"))


def layout(path):
    m = load(path)
    frames = read(path, "noise", m).reshape(-1, 32).shape[0]
    segments = [np.ones(frames, dtype=bool)]
    for key in ("text", "speaker", "voice", "style", "prefix"):
        part = mask(read(path, key + "_mask", m))
        if (part[1:] & ~part[:-1]).any():
            raise ValueError(f"non-prefix {key} mask")
        segments.append(part)
    print(path.name, *(f"{a.sum()}/{a.size}" for a in segments), "total", sum(map(len, segments)))
    return np.concatenate(segments)


def audit(args):
    m = load(args.rf)
    if m["step"] != 0 or m["blocks"] != 12 or m["precision"] != "bf16":
        raise ValueError("expected a complete BF16 first-step capture")
    observed = layout(args.full) if args.full else None
    dense_errors = compact_errors = total = 0
    rust_dense = rust_compact = 0
    aligned = []
    if args.injected:
        names = re.findall(r"^injected (\S+) ", (args.rust / "trace.log").read_text("utf8"), re.M)
        expected = ["prefix", *(f"attn_{key}_{i}" for i in range(12) for key in "qkv")]
        if sorted(names) != sorted(expected):
            raise ValueError("expected the prefix and all 36 Q/K/V inputs")
        read(args.rust / "feed", "prefix", m)
    print("layer values dense_diff compact_diff pre_injection_qkv_diff rust_vs_dense rust_vs_compact")
    for i in range(12):
        valid = mask(read(args.rf, f"attn_valid_{i}", m))
        if observed is not None and not np.array_equal(observed, valid):
            raise ValueError("unexpected key layout")
        if i == 0:
            print("masked indices", np.flatnonzero(~valid).tolist())
        observed = valid
        y, dense, compact = (read(args.rf, f"attn_{name}_{i}", m) for name in ("y", "dense_y", "compact_y"))
        a, b = differences(y, dense), differences(y, compact)
        total += y.size
        dense_errors += a
        compact_errors += b
        row = [i, y.size, a, b]
        if args.rust:
            delta = 0
            for name in "qkv":
                key = f"attn_{name}_{i}"
                x = read(args.rf, key, m)
                if name in "kv" and x.size != valid.sum() * 1280:
                    raise ValueError("bad compact key/value size")
                if args.injected:
                    read(args.rust / "feed", key, m)
                delta += differences(x, read(args.rust, key))
            rust = read(args.rust, f"attn_y_{i}")
            if args.injected or not delta:
                aligned.append(i)
                rust_dense += differences(y, rust)
                rust_compact += differences(compact, rust)
            row.extend([delta, differences(y, rust), differences(compact, rust)])
        print(*row)
    print("total", total, "dense", dense_errors, "compact", compact_errors)
    if args.rust:
        print("equal Q/K/V inputs at layers", aligned)
        print("equal-input subset, Rust vs dense", rust_dense, "vs compact", rust_compact)
    return bool(dense_errors or (args.rust and 0 not in aligned)
                or (args.expect == "dense" and rust_dense) or (args.expect == "compact" and rust_compact))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, help="suite.py full python/ directory")
    p.add_argument("--rf", type=Path, help="BF16 continuation capture_rf.py output")
    p.add_argument("--full", type=Path, help="full capture.py for the same condition layout")
    p.add_argument("--rust", type=Path, help="Rust trace after injecting the exact prefix")
    p.add_argument("--injected", action="store_true", help="check the 36 Q/K/V injections in trace.log and feed/")
    p.add_argument("--expect", choices=("dense", "compact"), help="assert the selected output at equal inputs")
    args = p.parse_args()
    if not (args.suite or args.rf) or ((args.rust or args.full) and not args.rf):
        p.error("supply --suite or --rf, and --rf for per-layer diagnostics")
    if (args.injected or args.expect) and not args.rust:
        p.error("--injected and --expect require --rust")
    if args.suite:
        print("case target text speaker voice style prefix (valid/width)")
        for path in sorted(args.suite.iterdir()):
            if (path / "manifest.json").is_file():
                layout(path)
    if args.rf:
        sys.exit(audit(args))
