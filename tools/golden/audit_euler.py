"""Offline operation-order audit for 40-step, linear, default text-only CFG.

Use the recorded velocity of each implementation at its own state. The check
stops errors propagating from earlier velocity estimates without changing the
inputs of either implementation. It does not certify the velocity estimates.
"""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np


def bf16(x):
    bits = x.view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)


def schedule():
    # Emulate the two halves of device linspace, including the single rounding
    # of the fused multiply-add in the second half.
    step = float(np.float32(1 / 40))
    u = np.array([i * step if i < 20 else 1 + (i - 40) * step for i in range(41)], dtype="<f4")
    return (1 - u) * np.float32(0.999)


def audit(root, precision, *, tag=False, extra=None):
    def load(key):
        path = root / (key + ".f32")
        if not path.is_file() and extra is not None:
            path = extra / path.name
        x = np.fromfile(path, "<f4")
        if not x.size or x.nbytes != path.stat().st_size or not np.isfinite(x).all():
            raise ValueError(f"invalid trace {path}")
        if precision == "bf16" and (x != bf16(x)).any():
            raise ValueError(f"not BF16: {path}")
        return x

    cast = bf16 if precision == "bf16" else lambda x: x
    times = schedule()
    x = load("step_0")
    for i, dt in enumerate(np.diff(times)):
        y = load(f"step_{i + 1}")
        count = (3 if tag else 2) if times[i] >= 0.5 else 1
        v = load(f"velocity_{i}").reshape(count, x.size)
        if x.shape != y.shape or x.size % 32:
            raise ValueError(f"invalid latent shape at step {i}")
        velocity = v[0] if count == 1 else cast(v[0] + cast(3 * cast(v[0] - v[1])))
        if count == 3:
            # Default independent guidance. The plain-text branch uses the
            # difference between the active tag and text scales, not a fixed 5.
            tag_coef = (5 if times[i] >= 0.7 else 0) - 3
            velocity = cast(velocity + cast(tag_coef * cast(v[0] - v[2])))
        errors = {}
        for name, delta in [("fp32_dt", dt), ("bf16_dt", bf16(np.array([dt])))]:
            pred = cast(x + cast(delta * velocity))
            errors[name] = int(np.count_nonzero(pred.view(np.uint32) != y.view(np.uint32)))
        yield dict(step=i, elements=x.size, **errors)
        x = y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="+", type=Path)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--per-step", action="store_true")
    parser.add_argument("--tag", action="store_true", help="default tag/text guidance with untagged branch")
    parser.add_argument("--extra", type=Path, help="fill compact Python trace from capture_rf.py --all-steps")
    args = parser.parse_args()
    if args.extra and len(args.trace) != 1:
        parser.error("use --extra only with its matching compact capture")
    writer = csv.DictWriter(sys.stdout, fieldnames=["trace", "step", "elements", "fp32_dt", "bf16_dt"],
                            lineterminator="\n")
    writer.writeheader()
    failed = False
    for root in args.trace:
        rows = list(audit(root, args.precision, tag=args.tag, extra=args.extra))
        if args.per_step:
            for row in rows:
                writer.writerow(dict(trace=root.name, **row))
        sums = {name: sum(r[name] for r in rows) for name in ("elements", "fp32_dt", "bf16_dt")}
        writer.writerow(dict(trace=root.name, step="all", **sums))
        failed |= bool(sums[args.precision + "_dt"])
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
