"""Check every recorded CFG and Euler operation on CPU, without reevaluating the model."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_euler import bf16, schedule
from audit_masks import differences, load, read


def branches(cfg, present, step, t):
    def setting(key, default):
        return default if cfg[key] is None else cfg[key]
    if t > setting("cfg_max_t", 1.):
        return {}
    minimum = setting("cfg_min_t", .5)
    scales = {}
    for key, default in (("text", 3.), ("speaker", 5.), ("voice", 3.), ("style", 5.)):
        start = minimum if key in ("speaker", "text") else setting("cfg_min_t_" + key, .7)
        scale = setting("cfg_scale_" + key, default)
        if present[key] and t >= start and scale > 0:
            scales[key] = scale
    if present["tag"]:
        start = max(minimum, setting("cfg_min_t_tag", .7))
        scale = (setting("cfg_scale_tag", 5.) if t >= start else 0.) - scales.get("text", 0.)
        if scale:
            scales["tag"] = scale
    if cfg["cfg_guidance_mode"] == "alternating" and scales:
        turns = [k for k in ("text", "speaker", "voice", "style") if k in scales or
                 (k == "text" and "tag" in scales)]
        turn = turns[step % len(turns)]
        scales = {k: v for k, v in scales.items() if k == turn or (turn == "text" and k == "tag")}
    return scales


def audit(base, root):
    m = load(base)
    cfg = m["args"]
    if cfg["steps"] != 40 or cfg["precision"] not in ("fp32", "bf16"):
        raise ValueError("expected the 40-step full suite")
    present = {key: read(base, key + "_mask", m).any() for key in ("text", "speaker", "voice", "style")}
    present["tag"] = "plain_ids" in m["tensors"]
    cast = bf16 if cfg["precision"] == "bf16" else lambda x: x
    times = schedule()
    if cfg["t_schedule_mode"] == "sway":
        if cfg["precision"] != "fp32":
            raise ValueError("sway requires an unrounded FP32 time trace")
        times[:-1] = [read(base, f"t_{i}", m)[0] for i in range(40)]
    def state(key):
        x = read(root, key, m if root == base else None)
        if differences(cast(x), x):
            raise ValueError(f"unexpected precision {root.name}/{key}")
        return x
    plan = Counter()
    total = errors = 0
    first = None
    x = state("step_0")
    for i, delta in enumerate(np.diff(times)):
        t = float(times[i])
        scales = branches(cfg, present, i, t)
        plan["+".join(scales) or "none"] += 1
        v = state(f"velocity_{i}").reshape(1 + len(scales), x.size)
        combined = v[0]
        for j, coefficient in enumerate(scales.values(), 1):
            diff = cast(v[0] - v[j])
            combined = cast(combined + cast(np.float32(coefficient) * diff))
        if cfg["rescale_k"] is not None and cfg["rescale_sigma"] is not None:
            remain = 1. - t
            power = (remain * remain) / (t * t) * (cfg["rescale_sigma"] ** 2)
            ratio = (power + 1) / (power / cfg["rescale_k"] + 1)
            data = cast(cast(np.float32(remain) * combined) + x)
            combined = cast(cast(cast(np.float32(ratio) * data) - x) * np.float32(1 / remain))
        predicted = cast(x + cast(combined * cast(np.array([delta]))))
        x = state(f"step_{i + 1}")
        count = differences(predicted, x)
        if count and first is None:
            first = i
        errors += count
        total += x.size
    return [root.name, total, errors, first, " ".join(f"{key}={n}" for key, n in plan.items())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, required=True, help="full suite.py python/ directory")
    p.add_argument("--rust", type=Path, help="matching suite.py run directory")
    args = p.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("case", "elements", "differences", "first_step", "branch_counts"))
    failed = False
    for case in sorted(args.suite.iterdir()):
        if not (case / "manifest.json").is_file():
            continue
        for root in [case] + (sorted(args.rust.glob("*-" + case.name)) if args.rust else []):
            row = audit(case, root)
            writer.writerow(row)
            failed |= bool(row[2])
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
