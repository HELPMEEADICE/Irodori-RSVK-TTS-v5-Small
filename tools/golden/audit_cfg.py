"""Check recorded CFG and Euler operations on CPU, without reevaluating the model.

--schedule-proof also tests the FP32 sway trace against two independently
computed schedules. This does not relax the original reference comparison
or its exit status. The local cosf result depends on the host C runtime.
"""
import argparse
from collections import Counter
import csv
import ctypes
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_euler import bf16, schedule
from audit_masks import differences, load, read


def sway_proof(coefficient):
    """Host cosf vs NVRTC 12.8.93 arithmetic for the sampler's [0, pi/2] only.

    The operation order and binary32 coefficients were obtained from the PTX
    of a standalone cosf(x[i]) compiled for compute_120 without fast math.
    Compare against the recorded PyTorch schedule before drawing conclusions.
    No per-step corrections, device execution or reference values are used.
    """
    lib = ctypes.CDLL("ucrtbase.dll" if sys.platform == "win32" else None)
    lib.cosf.argtypes = [ctypes.c_float]
    lib.cosf.restype = ctypes.c_float
    lib.fmaf.argtypes = [ctypes.c_float] * 3
    lib.fmaf.restype = ctypes.c_float

    def bits(word):
        return np.uint32(word).view(np.float32)

    def fma(a, b, c):
        return np.float32(lib.fmaf(a, b, c))

    def cuda_cos(angle):
        # Range-reduce to +/-pi/4. Only quadrants zero and one are reachable.
        odd = np.rint(angle * bits(0x3F22F983)) != 0
        z = angle
        if odd:
            for term in (0xBFC90FDA, 0xB3A22168, 0xA7C234C5):
                z = z + bits(term)
        square = z * z
        if odd:
            a, b, c, d = bits(0xB94D4153), bits(0x3C0885E4), bits(0xBE2AAAA8), z
        else:
            a = fma(square, bits(0x37CBAC00), bits(0xBAB607ED))
            b, c, d = bits(0x3D2AAABB), bits(0xBEFFFFFF), np.float32(1)
        result = fma(fma(fma(a, square, b), square, c), square * d, d)
        return -result if odd else result

    step = np.float32(1 / 40)
    u = np.array([fma(i, step, 0) if i < 20 else fma(i - 40, step, 1) for i in range(41)], "<f4")
    angles = np.float32(math.pi / 2) * u
    def times(cosine):
        c = np.array([cosine(x) for x in angles], "<f4")
        warped = u + np.float32(coefficient) * (c + u - np.float32(1))
        return (np.float32(1) - warped.clip(0, 1)) * np.float32(.999)
    return times(lib.cosf), times(cuda_cos)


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


def audit(base, root, proof=False):
    m = load(base)
    cfg = m["args"]
    if cfg["steps"] != 40 or cfg["precision"] not in ("fp32", "bf16"):
        raise ValueError("expected the 40-step full suite")
    present = {key: read(base, key + "_mask", m).any() for key in ("text", "speaker", "voice", "style")}
    present["tag"] = "plain_ids" in m["tensors"]
    cast = bf16 if cfg["precision"] == "bf16" else lambda x: x
    times = schedule()
    hypotheses = []
    if cfg["t_schedule_mode"] == "sway":
        if cfg["precision"] != "fp32":
            raise ValueError("sway requires an unrounded FP32 time trace")
        times[:-1] = [read(base, f"t_{i}", m)[0] for i in range(40)]
        if proof:
            if cfg["rescale_k"] is not None:
                raise ValueError("sway proof requires the unrescaled FP32 case")
            coeff = cfg["sway_coeff"]
            for trial in sway_proof(-1. if coeff is None else coeff):
                if not np.all(np.diff(trial) < 0):
                    raise ValueError("invalid sway schedule")
                hypotheses.append([trial, 0])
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
        previous = x
        x = state(f"step_{i + 1}")
        for trial in hypotheses:
            values = trial[0]
            if branches(cfg, present, i, float(values[i])) != scales:
                raise ValueError("different guidance, cannot isolate the Euler delta")
            trial[1] += differences(previous + combined * (values[i + 1] - values[i]), x)
        count = differences(predicted, x)
        if count and first is None:
            first = i
        errors += count
        total += x.size
    row = [root.name, total, errors, first, " ".join(f"{key}={n}" for key, n in plan.items())]
    if proof:
        for values, count in hypotheses:
            changed = np.flatnonzero(values.view(np.uint32) != times.view(np.uint32))
            row.extend([" ".join(map(str, changed)), float(np.max(abs(values - times))), count])
        if not hypotheses:
            row.extend([None] * 6)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, required=True, help="full suite.py python/ directory")
    p.add_argument("--rust", type=Path, help="matching suite.py run directory")
    p.add_argument("--schedule-proof", action="store_true", help="add host and NVRTC arithmetic checks for sway")
    args = p.parse_args()
    cases = sorted(path.parent for path in args.suite.glob("*/manifest.json"))
    if not cases or (args.rust and not args.rust.is_dir()):
        p.error("missing suite or Rust run")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    header = ["case", "elements", "differences", "first_step", "branch_counts"]
    if args.schedule_proof:
        header.extend(f"{method}_{item}" for method in ("host", "nvrtc")
                      for item in ("changed_times", "max_time_error", "update_differences"))
    writer.writerow(header)
    failed = False
    for case in cases:
        traces = sorted(args.rust.glob("*-" + case.name)) if args.rust else []
        if args.rust and not traces:
            p.error(f"missing Rust trace for {case.name}")
        for root in [case, *traces]:
            row = audit(case, root, args.schedule_proof)
            writer.writerow(row)
            failed |= bool(row[2])
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
