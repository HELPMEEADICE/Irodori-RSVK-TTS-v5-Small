"""Rank event samples from one diagnostic run, never production timings."""
import argparse
import csv
import math
import re
import sys
from collections import Counter
from pathlib import Path


def fields(lines, prefix):
    matches = [line for line in lines if line.startswith(prefix + " ")]
    if len(matches) != 1:
        raise ValueError(f"expected one {prefix} record, got {len(matches)}")
    return dict(item.split("=", 1) for item in matches[0].split()[1:])


def parse(lines, nodes=False):
    """Validate one profiler dump before regrouping its samples."""
    cuda = any(line.startswith("CUDA_") for line in lines)
    vulkan = any(line.startswith(("vk_profile", "vk_op", "vk_timing")) for line in lines)
    if cuda == vulkan:
        raise ValueError("missing or mixed GPU profiles")
    counts = fields(lines, "CUDA_COUNTS" if cuda else "vk_profile")
    if nodes:
        if not vulkan:
            raise ValueError("node timing requires a Vulkan profile")
        _, outer = parse(lines)
        expected_nodes, _ = vulkan_coverage(lines, outer)
        lines = [line.replace("vk_node ", "vk_op ", 1) for line in lines if line.startswith("vk_node ")]
    rows = {}
    calls = Counter()
    transfers = Counter()
    if cuda:
        header = "CUDA_EVENTS,op,kernel,shape,count,gpu_ms,host_submit_ms"
        if lines.count(header) != 1:
            raise ValueError("missing or duplicate CUDA_EVENTS header")
    for line in lines:
        if cuda and line.startswith("CUDA_EVENTS") and line != header:
            tag, op, kernel, shape, count, ms, host = line.split(",")
            if tag != "CUDA_EVENTS" or not kernel or not re.fullmatch(r"\d+x\d+x\d+", shape):
                raise ValueError(f"invalid CUDA event: {line}")
            if kernel in ("h2d", "d2h"):
                transfers[kernel] += int(shape.split("x")[0]) * int(count)
        elif not cuda and line.startswith("vk_op"):
            match = re.fullmatch(r"vk_op (\w+) count=(\d+) total_ms=([\d.]+) mean_us=([\d.]+)", line)
            if not match:
                raise ValueError(f"invalid Vulkan event: {line}")
            name, count, ms, mean = match.groups()
            if not int(count) or abs(float(ms) * 1000 / int(count) - float(mean)) > 0.00101:
                raise ValueError(f"inconsistent mean: {line}")
            host = "0"
            match = re.fullmatch(r"(.+?)_(\d+(?:x\d+){0,2})", name)
            op, shape = match.groups() if match else (name, "")
            kernel = op
        else:
            continue
        key = op, kernel, shape
        times = float(ms), float(host)
        if key in rows or int(count) <= 0 or not all(math.isfinite(t) and t >= 0 for t in times):
            raise ValueError(f"duplicate or invalid event: {line}")
        rows[key] = int(count), *times
        calls[kernel] += int(count)

    if nodes:
        if not rows or calls.total() != expected_nodes:
            raise ValueError("missing or incomplete Vulkan node timings")
        return "vulkan-nodes", rows

    if calls["replay"] != int(counts["replays"]):
        raise ValueError("replay count mismatch")
    dispatched = calls.total() - calls["replay"] - calls["h2d"] - calls["d2h"]
    if cuda:
        expected = sum(int(counts[k]) for k in ("kernels", "blas", "d2d_calls"))
        for direction in ("h2d", "d2h"):
            if transfers[direction] != int(counts[direction + "_bytes"]):
                raise ValueError(f"{direction} byte count mismatch, use IRO_CUDA_EVENTS=shapes")
        mode = "cuda"
    else:
        timing = fields(lines, "vk_timing")
        expected = int(counts["dispatches"])
        if counts["failed"] != "false" or int(counts["pending"]) != 0:
            raise ValueError("failed or pending Vulkan work")
        if calls.total() * 2 != int(timing["extra_memory_barriers"]):
            raise ValueError("timestamp count mismatch")
        mode = "vulkan-serial" if timing["serial"] == "true" else "vulkan"
    # A replay has one timing pair but includes multiple physical dispatches.
    if not rows or dispatched > expected or (not calls["replay"] and dispatched != expected):
        raise ValueError(f"dispatch count mismatch: {dispatched} vs {expected}")
    return mode, rows


def summarize(rows, by):
    totals = {}
    for (op, kernel, shape), (count, ms, host) in rows.items():
        key = (op, kernel if by != "op" else "", shape if by == "shape" else "")
        n, t, h = totals.get(key, (0, 0., 0.))
        totals[key] = n + count, t + ms, h + host
    return sorted(totals.items(), key=lambda item: -item[1][1])


def vulkan_coverage(lines, rows):
    """Physical dispatches attributed only to a whole graph, excluding copies to/from host."""
    total = int(fields(lines, "vk_profile")["dispatches"])
    visible = sum(n for (_, kernel, _), (n, _, _) in rows.items()
                  if kernel not in ("h2d", "d2h", "replay"))
    return total - visible, total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--nodes", action="store_true", help="only Vulkan replay nodes, excluding outer events")
    p.add_argument("--by", choices=("op", "kernel", "shape"), default="shape")
    p.add_argument("--top", type=int, help="print at most this many groups")
    args = p.parse_args()
    if args.top is not None and args.top <= 0:
        p.error("--top must be positive")
    try:
        raw = args.log.read_bytes()
        lines = raw.decode("utf-16" if raw.startswith(b"\xff\xfe") else "utf-8-sig").splitlines()
        mode, rows = parse(lines, args.nodes)
        if args.by == "shape" and not any(s and s != "0x0x0" for _, _, s in rows):
            raise ValueError("no shape data")
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))
    scope = "replay nodes only" if args.nodes else "all events including transfers"
    print(f"Diagnostic only. Shares use {scope}, including any warmup.", file=sys.stderr)
    if any(kernel == "replay" for _, kernel, _ in rows):
        if mode.startswith("vulkan"):
            hidden, dispatches = vulkan_coverage(lines, rows)
            print(f"{hidden}/{dispatches} Vulkan dispatches inside replays.", file=sys.stderr)
        if any(line.startswith("vk_node ") for line in lines):
            print("Use --nodes for the separate replay breakdown.", file=sys.stderr)
        else:
            print("Graph internals are opaque. Use IRO_NO_GRAPH=1 for per-op counts.", file=sys.stderr)
    total = sum(ms for _, ms, _ in rows.values())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("mode,op,kernel,shape,count,event_ms,event_pct,mean_us,host_submit_ms".split(","))
    for key, (n, ms, host) in summarize(rows, args.by)[:args.top]:
        writer.writerow([mode, *key, n, f"{ms:.6f}", f"{100*ms/total:.3f}" if total else "",
                         f"{1000*ms/n:.3f}", f"{host:.6f}" if mode == "cuda" else ""])


if __name__ == "__main__":
    main()
