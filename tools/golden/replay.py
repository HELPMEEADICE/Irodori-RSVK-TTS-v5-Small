"""Replay cached inputs on a new exe, requiring byte-identical WAVs to a prior suite -Replay.

Use the reference build_venv/python.exe -B. The default runs 20 serial CLI invocations
and never invokes PyTorch. --plan verifies the baseline and cache, then prints commands.
--check-existing DIR audits previously generated WAVs/stats on CPU and emits CSV to stdout.
"""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import suite

FIELDS = ("case", "exact", "baseline_sha256", "actual_sha256", "noise_sha256", "codec_math",
          "dtype", "samples", "steps", "seed", "total_ms", "peak_bytes", "wall_s", "error")


def read(path):
    return json.loads(path.read_text("utf8"))


def jobs(args):
    # Reuse the exact suite command builder. Force cache verification even for
    # --plan. A missing or stale cache must fail before dispatching any jobs.
    cached = argparse.Namespace(reference=args.reference, out=args.baseline.parent,
                                exe=args.exe, cases=args.cases, refresh=False,
                                reuse_only=True, plan=False)
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr):
        prepared = suite.captures(cached, None)
    summary = read(args.baseline / "summary.json")
    for case, (ref, command, _) in prepared.items():
        if case not in args.cases:
            continue
        noise = suite.digest(ref / "noise.f32")
        for backend in (["cuda", "vulkan"] if args.backend == "both" else [args.backend]):
            key = f"{backend}-{case}"
            old = args.baseline / key
            report = read(old / "report.json")
            if summary.get(key) != [] or report["errors"] or report["case"] != case:
                raise ValueError(f"{key}: prior suite did not pass")
            pairs = report["pairs"]
            expected = suite.digest(old / "replay.wav")
            if (pairs["replay.wav"]["actual"]["sha256"] != expected
                    or pairs["replay.wav"]["reference"]["sha256"] != suite.digest(ref / "audio.wav")
                    or pairs["noise.f32"]["actual"]["sha256"] != noise):
                raise ValueError(f"{key}: prior report, replay or cache mismatch")
            math_mode = suite.codec_math(read(old / "replay-stats.json"), report.get("codec_math"))
            if not args.check_existing and math_mode != suite.requested_math(os.environ, backend):
                raise ValueError(f"{key}: decoder math must match the baseline ({math_mode})")
            yield key, [*command, "--backend", backend], expected, noise, math_mode


def check(path, row):
    row["actual_sha256"] = suite.digest(path / "replay.wav")
    row["exact"] = row["actual_sha256"] == row["baseline_sha256"]
    stats = read(path / "replay-stats.json")
    suite.codec_math(stats, row["codec_math"])
    last = stats["last"]
    row.update(dtype=stats["dtype"], samples=last["samples"], steps=last["steps"],
               seed=last["seed"], total_ms=last["total_ms"], peak_bytes=stats["memory"]["peak"])
    backend, case = row["case"].split("-", 1)
    dtype = "bf16" if case == "bf16" else "fp32"
    if (stats["backend"], row["dtype"], stats["codec"], stats["sample_rate"], row["steps"], row["seed"]) != (
            backend, dtype, "fp32", 48000, suite.STEPS, suite.SEED):
        raise ValueError("backend or synthesis settings changed")
    if not row["exact"]:
        raise ValueError("WAV SHA256 mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="prior suite directory with summary.json")
    parser.add_argument("--exe", type=Path, help="new executable, required unless checking existing output")
    parser.add_argument("--backend", choices=["cuda", "vulkan", "both"], default="both")
    parser.add_argument("--cases", nargs="+", choices=suite.CASES, default=list(suite.CASES))
    parser.add_argument("--out", type=Path, help="parent directory for a fresh run, default next to baseline")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--check-existing", type=Path, metavar="DIR")
    args = parser.parse_args()
    args.reference, args.baseline = args.reference.resolve(), args.baseline.resolve()
    if not args.check_existing and (not args.exe or not args.exe.is_file()):
        parser.error("--exe must name an existing binary")
    if args.exe:
        args.exe = args.exe.resolve()
    tasks = list(jobs(args))
    parent = (args.out or args.baseline.parent).resolve()
    if args.plan:
        for key, cmd, _, _, _ in tasks:
            suite.run([*cmd, "--output", parent / "PLAN" / key / "replay.wav"], plan=True)
        print(f"{len(tasks)} validated jobs. No GPU work submitted.")
        return 0
    if args.check_existing:
        directory, out = args.check_existing.resolve(), sys.stdout
    else:
        parent.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("replay-%Y%m%d-%H%M%S-"), dir=parent))
        suite.write(directory / "run.json", dict(baseline=str(args.baseline), exe=str(args.exe),
                                                sha256=suite.digest(args.exe), jobs=[r[0] for r in tasks]))
        out = (directory / "results.csv").open("x", encoding="utf8", newline="")
    writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    failed = 0
    for key, cmd, expected, noise, math_mode in tasks:
        row = dict(case=key, exact=False, baseline_sha256=expected, noise_sha256=noise, codec_math=math_mode)
        path = directory / key
        try:
            if not args.check_existing:
                path.mkdir()
                start = time.perf_counter()
                suite.run([*cmd, "--output", path / "replay.wav"], log=path / "replay-stats.json")
                row["wall_s"] = round(time.perf_counter() - start, 3)
            check(path, row)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            row["error"] = str(error)
            failed += 1
            print(key, error, file=sys.stderr)
        writer.writerow(row)
        out.flush()
    if not args.check_existing:
        out.close()
        print(directory / "results.csv")
    print(f"{len(tasks) - failed}/{len(tasks)} passed", file=sys.stderr)
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
