"""Run BF16 candidate configurations serially on fixed 2 s / 177 frames and automatic duration."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import suite
import audio
import numpy as np


def variant(raw):
    label, _, params = raw.partition(":")
    if not re.fullmatch("[a-zA-Z0-9_-]+", label):
        raise argparse.ArgumentTypeError("expected NAME:IRO_FLAG=value,IRO_FLAG2=value")
    flags = {}
    for part in params.split(",") if params else []:
        key, sep, value = part.partition("=")
        if (not sep or not re.fullmatch("IRO_[A-Z0-9_]+", key) or key in flags or
                key in {"IRO_INJECT_DIR", "IRO_TRACE_FILTER", "IRO_TRACE_STEP", "IRO_NO_GRAPH"}):
            raise argparse.ArgumentTypeError(f"invalid or duplicate flag {part}")
        flags[key] = value
    # The Golden-only decoder option is recorded alongside the explicit flags.
    for key in suite.FP16_FLAGS.values():
        if key in os.environ:
            flags.setdefault(key, os.environ[key])
    return label, flags


def validate(root, case):
    manifest = json.loads((root / "manifest.json").read_text("utf8"))
    opts = manifest["args"]
    if (opts["precision"] != "bf16" or opts["predict"] != (case == "duration")
            or manifest["matmul_tf32"] or manifest["cudnn_tf32"] or opts["seed"] != 42
            or opts["steps"] != 40 or manifest["sample_rate"] != 48000):
        raise ValueError(f"incorrect capture settings in {root}")
    if case == "duration":
        for k in ("ids", "duration", "text", "duration_token_out_proj"):
            if suite.digest(root / (k + ".f32")) != manifest["tensors"][k]["sha256"]:
                raise ValueError(f"corrupt {case} input {k}")
    else:
        expected = 2 if case == "short" else 7.08
        if opts["trim_tail"] or opts["seconds"] != expected:
            raise ValueError("expected fixed length without tail trimming")
        suite.verify(root, "bf16")
    return opts


def synth(args, backend, common, env, work, name, extra):
    mode = suite.requested_math(env, backend, "bf16")
    cmd = [args.exe, "synthesize", "--backend", backend, "--models", args.models, "--dtype", "bf16",
           "--steps", "40", "--seed", "42", "--no-trim", *suite.decoder_args(mode), *common, *extra]
    with (work / f"{name}.json").open("wb") as out, (work / f"{name}.log").open("wb") as err:
        subprocess.run(cmd, env=env, stdout=out, stderr=err, check=True)
    stats = json.loads((work / f"{name}.json").read_text("utf8"))
    suite.codec_math(stats, mode)
    if (stats["backend"], stats["dtype"], stats["codec"], stats["sample_rate"],
        stats["last"]["steps"], stats["last"]["seed"]) != (backend, "bf16", "fp32", 48000, 40, 42):
        raise ValueError("backend, dtype, codec, sample rate, steps or seed mismatch")
    return stats


def first_mismatch(pairs, kind, count):
    return next((i for i in range(count)
                 if not pairs[f"{kind}_{i}.f32"]["bitwise_file"]), None)


def fixed(args, backend, env, ref, spec, work):
    common = ["--text", spec["text"], "--noise", ref / "noise.f32", "--seconds", str(spec["seconds"])]
    stats = synth(args, backend, common, env, work, "replay-stats", ["--output", work / "replay.wav"])
    synth(args, backend, common, env, work, "stats",
          ["--output", work / "audio.wav", "--trace", work, "--tile", "0"])
    errors = suite.compare("bf16", ref, work, replay=True, backend=backend,
                           expected_math=suite.requested_math(env, backend, "bf16"))
    pairs = json.loads((work / "report.json").read_text("utf8"))["pairs"]
    replay = pairs["replay.wav"]
    x, y = audio.read(ref / "audio.wav"), audio.read(work / "replay.wav")
    if len(x) != len(y) or stats["last"]["samples"] != len(y):
        raise ValueError("sample count mismatch")
    spectra = [audio.spectrum(x, y, n) for n in (512, 1024, 2048)]
    suite.write(work / "spectral.json", dict(actual=audio.stats(y, work / "replay.wav"),
        spectra=spectra, transients=audio.transients(x, y, [])))
    delta = suite.measure(work / "audio.wav", work / "replay.wav")
    suite.write(work / "trace_vs_replay.json", delta)
    return dict(frames=stats["last"]["frames"], pairs=len(pairs), codec_math=suite.codec_math(stats),
                first_step_diff=first_mismatch(pairs, "step", suite.STEPS + 1),
                first_velocity_diff=first_mismatch(pairs, "velocity", suite.STEPS),
                text_l2=pairs["text.f32"]["relative_l2"], latent_l2=pairs["latent.f32"]["relative_l2"],
                audio_snr=pairs["audio.f32"]["snr_db"], replay_snr=replay["snr_db"],
                replay_max=replay["max_abs"], replay_cosine=replay["cosine"],
                replay_lsd=spectra[1]["log_spectral_distance_db"], replay_sha256=replay["actual"]["sha256"],
                trace_replay_exact=delta["bitwise_file"], trace_replay_max=delta["max_abs"],
                errors=" | ".join(errors))


def duration(args, backend, env, ref, spec, work):
    keys = ["ids", "text", "duration_token_out_proj", "duration"]
    stats = synth(args, backend, ["--text", spec["text"]], dict(env, IRO_TRACE_FILTER=",".join(keys)),
                  work, "stats", ["--output", work / "audio.wav", "--trace", work])
    pairs = {k: suite.measure(ref / (k + ".f32"), work / (k + ".f32")) for k in keys}
    if not pairs["ids"]["bitwise_file"] or any("max_abs" not in v for v in pairs.values()):
        raise ValueError("invalid auto-duration traces or token mismatch")
    values = [math.expm1(float(np.fromfile(root / "duration.f32", "<f4")[0])) for root in (ref, work)]
    errors = []
    if stats["last"]["frames"] != round(values[0]):
        errors.append("predicted frame count mismatch")
    if any(v["relative_l2"] > suite.LIMITS["bf16"]["relative_l2"] for v in pairs.values()):
        errors.append("duration trace relative_l2")
    suite.write(work / "report.json", dict(pairs=pairs, reference=values[0], actual=values[1], errors=errors,
                                          codec_math=suite.codec_math(stats)))
    return dict(frames=stats["last"]["frames"], pairs=len(pairs), predicted=values[1], codec_math=suite.codec_math(stats),
                text_l2=pairs["text"]["relative_l2"], errors=" | ".join(errors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", required=True, type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--backend", choices=("cuda", "vulkan", "both"), default="both")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--variant", type=variant, action="append", help="NAME:IRO_FLAG=value,IRO_OTHER=value")
    p.add_argument("--short", type=Path, default=Path("golden/suite/python/bf16"))
    p.add_argument("--passage", type=Path, default=Path("golden/passage/bf16"))
    p.add_argument("--duration", type=Path, default=Path("golden/natural"))
    p.add_argument("--keep-traces", action="store_true", help="retain all temporary tensors including decoder")
    p.add_argument("--plan", action="store_true", help="verify caches and candidate options on CPU only")
    args = p.parse_args()
    variants = args.variant or [variant("default")]
    if len(set(label.lower() for label, _ in variants)) != len(variants):
        p.error("variant names must be unique")
    cases = ["short", "passage", "duration"]
    specs = {k: validate(getattr(args, k), k) for k in cases}
    if specs["passage"]["text"] != specs["duration"]["text"]:
        p.error("automatic and fixed duration text differ")
    backends = ["cuda", "vulkan"] if args.backend == "both" else [args.backend]
    # All experimental flags must come from the explicit candidate matrix.
    env = {k: v for k, v in os.environ.items() if not k.startswith("IRO_")}
    plan = dict(exe_sha256=suite.digest(args.exe), backends=backends, variants=variants, cases=cases)
    if args.plan:
        print(json.dumps(plan))
        return 0
    args.out.mkdir(parents=True)
    suite.write(args.out / "run.json", plan)
    fields = ["variant", "backend", "case", "codec_math", "frames", "predicted", "pairs",
              "first_step_diff", "first_velocity_diff", "text_l2", "latent_l2",
              "audio_snr", "replay_snr", "replay_max", "replay_cosine", "replay_lsd", "replay_sha256",
              "trace_replay_exact", "trace_replay_max", "errors"]
    failed = False
    with (args.out / "results.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for label, flags in variants:
            for backend in backends:
                for case in cases:
                    dst = args.out / label / backend / case
                    dst.mkdir(parents=True)
                    row = dict(variant=label, backend=backend, case=case)
                    with TemporaryDirectory(dir=dst) as tmp:
                        work = dst if args.keep_traces else Path(tmp)
                        try:
                            method = duration if case == "duration" else fixed
                            row.update(method(args, backend, dict(env, **flags),
                                              getattr(args, case), specs[case], work))
                        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                            row["errors"] = str(error)
                        finally:
                            if work != dst:
                                for path in work.iterdir():
                                    if path.suffix != ".f32" or path.stem in {"latent", "duration", "audio"}:
                                        shutil.copyfile(path, dst / path.name)
                    failed |= bool(row["errors"])
                    writer.writerow(row)
                    f.flush()
                    print(row, flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
