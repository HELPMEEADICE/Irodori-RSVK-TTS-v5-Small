"""Isolate numerical drift by injecting selected Python activations in a fresh Rust run."""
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

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import audio
from compare import measure
from suite import LIMITS, codec_math, digest, requested_math, write


def layers(prefix, n=12):
    return [f"{prefix}_{i}" for i in range(n)]


def sdpa(prefix, n):
    return [f"{prefix}_{t}_{i}" for i in range(n) for t in "qkv"]


KV = [f"kv_{i}_text_{kind}" for i in range(12) for kind in "kv"]
PLAIN = [f"kv_{i}_plain_{kind}" for i in range(12) for kind in "kv"]
MOD = ["modulations"]
STEPS = layers("step", 40)
BLOCKS = layers("block_all")
TEXT_LAYERS = [f"text_layers.{i}" for i in range(25)]
MODES = {
    "baseline": [], "text": ["text"], "embedding": ["text_embeddings"],
    "text_qkv": sdpa("text", 25), "text_y": layers("text_y", 25),
    "text_norm": layers("text_attn_norm", 25)[1:] + layers("text_mlp_norm", 25),
    "text_norm_y": layers("text_attn_norm", 25)[1:] + layers("text_mlp_norm", 25) + layers("text_y", 25),
    "text_layers": ["text_embeddings", *TEXT_LAYERS],
    "kv": KV, "timestep": ["timestep"], "time": ["time_table"], "mods": MOD,
    "kv_mods": KV + MOD, "steps": STEPS, "step_inputs": KV + MOD + STEPS,
    "tag_inputs": KV + PLAIN + MOD + STEPS,
    "velocity": STEPS + layers("velocity", 40),
    "blocks": KV + MOD + ["in_proj"] + BLOCKS,
    "attention": KV + layers("attention_in"), "attn_qkv": sdpa("attn", 12),
    "out_norm": ["block_all_11"], "out_proj": ["rf_out_norm"],
    "latent": ["latent"], "decoder": ["latent", "out_proj", *layers("decoder", 25)],
    "duration": [], "duration_text": ["text"], "duration_y": layers("text_y", 25),
    "pcm": ["reference"], "encoded": ["encoder_6"], "reference": ["reference_latent"],
    "prefix": ["prefix"], "speaker": ["speaker"],
}


def watched(mode, inject):
    keys = {"ids", "text_embeddings", "text", "projected_text", *TEXT_LAYERS}
    if mode.startswith("duration"):
        return keys | {"duration", "duration_token_out_proj", *layers("duration", 3)}
    if mode == "decoder":
        return {"ids", "noise", *inject}
    if mode in {"text_norm", "text_norm_y"}:
        keys.update(layers("text_qkv", 25) + layers("text_wo", 25))
    return keys | {"noise", "in_proj", "timestep", "time_table", "modulations",
                   "latent", "step_40", *STEPS, *layers("velocity", 40),
                   *layers("attention"), *layers("block"), *KV,
                   "text_layers.0.attn", "text_y_0", "text_q_0", "text_k_0", "text_v_0",
                   "attn_q_0", "attn_k_0", "attn_v_0", "attn_y_0",
                   *layers("attn_y"), *layers("text_y", 25), *inject}


def run(args, mode, dst, base, extra, options):
    inject = MODES[mode]
    keys = watched(mode, inject)
    detail = extra.get("step", 0)
    if "latent" in keys and "time_table" in keys:
        keys.add("time")
        names = extra.get("tensors", {})
        keys.update(name for name in (*BLOCKS, "rf_out_norm", "rf_out_proj") if name in names)
    if args.temporal:
        keys = {"ids", "text", "projected_text", "noise", "latent", *STEPS, "step_40",
                *layers("velocity", 40), *inject}
        keys.update(k for k in ("plain_ids", "plain", "duration") if k in base["tensors"])
        keys.update(k for k in ("timestep", "time_table", "modulations", *KV, *PLAIN) if k in extra["tensors"])
    if args.condition:
        # Compact captures contain just a subset of the temporal checkpoints.
        # Never report these as a search across all 40 velocities.
        keys = {"ids", "text", "noise", "in_proj", "attention_0", "block_0", "block_11",
                "encoder_6", "reference_latent", args.condition, "latent", *inject}
        keys.update(k for k in base["tensors"] if k.startswith(("step_", "velocity_", "duration"))
                    or k in ("new_ids", "new"))
        if "reference" in base["tensors"] or "reference" in extra.get("tensors", {}):
            keys.add("reference")
    inputs = {}
    selected = {"time", "in_proj", *layers("attention"), *layers("block")} if detail else set()
    for name in keys | {"audio"}:
        # At a nonzero step these snapshots supersede the original step-0 files.
        directory, manifest = ((args.extra, extra) if name in selected or name not in base["tensors"]
                               else (args.base, base))
        src = directory / (name + ".f32")
        if digest(src) != manifest["tensors"][name]["sha256"]:
            raise RuntimeError(f"corrupt input {src}")
        inputs[name] = src

    auto = mode.startswith("duration")
    dtype = options["precision"]
    dst.mkdir()
    cmd = [args.exe, "synthesize", "--backend", args.backend, "--models", args.models,
           "--dtype", dtype, "--seed", str(options["seed"]), "--steps", "40", "--no-trim",
           "--text", options["text"], "--trace", dst, "--tile", "0", "--output", dst / "audio.wav"]
    if not auto:
        cmd += ["--noise", inputs["noise"]]
        if not options.get("predict"):
            cmd += ["--seconds", str(options["seconds"])]
    if options.get("ref_wav"):
        cmd += ["--reference-audio", options["ref_wav"]]
    if options.get("continuation_wav"):
        cmd += ["--continuation-wav", options["continuation_wav"], "--original-text", options["original_text"]]
    env = os.environ.copy()
    env.pop("IRO_INJECT_DIR", None)
    env["IRO_TRACE_STEP"] = str(detail)
    env["IRO_TRACE_FILTER"] = ",".join(sorted(keys))
    with TemporaryDirectory(dir=dst) as scratch:
        if inject:
            env["IRO_INJECT_DIR"] = scratch
            for name in inject:
                src = inputs[name]
                shutil.copyfile(src, Path(scratch) / src.name)
        with (dst / "stats.json").open("wb") as out, (dst / "trace.log").open("wb") as err:
            subprocess.run(cmd, env=env, stdout=out, stderr=err, check=True)
    injected = re.findall(r"^injected (\S+) ", (dst / "trace.log").read_text("utf8"), re.M)
    if sorted(injected) != sorted(inject):
        raise RuntimeError(f"wrong injection set: {injected}, expected {inject}")
    stats = json.loads((dst / "stats.json").read_text("utf8"))
    if (stats["dtype"], stats["backend"], stats["codec"], stats["sample_rate"],
        stats["last"]["steps"], stats["last"]["seed"]) != (dtype, args.backend, "fp32", 48000, 40, 42):
        raise RuntimeError("unexpected execution parameters")

    pairs = {}
    for name in sorted(keys):
        pair = pairs[name] = measure(inputs[name], dst / (name + ".f32"))
        if "max_abs" not in pair or (name in {"ids", "new_ids", "noise"} and not pair["bitwise_file"]):
            raise ValueError(f"invalid {name} comparison: {pair}")
    row = dict(mode=mode, frames=stats["last"]["frames"], codec_math=codec_math(stats, requested_math(env, args.backend)),
               text_l2=pairs.get("text", {}).get("relative_l2"))
    for kind, count in (("step", 41), ("velocity", 40)):
        if all(f"{kind}_{i}" in pairs for i in range(count)):
            row[f"first_{kind}_diff"] = next((i for i in range(count)
               if not pairs[f"{kind}_{i}"]["bitwise_file"]), None)
    if auto:
        row["predicted_frames"] = math.expm1(float(np.fromfile(dst / "duration.f32", "<f4")[0]))
    else:
        ref, wav = args.base / "audio.wav", dst / "audio.wav"
        pairs["audio"] = measure(inputs["audio"], dst / "audio.f32")
        m = pairs["wav"] = measure(ref, wav)
        x, y = audio.read(ref), audio.read(wav)
        if len(x) != len(y) or "max_abs" not in pairs["audio"]:
            raise ValueError("unaligned audio")
        spec = [audio.spectrum(x, y, n) for n in (512, 1024, 2048)]
        write(dst / "spectral.json", dict(actual=audio.stats(y, wav), spectra=spec,
                                         transients=audio.transients(x, y, [])))
        limits = LIMITS[dtype]
        row.update(latent_l2=pairs["latent"]["relative_l2"], wav_max_abs=m["max_abs"],
                   wav_snr_db=m["snr_db"], wav_cosine=m["cosine"], lsd_db=spec[1]["log_spectral_distance_db"],
                   wav_within_limits=m["max_abs"] <= limits["audio_abs"] and m["cosine"] >= limits["audio_cosine"]
                   and float(m["relative_l2"]) <= limits["relative_l2"])
    write(dst / "report.json", dict(step=detail, injected=injected, pairs=pairs, codec_math=row["codec_math"]))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--extra", type=Path, help="matching capture_rf.py directory, or full reference audio capture")
    p.add_argument("--temporal", action="store_true", help="focus on 40 RF evaluations and compact captures")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--backend", required=True, choices=("cuda", "vulkan"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--exe", type=Path, default=Path("target/release/irodori.exe"))
    p.add_argument("--modes", nargs="+", choices=MODES,
                   default=["baseline", "text", "mods", "kv_mods", "step_inputs", "velocity", "latent"])
    args = p.parse_args()
    base = json.loads((args.base / "manifest.json").read_text("utf8"))
    opts = base["args"]
    duration_only = all(m.startswith("duration") for m in args.modes)
    if (opts["steps"] != 40 or opts["seed"] != 42 or (opts["trim_tail"] and not duration_only)
            or base["sample_rate"] != 48000
            or base["matmul_tf32"] or base["cudnn_tf32"] or digest(args.base / "audio.wav") != base["wav_sha256"]):
        p.error("expected a valid seed 42 reference, 40 steps, 48 kHz, no trim or TF32")
    args.condition = "speaker" if opts.get("ref_wav") else "prefix" if opts.get("continuation_wav") else None
    if args.condition:
        path = opts.get("ref_wav") or opts.get("continuation_wav")
        if (args.temporal or set(args.modes) - {"baseline", "pcm", "encoded", "reference", args.condition, "latent"}
                or (opts.get("continuation_wav") and (opts.get("ref_wav") or not opts.get("original_text")))):
            p.error(f"audio cases support --modes baseline pcm encoded reference {args.condition} latent")
        if "input_sha256" in base and digest(Path(path)) != base["input_sha256"]:
            p.error("reference WAV changed")
        if "pcm" in args.modes and "reference" not in base["tensors"] and not args.extra:
            p.error("compact PCM injection requires --extra with the same FP32 reference encoder output")
    elif set(args.modes) & {"pcm", "encoded", "reference", "prefix", "speaker"}:
        p.error("audio condition injection requires a matching capture")
    extra = {}
    if args.extra:
        extra = json.loads((args.extra / "manifest.json").read_text("utf8"))
        if not 0 <= extra.get("step", 0) < 40:
            p.error("expected trace step 0 through 39")
        if args.condition and ("reference" not in extra["tensors"] or extra.get("step", 0)):
            p.error("expected full capture of the same reference")
        for name in (("encoder_6", "reference_latent") if args.condition else ("noise", "latent", "audio")):
            if base["tensors"][name]["sha256"] != extra["tensors"][name]["sha256"]:
                p.error("inconsistent base and extra captures")
    elif not args.condition and any(set(watched(m, MODES[m])) - set(base["tensors"]) for m in args.modes):
        p.error("missing --extra for these modes")
    if args.temporal:
        if not args.extra or any(m.startswith("duration") for m in args.modes):
            p.error("--temporal requires a matching --extra and non-duration modes")
        need = {*STEPS, "step_40", *layers("velocity", 40)}
        need.update(name for mode in args.modes for name in MODES[mode])
        if missing := need - set(base["tensors"]) - set(extra["tensors"]):
            p.error(f"missing --all-steps or injection inputs: {sorted(missing)}")
    if "out_proj" in args.modes and "rf_out_norm" not in extra.get("tensors", {}):
        p.error("out_proj requires capture_rf.py with rf_out_norm")
    args.out.mkdir(parents=True)
    write(args.out / "run.json", dict(exe=digest(args.exe), backend=args.backend, dtype=opts["precision"],
          modes=args.modes, step=extra.get("step", 0),
          flags={k: v for k, v in os.environ.items() if k.startswith("IRO_")
                 and k not in {"IRO_TRACE_STEP", "IRO_INJECT_DIR", "IRO_TRACE_FILTER"}}))
    failed = False
    with (args.out / "results.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "frames", "codec_math", "predicted_frames", "text_l2",
            "first_step_diff", "first_velocity_diff",
            "latent_l2", "wav_max_abs", "wav_snr_db", "wav_cosine", "lsd_db", "wav_within_limits"])
        writer.writeheader()
        for mode in args.modes:
            row = run(args, mode, args.out / mode, base, extra, opts)
            writer.writerow(row)
            f.flush()
            print(row, flush=True)
            failed |= not row.get("wav_within_limits", True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
