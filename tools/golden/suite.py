"""Run with compare-suite.ps1. Dev-only subprocesses, always one GPU client at a time."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import mkdtemp

os.environ["OPENBLAS_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # Embedded Windows Python uses an isolated ._pth.
from compare import measure

TEXT = "こんにちは"
STEPS = 40
SEED = 42
CASES = {
    "fp32": {},
    "bf16": {},
    "ref": dict(ref_wav=True, predict=True),
    "tag": dict(predict=True, text="<slow>こんにちは<whisper>世界</whisper></slow>[小声]。"),
    "caption": dict(voice_caption="落ち着いた若い女性の声", style_caption="明るく、ゆっくりと"),
    "continuation": dict(continuation_wav=True, original_text=TEXT, text="今日はいい天気ですね。", predict=True),
    "sway": dict(t_schedule_mode="sway", sway_coeff=-0.75, cfg_scale_text=2.5, cfg_min_t=0.4,
                 cfg_max_t=0.95, truncation_factor=0.9),
    "alternating": dict(cfg_guidance_mode="alternating", cfg_scale_style=3.5, cfg_min_t_style=0.65,
                        cfg_scale_voice=2.5, voice_caption="低い男性の声", style_caption="おだやかに"),
    "rescale": dict(rescale_k=1.1, rescale_sigma=0.9),
    "kv": dict(ref_wav=True, speaker_kv_scale=1.1, speaker_kv_min_t=0.6, speaker_kv_max_layers=4,
               cfg_scale_speaker=4.5),
}
# Regression alarms for these test inputs. They do not certify perceived quality.
LIMITS = {
    "fp32": dict(relative_l2=0.001, latent_abs=0.003, audio_abs=0.001, audio_cosine=0.999999),
    "bf16": dict(relative_l2=0.10, latent_abs=0.35, audio_abs=0.20, audio_cosine=0.995),
}


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False), "utf8")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


FP16_FLAGS = {"vulkan": "IRO_GOLDEN_VULKAN_FP16", "cuda": "IRO_GOLDEN_CUDA_FP16"}


def requested_math(env, backend, dtype=None):
    if dtype == "bf16":
        key = FP16_FLAGS[backend]
        flag = env.get(key, "0")
        if flag not in ("0", "1"):
            raise ValueError(f"{key} must be 0 or 1")
        if flag == "1":
            if backend == "cuda" and env.get("IRO_CUDA_TF32", "0") != "0":
                raise ValueError("conflicting CUDA decoder modes")
            return "fp16_acc32"
    if backend == "vulkan":
        return "fp32" if env.get(FP16_FLAGS[backend]) == "0" else "auto"
    flag = env.get("IRO_CUDA_TF32")
    if flag is None:
        return "auto"
    if flag not in ("0", "1"):
        raise ValueError("IRO_CUDA_TF32 must be 0 or 1")
    return "tf32" if flag == "1" else "fp32"


def decoder_args(mode):
    return [] if mode == "auto" else ["--decoder-math", mode]


def codec_math(stats, expected=None):
    # Legacy binaries only supported strict FP32. A missing field must
    # never validate a requested TF32 run, even with FP32 storage.
    actual = stats.get("codec_math", "fp32")
    backend = stats["backend"]
    supported = stats.get("decoder_tf32_supported")
    if "decoder_tf32_supported" in stats and (type(supported) is not bool or "codec_math" not in stats):
        raise ValueError("expected decoder_tf32_supported bool and explicit codec_math")
    scope = stats.get("decoder_tf32_scope")
    if actual == "fp16_acc32" and (backend not in FP16_FLAGS or stats.get("dtype") != "bf16" or scope != "off"):
        raise ValueError("fp16_acc32 requires CUDA or Vulkan BF16 with TF32 off")
    if scope is not None and (not scope or (scope == "off") != (actual != "tf32")):
        raise ValueError("inconsistent decoder TF32 scope")
    ready = stats.get("decoder_fp16_ready", False)
    if type(ready) is not bool or ready and stats.get("dtype") != "bf16":
        raise ValueError("invalid decoder_fp16_ready")
    if expected == "auto" and ready:
        expected = "fp16_acc32"
    elif expected == "auto":
        # Before capability reporting, the binary selected strict FP32
        # unless TF32 was requested. Use its recorded effective policy.
        expected = actual if supported is None else ("tf32" if backend == "cuda" and supported else "fp32")
    if (stats["codec"] != "fp32" or actual not in ("tf32", "fp32", "fp16_acc32")
            or actual == "tf32" and (backend != "cuda" or supported is False)
            or expected is not None and actual != expected):
        raise ValueError(f"unexpected codec storage/math {stats['codec']}/{actual}, expected fp32/{expected}")
    return actual


def run_metadata(args, backends, jobs):
    # Keep local paths and unrelated environment variables out of run.json.
    # Only record project switches named in the runtime source, not user secrets.
    root = HERE.parents[1]
    keys = {*FP16_FLAGS.values(), "CUDA_VISIBLE_DEVICES", "CUDA_MODULE_LOADING", "CUDA_FORCE_PTX_JIT",
            "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE", "IRODORI_SDPA_CUDNN",
            "IRODORI_SDPA_BUCKETS", "IRODORI_ATTENTION_BACKEND"}
    for directory in ("src", "crates/cuda/src", "crates/vulkan/src"):
        for source in (root / directory).rglob("*.rs"):
            keys.update(re.findall(r'"(IRO_[A-Z0-9_]+)"', source.read_text("utf8")))
    flags = {key: os.environ[key] for key in sorted(keys) if key in os.environ}
    if "IRO_INJECT_DIR" in flags:
        flags["IRO_INJECT_DIR"] = "<set>"
    references = {}
    for case in args.cases:
        manifest = jobs[case][0] / "manifest.json"
        m = json.loads(manifest.read_text("utf8"))
        references[case] = dict(manifest_sha256=digest(manifest), torch=m.get("torch"),
                                dtype=m["args"]["precision"], noise_sha256=m["tensors"]["noise"]["sha256"],
                                wav_sha256=m["wav_sha256"], matmul_tf32=m["matmul_tf32"],
                                cudnn_tf32=m["cudnn_tf32"])
    return dict(started_utc=datetime.now(timezone.utc).isoformat(), exe_sha256=digest(args.exe),
                suite_sha256=digest(HERE / "suite.py"), backends=backends, cases=list(references),
                steps=STEPS, seed=SEED, replay=args.replay, limits=LIMITS, flags=flags,
                requested_codec_math={b: requested_math(os.environ, b, "bf16" if args.cases == ["bf16"] else "fp32")
                                      for b in backends},
                case_codec_math={f"{b}-{c}": requested_math(os.environ, b, c) for b in backends for c in args.cases},
                host=dict(system=platform.system(), version=platform.version(), machine=platform.machine(),
                          python=platform.python_version()), references=references)


def run(cmd, plan=False, log=None, *, env=None):
    cmd = list(map(str, cmd))
    print(subprocess.list2cmdline(cmd), flush=True)
    if not plan:
        if log:
            with log.open("wb") as f:
                subprocess.run(cmd, check=True, stdout=f, env=env)
        else:
            subprocess.run(cmd, check=True, env=env)


def group(name, n):
    return {f"{name}_{i}" for i in range(n)}


def required(case):
    opts = CASES[case]
    keys = {"noise", "time", "in_proj", "out_proj", "latent", "audio"}
    for name, n in (("step", STEPS + 1), ("velocity", STEPS), ("attention", 12),
                    ("block", 12), ("decoder", 25)):
        keys |= group(name, n)
    if opts.get("predict"):
        keys |= group("duration", 3) | {"duration", "duration_token_out_proj"}
    if case == "tag":
        keys |= {"duration_unit_out_proj", "duration_scope_rate_out_proj"}
    if "ref_wav" in opts or "continuation_wav" in opts:
        kind = "speaker" if "ref_wav" in opts else "prefix"
        keys |= {"reference", "reference_latent", kind} | group("encoder", 7) | group(kind, 8)
    branches = ["text"]
    if case == "tag":
        branches.append("plain")
    if "continuation_wav" in opts and opts.get("predict"):
        branches.append("new")
    branches.extend(k for k in ("voice", "style") if k + "_caption" in opts)
    for name in branches:
        keys |= {name, "ids" if name == "text" else name + "_ids",
                 name + "_embeddings", "projected_" + name}
        for i in range(25):
            keys |= {f"{name}_layers.{i}", f"{name}_layers.{i}.attn"}
    return keys


def compare(case, ref, dst, replay=False, backend=None, *, dtype=None, keys=None, expected_math="fp32"):
    dtype = dtype or ("bf16" if case == "bf16" else "fp32")
    limits = LIMITS[dtype]
    pairs, errors = {}, []
    files = [(ref / (k + ".f32"), dst / (k + ".f32")) for k in sorted(required(case) if keys is None else keys)]
    files.append((ref / "audio.wav", dst / "audio.wav"))
    if replay:
        files.append((ref / "audio.wav", dst / "replay.wav"))
    actual_math = actual_scope = None
    if backend:
        for name in (["stats.json", "replay-stats.json"] if replay else ["stats.json"]):
            stats = json.loads((dst / name).read_text("utf8"))
            current = codec_math(stats, expected_math)
            if actual_math is not None and (actual_math != current or actual_scope != stats.get("decoder_tf32_scope")):
                raise ValueError("trace and replay used different decoder math or scope")
            actual_math = current
            actual_scope = stats.get("decoder_tf32_scope")
            if (stats["backend"], stats["dtype"], stats["codec"], stats["sample_rate"],
                stats["last"]["steps"], stats["last"]["seed"]) != (backend, dtype, "fp32", 48000, STEPS, SEED):
                errors.append(name + ": backend, dtype, codec, sample rate, steps or seed mismatch")
    for a, b in files:
        key = b.name
        if not a.is_file() or not b.is_file():
            errors.append(key + ": missing trace")
            continue
        metrics = pairs[key] = measure(a, b)
        if "error" in metrics or "empty" in metrics:
            errors.append(key + ": " + metrics.get("error", "empty trace"))
            continue
        if key in {"noise.f32", "ids.f32"} or key.endswith("_ids.f32"):
            if not metrics["bitwise_file"]:
                errors.append(key + ": expected bitwise identity")
        if float(metrics["relative_l2"]) > limits["relative_l2"]:
            errors.append(key + ": relative_l2")
        if key == "latent.f32" and metrics["max_abs"] > limits["latent_abs"]:
            errors.append(key + ": max_abs")
        if key in {"audio.f32", "audio.wav", "replay.wav"}:
            if metrics["max_abs"] > limits["audio_abs"] or metrics["cosine"] < limits["audio_cosine"]:
                errors.append(key + ": max_abs or cosine")
    report = dict(case=case, limits=limits, errors=errors, pairs=pairs,
                  codec_math=actual_math, decoder_tf32_scope=actual_scope)
    write(dst / "report.json", report)
    print(f"{case}: {len(pairs)} pairs, {len(errors)} errors. {dst / 'report.json'}")
    for error in errors:
        print(error)
    return errors


def provenance(reference):
    # Run verify-models.ps1 separately to check all payload hashes against a
    # trusted lock. Here we detect normal file changes without scanning 5 GiB.
    files = [HERE / "capture.py", reference / "models-lock.json"]
    files.extend(sorted((reference / "irodori_tts").rglob("*.py")))
    source = {str(path): digest(path) for path in files}
    models = {}
    for row in json.loads((reference / "models-lock.json").read_text("utf8")):
        if row["path"] == "README.md":
            continue
        path = reference / "models" / row["repo"].split("/")[-1] / row["path"]
        info = path.stat()
        if info.st_size != row["size"]:
            raise RuntimeError(f"wrong size: {path}")
        models[str(path)] = [info.st_size, info.st_mtime_ns]
    return dict(source=source, models=models)


def verify(ref, case):
    manifest = json.loads((ref / "manifest.json").read_text("utf8"))
    if manifest["matmul_tf32"] or manifest["cudnn_tf32"]:
        raise RuntimeError(f"{case}: TF32 was enabled in capture")
    if manifest["args"]["steps"] != STEPS or manifest["args"]["seed"] != SEED or manifest["sample_rate"] != 48000:
        raise RuntimeError(f"{case}: steps, seed or sample rate mismatch")
    for key in required(case):
        if digest(ref / (key + ".f32")) != manifest["tensors"][key]["sha256"]:
            raise RuntimeError(f"corrupt golden {case}/{key}.f32")
    if digest(ref / "audio.wav") != manifest["wav_sha256"]:
        raise RuntimeError(f"corrupt golden {case}/audio.wav")


def prepare(args, case, spec, *, dtype=None, reference_audio=None):
    ref = args.out / "python" / case
    dtype = dtype or ("bf16" if case == "bf16" else "fp32")
    common = ["--text", spec.pop("text", TEXT), "--steps", str(STEPS), "--seed", str(SEED)]
    predict = spec.pop("predict", False)
    if not predict:
        common += ["--seconds", "2"]
    py = ["--reference", str(args.reference), "--precision", dtype, "--no-tf32", "--out", str(ref), *common]
    if predict:
        py.append("--predict")
    for key in ("ref_wav", "continuation_wav"):
        if key in spec:
            spec[key] = str(reference_audio or args.out / "python" / "fp32" / "audio.wav")
    for key, value in spec.items():
        py += ["--" + key.replace("_", "-"), str(value)]
    rust = [args.exe, "synthesize", "--models", args.reference / "models", "--dtype", dtype,
            *common, "--no-trim", "--noise", ref / "noise.f32",
            "--params", json.dumps(spec, ensure_ascii=False, separators=(",", ":"))]
    return ref, rust, py


def captures(args, directory):
    jobs = {}
    source = None if args.plan else provenance(args.reference)
    base = args.out / "python" / "fp32" / "audio.wav"
    command = [sys.executable, "-B", "-X", "utf8", HERE / "capture.py"]

    def identity(case):
        requires_base = {"ref_wav", "continuation_wav"}.intersection(CASES[case])
        audio = digest(base) if requires_base and base.is_file() else None
        return dict(source=source, arguments=jobs[case][2], audio=audio)

    # Capture all FP32 jobs in one process, then release it before BF16 and Rust.
    for dtype in ("fp32", "bf16"):
        pending = []
        for case, opts in CASES.items():
            if (case == "bf16") != (dtype == "bf16"):
                continue
            dependency = case == "fp32" and {"ref", "continuation", "kv"}.intersection(args.cases)
            if case not in args.cases and not dependency:
                continue
            jobs[case] = prepare(args, case, opts.copy())
            ref, _, py = jobs[case]
            cache = ref / "suite.json"
            stale_base = "fp32" in pending and ("ref_wav" in opts or "continuation_wav" in opts)
            if args.plan:
                run([*command, *py], plan=True)
            elif (args.refresh or stale_base or not cache.is_file()
                  or json.loads(cache.read_text("utf8")) != identity(case)):
                if args.reuse_only:
                    raise RuntimeError(f"no matching golden for {case}, rerun without -ReuseOnly")
                cache.unlink(missing_ok=True)
                pending.append(case)
            else:
                verify(ref, case)
                print(f"Verified cached golden {ref}")
        if pending:
            path = directory / f"{dtype}-capture.json"
            write(path, [jobs[k][2] for k in pending])
            run([*command, "--batch", path])
            for case in pending:
                ref = jobs[case][0]
                verify(ref, case)
                write(ref / "suite.json", identity(case))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("cuda", "vulkan", "both"), default="both")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--replay", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refresh", action="store_true")
    mode.add_argument("--reuse-only", action="store_true")
    args = parser.parse_args()
    args.out, args.reference, args.exe = (path.resolve() for path in (args.out, args.reference, args.exe))
    backends = ["cuda", "vulkan"] if args.backend == "both" else [args.backend]
    if not args.plan:
        if not args.exe.is_file():
            parser.error(f"missing executable {args.exe}")
        args.out.mkdir(parents=True, exist_ok=True)
        directory = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=args.out))
    else:
        directory = args.out / "plan"
    jobs = captures(args, directory)
    if not args.plan:
        metadata = run_metadata(args, backends, jobs)
        write(directory / "run.json", metadata)

    def synth(command, log):
        # A release rebuild during a long suite must not mix results from two binaries.
        if not args.plan and digest(args.exe) != metadata["exe_sha256"]:
            raise ValueError("executable SHA256 changed during suite")
        run(command, args.plan, log)
        if not args.plan and digest(args.exe) != metadata["exe_sha256"]:
            raise ValueError("executable SHA256 changed during synthesis")

    results = {}
    for case, (ref, rust, _) in jobs.items():
        if case not in args.cases:
            continue
        for backend in backends:
            key = f"{backend}-{case}"
            dst = directory / key
            if not args.plan:
                dst.mkdir()
            # Only the bf16 case uses a BF16 main model in the base suite.
            mode = requested_math(os.environ, backend, case)
            cmd = [*rust, "--backend", backend, *decoder_args(mode)]
            try:
                synth([*cmd, "--tile", 0, "--trace", dst, "--output", dst / "audio.wav"], dst / "stats.json")
                if args.replay:
                    synth([*cmd, "--output", dst / "replay.wav"], dst / "replay-stats.json")
                if not args.plan:
                    results[key] = compare(case, ref, dst, args.replay, backend,
                                           expected_math=metadata["case_codec_math"][key])
                run([sys.executable, "-B", HERE / "audio.py", ref / "audio.wav", dst / "audio.wav",
                     "--report", dst / "spectral.json"], args.plan, dst / "spectral.log")
            except (subprocess.CalledProcessError, ValueError, OSError) as e:
                results.setdefault(key, []).append(str(e))
                print(e, file=sys.stderr)
            if not args.plan:
                write(directory / "summary.json", results)
    print(directory)
    return int(any(results.values()))


if __name__ == "__main__":
    sys.exit(main())
