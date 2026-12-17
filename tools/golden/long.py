"""Compact 60 s same-noise regression. Capture and replay run in separate processes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import candidates
import suite
import audio
import numpy as np

TEXT = (HERE.parents[1] / "benchmarks/long.txt").read_text("utf8").strip()
VELOCITIES = (0, 19, 20, 39)
STEPS = (0, 1, 19, 20, 21, 39, 40)
KEYS = ("ids", "text", "projected_text", "noise", "latent", "audio",
        *(f"velocity_{i}" for i in VELOCITIES), *(f"step_{i}" for i in STEPS))
PARAMS = dict(text=TEXT, steps=40, seed=42, seconds=60, precision="bf16", trim_tail=False)
SAMPLES = 60 * 48000


def capture(root, dst):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    from irodori_tts import generation
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest, save_wav

    dst.mkdir(parents=True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    rt = InferenceRuntime.from_key(RuntimeKey(
        checkpoint=str(root / "models/Irodori-TTS-v5-Small/model.safetensors"),
        codec_repo=str(root / "models/Semantic-DACVAE-Japanese-32dim/weights.pth"),
        model_precision="bf16", model_device="cuda", codec_device="cuda"))
    model = rt.model
    model.velocity_graphs = None
    tensors = {}

    def save(key, x):
        if key in tensors:
            raise ValueError(f"duplicate {key}")
        a = x.detach().float().cpu().contiguous().numpy()
        if not np.isfinite(a).all():
            raise ValueError(f"nonfinite {key}")
        a.tofile(dst / f"{key}.f32")
        tensors[key] = dict(shape=list(a.shape), dtype=str(x.dtype), sha256=hashlib.sha256(a).hexdigest())

    encode, velocity, sample = model._encode_tokens, model.velocity, generation.sample_euler_rf_cfg
    calls = 0

    def tokens(projector, backbone, ids, mask):
        result = encode(projector, backbone, ids, mask)
        if projector is model.text_encoder:
            save("ids", ids)
            save("projected_text", result)
        return result

    def evaluate(x, t, conditions, *a, **kw):
        nonlocal calls
        if calls in STEPS:
            save(f"step_{calls}", x[0])
        v = velocity(x, t, conditions, *a, **kw)
        if calls in VELOCITIES:
            save(f"velocity_{calls}", v)
        calls += 1
        return v

    def trace(model, conditions, mask, **kw):
        save("text", conditions.text)
        save("noise", kw["initial_noise"])
        z = sample(model, conditions, mask, **kw)
        if calls != 40:
            raise ValueError(f"expected 40 independent CFG evaluations, got {calls}")
        save("step_40", z)
        save("latent", z)
        return z

    with patch.object(model, "_encode_tokens", tokens), patch.object(model, "velocity", evaluate), \
            patch.object(generation, "sample_euler_rf_cfg", trace):
        result = rt.synthesize(SamplingRequest(text=TEXT, seconds=60, seed=42, num_steps=40, trim_tail=False))
    save("audio", result.audio)
    wav = save_wav(dst / "audio.wav", result.audio, result.sample_rate)
    suite.write(dst / "manifest.json", dict(args=PARAMS, tensors=tensors, torch=torch.__version__,
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                sample_rate=result.sample_rate, wav_sha256=suite.digest(wav)))


def verify(root):
    m = json.loads((root / "manifest.json").read_text("utf8"))
    if (m["args"] != PARAMS or m["sample_rate"] != 48000 or m["matmul_tf32"] or m["cudnn_tf32"]
            or suite.digest(root / "audio.wav") != m["wav_sha256"] or len(audio.read(root / "audio.wav")) != SAMPLES):
        raise ValueError("expected BF16, 40 steps, seed 42, 60 s, 48 kHz, no trim, no TF32, original text and WAV")
    for key in KEYS:
        f = root / f"{key}.f32"
        if suite.digest(f) != m["tensors"][key]["sha256"]:
            raise ValueError(f"corrupt {f}")
        if key in {"noise", "latent", "audio"} and f.stat().st_size != 4 * (SAMPLES if key == "audio" else 1500 * 32):
            raise ValueError(f"wrong length {f}")
    print(f"Verified {len(KEYS)} tensors and {SAMPLES} PCM samples in {root}", flush=True)


def seam_offsets(step, compact, window=0):
    """Match decode_tiles and tail_tiles, including the optional fixed CUDA window."""
    if window and (window != 120 or step < 1024 or not compact):
        raise ValueError("invalid decoder_window, tile or compact_tail in runtime stats")
    if step == 0:
        return []
    if window:
        # Both halos are retained during decoding. Tail starts are relative
        # to the kept region, including a left-shifted final window.
        # Smaller tiles keep the 102-frame stride of the 4096 layout.
        block = max(102, min(step * 3 // 120, window - 16))
    else:
        block = ((step + 119) // 120) * 3
        if 1500 <= block:
            return list(range(step * 16, SAMPLES, step * 16))
        if compact:
            block = step * 3 // 120
    cuts = set()
    for start in range(0, 1500, block):
        left = start if compact else max(0, start - 8)
        end = min(1500, start + block)
        if start:
            cuts.add(start * 1920)
        for i in range(left * 1920, end * 1920, step * 16):
            if i > start * 1920:
                cuts.add(i)
    return sorted(cuts)


def replay(args):
    ref, out = args.golden, args.out
    out.mkdir(parents=True)
    label, flags = args.variant
    env = {k: v for k, v in os.environ.items() if not k.startswith("IRO_")}
    env.update(flags)
    suite.write(out / "run.json", dict(label=label, flags=flags, backend=args.backend,
                requested_codec_math=suite.requested_math(env, args.backend, "bf16"),
                exe_sha256=suite.digest(args.exe), manifest_sha256=suite.digest(ref / "manifest.json")))
    common = ["--text", TEXT, "--noise", ref / "noise.f32", "--seconds", "60"]
    wav = out / "replay.wav"
    stats = candidates.synth(args, args.backend, common, env, out, "replay-stats", ["--output", wav])
    errors, pairs = [], {}
    limits = suite.LIMITS["bf16"]

    def compare(name, source, actual):
        m = pairs[name] = suite.measure(source, actual)
        if "max_abs" not in m:
            suite.write(out / "report.json", dict(pairs=pairs, limits=limits, errors=errors + [name + ": invalid"]))
            raise ValueError(f"invalid comparison {name}: {m}")
        if name in {"ids", "noise"} and not m["bitwise_file"]:
            errors.append(name + ": expected bitwise identity")
        if float(m["relative_l2"]) > limits["relative_l2"]:
            errors.append(name + ": relative_l2")
        if name == "latent" and m["max_abs"] > limits["latent_abs"]:
            errors.append(name + ": max_abs")
        if name == "audio" or name.endswith(".wav"):
            if m["max_abs"] > limits["audio_abs"] or m["cosine"] < limits["audio_cosine"]:
                errors.append(name + ": max_abs or cosine")
        print(name, m["different_values"], m["relative_l2"], m["snr_db"], flush=True)

    with TemporaryDirectory(dir=out) as tmp:
        trace = Path(tmp)
        traced = candidates.synth(args, args.backend, common, dict(env, IRO_TRACE_FILTER=",".join(KEYS)),
                    out, "trace-stats", ["--output", trace / "audio.wav", "--trace", trace])
        suite.codec_math(traced, suite.codec_math(stats))
        if stats.get("decoder_tf32_scope") != traced.get("decoder_tf32_scope"):
            raise ValueError("trace and replay used different TF32 scopes")
        for run in (stats, traced):
            if (run["last"]["frames"], run["last"]["samples"]) != (1500, SAMPLES):
                raise ValueError("wrong output length")
        for key in KEYS:
            compare(key, ref / f"{key}.f32", trace / f"{key}.f32")
        compare("trace.wav", ref / "audio.wav", trace / "audio.wav")
        compare("replay.wav", ref / "audio.wav", wav)
        compare("trace_vs_replay.wav", trace / "audio.wav", wav)
    suite.write(out / "report.json", dict(pairs=pairs, limits=limits, errors=errors, codec_math=suite.codec_math(stats),
                                         decoder_tf32_scope=stats.get("decoder_tf32_scope")))
    x, y = audio.read(ref / "audio.wav"), audio.read(wav)
    step = stats["last"]["tile"]
    compact = flags.get("IRO_COMPACT_TAIL")
    # Older stats omit the adapter's tile policy. Mark the union as candidates
    # rather than infer the policy from the Vulkan backend name.
    if "compact_tail" in stats["last"]:
        layouts = [stats["last"]["compact_tail"]]
    elif step < 1024 or args.backend == "cuda" and compact is None:
        layouts = [False]
    else:
        layouts = [compact == "1"] if compact is not None else [False, True]
    window = stats["last"].get("decoder_window", 0)
    if window and (args.backend != "cuda" or suite.codec_math(stats) not in ("tf32", "fp16_acc32")):
        raise ValueError("unexpected decoder_window for backend or decoder math")
    cuts = sorted({i for layout in layouts for i in seam_offsets(step, layout, window)})
    suite.write(out / "spectral.json", dict(reference=audio.stats(x, ref / "audio.wav"),
                actual=audio.stats(y, wav), spectra=[audio.spectrum(x, y, n) for n in (512, 1024, 2048)],
                candidate_compact_layouts=layouts, tile=step, decoder_window=window,
                transients=audio.transients(x, y, cuts)))
    print(errors)
    return int(bool(errors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--golden", type=Path, required=True)
    p.add_argument("--capture", type=Path, metavar="REFERENCE", help="create a new Python capture, then exit")
    p.add_argument("--verify", action="store_true", help="verify an existing capture offline")
    p.add_argument("--exe", type=Path, default=Path("target/release/irodori.exe"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--backend", choices=("cuda", "vulkan"))
    p.add_argument("--variant", type=candidates.variant, action="append", help="repeat to run candidates serially")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.capture:
        if args.golden.exists() or args.golden.resolve().is_relative_to(args.capture.resolve()):
            p.error("choose a new golden directory outside the reference project")
        capture(args.capture.resolve(), args.golden)
    verify(args.golden)
    if args.capture or args.verify:
        return 0
    if not args.out or not args.backend:
        p.error("replay requires --backend and --out")
    variants = args.variant or [candidates.variant("default")]
    if len(variants) == 1:
        args.variant = variants[0]
        return replay(args)
    if len({name.lower() for name, _ in variants}) != len(variants):
        p.error("variant names must be unique")
    args.out.mkdir(parents=True)
    fields = ["variant", "backend", "codec_math", "text_l2", "velocity0_l2", "velocity20_l2", "latent_l2", "audio_snr",
              "replay_snr", "replay_lsd", "pcm_rail_count", "nan", "inf", "trace_replay_exact", "sha256", "errors"]
    failed = False
    with (args.out / "results.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for variant in variants:
            dst = args.out / variant[0]
            params = argparse.Namespace(**dict(vars(args), variant=variant, out=dst))
            row = dict(variant=variant[0], backend=args.backend)
            try:
                replay(params)
                report = json.loads((dst / "report.json").read_text("utf8"))
                spec = json.loads((dst / "spectral.json").read_text("utf8"))
                pairs = report["pairs"]
                wav = pairs["replay.wav"]
                row.update(codec_math=report["codec_math"], text_l2=pairs["text"]["relative_l2"], latent_l2=pairs["latent"]["relative_l2"],
                           velocity0_l2=pairs["velocity_0"]["relative_l2"], velocity20_l2=pairs["velocity_20"]["relative_l2"],
                           audio_snr=pairs["audio"]["snr_db"], replay_snr=wav["snr_db"],
                           replay_lsd=spec["spectra"][1]["log_spectral_distance_db"],
                           pcm_rail_count=spec["actual"]["pcm_rail_count"], sha256=wav["actual"]["sha256"],
                           nan=pairs["audio"]["actual"]["nan"], inf=pairs["audio"]["actual"]["inf"],
                           trace_replay_exact=pairs["trace_vs_replay.wav"]["bitwise_file"],
                           errors=" | ".join(report["errors"]))
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                row["errors"] = str(error)
            writer.writerow(row)
            f.flush()
            failed |= bool(row["errors"])
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
