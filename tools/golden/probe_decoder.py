"""Decode an existing strict golden latent twice, varying cuDNN TF32 only.

CPU comparison is separate from GPU capture. Hooks synchronize the GPU and
copy intermediate tensors, so these runs must never be used for timing.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import suite
import audio
import candidates
import numpy as np


def read(path):
    return json.loads(path.read_text("utf8"))


def source(root):
    m = read(root / "manifest.json")
    args = m["args"]
    if (m["matmul_tf32"] or m["cudnn_tf32"] or m["sample_rate"] != 48000
            or args["precision"] not in suite.LIMITS or args["steps"] != 40 or args["seed"] != 42
            or args["trim_tail"] or args.get("continuation_wav")):
        raise ValueError("expected strict 48 kHz, seed 42, 40-step golden without trimming or history")
    for key in ("noise", "latent", "audio"):
        if suite.digest(root / f"{key}.f32") != m["tensors"][key]["sha256"]:
            raise ValueError(f"corrupt {key}")
    if suite.digest(root / "audio.wav") != m["wav_sha256"]:
        raise ValueError("corrupt golden WAV")
    z = np.fromfile(root / "latent.f32", "<f4").reshape(-1, 32)
    if (not np.isfinite(z).all() or not 1 <= len(z) <= 1500
            or (root / "audio.f32").stat().st_size != len(z) * 1920 * 4):
        raise ValueError("invalid latent or non-integral frame count")
    return m, z


def capture(args, m, z, keys):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.reference.resolve()))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if os.environ.get("NVIDIA_TF32_OVERRIDE") is not None:
        raise ValueError("unset NVIDIA_TF32_OVERRIDE for the A/B comparison")
    import torch
    from irodori_tts.audio_io import save_wav
    from irodori_tts.codec import DACVAECodec

    weights = args.reference / "models/Semantic-DACVAE-Japanese-32dim/weights.pth"
    if not weights.is_file() or not torch.backends.cudnn.is_available():
        raise ValueError("local DACVAE weights and cuDNN required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    codec = DACVAECodec.load(str(weights.resolve()), device="cuda", dtype=torch.float32)
    if codec.dtype != torch.float32 or codec.sample_rate != 48000 or len(codec.model.decoder.model) != 25:
        raise ValueError("expected compact FP32 25-layer DACVAE")
    latent = torch.from_numpy(z).unsqueeze(0).to("cuda")
    args.out.mkdir(parents=True)
    run = dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               device=torch.cuda.get_device_name(), weights_sha256=suite.digest(weights),
               dtype=m["args"]["precision"], frames=len(z), keys=keys,
               manifest_sha256=suite.digest(args.golden / "manifest.json"),
               noise_sha256=m["tensors"]["noise"]["sha256"], latent_sha256=m["tensors"]["latent"]["sha256"])
    suite.write(args.out / "run.json", run)
    layers = {"out_proj": codec.model.quantizer.out_proj}
    layers.update({f"decoder_{i}": layer for i, layer in enumerate(codec.model.decoder.model)})
    for policy in ("strict", "cudnn_tf32"):
        dst = args.out / policy
        dst.mkdir()
        hashes = {}
        torch.backends.cudnn.allow_tf32 = policy == "cudnn_tf32"

        def save(name, value):
            if name in hashes or value.dtype != torch.float32:
                raise ValueError(f"unexpected tensor {name}")
            data = value.detach().cpu().contiguous().numpy()
            if not np.isfinite(data).all():
                raise ValueError(f"nonfinite {name}")
            path = dst / f"{name}.f32"
            data.tofile(path)
            hashes[name] = suite.digest(path)

        with torch.inference_mode(), ExitStack() as stack:
            for name in keys:
                def hook(module, inputs, output, key=name):
                    save(key, output.transpose(1, 2))
                stack.callback(layers[name].register_forward_hook(hook).remove)
            y = codec.decode_latent(latent)[0].cpu()
        if (tuple(y.shape) != (1, len(z) * 1920) or set(hashes) != set(keys)
                or torch.backends.cuda.matmul.allow_tf32
                or torch.backends.cudnn.allow_tf32 != (policy == "cudnn_tf32")):
            raise ValueError("missing layers, unexpected length or math setting")
        save("audio", y)
        wav = save_wav(dst / "audio.wav", y, 48000)
        suite.write(dst / "manifest.json", dict(matmul_tf32=False, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                    hashes=hashes, wav_sha256=suite.digest(wav)))
        print(policy, hashes["audio"], flush=True)
        if policy == "strict":
            changed = [key for key, sha in hashes.items()
                       if key in m["tensors"] and sha != m["tensors"][key]["sha256"]]
            if changed or suite.digest(wav) != m["wav_sha256"]:
                raise ValueError(f"strict playback changed tensors {changed} or WAV")


def inject(args, run):
    m, z = source(args.inject)
    cfg = m["args"]
    if (suite.digest(args.inject / "manifest.json") != run["manifest_sha256"]
            or cfg["precision"] != "bf16" or cfg["seconds"] != len(z) / 25
            or any(cfg.get(key) for key in ("predict", "ref_wav", "style_caption", "voice_caption"))):
        raise ValueError("use the original fixed-duration BF16 golden with text alone")
    _, flags = args.variant
    if "IRO_CUDA_TF32" in flags:
        raise ValueError("select decoder math with --decoder-math")
    dst = args.out / "rust"
    dst.mkdir()
    args.models = args.reference / "models"
    exe_sha = suite.digest(args.exe)
    env = {k: v for k, v in os.environ.items() if not k.startswith("IRO_")}
    env.update(flags, IRO_CUDA_TF32="1" if args.decoder_math == "tf32" else "0",
               IRO_TRACE_FILTER=",".join(["noise", "latent", *run["keys"]]))
    env[suite.FP16_FLAGS["cuda"]] = "1" if args.decoder_math == "fp16_acc32" else "0"
    common = ["--text", cfg["text"], "--noise", args.inject / "noise.f32", "--seconds", str(cfg["seconds"])]
    with TemporaryDirectory(dir=dst) as tmp:
        # Device::dump stores the pre-injection latent in the trace. Verify
        # the actual input separately and never overwrite the saved trace.
        latent = Path(tmp) / "latent.f32"
        shutil.copyfile(args.inject / "latent.f32", latent)
        if suite.digest(latent) != run["latent_sha256"]:
            raise ValueError("latent hash mismatch")
        env["IRO_INJECT_DIR"] = tmp
        extra = ["--trace", dst, "--output", dst / "audio.wav"]
        if run["keys"]:
            extra.extend(["--tile", "0"])
        stats = candidates.synth(args, "cuda", common, env, dst, "stats", extra)
    injected = [s for s in (dst / "stats.log").read_text("utf8").splitlines() if s.startswith("injected ")]
    if (injected != [f"injected latent {len(z)}x32"] or stats["last"]["samples"] != len(z) * 1920
            or suite.digest(dst / "noise.f32") != run["noise_sha256"] or suite.digest(args.exe) != exe_sha):
        raise ValueError("wrong injection, noise, sample count or executable")
    return dst, dict(codec_math=suite.codec_math(stats), decoder_tf32_scope=stats.get("decoder_tf32_scope"),
                     exe_sha256=exe_sha, flags=flags,
                     injected_sha256=run["latent_sha256"], computed_sha256=suite.digest(dst / "latent.f32"))


def compare(args):
    run = read(args.compare / "run.json")
    keys = [*run["keys"], "audio"]
    limits = suite.LIMITS[run["dtype"]]
    strict, allowed = (args.compare / part for part in ("strict", "cudnn_tf32"))
    tests = [("strict_vs_allowed", strict, allowed)]
    report = dict(limits=limits, errors=[], tests={}, source=run)
    for base in (strict, allowed):
        meta = read(base / "manifest.json")
        if (meta["matmul_tf32"] or meta["cudnn_tf32"] != (base == allowed)
                or meta["wav_sha256"] != suite.digest(base / "audio.wav")
                or any(meta["hashes"][key] != suite.digest(base / f"{key}.f32") for key in keys)):
            raise ValueError("invalid decoder capture")
    args.out.mkdir(parents=True)
    if args.inject:
        args.rust, report["rust"] = inject(args, run)
    elif args.rust:
        if suite.digest(args.rust / "latent.f32") != run["latent_sha256"]:
            raise ValueError("Rust latent differs from Python. Use --inject to force the same input")
        stats = read(args.rust / "stats.json")
        report["rust"] = dict(codec_math=suite.codec_math(stats), backend=stats["backend"],
                              decoder_tf32_scope=stats.get("decoder_tf32_scope"))
    if args.rust:
        tests.extend([("strict_vs_rust", strict, args.rust), ("allowed_vs_rust", allowed, args.rust)])
    for name, a, b in tests:
        pairs = {key: suite.measure(a / f"{key}.f32", b / f"{key}.f32") for key in keys}
        pairs["audio.wav"] = suite.measure(a / "audio.wav", b / "audio.wav")
        for key, metrics in pairs.items():
            if ("max_abs" not in metrics or float(metrics["relative_l2"]) > limits["relative_l2"]
                    or key in ("audio", "audio.wav") and (metrics["max_abs"] > limits["audio_abs"]
                                                        or metrics["cosine"] < limits["audio_cosine"])):
                report["errors"].append(f"{name}/{key}")
        x, y = audio.read(a / "audio.wav"), audio.read(b / "audio.wav")
        if len(x) != run["frames"] * 1920 or len(y) != len(x):
            raise ValueError("sample count mismatch")
        report["tests"][name] = dict(pairs=pairs, actual=audio.stats(y, b / "audio.wav"),
                                     spectra=[audio.spectrum(x, y, n) for n in (512, 1024, 2048)],
                                     transients=audio.transients(x, y, []))
        print(name, "audio SNR", pairs["audio"].get("snr_db"), "WAV SNR", pairs["audio.wav"].get("snr_db"))
    suite.write(args.out / "report.json", report)
    return int(bool(report["errors"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--golden", type=Path, help="strict Python capture with latent.f32")
    mode.add_argument("--compare", type=Path, help="offline comparison of a decoder capture")
    p.add_argument("--reference", type=Path, required=True)
    rust = p.add_mutually_exclusive_group()
    rust.add_argument("--rust", type=Path, help="also compare a Rust trace with identical latent.f32")
    rust.add_argument("--inject", type=Path, help="run Rust CUDA with --compare and inject the original golden latent")
    p.add_argument("--exe", type=Path, default=Path("target/release/irodori.exe"))
    p.add_argument("--decoder-math", choices=("fp32", "tf32", "fp16_acc32"), default="fp32")
    p.add_argument("--variant", type=candidates.variant, default=("default", {}))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layers", choices=("all", "none"), help="default all up to 64 frames, otherwise none")
    p.add_argument("--plan", action="store_true", help="validate a golden and show selected layers on CPU")
    args = p.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.reference.resolve()):
        p.error("choose a fresh output directory outside the Python project")
    if args.compare:
        if args.plan or args.layers:
            p.error("--plan and --layers apply to --golden only")
        return compare(args)
    if args.rust or args.inject:
        p.error("--rust and --inject require --compare")
    m, z = source(args.golden)
    full = args.layers == "all" if args.layers else len(z) <= 64
    keys = ["out_proj", *(f"decoder_{i}" for i in range(25))] if full else []
    print(len(z), "frames,", len(keys), "intermediate tensors per decode")
    if not args.plan:
        capture(args, m, z, keys)
    return 0


if __name__ == "__main__":
    sys.exit(main())
