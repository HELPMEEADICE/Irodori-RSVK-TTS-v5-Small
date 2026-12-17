"""Additional compact BF16 cases. Independent captures, no writes to the original suite."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import suite
import candidates
import audio

CASES = ("ref", "tag", "continuation", "caption", "alternating")


def keys(case):
    # Retain every condition and predictor output. Sample the large encoder,
    # decoder, transformer and temporal sequences at explicit checkpoints.
    want = {"ids", "text", "time", "noise", "latent", "audio", "in_proj", "out_proj",
            "attention_0", "block_0", "block_11", "decoder_24", "encoder_6", "reference_latent",
            "speaker", "prefix", "plain", "new", "voice", "style",
            *(f"step_{i}" for i in (0, 1, 19, 20, 21, 39, 40)),
            *(f"velocity_{i}" for i in (0, 19, 20, 39))}
    return {k for k in suite.required(case) if k in want or k.endswith("_ids")
            or k.startswith(("duration", "projected_"))}


def prepare(args, case):
    return suite.prepare(argparse.Namespace(reference=args.reference, out=args.golden, exe=args.exe),
                         case, suite.CASES[case].copy(), dtype="bf16", reference_audio=args.audio)


def verify(args, case):
    ref, _, _ = prepare(args, case)
    m = json.loads((ref / "manifest.json").read_text("utf8"))
    cfg = m["args"]
    if (cfg["precision"] != "bf16" or cfg["steps"] != 40 or cfg["seed"] != 42 or cfg["trim_tail"]
            or m["matmul_tf32"] or m["cudnn_tf32"] or m["sample_rate"] != 48000
            or cfg["predict"] != suite.CASES[case].get("predict", False)
            or not cfg["predict"] and cfg["seconds"] != 2
            or cfg["text"] != suite.CASES[case].get("text", suite.TEXT)
            or m["wav_sha256"] != suite.digest(ref / "audio.wav")):
        raise ValueError(f"incorrect settings or audio in {case}")
    for key, value in suite.CASES[case].items():
        if key in ("ref_wav", "continuation_wav"):
            if not cfg[key] or m["input_sha256"] != suite.digest(args.audio):
                raise ValueError(f"reference changed in {case}")
        elif cfg[key] != value:
            raise ValueError(f"different {case} option {key}")
    for name in keys(case):
        if suite.digest(ref / (name + ".f32")) != m["tensors"][name]["sha256"]:
            raise ValueError(f"corrupt {case} tensor {name}")


def capture(args):
    # Keep capture.py and the existing suite's cache identity unchanged. Its
    # full dumps are temporary and are validated before selecting checkpoints.
    args.golden.mkdir(parents=True)
    with TemporaryDirectory(dir=args.golden) as temp:
        batch = []
        for case in args.cases:
            _, _, py = prepare(args, case)
            py[py.index("--out") + 1] = str(Path(temp) / case)
            batch.append(py)
        jobs = Path(temp) / "jobs.json"
        suite.write(jobs, batch)
        env = os.environ.copy()
        for name in ("HF_HOME", "TORCH_HOME", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR",
                     "TORCH_EXTENSIONS_DIR", "XDG_CACHE_HOME"):
            env[name] = str(Path(temp).resolve() / name.lower())
        subprocess.run([sys.executable, "-B", "-X", "utf8", HERE / "capture.py", "--batch", jobs],
                       env=env, check=True)
        for case in args.cases:
            src = Path(temp) / case
            dst = args.golden / "python" / case
            suite.verify(src, case)
            dst.mkdir(parents=True)
            m = json.loads((src / "manifest.json").read_text("utf8"))
            m["tensors"] = {k: m["tensors"][k] for k in sorted(keys(case))}
            if case in ("ref", "continuation"):
                m["input_sha256"] = suite.digest(args.audio)
            for file in ("audio.wav", *(k + ".f32" for k in m["tensors"])):
                shutil.copyfile(src / file, dst / file)
            suite.write(dst / "manifest.json", m)
            verify(args, case)


def replay(args):
    args.out.mkdir(parents=True)
    name, flags = args.variant
    env = {k: v for k, v in os.environ.items() if not k.startswith("IRO_")}
    env.update(flags)
    backends = ("cuda", "vulkan") if args.backend == "both" else (args.backend,)
    suite.write(args.out / "run.json", dict(candidate=name, flags=flags,
                requested_codec_math={b: suite.requested_math(env, b, "bf16") for b in backends},
                exe_sha256=suite.digest(args.exe), limits=suite.LIMITS["bf16"]))
    summary = {}
    for case in args.cases:
        ref, rust, _ = prepare(args, case)
        for backend in backends:
            key = f"{backend}-{case}"
            dst = args.out / key
            dst.mkdir()
            mode = suite.requested_math(env, backend, "bf16")
            cmd = [*rust, "--backend", backend, *suite.decoder_args(mode)]
            try:
                for trace in (True, False):
                    stem, wav = ("stats", "audio.wav") if trace else ("replay-stats", "replay.wav")
                    params = ["--trace", dst, "--tile", "0"] if trace else []
                    runenv = dict(env, IRO_TRACE_FILTER=",".join(sorted(keys(case)))) if trace else env
                    with (dst / f"{stem}.json").open("wb") as out, (dst / f"{stem}.log").open("wb") as log:
                        subprocess.run([*cmd, *params, "--output", dst / wav], env=runenv,
                                       check=True, stdout=out, stderr=log)
                summary[key] = suite.compare(case, ref, dst, replay=True, backend=backend,
                                             dtype="bf16", keys=keys(case), expected_math=mode)
                x, y = audio.read(ref / "audio.wav"), audio.read(dst / "replay.wav")
                if len(x) != len(y):
                    raise ValueError("unaligned audio")
                suite.write(dst / "spectral.json", dict(actual=audio.stats(y, dst / "replay.wav"),
                            spectra=[audio.spectrum(x, y, n) for n in (512, 1024, 2048)],
                            transients=audio.transients(x, y, [])))
            except (OSError, subprocess.CalledProcessError, ValueError) as error:
                summary.setdefault(key, []).append(str(error))
                print(key, error, file=sys.stderr)
            suite.write(args.out / "summary.json", summary)
    return int(any(summary.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--golden", type=Path, required=True)
    p.add_argument("--audio", type=Path, default=Path("golden/suite/python/fp32/audio.wav"))
    p.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    p.add_argument("--backend", choices=("cuda", "vulkan", "both"), default="both")
    p.add_argument("--exe", type=Path, default=Path("target/release/irodori.exe"))
    p.add_argument("--variant", type=candidates.variant, default="default")
    p.add_argument("--out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="list selected checkpoints and commands without a GPU")
    mode.add_argument("--capture", action="store_true", help="generate a fresh BF16 reference, then exit")
    mode.add_argument("--verify", action="store_true", help="only validate existing compact captures")
    args = p.parse_args()
    if len(set(args.cases)) != len(args.cases):
        p.error("duplicate cases")
    for path in (args.golden, args.out):
        if path and path.resolve().is_relative_to(args.reference.resolve()):
            p.error("choose a location outside the read-only reference")
    if {"ref", "continuation"} & set(args.cases) and not args.audio.is_file():
        p.error("provide the original reference WAV with --audio")
    if args.plan:
        for case in args.cases:
            _, cmd, py = prepare(args, case)
            print(case, len(keys(case)), "pairs plus two WAVs", suite.LIMITS["bf16"])
            suite.run([sys.executable, "-B", HERE / "capture.py", *py], plan=True)
            for backend in (("cuda", "vulkan") if args.backend == "both" else (args.backend,)):
                mode = suite.requested_math(args.variant[1], backend, "bf16")
                suite.run([*cmd, "--backend", backend, *suite.decoder_args(mode)], plan=True)
        return 0
    if args.capture:
        capture(args)
        return 0
    for case in args.cases:
        verify(args, case)
    if args.verify:
        return 0
    if not args.out:
        p.error("replay requires --out")
    return replay(args)


if __name__ == "__main__":
    sys.exit(main())
