"""Trace a selected RF evaluation with the exact input from a full Python trajectory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import suite


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--trajectory", type=Path, help="capture_rf.py --all-steps for compact captures")
    p.add_argument("--detail", type=Path, required=True, help="capture_rf.py --step N directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backend", choices=("cuda", "vulkan"), required=True)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--exe", type=Path, required=True)
    args = p.parse_args()
    roots = [path for path in (args.base, args.trajectory, args.detail) if path]
    manifests = [json.loads((path / "manifest.json").read_text("utf8")) for path in roots]
    base, detail = manifests[0], manifests[-1]
    cfg, step = base["args"], detail["step"]
    if (cfg["precision"] != "bf16" or cfg["steps"] != 40 or cfg["trim_tail"] or not 0 <= step < 40
            or base["matmul_tf32"] or base["cudnn_tf32"]):
        p.error("expected a 40-step untrimmed BF16 reference")
    tensors = {}
    for path, manifest in zip(roots, manifests, strict=True):
        for name in ("noise", "latent", "audio"):
            if manifest["tensors"][name]["sha256"] != base["tensors"][name]["sha256"]:
                p.error(f"different reference {name}")
        for name, meta in manifest["tensors"].items():
            f = path / f"{name}.f32"
            if f.is_file():
                tensors[name] = (f, meta["sha256"])
    key = f"step_{step}"
    names = ["ids", "text", "noise", key, "time", "in_proj"]
    for i in range(detail.get("blocks", 12)):
        names.extend(f"{name}_{i}" for name in ("attention_in", "attn_q", "attn_k", "attn_v", "attn_y",
                                                "attention", "block", "block_all"))
    names.extend(("rf_out_norm", "rf_out_proj", f"velocity_{step}", f"step_{step + 1}"))
    for name in names:
        if name not in tensors or suite.digest(tensors[name][0]) != tensors[name][1]:
            p.error(f"missing or corrupt reference {name}")
    args.out.mkdir(parents=True)
    cmd = [args.exe, "synthesize", "--models", args.models, "--backend", args.backend,
           "--dtype", "bf16", "--steps", "40", "--seed", str(cfg["seed"]), "--no-trim",
           "--text", cfg["text"], "--noise", tensors["noise"][0], "--trace", args.out,
           "--output", args.out / "audio.wav"]
    if not cfg.get("predict"):
        cmd.extend(("--seconds", str(cfg["seconds"])))
    with TemporaryDirectory(dir=args.out) as tmp:
        src = tensors[key][0]
        shutil.copyfile(src, Path(tmp) / src.name)
        env = dict(os.environ, IRO_TRACE_STEP=str(step), IRO_TRACE_FILTER=",".join(names), IRO_INJECT_DIR=tmp)
        with (args.out / "stats.json").open("wb") as out, (args.out / "trace.log").open("wb") as err:
            subprocess.run(cmd, stdout=out, stderr=err, check=True, env=env)
    if f"injected {key} " not in (args.out / "trace.log").read_text("utf8"):
        raise ValueError("step input was not injected")
    stats = json.loads((args.out / "stats.json").read_text("utf8"))
    math_mode = suite.codec_math(stats, suite.requested_math(env, args.backend))
    if (stats["backend"], stats["dtype"], stats["codec"], stats["sample_rate"],
            stats["last"]["steps"], stats["last"]["seed"]) != (args.backend, "bf16", "fp32", 48000, 40, cfg["seed"]):
        raise ValueError("wrong replay parameters")
    pairs = {}
    for name in names:
        m = pairs[name] = suite.measure(tensors[name][0], args.out / f"{name}.f32")
        if "different_values" not in m:
            raise ValueError(f"invalid comparison {name}: {m}")
        if m["different_values"]:
            print(name, m["different_values"], m["relative_l2"])
    suite.write(args.out / "report.json", dict(injected=key, pairs=pairs, codec_math=math_mode, exe_sha256=suite.digest(args.exe),
                flags={k: v for k, v in os.environ.items() if k.startswith("IRO_")
                       and k not in {"IRO_TRACE_STEP", "IRO_INJECT_DIR", "IRO_TRACE_FILTER"}}))


if __name__ == "__main__":
    main()
