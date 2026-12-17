"""Check decoder selection on a mixed-capable CUDA + Vulkan release host."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    base = {k: v for k, v in os.environ.items()
            if not k.startswith("IRO_") and k != "NVIDIA_TF32_OVERRIDE"}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        strict = root / "strict.yaml"
        strict.write_text("model:\n  decoder_math: fp32\n", encoding="utf-8")
        default = args.exe.parent / "config.yaml"
        if not default.is_file():
            raise FileNotFoundError(default)

        def check(name, mode, *extra, backend="cuda", config=default, **env):
            wav = root / (name + ".wav")
            cmd = [args.exe, "synthesize", "--models", args.models, "--config", config,
                   "--backend", backend, "--dtype", "bf16", "--text", "こんにちは",
                   "--steps", "40", "--seed", "42", "--seconds", "2", "--no-trim",
                   "--noise", "golden/suite/python/bf16/noise.f32", "--output", wav, *extra]
            result = subprocess.run(cmd, capture_output=True, env={**base, **env}, timeout=120)
            if mode == "reject":
                if not result.returncode or b"TF32" not in result.stderr.upper() or wav.exists():
                    raise RuntimeError((name, result.stderr))
                scope, digest = "", ""
            else:
                if result.returncode:
                    raise RuntimeError((name, result.stderr))
                info = json.loads(result.stdout)
                scope = info["decoder_tf32_scope"]
                if (info["codec_math"] != mode or scope != ("all" if mode == "tf32" else "off")
                        or info["last"]["samples"] != 96000 or info["last"]["steps"] != 40):
                    raise ValueError((name, info))
                digest = hashlib.sha256(wav.read_bytes()).hexdigest()
                for row in rows:
                    if name != "vulkan_fallback" and (row["backend"], row["mode"]) == (backend, mode) and row["wav_sha256"] != digest:
                        raise ValueError(f"{name} differs from {row['case']}")
            rows.append(dict(case=name, backend=backend, mode=mode, scope=scope, wav_sha256=digest))

        for backend in ("cuda", "vulkan"):
            check(backend + "_default", "fp16_acc32", backend=backend)
            check(backend + "_explicit", "fp16_acc32", "--decoder-math", "fp16_acc32", backend=backend)
            check(backend + "_auto", "fp16_acc32", "--decoder-math", "auto", config=strict, backend=backend)
            check(backend + "_missing", "fp16_acc32", config=root / "absent.yaml", backend=backend)
        check("env_strict", "fp32", IRO_CUDA_TF32="0")
        check("env_tf32", "tf32", IRO_CUDA_TF32="1")
        check("strict_config", "fp32", config=strict)
        check("explicit_strict", "fp32", "--decoder-math", "fp32",
              IRO_CUDA_TF32="1", IRO_CUDA_TF32_OPS="invalid")
        check("explicit_tf32", "tf32", "--decoder-math", "tf32", IRO_CUDA_TF32="0")
        check("driver_disabled", "fp32", NVIDIA_TF32_OVERRIDE="0")
        check("disabled_force", "reject", "--decoder-math", "tf32", NVIDIA_TF32_OVERRIDE="0")
        check("vulkan_strict", "fp32", "--decoder-math", "fp32", backend="vulkan")
        check("vulkan_fallback", "fp32", backend="vulkan", IRO_VULKAN_RF="0")
        check("vulkan_force", "reject", "--decoder-math", "tf32", backend="vulkan")
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
