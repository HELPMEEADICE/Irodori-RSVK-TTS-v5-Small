"""CPU-only check of 48 kHz mono PCM16 preprocessing and BF16 input rounding."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import wave

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from suite import digest, write


def differences(a, b):
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("invalid reference or candidate")
    return int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))


def bf16(x):
    bits = x.view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def audit_loudness(samples, target_db):
    import torch
    import torchaudio
    from audiotools.core.loudness import Meter

    # Inspect both sides of torchaudio's CPU lfilter using the observed input
    # and previous outputs of each stage, so errors cannot compound here.
    torch.set_num_threads(1)
    meter = Meter(48000)
    lufs = meter(torch.from_numpy(samples).reshape(1, -1, 1)).clamp_min(-70).item()
    x = samples
    stages = []
    for f in meter._filters.values():
        a, b = f.a.astype("f"), f.b.astype("f")
        if len(a) != 3 or a[0] != 1 or f.passband_gain != 1:
            raise ValueError("unexpected weighting filter")
        t = torch.from_numpy(x)
        fir = torch.nn.functional.conv1d(torch.nn.functional.pad(t[None, None], (2, 0)),
                  torch.from_numpy(b)[None, None].flip(2)).numpy().ravel()
        y = torchaudio.functional.lfilter(t, torch.from_numpy(a), torch.from_numpy(b), clamp=False).numpy()
        x2, x1 = np.pad(x[:-2], (2, 0)), np.pad(x[:-1], (1, 0))
        y2, y1 = np.pad(y[:-2], (2, 0)), np.pad(y[:-1], (1, 0))
        plain = x2 * b[2] + x1 * b[1] + x * b[0]
        # FP64 intermediates approximate FP32 FMA. Check the result directly.
        fused = ((x2 * b[2] + x1.astype("d") * b[1]).astype("f") + x.astype("d") * b[0]).astype("f")
        stages.append(dict(fir_plain=differences(fir, plain), fir_fused=differences(fir, fused),
                           iir_plain=differences(y, fir - y2 * a[2] - y1 * a[1])))
        x = y
    energies = np.lib.stride_tricks.sliding_window_view(x * x, 19200)[::4800].mean(axis=1, dtype="d")
    active = energies[energies > 10 ** ((-70 + 0.691) / 10)]
    selected = active[active > 0.1 * active.mean()] if len(active) else active
    candidate = float(np.float32(max(-70, 10 * math.log10(selected.mean()) - 0.691))) if len(selected) else -70.
    factor = np.float32(np.float32(math.log(10)) / 20)
    gain = np.float32(math.exp(float(np.float32(target_db - candidate) * factor)))
    normalized = samples * gain
    normalized *= np.float32(1) / max(np.float32(1), np.abs(normalized).max())
    return normalized, dict(lufs=lufs, candidate_lufs=candidate, candidate_gain=float(gain), stages=stages)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True, help="full capture.py reference or continuation case")
    p.add_argument("--rust", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    m = json.loads((args.base / "manifest.json").read_text("utf8"))
    opts = m["args"]
    src = opts.get("continuation_wav") or opts.get("ref_wav")
    if not src or opts["ref_normalize_db"] != -16.0 or m["matmul_tf32"] or m["cudnn_tf32"]:
        p.error("expected one reference normalized to -16 LUFS, with TF32 disabled")
    if args.out and (args.out.exists() or args.out.resolve().is_relative_to(Path(opts["reference"]).resolve())):
        p.error("use a new file outside the reference project")
    with wave.open(src, "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (48000, 1, 2):
            p.error("expected mono 48 kHz PCM16")
        if f.getnframes() < 24000 or f.getnframes() % 9600:
            p.error("use a multiple of 200 ms, at least 0.5 seconds")
        samples = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("f") / 32768.
    ref = {}
    for name in ("input_audio", "reference", "reference_latent"):
        src = args.base / (name + ".f32")
        if digest(src) != m["tensors"][name]["sha256"]:
            p.error(f"corrupt Python capture {name}")
        ref[name] = np.fromfile(src, "<f4")
    if differences(samples, ref["input_audio"]):
        p.error("reference audio changed")
    predicted, result = audit_loudness(samples, -16.)
    result["candidate_pcm_differences"] = differences(ref["reference"], predicted)
    for name in ("reference", "reference_latent"):
        trace = args.rust / (name + ".f32")
        if name == "reference" and not trace.exists():
            continue
        x, y = ref[name], np.fromfile(trace, "<f4")
        result[name] = dict(count=len(x), differences=differences(x, y), max_abs=float(np.abs(x - y).max()))
        if name == "reference_latent":
            ids = np.flatnonzero(bf16(x) != bf16(y))
            result[name].update(bf16_differences=len(ids), affected_patches=np.unique(ids // 128).tolist())
    if args.out:
        write(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
