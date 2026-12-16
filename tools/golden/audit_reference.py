"""CPU-only check of mono PCM16 preprocessing, DACVAE weights and BF16 rounding."""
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


def weight_norm(v, g):
    # PyTorch 2.10 aten/src/ATen/native/cuda/WeightNorm.cu, first dimension.
    # FP64 intermediates approximate FMA. This is a CPU reconstruction.
    sums = np.zeros((len(v), 256), dtype="f")
    for start in range(0, v.shape[1], 256):
        x = v[:, start:start + 256].astype("d")
        sums[:, :x.shape[1]] = x * x + sums[:, :x.shape[1]]
    for span in (128, 64, 32, 16, 8, 4, 2, 1):
        sums = sums[:, :span] + sums[:, span:]
    norm = np.sqrt(sums)
    return (g * v) * np.reciprocal(norm), norm


def fma(x, y, z):
    # FP64 approximates FP32 FMA. Double rounding is possible. The independent
    # reference is the observed device output, never the simulation alone.
    return (x.astype("d") * y + z).astype("f")


def cuda_sin(angle):
    """CPU simulation of the finite, short reduction path of sinf.

    Coefficients and arithmetic come from sinf(x[i]) compiled with NVRTC
    12.8.93 for compute_120 without fast math. Reject the slow reduction
    range. This does not model arbitrary drivers or GLSL implementations.
    """
    def bits(word):
        return np.uint32(word).view(np.float32)

    if not np.all(np.abs(angle) < bits(0x47CE4780)):
        raise ValueError("outside the simulated CUDA sinf reduction range")
    q = np.rint(angle * bits(0x3F22F983))
    z = angle
    for term in (0xBFC90FDA, 0xB3A22168, 0xA7C234C5):
        z = fma(q, bits(term), z)
    square = z * z
    quadrant = q.astype("i") % 4
    odd = quadrant % 2 != 0
    a = np.where(odd, fma(square, bits(0x37CBAC00), bits(0xBAB607ED)), bits(0xB94D4153))
    b = np.where(odd, bits(0x3D2AAABB), bits(0x3C0885E4))
    c = np.where(odd, bits(0xBEFFFFFF), bits(0xBE2AAAA8))
    d = np.where(odd, np.float32(1), z)
    y = fma(fma(fma(a, square, b), square, c), square * d, d)
    return np.where(quadrant > 1, -y, y)


def audit_snake(x, y, alpha, export=None):
    """Replay encoder_4 -> encoder_5 using the recorded input of each backend."""
    x, y = (t.reshape(-1, alpha.size) for t in (x, y))
    r = np.reciprocal(alpha + np.float32(1e-9))
    angle = x * alpha
    sine = cuda_sin(angle)
    z = fma(r, sine * sine, x)
    if export:
        for name, value in (("x", x), ("y", y), ("alpha", alpha), ("cuda_sin", sine), ("rcp", r)):
            value.tofile(export / f"snake_{name}.f32")
    return dict(count=y.size, angle_max=float(np.abs(angle).max()), fused=differences(z, y),
                separate=differences(x + r * (sine * sine), y), max_abs=float(np.abs(z - y).max()))


def audit_weights(models, ref, rust, export):
    import torch

    root = Path(__file__).resolve().parents[2]
    lock = json.loads((root / "models-lock.json").read_text("utf8"))
    meta, = (item for item in lock if item["path"] == "weights.pth")
    path = models / meta["repo"].split("/")[-1] / meta["path"]
    if digest(path) != meta["sha256"]:
        raise ValueError("unexpected DACVAE checkpoint")
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["state_dict"]

    def params(layer):
        v, g = (state[f"encoder.block.{layer}.weight_{name}"].numpy() for name in "vg")
        return v.reshape(len(v), -1), g.reshape(len(v), 1)

    v, g = params("0")
    baseline, norm = weight_norm(v, g)
    bias = state["encoder.block.0.bias"].numpy()
    samples = ref["reference"]
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(samples, 3), 7)
    y = ref["encoder_0"].reshape(len(samples), 64)
    results = {}
    # Vary only the scale order. Hold convolution input, FMA and bias fixed.
    for name, weights in (("pytorch_order", baseline), ("divide_g_first", v * (g / norm)),
                          ("multiply_g_by_reciprocal_first", v * (g * np.reciprocal(norm)))):
        count, peak = 0, 0.
        for start in range(0, len(y), 8192):
            truth = y[start:start + 8192]
            chunk = windows[start:start + 8192].astype("d")
            z = np.zeros(truth.shape, dtype="f")
            for tap in range(7):
                z[:] = chunk[:, tap:tap + 1] * weights[:, tap] + z
            z += bias
            count += differences(z, truth)
            peak = max(peak, float(np.abs(z - truth).max()))
        results[name] = dict(weights_different=differences(weights, baseline), count=y.size,
                             differences=count, max_abs=peak)
    if export:
        export.mkdir(parents=True)
        for layer in ("0", "1.block.0.block.1", "2.block.4", "4.block.4"):
            v, g = params(layer)
            rows, cols = v.shape
            for key, x in zip("vgy", (v, g, weight_norm(v, g)[0]), strict=True):
                x.tofile(export / f"weight_{key}_{rows}_{cols}.f32")
    alpha = state["encoder.block.5.alpha"].numpy().reshape(-1)
    snake = dict(python=audit_snake(ref["encoder_4"], ref["encoder_5"], alpha, export))
    paths = [rust / f"encoder_{i}.f32" for i in (4, 5)]
    if all(path.exists() for path in paths):
        snake["rust"] = audit_snake(*(np.fromfile(path, "<f4") for path in paths), alpha)
    return dict(encoder_0=results, snake=snake)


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
    p.add_argument("--models", type=Path, help="also isolate encoder_0 weight normalization and encoder_5 Snake")
    p.add_argument("--export-weights", type=Path, help="new local golden directory for CPU-simulated weights")
    args = p.parse_args()
    m = json.loads((args.base / "manifest.json").read_text("utf8"))
    opts = m["args"]
    src = opts.get("continuation_wav") or opts.get("ref_wav")
    if not src or opts["ref_normalize_db"] != -16.0 or m["matmul_tf32"] or m["cudnn_tf32"]:
        p.error("expected one reference normalized to -16 LUFS, with TF32 disabled")
    if args.out and (args.out.exists() or args.out.resolve().is_relative_to(Path(opts["reference"]).resolve())):
        p.error("use a new file outside the reference project")
    if args.export_weights:
        golden = Path(__file__).resolve().parents[2] / "golden"
        dest = args.export_weights.resolve()
        if (not args.models or dest.exists() or golden.resolve() not in dest.parents
                or dest.is_relative_to(Path(opts["reference"]).resolve())):
            p.error("--export-weights requires --models and a new directory under golden/")
    with wave.open(src, "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (48000, 1, 2):
            p.error("expected mono 48 kHz PCM16")
        if f.getnframes() < 24000 or f.getnframes() % 9600:
            p.error("use a multiple of 200 ms, at least 0.5 seconds")
        samples = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("f") / 32768.
    ref = {}
    extra = ("encoder_0", "encoder_4", "encoder_5") if args.models else ()
    for name in ("input_audio", "reference", "reference_latent") + extra:
        src = args.base / (name + ".f32")
        if digest(src) != m["tensors"][name]["sha256"]:
            p.error(f"corrupt Python capture {name}")
        ref[name] = np.memmap(src, dtype="<f4", mode="r") if name == "encoder_0" else np.fromfile(src, "<f4")
    if differences(samples, ref["input_audio"]):
        p.error("reference audio changed")
    predicted, result = audit_loudness(samples, -16.)
    result["candidate_pcm_differences"] = differences(ref["reference"], predicted)
    if args.models:
        result.update(audit_weights(args.models, ref, args.rust, args.export_weights))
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
