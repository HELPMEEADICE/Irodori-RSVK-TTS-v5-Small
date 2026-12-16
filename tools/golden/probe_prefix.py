"""Isolate the first BF16 continuation block's masked SDPA, without running RF.

Use an unpadded single-utterance capture_rf.py trace of this small model,
where every prefix patch is valid. CUDA capture uses the original encoder
code and weights, no TF32, and the SDPA fallback (not optional FA3). The
three modes request normal cuDNN priority, no length bucket, and no cuDNN.
Read the actual ATen selection from report.json. This is not a timing test.

  python -B tools/golden/probe_prefix.py --reference REF --rf RF --out NEW
  python -B tools/golden/probe_prefix.py --rf RF --out NEW --check-existing --rust TRACE

The second command runs only on CPU. TRACE/prefix_0.f32 can be compared
directly only if the same reference_latent was supplied to the Rust encoder.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_masks import differences, load, read

MODES = {"default": ("1", "1"), "nobucket": ("1", "0"), "efficient": ("0", "0")}


def capture(root, out, projected):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", IRODORI_ATTENTION_BACKEND="sdpa")
    import torch
    from safetensors import safe_open
    from irodori_tts import encoders

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    block = encoders.EncoderBlock(768, 12, 2.6, 1e-5, 0.).eval()
    with safe_open(root / "models/Irodori-TTS-v5-Small/model.safetensors", framework="pt", device="cpu") as m:
        block.load_state_dict({key: m.get_tensor("prefix_encoder.blocks.0." + key) for key in block.state_dict()})
    block.to(device="cuda", dtype=torch.bfloat16)
    report = dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  input_sha256=hashlib.sha256(projected).hexdigest(), tensors={})
    out.mkdir(parents=True)
    prefix = encoders.prefix_key_mask_attention
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def save(key, value):
        array = value.float().cpu().contiguous().numpy()
        name = mode + "_" + key
        array.tofile(out / (name + ".f32"))
        report["tensors"][name] = dict(sha256=hashlib.sha256(array).hexdigest())

    def observe(q, k, v, attn_mask=None, *args, **kwargs):
        report[mode].update(shape=list(q.shape), mask_shape=list(attn_mask.shape),
                            mask_dtype=str(attn_mask.dtype), mask_count=int(attn_mask.sum()))
        return sdpa(q, k, v, attn_mask, *args, **kwargs)

    def trace(q, k, v, key_mask):
        result = prefix(q, k, v, key_mask)
        for key, value in zip("qkvy", (q, k, v, result), strict=True):
            save(key, value)
        return result

    a = block.attention
    for name, module in (("pre_rotary_q", a.q_norm), ("pre_rotary_k", a.k_norm), ("gate", a.gate),
                         ("attn", a), ("norm", block.attention_norm), ("mlp_norm", block.mlp_norm)):
        module.register_forward_hook(lambda _, inputs, value, key=name: save(key, value))
    with (torch.inference_mode(), patch.object(encoders, "prefix_key_mask_attention", trace),
          patch.object(torch.nn.functional, "scaled_dot_product_attention", observe)):
        x = torch.from_numpy(projected[None]).to("cuda", torch.bfloat16) / 6.
        mask = torch.ones(1, len(projected), dtype=torch.bool, device="cuda")
        freqs = encoders.precompute_freqs_cis(64, len(projected)).cuda()
        for mode, (cudnn, bucket) in MODES.items():
            os.environ.update(IRODORI_SDPA_CUDNN=cudnn, IRODORI_SDPA_BUCKETS=bucket)
            report[mode] = {}
            with torch.autograd.profiler.profile() as profile:
                save("out", block(x, mask, freqs))
                torch.cuda.synchronize()
            report[mode]["aten"] = [e.name for e in profile.function_events
                                    if e.name.startswith("aten::_scaled_dot_product_")]
    (out / "report.json").write_text(json.dumps(report, indent=2), "utf8")


def check(args, manifest, rows):
    report = json.loads((args.out / "report.json").read_text("utf8"))
    if "input_sha256" in report and report["input_sha256"] != manifest["tensors"]["prefix_in_proj"]["sha256"]:
        raise ValueError("prefix input differs from capture")
    print(report["torch"], "CUDA", report["cuda"], "cuDNN", report["cudnn"])
    expected = {k: read(args.rf, f"prefix_{v}", manifest) for k, v in
                (("attn", "attention_0"), ("mlp_norm", "mlp_norm_0"), ("out", "0"))}
    baseline = {}
    for mode in MODES:
        info = report[mode]
        if (len(info["aten"]) != 1 or info["mask_count"] != rows or info["mask_dtype"] != "torch.bool"
                or info["shape"] != [1, 12, info["mask_shape"][-1], 64]):
            raise ValueError(f"unexpected dispatch {info}")
        print(mode, info["aten"][0], info["shape"], "valid", rows)
        for key in ("norm", "pre_rotary_q", "pre_rotary_k", "gate", "q", "k", "v", "y", "attn", "mlp_norm", "out"):
            x = read(args.out, mode + "_" + key, report if "tensors" in report else None)
            if x.size != rows * 768 or np.any(x.view("u4") & 0xffff):
                raise ValueError(f"bad BF16 shape or precision {mode}/{key}")
            if mode == "default" and key in expected and differences(expected[key], x):
                raise ValueError(f"default {key} differs from original capture")
            ref = baseline.setdefault(key, x)
            count = differences(ref, x)
            if count and key in ("norm", "pre_rotary_q", "pre_rotary_k", "gate", "q", "k", "v"):
                raise ValueError(f"different SDPA inputs or gate at {mode}/{key}")
            if count:
                print(" ", key, count, "different from default")
                if key == "y":
                    i = int(np.flatnonzero(ref.view("u4") != x.view("u4"))[0])
                    print("  first row/head/channel", i // 768, i // 64 % 12, i % 64, float(ref[i]), float(x[i]))
            if key == "out" and args.rust:
                print("  block vs Rust", differences(x, read(args.rust, "prefix_0")))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rf", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--rust", type=Path)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--reference", type=Path)
    action.add_argument("--check-existing", action="store_true")
    args = p.parse_args()
    m = load(args.rf)
    projected = read(args.rf, "prefix_in_proj", m).reshape(-1, 768)
    if (m["precision"] != "bf16" or not 1 <= len(projected) <= 256
            or m["tensors"]["prefix_in_proj"]["shape"] != list(projected.shape)):
        p.error("expected a single BF16 continuation with 1 to 256 prefix patches")
    if args.reference:
        root = args.reference.resolve()
        if args.out.exists() or args.out.resolve().is_relative_to(root):
            p.error("choose a new output outside the reference project")
        capture(root, args.out, projected)
    check(args, m, len(projected))


if __name__ == "__main__":
    main()
