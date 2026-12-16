"""Export true single-row BF16 projection fixtures for time and modulation microtests."""
import argparse
import json
import os
from pathlib import Path


def verify_activations(root, cases):
    import numpy as np
    table = np.fromfile(root / "gelu.f32", "<f4")
    if len(table) != 65536:
        raise ValueError("incomplete GELU table")
    for case in cases:
        count = different = 0
        for layer in range(25):
            wi = np.fromfile(case / f"text_wi_{layer}.f32", "<f4").reshape(-1, 6144)
            ref = np.fromfile(case / f"text_geglu_{layer}.f32", "<f4")
            if not len(ref) or not np.isfinite(wi).all() or np.any(wi.view(np.uint32) & 0xffff):
                raise ValueError(f"invalid BF16 layer {layer}")
            x, gate = np.split(wi, 2, axis=1)
            u = (table[x.view(np.uint32) >> 16] * gate).view(np.uint32)
            y = (u + 32767 + ((u >> 16) & 1)) & np.uint32(0xffff0000)
            if y.size != ref.size:
                raise ValueError(f"wrong length for layer {layer}")
            different += np.count_nonzero(y.ravel() != ref.view(np.uint32))
            count += y.size
        print(case, different, "/", count)
        if different:
            raise ValueError(f"different GeGLU outputs in {case}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=16, help="independent M=1 calls per shape")
    p.add_argument("--activations", action="store_true", help="also export a finite BF16 GELU/SiLU audit")
    p.add_argument("--check-activations", nargs="+", type=Path,
                   help="compare an existing GELU export with each 25-layer trace on CPU")
    args = p.parse_args()
    if args.check_activations:
        return verify_activations(args.out, args.check_activations)
    if args.out.exists() or args.out.resolve().is_relative_to(args.models.resolve()) or args.count < 1:
        p.error("choose a new directory outside the model tree and a positive count")
    args.out.mkdir(parents=True)
    os.environ.update(CUBLASLT_LOG_LEVEL="2", CUBLASLT_LOG_FILE=str(args.out / "gemv.log"))
    import torch
    from safetensors import safe_open
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator(device="cpu").manual_seed(42)
    records = []
    if args.activations:
        bits = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16).cuda()
        # Preserve the raw BF16 index. Replace the exponent-255 slots with
        # neutral zeros, as only finite input is admissible in a capture.
        x = torch.where(torch.isfinite(bits), bits, 0)
        for name, fn in (("gelu", torch.nn.functional.gelu), ("silu", torch.nn.functional.silu)):
            fn(x).float().cpu().numpy().tofile(args.out / f"{name}.f32")
    with torch.inference_mode(), safe_open(args.models / "Irodori-TTS-v5-Small/model.safetensors",
                                           framework="pt", device="cpu") as model:
        for key in ("cond_module.0", "cond_module.2", "cond_module.4",
                    "blocks.0.attention_adaln.shift_down", "blocks.0.attention_adaln.shift_up"):
            w = model.get_tensor(key + ".weight").cuda().bfloat16()
            b = model.get_tensor(key + ".bias").cuda().bfloat16() if key + ".bias" in model.keys() else None
            n, k = w.shape
            folder = args.out / f"{k}x{n}"
            folder.mkdir()
            inputs = torch.randn(args.count, k, generator=generator).cuda().bfloat16()
            # Each operation has exactly one row. A batched mm may select another kernel.
            outputs = torch.cat([torch.nn.functional.linear(x, w, b) for x in inputs.split(1)])
            high = torch.cat([torch.mm(x, w.t(), out_dtype=torch.float32) for x in inputs.split(1)])
            for name, data in (("x", inputs), ("w", w), ("bias", b), ("y", outputs), ("mm_fp32", high)):
                if data is not None:
                    if not torch.isfinite(data).all():
                        raise ValueError(f"nonfinite {key} {name}")
                    data.float().cpu().contiguous().numpy().tofile(folder / f"{name}.f32")
            count = (outputs != (high if b is None else high + b.float()).bfloat16()).sum().item()
            records.append(dict(layer=key, k=k, n=n, rows=args.count, bias=b is not None,
                                different_from_fp32_mm_bias=count))
    (args.out / "manifest.json").write_text(json.dumps(records, indent=2), "utf8")
    print(records)


if __name__ == "__main__":
    main()
