"""Compare PyTorch SDPA implementations on the same compact, valid BF16 keys as Rust."""
import argparse
import json
from pathlib import Path
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layer", default=0, type=int)
    p.add_argument("--kind", default="attn", choices=("attn", "text"))
    args = p.parse_args()
    if args.out.exists() or args.layer < 0:
        p.error("provide a new output directory and a nonnegative layer")
    import numpy as np
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    heads = 20 if args.kind == "attn" else 12

    def load(name):
        x = np.fromfile(args.trace / f"{args.kind}_{name}_{args.layer}.f32", "<f4")
        if not np.isfinite(x).all() or not x.size or np.any(x.view(np.uint32) & 0xffff):
            raise ValueError("expected valid BF16 capture")
        return torch.from_numpy(x.reshape(1, -1, heads, 64)).to("cuda", torch.bfloat16).transpose(1, 2)

    q, k, v, target = map(load, "qkvy")
    if args.kind == "text" and args.layer % 3 and k.shape[2] > 65:
        p.error("local window attention cannot be benchmarked as unmasked")
    args.out.mkdir(parents=True)
    rows = []
    for backend in (SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION):
        row = {"backend": backend.name, "query": list(q.shape), "key": list(k.shape),
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
               "warmup": 5, "runs": 100}
        rows.append(row)
        with sdpa_kernel(backend), torch.inference_mode():
            try:
                for _ in range(5):
                    sdpa(q, k, v)
                torch.cuda.synchronize()
            except RuntimeError as e:
                row["unavailable"] = str(e)
                continue
            start = time.perf_counter()
            for _ in range(100):
                y = sdpa(q, k, v)
            torch.cuda.synchronize()
            row["mean_us"] = (time.perf_counter() - start) * 1e4
            err = y.float() - target.float()
            row.update(different=int((target.view(torch.int16) != y.view(torch.int16)).sum()),
                       elements=y.numel(), relative_l2=float(err.norm() / target.float().norm()),
                       max_abs=float(err.abs().max()))
            y[0].transpose(0, 1).float().cpu().contiguous().numpy().tofile(args.out / (backend.name + ".f32"))
    text = json.dumps(rows, indent=2, allow_nan=False)
    (args.out / "results.json").write_text(text, "utf8")
    print(text)
    if all("unavailable" in r for r in rows):
        raise RuntimeError("no SDPA backend available")


if __name__ == "__main__":
    main()
