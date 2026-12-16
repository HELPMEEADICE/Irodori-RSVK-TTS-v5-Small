"""Inspect ATen dispatch during a fresh Python Engine synthesis, including graph capture.

CPU operator traces identify the selected implementation, not GPU timings or the
number of kernels executed by graph replay. No writes to the reference tree.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--no-tf32", action="store_true")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--save-layer", type=Path,
                   help="save first RF SDPA, active keys of the first eager conditional row")
    p.add_argument("--text-file", type=Path,
                   default=Path(__file__).resolve().parents[2] / "benchmarks/long.txt")
    args = p.parse_args()
    root = args.reference.resolve()
    if args.out.resolve().is_relative_to(root) or args.out.exists():
        p.error("choose a new output file outside the reference tree")
    if args.save_layer and (args.save_layer.resolve().is_relative_to(root) or args.save_layer.exists()):
        p.error("choose a new layer directory outside the reference tree")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", IRODORI_SDPA_CUDNN="0")
    import torch
    import yaml
    from api.inference import Engine

    cfg = yaml.safe_load((root / "config.yaml").read_text("utf8"))
    for name in ("path", "codec_path"):
        cfg["model"][name] = str(root / cfg["model"][name])
    cfg["model"].update(device="cuda", dtype="bfloat16", warmup=False)
    torch.cuda.set_per_process_memory_fraction(6144 * 1048576 / torch.cuda.get_device_properties(0).total_memory)
    if args.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    engine = Engine(cfg)
    f = torch.nn.functional
    sdpa = f.scaled_dot_product_attention
    calls = []
    first = {}

    def observe(query, key, value, attn_mask=None, *a, **kw):
        # No tensor reads, transfers or synchronizations inside capture.
        calls.append(dict(q=list(query.shape), k=list(key.shape), v=list(value.shape),
                          dtype=str(query.dtype), stride=list(query.stride()),
                          mask=list(attn_mask.shape) if attn_mask is not None else None,
                          mask_dtype=str(attn_mask.dtype) if attn_mask is not None else None,
                          capturing=torch.cuda.is_current_stream_capturing()))
        y = sdpa(query, key, value, attn_mask, *a, **kw)
        if args.save_layer and not first and query.shape[1] == 20 and not calls[-1]["capturing"]:
            for name, tensor in zip("qkvym", (query, key, value, y, attn_mask), strict=True):
                first[name] = tensor[0].detach().cpu()
        return y

    request = dict(text=args.text_file.read_text("utf8").strip(), seconds=args.seconds, seed=42,
                   trim_tail=False, num_steps=40)
    with patch.object(f, "scaled_dot_product_attention", observe), torch.autograd.profiler.profile() as profile:
        y, rate, stats = engine.synthesize(request)
        torch.cuda.synchronize()
    if rate != 48000 or len(y) != int(args.seconds * rate):
        raise ValueError("unexpected output length")
    operators = Counter(e.name for e in profile.function_events if "attention" in e.name
                        or "cudnn" in e.name or e.name in {"aten::bmm", "aten::mm", "aten::addmm"})
    selections = [e.name for e in profile.function_events if e.name.startswith("aten::_scaled_dot_product_")]
    if len(selections) != len(calls) or not calls:
        raise RuntimeError(f"cannot correlate {len(calls)} SDPA calls with {dict(operators)}")
    groups = Counter(json.dumps(dict(call, aten=op)) for call, op in zip(calls, selections, strict=True))
    result = dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                  bf16_reduced_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                  model={k: v for k, v in engine.info.items() if k.endswith("_dtype") or k.startswith("fused_")
                         or k in {"dtype", "gpu", "long_projections", "tiled_decoder", "graph_pools"}},
                  samples=len(y), steps=stats["steps"], gpu_steps=stats["gpu_steps"],
                  graph_captures=stats["graph_captures"], seed=stats["seed"], operators=operators,
                  calls=[dict(json.loads(desc), count=n) for desc, n in groups.items()])
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), "utf8")
    if args.save_layer:
        if not first:
            raise RuntimeError("no eager RF activation available for export")
        args.save_layer.mkdir(parents=True)
        keep = first["m"][0, 0] == 0
        for name in "qkvy":
            x = first[name].transpose(0, 1)
            if name in "kv":
                x = x[keep]
            x.float().contiguous().numpy().tofile(args.save_layer / f"attn_{name}_0.f32")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
