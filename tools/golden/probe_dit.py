"""Collect cuBLASLt dispatch for RF matrix shapes. No timing claims."""
import argparse
import csv
import json
import os
from pathlib import Path
import re


def capture(args):
    manifest = json.loads((args.trace / "manifest.json").read_text("utf8"))
    if not (args.kv or args.input or args.prefix) and (manifest["precision"] != "bf16" or manifest.get("rf_mlp") != 0):
        raise ValueError("expected capture_rf.py --rf-mlp 0, BF16")
    if args.kv and manifest["args"]["precision"] != "bf16":
        raise ValueError("expected BF16 text capture")
    if args.input and manifest.get("precision", manifest.get("args", {}).get("precision")) != "bf16":
        raise ValueError("expected BF16 step capture")
    if args.prefix and (manifest["precision"] != "bf16" or "prefix_w2_0" not in manifest["tensors"]):
        raise ValueError("expected a BF16 continuation capture")
    if args.log.exists() or min(args.rows) < 1:
        raise ValueError("choose a new log and positive row counts")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(CUBLASLT_LOG_LEVEL="2", CUBLASLT_LOG_FILE=str(args.log))
    import torch
    import numpy as np
    from safetensors import safe_open

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    with torch.inference_mode(), safe_open(args.models / "Irodori-TTS-v5-Small/model.safetensors",
                                           framework="pt", device="cpu") as model:
        if args.prefix:
            for name in ("prefix_encoder.blocks.0.mlp.w2", "prefix_encoder.blocks.0.mlp.w1",
                         "prefix_encoder.blocks.0.attention.wv", "blocks.0.attention.wv_latent",
                         "pretrained_text_backbone.backbone.layers.0.attn.Wqkv", "prefix_encoder.in_proj"):
                w = model.get_tensor(name + ".weight").cuda().bfloat16()
                bias = model.get_tensor(name + ".bias").cuda().bfloat16() if name.endswith(".in_proj") else None
                x = torch.ones((max(args.rows), w.shape[1]), device="cuda", dtype=torch.bfloat16)
                if name.endswith("mlp.w2"):
                    data = np.fromfile(args.trace / "prefix_swiglu_0.f32", "<f4").reshape(-1, w.shape[1])
                    x = torch.from_numpy(data).cuda().bfloat16().repeat((max(args.rows) + len(data) - 1) // len(data), 1)
                for m in args.rows:
                    y = torch.nn.functional.linear(x[:m], w, bias)
                    if name.endswith("mlp.w2") and m in (13, 17, 33, 65, 129):
                        with args.log.with_suffix(f".m{m}.f32").open("xb") as out:
                            y[:len(data)].float().cpu().numpy().tofile(out)
                torch.cuda.synchronize()
                print(name, tuple(w.shape), len(args.rows), flush=True)
            return
        layers = ("attention.wv_text",) if args.kv else ("attention.wv", "mlp.w1", "mlp.w2")
        for layer in (("in_proj",) if args.input else layers):
            prefix = layer if args.input else "blocks.0." + layer
            w = model.get_tensor(prefix + ".weight").cuda().bfloat16()
            bias = model.get_tensor(prefix + ".bias").cuda().bfloat16() if args.input else None
            key = args.input or ("text" if args.kv else "mlp_swiglu" if layer == "mlp.w2" else "attention_in_0")
            x = np.fromfile(args.trace / f"{key}.f32", "<f4").reshape(-1, w.shape[1])
            # Preserve the production strides. Repeated input measures dispatch only.
            h = torch.from_numpy(x).cuda().bfloat16().repeat((max(args.rows) + len(x) - 1) // len(x), 1)
            for m in args.rows:
                y = torch.nn.functional.linear(h[:m], w, bias)
                if (args.kv or args.input) and m in (len(x), 2 * len(x), 3 * len(x)):
                    y.float().cpu().numpy().tofile(args.log.with_suffix(f".m{m}.f32"))
            torch.cuda.synchronize()
            print(layer, tuple(w.shape), len(args.rows), flush=True)


def parse(log, output):
    # The library buffers log writes until process exit. Parse in a second process.
    rows = []
    with log.open("r", encoding="utf8") as f:
        for line in f:
            if "[Trace][cublasLt" not in line or "algo=[" not in line:
                continue
            shape = re.findall(r"rows=(\d+) cols=(\d+)", line)
            if len(shape) != 4:
                raise ValueError(f"unrecognized matrix layout in {line}")
            k, n = shape[0]
            m = shape[1][1]
            fields = dict(re.findall(r"(\w+)=([A-Za-z0-9_]+)", line))
            rows.append((m, n, k, fields.get("algoId"), fields.get("tile"), fields.get("stages"),
                         fields.get("reductionScheme"), fields.get("numSplitsK"), fields.get("workSpaceSizeInBytes")))
    if not rows:
        raise ValueError("no cuBLASLt trace entries")
    with output.open("x", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("M", "N", "K", "algorithm", "tile", "stages", "reduction", "splits", "workspace"))
        w.writerows(rows)
    print(f"Wrote {len(rows)} observed calls. Missing M values cannot be inferred from the trace.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--log", type=Path, required=True)
    projection = p.add_mutually_exclusive_group()
    projection.add_argument("--kv", action="store_true", help="sweep the text-to-KV projection using a BF16 capture")
    projection.add_argument("--input", metavar="STEP", help="sweep in_proj using a captured state such as step_11")
    projection.add_argument("--prefix", action="store_true", help="sweep six continuation and text projection shapes")
    p.add_argument("--rows", nargs="+", type=int, default=[*range(1, 769), 1000, 1125, 1500, 2250, 3000])
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trace", type=Path, help="capture_rf.py --rf-mlp 0 directory for GPU sweep")
    mode.add_argument("--csv", type=Path, help="parse an existing log to CSV on CPU")
    args = p.parse_args()
    if args.csv:
        parse(args.log, args.csv)
    else:
        capture(args)
