"""Measure first-step RF projections and packed versus per-step BF16 modulation values."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--trace", required=True, type=Path, help="BF16 capture_rf.py directory")
    p.add_argument("--rust", type=Path, help="optional matching Rust trace for additional comparisons")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bias", action="store_true",
                   help="also compare separate FP32/BF16 bias against the reference projection")
    args = p.parse_args()
    import torch
    import torch.nn.functional as F
    import numpy as np
    from safetensors import safe_open

    manifest = json.loads((args.trace / "manifest.json").read_text("utf8"))
    if manifest["precision"] != "bf16" or manifest.get("step", 0):
        p.error("expected a BF16 step 0 trace")
    args.out.mkdir(parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []

    def load(root, key):
        x = np.fromfile(root / (key + ".f32"), "<f4")
        if np.any(x.view(np.uint32) & 0xffff) or not np.isfinite(x).all():
            raise ValueError(f"not finite BF16: {key}")
        return torch.from_numpy(x).to("cuda", torch.bfloat16)

    def report(name, candidate, ref_name, x):
        flat = x.flatten().float().cpu().numpy()
        flat.tofile(args.out / (name + "-" + candidate + ".f32"))
        for tag, root in (("python", args.trace), ("rust", args.rust)):
            if root is None or not (root / (ref_name + ".f32")).is_file():
                continue
            y = np.fromfile(root / (ref_name + ".f32"), "<f4")
            if ref_name == "attn_v_0":
                y = y[:flat.size]  # conditional keys begin after the dynamic frames
            if y.size != flat.size or not np.isfinite(flat).all():
                raise ValueError("invalid output")
            err = y.astype(np.float64) - flat
            row = dict(name=name, candidate=candidate, against=tag, elements=y.size,
                       different=int(np.count_nonzero(y.view(np.uint32) != flat.view(np.uint32))),
                       max_abs=np.abs(err).max(), relative_l2=np.linalg.norm(err) / np.linalg.norm(y))
            rows.append(row)
            print(row)

    with torch.inference_mode(), safe_open(args.models / "Irodori-TTS-v5-Small/model.safetensors",
                                           framework="pt", device="cpu") as model:
        def weights(name):
            return model.get_tensor(name).to("cuda").bfloat16()

        h = load(args.trace, "attention_in_0").reshape(2, -1, 1280)
        if args.rust and not torch.equal(h.flatten(), load(args.rust, "attention_in_0")):
            raise ValueError("attention inputs differ; inject attention_in_0 first")
        w = weights("blocks.0.attention.wv.weight")
        for reduced in (True, False):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced
            for count in (1, 2):
                x = h[:count]
                label = f"cfg{count}-reduced{int(reduced)}"
                result = F.linear(x, w)
                if count == 2 and reduced:
                    result.float().cpu().numpy().tofile(args.out / "wv_0.f32")
                report("v", label, "attn_v_0", result[0])
                high = torch.mm(x.flatten(0, 1), w.t(), out_dtype=torch.float32)
                report("v", label + "-fp32out", "attn_v_0", high[:h.shape[1]].bfloat16())

        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        times = load(args.trace, "timestep").reshape(40, 512)
        matrices = [weights(f"cond_module.{i}.weight") for i in (0, 2, 4)]

        def embed(x, save=False):
            for i, mat in enumerate(matrices):
                if i:
                    x = F.silu(x)
                    if save:
                        x.float().cpu().numpy().tofile(args.out / f"cond_{2*i-1}.f32")
                x = F.linear(x, mat)
                if save:
                    x.float().cpu().numpy().tofile(args.out / f"cond_{2*i}.f32")
            return x

        cfg = manifest.get("cfg_rows")
        if cfg and (len(cfg) != 40 or not set(cfg) <= {1, 2}):
            p.error("expected 40 steps with one or two rows")
        time_outputs = {}
        for count in (1, 2, 40, 80):
            if count >= 40:
                x = embed(times.repeat(count // 40, 1), count == 40)[:40]
            else:
                x = torch.stack([embed(t.repeat(count, 1))[0] for t in times])
            report("time", f"m{count}", "time_table", x)
            time_outputs[count] = x
        if cfg:
            report("time", "cfg", "time_table", torch.stack([time_outputs[n][i] for i, n in enumerate(cfg)]))

        # Feed the *same* reference table to every AdaLN variant to isolate
        # variation in the low-rank projections from the preceding time MLP.
        table = load(args.trace, "time_table").reshape(40, 3840)
        mod_outputs = {}
        for count in (1, 2, 40):
            parts = []
            for i in range(12):
                for branch in ("attention", "mlp"):
                    for name, piece in zip(("shift", "scale", "gate"), table.chunk(3, dim=1), strict=True):
                        prefix = f"blocks.{i}.{branch}_adaln.{name}"
                        down = weights(prefix + "_down.weight")
                        up = weights(prefix + "_up.weight")
                        bias = weights(prefix + "_up.bias")

                        def mod(x):
                            z = F.linear(F.linear(F.silu(x), down), up, bias) + x
                            return 1 + z if name == "scale" else z.tanh() if name == "gate" else z

                        if count == 40:
                            parts.append(mod(piece))
                        else:
                            parts.append(torch.stack([mod(t.repeat(count, 1))[0] for t in piece]))
            mod_outputs[count] = torch.stack(parts)
            report("mod", f"m{count}", "modulations", mod_outputs[count])
        if cfg:
            report("mod", "cfg", "modulations", torch.stack(
                [mod_outputs[n][:, i] for i, n in enumerate(cfg)], dim=1))
        if args.bias:
            if not cfg:
                p.error("bias experiments require a trace with cfg_rows")
            for packed in (False, True):
                parts = {"fp32": [], "bf16": []}
                for i in range(12):
                    for branch in ("attention", "mlp"):
                        for name, piece in zip(("shift", "scale", "gate"), table.chunk(3, dim=1), strict=True):
                            prefix = f"blocks.{i}.{branch}_adaln.{name}"
                            down = weights(prefix + "_down.weight")
                            up = weights(prefix + "_up.weight")
                            bias = weights(prefix + "_up.bias")

                            def separated(x):
                                z = F.linear(F.silu(x), down)
                                hi = torch.mm(z, up.t(), out_dtype=torch.float32)
                                return (hi + bias.float()).bfloat16(), hi.bfloat16() + bias

                            if packed:
                                values = separated(piece)
                            else:
                                outputs = [separated(t.repeat(n, 1)) for n, t in zip(cfg, piece, strict=True)]
                                values = [torch.stack([v[j][0] for v in outputs]) for j in range(2)]
                            for key, residual in zip(parts, values, strict=True):
                                z = residual + piece
                                parts[key].append(1 + z if name == "scale" else z.tanh() if name == "gate" else z)
                for key, outputs in parts.items():
                    shape = "m40" if packed else "cfg"
                    report("mod", f"{shape}-bias-{key}", "modulations", torch.stack(outputs))

    with (args.out / "results.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
