"""Isolate BF16 post-block normalization, final RF projection and bias rounding."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import measure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--extra", type=Path, required=True)
    p.add_argument("--rust", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile-rows", type=int, nargs="+", metavar="M",
                   help="log cuBLAS/Lt and replay F.linear with each row count")
    args = p.parse_args()
    name = "block_all_11.f32"
    manifest = json.loads((args.extra / "manifest.json").read_text("utf8"))
    step = manifest.get("step", 0)
    if manifest["precision"] != "bf16" or not 0 <= step < 40:
        p.error("expected a BF16 trace of step 0 through 39")
    if not measure(args.extra / name, args.rust / name)["bitwise_file"]:
        p.error("different block outputs, isolate with ablate.py --modes out_norm out_proj")
    velocity = f"velocity_{step}.f32"
    if "rf_out_proj" in manifest["tensors"]:
        if not measure(args.extra / "rf_out_proj.f32", args.base / velocity)["bitwise_file"]:
            p.error("base and extra captures disagree on selected velocity")
    if args.profile_rows and min(args.profile_rows) <= 0:
        p.error("row counts must be positive")
    args.out.mkdir(parents=True)
    if args.profile_rows:
        # cuBLAS reads these at library initialization, before the first GEMM.
        os.environ.update(CUBLAS_LOGINFO_DBG="1", CUBLAS_LOGDEST_DBG=str(args.out / "cublas.log"),
                          CUBLASLT_LOG_LEVEL="5", CUBLASLT_LOG_FILE=str(args.out / "cublaslt.log"))
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []

    def report(key, x):
        output = args.out / (key + ".f32")
        x.float().cpu().contiguous().numpy().tofile(output)
        for tag, path in (("python", args.base), ("rust", args.rust)):
            m = measure(path / velocity, output)
            row = dict(op=key, target=tag, different=m["different_values"],
                       max_abs=m["max_abs"], relative_l2=m["relative_l2"])
            print(row)
            rows.append(row)

    with torch.inference_mode(), safe_open(args.models / "Irodori-TTS-v5-Small/model.safetensors",
                                           framework="pt", device="cpu") as model:
        def w(key):
            return model.get_tensor(key).to("cuda").bfloat16()

        data = np.fromfile(args.extra / name, "<f4").reshape(manifest["tensors"]["block_all_11"]["shape"])
        x = torch.from_numpy(data).cuda()
        norm = (x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5) * w("out_norm.weight")).bfloat16()
        norm.float().cpu().numpy().tofile(args.out / "rf_out_norm.f32")
        weight = w("out_proj.weight")
        bias = w("out_proj.bias")
        h = norm.flatten(0, 1)
        c = bias.repeat(h.shape[0], 1)
        for reduced in (True, False):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced
            suffix = f"-reduced{int(reduced)}"
            report("linear" + suffix, F.linear(norm, weight, bias))
            report("addmm" + suffix, torch.addmm(bias, h, weight.t()))
            report("matrix_addmm" + suffix, torch.addmm(c, h, weight.t()))
            report("mm_bf16_bias" + suffix, torch.mm(h, weight.t()) + bias)
            high = torch.mm(h, weight.t(), out_dtype=torch.float32)
            report("mm_fp32_bias" + suffix, (high + bias.float()).bfloat16())
            report("mm_cast_bias" + suffix, high.bfloat16() + bias)
        if args.profile_rows:
            # Local microbenchmark fixtures only. Never package or commit them.
            for name, tensor in (("weight", weight), ("bias", bias)):
                tensor.float().cpu().contiguous().numpy().tofile(args.out / f"out_proj_{name}.f32")
            # Reuse real activations. Only the original M is a model accuracy test.
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
            for m in dict.fromkeys(args.profile_rows):
                inp = h.repeat((m + len(h) - 1) // len(h), 1)[:m]
                output = F.linear(inp.unsqueeze(0), weight, bias)
                output.float().cpu().numpy().tofile(args.out / f"linear-m{m}.f32")
    with (args.out / "results.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
