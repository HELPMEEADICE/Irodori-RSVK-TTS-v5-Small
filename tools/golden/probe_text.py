"""Trace the real text tower using the IDs from a BF16 capture; sweep cuBLAS row counts."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--golden", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--final-only", action="store_true", help="skip per-block dumps and the shape sweep")
    args = p.parse_args()
    root = args.reference.resolve()
    if args.out.exists() or args.out.resolve().is_relative_to(root):
        p.error("choose a new directory outside the reference tree")
    args.out.mkdir(parents=True)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      CUBLASLT_LOG_LEVEL="2", CUBLASLT_LOG_FILE=str(args.out / "text.log"))
    import torch
    import numpy as np
    from irodori_tts.inference_runtime import move_module, build_model, load_checkpoint

    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = load_checkpoint(str(root / "models/Irodori-TTS-v5-Small/model.safetensors"))
    model = move_module(build_model(checkpoint), device=torch.device("cuda"), dtype=torch.bfloat16).eval()
    tower = model.pretrained_text_backbone.backbone
    base = json.loads((args.golden / "manifest.json").read_text("utf8"))
    ids = torch.from_numpy(np.fromfile(args.golden / "ids.f32", "<f4")).long().cuda()[None]
    tensors = {}

    def save(name, x):
        if args.final_only and name not in ("ids", "projected_text", "text", "text_final_norm",
                                           "text_residual_norm", "text_residual_up", "text_residual_silu",
                                           "text_residual_down", "text_projector"):
            return
        a = x.detach().float().cpu().contiguous().numpy()
        digest = hashlib.sha256(a).hexdigest()
        if name in base["tensors"] and digest != base["tensors"][name]["sha256"]:
            raise ValueError(f"different {name}")
        tensors[name] = dict(sha256=digest, shape=list(a.shape))
        a.tofile(args.out / (name + ".f32"))

    with torch.inference_mode(), ExitStack() as stack:
        def hook(layer, key):
            def observe(module, inputs, x):
                save(key, x[0] if isinstance(x, tuple) else x)
            stack.callback(layer.register_forward_hook(observe).remove)

        hook(tower.embeddings, "text_embeddings")
        for i, layer in enumerate(tower.layers):
            for sub, name in ((layer.attn_norm, "attn_norm"), (layer.attn.Wqkv, "qkv"),
                              (layer.mlp_norm, "mlp_norm"), (layer.mlp.Wi, "wi"), (layer.mlp.Wo, "wo")):
                hook(sub, f"text_{name}_{i}")
            hook(layer.attn, f"text_layers.{i}.attn")
            hook(layer, f"text_layers.{i}")
            stack.callback(layer.mlp.Wo.register_forward_pre_hook(
                lambda mod, inp, idx=i: save(f"text_geglu_{idx}", inp[0])).remove)
        sdpa = torch.nn.functional.scaled_dot_product_attention
        calls = 0

        def trace(q, k, v, *a, **kw):
            nonlocal calls
            y = sdpa(q, k, v, *a, **kw)
            for name, tensor in zip("qkvy", (q, k, v, y), strict=True):
                save(f"text_{name}_{calls}", tensor[0].transpose(0, 1))
            calls += 1
            return y

        save("ids", ids)
        projector = model.text_encoder
        hook(tower.final_norm, "text_final_norm")
        for name in ("residual_norm", "residual_up", "residual_down", "projector"):
            hook(getattr(projector, name), "text_" + name)
        stack.callback(projector.residual_down.register_forward_pre_hook(
            lambda mod, inp: save("text_residual_silu", inp[0])).remove)
        hook(projector, "projected_text")
        with patch.object(torch.nn.functional, "scaled_dot_product_attention", trace):
            save("text", model.encode_text(ids, torch.ones_like(ids, dtype=torch.bool)))
        if calls != 25:
            raise ValueError(f"unexpected SDPA count {calls}")
        (args.out / "manifest.json").write_text(json.dumps(tensors, indent=2), "utf8")
        print(f"Verified {ids.shape[1]} IDs and text. {len(tensors)} tensors.", flush=True)

    if args.final_only:
        return
    with torch.inference_mode():
        layer = tower.layers[0]
        for proj in (layer.attn.Wqkv, layer.attn.Wo, layer.mlp.Wi, layer.mlp.Wo, model.text_encoder.projector,
                     model.text_encoder.residual_up, model.text_encoder.residual_down):
            x = torch.ones((256, proj.weight.shape[1]), device="cuda", dtype=torch.bfloat16)
            for m in range(1, 257):
                proj(x[:m])
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
