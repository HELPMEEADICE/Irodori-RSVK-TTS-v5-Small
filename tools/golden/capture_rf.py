"""Supplement a fixed-duration text-only capture with RF inputs for isolated replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path, help="existing capture.py output")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--text-mlp", action="store_true", help="also record each ModernBERT MLP")
    parser.add_argument("--step", type=int, default=0, help="zero-based RF step for block and SDPA traces")
    parser.add_argument("--rf-mlp", type=int, help="export inputs, weights and outputs for one RF MLP block")
    args = parser.parse_args()
    if not 0 <= args.step < 40:
        parser.error("--step must be between 0 and 39")
    if args.rf_mlp is not None and not 0 <= args.rf_mlp < 12:
        parser.error("--rf-mlp must be between 0 and 11")
    root = args.reference.resolve()
    if args.out.resolve().is_relative_to(root) or args.out.exists():
        parser.error("choose a new output directory outside the reference tree")
    base = json.loads((args.base / "manifest.json").read_text("utf8"))
    opts = base["args"]
    if (base["matmul_tf32"] or base["cudnn_tf32"] or opts["predict"] or opts["trim_tail"]
            or opts["steps"] != 40 or any(opts[k] for k in ("ref_wav", "continuation_wav",
                                                          "voice_caption", "style_caption"))):
        parser.error("expected fixed duration, text only, 40 steps, no trim, no TF32")
    sys.dont_write_bytecode = True
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(root))
    import torch
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
    from irodori_tts import generation

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True)
    rt = InferenceRuntime.from_key(RuntimeKey(
        checkpoint=str(root / "models/Irodori-TTS-v5-Small/model.safetensors"),
        codec_repo=str(root / "models/Semantic-DACVAE-Japanese-32dim/weights.pth"),
        model_precision=opts["precision"], model_device="cuda", codec_device="cuda"))
    model = rt.model
    model.velocity_graphs = None
    tensors = {}

    def save(name, tensor, *, selected_step=False):
        array = tensor.detach().float().cpu().contiguous().numpy()
        digest = hashlib.sha256(array).hexdigest()
        if name in base["tensors"] and not selected_step:
            if digest != base["tensors"][name]["sha256"]:
                raise ValueError(f"different {name} from base, cannot combine captures")
        else:
            if not torch.isfinite(torch.from_numpy(array)).all():
                raise ValueError(f"nonfinite tensor {name}")
            array.tofile(args.out / (name + ".f32"))
        tensors[name] = dict(sha256=digest, shape=list(array.shape), dtype=str(tensor.dtype))

    timesteps, times, mods = [], [], []
    text_layers = 0
    rf_layers = 0
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def trace_sdpa(query, key, value, attn_mask=None, *a, **kw):
        nonlocal text_layers, rf_layers
        y = sdpa(query, key, value, attn_mask, *a, **kw)
        if query.shape[1] == 20 and len(times) == args.step + 1 and rf_layers < 12:
            # RF uses an additive mask with inactive placeholder conditions.
            # Compact only the fully masked keys, preserving the active order.
            valid = attn_mask[0, 0, 0] == 0
            prefix, i = "attn", rf_layers
            rf_layers += 1
        elif query.shape[1] == 12 and text_layers < 25:
            valid = slice(None)
            prefix, i = "text", text_layers
            text_layers += 1
        else:
            return y
        for name, t in zip("qkvy", (query, key, value, y), strict=True):
            arr = t[0].transpose(0, 1)
            save(f"{prefix}_{name}_{i}", arr[valid] if name in "kv" else arr)
        return y

    def trace_block(i):
        def before(_, inputs):
            if len(times) == args.step + 1:
                save(f"attention_in_{i}", inputs[0])
                for name, t in zip("kv", inputs[3][:2], strict=True):
                    save(f"kv_{i}_text_{name}", t[0])
        def after(_, inputs, output):
            if len(times) == args.step + 1:
                save(f"block_all_{i}", output)
                if args.step:
                    save(f"block_{i}", output[0], selected_step=True)
        return before, after

    def trace_selected(key):
        def hook(module, inputs, output):
            if len(times) == args.step + 1:
                save(key, output[0], selected_step=True)
        return hook

    def trace_modulation(layer):
        fn = layer.modulation
        def modulation(embedding):
            triple = fn(embedding)
            mods.extend(t[0, 0] for t in triple)
            return triple
        return modulation

    if args.text_mlp:
        def save_output(key):
            def hook(module, inputs, output):
                save(key, output[0])
            return hook

        def save_input(key):
            def hook(module, inputs):
                save(key, inputs[0][0])
            return hook

        for i, layer in enumerate(model.pretrained_text_backbone.backbone.layers):
            layer.attn_norm.register_forward_hook(save_output(f"text_attn_norm_{i}"))
            layer.attn.Wqkv.register_forward_hook(save_output(f"text_qkv_{i}"))
            layer.mlp_norm.register_forward_hook(save_output(f"text_mlp_norm_{i}"))
            layer.mlp.Wi.register_forward_hook(save_output(f"text_wi_{i}"))
            layer.mlp.Wo.register_forward_pre_hook(save_input(f"text_geglu_{i}"))
            layer.mlp.Wo.register_forward_hook(save_output(f"text_wo_{i}"))

    for i, block in enumerate(model.blocks):
        before, after = trace_block(i)
        block.attention.register_forward_pre_hook(before)
        if args.step:
            block.attention.register_forward_hook(trace_selected(f"attention_{i}"))
        block.register_forward_hook(after)
        for sub in (block.attention_adaln, block.mlp_adaln):
            sub.modulation = trace_modulation(sub)
    def trace_time(module, inputs, output):
        timesteps.append(inputs[0][0])
        times.append(output[0])

    def trace_output(module, inputs, output):
        if len(times) == args.step + 1:
            save("rf_out_norm" if module is model.out_norm else "rf_out_proj", output)

    model.out_norm.register_forward_hook(trace_output)
    model.out_proj.register_forward_hook(trace_output)
    if args.step:
        model.in_proj.register_forward_hook(trace_selected("in_proj"))
    if args.rf_mlp is not None:
        mlp = model.blocks[args.rf_mlp].mlp

        def trace_mlp(module, inputs, output):
            if len(times) != args.step + 1:
                return
            if module is mlp.w1:
                save("mlp_input", inputs[0])
            if module is mlp.w2:
                save("mlp_swiglu", inputs[0])
            name = "w1" if module is mlp.w1 else "w2" if module is mlp.w2 else "w3"
            save("mlp_" + name + "_weight", module.weight)
            save("mlp_" + name, output)

        for layer in (mlp.w1, mlp.w2, mlp.w3):
            layer.register_forward_hook(trace_mlp)
    model.cond_module.register_forward_hook(trace_time)
    sample = generation.sample_euler_rf_cfg

    def trace_sample(*a, **kw):
        save("noise", kw["initial_noise"])
        out = sample(*a, **kw)
        save("latent", out)
        return out

    with patch.object(torch.nn.functional, "scaled_dot_product_attention", trace_sdpa), \
            patch.object(generation, "sample_euler_rf_cfg", trace_sample):
        result = rt.synthesize(SamplingRequest(text=opts["text"], seconds=opts["seconds"],
            seed=opts["seed"], num_steps=opts["steps"], trim_tail=False))
    save("audio", result.audio)
    if (len(times), len(mods), text_layers, rf_layers) != (40, 40 * 72, 25, 12):
        raise RuntimeError(f"unexpected model trace: {len(times)}, {len(mods)}, {text_layers}, {rf_layers}")
    save("timestep", torch.stack(timesteps))
    if args.step:
        save("time", times[args.step], selected_step=True)
    save("time_table", torch.stack(times))
    save("modulations", torch.stack(mods).view(40, 72, 1280).transpose(0, 1))
    (args.out / "manifest.json").write_text(json.dumps(dict(tensors=tensors,
        cfg_rows=[base["tensors"][f"t_{i}"]["shape"][0] for i in range(40)],
        step=args.step, rf_mlp=args.rf_mlp, torch=torch.__version__, precision=opts["precision"]), indent=2), "utf8")
    print(f"Verified base noise, latent, audio. Wrote {len(tensors)-3} additional tensors to {args.out}")


if __name__ == "__main__":
    main()
