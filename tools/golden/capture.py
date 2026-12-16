"""Development only. Run via the reference distribution's build_venv/python.exe -B."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
parser = argparse.ArgumentParser()
parser.add_argument("--reference", required=True, type=Path)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--device", default="cuda")
parser.add_argument("--precision", choices=("fp32","bf16"), default="fp32")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--text", default="こんにちは")
parser.add_argument("--seconds", type=float, default=2)
parser.add_argument("--predict", action="store_true")
parser.add_argument("--steps", type=int, default=40)
parser.add_argument("--ref-wav")
group=parser.add_mutually_exclusive_group()
group.add_argument("--no-ref-normalize",dest="ref_normalize_db",action="store_const",const=None,
                   help="Leave input reference loudness unchanged (peak safety still applies)")
group.add_argument("--ref-normalize-db",type=float)
parser.set_defaults(ref_normalize_db=-16.)
parser.add_argument("--noise", type=Path)
parser.add_argument("--trim-tail", action="store_true")
parser.add_argument("--no-tf32", action="store_true",help="Disable TF32 in cuBLAS and cuDNN")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(args.reference.resolve()))

import numpy as np
import torch
from irodori_tts import generation
from irodori_tts.audio_io import load_audio
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest, save_wav

if args.no_tf32:
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
manifest = {"args":vars(args), "torch":torch.__version__, "tensors":{},
            "matmul_tf32":torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32":torch.backends.cudnn.allow_tf32}

def save(key, x, *, codec=False, row=False):
    if key in manifest["tensors"]:
        return
    if isinstance(x, tuple):
        x = x[0]
    if row:
        x = x[0]
    if codec and x.ndim==3:
        x = x.transpose(1,2)
    arr = x.detach().float().cpu().contiguous().numpy()
    if not np.isfinite(arr).all():
        raise ValueError(f"nonfinite tensor {key}")
    arr.tofile(args.out / f"{key}.f32")
    manifest["tensors"][key] = {"shape":list(arr.shape),"dtype":str(x.dtype),
                                "sha256":hashlib.sha256(arr.tobytes()).hexdigest()}

def hook(module, name, **kwargs):
    def capture(m, args, output):
        save(name, output, **kwargs)
    module.register_forward_hook(capture)

models = args.reference / "models"
rt = InferenceRuntime.from_key(RuntimeKey(
    checkpoint=str(models/"Irodori-TTS-v5-Small/model.safetensors"),
    codec_repo=str(models/"Semantic-DACVAE-Japanese-32dim/weights.pth"),
    model_precision=args.precision, model_device=args.device, codec_device=args.device))
m=rt.model
codec=rt.codec.model
for name, layer in m.pretrained_text_backbone.backbone.named_modules():
    if name=="embeddings" or name.startswith("layers.") and (
          name.count(".")==1 or name.endswith(".attn")):
        hook(layer,"text_"+name)
for i, block in enumerate(m.blocks):
    hook(block,f"block_{i}",row=True)
    hook(block.attention,f"attention_{i}",row=True)
for i,block in enumerate(m.speaker_encoder.blocks):
    hook(block,f"speaker_{i}",row=True)
hook(m.in_proj,"in_proj",row=True)
hook(m.cond_module,"time",row=True)
hook(m.text_encoder,"projected_text",row=True)
hook(m.duration_predictor,"duration")
for i, block in enumerate(m.duration_predictor.token_blocks):
    hook(block, f"duration_{i}",row=True)
for head in ("token_out_proj","unit_out_proj","scope_rate_out_proj"):
    hook(getattr(m.duration_predictor,head),f"duration_{head}")
for i, layer in enumerate(codec.decoder.model):
    hook(layer,f"decoder_{i}",codec=True)
hook(codec.quantizer.out_proj,"out_proj",codec=True)
for i, layer in enumerate(codec.encoder.block):
    hook(layer,f"encoder_{i}",codec=True)

def capture_ref(module, inputs):
    save("reference",inputs[0])
codec.encoder.register_forward_pre_hook(capture_ref)
encode = rt.codec.encode_waveform
def ref(*a, **kw):
    save("input_audio",a[0] if a else kw["waveform"])
    z = encode(*a,**kw)
    save("reference_latent",z)
    return z
rt.codec.encode_waveform=ref

sample=generation.sample_euler_rf_cfg
velocity=m.velocity
step=0
def capture_velocity(x,t,conditions,*a,**kw):
    global step
    save(f"step_{step}",x[0])
    save(f"t_{step}",t)
    v=velocity(x,t,conditions,*a,**kw)
    save(f"velocity_{step}",v)
    step+=1
    return v
m.velocity=capture_velocity

def sample_with_capture(model,conditions,mask,**kw):
    for k,v in vars(conditions).items():
        if torch.is_tensor(v):
            save(k,v)
    noise=kw["initial_noise"]
    if args.noise:
        x=torch.from_numpy(np.fromfile(args.noise,dtype="<f4"))
        noise=x.reshape(noise.shape).to(noise)
        kw["initial_noise"]=noise
    save("noise",noise)
    out=sample(model,conditions,mask,**kw)
    save(f"step_{step}",out)
    save("latent",out)
    return out
generation.sample_euler_rf_cfg=sample_with_capture

def ids(module, inputs):
    save("ids",inputs[0])
m.pretrained_text_backbone.register_forward_pre_hook(ids)
result=rt.synthesize(SamplingRequest(text=args.text, seconds=None if args.predict else args.seconds,
    seed=args.seed,num_steps=args.steps,ref_wav=args.ref_wav,trim_tail=args.trim_tail,
    ref_normalize_db=args.ref_normalize_db))
assert step==args.steps,step
save("audio",result.audio)
wav=save_wav(args.out/"audio.wav",result.audio,result.sample_rate)
# Feed the exact PCM file back through the reference loudness path for
# the Rust WAV reader + input conditioning regression test.
pcm,rate=load_audio(wav)
save("preprocessed",rt.codec._normalize_loudness(pcm,rate,-16.))
manifest["sample_rate"]=result.sample_rate
manifest["wav_sha256"]=hashlib.sha256(wav.read_bytes()).hexdigest()
(args.out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str),"utf8")
print(f"Wrote {len(manifest['tensors'])} tensors in {args.out}")
