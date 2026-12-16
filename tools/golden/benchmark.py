"""Development benchmark of the read-only reference with its CUDA optimizations."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
sys.dont_write_bytecode=True
p=argparse.ArgumentParser()
p.add_argument("--reference", type=Path, required=True)
p.add_argument("--seconds",default="1,5,10,20,30,45,60")
p.add_argument("--runs",type=int,default=3)
p.add_argument("--warmup",type=int,default=1)
p.add_argument("--text",default="こんにちは。今日はいい天気ですね。")
p.add_argument("--mixed",action="store_true")
p.add_argument("--budget-mib",type=int,default=6144)
p.add_argument("--out",type=Path,required=True)
p.add_argument("--ref-wav")
p.add_argument("--no-cudnn-tf32",action="store_true",help="disable cuDNN TF32 only, without changing cuBLAS")
args=p.parse_args()
if args.out.resolve().is_relative_to(args.reference.resolve()):
    p.error("write benchmark results outside the reference tree")
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",IRODORI_SDPA_CUDNN="0")
sys.path.insert(0,str(args.reference.resolve()))
import torch
import yaml
from api.inference import Engine
cfg=yaml.safe_load((args.reference/"config.yaml").read_text("utf8"))
for name in ["path","codec_path"]:
    cfg["model"][name]=str(args.reference/cfg["model"][name])
cfg["model"].update(device="cuda",dtype="bfloat16",warmup=False)
if args.budget_mib:
    torch.cuda.set_per_process_memory_fraction(args.budget_mib*1048576/torch.cuda.get_device_properties(0).total_memory)
if args.no_cudnn_tf32:
    torch.backends.cudnn.allow_tf32=False
engine=Engine(cfg)
seconds=list(map(float,args.seconds.split(",")))
args.out.parent.mkdir(exist_ok=True,parents=True)
with args.out.open("w",encoding="utf8") as f:
    for group in range(1 if args.mixed else len(seconds)):
        for i in range(args.warmup+args.runs):
            sec=seconds[i%len(seconds) if args.mixed else group]
            r=dict(text=args.text,seconds=sec,seed=42+i,trim_tail=False,num_steps=40)
            if args.ref_wav:
                r["reference_audio"]=[args.ref_wav]
            torch.cuda.synchronize()
            t=time.perf_counter()
            y,rate,stats=engine.synthesize(r)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-t
            assert len(y)==int(sec*48000) and rate==48000
            if args.no_cudnn_tf32 and torch.backends.cudnn.allow_tf32:
                raise RuntimeError("cuDNN TF32 was enabled during the controlled run")
            free,total=torch.cuda.mem_get_info()
            stats.update(seconds=sec,samples=len(y),warmup=i<args.warmup,wall_ms=elapsed*1000,rtf=elapsed/sec,
                         matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                         cudnn_tf32=torch.backends.cudnn.allow_tf32,cudnn_version=torch.backends.cudnn.version(),
                         driver_used=total-free,pool_peak=torch.cuda.max_memory_reserved(),
                         retries=torch.cuda.memory_stats()["num_alloc_retries"],oom=torch.cuda.memory_stats()["num_ooms"])
            print(json.dumps(stats),file=f,flush=True)

