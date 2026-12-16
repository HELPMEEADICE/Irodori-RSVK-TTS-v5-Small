"""Compare flat .f32, PCM WAV or directories of matching captures, without a GPU."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np


def load(path):
    with path.open("rb") as fp:
        digest = hashlib.file_digest(fp,"sha256").hexdigest()
    if path.suffix.lower() == ".wav":
        import soundfile as sf
        x,rate = sf.read(path,dtype="float32",always_2d=True)
        if rate != 48000 or x.shape[1] != 1:
            raise ValueError(f"{path}: expected 48kHz mono, got {rate} Hz, {x.shape[1]} channels")
        x = x.ravel()
    else:
        if path.stat().st_size % 4:
            raise ValueError(f"{path}: data length is not a multiple of 4")
        x = np.memmap(path,dtype="<f4",mode="r") if path.stat().st_size else np.array([],dtype="<f4")
    return x, {"length":x.size, "sha256":digest, "nan":int(np.isnan(x).sum()),
               "inf":int(np.isinf(x).sum())}


def measure(ref, actual):
    x,a = load(ref)
    y,b = load(actual)
    result = dict(reference=a, actual=b, bitwise_file=a["sha256"]==b["sha256"])
    if a["length"] != b["length"]:
        return dict(result,error="length mismatch")
    if any(meta["nan"] or meta["inf"] for meta in (a,b)):
        return dict(result,error="nonfinite tensor")
    if not x.size:
        return dict(result,empty=True)

    max_abs = sum_abs = err2 = ref2 = got2 = dot = 0.
    different = 0
    first = None
    for start in range(0,x.size,1<<18):
        left = x[start:start+(1<<18)]
        right = y[start:start+(1<<18)]
        if not result["bitwise_file"]:
            # Values are decoded float32 for both PCM and raw captures.
            # Include signed zero and distinguish a WAV header-only change.
            mask = left.view(np.uint32) != right.view(np.uint32)
            count = int(np.count_nonzero(mask))
            different += count
            if first is None and count:
                i = int(np.argmax(mask))
                first = dict(index=start+i, reference=float(left[i]), actual=float(right[i]))
        u = left.astype(np.float64)
        v = right.astype(np.float64)
        err = u-v
        max_abs = max(max_abs,float(np.max(np.abs(err))))
        sum_abs += np.sum(np.abs(err))
        err2 += np.dot(err,err)
        ref2 += np.dot(u,u)
        got2 += np.dot(v,v)
        dot += np.dot(u,v)

    snr = 10*math.log10(ref2/err2) if err2 and ref2 else ("+inf" if not err2 else "-inf")
    cosine = dot/math.sqrt(ref2*got2) if ref2 and got2 else float(ref2==got2)
    relative = math.sqrt(err2/ref2) if ref2 else ("+inf" if err2 else 0.)
    return dict(result,different_values=different,first_difference=first,
                max_abs=max_abs,mean_abs=sum_abs/x.size,relative_l2=relative,
                rmse=math.sqrt(err2/x.size),cosine=min(1.,max(-1.,cosine)),snr_db=snr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("actual",type=Path)
    p.add_argument("--report",type=Path)
    p.add_argument("--exact",action="store_true",help="require byte identity")
    p.add_argument("--max-abs",type=float)
    p.add_argument("--min-cosine",type=float)
    p.add_argument("--strict",action="store_true",help="require all reference files")
    args = p.parse_args()
    ref,actual=args.reference,args.actual
    missing=[]
    if ref.is_dir() and actual.is_dir():
        files=sorted(path.name for path in ref.iterdir() if path.suffix in {".f32",".wav"})
        missing=[name for name in files if not (actual/name).is_file()]
        pairs=[(ref/name,actual/name) for name in files if name not in missing]
    elif ref.is_file() and actual.is_file():
        pairs=[(ref,actual)]
    else:
        p.error("specify two files or two directories")
    if not pairs:
        p.error("no matching captures")
    report = {"missing":missing,"pairs":{}}
    failed=bool(args.strict and missing)
    if missing:
        print(f"{len(missing)} missing captures", file=sys.stderr)
    for a,b in pairs:
        data = measure(a,b)
        if args.exact and not data["bitwise_file"]:
            data.setdefault("error","SHA256 mismatch")
        if "max_abs" in data:
            if args.max_abs is not None and data["max_abs"]>args.max_abs:
                data.setdefault("error","max_abs over threshold")
            if args.min_cosine is not None and data["cosine"]<args.min_cosine:
                data.setdefault("error","cosine below threshold")
        report["pairs"][a.name]=data
        failed |= "error" in data
        if args.report:
            print(a.name, {k:v for k,v in data.items() if k not in {"reference","actual"}})
    if args.report:
        args.report.write_text(json.dumps(report,indent=2,allow_nan=False),"utf8")
    else:
        print(json.dumps(report,indent=2,allow_nan=False))
    return int(failed)


if __name__=="__main__":
    sys.exit(main())
