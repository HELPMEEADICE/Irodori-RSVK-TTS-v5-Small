"""Regenerate Rust schema fingerprints from a verified pair of original files.

First run tools/verify-models.ps1 with a trusted models-lock.json. Then run
this tool with the reference distribution's build_venv/python.exe -B. Review
the printed dimensions against the model math and GPU kernels before changing
MAIN_SCHEMA or CODEC_SCHEMA in crates/weights/src/lib.rs. These fingerprints
describe names, dtypes and dimensions, not the values in tensor storage.
"""
import argparse
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
import torch


def digest(label, records, verbose):
    h = hashlib.sha256()
    for record in sorted(records):
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        if verbose:
            print(line)
        h.update((line + "\n").encode("utf8"))
    print(label, len(records), h.hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    with safe_open(args.models / "Irodori-TTS-v5-Small/model.safetensors", "pt", device="cpu") as f:
        records = [(k, f.get_slice(k).get_dtype(), f.get_slice(k).get_shape()) for k in f.keys()]
    digest("MAIN_SCHEMA", records, args.verbose)
    codec = torch.load(args.models / "Semantic-DACVAE-Japanese-32dim/weights.pth",
                       map_location="meta", weights_only=True, mmap=True)
    records = [(k, {torch.float32: "F32"}[v.dtype], list(v.shape)) for k, v in codec["state_dict"].items()]
    digest("CODEC_SCHEMA", records, args.verbose)
