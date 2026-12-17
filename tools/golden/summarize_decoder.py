"""Read injected probe_decoder.py reports offline. Never runs an inference engine."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys


LAYERS = ["out_proj", *(f"decoder_{n}" for n in range(25))]
METRICS = ("different_values", "max_abs", "mean_abs", "relative_l2", "rmse", "cosine", "snr_db")
TESTS = ("strict_vs_allowed", "strict_vs_rust", "allowed_vs_rust")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def metrics(pair):
    data = {k: pair[k] for k in METRICS}
    for side in ("reference", "actual"):
        value = pair[side]
        data[side + "_sha256"] = value["sha256"]
        if value["nan"] or value["inf"] or value["length"] != pair["actual"]["length"]:
            raise ValueError("invalid or nonfinite pair")
    return data


def collect(name, directory, verify_raw):
    path = directory / "report.json"
    data = json.loads(path.read_text("utf8"))
    source, rust, tests = data["source"], data["rust"], data["tests"]
    keys, mode = source["keys"], rust["codec_math"]
    if keys not in ([], LAYERS) or set(tests) != set(TESTS) or mode not in ("tf32", "fp32", "fp16_acc32"):
        raise ValueError("expected an injected capture with all decoder layers or only audio")
    scope = rust.get("decoder_tf32_scope")
    if mode == "fp16_acc32" and (scope != "off" or source["dtype"] != "bf16"):
        raise ValueError("expected BF16 and TF32 off for FP16 decode")
    if source["latent_sha256"] != rust["injected_sha256"]:
        raise ValueError("different injected latent")
    samples = source["frames"] * 1920
    raw = directory / "rust"
    if verify_raw:
        stats = json.loads((raw / "stats.json").read_text("utf8"))
        if ((stats["backend"], stats["codec"], stats["codec_math"], stats["dtype"], stats["sample_rate"],
             stats["last"]["steps"], stats["last"]["seed"], stats["last"]["samples"])
                != ("cuda", "fp32", mode, source["dtype"], 48000, 40, 42, samples)
                or scope is not None and stats.get("decoder_tf32_scope") != scope
                or digest(raw / "latent.f32") != rust["computed_sha256"]
                or digest(raw / "noise.f32") != source["noise_sha256"]):
            raise ValueError("trace run settings or input digest mismatch")
    # Each waveform and each stage occurs in exactly two pairwise tests.
    pa, pr, ar = (tests[k]["pairs"] for k in TESTS)
    if any(set(pairs) != {*keys, "audio", "audio.wav"} for pairs in (pa, pr, ar)):
        raise ValueError("missing or unexpected comparison")
    for key in pa:
        if (pa[key]["reference"] != pr[key]["reference"] or pa[key]["actual"] != ar[key]["reference"]
                or pr[key]["actual"] != ar[key]["actual"]):
            raise ValueError(f"inputs differ between comparisons at {key}")
        if verify_raw and digest(raw / (key if key == "audio.wav" else key + ".f32")) != pr[key]["actual"]["sha256"]:
            raise ValueError(f"changed Rust trace at {key}")
    report_sha = digest(path)
    for test in TESTS:
        entry = tests[test]
        pairs, pcm, transients = entry["pairs"], entry["actual"], entry["transients"]
        if (pcm["samples"] != samples or pcm["sha256"] != pairs["audio.wav"]["actual"]["sha256"]
                or any(pairs[k]["actual"]["length"] != samples for k in ("audio", "audio.wav"))):
            raise ValueError("unexpected length or PCM digest")
        errors = [e for e in data["errors"] if e.startswith(test + "/")]
        row = dict(run=name, test=test, frames=source["frames"], samples=samples, dtype=source["dtype"],
                   reference="python_cudnn_tf32" if test == "allowed_vs_rust" else "python_strict",
                   actual="python_cudnn_tf32" if test == "strict_vs_allowed" else f"cuda_{mode}",
                   decoder_tf32_scope=scope if test != "strict_vs_allowed" else "",
                   status="fail" if errors else "pass", errors=len(errors), layers=len(keys))
        first = next((k for k in keys if not pairs[k]["bitwise_file"]), "")
        worst = max(keys, key=lambda k: float(pairs[k]["relative_l2"]), default="")
        row.update(first_layer_diff=first, peak_l2_layer=worst, peak_layer_l2=pairs[worst]["relative_l2"] if worst else "")
        for key, prefix in (("audio", "float_"), ("audio.wav", "pcm_")):
            row.update({prefix + k: v for k, v in metrics(pairs[key]).items()})
        row.update(peak=pcm["peak"], rms=pcm["rms"], pcm_rail_count=pcm["pcm_rail_count"],
                   flagged_blocks=transients["flagged_blocks"], max_jump_error=transients["max_jump_error"])
        spectra = {s["n_fft"]: s for s in entry["spectra"]}
        for n in (512, 1024, 2048):
            row[f"lsd{n}_db"] = spectra[n]["log_spectral_distance_db"]
            row[f"p95_lsd{n}_db"] = spectra[n]["p95_log_spectral_distance_db"]
            row[f"convergence{n}"] = spectra[n]["spectral_convergence"]
        row.update({k: source[k] for k in ("device", "torch", "cuda", "cudnn", "weights_sha256", "manifest_sha256",
                                          "noise_sha256", "latent_sha256")})
        row.update(rust_codec_math=mode, exe_sha256=rust["exe_sha256"], computed_sha256=rust["computed_sha256"],
                   report_sha256=report_sha)
        for key in keys:
            yield "layers", dict(run=name, test=test, layer=key, elements=pairs[key]["actual"]["length"],
                                 status="fail" if test + "/" + key in errors else "pass", **metrics(pairs[key]))
        yield "summary", row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="append", required=True, metavar="NAME=DIRECTORY")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--layers", type=Path, help="also write a per-layer CSV for full traces")
    p.add_argument("--verify-raw", action="store_true", help="check retained Rust stats and tensor hashes")
    args = p.parse_args()
    if args.out.exists() or args.layers and (args.layers.exists() or args.layers.resolve() == args.out.resolve()):
        p.error("choose distinct new CSV paths")
    names, rows = set(), {"summary": [], "layers": []}
    for spec in args.run:
        name, _, folder = spec.partition("=")
        if not folder or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", name) or name in names:
            p.error("each input needs a unique portable NAME=DIRECTORY")
        names.add(name)
        for kind, row in collect(name, Path(folder), args.verify_raw):
            rows[kind].append(row)
    if args.layers and not rows["layers"]:
        p.error("no layers were captured")
    for kind, target in (("summary", args.out), ("layers", args.layers)):
        if target:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("x", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[kind][0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows[kind])
            print(kind, len(rows[kind]))
    return int(any(row["errors"] for row in rows["summary"]))


if __name__ == "__main__":
    sys.exit(main())
