"""Longer three-sentence diagnostic, independent of the short suite.
Run with the development Python and --reference. Use --existing to audit
already captured data offline. A threshold violation is a nonzero exit.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import measure
from suite import LIMITS

TEXT = "こんにちは。今日はいい天気ですね。午後は一緒に公園を散歩しませんか？"
HERE = Path(__file__).parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--reference", type=Path)
p.add_argument("--exe", type=Path, default=Path("dist/irodori-both/irodori.exe"))
p.add_argument("--out", type=Path, default=Path("golden/passage"))
p.add_argument("--existing", type=Path, help="existing directory with the six listening files")
args = p.parse_args()
if not args.reference and not args.existing:
    p.error("--reference is required for new captures")
args.out.mkdir(parents=True, exist_ok=True)
clips = args.existing or args.out
records = []
for dtype, ref_name, name in [("bf16", "natural", "aligned"), ("fp32", "ieee", "ieee")]:
    ref = clips / f"python-{ref_name}.wav"
    capture = args.out / dtype
    if not args.existing:
        subprocess.run([sys.executable, "-B", HERE / "capture.py", "--out", capture,
                        "--reference", args.reference, "--precision", dtype, "--steps", "40",
                        "--text", TEXT, "--seconds", "7.08", "--seed", "42", "--no-tf32"], check=True)
        ref.write_bytes((capture / "audio.wav").read_bytes())
    for backend in ("cuda", "vulkan"):
        wav = clips / f"{backend}-{name}.wav"
        if not args.existing:
            subprocess.run([args.exe, "synthesize", "--backend", backend, "--dtype", dtype,
                            "--models", args.reference / "models", "--text", TEXT, "--seed", "42",
                            "--steps", "40", "--seconds", "7.08", "--no-trim",
                            "--noise", capture / "noise.f32", "--output", wav], check=True)
        m = measure(ref, wav)
        if m.get("error") or m["actual"]["length"] != 339840:
            raise ValueError(m)
        spec = json.loads(subprocess.check_output([sys.executable, "-B", HERE / "audio.py",
                         ref, wav, "--tile-period", "65536", "--boundary", "201600"]))
        limit = LIMITS[dtype]
        row = dict(dtype=dtype, backend=backend, samples=m["actual"]["length"],
                   reference_sha256=m["reference"]["sha256"], actual_sha256=m["actual"]["sha256"],
                   **{k:m[k] for k in ("max_abs", "mean_abs", "relative_l2", "rmse", "cosine", "snr_db")},
                   spectral_db=spec["spectra"][1]["log_spectral_distance_db"],
                   flagged_boundaries=spec["transients"]["flagged_boundaries"],
                   within_short_limits=m["max_abs"] <= limit["audio_abs"] and
                   m["cosine"] >= limit["audio_cosine"] and m["relative_l2"] <= limit["relative_l2"])
        records.append(row)
        print(dtype, backend, m["snr_db"], row["within_short_limits"])
with (args.out / "passage.csv").open("w", encoding="utf8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
sys.exit(int(any(not row["within_short_limits"] for row in records)))
