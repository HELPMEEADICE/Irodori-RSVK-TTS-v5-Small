"""Read one suite output directory offline, emit one CSV row per case/backend."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import suite


def rows(directory):
    for key, errors in json.loads((directory / "summary.json").read_text("utf8")).items():
        path = directory / key
        row = dict(case=key, errors=len(errors))
        if (path / "report.json").is_file():
            report = json.loads((path / "report.json").read_text("utf8"))
            stats = json.loads((path / "stats.json").read_text("utf8"))
            row["codec_math"] = suite.codec_math(stats, report.get("codec_math"))
            pairs = report["pairs"]
            row["pairs"] = len(pairs)
            row["exact_noise"] = pairs.get("noise.f32", {}).get("bitwise_file")
            row["exact_ids"] = pairs.get("ids.f32", {}).get("bitwise_file")
            for name, prefix in (("latent.f32", "latent"), ("audio.f32", "audio"),
                                 ("audio.wav", "wav"), ("replay.wav", "replay")):
                if name not in pairs:
                    continue
                for metric in ("snr_db", "max_abs", "cosine", "relative_l2"):
                    row[prefix + "_" + metric] = pairs[name].get(metric)
            if "replay.wav" in pairs and "audio.wav" in pairs:
                row["exact_replay"] = (pairs["audio.wav"]["actual"]["sha256"]
                                       == pairs["replay.wav"]["actual"]["sha256"])
        if (path / "spectral.json").is_file():
            data = json.loads((path / "spectral.json").read_text("utf8"))
            row["samples"] = data["actual"]["samples"]
            row["flagged_blocks"] = data["transients"]["flagged_blocks"]
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    records = list(rows(args.directory))
    columns = list(dict.fromkeys(key for row in records for key in row))
    writer = csv.DictWriter(sys.stdout, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    sys.exit(int(any(row["errors"] for row in records) or not records))
