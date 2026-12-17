"""Export portable numerical summaries from suite, candidates and long reports on CPU."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import suite
import audio


FIELDS = ("run variant backend case dtype codec_math decoder_tf32_scope status errors frames predicted pairs first_step_diff "
          "first_velocity_diff text_l2 velocity0_l2 velocity20_l2 latent_l2 latent_max "
          "audio_snr audio_nan audio_inf pcm_path samples pcm_max pcm_cosine pcm_snr pcm_rail_count "
          "lsd1024 lsd_path trace_replay_exact flagged_boundaries reference_sha256 actual_sha256").split()


def label(s):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", s):
        raise ValueError("expected a portable name without path components")
    return s


def read(file):
    return json.loads(file.read_text("utf8"))


def discover(root):
    run = read(root / "run.json") if (root / "run.json").exists() else {}
    if "variants" in run:
        for name, _ in run["variants"]:
            for backend in run["backends"]:
                for case in run["cases"]:
                    yield label(name), label(backend), label(case), root / name / backend / case, 0
    elif "label" in run:
        yield label(run["label"]), label(run["backend"]), "long60", root, 0
    elif (root / "summary.json").exists():
        for name, errors in read(root / "summary.json").items():
            backend, case = label(name).split("-", 1)
            yield label(run.get("candidate", backend + "_suite")), backend, case, root / name, len(errors)
    elif (root / "results.csv").exists():
        with (root / "results.csv").open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                name = label(row["variant"])
                yield name, label(row["backend"]), "long60", root / name, int(bool(row["errors"]))
    else:
        raise ValueError("expected a suite run, candidates matrix or long result directory")


def details(path, case, backend, prior, expected_math=None):
    report = read(path / "report.json")
    errors = max(prior, len(report["errors"]))
    pairs = {k.removesuffix(".f32"): v for k, v in report["pairs"].items()}
    stats = read(path / ("trace-stats.json" if case == "long60" else "stats.json"))
    if stats["backend"] != backend or stats["dtype"] not in ("fp32", "bf16"):
        raise ValueError("backend or dtype mismatch")
    actual_math = suite.codec_math(stats, expected_math)
    if report.get("codec_math", actual_math) != actual_math:
        raise ValueError("codec math differs from the trace")
    scope = stats.get("decoder_tf32_scope")
    if report.get("decoder_tf32_scope", scope) != scope:
        raise ValueError("decoder scope differs from the trace")
    if (path / "replay-stats.json").exists():
        replay = read(path / "replay-stats.json")
        suite.codec_math(replay, actual_math)
        if replay.get("decoder_tf32_scope") != scope:
            raise ValueError("decoder scope differs from the replay")
    row = dict(dtype=stats["dtype"], codec_math=actual_math, decoder_tf32_scope=scope,
               frames=int(stats["last"]["frames"]), pairs=len(pairs), errors=errors,
               status="fail" if errors else "pass", text_l2=pairs["text"]["relative_l2"])
    if case == "duration":
        row["predicted"] = float(report["actual"])
        return row
    for prefix in ("velocity", "step"):
        indices = sorted(int(k.split("_")[1]) for k in pairs if re.fullmatch(prefix + r"_\d+", k))
        row[f"first_{prefix}_diff"] = next((i for i in indices if not pairs[f"{prefix}_{i}"]["bitwise_file"]), None)
    audio_pair = pairs["audio"]
    wav_name = "replay.wav" if "replay.wav" in pairs else "audio.wav"
    wav = pairs[wav_name]
    if suite.digest(path / wav_name) != wav["actual"]["sha256"]:
        raise ValueError("WAV digest mismatch")
    spec = read(path / "spectral.json")
    pcm = spec["actual"]
    if pcm["sha256"] == wav["actual"]["sha256"]:
        lsd_path = wav_name
    else:
        if pcm["sha256"] != pairs["audio.wav"]["actual"]["sha256"]:
            raise ValueError("spectral report waveform mismatch")
        lsd_path = "audio.wav"
        pcm = audio.stats(audio.read(path / wav_name), path / wav_name)
    trace = pairs.get("trace.wav", pairs.get("audio.wav"))
    row.update(velocity0_l2=pairs["velocity_0"]["relative_l2"], velocity20_l2=pairs["velocity_20"]["relative_l2"],
               latent_l2=pairs["latent"]["relative_l2"], latent_max=pairs["latent"]["max_abs"],
               audio_snr=audio_pair["snr_db"], audio_nan=audio_pair["actual"]["nan"],
               audio_inf=audio_pair["actual"]["inf"], pcm_path=wav_name, samples=pcm["samples"],
               pcm_max=wav["max_abs"], pcm_cosine=wav["cosine"], pcm_snr=wav["snr_db"],
               pcm_rail_count=pcm["pcm_rail_count"], lsd_path=lsd_path,
               lsd1024=next(s["log_spectral_distance_db"] for s in spec["spectra"] if s["n_fft"] == 1024),
               trace_replay_exact=trace["actual"]["sha256"] == wav["actual"]["sha256"] if "replay.wav" in pairs else None,
               reference_sha256=wav["reference"]["sha256"], actual_sha256=wav["actual"]["sha256"])
    transients = spec["transients"]
    if transients["boundaries"]:
        row["flagged_boundaries"] = transients["flagged_boundaries"]
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="append", required=True, metavar="NAME=DIRECTORY")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for item in args.run:
        name, sep, folder = item.partition("=")
        if not sep or not folder:
            p.error("expected NAME=DIRECTORY")
        root = Path(folder)
        plan = read(root / "run.json") if (root / "run.json").exists() else {}
        for variant, backend, case, path, prior in discover(root):
            row = dict(run=label(name), variant=variant, backend=backend, case=case)
            try:
                run = read(path / "run.json") if (path / "run.json").exists() else plan
                flags = dict(run.get("variants", [])).get(variant, run.get("flags", {}))
                dtype = run.get("references", {}).get(case, {}).get("dtype", "bf16")
                expected = suite.requested_math(flags, backend, dtype)
                recorded = run.get("requested_codec_math", expected)
                if isinstance(recorded, dict):
                    recorded = recorded[backend]
                recorded = run.get("case_codec_math", {}).get(f"{backend}-{case}", recorded)
                if recorded not in ("auto", "tf32", "fp32", "fp16_acc32") or expected not in ("auto", recorded):
                    raise ValueError("recorded decoder math and flags disagree")
                row.update(details(path, case, backend, prior, recorded))
            except (KeyError, ValueError, TypeError, StopIteration, OSError) as exc:
                print(name, variant, backend, case, "incomplete", str(exc), file=sys.stderr)
                row.update(status="incomplete", errors=max(prior, 1))
            rows.append(row)
    if not rows:
        p.error("no numerical reports found")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    failures = sum(r["status"] != "pass" for r in rows)
    print(f"{len(rows)} rows, {failures} failing or incomplete")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
