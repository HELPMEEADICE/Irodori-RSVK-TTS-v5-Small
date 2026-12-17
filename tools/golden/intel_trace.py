"""Compare ordered Vulkan trace hashes and production WAVs without a GPU."""
import argparse
from collections import Counter
import hashlib
from itertools import zip_longest
from pathlib import Path
import re

import audio


RECORD = re.compile(r"trace_sha256 (\S+) ([1-9][0-9]*) ([1-9][0-9]*) ([0-9a-f]{64})")


def records(directory):
    path = directory / "trace.log"
    counts = Counter()
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.startswith("trace_sha256"):
                continue
            match = RECORD.fullmatch(line.rstrip("\n"))
            if not match:
                raise ValueError(f"{path}:{line_no}: invalid trace record")
            counts[match[1]] += 1
            yield match.groups()
    for prefix, size in (("step", 41), ("velocity", 40), ("block", 12), ("decoder", 25)):
        for i in range(size):
            if not counts[f"{prefix}_{i}"]:
                raise ValueError(f"{path}: missing {prefix}_{i}")
    if counts["decoder_24"] < 2:
        raise ValueError(f"{path}: missing repeated decoder_24")
    print(f"{path}: {counts.total()} records, decoder_24 x {counts['decoder_24']}")


def check(before, after, seconds):
    if before.samefile(after):
        raise ValueError("expected two different trace directories")
    for i, (left, right) in enumerate(zip_longest(records(before), records(after)), 1):
        if left != right:
            raise ValueError(f"trace record {i} differs: {left} vs {right}")
    # The final audio buffer is written outside Device::dump.
    names = {p.name for p in before.glob("*.f32")}
    if "audio.f32" not in names or names != {p.name for p in after.glob("*.f32")}:
        raise ValueError("different capture sets or missing audio.f32")
    for name in sorted(names):
        with (before / name).open("rb") as left, (after / name).open("rb") as right:
            if hashlib.file_digest(left, "sha256").digest() != hashlib.file_digest(right, "sha256").digest():
                raise ValueError(f"{name}: file contents differ")
    print(f"{len(names)} FP32 capture files match")
    digest = None
    for directory in (before, after):
        for name in ("audio.wav", "replay.wav"):
            path = directory / name
            stats = audio.stats(audio.read(path), path)
            print(f"{path}: {stats['samples']} samples, RMS {stats['rms']:.6f}, "
                  f"peak {stats['peak']:.6f}, rails {stats['pcm_rail_count']}")
            if stats["samples"] != seconds * audio.RATE or not stats["rms"] or stats["pcm_rail_count"]:
                raise ValueError(f"{path}: wrong length, silent or clipped")
            if digest is not None and digest != stats["sha256"]:
                raise ValueError(f"{path}: WAV differs from {before / 'audio.wav'}")
            digest = stats["sha256"]
    print(f"PASS: ordered traces and four 48 kHz WAVs match, WAV SHA256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--seconds", type=int, choices=(10, 60), required=True)
    args = parser.parse_args()
    try:
        check(args.before, args.after, args.seconds)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"FAIL: {error}\n")
