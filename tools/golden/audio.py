"""Waveform and STFT diagnostics for two aligned mono 48 kHz WAVs.

No resampling, alignment, gain compensation or clipping. --boundary samples
mark known overlap-save cuts. --tile-period 65536 represents 4096 * 16 output
samples; supply actual cut offsets for nested tiles. Abrupt transient flags
are review candidates, not an objective listening score.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 48000


def read(path):
    x, rate = sf.read(path, dtype="float64")
    if rate != RATE or x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError(f"{path}: expected finite mono 48 kHz audio")
    return x


def stats(x, path):
    return dict(samples=len(x), seconds=len(x) / RATE, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                rms=np.sqrt(np.mean(x * x)), peak=np.max(np.abs(x)), dc=np.mean(x),
                pcm_rail_count=int(np.sum((x <= -1) | (x >= 32767 / 32768))),
                max_jump=np.abs(np.diff(x)).max())


def spectrum(x, y, n):
    """Periodic Hann, hop n/4, both spectra referenced to the same FFT scale."""
    hop = n // 4
    window = np.hanning(n + 1)[:-1]

    def stft(a):
        padded = np.pad(a, n // 2)
        frames = np.lib.stride_tricks.sliding_window_view(padded, n)[::hop]
        for i in range(0, len(frames), 128):
            z = np.fft.rfft(frames[i:i+128] * window)
            yield np.abs(z) * (2 / window.sum())

    differences = []
    ref_energy = err_energy = actual_energy = 0.
    for ref, got in zip(stft(x), stft(y), strict=True):
        ref_energy += (ref ** 2).sum()
        actual_energy += (got ** 2).sum()
        err_energy += ((ref - got) ** 2).sum()
        # Common -90 dBFS amplitude floor, including silent frames.
        a = 20 * np.log10(np.maximum(ref, 10 ** -4.5))
        b = 20 * np.log10(np.maximum(got, 10 ** -4.5))
        differences.extend(np.sqrt(np.mean((a - b) ** 2, axis=1)))
    return dict(n_fft=n, hop=hop, frames=len(differences),
                spectral_convergence=np.sqrt(err_energy / ref_energy) if ref_energy else None,
                magnitude_energy_ratio=actual_energy / ref_energy if ref_energy else None,
                log_spectral_distance_db=np.mean(differences),
                p95_log_spectral_distance_db=np.percentile(differences, 95),
                worst_frame_center=int(np.argmax(differences)) * hop)


def transients(x, y, boundaries):
    """Locate isolated jumps absent from the aligned reference derivative.

    Screen residual slope outliers in 5 ms blocks. Normalize using adjacent
    first differences within 5 ms on either side (excluding ±2 samples).
    This can flag voiced onsets when two samplers have drifted apart.
    """
    dx, dy = np.diff(x), np.diff(y)
    residual = dy - dx
    width = RATE // 200

    def detail(i):
        k = i - 1
        neighborhood = np.r_[residual[max(0, k-width):max(0, k-2)], residual[k+3:k+width+1]]
        baseline = np.sqrt(np.mean(neighborhood ** 2)) if neighborhood.size else 0.
        ratio = abs(residual[k]) / max(1 / 32768, baseline)
        return dict(sample=i, seconds=i / RATE, reference_jump=dx[k], actual_jump=dy[k],
                    jump_error=residual[k], local_rms_ratio=ratio,
                    flag=bool(abs(residual[k]) >= 0.005 and ratio >= 10))

    peaks = []
    for k in range(0, len(residual), width):
        i = k + int(np.argmax(np.abs(residual[k:k+width])))
        if abs(residual[i]) >= 0.005:
            event = detail(i + 1)
            if event["flag"]:
                peaks.append(event)
    cuts = [detail(i) for i in boundaries]
    return dict(heuristic="abs(delta residual) >= 0.005 and >= 10x local RMS",
                flagged_blocks=len(peaks),
                largest_candidates=sorted(peaks, key=lambda r: abs(r["jump_error"]), reverse=True)[:12],
                boundaries=cuts, flagged_boundaries=sum(c["flag"] for c in cuts),
                max_jump_error=np.max(np.abs(residual)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--boundary", type=int, action="append", default=[])
    parser.add_argument("--tile-period", type=int)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    x = read(args.reference)
    y = read(args.actual)
    if len(x) != len(y):
        parser.error(f"unaligned lengths {len(x)} vs {len(y)}; no comparison performed")
    if not np.any(x):
        parser.error("reference is silent")
    cuts = set(args.boundary)
    if args.tile_period is not None:
        if args.tile_period < 1:
            parser.error("--tile-period must be positive")
        cuts.update(range(args.tile_period, len(x), args.tile_period))
    if any(i < 1 or i >= len(x) for i in cuts):
        parser.error("out-of-range boundary")
    rmse = np.sqrt(np.mean((x-y) ** 2))
    result = dict(reference=stats(x, args.reference), actual=stats(y, args.actual),
                  max_abs=np.abs(x-y).max(), rmse=rmse,
                  snr_db=20*np.log10(np.sqrt(np.mean(x*x)) / rmse) if rmse else "+inf",
                  cosine=np.dot(x,y) / np.sqrt(np.dot(x,x)*np.dot(y,y)) if np.any(y) else 0.,
                  spectra=[spectrum(x, y, n) for n in (512, 1024, 2048)],
                  transients=transients(x, y, sorted(cuts)))
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.report:
        args.report.write_text(encoded, "utf8")
    print(encoded)


if __name__ == "__main__":
    main()
