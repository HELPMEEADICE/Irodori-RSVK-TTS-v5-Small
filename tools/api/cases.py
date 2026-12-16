"""Exercise the common Python/Rust HTTP dialect without changing server state.

--source is an existing 48 kHz mono speech WAV. --out must be accessible from
both servers for reference-audio requests. Omit --url for offline CPU fixture
preparation. Repeat --url to run the exact request matrix against both servers.
Language cases exercise Unicode transport and synthesis, not pronunciation.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly


def prepare(source, out):
    audio, rate = sf.read(source, dtype="float32")
    if rate != 48000 or audio.ndim != 1 or not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("Expected 48 kHz mono speech WAV")
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for ext, sub in [("wav", "PCM_16"), ("flac", "PCM_16"), ("mp3", None), ("ogg", "VORBIS")]:
        path = out / f"音声 例.{ext}"
        sf.write(path, audio, rate, subtype=sub)
        files.append(path)
    # Nonintegral rate conversion, channel downmix and an incomplete final frame.
    stereo = np.stack((audio, 0.5 * audio), axis=1)
    path = out / "stereo 44k.wav"
    sf.write(path, resample_poly(stereo, 147, 160, axis=0)[:-37], 44100, subtype="PCM_24")
    files.append(path)
    path = out / "mono 16k.wav"
    sf.write(path, resample_poly(audio, 1, 3), 16000, subtype="FLOAT")
    files.append(path)
    return files


def matrix(files):
    common = dict(seed=42, num_steps=40, seconds=2.0, trim_tail=False)
    for name, text in [
        ("ja", "「こんにちは、世界！」"),
        ("en", "Hello, world!"),
        ("zh", "你好，世界！"),
        ("ko", "안녕하세요."),
        ("mixed", "東京から Hello, 世界！"),
        ("tags", "<soft>こんにちは</soft>。[小声]"),
    ]:
        yield name, "/v1/irodori/synthesize", dict(common, text=text)
    for n, path in enumerate(files):
        yield f"ref-{n}", "/", dict(common, text="こんにちは。", refer_wav_path=str(path))
    yield "multi-ref", "/v1/irodori/synthesize", dict(
        common, text="こんにちは。", reference_audio=[str(files[0]), str(files[1])])
    yield "caption", "/v1/irodori/synthesize", dict(
        common, text="こんばんは。", voice_caption="若い女性", style_caption="落ち着いた話し方")
    yield "speed", "/v1/audio/speech", dict(
        common, input="おはようございます。", speed=1.15, response_format="wav")


def check(url, cases, output):
    output.mkdir(parents=True, exist_ok=True)
    records = []
    with requests.Session() as session:
        session.trust_env = False
        for name, route, body in cases:
            t = time.perf_counter()
            response = session.post(url.rstrip("/") + route, json=body, timeout=180)
            elapsed = time.perf_counter() - t
            if response.status_code != 200:
                raise AssertionError((name, response.status_code, response.text[:300]))
            audio, rate = sf.read(io.BytesIO(response.content), dtype="float32")
            assert rate == 48000 and audio.ndim == 1 and np.isfinite(audio).all()
            assert np.max(np.abs(audio)) > 0.001, f"{name}: empty waveform"
            # FFmpeg atempo and native WSOLA differ in tail handling.
            target = round(48000 * body["seconds"] / body.get("speed", 1))
            assert abs(len(audio) - target) <= (4096 if "speed" in body else 0), name
            stats = json.loads(response.headers["X-TTS-Stats"])
            assert stats["steps"] == 40 and stats["sample_rate"] == 48000
            (output / (name + ".wav")).write_bytes(response.content)
            records.append(dict(name=name, rate=rate, samples=len(audio), seconds=elapsed,
                                sha256=hashlib.sha256(response.content).hexdigest(), stats=stats))
            print(name, len(audio), f"{elapsed:.3f}s", flush=True)
    (output / "results.json").write_text(json.dumps(records, indent=2), "utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("golden/fp32/audio.wav"))
    p.add_argument("--out", type=Path, default=Path("golden/api"))
    p.add_argument("--url", action="append", default=[])
    args = p.parse_args()
    out = args.out.resolve()
    files = prepare(args.source, out / "reference")
    cases = list(matrix(files))
    (out / "requests.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), "utf8")
    print(f"Prepared {len(cases)} cases, {len(files)} audio fixtures")
    for i, url in enumerate(args.url):
        check(url, cases, out / str(i))


if __name__ == "__main__":
    main()
