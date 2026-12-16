"""Development-only test against an already running native server.

Run with the reference distribution's build_venv/python.exe -B.
Leaves server configuration and process lifetime unchanged.
"""
import argparse
import base64
import io
import json
import math
import statistics
import time
import wave

import numpy as np
import requests
from websockets.sync.client import connect

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--url", default="http://127.0.0.1:9880")
parser.add_argument("--timeout", type=int, default=120)
parser.add_argument("--repeat", type=int, default=3)
parser.add_argument("--warmup", type=int, default=1)
args = parser.parse_args()
if args.warmup < 0 or args.repeat < 1:
    parser.error("expected nonnegative warmup and positive repeat")
base = args.url.rstrip("/")
http = requests.Session()
http.trust_env = False
phrase = "こんにちは。"
speech = "/v1/audio/speech"


def check_pcm(data):
    pcm = np.frombuffer(data, dtype="<i2")
    assert pcm.size and np.any(pcm), "Empty or silent audio"
    return pcm.size


def check_wav(data, rate=48000):
    with wave.open(io.BytesIO(data), "rb") as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (rate, 1, 2)
        return check_pcm(f.readframes(f.getnframes()))


def call(route, expected=200, **kwargs):
    response = http.request("POST" if kwargs else "GET", base + route, timeout=args.timeout, **kwargs)
    if response.status_code != expected:
        raise AssertionError((route, response.status_code, response.content[:512]))
    return response


def websocket_case(case):
    uri = base.replace("http:", "ws:").replace("https:", "wss:") + "/api-ws/v1/realtime"
    with connect(uri, proxy=None, open_timeout=args.timeout) as ws:
        def send(kind, **fields):
            ws.send(json.dumps(dict(type=kind, **fields)))

        def receive(kind):
            event = json.loads(ws.recv(timeout=args.timeout))
            assert event["type"] == kind, (kind, event["type"], event.get("error"))
            return event

        receive("session.created")
        send("session.update", session=dict(continuous=True, response_format="pcm",
                                          sample_rate=24000, voice="default", seed=42))
        receive("session.updated")
        text = {"idle": "今日はとても楽しかったね", "oversize": "あ" * 4097}.get(case, phrase)
        send("input_text_buffer.append", text=text)
        if case == "oversize":
            receive("error")
            return
        if case == "cancel":
            send("response.cancel")
        else:
            delta = receive("response.audio.delta")
            check_pcm(base64.b64decode(delta["delta"], validate=True))
            send("session.finish")
        status = "cancelled" if case == "cancel" else "completed"
        assert receive("response.done")["response"]["status"] == status
        receive("session.finished")


def run():
    start = call("/healthz").json()
    print("backend", start["backend"], "dtype", start["dtype"])
    assert call("/devices").json()
    assert call("/v1/voices").json()["data"]
    call("/v1/audio/missing", expected=404)
    call(speech, expected=400, json=dict(text=phrase, model="invalid"))
    call("/", expected=400, json=dict(text=""))

    times = []
    for i in range(args.repeat + args.warmup):
        t = time.perf_counter()
        r = call("/v1/irodori/synthesize", json=dict(
            text=phrase, seconds=2, seed=42, num_steps=40, trim_tail=False))
        elapsed = 1000 * (time.perf_counter() - t)
        assert check_wav(r.content) == 96000
        assert json.loads(r.headers["X-TTS-Stats"])["steps"] == 40
        if i >= args.warmup:
            times.append(elapsed)
        if i == 0:
            print(f"first HTTP request {elapsed:.2f} ms")
    if times:
        print(f"warm HTTP median of {len(times)} = {statistics.median(times):.2f} ms")
        ordered = sorted(times)
        print(json.dumps(dict(endpoint="/v1/irodori/synthesize", units="ms",
                              warmup=args.warmup, requests=len(times), seconds=2,
                              p50=statistics.median(times), mean=statistics.mean(times),
                              p95=ordered[math.ceil(.95 * len(times)) - 1],
                              p99=ordered[math.ceil(.99 * len(times)) - 1],
                              minimum=min(times), maximum=max(times), std=statistics.pstdev(times))))

    legacy = call(speech, json=dict(text=phrase, seed=42)).json()
    pcm_wav = call("/v1/audio/" + legacy["output"]["audio"]["id"])
    check_wav(pcm_wav.content, 24000)
    r = call(speech, json=dict(text=2 * phrase, stream=True), stream=True)
    lines = list(r.iter_lines(chunk_size=None))
    assert len(lines) == 2 and int(r.headers["X-Sample-Rate"]) == 24000
    for line in lines:
        check_pcm(base64.b64decode(json.loads(line)["output"]["audio"]["data"], validate=True))
    r = call(speech, json=dict(input=2 * phrase, stream=True))
    assert r.content.startswith(b"RIFF\xff\xff\xff\xff")
    assert int(r.headers["X-TTS-Segments"]) == 2
    check_pcm(r.content[44:])
    r = call("/", json=dict(text=2 * phrase, stream_mode="normal", stream_format="framed"))
    buf = r.content
    for _ in range(2):
        size = int.from_bytes(buf[:4], "big")
        check_wav(buf[4:4 + size])
        buf = buf[4 + size:]
    assert not buf
    for case in ("finish", "idle", "cancel", "cancel", "cancel", "oversize"):
        websocket_case(case)
        print("WebSocket", case, "passed")
    end = call("/healthz").json()
    assert end["jobs_finished"] > start["jobs_finished"]
    print("PASS", end["jobs_finished"] - start["jobs_finished"], "jobs completed")


if __name__ == "__main__":
    run()
