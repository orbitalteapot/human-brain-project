"""Security: the ASR host's bounds, against any client on the home network.

The host takes an upload from anyone on the home network, and any visitor of the world
chooses the rate its voice is sent at (``net_server.gd`` passes it on). A rate that does
not reduce to a small ratio with 16 kHz (96001 Hz) once asked the resampler for a kernel
of billions of values: one upload could take the GPU PC's memory. Here: such rates are
refused quickly, a WAV's length is checked before its samples are decoded, the number of
uploads read at once is bounded, and a browser's request (a page from the internet making
a browser on the home network post, or DNS rebinding) is refused.
"""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
import urllib.request
import wave

import numpy as np
import pytest

from world import asr_host


def wav(samples: np.ndarray, rate: int, width: int = 2, channels: int = 1) -> bytes:
    data = np.round(np.clip(samples, -1, 1) * (2 ** (8 * width - 1) - 1)).astype(f"<i{width}") if width > 1 \
        else np.round(np.clip(samples, -1, 1) * 127 + 128).astype(np.uint8)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as sound:
        sound.setnchannels(channels)
        sound.setsampwidth(width)
        sound.setframerate(rate)
        sound.writeframes(np.repeat(data, channels).tobytes())
    return buffer.getvalue()


def form(audio: bytes) -> tuple:
    boundary = "hbp-sec"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n").encode() + audio + f"\r\n--{boundary}--\r\n".encode()
    return f"multipart/form-data; boundary={boundary}", body


class Heard:
    def __init__(self):
        self.calls = 0

    def __call__(self, audio, language=None, prompt=None):
        self.calls += 1
        return "words"


@pytest.mark.parametrize("rate", [96_001, 44_057, 192_001, 2_000_000_000, 999])
def test_rates_that_would_explode_the_resampler_are_refused_quickly(rate):
    heard = Heard()
    transcriber = asr_host.Transcriber(heard, log=lambda line: None)
    began = time.monotonic()
    reply = transcriber.handle("192.168.1.20", "POST", "/v1/audio/transcriptions",
                               *form(wav(0.3 * np.ones(2000), rate)))
    assert reply.status in (400, 415), reply.body
    assert time.monotonic() - began < 2.0 and heard.calls == 0


@pytest.mark.parametrize("rate", [8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 192000])
def test_common_rates_still_resample(rate):
    out = asr_host.resample(np.zeros(rate // 10, np.float32), rate)
    assert abs(out.size - 1600) <= 1


def test_too_many_channels_are_refused():
    with pytest.raises(asr_host.BadRequest):
        asr_host.read_wav(wav(np.zeros(100), 16000, channels=asr_host.MAX_CHANNELS + 1))


def test_length_is_checked_before_the_samples_are_decoded(monkeypatch):
    """A 25 MB upload of 8-bit sound at 1 kHz is hours long: refused without decoding
    (which made 300 MB of floats of it)."""
    long = wav(np.zeros(1000 * 200), 1000, width=1)                     # 200 s at 1 kHz
    decoded = []
    real = np.frombuffer
    monkeypatch.setattr(asr_host.np, "frombuffer", lambda *a, **k: decoded.append(1) or real(*a, **k))
    with pytest.raises(asr_host.BadRequest) as refused:
        asr_host.read_wav(long, max_seconds=asr_host.MAX_SECONDS)
    assert refused.value.status == 413 and decoded == []


@pytest.mark.parametrize("headers, status", [
    ({"Origin": "http://evil.example.com", "Host": "192.168.1.40:8300"}, 403),
    ({"Origin": "null", "Host": "192.168.1.40:8300"}, 403),
    ({"Host": "rebind.attacker.net:8300"}, 403),
    ({"Host": "192.168.1.40:8300"}, 200),
    ({"Host": "gpu-pc:8300"}, 200),
    ({}, 200),
])
def test_a_browsers_request_is_refused(headers, status, monkeypatch):
    monkeypatch.delenv("HBP_HOME_NAMES", raising=False)
    heard = Heard()
    transcriber = asr_host.Transcriber(heard, log=lambda line: None)
    reply = transcriber.handle("192.168.1.20", "POST", "/v1/audio/transcriptions",
                               *form(wav(0.3 * np.sin(np.arange(8000) / 3.0), 16000)), headers=headers)
    assert reply.status == status, reply.body
    assert heard.calls == (1 if status == 200 else 0)


def test_uploads_at_once_are_bounded_over_the_socket():
    transcriber = asr_host.Transcriber(Heard(), log=lambda line: None, uploads=1)
    server = asr_host.make_server(transcriber, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    content_type, body = form(wav(0.3 * np.sin(np.arange(8000) / 3.0), 16000))

    def post(extra=None):
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=body,
                                         method="POST", headers={"Content-Type": content_type, **(extra or {})})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    try:
        assert post()[0] == 200
        assert transcriber.uploads.acquire(blocking=False)                # one upload in progress
        status, answer = post()
        assert status == 503 and "busy" in answer["error"]["message"]
        transcriber.uploads.release()
        assert post()[0] == 200
        status, answer = post({"Origin": "http://evil.example.com"})        # a browser's page
        assert status == 403
    finally:
        server.shutdown()
        server.server_close()
