"""The ASR host: a visitor's spoken words, for the realistic world and the research record.

``world/asr_host.py`` is the OpenAI-compatible ``/audio/transcriptions`` endpoint the
Godot world posts a visitor's microphone speech to (``--asr URL``). Here: its contract
(multipart in, JSON out; a 48 kHz stereo WAV resampled to 16 kHz mono), its refusal of
clients off the home network, that it writes nothing to disk and logs no words, that its
model is read from the cache only (sockets refused), that the GPU PC's one fetch brings
every file the model needs, the system check of it, and, with Godot, the whole way: a
visitor speaks, the world asks a stand-in host for the words, and the being hears them in
the visitor's name. The world refuses an ASR address off the home network.
"""

from __future__ import annotations

import fnmatch
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from world import asr_host
from world.api import Action

ROOT = Path(__file__).resolve().parents[1]
ABSENT = "hbp-tests/not-a-cached-model"
FIXED = "the kettle is on the stove"


# ------------------------------------------------------------------ helpers --
def wav_bytes(samples: np.ndarray, rate: int, width: int = 2) -> bytes:
    """A WAV of ``samples`` ([n] or [n, channels], floats in [-1, 1]) as 8/16/32-bit PCM."""
    samples = np.asarray(samples, np.float64)
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    if width == 1:
        data = np.round(np.clip(samples, -1, 1) * 127 + 128).astype(np.uint8)
    else:
        data = np.round(np.clip(samples, -1, 1) * (2 ** (8 * width - 1) - 1)).astype(f"<i{width}")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as sound:
        sound.setnchannels(channels)
        sound.setsampwidth(width)
        sound.setframerate(rate)
        sound.writeframes(data.tobytes())
    return buffer.getvalue()


def float_wav(samples: np.ndarray, rate: int) -> bytes:
    """A 32-bit float WAV (format 3), mono."""
    data = np.asarray(samples, "<f4").tobytes()
    fmt = (b"fmt " + (16).to_bytes(4, "little") + (3).to_bytes(2, "little") + (1).to_bytes(2, "little")
           + rate.to_bytes(4, "little") + (rate * 4).to_bytes(4, "little") + (4).to_bytes(2, "little")
           + (32).to_bytes(2, "little"))
    body = b"WAVE" + fmt + b"data" + len(data).to_bytes(4, "little") + data
    return b"RIFF" + len(body).to_bytes(4, "little") + body


def godot_body(audio: bytes, boundary: str = "----hbp1234567") -> tuple:
    """The upload exactly as the world builds it (``net_server.gd``, ``_transcribe``)."""
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n").encode() + audio
    body += (f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n"
             f"--{boundary}--\r\n").encode()
    return f"multipart/form-data; boundary={boundary}", body


def form(audio: bytes, **fields) -> tuple:
    boundary = "hbp-test-boundary"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n").encode() + audio + b"\r\n"
    for key, value in fields.items():
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n".encode()
    return f"multipart/form-data; boundary={boundary}", body + f"--{boundary}--\r\n".encode()


def post(port: int, content_type: str, body: bytes, path: str = "/v1/audio/transcriptions"):
    """``(status, content type, bytes)`` from the host over a real socket (no proxies)."""
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body, method="POST",
                                     headers={"Content-Type": content_type})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=60) as response:
            return response.status, response.headers.get("Content-Type"), response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("Content-Type"), error.read()


def tone(seconds: float, rate: int, hz: float = 440.0, level: float = 0.3) -> np.ndarray:
    return level * np.sin(2 * np.pi * hz * np.arange(int(seconds * rate)) / rate)


class Fixed:
    """A recognizer that answers fixed text for any audio and remembers what it was given."""

    def __init__(self, text: str = FIXED):
        self.text, self.heard = text, []

    def __call__(self, audio, language=None, prompt=None):
        self.heard.append((np.array(audio), language, prompt))
        return self.text


class Hosting:
    """An ASR host in this process, on a free loopback port."""

    def __init__(self, recognize, **options):
        self.log = []
        self.transcriber = asr_host.Transcriber(recognize, log=self.log.append, **options)
        self.server = asr_host.make_server(self.transcriber, "127.0.0.1", 0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fixed():
    recognizer = Fixed()
    host = Hosting(recognizer)
    host.recognizer = recognizer
    yield host
    host.close()


@pytest.fixture
def no_network(monkeypatch):
    """Sockets refuse, and the hub is online again (as ``tests/test_hub.py``)."""
    import socket

    import huggingface_hub  # noqa: F401 — imported before the network goes
    import transformers  # noqa: F401
    from huggingface_hub import constants

    calls = []

    def refused(*args, **kwargs):
        calls.append(args)
        raise AssertionError("tried to open a network connection")

    monkeypatch.setattr(socket, "socket", refused)
    monkeypatch.setattr(socket, "create_connection", refused)
    monkeypatch.setattr(socket, "getaddrinfo", refused)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    return calls


# ------------------------------------------------------------------ the contract --
def test_the_world_upload_in_json_out(fixed):
    content_type, body = godot_body(wav_bytes(tone(1.0, 16000), 16000))
    status, kind, data = post(fixed.port, content_type, body)
    assert status == 200 and kind.startswith("application/json")
    assert json.loads(data) == {"text": FIXED}
    audio, language, prompt = fixed.recognizer.heard[-1]
    assert audio.dtype == np.float32 and audio.shape == (16000,)
    assert np.abs(audio).max() == pytest.approx(0.3, abs=0.01)
    assert language is None and prompt is None
    # The optional fields of the OpenAI contract, and the path without /v1.
    content_type, body = form(wav_bytes(tone(1.0, 16000), 16000), model="whisper-1", language="no",
                              prompt="Nova, Mara, Teo", response_format="text")
    status, kind, data = post(fixed.port, content_type, body, path="/audio/transcriptions")
    assert status == 200 and kind.startswith("text/plain") and data.decode() == FIXED
    assert fixed.recognizer.heard[-1][1:] == ("no", "Nova, Mara, Teo")


def test_a_48_khz_stereo_wav_is_heard_at_16_khz_mono(fixed):
    rate, seconds = 48000, 2.0
    left = tone(seconds, rate, 440.0, 0.4) + tone(seconds, rate, 12000.0, 0.4)   # 12 kHz: above 8
    stereo = np.stack([left, tone(seconds, rate, 440.0, 0.4)], axis=1)
    status, _, data = post(fixed.port, *form(wav_bytes(stereo, rate)))
    assert status == 200 and json.loads(data)["text"] == FIXED
    audio = fixed.recognizer.heard[-1][0]
    assert audio.shape == (int(seconds * 16000),)
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(audio.size)))
    hz = np.fft.rfftfreq(audio.size, 1 / 16000)
    assert abs(hz[spectrum.argmax()] - 440.0) < 2.0
    # The 12 kHz tone would alias to 4 kHz: the resampler's low-pass keeps it out.
    aliased = spectrum[(hz > 3900) & (hz < 4100)].max()
    assert 20 * np.log10(aliased / spectrum.max()) < -40


@pytest.mark.parametrize("make", ["pcm8", "pcm16", "pcm32", "float32"])
def test_wav_formats_read_alike(make):
    signal = tone(0.5, 22050, 300.0, 0.5)
    data = {"pcm8": lambda: wav_bytes(signal, 22050, 1), "pcm16": lambda: wav_bytes(signal, 22050, 2),
            "pcm32": lambda: wav_bytes(signal, 22050, 4), "float32": lambda: float_wav(signal, 22050)}[make]()
    audio, rate = asr_host.read_wav(data)
    assert rate == 22050 and audio.shape == signal.shape
    assert np.abs(audio - signal).max() < (0.01 if make == "pcm8" else 1e-4)


def test_24_bit_pcm_is_read_with_its_sign():
    values = np.array([0, 1 << 22, -(1 << 22), (1 << 23) - 1, -(1 << 23)], np.int64)
    raw = b"".join(int(v).to_bytes(3, "little", signed=True) for v in values)
    fmt = (b"fmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + (1).to_bytes(2, "little")
           + (16000).to_bytes(4, "little") + (48000).to_bytes(4, "little") + (3).to_bytes(2, "little")
           + (24).to_bytes(2, "little"))
    body = b"WAVE" + fmt + b"data" + len(raw).to_bytes(4, "little") + raw + b"\0"
    audio, _ = asr_host.read_wav(b"RIFF" + len(body).to_bytes(4, "little") + body)
    assert audio.tolist() == pytest.approx([0.0, 0.5, -0.5, 1 - 2 ** -23, -1.0])


def test_silence_is_no_words_and_the_model_is_not_asked(fixed):
    status, _, data = post(fixed.port, *form(wav_bytes(np.zeros(16000), 16000)))
    assert status == 200 and json.loads(data) == {"text": ""}
    assert fixed.recognizer.heard == [] and "silence" in fixed.log[-1]


def test_uploads_it_cannot_hear_are_refused_with_a_reason(fixed):
    audio = wav_bytes(tone(0.5, 16000), 16000)
    cases = [
        (("text/plain", b"hello"), 400),
        (("multipart/form-data; boundary=x", b"--x\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
                                              b"whisper-1\r\n--x--\r\n"), 400),             # no file
        (form(b"ID3\x04not a wav at all"), 415),
        (form(audio, response_format="srt"), 400),
        (form(wav_bytes(np.zeros(int(16000 * (asr_host.MAX_SECONDS + 1))), 16000)), 413),
    ]
    for (content_type, body), status in cases:
        got, kind, data = post(fixed.port, content_type, body)
        assert got == status, (status, data)
        assert json.loads(data)["error"]["message"]
    assert post(fixed.port, *form(audio), path="/v1/chat/completions")[0] == 404
    reply = fixed.transcriber.handle("127.0.0.1", "GET", "/v1/audio/transcriptions", "", b"")
    assert reply.status == 405
    assert fixed.recognizer.heard == []


def test_a_model_that_fails_is_a_500_and_the_host_keeps_serving():
    calls = []

    def failing(audio, language=None, prompt=None):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return FIXED

    host = Hosting(failing)
    try:
        audio = wav_bytes(tone(0.5, 16000), 16000)
        status, _, data = post(host.port, *form(audio, prompt="private words"))
        assert status == 500 and "RuntimeError" in json.loads(data)["error"]["message"]
        assert host.log == ["127.0.0.1: the model failed (RuntimeError)"]
        assert post(host.port, *form(audio))[0] == 200
    finally:
        host.close()


def test_the_stand_in_whisper_hears_without_a_download(no_network):
    recognizer = asr_host.WhisperRecognizer.stand_in(seed=0)
    transcriber = asr_host.Transcriber(recognizer, log=lambda line: None)
    rng = np.random.default_rng(1)
    reply = transcriber.handle("192.168.1.20", "POST", "/v1/audio/transcriptions",
                               *godot_body(wav_bytes(rng.normal(0, 0.1, 24000), 8000)))
    assert reply.status == 200 and isinstance(json.loads(reply.body)["text"], str)
    assert not no_network


def multilingual_stand_in():
    """A stand-in shaped like the real model: a byte-level Whisper tokenizer built in
    memory with Whisper's special tokens, and a generation config with languages, tasks
    and timestamps, so ``language``, ``prompt`` and long-form speech take the real model's
    path through ``generate`` and the tokenizer (random weights: the words are noise)."""
    import torch
    from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration, \
        WhisperTokenizer
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    specials = ["<|startoftranscript|>", "<|en|>", "<|no|>", "<|translate|>", "<|transcribe|>",
                "<|startoflm|>", "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>"]
    tokenizer = WhisperTokenizer(vocab={s: i for i, s in enumerate(bytes_to_unicode().values())}, merges=[])
    tokenizer.add_special_tokens({"additional_special_tokens": specials})
    ids = {t: tokenizer.convert_tokens_to_ids(t) for t in ["<|endoftext|>"] + specials}
    end = ids["<|endoftext|>"]
    config = WhisperConfig(**dict(asr_host.STAND_IN, vocab_size=len(tokenizer), bos_token_id=end,
                                  eos_token_id=end, pad_token_id=end,
                                  decoder_start_token_id=ids["<|startoftranscript|>"]))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = WhisperForConditionalGeneration(config)
    generation = model.generation_config
    generation.lang_to_id = {"<|en|>": ids["<|en|>"], "<|no|>": ids["<|no|>"]}
    generation.task_to_id = {"transcribe": ids["<|transcribe|>"], "translate": ids["<|translate|>"]}
    generation.no_timestamps_token_id = ids["<|notimestamps|>"]
    generation.prev_sot_token_id = ids["<|startofprev|>"]
    generation.is_multilingual, generation.max_length = True, 40
    extractor = WhisperFeatureExtractor(feature_size=config.num_mel_bins)
    return asr_host.WhisperRecognizer(model, extractor, tokenizer), tokenizer, ids


def test_language_prompt_and_long_speech_take_the_real_models_path(no_network):
    recognizer, tokenizer, ids = multilingual_stand_in()
    assert recognizer.multilingual and recognizer.long_form
    transcriber = asr_host.Transcriber(recognizer, log=lambda line: None)
    noise = np.random.default_rng(3).normal(0, 0.1, 16000 * 45)
    for audio, fields in ((noise[:48000], {"language": "en", "prompt": "Nova, Mara"}),
                          (noise[:48000], {"language": "no"}), (noise, {})):    # 45 s: long-form
        reply = transcriber.handle("127.0.0.1", "POST", "/v1/audio/transcriptions",
                                   *form(wav_bytes(audio, 16000), **fields))
        assert reply.status == 200, reply.body
    reply = transcriber.handle("127.0.0.1", "POST", "/v1/audio/transcriptions",
                               *form(wav_bytes(noise[:16000], 16000), language="xx"))
    assert reply.status == 400 and "Unsupported language" in json.loads(reply.body)["error"]["message"]
    assert not no_network
    # What comes back is the words alone: not the prompt, not the special tokens.
    words = tokenizer(" hi there", add_special_tokens=False)["input_ids"]
    said = ([ids["<|startofprev|>"]] + tokenizer(" Nova", add_special_tokens=False)["input_ids"]
            + [ids[t] for t in ("<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>")]
            + words + [ids["<|endoftext|>"]])
    import torch

    recognizer.model.generate = lambda *args, **kwargs: torch.tensor([said])
    assert recognizer(noise[:16000].astype(np.float32), "en", "Nova") == "hi there"


# ------------------------------------------------------------------ isolated --
@pytest.mark.parametrize("client, home", [
    ("127.0.0.1", True), ("::1", True), ("192.168.1.20", True), ("10.0.0.7", True),
    ("172.20.0.3", True), ("169.254.3.4", True), ("100.101.102.103", True),
    ("::ffff:192.168.1.5", True), ("fd12::5", True),
    ("8.8.8.8", False), ("93.184.215.14", False), ("::ffff:8.8.8.8", False),
    ("2606:4700:4700::1111", False),
    ("0.0.0.0", False), ("", False),
])
def test_only_the_home_network_is_answered(client, home):
    recognizer = Fixed()
    log = []
    transcriber = asr_host.Transcriber(recognizer, log=log.append)
    reply = transcriber.handle(client, "POST", "/v1/audio/transcriptions",
                               *godot_body(wav_bytes(tone(0.5, 16000), 16000)))
    if home:
        assert reply.status == 200 and json.loads(reply.body) == {"text": FIXED}
    else:
        assert reply.status == 403 and "home network" in json.loads(reply.body)["error"]["message"]
        assert recognizer.heard == [] and log == [f"refused {client}: not on the home network"]


def test_a_client_off_the_home_network_is_refused_over_the_socket(fixed, monkeypatch):
    """As the socket sees it: the refusal comes before a byte of the upload is read."""
    monkeypatch.setattr(fixed.transcriber, "home", lambda client: False)
    status, _, data = post(fixed.port, *godot_body(wav_bytes(tone(0.5, 16000), 16000)))
    assert status == 403 and "home network" in json.loads(data)["error"]["message"]
    assert fixed.recognizer.heard == [] and fixed.log == ["refused 127.0.0.1: not on the home network"]


def test_no_words_are_logged(fixed):
    post(fixed.port, *form(wav_bytes(tone(1.0, 16000), 16000), prompt="secret visitor words"))
    assert fixed.log and all(FIXED not in line and "secret" not in line for line in fixed.log)
    assert re.fullmatch(r"127\.0\.0\.1: 1\.00 s of speech at 16000 Hz, answered in \d+\.\d\d s", fixed.log[-1])


def _files(folder: Path):
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if not p.is_dir())


def test_nothing_is_written_to_disk(tmp_path):
    """The host as it runs (``python -m world.asr_host --stand-in``), with its home, its
    working folder and its temporary folder empty: after it has heard several uploads no
    file has appeared anywhere in them, and its output holds no words."""
    home, cwd, temp = tmp_path / "home", tmp_path / "cwd", tmp_path / "tmp"
    for folder in (home, cwd, temp):
        folder.mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith(("HF_", "XDG_"))}
    env.update(HOME=str(home), TMPDIR=str(temp), PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.Popen([sys.executable, "-m", "world.asr_host", "--stand-in", "--device", "cpu",
                                "--host", "127.0.0.1", "--port", "0"], cwd=cwd, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    output = []
    try:
        port = None
        deadline = time.monotonic() + 120
        while port is None and time.monotonic() < deadline:
            line = process.stdout.readline()
            if not line:
                break
            output.append(line)
            found = re.search(r"http://127\.0\.0\.1:(\d+)/v1/audio/transcriptions", line)
            port = int(found.group(1)) if found else None
        assert port, "".join(output)
        rng = np.random.default_rng(2)
        answers = []
        for rate in (16000, 48000, 44100):
            status, _, data = post(port, *godot_body(wav_bytes(rng.normal(0, 0.1, rate * 2), rate)))
            assert status == 200, data
            answers.append(json.loads(data)["text"])
    finally:
        process.terminate()
        try:
            rest = process.communicate(timeout=30)[0]
        except subprocess.TimeoutExpired:
            process.kill()
            rest = process.communicate()[0]
    output.append(rest or "")
    log = "".join(output)
    assert _files(tmp_path) == [], log
    assert any(answers), "the stand-in said nothing: the check below would hold vacuously"
    assert len(re.findall(r"s of speech at \d+ Hz, answered in", log)) == 3, log
    for answer in answers:
        assert not answer or answer not in log


# ------------------------------------------------------------------ the cache --
def test_the_model_is_read_from_the_cache_only(no_network):
    from brain import hub

    with pytest.raises(hub.NotFetched, match="scripts/fetch_models.py"):
        asr_host.WhisperRecognizer.load(ABSENT, "cpu")
    assert not no_network, "a load reached for the network"
    assert asr_host.main(["--model", ABSENT, "--device", "cpu"]) == 2      # says why, serves nothing
    assert not no_network


def test_the_model_and_its_processor_both_come_through_the_cache(monkeypatch):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from brain import hub

    stand = asr_host.WhisperRecognizer.stand_in()
    loads = []

    def cached(load, name, *args, **kwargs):
        loads.append((load, name))
        if load == WhisperProcessor.from_pretrained:
            return SimpleNamespace(feature_extractor=stand.extractor, tokenizer=stand.tokenizer)
        return stand.model

    monkeypatch.setattr(hub, "cached", cached)
    recognizer = asr_host.WhisperRecognizer.load(asr_host.MODEL, "cpu")
    assert loads == [(WhisperProcessor.from_pretrained, asr_host.MODEL),
                     (WhisperForConditionalGeneration.from_pretrained, asr_host.MODEL)]
    assert str(recognizer.dtype) == "torch.float32" and recognizer.name == asr_host.MODEL


def test_the_gpu_pc_fetches_every_file_the_speech_model_needs():
    """``fetch_models.py --role gpu-pc`` takes Whisper large-v3-turbo whole, and the hub's
    patterns hold every file of it the processor (feature extractor and tokenizer) and
    generation read."""
    from brain import hub
    from test_hub import _fetch_models

    plan = {name: (what, why) for name, what, why in _fetch_models().plan("gpu-pc")}
    assert plan[asr_host.MODEL][0] == "whole" and "ASR host" in plan[asr_host.MODEL][1]
    needed = ["config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
              "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "normalizer.json",
              "added_tokens.json", "special_tokens_map.json"]
    missing = [name for name in needed if not any(fnmatch.fnmatch(name, p) for p in hub.PATTERNS)]
    assert missing == []


# ------------------------------------------------------------------ the system check --
def test_the_system_check_asks_the_host(fixed):
    import system_check

    checklist = system_check.Checklist()
    system_check.check_asr(checklist, fixed.url)
    check = checklist.checks[-1]
    assert check.name == "asr host" and check.state == system_check.OK, check
    assert len(fixed.recognizer.heard) == 1 and fixed.recognizer.heard[0][0].shape == (16000,)
    system_check.check_asr(checklist, "http://127.0.0.1:9/v1", timeout=5)          # nothing there
    assert checklist.checks[-1].state == system_check.FAIL and "world.asr_host" in checklist.checks[-1].fix
    system_check.check_asr(checklist, "http://8.8.8.8:8300/v1")                    # not home
    assert checklist.checks[-1].state == system_check.FAIL and "home network" in checklist.checks[-1].fix


def test_the_system_check_reads_the_worlds_asr_state(monkeypatch):
    import system_check
    from world.realistic_client import RealisticWorld, WorldError

    expected = {"on": system_check.OK, "off": system_check.WARN, "refused": system_check.FAIL}
    for state, verdict in expected.items():
        monkeypatch.setattr(RealisticWorld, "hello",
                            lambda self, state=state: {"world": "realistic", "asr": state})
        checklist = system_check.Checklist()
        system_check.check_asr(checklist, None, "ws://127.0.0.1:1/ws")
        assert [(c.name, c.state) for c in checklist.checks] == [("world asr", verdict)]

    def no_admin(self):
        raise WorldError("unknown message")

    monkeypatch.setattr(RealisticWorld, "hello", no_admin)                      # the reference world
    checklist = system_check.Checklist()
    system_check.check_asr(checklist, None, "ws://127.0.0.1:1/ws")
    assert checklist.checks[-1].state == system_check.SKIP


def test_the_units_start_the_host():
    unit = (ROOT / "deploy" / "systemd" / "hbp-asr.service").read_text()
    assert "-m world.asr_host --port 8300 --device cuda" in unit
    world = (ROOT / "deploy" / "systemd" / "hbp-world.service").read_text()
    assert "$$WORLD_ARGS" in world and "EnvironmentFile=-%h/.config/hbp/world.env" in world
    parser_help = subprocess.run([sys.executable, "-m", "world.asr_host", "--help"], cwd=ROOT,
                                 capture_output=True, text=True, timeout=120).stdout
    assert "--port" in parser_help and "--device" in parser_help


# ------------------------------------------------------------------ the whole way, in Godot --
from test_realistic_world import GodotWorld, needs_godot  # noqa: E402


def _drain(socket) -> list:
    messages = []
    while True:
        try:
            raw = socket.recv(timeout=0)
        except TimeoutError:
            return messages
        if isinstance(raw, str):
            messages.append(json.loads(raw))


@needs_godot
def test_godot_a_visitors_voice_becomes_words_the_being_hears(fixed):
    """The realistic world started with ``--asr`` at a stand-in host: a visitor sends
    microphone PCM as the visit client does; the world posts it to the host, which answers
    fixed text; the being then hears ``Heard(speaker=<visitor>, text=<that text>)``."""
    from websockets.sync.client import connect

    world = GodotWorld(extra=["--asr", fixed.url])
    try:
        assert "Visitors' speech becomes words through " + fixed.url in world.output()
        being = world.client(timeout=60)
        assert being.hello()["asr"] == "on"
        being.join("Ada")
        being.place("Ada", 8.5, 6.8, 0.0)
        with connect(world.url, max_size=None, max_queue=None) as visitor:
            visitor.send(json.dumps({"type": "join", "name": "Researcher", "kind": "visitor", "token": world.token}))
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                message = json.loads(visitor.recv(timeout=60))
                if message.get("type") == "joined":
                    break
            visitor.send(json.dumps({"type": "pose", "x": 9.5, "y": 6.8, "heading": 3.14159, "pitch": 0.0}))
            being.act("Ada", Action())
            pcm = (tone(1.5, 16000, 220.0, 0.3) * 32767).astype("<i2").tobytes()
            for start in range(0, len(pcm), 3200):                  # as visit.gd streams it
                visitor.send(json.dumps({"type": "audio", "rate": 16000}))
                visitor.send(pcm[start:start + 3200])
            visitor.send(json.dumps({"type": "audio_end"}))
            heard = []
            for _ in range(150):
                obs = being.act("Ada", Action())
                heard += [h for h in obs.heard if not h.own]
                _drain(visitor)
                if any(h.text == FIXED for h in heard):
                    break
                time.sleep(0.05)
        assert [(h.speaker, h.text) for h in heard if h.text == FIXED] == [("Researcher", FIXED)], \
            [(h.speaker, h.text) for h in heard]
        audio = fixed.recognizer.heard[-1][0]
        assert audio.shape == (24000,)                               # 1.5 s at 16 kHz, whole
        assert np.abs(audio).max() == pytest.approx(0.3, abs=0.01)
        assert len(fixed.recognizer.heard) == 1
        log = world.output()
        assert "SCRIPT ERROR" not in log and FIXED not in fixed.log[-1]
        being.close()
    finally:
        world.close()


@needs_godot
def test_godot_refuses_an_asr_host_off_the_home_network():
    world = GodotWorld(extra=["--asr", "http://8.8.8.8:8300/v1"])
    try:
        out = world.output()
        assert "No ASR: http://8.8.8.8:8300/v1 is not on the home network" in out, out[-2000:]
        client = world.client(timeout=60)
        assert client.hello()["asr"] == "refused"
        client.close()
        assert "SCRIPT ERROR" not in world.output()
    finally:
        world.close()
