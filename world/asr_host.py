"""A visitor's spoken words, for the realistic world: speech in, words out, on the home network.

    python -m world.asr_host --port 8300 --device cuda          # on the GPU PC
    $GODOT --path world/realistic -- --server --asr http://gpu-pc:8300/v1   # the world uses it

When a visitor speaks into the visit client's microphone (``--mic``, hold V), the world
server hears the voice as sound and, given ``--asr URL``, posts it to an OpenAI-compatible
``/audio/transcriptions`` endpoint (``world/realistic/scripts/net_server.gd``,
``_transcribe``). The words that come back are said in the world in the visitor's name, so
the being hears ``Heard(speaker=<visitor>, text=...)`` and the research record holds the
visitor's words beside the being's. This is that endpoint.

``POST /v1/audio/transcriptions`` takes ``multipart/form-data``: ``file`` (a WAV: PCM 8,
16, 24 or 32 bit, or float; any rate, any channels), ``model`` (any name: there is one
model here), and optional ``language`` (``en``, ``no``, ...; without it the model detects
the language) and ``prompt`` (words to expect: names, say). It answers ``{"text": ...}``
(``response_format=text``: the words as plain text). Audio is mixed to mono and resampled
to 16 kHz (a windowed-sinc resampler, as ``torchaudio.functional.resample``).

The model is Whisper large-v3-turbo (``WhisperForConditionalGeneration`` and its
processor), read from this machine's Hugging Face cache with the hub offline
(``brain.hub.cached``): ``python scripts/fetch_models.py --role gpu-pc`` fetched it once,
with the GPU PC's other models. fp16 on a GPU, fp32 on a CPU. ``--stand-in`` serves a small
randomly initialised Whisper built from a config instead (placeholder words, nothing
downloaded): the wiring without the model, for tests and timing.

**Isolated and forgetful.** It answers clients on the home network only (private,
loopback, link-local or a private overlay: ``world/home_network.py``) and refuses any other
with 403. It never writes audio or words to disk: the upload is read into memory,
transcribed and dropped. Its log holds durations and timings, never words. Audio that is
digital silence (RMS under -60 dBFS: a muted microphone) is answered with no words without
asking the model, which would otherwise invent some.

**Bounded.** At most ``MAX_UPLOADS`` uploads are read and transcribed at once (more are
answered 503), each at most ``MAX_BYTES``; a WAV's length is checked before its samples are
decoded; a rate must be between ``MIN_RATE`` and ``MAX_RATE`` and resample to 16 kHz with
a kernel of at most ``MAX_KERNEL`` values (an odd rate such as 96001 Hz would otherwise ask
for billions); at most ``MAX_CHANNELS`` channels. **Not for browsers.** The world posts
here; a browser never should. A request with an ``Origin`` header (a page, maybe one from
the internet, making a browser on the home network post) or a ``Host`` that names an
internet name (DNS rebinding) is refused (``world/home_network.py``, ``trusted_host``).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np

if __package__ in (None, ""):                         # run as a file: the repository on the path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from world.home_network import private_address, trusted_host

#: The speech model: the frozen hearing sense's model (``brain/config.py``
#: ``hearing_encoder``), here whole, its decoder included.
MODEL = "openai/whisper-large-v3-turbo"
RATE = 16_000
PORT = 8300
#: The largest upload read (the OpenAI endpoint's own limit), and the longest speech.
MAX_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 120.0
#: The rates read (a telephone's 8 kHz down to 1 kHz, up to a studio's 192 kHz), the
#: channels, the resampler's kernel (filters x taps; 44.1 kHz needs 76 thousand, 11.025
#: kHz 291 thousand) and the uploads served at once.
MIN_RATE, MAX_RATE = 1_000, 192_000
MAX_CHANNELS = 32
MAX_KERNEL = 4_000_000
MAX_UPLOADS = 4
#: RMS under -60 dBFS is digital silence: no words, and the model is not asked.
SILENCE = 10 ** (-60 / 20)
ROUTES = ("/v1/audio/transcriptions", "/audio/transcriptions")

#: ``recognize(audio, language, prompt) -> text``: 16 kHz mono float32 audio in [-1, 1].
Recognizer = Callable[[np.ndarray, Optional[str], Optional[str]], str]

#: The stand-in's config: a two-layer Whisper with 80 mel bins and 96 tokens.
STAND_IN = dict(vocab_size=96, num_mel_bins=80, d_model=32, encoder_layers=1, decoder_layers=1,
                encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64,
                decoder_ffn_dim=64, max_source_positions=1500, max_target_positions=64,
                decoder_start_token_id=1, bos_token_id=1, eos_token_id=2, pad_token_id=2,
                begin_suppress_tokens=None, suppress_tokens=None)


class BadRequest(ValueError):
    """What the client sent cannot be transcribed: ``status`` says how."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ------------------------------------------------------------------ the audio --
def read_wav(data: bytes, max_seconds: Optional[float] = None) -> Tuple[np.ndarray, int]:
    """A WAV file's samples, mixed to mono, as float32 in [-1, 1], and its rate.
    ``max_seconds``: refuse (413) a longer one before its samples are decoded."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise BadRequest("the file is not a WAV (RIFF/WAVE): send PCM or float WAV", 415)
    fmt, samples, at = None, None, 12
    while at + 8 <= len(data):
        chunk, size = data[at:at + 4], struct.unpack_from("<I", data, at + 4)[0]
        body = data[at + 8:at + 8 + size]                  # a streamed WAV's size may overrun
        if chunk == b"fmt " and len(body) >= 16:
            fmt = struct.unpack_from("<HHIIHH", body)
            if fmt[0] == 0xFFFE and len(body) >= 26:          # WAVE_FORMAT_EXTENSIBLE
                fmt = (struct.unpack_from("<H", body, 24)[0],) + fmt[1:]
        elif chunk == b"data":
            samples = body
        at += 8 + size + (size & 1)
    if fmt is None or samples is None:
        raise BadRequest("the WAV has no fmt or no data chunk")
    tag, channels, rate, _, _, bits = fmt
    kinds = {(1, 8): "u1", (1, 16): "<i2", (1, 32): "<i4", (3, 32): "<f4", (3, 64): "<f8"}
    if channels < 1 or channels > MAX_CHANNELS or rate < MIN_RATE or rate > MAX_RATE:
        raise BadRequest(f"the WAV has {channels} channels at {rate} Hz (1 to {MAX_CHANNELS} channels, "
                         f"{MIN_RATE} to {MAX_RATE} Hz)")
    if max_seconds is not None and bits >= 8:
        seconds = len(samples) // (bits // 8) // channels / rate
        if seconds > max_seconds:
            raise BadRequest(f"{seconds:.0f} s of audio: at most {max_seconds:.0f} s", 413)
    if (tag, bits) == (1, 24):
        raw = np.frombuffer(samples[:len(samples) // 3 * 3], np.uint8).reshape(-1, 3).astype(np.int32)
        values = ((raw[:, 0] | raw[:, 1] << 8 | raw[:, 2] << 16) << 8 >> 8) / float(1 << 23)
    elif (tag, bits) in kinds:
        dtype = np.dtype(kinds[(tag, bits)])
        values = np.frombuffer(samples[:len(samples) // dtype.itemsize * dtype.itemsize], dtype)
        if tag == 1:
            values = (values.astype(np.float64) - 128) / 128 if bits == 8 else values / float(1 << (bits - 1))
    else:
        raise BadRequest(f"WAV format {tag} at {bits} bits is not read here (PCM 8/16/24/32 or float)", 415)
    values = np.asarray(values, np.float32)[:len(values) // channels * channels]
    return values.reshape(-1, channels).mean(axis=1), int(rate)


def resample(audio: np.ndarray, rate: int, target: int = RATE) -> np.ndarray:
    """``audio`` at ``rate`` to ``target`` Hz: a Hann-windowed sinc low-pass at 99% of the
    lower Nyquist frequency, applied as one strided convolution (the method of
    ``torchaudio.functional.resample``, which this repository does not depend on)."""
    import torch
    import torch.nn.functional as F

    audio = np.asarray(audio, np.float32)
    if rate == target or audio.size == 0:
        return audio
    gcd = math.gcd(int(rate), int(target))
    orig, new = int(rate) // gcd, int(target) // gcd
    zeros, base = 6, min(orig, new) * 0.99
    width = math.ceil(zeros * orig / base)
    if new * (2 * width + orig) > MAX_KERNEL:
        raise BadRequest(f"{rate} Hz does not resample to {target} Hz here (its kernel would hold "
                         f"{new * (2 * width + orig):,} values): send a common rate (8, 11.025, 16, "
                         "22.05, 24, 32, 44.1, 48, 96 kHz)", 415)
    index = torch.arange(-width, width + orig, dtype=torch.float64)[None, None] / orig
    t = (torch.arange(0, -new, -1, dtype=torch.float64)[:, None, None] / new + index) * base
    t = t.clamp(-zeros, zeros)
    window = torch.cos(t * math.pi / zeros / 2) ** 2
    t = t * math.pi
    kernels = torch.where(t == 0, torch.ones_like(t), t.sin() / t) * window * (base / orig)
    signal = F.pad(torch.from_numpy(audio)[None, None], (width, width + orig))
    out = F.conv1d(signal, kernels.float(), stride=orig).transpose(1, 2).reshape(-1)
    return out[:math.ceil(new * audio.size / orig)].numpy()


def parse_multipart(content_type: str, body: bytes) -> Dict[str, Tuple[Optional[str], bytes]]:
    """``multipart/form-data`` in memory: ``{field: (filename or None, bytes)}``."""
    found = re.search(r'boundary="?([^";]+)"?', content_type or "")
    if not (content_type or "").lower().startswith("multipart/form-data") or not found:
        raise BadRequest("send multipart/form-data with a boundary")
    fields: Dict[str, Tuple[Optional[str], bytes]] = {}
    for part in body.split(b"--" + found.group(1).encode("latin-1"))[1:]:
        if part.startswith(b"--"):
            break
        head, gap, content = part.removeprefix(b"\r\n").partition(b"\r\n\r\n")
        if not gap:
            continue
        headers = head.decode("utf-8", "replace")
        name = re.search(r'\bname="([^"]*)"', headers)
        filename = re.search(r'\bfilename="([^"]*)"', headers)
        if name:
            fields[name.group(1)] = (filename.group(1) if filename else None,
                                     content.removesuffix(b"\r\n"))
    return fields


# ------------------------------------------------------------------ the model --
class StandInWords:
    """A stand-in's tokenizer: its token ids as placeholder words (it has no vocabulary)."""

    def __init__(self, special=(1, 2)):
        self.special = set(special)

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return " ".join(f"w{int(i)}" for i in ids if not (skip_special_tokens and int(i) in self.special))


class WhisperRecognizer:
    """Whisper (``WhisperForConditionalGeneration``) as a ``Recognizer``: log-mel features
    of the utterance, then the model's own generation, greedy. Up to 30 s in one window;
    longer speech in Whisper's sequential long-form mode (the real model; a stand-in hears
    the first 30 s)."""

    def __init__(self, model, extractor, tokenizer, device="cpu", name: str = MODEL):
        import torch

        self.model, self.extractor, self.tokenizer, self.name = model.eval(), extractor, tokenizer, name
        self.device = torch.device(device)
        self.dtype = next(model.parameters()).dtype
        generation = model.generation_config
        self.multilingual = bool(getattr(generation, "lang_to_id", None))
        self.long_form = getattr(generation, "no_timestamps_token_id", None) is not None
        self.window = int(extractor.n_samples)

    @classmethod
    def load(cls, name: str = MODEL, device: str = "cpu") -> "WhisperRecognizer":
        """The model and its processor from this machine's cache, and only from there."""
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        from brain.hub import cached

        processor = cached(WhisperProcessor.from_pretrained, name)
        model = cached(WhisperForConditionalGeneration.from_pretrained, name)
        dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
        model = model.to(device=device, dtype=dtype)
        return cls(model, processor.feature_extractor, processor.tokenizer, device, name)

    @classmethod
    def stand_in(cls, seed: int = 0, device: str = "cpu") -> "WhisperRecognizer":
        """A small randomly initialised Whisper from a config: nothing is downloaded."""
        import torch
        from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration

        config = WhisperConfig(**STAND_IN)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = WhisperForConditionalGeneration(config)
        model.generation_config.max_length = 24
        extractor = WhisperFeatureExtractor(feature_size=config.num_mel_bins)
        return cls(model.to(device), extractor, StandInWords(), device, "stand-in")

    def __call__(self, audio: np.ndarray, language: Optional[str] = None,
                 prompt: Optional[str] = None) -> str:
        import torch

        if self.long_form and audio.shape[-1] > self.window:
            features = self.extractor(audio, sampling_rate=RATE, return_tensors="pt", truncation=False,
                                      padding="longest", return_attention_mask=True)
            options = {"attention_mask": features["attention_mask"].to(self.device), "return_timestamps": True}
        else:
            features = self.extractor(audio[:self.window], sampling_rate=RATE, return_tensors="pt")
            options = {}
        if self.multilingual:
            options["task"] = "transcribe"
            if language:
                options["language"] = language
        if prompt and hasattr(self.tokenizer, "get_prompt_ids"):
            options["prompt_ids"] = torch.as_tensor(self.tokenizer.get_prompt_ids(prompt)).to(self.device)
        with torch.inference_mode():
            ids = self.model.generate(features["input_features"].to(self.device, self.dtype), **options)
        if not torch.is_tensor(ids):                      # long-form may answer a dict
            ids = ids["sequences"]
        # One sequence at a time: Whisper's tokenizer strips a prompt only from a single one.
        return self.tokenizer.decode(ids[0], skip_special_tokens=True).strip()


# ------------------------------------------------------------------ the endpoint --
@dataclass
class Reply:
    status: int
    body: bytes
    content_type: str = "application/json"


def _json(status: int, payload: dict) -> Reply:
    return Reply(status, json.dumps(payload).encode())


def _error(status: int, message: str) -> Reply:
    return _json(status, {"error": {"message": message, "type": "invalid_request_error"}})


class Transcriber:
    """The endpoint without its socket: ``handle(client, method, path, content type, body)``
    is a ``Reply``. One utterance is transcribed at a time (one model, one device)."""

    def __init__(self, recognize: Recognizer, language: Optional[str] = None,
                 log: Callable[[str], None] = print, uploads: int = MAX_UPLOADS):
        self.recognize, self.language, self.log = recognize, language, log
        self.lock = threading.Lock()
        self.uploads = threading.BoundedSemaphore(max(1, int(uploads)))

    @staticmethod
    def home(client: str) -> bool:
        return private_address(client)

    def refuse(self, client: str) -> Reply:
        self.log(f"refused {client}: not on the home network")
        return _error(403, "this transcription host answers the home network only")

    def browser(self, client: str, headers) -> Optional[Reply]:
        """A refusal for a request a browser made (it carries ``Origin``) or that names an
        internet name as its ``Host`` (DNS rebinding); None for the world's own requests."""
        if headers is None:
            return None
        if headers.get("Origin") is not None:
            self.log(f"refused {client}: a browser's request (Origin)")
            return _error(403, "this transcription host answers the world, not a browser's page")
        if not trusted_host(headers.get("Host")):
            self.log(f"refused {client}: Host is not a home-network name")
            return _error(403, "this transcription host answers home-network names only (an address, "
                               "a local name, or a name in HBP_HOME_NAMES)")
        return None

    def handle(self, client: str, method: str, path: str, content_type: str, body: bytes,
               headers=None) -> Reply:
        if not self.home(client):
            return self.refuse(client)
        refused = self.browser(client, headers)
        if refused is not None:
            return refused
        if path.split("?", 1)[0].rstrip("/") not in ROUTES:
            return _error(404, f"POST {ROUTES[0]}")
        if method != "POST":
            return _error(405, f"POST {ROUTES[0]}")
        try:
            return self._transcribe(client, content_type, body)
        except BadRequest as error:
            self.log(f"{client}: refused an upload (HTTP {error.status})")    # the reason is the client's
            return _error(error.status, str(error))
        except Exception as error:  # noqa: BLE001 — the model failed (out of memory, say): say so,
            self.log(f"{client}: the model failed ({type(error).__name__})")      # keep serving
            return _json(500, {"error": {"message": f"the model failed: {type(error).__name__}: {error}",
                                         "type": "server_error"}})

    def _transcribe(self, client: str, content_type: str, body: bytes) -> Reply:
        fields = parse_multipart(content_type, body)
        if "file" not in fields:
            raise BadRequest("no 'file' field (the audio, a WAV)")
        text_of = {key: value.decode("utf-8", "replace").strip() for key, (name, value) in fields.items()
                   if name is None}
        response_format = text_of.get("response_format") or "json"
        if response_format not in ("json", "text"):
            raise BadRequest("response_format is json or text here")
        audio, rate = read_wav(fields["file"][1], max_seconds=MAX_SECONDS)
        seconds = audio.size / rate
        if seconds > MAX_SECONDS:
            raise BadRequest(f"{seconds:.0f} s of audio: at most {MAX_SECONDS:.0f} s", 413)
        began = time.monotonic()
        audio = resample(audio, rate)
        if audio.size == 0 or float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) < SILENCE:
            text, what = "", "silence"
        else:
            try:
                with self.lock:
                    text = str(self.recognize(audio, text_of.get("language") or self.language,
                                              text_of.get("prompt") or None)).strip()
            except ValueError as error:                  # an unknown language, say
                raise BadRequest(f"the model refused it: {error}") from None
            what = "speech"
        self.log(f"{client}: {seconds:.2f} s of {what} at {rate} Hz, answered in "
                 f"{time.monotonic() - began:.2f} s")
        if response_format == "text":
            return Reply(200, text.encode(), "text/plain; charset=utf-8")
        return _json(200, {"text": text})


def handler_for(transcriber: Transcriber):
    class Handler(BaseHTTPRequestHandler):
        server_version = "hbp-asr/1"
        timeout = 60

        def _answer(self, reply: Reply) -> None:
            self.send_response(reply.status)
            self.send_header("Content-Type", reply.content_type)
            self.send_header("Content-Length", str(len(reply.body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(reply.body)
            self.close_connection = True

        def _serve(self, method: str) -> None:
            client = self.client_address[0]
            if not transcriber.home(client):                 # before reading a byte of it
                return self._answer(transcriber.refuse(client))
            refused = transcriber.browser(client, self.headers)
            if refused is not None:
                return self._answer(refused)
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if method == "POST" and length <= 0:
                return self._answer(_error(411, "send a Content-Length"))
            if length > MAX_BYTES:
                return self._answer(_error(413, f"at most {MAX_BYTES // (1024 * 1024)} MB"))
            if not transcriber.uploads.acquire(blocking=False):
                return self._answer(_error(503, "busy: too many uploads at once; try again"))
            try:
                body = self.rfile.read(length) if length > 0 else b""
                reply = transcriber.handle(client, method, self.path, self.headers.get("Content-Type", ""),
                                           body, headers=self.headers)
                del body
            finally:
                transcriber.uploads.release()               # free before answering
            self._answer(reply)

        def do_POST(self):  # noqa: N802 — the http.server convention
            self._serve("POST")

        def do_GET(self):  # noqa: N802
            self._serve("GET")

        def log_message(self, format, *args):  # noqa: A002 — no request lines: the
            pass                               # transcriber logs timings, never words

    return Handler


def make_server(transcriber: Transcriber, host: str = "0.0.0.0", port: int = PORT) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), handler_for(transcriber))
    server.daemon_threads = True
    return server


# ------------------------------------------------------------------ running --
def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="0.0.0.0", help="where to listen (clients off the "
                        "home network are refused whatever this is)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if there is one)")
    parser.add_argument("--model", default=MODEL, help="a Whisper model in this machine's cache")
    parser.add_argument("--language", default=None,
                        help="the visitors' language when a request names none (default: detected)")
    parser.add_argument("--stand-in", action="store_true",
                        help="a small random Whisper (placeholder words): the wiring without the model")
    args = parser.parse_args(argv)

    device = args.device or default_device()
    began = time.monotonic()
    if args.stand_in:
        recognizer = WhisperRecognizer.stand_in(device=device)
    else:
        from brain.hub import NotFetched

        try:
            recognizer = WhisperRecognizer.load(args.model, device)
        except NotFetched as error:
            print(f"The speech model is not on this machine: {error}", file=sys.stderr)
            return 2
    loaded = time.monotonic() - began
    began = time.monotonic()
    recognizer(np.random.default_rng(0).normal(0, 0.05, RATE).astype(np.float32))   # warm up
    print(f"{recognizer.name} on {device} ({str(recognizer.dtype).replace('torch.', '')}): loaded in "
          f"{loaded:.1f} s, a first second of audio in {time.monotonic() - began:.2f} s", flush=True)
    transcriber = Transcriber(recognizer, language=args.language,
                              log=lambda line: print(line, flush=True))
    server = make_server(transcriber, args.host, args.port)
    print(f"Speech to words at http://{args.host}:{server.server_address[1]}/v1/audio/transcriptions "
          f"(home network only; no audio or words are kept). The world: --asr "
          f"http://<this-pc>:{server.server_address[1]}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
