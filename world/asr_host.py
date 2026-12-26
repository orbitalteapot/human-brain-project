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
with ``"confidence"`` beside it when it is known (``response_format=text``: the words as
plain text; ``verbose_json``: OpenAI's shape, below). Audio is mixed to mono and resampled
to 16 kHz (a windowed-sinc resampler, as ``torchaudio.functional.resample``).

**How sure it is, and what it drops.** Whisper can invent words from silence or room
noise ("Thank you for watching."), and such a line would reach the being looking like
any other. So the host keeps Whisper's own measures of each segment it heard:

* ``no_speech_prob``: the probability the model gave its no-speech token at the start of
  the transcript (the prompt before it), as Whisper reads it;
* ``avg_logprob``: the mean log-probability of the tokens it chose, the end token
  included;
* ``compression_ratio``: the words' UTF-8 bytes over their zlib-compressed bytes. A
  phrase said over and over compresses well (``Thank you. Thank you. ...``: about 3).

It drops a segment that Whisper's own decoding defaults would treat as no speech: silence
(``no_speech_prob > 0.6`` unless ``avg_logprob > -1``) or a repetition loop
(``compression_ratio > 2.4``). The thresholds are ``Thresholds`` (``--no-speech-threshold``,
``--logprob-threshold``, ``--compression-ratio-threshold``; ``off`` turns a rule off). What
is left is answered with one ``confidence`` in 0..1:

    segment confidence = exp(avg_logprob) x (1 - no_speech_prob)
    line confidence    = the kept segments' confidences, averaged, each weighted by its
                         number of characters

``exp(avg_logprob)`` is the geometric mean of the chosen tokens' probabilities, and
``1 - no_speech_prob`` how sure the model was that someone spoke at all. A factor that is
not known counts as 1; a line whose segments know neither has no confidence (``null``),
as for a recognizer that answers text alone. On clear speech Whisper's ``avg_logprob`` is
usually between -0.1 and -0.4 with a small ``no_speech_prob``, so such a line should score
about 0.6 to 0.9 (an estimate: the model itself was not run here); a segment at the edge
of the silence rule scores exp(-1) x 0.4 = 0.15.

``verbose_json`` answers ``{"task", "language", "duration", "text", "segments": [{"id",
"start", "end", "text", "avg_logprob", "no_speech_prob", "compression_ratio",
"confidence"}], "dropped": [the same without "text", with "reason": "silence" or
"repetition"], "confidence"}``. The world asks for it (``net_server.gd``) and passes
``confidence`` on with the line (``world.api.Heard``, ``source: "speech"``).

The model is Whisper large-v3-turbo (``WhisperForConditionalGeneration`` and its
processor), read from this machine's Hugging Face cache with the hub offline
(``brain.hub.cached``): ``python scripts/fetch_models.py --role gpu-pc`` fetched it once,
with the GPU PC's other models. fp16 on a GPU, fp32 on a CPU and on a GPU whose fp16 is slow
(a GeForce GTX 10xx, Pascal 6.1: ``brain.machines.host_dtype``). ``--stand-in`` serves a small
randomly initialised Whisper built from a config instead (placeholder words, nothing
downloaded): the wiring without the model, for tests and timing. Its words are noise by
construction, so it drops nothing unless a threshold is given.

**Isolated and forgetful.** It answers clients on the home network only (private,
loopback, link-local or a private overlay: ``world/home_network.py``) and refuses any other
with 403. It never writes audio or words to disk: the upload is read into memory,
transcribed and dropped. Its log holds durations, timings, confidences and how many
segments it dropped, never words. Audio that is digital silence (RMS under -60 dBFS: a
muted microphone) is answered with no words without asking the model, which would
otherwise invent some.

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
import zlib
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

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
FORMATS = ("json", "text", "verbose_json")

#: The stand-in's config: a two-layer Whisper with 80 mel bins and 96 tokens.
STAND_IN = dict(vocab_size=96, num_mel_bins=80, d_model=32, encoder_layers=1, decoder_layers=1,
                encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64,
                decoder_ffn_dim=64, max_source_positions=1500, max_target_positions=64,
                decoder_start_token_id=1, bos_token_id=1, eos_token_id=2, pad_token_id=2,
                begin_suppress_tokens=None, suppress_tokens=None)


@dataclass
class Segment:
    """A stretch of recognised words, with Whisper's own measures of it (None: not known).

    ``start`` and ``end`` are seconds into the upload; ``avg_logprob``, ``no_speech_prob``
    and ``compression_ratio`` are as the module says. The host fills in a missing
    ``compression_ratio`` from the words: it needs nothing else."""

    text: str
    start: float = 0.0
    end: float = 0.0
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    compression_ratio: Optional[float] = None

    def confidence(self) -> Optional[float]:
        """``exp(avg_logprob) x (1 - no_speech_prob)`` in 0..1; a factor that is not known
        counts as 1, and None when neither is known."""
        logprob, no_speech = _finite(self.avg_logprob), _finite(self.no_speech_prob)
        if logprob is None and no_speech is None:
            return None
        sure = math.exp(min(logprob, 0.0)) if logprob is not None else 1.0
        spoke = 1.0 - min(max(no_speech, 0.0), 1.0) if no_speech is not None else 1.0
        return sure * spoke

    def describe(self, index: int, words: bool = True) -> Dict[str, object]:
        """As ``verbose_json`` lists it (``words=False``: a dropped segment, without them)."""
        out: Dict[str, object] = {"id": index, "start": round(float(self.start), 3), "end": round(float(self.end), 3)}
        if words:
            out["text"] = self.text
        out.update(avg_logprob=_rounded(self.avg_logprob), no_speech_prob=_rounded(self.no_speech_prob),
                   compression_ratio=_rounded(self.compression_ratio), confidence=_rounded(self.confidence()))
        return out


#: ``recognize(audio, language, prompt)``: 16 kHz mono float32 audio in [-1, 1] -> its
#: words, as text alone (nothing known of how sure) or as ``Segment``s.
Recognizer = Callable[[np.ndarray, Optional[str], Optional[str]], Union[str, Sequence[Segment]]]


@dataclass(frozen=True)
class Thresholds:
    """When a segment is not words anyone said, as Whisper's own decoding defaults judge it
    (``no_speech_threshold`` 0.6, ``logprob_threshold`` -1.0, ``compression_ratio_threshold``
    2.4). None turns a rule off. ``reason`` says why a segment is dropped."""

    no_speech: Optional[float] = 0.6
    logprob: Optional[float] = -1.0
    compression_ratio: Optional[float] = 2.4

    @classmethod
    def off(cls) -> "Thresholds":
        """Thresholds that drop nothing (every rule off): the stand-in's default."""
        return cls(None, None, None)

    def reason(self, segment: Segment) -> Optional[str]:
        """``"silence"``: the model thought nobody spoke (``no_speech_prob`` above its
        threshold) and its words were not sure enough to overrule it (``avg_logprob`` not
        above its threshold, or not known); ``"repetition"``: the words loop
        (``compression_ratio`` above its threshold). None: keep it."""
        no_speech, logprob = _finite(segment.no_speech_prob), _finite(segment.avg_logprob)
        if self.no_speech is not None and no_speech is not None and no_speech > self.no_speech:
            if self.logprob is None or logprob is None or logprob <= self.logprob:
                return "silence"
        ratio = _finite(segment.compression_ratio)
        if self.compression_ratio is not None and ratio is not None and ratio > self.compression_ratio:
            return "repetition"
        return None

    def describe(self) -> str:
        """What the thresholds drop, in words, for the start-up line."""
        rules = []
        if self.no_speech is not None:
            rules.append(f"silence (no_speech_prob > {self.no_speech:g}"
                         + (f" unless avg_logprob > {self.logprob:g})" if self.logprob is not None else ")"))
        if self.compression_ratio is not None:
            rules.append(f"repetition (compression_ratio > {self.compression_ratio:g})")
        return "drops " + " and ".join(rules) if rules else "drops nothing"


def compression_ratio(text: str) -> float:
    """The words' UTF-8 bytes over their zlib-compressed bytes, as Whisper measures it."""
    data = text.encode("utf-8")
    return len(data) / len(zlib.compress(data)) if data else 0.0


def line_confidence(segments: Sequence[Segment]) -> Optional[float]:
    """The segments' confidences averaged, each weighted by its number of characters (at
    least 1); None when none of them has one."""
    known = [(max(len(s.text.strip()), 1), s.confidence()) for s in segments]
    known = [(weight, c) for weight, c in known if c is not None]
    if not known:
        return None
    return sum(weight * c for weight, c in known) / sum(weight for weight, _ in known)


def as_segments(heard: Union[str, Sequence[Segment]], seconds: float) -> List[Segment]:
    """What a recognizer answered, as segments with their compression ratio: text alone is
    one segment over the whole upload whose other measures are not known."""
    if isinstance(heard, str):
        segments = [Segment(heard, 0.0, seconds)]
    else:
        segments = [s if isinstance(s, Segment) else Segment(str(s)) for s in heard]
    out = []
    for segment in segments:
        segment.text = str(segment.text).strip()
        if not segment.text:
            continue
        if segment.compression_ratio is None:
            segment.compression_ratio = compression_ratio(segment.text)
        out.append(segment)
    return out


def _finite(value) -> Optional[float]:
    """A float, or None for nothing, NaN or a value that is not a number. -inf stays."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else value


def _rounded(value) -> Optional[float]:
    """For JSON: four decimals, and -inf as -100 (JSON has no infinity)."""
    value = _finite(value)
    return None if value is None else round(max(min(value, 1e6), -100.0), 4)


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
        """The ids as placeholder words ("w17 w4"), the special tokens left out unless asked
        for."""
        return " ".join(f"w{int(i)}" for i in ids if not (skip_special_tokens and int(i) in self.special))


class WhisperRecognizer:
    """Whisper (``WhisperForConditionalGeneration``) as a ``Recognizer``: log-mel features
    of the utterance, then the model's own generation, greedy. Up to 30 s in one window;
    longer speech in Whisper's sequential long-form mode (the real model; a stand-in hears
    the first 30 s). Called, it answers the words; ``segments`` answers them with
    Whisper's measures of each (``Segment``), which is what the host serves."""

    def __init__(self, model, extractor, tokenizer, device="cpu", name: str = MODEL):
        import torch

        self.model, self.extractor, self.tokenizer, self.name = model.eval(), extractor, tokenizer, name
        self.device = torch.device(device)
        self.dtype = next(model.parameters()).dtype
        generation = model.generation_config
        self.multilingual = bool(getattr(generation, "lang_to_id", None))
        self.long_form = getattr(generation, "no_timestamps_token_id", None) is not None
        self.window = int(extractor.n_samples)
        self.no_speech_token = _token_id(tokenizer, ("<|nospeech|>", "<|nocaptions|>"))

    @classmethod
    def load(cls, name: str = MODEL, device: str = "cpu") -> "WhisperRecognizer":
        """The model and its processor from this machine's cache, and only from there, in
        ``host_dtype``'s precision for ``device``."""
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        from brain.hub import cached
        from brain.machines import host_dtype

        processor = cached(WhisperProcessor.from_pretrained, name)
        model = cached(WhisperForConditionalGeneration.from_pretrained, name)
        model = model.to(device=device, dtype=host_dtype(device))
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

    def _inputs(self, audio: np.ndarray, language: Optional[str], prompt: Optional[str]):
        """The log-mel features of ``audio`` and ``generate``'s options: one window, or
        (past 30 s, the real model) Whisper's long-form mode, which takes a mask."""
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
        return features["input_features"].to(self.device, self.dtype), options

    def _words(self, ids) -> str:
        # One sequence at a time: Whisper's tokenizer strips a prompt only from a single one.
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip()

    def __call__(self, audio: np.ndarray, language: Optional[str] = None,
                 prompt: Optional[str] = None) -> str:
        import torch

        inputs, options = self._inputs(audio, language, prompt)
        with torch.inference_mode():
            ids = self.model.generate(inputs, **options)
        if not torch.is_tensor(ids):                      # long-form may answer a dict
            ids = ids["sequences"]
        return self._words(ids[0])

    def segments(self, audio: np.ndarray, language: Optional[str] = None,
                 prompt: Optional[str] = None) -> List[Segment]:
        """The words as ``Segment``s. One window is one segment: its ``avg_logprob`` from
        the scores generation chose by, its ``no_speech_prob`` from one more step of the
        decoder over the same encoding. Long-form gives a segment per stretch its
        timestamps mark, with ``avg_logprob`` from the scores of the window it came from;
        ``no_speech_prob`` is not known there, so the silence rule cannot drop them."""
        import torch

        inputs, options = self._inputs(audio, language, prompt)
        seconds = round(audio.shape[-1] / RATE, 3)
        with torch.inference_mode():
            if "attention_mask" in options:
                out = self.model.generate(inputs, return_dict_in_generate=True, output_scores=True, **options)
                return self._stretches(out, seconds)
            encoded = self.model.get_encoder()(inputs)            # once, for both
            out = self.model.generate(encoder_outputs=encoded, return_dict_in_generate=True,
                                      output_scores=True, **options)
            sequence = (out if torch.is_tensor(out) else out["sequences"])[0]
            scores = None if torch.is_tensor(out) else out.get("scores")
            text = self._words(sequence)
            if not text:
                return []
            made = len(scores) if scores else 0
            prefix = sequence[:len(sequence) - made]
            return [Segment(text, 0.0, min(seconds, self.window / RATE),
                            avg_logprob=_mean_logprob(scores, sequence[len(sequence) - made:]) if made else None,
                            no_speech_prob=self._no_speech(encoded, prefix))]

    def _no_speech(self, encoded, prefix) -> Optional[float]:
        """The probability of the no-speech token right after the start-of-transcript token
        (the prompt before it), as Whisper reads it; None for a model without one."""
        import torch

        start = getattr(self.model.generation_config, "decoder_start_token_id", None)
        if self.no_speech_token is None or start is None:
            return None
        ids = [int(i) for i in prefix]
        ids = ids[:ids.index(start) + 1] if start in ids else [start]
        logits = self.model(encoder_outputs=encoded, decoder_input_ids=torch.tensor([ids], device=self.device)).logits
        if self.no_speech_token >= logits.shape[-1]:
            return None
        return float(torch.softmax(logits[0, -1].float(), dim=-1)[self.no_speech_token])

    def _stretches(self, out, seconds: float) -> List[Segment]:
        """Long-form's stretches as segments (one for the whole when it gives none)."""
        import torch

        parts = None if torch.is_tensor(out) else out.get("segments")
        if not parts or not parts[0]:
            text = self._words((out if torch.is_tensor(out) else out["sequences"])[0])
            return [Segment(text, 0.0, seconds)] if text else []
        found = []
        for part in parts[0]:
            text = self._words(part["tokens"])
            if not text:
                continue
            result = part.get("result") or {}
            scores, sequence, logprob = result.get("scores"), result.get("sequences"), None
            if scores is not None and sequence is not None and part.get("idxs") is not None:
                offset = len(sequence) - len(scores)          # the forced tokens before the scored ones
                a, b = (int(i) for i in part["idxs"])
                if offset <= a < b <= len(sequence):
                    logprob = _mean_logprob(scores[a - offset:b - offset], sequence[a:b])
            found.append(Segment(text, float(part["start"]), float(part["end"]), avg_logprob=logprob))
        return found


def _token_id(tokenizer, names: Sequence[str]) -> Optional[int]:
    """The id of the first of ``names`` the tokenizer knows; None (the stand-in's words)."""
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if convert is None:
        return None
    unknown = getattr(tokenizer, "unk_token_id", None)
    for name in names:
        found = convert(name)
        if isinstance(found, int) and found >= 0 and found != unknown:
            return found
    return None


def _mean_logprob(scores, tokens) -> Optional[float]:
    """The mean log-probability of ``tokens`` under the scores generation chose them by
    (one ``[vocab]`` or ``[1, vocab]`` per token), the end token included. A step whose
    scores were all masked (no probability to read) is left out; None if every one was."""
    import torch

    steps = torch.stack([step.reshape(-1, step.shape[-1])[0] for step in scores]).float()
    chosen = torch.as_tensor(tokens)[-steps.shape[0]:].to(steps.device).long()
    values = torch.log_softmax(steps, dim=-1).gather(-1, chosen[:, None]).squeeze(-1)
    values = values[~torch.isnan(values)]
    return float(values.mean()) if values.numel() else None


# ------------------------------------------------------------------ the endpoint --
@dataclass
class Reply:
    """An HTTP answer without its socket: the status, the body and its content type."""

    status: int
    body: bytes
    content_type: str = "application/json"


def _json(status: int, payload: dict) -> Reply:
    return Reply(status, json.dumps(payload).encode())


def _error(status: int, message: str) -> Reply:
    return _json(status, {"error": {"message": message, "type": "invalid_request_error"}})


class Transcriber:
    """The endpoint without its socket: ``handle(client, method, path, content type, body)``
    is a ``Reply``. One utterance is transcribed at a time (one model, one device).
    ``thresholds``: which segments are dropped (default: Whisper's own)."""

    def __init__(self, recognize: Recognizer, language: Optional[str] = None,
                 log: Callable[[str], None] = print, uploads: int = MAX_UPLOADS,
                 thresholds: Optional[Thresholds] = None):
        self.recognize, self.language, self.log = recognize, language, log
        self.thresholds = Thresholds() if thresholds is None else thresholds
        self.lock = threading.Lock()
        self.uploads = threading.BoundedSemaphore(max(1, int(uploads)))

    @staticmethod
    def home(client: str) -> bool:
        """Whether ``client`` (an address) is on the home network (``world/home_network.py``)."""
        return private_address(client)

    def refuse(self, client: str) -> Reply:
        """The answer to a client off the home network (403), logged."""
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
        """Answer one request (see the class): a client off the home network or a browser's
        request is refused (403), any path but the transcription endpoint is 404 and any
        method but POST 405. A bad upload is answered with its own status and a model that
        fails with 500, so the host keeps serving either way."""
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
        """Transcribe one upload: read the multipart form and its WAV (at most
        ``MAX_SECONDS``), mix and resample it, and, unless it is silent, ask the model, one
        utterance at a time (``lock``). Segments the thresholds judge silence or a repetition
        are dropped. The answer is in the asked ``response_format`` (json, text or
        verbose_json). The log line says how long, how sure and what was dropped, never the
        words. Raises ``BadRequest`` for an upload it cannot use."""
        fields = parse_multipart(content_type, body)
        if "file" not in fields:
            raise BadRequest("no 'file' field (the audio, a WAV)")
        text_of = {key: value.decode("utf-8", "replace").strip() for key, (name, value) in fields.items()
                   if name is None}
        response_format = text_of.get("response_format") or "json"
        if response_format not in FORMATS:
            raise BadRequest("response_format is json, text or verbose_json here")
        audio, rate = read_wav(fields["file"][1], max_seconds=MAX_SECONDS)
        seconds = audio.size / rate
        if seconds > MAX_SECONDS:
            raise BadRequest(f"{seconds:.0f} s of audio: at most {MAX_SECONDS:.0f} s", 413)
        began = time.monotonic()
        audio = resample(audio, rate)
        language = text_of.get("language") or self.language
        kept: List[Tuple[int, Segment]] = []
        dropped: List[Tuple[int, Segment, str]] = []
        if audio.size == 0 or float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) < SILENCE:
            what = "silence"
        else:
            try:
                with self.lock:
                    heard = self.recognize(audio, language, text_of.get("prompt") or None)
            except ValueError as error:                  # an unknown language, say
                raise BadRequest(f"the model refused it: {error}") from None
            for index, segment in enumerate(as_segments(heard, round(seconds, 3))):
                reason = self.thresholds.reason(segment)
                if reason is None:
                    kept.append((index, segment))
                else:
                    dropped.append((index, segment, reason))
            what = "speech"
        text = " ".join(segment.text for _, segment in kept)
        confidence = _rounded(line_confidence([segment for _, segment in kept]))
        line = (f"{client}: {seconds:.2f} s of {what} at {rate} Hz, answered in "
                f"{time.monotonic() - began:.2f} s")
        if confidence is not None:
            line += f", confidence {confidence:.2f}"
        if dropped:
            reasons = ", ".join(sorted({reason for _, _, reason in dropped}))
            line += f", dropped {len(dropped)} of {len(dropped) + len(kept)} segments ({reasons})"
        self.log(line)
        if response_format == "text":
            return Reply(200, text.encode(), "text/plain; charset=utf-8")
        if response_format == "verbose_json":
            return _json(200, {"task": "transcribe", "language": language or None, "duration": round(seconds, 3),
                               "text": text, "segments": [segment.describe(i) for i, segment in kept],
                               "dropped": [dict(segment.describe(i, words=False), reason=reason)
                                           for i, segment, reason in dropped],
                               "confidence": confidence})
        return _json(200, {"text": text} if confidence is None else {"text": text, "confidence": confidence})


def handler_for(transcriber: Transcriber):
    """The ``http.server`` handler class for ``transcriber``: it refuses a client off the home
    network and a browser's request before reading the body, asks for a Content-Length (at
    most ``MAX_BYTES``), turns uploads away with 503 while ``MAX_UPLOADS`` are being read or
    transcribed, and logs no request lines."""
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
    """A threaded HTTP server for ``transcriber`` on ``host``:``port`` (its threads do not
    keep the process alive)."""
    server = ThreadingHTTPServer((host, port), handler_for(transcriber))
    server.daemon_threads = True
    return server


# ------------------------------------------------------------------ running --
def default_device() -> str:
    """The device to run on: "cuda" when torch sees a GPU, else "cpu"."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _threshold(text: str) -> Union[float, str]:
    """A threshold from the command line: a number, or ``off``."""
    if text.strip().lower() == "off":
        return "off"
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number or 'off'") from None


def main(argv=None) -> int:
    """The command line: load the model (or the stand-in), warm it up on a second of noise,
    and serve transcriptions until interrupted. Returns the exit status: 2 when the model is
    not in this machine's cache."""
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
                        help="a small random Whisper (placeholder words): the wiring without the model; "
                             "it drops nothing unless a threshold below is given")
    parser.add_argument("--no-speech-threshold", type=_threshold, default=None, metavar="P|off",
                        help="drop a segment as silence when no_speech_prob is above P and avg_logprob is not "
                             f"above the logprob threshold (default {Thresholds.no_speech})")
    parser.add_argument("--logprob-threshold", type=_threshold, default=None, metavar="L|off",
                        help=f"an avg_logprob above L keeps a segment the silence rule would drop "
                             f"(default {Thresholds.logprob})")
    parser.add_argument("--compression-ratio-threshold", type=_threshold, default=None, metavar="R|off",
                        help="drop a segment as a repetition loop when its compression ratio is above R "
                             f"(default {Thresholds.compression_ratio})")
    args = parser.parse_args(argv)
    default = Thresholds.off() if args.stand_in else Thresholds()
    thresholds = Thresholds(*(getattr(default, name) if given is None else (None if given == "off" else given)
                              for name, given in (("no_speech", args.no_speech_threshold),
                                                  ("logprob", args.logprob_threshold),
                                                  ("compression_ratio", args.compression_ratio_threshold))))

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
    recognizer.segments(np.random.default_rng(0).normal(0, 0.05, RATE).astype(np.float32))   # warm up
    print(f"{recognizer.name} on {device} ({str(recognizer.dtype).replace('torch.', '')}): loaded in "
          f"{loaded:.1f} s, a first second of audio in {time.monotonic() - began:.2f} s; it "
          f"{thresholds.describe()}", flush=True)
    transcriber = Transcriber(recognizer.segments, language=args.language,
                              log=lambda line: print(line, flush=True), thresholds=thresholds)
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
