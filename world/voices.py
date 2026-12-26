"""The household's voices: what the people of the house say is heard as sound, not only read.

    python -m world.voices fetch --root DIR          # the synthesiser and its voices, checked (./hbp fetch)
    python -m world.voices status --root DIR         # what is there, every file checked again (./hbp check)
    python -m world.voices serve --root DIR          # the voices service, port 8320 (compose: voices)
    python -m world.voices serve --stand-in          # a tone per voice, no models (tests, rehearsals)
    python -m world.voices say --root DIR --voice Marit "Good morning!" --out line.wav

Every person of the house (Marit, Tobias, Ingrid and Nora) and anyone else who speaks in a
world as a person has a computer voice. A line they say reaches a being as words, as before
(``world.api.Heard``: the scene cortex's text), and now also as sound, where a real voice
would be heard: in the Godot world from where they stand, its loudness falling with distance
and walls (``world/realistic/scripts/voices.gd``); in the reference world mixed into the
being's audio window the same way (``World(voices=...)``; ``brain/embodiment/hearing.py``).
A being's own words are text only: it does not speak aloud. A visitor's typed lines are not
voiced either: a visitor is a real person, whose voice is their own microphone's.

**The synthesiser** is Piper, from its makers' own release: ``piper-tts`` 1.9.2
(OHF-Voice/piper1-gpl, GPL-3.0-or-later; PyPI, where its makers publish it), which carries
eSpeak NG for its phonemes, and Microsoft's ``onnxruntime`` 1.32.0 (MIT) that runs its
voices. It runs on the CPU as a service of its own (``serve``; the ``voices`` container in
``deploy/compose.yaml``: its own account, read-only, on the world's network only), so the
world never waits on it: a line's sound is ready when it is, and its words arrive as now.

**The voices** come from the official ``rhasspy/piper-voices`` repository on Hugging Face, at
the revision ``REVISION``, every file checked against its SHA-256 here (``VOICES``). Each was
chosen only where its model card gives a licence that allows this use (public domain or
CC BY 4.0, recorded per voice and in ``docs/voices.md``; voices under non-commercial or
all-rights-reserved terms, or whose card only says "see URL", were left out). No official voice
speaks Norwegian-accented English (the Norwegian voices speak Norwegian), so the household
speak plain English, US and British, each a distinct voice matched to who they are, as the
household file says (``world/household.json``: "voice" on each card): a model, a ``pitch``
and a ``pace``. There is no child's voice among them: Tobias's is a woman's voice raised by
18%, its throat shortened with it, as a child's is (``Spec``).

**The service** answers the home network only, never a browser's page: ``POST /speak``
``{"text", "model", "pitch", "pace"}`` is the line as 16-bit mono PCM (``audio/L16``, its
rate in ``X-Sample-Rate``); ``GET /voices`` the voices and the cast; ``GET /health``.
Lines are cached by their text and voice (``LineCache``): a household says the same things
often. It keeps no words and no sound on disk.

**Fetching** (``fetch``) downloads each file into its own empty folder, checks its size and
SHA-256, and only then moves it into place; the synthesiser's wheels are installed from those
checked files alone (``pip --no-index --no-deps``). ``status`` checks every file again.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

#: The service's port (``deploy/compose.yaml``: the voices service, on the world's network).
PORT = 8320
#: Where the life's reference world finds the service (``./hbp`` sets it on one machine).
URL_ENV = "HBP_VOICES_URL"
#: Where the synthesiser and its voices are kept, under the models volume.
ROOT = "/srv/hbp/models/voices"

# ------------------------------------------------------------------ the synthesiser
#: Piper's own release, and the runtime that runs its voices: the wheels, by machine, each
#: with its size and SHA-256 as PyPI lists them (Python 3.13, the image's).
PIPER_VERSION = "1.9.2"
PYTHON = (3, 13)
_PYPI = "https://files.pythonhosted.org/packages"
WHEELS: Dict[str, Tuple[Tuple[str, str, int, str], ...]] = {
    "x86_64": (
        ("piper_tts-1.9.2-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.manylinux_2_28_x86_64.whl",
         f"{_PYPI}/3d/45/fc821cfc3d380a754f7056aebbaf89d3b836130466842d29870e347c8dd3", 34809967,
         "d6a62533362dc536efba5a71723a53c12676466904bea0ffe0d9e731b2e212a5"),
        ("onnxruntime-1.32.0-cp313-cp313-manylinux_2_28_x86_64.whl",
         f"{_PYPI}/92/74/1f7c51522822e93aa91f633ebcd75688e2deebeca5901b2e6da8a8c5ad7c", 27780404,
         "02ea12a28c069ea8510093d95a7f6ff8126bfd9fc5c0d3381c03b80fb2b424ba"),
        ("pathvalidate-3.3.1-py3-none-any.whl",
         f"{_PYPI}/9a/70/875f4a23bfc4731703a5835487d0d2fb999031bd415e7d17c0ae615c18b7", 24305,
         "5263baab691f8e1af96092fa5137ee17df5bdfbd6cff1fcac4d6ef4bc2e1735f"),
    ),
    "aarch64": (
        ("piper_tts-1.9.2-cp39-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.manylinux_2_28_aarch64.whl",
         f"{_PYPI}/27/b7/0a071d42471e7bcda79338d5277fe7a7bbb1bd3d47f5df5e4b2a471274e3", 34810297,
         "1105913940446b371c4561a2ddbb06b13aacacaa60cffb1301a2ac982780545e"),
        ("onnxruntime-1.32.0-cp313-cp313-manylinux_2_28_aarch64.whl",
         f"{_PYPI}/96/c7/26be6be3ebe42597a521645a7bb18701ce0716af87af0cd2c9281d2e84a5", 23195811,
         "54d02baff2df38777b4c3cc7af326406fe8b8a48f54720f4c446d2d327920a79"),
        ("pathvalidate-3.3.1-py3-none-any.whl",
         f"{_PYPI}/9a/70/875f4a23bfc4731703a5835487d0d2fb999031bd415e7d17c0ae615c18b7", 24305,
         "5263baab691f8e1af96092fa5137ee17df5bdfbd6cff1fcac4d6ef4bc2e1735f"),
    ),
}

# ------------------------------------------------------------------ the voices
#: The official voices' repository on Hugging Face, and the revision every file is fetched at.
REPOSITORY = "rhasspy/piper-voices"
REVISION = "6992629d6fdfcf57cbf19cae34e747a532a390f6"


@dataclass(frozen=True)
class Voice:
    """One of the official voices: where it is in the repository, its files (name, size,
    SHA-256), whose voice it is, and the licence its model card gives."""

    name: str
    folder: str
    files: Tuple[Tuple[str, int, str], ...]
    who: str
    licence: str
    dataset: str

    def url(self, file: str) -> str:
        """Where ``file`` of this voice is, at the pinned revision."""
        return f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{self.folder}/{file}"


def _voice(name: str, folder: str, sizes: Tuple[int, int, int], sums: Tuple[str, str, str], who: str,
           licence: str, dataset: str) -> Voice:
    names = (f"{name}.onnx", f"{name}.onnx.json", "MODEL_CARD")
    return Voice(name, folder, tuple(zip(names, sizes, sums)), who, licence, dataset)


#: The voices the house speaks with. Each licence is its model card's (``MODEL_CARD``, fetched
#: with it): public domain or CC BY 4.0, both of which allow this use (CC BY asks that the
#: voice's source be named: ``docs/voices.md`` does).
VOICES: Dict[str, Voice] = {v.name: v for v in (
    _voice("en_US-kristin-medium", "en/en_US/kristin/medium", (63531379, 4968, 479),
           ("5849957f929cbf720c258f8458692d6103fff2f0e3d3b19c8259474bb06a18d4",
            "5681426d4aead22195de70531eeeeddb46493cfaffc5764b2ea3db73428b651c",
            "8c181b1d5f7d8152b914faab941fcbe6b8f0495e63e5189d6f27b8c68c8393fc"),
           "a woman, US English (LibriVox recordings)", "public domain", "https://librivox.org"),
    _voice("en_US-ljspeech-medium", "en/en_US/ljspeech/medium", (63531379, 4972, 517),
           ("6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22",
            "141d612cc0a95ed7efc1ca936b845c2364967f2e9217c5dbfcf69fc4d6c65860",
            "fbee1529c89d36b3fe76d7e9f3f832dce17f44900a52d76a9bda735654766b4d"),
           "a woman, US English (the LJ Speech dataset)", "public domain",
           "https://keithito.com/LJ-Speech-Dataset/"),
    _voice("en_GB-cori-medium", "en/en_GB/cori/medium", (63221984, 6354, 1171),
           ("2e0a55e140de672aa19b182602b407607bd2e6c35fc6020c0b1516053c02e995",
            "7204f5ead17759278419129290e51ebb414f09f7ac6cd0e567532592956bbbac",
            "b1cdf93d1b0586941518677eb69c4ebd2db65573c57daeb7e45d3a658aae6cb8"),
           "Cori Samuel, a British woman (LibriVox reader; Hi-Fi TTS reader 92)",
           "CC BY 4.0 (Hi-Fi Multi-Speaker English TTS Dataset, NVIDIA Corporation)",
           "https://www.openslr.org/109/"),
    _voice("en_GB-alba-medium", "en/en_GB/alba/medium", (63221984, 6295, 501),
           ("1f9da809b6da1ef4190bb5dd6cce4f4af803274539e9cf9e0693085150bac3d7",
            "ed4b1f015a8aae5eb26d4bdeed7b712c660f5698a0dd954aa6df9c8be60b900b",
            "0190e1016a03c46c23f8e920f395a83fc82705ed1b49ba1ded185d7d8357dd6a"),
           "a young Scottish woman (the University of Edinburgh's Alba corpus)",
           "CC BY 4.0 (University of Edinburgh, CSTR)", "https://datashare.ed.ac.uk/handle/10283/3270"),
    _voice("en_US-john-medium", "en/en_US/john/medium", (63531379, 4965, 498),
           ("789c6c875726e627ddee93d51d8727859abe9c091c3d141591f4b83c2072e988",
            "af60f177b6b550f3d7a302720c0fb89e7f94a82b5dca464775ef63b1c69ba09a",
            "a056da65cd70dcbda96fc3420fe8d3442dbf3c8b75f49cdf800a715b42e299d1"),
           "a man, US English (LibriVox recordings)", "public domain", "https://librivox.org"),
    # The being's own (world/being.json): one of 109 young adults reading, aged 18 to 38.
    _voice("en_GB-vctk-medium", "en/en_GB/vctk/medium", (76972979, 8061, 581),
           ("fc3d92d266b1a6c03af2a38215e0eee430ca7fb360f641d7c3dcb17c7670c0f3",
            "8cc5a7678bf893c35cb6fde5d0812fb7e2b63e1eef54db250afd525277471f2d",
            "ab7216e9aba1f493781c47fabab1078eeae2ea2b1ec29e41653249b007b959c0"),
           "109 young adults of the British Isles, 18 to 38 (the VCTK corpus); a speaker is chosen",
           "CC BY 4.0 (CSTR VCTK Corpus, University of Edinburgh)", "https://datashare.ed.ac.uk/handle/10283/3443"),
)}

#: The voice of anyone who speaks as a person and whose card names none (a scenario's
#: stranger, a person of another household file): a man's, which no one of the house has.
DEFAULT_MODEL = "en_US-john-medium"
#: How far a card may move a voice: its pitch (and the throat with it) and its pace.
PITCH = (0.7, 1.5)
PACE = (0.6, 1.6)
#: The longest line voiced (a world keeps at most 500 characters of a line).
MAX_TEXT = 500


@dataclass(frozen=True)
class Spec:
    """A person's voice: a model of ``VOICES``, its ``pitch`` and its ``pace``.

    ``pitch`` raises (or lowers) the voice and its throat together, as a smaller (or larger)
    speaker's are: the line is made ``pitch`` times slower and played ``pitch`` times faster
    (its sample rate is ``pitch`` times the model's), so it lasts as long as before, an octave
    higher at 2. ``pace`` above 1 is slower speech, below 1 faster (Piper's length scale).
    ``speaker``: which reader of a voice with many (VCTK's ``p226``); "" its first."""

    model: str = DEFAULT_MODEL
    pitch: float = 1.0
    pace: float = 1.0
    speaker: str = ""

    @classmethod
    def of(cls, given) -> "Spec":
        """A spec from a card's "voice" (``{"model", "pitch", "pace"}``, or a model's name, or
        nothing): an unknown model is the default's, the numbers held to ``PITCH`` and
        ``PACE``."""
        if isinstance(given, Spec):
            return given
        if isinstance(given, str):
            given = {"model": given}
        given = given if isinstance(given, dict) else {}
        model = str(given.get("model") or DEFAULT_MODEL)
        speaker = str(given.get("speaker") or "")
        speaker = speaker if len(speaker) <= 16 and speaker.replace("_", "").isalnum() else ""
        return cls(model if model in VOICES else DEFAULT_MODEL, _held(given.get("pitch"), PITCH),
                   _held(given.get("pace"), PACE), speaker)

    def as_dict(self) -> Dict[str, object]:
        """The spec as the service is asked for it."""
        out: Dict[str, object] = {"model": self.model, "pitch": self.pitch, "pace": self.pace}
        if self.speaker:
            out["speaker"] = self.speaker
        return out

    def key(self, text: str) -> str:
        """The cache's key for ``text`` said in this voice."""
        return hashlib.sha256(json.dumps([self.model, self.pitch, self.pace, self.speaker, text]).encode()).hexdigest()


def _held(value, bounds: Tuple[float, float]) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(number):
        return 1.0
    return round(min(max(number, bounds[0]), bounds[1]), 3)


def clean(text: str) -> str:
    """A line as it is voiced: every run of white space one space, at most ``MAX_TEXT``
    characters (as the worlds keep a line)."""
    return " ".join(str(text or "").split())[:MAX_TEXT]


# ------------------------------------------------------------------ synthesisers
#: A line made: its 16-bit mono PCM (little-endian) and its sample rate.
Sound = Tuple[bytes, int]


class ToneSynthesiser:
    """The stand-in: a tone per voice, no model. Each model has its own frequency
    (``frequency``), raised by the spec's pitch as Piper's voice is; a line lasts 0.25 s a
    word at pace 1. ``delay`` seconds pass before each answer (a slow synthesiser, for the
    tests); ``made`` counts the lines made."""

    RATE = 16000

    def __init__(self, delay: float = 0.0, amplitude: float = 0.5):
        self.delay, self.amplitude = float(delay), float(amplitude)
        self.made = 0
        self._lock = threading.Lock()

    @staticmethod
    def frequency(model: str, speaker: str = "") -> float:
        """The tone of ``model`` at pitch 1: 200 Hz and up in steps of 40, by the voices' order
        (an unknown model's from its name); a speaker of a voice with many, 8 to 32 Hz above it."""
        names = list(VOICES)
        index = names.index(model) if model in names else 10 + int(hashlib.sha256(model.encode()).hexdigest(), 16) % 10
        lift = 8.0 * (1 + int(hashlib.sha256(speaker.encode()).hexdigest(), 16) % 4) if speaker else 0.0
        return 200.0 + 40.0 * index + lift

    def synthesise(self, text: str, spec: Spec) -> Sound:
        """The line as a tone of its voice (see the class)."""
        import numpy as np

        if self.delay:
            time.sleep(self.delay)
        with self._lock:
            self.made += 1
        words = max(len(text.split()), 1)
        count = int(self.RATE * 0.25 * words * spec.pace * spec.pitch)
        t = np.arange(count, dtype=np.float64) / self.RATE
        samples = self.amplitude * np.sin(2 * math.pi * self.frequency(spec.model, spec.speaker) * t)
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        return pcm, int(round(self.RATE * spec.pitch))


class PiperSynthesiser:
    """Piper's voices from ``root`` (``fetch`` made it): its runtime from ``root/runtime``,
    each voice from ``root/voices/<model>``, its files checked against ``VOICES`` the first
    time it is used. One line at a time (eSpeak NG, which Piper phonemizes with, keeps one
    state), on at most ``threads`` cores."""

    SENTENCE_GAP = 0.18                 # seconds between the sentences of a line

    def __init__(self, root, threads: int = 2):
        self.root = Path(root)
        self.threads = max(int(threads), 1)
        self._voices: Dict[str, object] = {}
        self._lock = threading.Lock()
        self._piper = None

    def _modules(self):
        """Piper and onnxruntime from ``root/runtime`` (imported once), and Piper's two configs."""
        if self._piper is None:
            runtime = self.root / "runtime"
            if not (runtime / "piper_tts").is_dir():
                raise RuntimeError(f"no synthesiser in {runtime}: ./hbp fetch makes it")
            if str(runtime) not in sys.path:
                sys.path.insert(0, str(runtime))
            import onnxruntime
            import piper_tts
            from piper_tts.config import PiperConfig, SynthesisConfig

            self._piper = (onnxruntime, piper_tts, PiperConfig, SynthesisConfig)
        return self._piper

    def voice(self, model: str):
        """Piper's voice for ``model``, loaded once, its files checked first."""
        if model not in self._voices:
            if model not in VOICES:
                raise KeyError(f"no voice {model!r} here")
            folder = self.root / "voices" / model
            for name, size, digest in VOICES[model].files:
                problem = check_file(folder / name, size, digest)
                if problem:
                    raise RuntimeError(f"voice {model}: {problem} (./hbp fetch fetches it again)")
            onnxruntime, piper_tts, PiperConfig, _ = self._modules()
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            config = PiperConfig.from_dict(json.loads((folder / f"{model}.onnx.json").read_text("utf-8")))
            session = onnxruntime.InferenceSession(str(folder / f"{model}.onnx"), sess_options=options,
                                                   providers=["CPUExecutionProvider"])
            self._voices[model] = piper_tts.PiperVoice(config=config, session=session,
                                                       download_dir=Path(tempfile.gettempdir()))
        return self._voices[model]

    def synthesise(self, text: str, spec: Spec) -> Sound:
        """The line in its voice: Piper's sentences joined by a short gap, made ``pitch`` x
        ``pace`` slower and labelled ``pitch`` times the model's rate (``Spec``)."""
        import numpy as np

        with self._lock:
            voice = self.voice(spec.model)
            *_, SynthesisConfig = self._modules()
            base = float(getattr(voice.config, "length_scale", 1.0) or 1.0)
            speakers = dict(getattr(voice.config, "speaker_id_map", None) or {})
            config = SynthesisConfig(length_scale=base * spec.pace * spec.pitch,
                                     speaker_id=speakers.get(spec.speaker) if spec.speaker else None)
            parts, rate = [], int(voice.config.sample_rate)
            for chunk in voice.synthesize(text, config):
                if parts:
                    parts.append(np.zeros(int(self.SENTENCE_GAP * rate), dtype=np.int16))
                parts.append(np.asarray(chunk.audio_int16_array, dtype=np.int16).reshape(-1))
        pcm = np.concatenate(parts).astype("<i2").tobytes() if parts else b""
        return pcm, int(round(rate * spec.pitch))


class HttpSynthesiser:
    """The voices service, asked over HTTP (``url``, on the home network only: a name is
    resolved and checked, and connected to as checked; ``world/home_network.py``)."""

    def __init__(self, url: str, timeout: float = 60.0):
        from .home_network import check_url

        self.url = check_url(str(url).rstrip("/"), "voices service")
        self.timeout = float(timeout)

    def synthesise(self, text: str, spec: Spec) -> Sound:
        """``POST /speak``: the line's PCM and its rate (``X-Sample-Rate``)."""
        from .home_network import opener

        body = json.dumps({"text": text, **spec.as_dict()}).encode()
        request = urllib.request.Request(f"{self.url}/speak", data=body, method="POST",
                                         headers={"Content-Type": "application/json"})
        with opener().open(request, timeout=self.timeout) as answer:
            rate = int(answer.headers.get("X-Sample-Rate") or 0)
            return answer.read(MAX_SOUND + 1), rate


#: The most sound a line may be (bytes: about 60 s at 22 kHz).
MAX_SOUND = 4 * 1024 * 1024


def valid(sound) -> Optional[Sound]:
    """``sound`` if it is a line's PCM (an even number of bytes, at most ``MAX_SOUND``) at a
    rate a world takes (4 to 96 kHz); else None."""
    if not isinstance(sound, tuple) or len(sound) != 2:
        return None
    pcm, rate = sound
    if not isinstance(pcm, (bytes, bytearray)) or len(pcm) % 2 or len(pcm) > MAX_SOUND or not pcm:
        return None
    if not isinstance(rate, int) or not 4000 <= rate <= 96000:
        return None
    return bytes(pcm), rate


# ------------------------------------------------------------------ lines, cached and in the background
class LineCache:
    """Lines made, by their text and voice (``Spec.key``), the least recently used let go
    beyond ``max_bytes``. Safe to share between threads."""

    def __init__(self, max_bytes: int = 64 * 1024 * 1024):
        self.max_bytes = int(max_bytes)
        self.bytes = 0
        self._lines: "OrderedDict[str, Sound]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key: str) -> Optional[Sound]:
        """The line kept under ``key``, now the most recently used; None if not kept."""
        with self._lock:
            sound = self._lines.get(key)
            if sound is None:
                self.misses += 1
                return None
            self._lines.move_to_end(key)
            self.hits += 1
            return sound

    def put(self, key: str, sound: Sound) -> None:
        """Keep ``sound`` under ``key``, letting the least recently used go beyond the bound."""
        size = len(sound[0])
        if size > self.max_bytes:
            return
        with self._lock:
            old = self._lines.pop(key, None)
            if old is not None:
                self.bytes -= len(old[0])
            self._lines[key] = sound
            self.bytes += size
            while self.bytes > self.max_bytes and self._lines:
                _, gone = self._lines.popitem(last=False)
                self.bytes -= len(gone[0])

    def __len__(self) -> int:
        return len(self._lines)


#: Lines a world may have waiting for their sound; a line past them is heard as words only.
WAITING = 32


class Voices:
    """Lines to sound in the background, for a world: ``line(text, spec)`` returns at once
    with a ``Future`` whose result is the line's ``Sound`` (or None when it could not be
    made), done already when the line was cached. The world never waits for it: it looks
    each tick for what is done (``World._voice``). More than ``waiting`` lines not yet made:
    the line's sound is not made (None returned; ``dropped`` counts them)."""

    def __init__(self, synthesiser, cache: Optional[LineCache] = None, workers: int = 1,
                 waiting: int = WAITING, log: Callable[[str], None] = print):
        self.synthesiser = synthesiser
        self.cache = cache if cache is not None else LineCache()
        self.waiting = max(int(waiting), 1)
        self.log = log
        self.dropped = 0
        self._pending = 0
        self._lock = threading.Lock()
        self._said: set = set()
        self._pool = ThreadPoolExecutor(max_workers=max(int(workers), 1), thread_name_prefix="voices")

    def line(self, text: str, spec) -> Optional[Future]:
        """The sound of ``text`` in ``spec``'s voice, to come (see the class)."""
        text, spec = clean(text), Spec.of(spec)
        if not text:
            return None
        key = spec.key(text)
        cached = self.cache.get(key)
        if cached is not None:
            done: Future = Future()
            done.set_result(cached)
            return done
        with self._lock:
            if self._pending >= self.waiting:
                self.dropped += 1
                return None
            self._pending += 1
        return self._pool.submit(self._make, text, spec, key)

    def _make(self, text: str, spec: Spec, key: str) -> Optional[Sound]:
        """Make one line (in the pool's thread) and cache it; None, said once, when it fails."""
        try:
            sound = valid(self.synthesiser.synthesise(text, spec))
            if sound is None:
                self._once("the synthesiser answered no usable sound")
                return None
            self.cache.put(key, sound)
            return sound
        except Exception as error:  # noqa: BLE001 - a line's sound is lost, said once; its words are not
            self._once(f"a line's sound could not be made ({type(error).__name__}: {error}); "
                       "its words were heard")
            return None
        finally:
            with self._lock:
                self._pending -= 1

    def _once(self, message: str) -> None:
        kind = message.split("(")[0]
        if kind not in self._said:
            self._said.add(kind)
            self.log(f"[voices] {message}")

    @property
    def pending(self) -> int:
        """Lines asked for and not yet made."""
        return self._pending

    def close(self) -> None:
        """Stop making lines (those under way finish)."""
        self._pool.shutdown(wait=False, cancel_futures=True)


_shared: Dict[str, Voices] = {}


def from_env(environ=None) -> Optional[Voices]:
    """The voices a life's reference world speaks with: the service at ``$HBP_VOICES_URL``
    (one ``Voices`` per address, shared by every world of the process, with one cache), or
    None when it names none (the world is then heard as words alone, as before). An address
    off the home network is refused, said once, and gives None."""
    url = str((environ if environ is not None else os.environ).get(URL_ENV) or "").strip()
    if not url:
        return None
    if url not in _shared:
        try:
            _shared[url] = Voices(HttpSynthesiser(url))
        except ValueError as error:
            print(f"[voices] {URL_ENV}: {error}; the household are heard as words alone")
            return None
    return _shared[url]


# ------------------------------------------------------------------ the household's cast
def cast(household=None) -> Dict[str, Spec]:
    """Each person of the household file's voice (``world/household.json``: "voice" on each
    card), by name."""
    from .people import load_household

    data = household if isinstance(household, dict) else load_household(household)
    return {str(card["name"]): Spec.of(card.get("voice")) for card in data.get("household", [])}


def being_voice(path=None) -> Spec:
    """The being's own voice: the being file's "voice" (``world/being.json``, beside its look;
    the owner's choice, as the household's are on their cards), or the default voice."""
    from .being import BEING_FILE

    try:
        data = json.loads(Path(path or BEING_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Spec()
    return Spec.of(data.get("voice") if isinstance(data, dict) else None)


def spec_for(name: str, household=None) -> Spec:
    """The voice of ``name``: their card's, the being's (``being``), a model's (a model's name
    given), else the default voice."""
    if name in VOICES:
        return Spec(name)
    if name == "being":
        return being_voice()
    return cast(household).get(str(name), Spec())


# ------------------------------------------------------------------ files: fetched and checked
def sha256_of(path: Path) -> str:
    """A file's SHA-256, read a megabyte at a time."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_file(path: Path, size: int, digest: str) -> str:
    """What is wrong with ``path`` against its size and SHA-256 ("" when nothing)."""
    if path.is_symlink() or not path.is_file():
        return f"{path.name} is missing"
    if path.stat().st_size != size:
        return f"{path.name} is {path.stat().st_size} bytes, not {size}"
    if sha256_of(path) != digest:
        return f"{path.name} does not match its SHA-256"
    return ""


def machine() -> str:
    """This machine's architecture as the wheels name it (x86_64 or aarch64)."""
    name = platform.machine().lower()
    return {"amd64": "x86_64", "arm64": "aarch64"}.get(name, name)


def _wanted(root: Path, arch: str) -> List[Tuple[Path, str, int, str]]:
    """Every file ``fetch`` makes: (where it goes, its URL, size, SHA-256)."""
    out = [(root / "wheels" / name, f"{base}/{name}", size, digest) for name, base, size, digest in WHEELS[arch]]
    for voice in VOICES.values():
        out += [(root / "voices" / voice.name / name, voice.url(name), size, digest)
                for name, size, digest in voice.files]
    return out


def _download(url: str, target: Path, size: int, digest: str, log: Callable[[str], None],
              tries: int = 3) -> str:
    """``url`` into a new, empty folder beside ``target``, checked (size and SHA-256), then
    moved to ``target``. "" when done, else why not. The folder is removed either way."""
    target.parent.mkdir(parents=True, exist_ok=True)
    problem = ""
    for attempt in range(1, tries + 1):
        folder = Path(tempfile.mkdtemp(prefix=".fetch-", dir=str(target.parent)))
        part = folder / target.name
        try:
            with urllib.request.urlopen(url, timeout=120) as answer, open(part, "wb") as out:
                shutil.copyfileobj(answer, out, 1 << 20)
            problem = check_file(part, size, digest)
            if not problem:
                os.replace(part, target)
                return ""
        except OSError as error:
            problem = f"{target.name}: {error}"
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        log(f"  {problem}" + (f" (try {attempt} of {tries})" if attempt < tries else ""))
        time.sleep(min(2 ** attempt, 10))
    return problem


RUNTIME_STAMP = ".hbp-runtime.json"


def _install(root: Path, arch: str, log: Callable[[str], None]) -> str:
    """The synthesiser installed into ``root/runtime`` from the checked wheels alone (pip, no
    index, no dependencies of its own: the wheels are the whole of it), unless installed from
    these very wheels already. "" when done, else why not."""
    wheels = [root / "wheels" / name for name, *_ in WHEELS[arch]]
    stamp = {"piper": PIPER_VERSION, "wheels": [digest for *_, digest in WHEELS[arch]]}
    runtime = root / "runtime"
    try:
        if json.loads((runtime / RUNTIME_STAMP).read_text()) == stamp:
            return ""
    except (OSError, ValueError):
        pass
    fresh = root / "runtime.new"
    shutil.rmtree(fresh, ignore_errors=True)
    done = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--no-index",
                           "--no-compile", "--disable-pip-version-check", "--target", str(fresh),
                           *map(str, wheels)], capture_output=True, text=True)
    if done.returncode != 0:
        shutil.rmtree(fresh, ignore_errors=True)
        return f"pip could not install the synthesiser: {(done.stderr or done.stdout).strip()[-400:]}"
    (fresh / RUNTIME_STAMP).write_text(json.dumps(stamp))
    old = root / "runtime.old"
    shutil.rmtree(old, ignore_errors=True)
    if runtime.exists():
        os.replace(runtime, old)
    os.replace(fresh, runtime)
    shutil.rmtree(old, ignore_errors=True)
    log(f"  installed Piper {PIPER_VERSION} into {runtime}")
    return ""


def fetch(root, arch: Optional[str] = None, log: Callable[[str], None] = print) -> int:
    """Fetch what the service needs into ``root`` (see the module): the synthesiser's wheels and
    the voices, each checked, then the synthesiser installed from those wheels. A file already
    there and right is not fetched again. Returns 0 when everything is there and right."""
    root, arch = Path(root), arch or machine()
    if arch not in WHEELS:
        log(f"[voices] no synthesiser for {arch}: Piper's wheels here are for {', '.join(WHEELS)}")
        return 1
    if sys.version_info[:2] != PYTHON:
        log(f"[voices] this Python is {sys.version_info[0]}.{sys.version_info[1]}; the synthesiser's "
            f"runtime here is for {PYTHON[0]}.{PYTHON[1]}, the image's")
        return 1
    problems = []
    for target, url, size, digest in _wanted(root, arch):
        if not check_file(target, size, digest):
            continue
        log(f"[voices] fetching {target.relative_to(root)} ({size / 1e6:.1f} MB)")
        problem = _download(url, target, size, digest, log)
        if problem:
            problems.append(problem)
    if not problems:
        problem = _install(root, arch, log)
        if problem:
            problems.append(problem)
    for problem in problems:
        log(f"[voices] NOT fetched: {problem}")
    if not problems:
        log(f"[voices] the synthesiser (Piper {PIPER_VERSION}) and {len(VOICES)} voices are in {root}, checked")
    return 1 if problems else 0


def status(root, arch: Optional[str] = None) -> Dict[str, object]:
    """What is in ``root``, every file checked again: ``ok``, the ``problems`` found, the
    synthesiser installed (``runtime``: its version, or None) and the voices there."""
    root, arch = Path(root), arch or machine()
    if arch not in WHEELS:
        return {"ok": False, "problems": [f"no synthesiser for {arch}"], "runtime": None, "voices": [],
                "root": str(root)}
    problems = [problem for target, _, size, digest in _wanted(root, arch)
                for problem in [check_file(target, size, digest)] if problem]
    try:
        runtime = json.loads((root / "runtime" / RUNTIME_STAMP).read_text()).get("piper")
    except (OSError, ValueError):
        runtime = None
        problems.append("the synthesiser is not installed")
    voices = [name for name, voice in VOICES.items()
              if all(not check_file(root / "voices" / name / f, s, d) for f, s, d in voice.files)]
    return {"ok": not problems, "problems": problems, "runtime": runtime, "voices": voices, "root": str(root)}


# ------------------------------------------------------------------ the service
@dataclass
class Reply:
    """An HTTP answer without its socket."""

    status: int
    body: bytes
    content_type: str = "application/json"
    headers: Tuple[Tuple[str, str], ...] = ()


def _json(status_code: int, payload) -> Reply:
    return Reply(status_code, json.dumps(payload).encode())


#: The largest request the service reads (a line and its voice).
MAX_REQUEST = 16 * 1024
#: Lines being made or waiting at once; more are answered 503.
MAX_BUSY = 8


class Speaker:
    """The voices service without its socket: ``handle(client, method, path, body, headers)``
    is a ``Reply``. It answers the home network only, and never a browser's page (an
    ``Origin``, or a ``Host`` that names an internet name). Lines are cached (``cache``). A
    voice it does not have is never looked for elsewhere: the default voice speaks instead
    (as ``Spec.of`` gives it to the reference world), said once, and named in ``X-Voice``."""

    def __init__(self, synthesiser, cache: Optional[LineCache] = None, log: Callable[[str], None] = print,
                 household=None):
        self.synthesiser = synthesiser
        self.cache = cache if cache is not None else LineCache()
        self.log = log
        self.household = household
        self.busy = threading.BoundedSemaphore(MAX_BUSY)
        self.made = 0
        self._unknown: set = set()

    def refusal(self, client: str, headers) -> Optional[Reply]:
        """403 for a client off the home network or a browser's request; else None."""
        from .home_network import private_address, trusted_host

        if not private_address(client):
            self.log(f"refused {client}: not on the home network")
            return _json(403, {"error": "the voices service answers the home network only"})
        if headers is not None and (headers.get("Origin") is not None or not trusted_host(headers.get("Host"))):
            self.log(f"refused {client}: a browser's request, or an internet name as its Host")
            return _json(403, {"error": "the voices service answers the world, not a browser's page"})
        return None

    def handle(self, client: str, method: str, path: str, body: bytes = b"", headers=None) -> Reply:
        """Answer one request (see the module)."""
        refused = self.refusal(client, headers)
        if refused is not None:
            return refused
        route = path.split("?", 1)[0].rstrip("/") or "/"
        if route == "/health" and method == "GET":
            return _json(200, {"ok": True, "made": self.made, "cached": len(self.cache)})
        if route == "/voices" and method == "GET":
            return _json(200, {"voices": {n: {"who": v.who, "licence": v.licence, "dataset": v.dataset}
                                          for n, v in VOICES.items()},
                               "cast": {**{n: s.as_dict() for n, s in cast(self.household).items()},
                                        "(the being)": being_voice().as_dict()},
                               "default": DEFAULT_MODEL})
        if route != "/speak":
            return _json(404, {"error": "POST /speak, GET /voices, GET /health"})
        if method != "POST":
            return _json(405, {"error": "POST /speak"})
        try:
            asked = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return _json(400, {"error": "send JSON: {\"text\", \"model\", \"pitch\", \"pace\"}"})
        if not isinstance(asked, dict) or not isinstance(asked.get("text"), str):
            return _json(400, {"error": "send JSON: {\"text\", \"model\", \"pitch\", \"pace\"}"})
        if asked.get("model") and str(asked["model"]) not in VOICES and str(asked["model"]) not in self._unknown:
            self._unknown.add(str(asked["model"])[:80])                 # said once: a card names a voice
            self.log(f"no voice {str(asked['model'])[:80]!r} here: {DEFAULT_MODEL} speaks for it")   # it has not
        text, spec = clean(asked["text"]), Spec.of(asked)
        if not text:
            return _json(400, {"error": "no words to say"})
        return self._speak(text, spec)

    def _speak(self, text: str, spec: Spec) -> Reply:
        """The line from the cache, else made (one at a time; at most ``MAX_BUSY`` waiting)."""
        key = spec.key(text)
        sound = self.cache.get(key)
        if sound is None:
            if not self.busy.acquire(blocking=False):
                return _json(503, {"error": "busy: too many lines at once"})
            try:
                began = time.monotonic()
                sound = valid(self.synthesiser.synthesise(text, spec))
                if sound is None:
                    return _json(500, {"error": "the synthesiser made no usable sound"})
                self.cache.put(key, sound)
                self.made += 1
                self.log(f"made {len(sound[0]) / 2 / sound[1]:.2f} s in {spec.model} "
                         f"in {time.monotonic() - began:.2f} s")              # never the words
            except Exception as error:  # noqa: BLE001 - one line failed: said, and the service goes on
                self.log(f"a line in {spec.model} failed: {type(error).__name__}")
                return _json(500, {"error": f"the synthesiser failed: {type(error).__name__}"})
            finally:
                self.busy.release()
        pcm, rate = sound
        return Reply(200, pcm, f"audio/L16; rate={rate}; channels=1",
                     (("X-Sample-Rate", str(rate)), ("X-Voice", spec.model)))


def handler_for(speaker: Speaker):
    """The ``http.server`` handler for ``speaker``: it refuses a client before reading its
    body, reads at most ``MAX_REQUEST`` bytes, and logs no request lines."""
    class Handler(BaseHTTPRequestHandler):
        server_version = "hbp-voices/1"
        timeout = 60

        def _answer(self, reply: Reply) -> None:
            self.send_response(reply.status)
            self.send_header("Content-Type", reply.content_type)
            self.send_header("Content-Length", str(len(reply.body)))
            for name, value in reply.headers:
                self.send_header(name, value)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(reply.body)
            self.close_connection = True

        def _serve(self, method: str) -> None:
            client = self.client_address[0]
            refused = speaker.refusal(client, self.headers)
            if refused is not None:
                return self._answer(refused)
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > MAX_REQUEST:
                return self._answer(_json(413, {"error": f"at most {MAX_REQUEST} bytes"}))
            body = self.rfile.read(length) if length else b""
            self._answer(speaker.handle(client, method, self.path, body, headers=None))

        def do_POST(self):  # noqa: N802 - the http.server convention
            self._serve("POST")

        def do_GET(self):  # noqa: N802
            self._serve("GET")

        def log_message(self, format, *args):  # noqa: A002 - no request lines (they hold no
            pass                               # words, but the service says what it made)

    return Handler


def make_server(speaker: Speaker, host: str = "0.0.0.0", port: int = PORT) -> ThreadingHTTPServer:
    """A threaded HTTP server for ``speaker`` on ``host``:``port``."""
    server = ThreadingHTTPServer((host, port), handler_for(speaker))
    server.daemon_threads = True
    return server


# ------------------------------------------------------------------ the command line
def wav_bytes(sound: Sound) -> bytes:
    """A line as a WAV file's bytes."""
    pcm, rate = sound
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(pcm)
    return out.getvalue()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (see the module)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "status", "serve", "say"):
        command = commands.add_parser(name)
        command.add_argument("--root", default=ROOT, help=f"the synthesiser and its voices (default {ROOT})")
        if name in ("serve", "say"):
            command.add_argument("--stand-in", action="store_true", help="a tone per voice, no models")
            command.add_argument("--threads", type=int, default=2, help="cores a line is made on")
            command.add_argument("--household", default=None, help="the household file (its cast)")
        if name == "serve":
            command.add_argument("--host", default="0.0.0.0")
            command.add_argument("--port", type=int, default=PORT)
            command.add_argument("--cache-mb", type=int, default=128, help="lines kept in memory")
            command.add_argument("--delay", type=float, default=0.0, help="the stand-in's delay a line (tests)")
        if name == "say":
            command.add_argument("--voice", default="Marit", help="a person of the household, or a model")
            command.add_argument("--out", required=True, help="the WAV file to write")
            command.add_argument("text")
        if name == "fetch":
            command.add_argument("--arch", default=None, help="x86_64 or aarch64 (default: this machine's)")
    args = parser.parse_args(argv)
    if args.command == "fetch":
        return fetch(args.root, args.arch)
    if args.command == "status":
        found = status(args.root)
        print(json.dumps(found))
        return 0 if found["ok"] else 1
    synthesiser = (ToneSynthesiser(delay=getattr(args, "delay", 0.0)) if args.stand_in
                   else PiperSynthesiser(args.root, threads=args.threads))
    if args.command == "say":
        sound = valid(synthesiser.synthesise(clean(args.text), spec_for(args.voice, args.household)))
        if sound is None:
            print("no sound was made", file=sys.stderr)
            return 1
        Path(args.out).write_bytes(wav_bytes(sound))
        print(f"{args.out}: {len(sound[0]) / 2 / sound[1]:.2f} s at {sound[1]} Hz")
        return 0
    speaker = Speaker(synthesiser, LineCache(args.cache_mb * 1024 * 1024), household=args.household)
    server = make_server(speaker, args.host, args.port)
    print(f"[voices] {'a tone per voice (stand-in)' if args.stand_in else f'Piper {PIPER_VERSION}'} "
          f"on {args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
