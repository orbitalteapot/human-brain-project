"""The task kinds a worker will run — a list you can read, not a capability to run code.

A kind is registered with ``@register("name")`` over a handler::

    handler(params, body, workdir, limits) -> (meta, body)

``params`` is a JSON object from the coordinator, ``body`` the shipped bytes, ``workdir``
a fresh folder the worker deletes afterwards, ``limits`` the worker owner's
``Limits``. Every handler validates every parameter (unknown ones are refused, numbers
are range-checked, choices come from fixed lists), never uses a shell, builds external
commands from a fixed template, and reads files only inside the owner's shared folder —
resolved, symlinks followed, and checked not to escape it.

There is deliberately no kind that runs caller-supplied code or commands, and
``register`` refuses names that would suggest one. Adding a kind is a code change on the
worker's device, made by its owner.

Kinds:

``transcode``    one media file to a short side of 128 px (by default) and 16 kHz mono,
                 the recipe of ``scripts/transcode_life.py``; from shipped bytes or a
                 path inside the shared folder.
``vocab_count``  token counts over shipped text with a shipped ``tokenizer.json``.
                 Deterministic: the same input gives byte-identical output anywhere,
                 so the coordinator can cross-check two devices. ``segments`` (byte
                 lengths) ships several texts in one task, each cut and encoded on its
                 own exactly as ``scripts/build_vocabulary.py`` cuts its blocks.
``teacher_targets``  a hosted language model's top-k next-token distribution over
                 shipped student ids (the brain's teacher, run on another machine).
``generate``     text from a hosted language model, for a prompt shipped as ids
                 (a voice or consultant for ``Instruments``).
``complete``     text from an aux brain — a small model the worker's owner runs on the
                 device under llama.cpp or Ollama and declared with ``--aux NAME=...``
                 (``auxbrain.py``). Text in, text out; the task names the aux brain, never a
                 URL, and the server is on this device's loopback address only.

The last two run only where the owner listed the model by name (``--models``) and the
device can host one (torch and the brain package are installed); a GPU is used only if
the owner also allowed GPU work. The model is loaded once and kept (``models.py``).
What a kind needs is declared statically (``needs``) and, for these two, also derived
from the parameters (``needs_for``: which model, whether a GPU was demanded), and the
worker derives it itself rather than trusting the coordinator's copy. ``complete`` runs
only where the owner declared the aux brain it names (``needs_for``: which one).
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .limits import Limits

Handler = Callable[[dict, bytes, Path, Limits], Tuple[dict, bytes]]

#: Set by the worker for the thread running a task; handlers that run a subprocess poll
#: it and stop the process group when the coordinator cancels.
CANCEL: contextvars.ContextVar[Optional[threading.Event]] = contextvars.ContextVar(
    "brain_distributed_cancel", default=None)
#: Cores on this device, set by the worker so handlers can size thread pools.
CORES: contextvars.ContextVar[int] = contextvars.ContextVar(
    "brain_distributed_cores", default=os.cpu_count() or 1)
#: The worker's model cache (``models.ModelHost``), set for the thread running a task so
#: a model is loaded once per worker and kept between tasks.
MODELS: contextvars.ContextVar[Optional[Any]] = contextvars.ContextVar(
    "brain_distributed_models", default=None)
#: The worker's declared aux brains (``aux.AuxBrains``), set for the thread running a task.
AUX: contextvars.ContextVar[Optional[Any]] = contextvars.ContextVar(
    "brain_distributed_aux", default=None)


class TaskError(Exception):
    """A task that cannot be done. ``permanent`` errors (bad parameters, a path outside
    the shared folder, an unknown kind) would fail on any device, so they are not
    retried elsewhere."""

    def __init__(self, message: str, *, permanent: bool = False):
        super().__init__(message)
        self.permanent = permanent


class Invalid(TaskError):
    """A task whose parameters or body are wrong: permanent, since every device would
    refuse it the same way."""

    def __init__(self, message: str):
        super().__init__(message, permanent=True)


class Cancelled(TaskError):
    """The coordinator cancelled the task while it ran (``CANCEL`` was set)."""


@dataclass(frozen=True)
class TaskKind:
    """A registered kind: its handler, whether the same input gives byte-identical output
    anywhere (so results can be cross-checked), and what a device needs to run it."""

    name: str
    handler: Handler
    deterministic: bool = False
    needs: Dict[str, Any] = field(default_factory=dict)
    #: Needs that depend on the parameters (which model; a GPU if one was demanded).
    #: Evaluated by the coordinator to schedule and, independently, by the worker to
    #: decline — the worker never relies on the coordinator's copy.
    needs_for: Optional[Callable[[dict], Dict[str, Any]]] = None

    def needs_of(self, params: Any) -> Dict[str, Any]:
        """Static needs plus those derived from ``params``."""
        derived = {}
        if self.needs_for is not None and isinstance(params, dict):
            try:
                derived = dict(self.needs_for(params) or {})
            except Exception:
                derived = {}
        return {**self.needs, **derived}


KINDS: Dict[str, TaskKind] = {}

_KIND_NAME = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
#: Words that name "run this for me". A kind with one of these names would be a remote
#: shell by another name, so it cannot be registered at all.
FORBIDDEN_WORDS = frozenset({
    "bash", "cmd", "code", "command", "eval", "exec", "execute", "powershell", "py",
    "python", "run", "script", "sh", "shell", "spawn", "subprocess", "system",
})


def register(kind: str, *, deterministic: bool = False,
             needs: Optional[Dict[str, Any]] = None,
             needs_for: Optional[Callable[[dict], Dict[str, Any]]] = None,
             registry: Optional[Dict[str, TaskKind]] = None):
    """Decorator: add ``handler`` as the implementation of ``kind``."""
    table = KINDS if registry is None else registry
    if not _KIND_NAME.match(kind or ""):
        raise ValueError(f"task kind {kind!r}: lowercase letters, digits and '_'")
    if set(kind.split("_")) & FORBIDDEN_WORDS:
        raise ValueError(f"task kind {kind!r} names code execution; there is no such kind")
    if kind in table:
        raise ValueError(f"task kind {kind!r} is already registered")

    def wrap(handler: Handler) -> Handler:
        table[kind] = TaskKind(kind, handler, deterministic, dict(needs or {}), needs_for)
        return handler

    return wrap


def get(kind: str, registry: Optional[Dict[str, TaskKind]] = None) -> TaskKind:
    """The registered kind called ``kind`` (from ``registry``, else ``KINDS``);
    ``Invalid`` naming the kinds this worker runs when there is none."""
    table = KINDS if registry is None else registry
    if not isinstance(kind, str) or kind not in table:
        raise Invalid(f"unknown task kind {kind!r}; this worker runs "
                      f"{', '.join(sorted(table)) or 'nothing'}")
    return table[kind]


def run(kind: str, params: Any, body: bytes, workdir: Path, limits: Limits,
        registry: Optional[Dict[str, TaskKind]] = None) -> Tuple[dict, bytes]:
    """Run one task here: look up its kind, hand its handler the parameters, body, work
    folder and limits, and check that it returned ``(dict, bytes)``. A handler that
    returns anything else raises ``TaskError`` rather than sending something the
    coordinator cannot read."""
    task = get(kind, registry)
    if not isinstance(params, dict):
        raise Invalid("params must be a JSON object")
    meta, out = task.handler(params, bytes(body or b""), Path(workdir), limits)
    if not isinstance(meta, dict) or not isinstance(out, (bytes, bytearray)):
        raise TaskError(f"{kind} handler returned {type(meta).__name__}, "
                        f"{type(out).__name__}; expected (dict, bytes)")
    return meta, bytes(out)


# -------------------------------------------------------------------- validation
class Params:
    """Reads parameters one by one, checking each, and refuses any left unread."""

    def __init__(self, params: dict):
        self.params = params
        self.used = set()

    def _take(self, name: str):
        self.used.add(name)
        return self.params.get(name)

    def integer(self, name: str, low: int, high: int, default: Optional[int] = None) -> int:
        """The integer ``name``, from ``low`` to ``high``; required unless a ``default``
        is given. ``bool`` is refused, though Python counts it as an int."""
        value = self._take(name)
        if value is None:
            if default is None:
                raise Invalid(f"{name} is required")
            return default
        if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
            raise Invalid(f"{name} must be an integer from {low} to {high}, not {value!r}")
        return value

    def number(self, name: str, low: float, high: float,
               default: Optional[float] = None) -> float:
        """The number ``name``, from ``low`` to ``high`` (NaN refused); required unless a
        ``default`` is given."""
        value = self._take(name)
        if value is None:
            if default is None:
                raise Invalid(f"{name} is required")
            return default
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or value != value or not low <= value <= high):
            raise Invalid(f"{name} must be a number from {low} to {high}, not {value!r}")
        return float(value)

    def integers(self, name: str, low: int, high: int, max_items: int
                 ) -> Optional[List[int]]:
        """The list ``name`` of at most ``max_items`` integers, each from ``low`` to
        ``high``, or None when it is not given."""
        value = self._take(name)
        if value is None:
            return None
        if not isinstance(value, list) or len(value) > max_items:
            raise Invalid(f"{name} must be a list of at most {max_items} integers")
        for item in value:
            if not isinstance(item, int) or isinstance(item, bool) or not low <= item <= high:
                raise Invalid(f"{name} must hold integers from {low} to {high}")
        return list(value)

    def texts(self, name: str, max_items: int, max_length: int) -> List[str]:
        """The list ``name`` of at most ``max_items`` non-empty strings of at most
        ``max_length`` characters, without NUL bytes; empty when not given."""
        value = self._take(name)
        if value is None:
            return []
        if not isinstance(value, list) or len(value) > max_items or not all(
                isinstance(item, str) and item and len(item) <= max_length
                and "\x00" not in item for item in value):
            raise Invalid(f"{name} must be a list of at most {max_items} non-empty strings "
                          f"of at most {max_length} characters")
        return list(value)

    def flag(self, name: str, default: bool = False) -> bool:
        """The boolean ``name``, or ``default``."""
        value = self._take(name)
        if value is None:
            return default
        if not isinstance(value, bool):
            raise Invalid(f"{name} must be true or false, not {value!r}")
        return value

    def choice(self, name: str, options: Sequence, default=None):
        """``name``, which must be one of ``options``, or ``default``."""
        value = self._take(name)
        if value is None:
            return default
        if isinstance(value, bool) or value not in options:
            raise Invalid(f"{name} must be one of {list(options)}, not {value!r}")
        return value

    def text(self, name: str, max_length: int = 4096, pattern: Optional[str] = None,
             default: Optional[str] = None) -> Optional[str]:
        """The string ``name``: non-empty, at most ``max_length`` characters, no NUL
        byte, and matching all of ``pattern`` when one is given; ``default`` when
        not given."""
        value = self._take(name)
        if value is None:
            return default
        if not isinstance(value, str) or not value or len(value) > max_length:
            raise Invalid(f"{name} must be a non-empty string of at most "
                          f"{max_length} characters")
        if "\x00" in value:
            raise Invalid(f"{name} contains a NUL byte")
        if pattern is not None and not re.fullmatch(pattern, value):
            raise Invalid(f"{name} is not in the expected form")
        return value

    def done(self) -> None:
        """Refuse the parameters if any were sent that the handler never read: a misspelt
        or newer parameter is an error, not something silently ignored."""
        extra = sorted(set(self.params) - self.used)
        if extra:
            raise Invalid(f"unknown parameter(s): {', '.join(map(str, extra))}")


def shared_path(limits: Limits, relative: str) -> Path:
    """A file inside the owner's shared folder, or ``Invalid``.

    The path must be relative, must not contain ``..``, and must still be inside the
    folder after every symlink is resolved — a link inside the folder that points out
    of it is refused like any other escape.
    """
    if not limits.shared_folder:
        raise Invalid("this worker has no shared folder")
    if not isinstance(relative, str) or not relative or "\x00" in relative:
        raise Invalid("path must be a non-empty string")
    posix, windows = PurePosixPath(relative), PureWindowsPath(relative)
    if posix.is_absolute() or windows.anchor or windows.drive:
        raise Invalid(f"path {relative!r} is absolute; paths are relative to the "
                      f"shared folder")
    if ".." in posix.parts or ".." in windows.parts:
        raise Invalid(f"path {relative!r} escapes the shared folder")
    root = Path(limits.shared_folder).resolve()
    try:
        target = (root / relative).resolve(strict=True)
    except (OSError, RuntimeError):
        if not (root / relative).resolve().is_relative_to(root):
            raise Invalid(f"path {relative!r} escapes the shared folder") from None
        # Not permanent: another device's shared folder may hold it.
        raise TaskError(f"path {relative!r} does not exist in this shared folder") from None
    if not target.is_relative_to(root):
        raise Invalid(f"path {relative!r} escapes the shared folder")
    if not target.is_file():
        raise Invalid(f"path {relative!r} is not a file")
    return target


# --------------------------------------------------------------- running commands
_ENV_KEEP = ("PATH", "LANG", "LC_ALL", "SYSTEMROOT")


def run_command(argv: List[str], *, workdir: Path, timeout: float, limits: Limits
                ) -> Tuple[int, str]:
    """Run a fixed argv (never through a shell) in its own process group.

    Stops the whole group on timeout or cancel. Returns (returncode, stderr tail).
    """
    cancel = CANCEL.get()
    env = {k: os.environ[k] for k in _ENV_KEEP if k in os.environ}
    env.update(HOME=str(workdir), TMPDIR=str(workdir))
    with tempfile.TemporaryFile(dir=workdir) as errors:
        process = subprocess.Popen(
            argv, shell=False, cwd=workdir, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=errors,
            start_new_session=(os.name == "posix"),
        )
        if limits.niceness and hasattr(os, "setpriority"):
            try:
                os.setpriority(os.PRIO_PROCESS, process.pid, limits.niceness)
            except OSError:
                pass
        deadline = time.monotonic() + timeout
        reason = None
        while process.poll() is None:
            if cancel is not None and cancel.is_set():
                reason = "cancelled"
            elif time.monotonic() > deadline:
                reason = f"timed out after {timeout:.0f} s"
            if reason:
                _stop(process)
                break
            time.sleep(0.05)
        errors.seek(0)
        tail = errors.read()[-2000:].decode("utf-8", errors="replace").strip()
    if reason == "cancelled":
        raise Cancelled("cancelled")
    if reason:
        raise TaskError(reason)
    return process.returncode, tail


def _stop(process: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


# ---------------------------------------------------------------------- transcode
AUDIO_RATES = (8_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000)
PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium")
#: The demuxers ffmpeg may open the input with: self-contained media files only. A
#: playlist or manifest (DASH, HLS, concat) names other files, and under the ``file``
#: protocol ffmpeg would open any of them, inside the shared folder or not; their
#: demuxers are not on this list, so such an input is refused.
INPUT_FORMATS = ("mov", "matroska", "avi", "mpegts", "mpeg", "flv", "asf", "ogg",
                 "wav", "mp3", "flac", "aac")


def transcode_command(ffmpeg: str, source: Path, destination: Path, *, height: int,
                      crf: int, rate: int, audio_kbps: int, preset: str, threads: int,
                      max_bytes: Optional[int]) -> List[str]:
    """The ffmpeg argv: ``scripts/transcode_life.py``'s recipe, as a fixed template.

    Only validated numbers and choices are substituted. Input and output are absolute
    paths under the ``file:`` protocol with ``-protocol_whitelist file``, so a crafted
    input (an HLS playlist, a concat list) cannot make ffmpeg open a network URL, and
    ``-format_whitelist`` (``INPUT_FORMATS``) leaves only self-contained media demuxers,
    so a shipped manifest cannot make it open another local file either.
    """
    for name, value in (("height", height), ("crf", crf), ("rate", rate),
                        ("audio_kbps", audio_kbps), ("threads", threads)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise Invalid(f"{name} must be an integer")
    if preset not in PRESETS:
        raise Invalid(f"preset {preset!r}")
    argv = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-protocol_whitelist", "file",
        "-format_whitelist", ",".join(INPUT_FORMATS),
        "-i", f"file:{source}",
        # Scale the SHORT side, whichever it is, and keep the aspect. -2 keeps the other
        # side even, which H.264 requires.
        "-vf", f"scale='if(gt(iw,ih),-2,{height})':'if(gt(iw,ih),{height},-2)'",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", f"{audio_kbps}k", "-ac", "1", "-ar", str(rate),
        "-movflags", "+faststart",
        "-threads", str(threads),
    ]
    if max_bytes is not None:
        argv += ["-fs", str(int(max_bytes))]
    argv.append(f"file:{destination}")
    return argv


@register("transcode", needs={"ffmpeg": True})
def transcode(params: dict, body: bytes, workdir: Path, limits: Limits
              ) -> Tuple[dict, bytes]:
    """The ``transcode`` kind: one media file, shipped as the body or named by a path
    inside the shared folder, made into an MP4 by ffmpeg with ``transcode_command``'s
    recipe, under the owner's disk limit and CPU share. Returns the file as the body and
    what was done as meta. A request wrong on every device (both a path and a body, or
    neither) is ``Invalid``; a device without ffmpeg or without the disk is a failure
    another device may not have."""
    p = Params(params)
    height = p.integer("height", 112, 1080, 128)
    crf = p.integer("crf", 0, 51, 28)
    rate = p.choice("rate", AUDIO_RATES, 16_000)
    audio_kbps = p.integer("audio_kbps", 16, 320, 64)
    preset = p.choice("preset", PRESETS, "veryfast")
    timeout = p.integer("timeout", 1, 86_400, 7_200)
    relative = p.text("path", max_length=4096)
    p.done()
    # A request wrong everywhere is refused as such on every worker, ffmpeg or not; a
    # missing ffmpeg is this worker's alone (not permanent: another may have it).
    if relative is not None and body:
        raise Invalid("give either a path or a body, not both")
    if relative is None and not body:
        raise Invalid("nothing to transcode: no body and no path")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise TaskError("ffmpeg is not installed on this worker", permanent=False)
    if relative is not None:
        source = shared_path(limits, relative)
        size = source.stat().st_size
    else:
        size = len(body)
        if limits.max_disk is not None and size > limits.max_disk:
            # Not permanent: another device's owner may allow more.
            raise TaskError(f"input of {size:,} bytes exceeds this worker's disk limit")
        free = shutil.disk_usage(workdir).free
        if free < 2 * size:
            raise TaskError(f"{free:,} bytes free; need about {2 * size:,}")
        source = workdir / "input.bin"
        source.write_bytes(body)
    budget = None
    if limits.max_disk is not None:
        budget = limits.max_disk - (0 if relative is not None else size)
        if budget <= 0:
            raise TaskError("no disk left under this worker's limit for the output")
    destination = workdir / "output.mp4"
    argv = transcode_command(ffmpeg, source, destination, height=height, crf=crf,
                             rate=rate, audio_kbps=audio_kbps, preset=preset,
                             threads=limits.threads(CORES.get()), max_bytes=budget)
    started = time.monotonic()
    code, errors = run_command(argv, workdir=workdir, timeout=timeout, limits=limits)
    if code != 0 or not destination.exists():
        raise TaskError(f"ffmpeg failed ({code}): {errors[:500] or 'no message'}")
    out = destination.read_bytes()
    if not out:
        raise TaskError("ffmpeg produced an empty file")
    meta = {"height": height, "rate": rate, "crf": crf, "input_bytes": size,
            "bytes": len(out), "seconds": round(time.monotonic() - started, 3)}
    return meta, out


# -------------------------------------------------------------------- vocab_count
_TOKENIZERS: "OrderedDict[str, Any]" = OrderedDict()
_TOKENIZERS_LOCK = threading.Lock()
_PIECE_CHARS = 1 << 16


def _tokenizer(raw: bytes, digest: str):
    """Parse a tokenizer.json once per content; the last two are kept."""
    with _TOKENIZERS_LOCK:
        if digest in _TOKENIZERS:
            _TOKENIZERS.move_to_end(digest)
            return _TOKENIZERS[digest]
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise TaskError("the tokenizers package is not installed on this worker") from None
    try:
        tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    except Exception as error:
        raise Invalid(f"tokenizer.json does not load: {str(error)[:200]}") from None
    with _TOKENIZERS_LOCK:
        _TOKENIZERS[digest] = tokenizer
        while len(_TOKENIZERS) > 2:
            _TOKENIZERS.popitem(last=False)
    return tokenizer


def split_pieces(text: str, size: int = _PIECE_CHARS) -> List[str]:
    """A block cut into pieces for one parallel batch encode, here and in
    ``scripts/build_vocabulary.py``: after a line break that is followed by visible
    text, so no pre-tokenizer word (or run of blank lines) is split."""
    pieces = []
    start = 0
    while len(text) - start > size:
        cut = start + size
        while cut < len(text) and not (text[cut - 1] == "\n" and not text[cut].isspace()):
            cut += 1
        pieces.append(text[start:cut])
        start = cut
    if start < len(text):
        pieces.append(text[start:])
    return pieces


#: Texts one ``vocab_count`` task may carry (their lengths travel in the header).
MAX_SEGMENTS = 2048


def pack_vocab_count(tokenizer_json: bytes, text, *, add_special_tokens: bool = True
                     ) -> Tuple[dict, bytes]:
    """The (params, body) for a ``vocab_count`` task.

    ``text`` is one string, or a list of strings that are cut and encoded separately
    (``segments``), as the corpus script cuts each block it reads. ``add_special_tokens``
    False encodes as a ``transformers`` tokenizer called with
    ``add_special_tokens=False`` does; it is sent only when False, so a worker that
    predates it still takes the default.
    """
    tokenizer_json = bytes(tokenizer_json)
    params = {"tokenizer_bytes": len(tokenizer_json),
              "tokenizer_sha256": hashlib.sha256(tokenizer_json).hexdigest()}
    if isinstance(text, str):
        payload = text.encode("utf-8")
    else:
        parts = [part.encode("utf-8") for part in text]
        if len(parts) > MAX_SEGMENTS:
            raise ValueError(f"{len(parts)} texts in one task; at most {MAX_SEGMENTS}")
        params["segments"] = [len(part) for part in parts]
        payload = b"".join(parts)
    if not add_special_tokens:
        params["add_special_tokens"] = False
    return params, tokenizer_json + payload


def unpack_counts(body: bytes) -> Dict[int, int]:
    """The token counts a ``vocab_count`` result's body carries, as
    ``{token id: count}``."""
    data = json.loads(body.decode("utf-8"))
    return {int(i): int(c) for i, c in data["counts"]}


@register("vocab_count", deterministic=True, needs={"tokenizers": True})
def vocab_count(params: dict, body: bytes, workdir: Path, limits: Limits
                ) -> Tuple[dict, bytes]:
    """The ``vocab_count`` kind: count the tokens a shipped ``tokenizer.json`` makes of
    shipped text. The body is the tokenizer's bytes (checked against its sha256 when one
    is given) then the text, cut into ``segments`` (byte lengths) that are each encoded
    on their own. Pieces are encoded 16 at a time, checking for a cancel between
    batches. The counts are returned sorted by token id, so two devices give
    byte-identical bodies."""
    if not body:
        raise Invalid("vocab_count needs a body: tokenizer.json followed by the text")
    p = Params(params)
    size = p.integer("tokenizer_bytes", 1, len(body))
    expected = p.text("tokenizer_sha256", 64, pattern=r"[0-9a-f]{64}")
    segments = p.integers("segments", 0, len(body), MAX_SEGMENTS)
    special = p.flag("add_special_tokens", True)
    p.done()
    raw, text_bytes = body[:size], body[size:]
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise Invalid("tokenizer.json does not match its sha256")
    if segments is None:
        segments = [len(text_bytes)]
    elif sum(segments) != len(text_bytes):
        raise Invalid(f"segments add up to {sum(segments):,} bytes; the text is "
                      f"{len(text_bytes):,}")
    tokenizer = _tokenizer(raw, digest)
    texts, offset = [], 0
    for length in segments:
        texts.append(text_bytes[offset:offset + length].decode("utf-8", errors="replace"))
        offset += length
    counts: Dict[int, int] = {}
    pieces = [piece for text in texts for piece in split_pieces(text)]
    cancel = CANCEL.get()
    for start in range(0, len(pieces), 16):
        if cancel is not None and cancel.is_set():
            raise Cancelled("cancelled")
        for encoding in tokenizer.encode_batch(pieces[start:start + 16],
                                               add_special_tokens=special):
            for token in encoding.ids:
                counts[token] = counts.get(token, 0) + 1
    ordered = sorted(counts.items())
    out = json.dumps({"counts": ordered}, separators=(",", ":")).encode("utf-8")
    meta = {"tokens": sum(counts.values()), "distinct": len(counts),
            "vocab_size": tokenizer.get_vocab_size(),
            "chars": sum(len(text) for text in texts), "segments": len(texts),
            "tokenizer_sha256": digest}
    return meta, out


# ------------------------------------------------------------ hosted models
# The two kinds below compute with a language model the worker's owner chose to host.
# Parameter checking is here, with every other kind's; loading, the wire format and
# the arithmetic are in ``models.py``, which imports torch and the brain's model code
# only when a model is first loaded.
_MODEL_NAME = r"[A-Za-z0-9][A-Za-z0-9._/:@+=-]{0,511}"
_DIGEST = r"[0-9a-f]{64}"


def _model_needs(params: dict) -> Dict[str, Any]:
    needs: Dict[str, Any] = {}
    model = params.get("model")
    if isinstance(model, str) and model:
        needs["model"] = model
    if params.get("device") == "gpu":
        needs["gpu"] = True
    return needs


def _model_params(p: Params, limits: Limits) -> Tuple[str, str, str, str]:
    """Which model, how stored, where, and the vocabulary the caller expects — checked,
    including that this worker's owner allowed the model, before anything is loaded."""
    from . import models

    model = p.text("model", 512, pattern=_MODEL_NAME)
    if model is None:
        raise Invalid("model is required")
    quantize = p.choice("quantize", models.QUANTIZE, "none")
    placement = p.choice("device", models.PLACEMENTS, "auto")
    fingerprint = p.text("tokenizer", 64, pattern=_DIGEST)
    if fingerprint is None:
        raise Invalid("tokenizer (the vocabulary fingerprint the caller expects) is required")
    if model not in limits.models:
        # Not permanent: another device's owner may have allowed it.
        raise TaskError(f"the owner has not allowed hosting {model!r}")
    return model, quantize, placement, fingerprint


def _load(model: str, quantize: str, placement: str, limits: Limits):
    """The model loaded on this worker — once; later tasks reuse it."""
    from . import models

    host = MODELS.get()
    if host is None:
        raise TaskError("this worker has no model host")
    return host.get(model, quantize, models.placement(placement, limits))


@register("teacher_targets", needs={"hosting": True}, needs_for=_model_needs)
def teacher_targets(params: dict, body: bytes, workdir: Path, limits: Limits
                    ) -> Tuple[dict, bytes]:
    """Student ids ``[rows, length]`` in, the teacher's top-``k`` out.

    Body: an optional sub-vocabulary JSON (``subvocab_bytes`` long, checked against
    ``subvocab_sha256``) followed by the ids as little-endian int32. Result: indices as
    int32 then probabilities as float16, both ``[rows, length, k]``.
    """
    from . import models

    p = Params(params)
    k = p.integer("k", 1, 4096, 64)
    temperature = p.number("temperature", 0.05, 100.0, 2.0)
    rows = p.integer("rows", 1, 4096)
    length = p.integer("length", 1, models.MAX_TOKENS)
    sub_bytes = p.integer("subvocab_bytes", 0, max(0, len(body)), 0)
    sub_digest = p.text("subvocab_sha256", 64, pattern=_DIGEST)
    model, quantize, placement, fingerprint = _model_params(p, limits)
    p.done()
    if rows * length > models.MAX_TOKENS:
        raise Invalid(f"{rows} x {length} tokens exceeds {models.MAX_TOKENS:,} per task")
    if len(body) != sub_bytes + 4 * rows * length:
        raise Invalid(f"body is {len(body):,} bytes; expected {sub_bytes:,} + "
                      f"4 x {rows} x {length}")
    if bool(sub_bytes) != bool(sub_digest):
        raise Invalid("subvocab_bytes and subvocab_sha256 come together")
    raw = body[:sub_bytes]
    if raw and hashlib.sha256(raw).hexdigest() != sub_digest:
        raise Invalid("the sub-vocabulary does not match its sha256")
    hosted = _load(model, quantize, placement, limits)
    return models.serve_targets(hosted, body[sub_bytes:], rows, length, k, temperature,
                                fingerprint, raw, sub_digest)


@register("release_models", needs={"hosting": True})
def release_models(params: dict, body: bytes, workdir: Path, limits: Limits) -> Tuple[dict, bytes]:
    """Let every hosted model go and free the card they held (the morning, before the senses
    take the card back: ``brain/night_teacher.py``). No parameters; answers the names let go."""
    Params(params).done()
    host = MODELS.get()
    return {"released": host.release() if host is not None else []}, b""


@register("generate", needs={"hosting": True}, needs_for=_model_needs)
def generate(params: dict, body: bytes, workdir: Path, limits: Limits
             ) -> Tuple[dict, bytes]:
    """A prompt as ids ``[rows, length]`` (little-endian int32) in, UTF-8 JSON
    ``{"texts": [...]}`` out."""
    from . import models

    p = Params(params)
    rows = p.integer("rows", 1, 16)
    length = p.integer("length", 1, 1 << 16)
    max_new_tokens = p.integer("max_new_tokens", 1, 4096, 128)
    greedy = p.flag("greedy", False)
    temperature = p.number("temperature", 0.0, 10.0, 0.7)
    top_p = p.number("top_p", 0.0, 1.0, 0.9)
    model, quantize, placement, fingerprint = _model_params(p, limits)
    p.done()
    if len(body) != 4 * rows * length:
        raise Invalid(f"body is {len(body):,} bytes; expected 4 x {rows} x {length}")
    if not greedy and (temperature <= 0.0 or top_p <= 0.0):
        raise Invalid("sampling needs a positive temperature and top_p")
    hosted = _load(model, quantize, placement, limits)
    return models.serve_generate(hosted, body, rows, length, fingerprint,
                                 max_new_tokens=max_new_tokens, greedy=greedy,
                                 temperature=temperature, top_p=top_p)


# --------------------------------------------------------------- aux brains
# A small model the device's owner runs there (llama.cpp, Ollama) and declared by name
# (``--aux NAME=...``). The relay, its loopback check and its bounds are in ``auxbrain.py``.
_AUX_NAME = r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}"


def _aux_needs(params: dict) -> Dict[str, Any]:
    name = params.get("aux")
    return {"aux": name} if isinstance(name, str) and name else {}


@register("complete", needs={"aux": True}, needs_for=_aux_needs)
def complete(params: dict, body: bytes, workdir: Path, limits: Limits
             ) -> Tuple[dict, bytes]:
    """A prompt as UTF-8 in the body, the aux brain's continuation as UTF-8 out."""
    from . import auxbrain as aux

    p = Params(params)
    name = p.text("aux", 32, pattern=_AUX_NAME)
    max_new_tokens = p.integer("max_new_tokens", 1, 4096, 128)
    temperature = p.number("temperature", 0.0, 2.0, 0.4)
    top_p = p.number("top_p", 0.0, 1.0, 0.9)
    stop = p.texts("stop", aux.MAX_STOPS, 64)
    p.done()
    if name is None:
        raise Invalid("aux (the name of an aux brain this worker's owner declared) is "
                      "required")
    if name not in limits.aux:
        raise Invalid(f"no aux brain named {name!r} on this worker")
    brains = AUX.get()
    if brains is None or name not in brains:
        raise Invalid(f"no aux brain named {name!r} on this worker")
    if not body:
        raise Invalid("complete needs a prompt as its body")
    brain = brains.get(name)
    if len(body) > brain.max_prompt_bytes:
        raise Invalid(f"prompt of {len(body):,} bytes exceeds this aux brain's "
                      f"{brain.max_prompt_bytes:,}")
    try:
        prompt = body.decode("utf-8")
    except UnicodeDecodeError:
        raise Invalid("the prompt is not UTF-8") from None
    text, meta = brain.complete(prompt, max_new_tokens=max_new_tokens,
                                temperature=temperature, top_p=top_p, stop=stop,
                                threads=limits.threads(CORES.get()), cancel=CANCEL.get())
    return meta, text.encode("utf-8")
