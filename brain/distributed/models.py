"""Hosting a language model on a worker: loaded once, kept, and asked for two things.

``teacher_targets`` (the brain's teacher on another machine) and ``generate`` (a voice
or consultant) are checked in ``tasks.py`` like every other kind. This module is what
they call once the parameters are known to be sound: the model cache, the arithmetic,
and the wire format both ends use.

**Who may host what.** Only a model the worker's owner named (``--models``), on a
device that can host one at all — torch and the brain package installed, which a phone
running this folder on its own does not have, so its ``hello`` never offers these
kinds. A GPU is used only if the owner also allowed GPU work (``--gpu``); otherwise the
model runs on the CPU, or the task is declined if the caller demanded a GPU.

**Loaded once.** ``ModelHost`` keeps the last few models (by name, quantization and
placement) for the life of the worker process, across reconnects: loading a 9B model
takes longer than hundreds of text steps' worth of targets. Two tasks that want the same
model at once wait for one load.

**Identity, not size.** Every request carries the fingerprint of the vocabulary the
caller will read the answer in (``brain.teacher.vocabulary_fingerprint``: a hash of the
``(token, id)`` pairs). The hosted model's tokenizer must have the same fingerprint, or
the task is refused — top-k indices from another vocabulary would pull every id of the
brain toward some other token's probability, silently. A brain that speaks a
sub-vocabulary ships the cut with the request (kept ids and their fingerprint, a few
hundred kilobytes, parsed once per sha256); it must also match this tokenizer.

**Wire format.** Little-endian throughout. Request ids are int32 ``[rows, length]``.
``teacher_targets`` answers indices as int32 then probabilities as float16, each
``[rows, length, k]``: 6 bytes per kept token, 15.7 MB for a full-size text step of
10 x 4,096 tokens at k = 64. ``generate`` answers UTF-8 JSON ``{"texts": [...]}``.

Only the standard library is imported here at module level. torch and the brain's
model code (``brain.teacher``, ``brain.core``, ``brain.data.subvocab``) are imported
when a model is first loaded or a result decoded.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .tasks import Invalid, TaskError

QUANTIZE = ("none", "4bit", "8bit")
PLACEMENTS = ("auto", "cpu", "gpu")
#: Tokens (rows x length) one task may carry: 4M ids is 16 MB in and ~25 MB out at k=64.
MAX_TOKENS = 1 << 22
#: The marker a caller looks for to tell "this model speaks another vocabulary" (which
#: retrying will not fix) from "this device is unavailable" (which it may).
MISMATCH = "vocabulary mismatch"


def _require_little_endian() -> None:
    if sys.byteorder != "little":
        raise TaskError("this worker is big-endian; the wire format is little-endian")


# ------------------------------------------------------------------ the cache
@dataclass
class Hosted:
    """A loaded model and what is known about it."""

    name: str
    quantize: str
    placement: str
    core: Any
    tokenizer: Any
    fingerprint: str
    vocab_size: int
    quantization: str = "none"
    description: str = ""
    loaded_seconds: float = 0.0
    subvocabs: "OrderedDict[str, Any]" = field(default_factory=OrderedDict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def report(self) -> dict:
        """What a result says about the model that made it: name, vocabulary
        fingerprint and size, quantization, description and placement. Copied into
        every answer's meta."""
        return {"model": self.name, "fingerprint": self.fingerprint,
                "vocab_size": self.vocab_size, "quantization": self.quantization,
                "describe": self.description, "placement": self.placement}


def placement(requested: str, limits) -> str:
    """Where a model runs on this worker: ``cuda`` only if the owner allowed GPU work
    and there is a GPU; ``gpu`` demanded where that is not so is declined."""
    try:
        import torch
    except ImportError:
        raise TaskError("torch is not installed on this worker") from None
    gpu = bool(limits.gpu) and torch.cuda.is_available()
    if requested == "gpu":
        if not limits.gpu:
            raise TaskError("the owner has not allowed GPU work")
        if not gpu:
            raise TaskError("no GPU")
        return "cuda"
    if requested == "auto" and gpu:
        return "cuda"
    return "cpu"


def load_model(name: str, quantize: str, device: str) -> Hosted:
    """Build the core through the same path a local teacher uses
    (``brain.teacher.build_named_core``), frozen, and fingerprint its vocabulary."""
    try:
        import torch  # noqa: F401
        from brain.teacher import build_named_core, vocabulary_fingerprint
    except ImportError as error:
        raise TaskError(f"cannot host models on this worker: {error}") from None
    started = time.monotonic()
    try:
        core = build_named_core(name, quantize=quantize, device=device)
    except FileNotFoundError as error:
        raise TaskError(f"{name}: {error}") from None
    except Exception as error:
        raise TaskError(f"{name} did not load: {type(error).__name__}: "
                        f"{str(error)[:300]}") from None
    fingerprint = vocabulary_fingerprint(core.tokenizer)
    if fingerprint is None:
        raise TaskError(f"{name}: its vocabulary cannot be read, so it cannot be shown "
                        f"to be the caller's")
    describe = getattr(core, "describe", None)
    return Hosted(
        name=name, quantize=quantize, placement=device, core=core,
        tokenizer=core.tokenizer, fingerprint=fingerprint,
        vocab_size=int(core.tokenizer.vocab_size),
        quantization=str(getattr(core, "quantization", "none")),
        description=describe() if callable(describe) else "",
        loaded_seconds=round(time.monotonic() - started, 3),
    )


class ModelHost:
    """The worker's models, by (name, quantization, placement), least recently used
    first out once more than ``capacity`` are held. ``idle_release`` seconds after the last
    task asked for one (0: never) they are all let go (``release_idle``): a teacher hosted by
    night on a card the senses hold by day frees it in the morning even if nobody says so;
    the life says so first (``release``, the ``release_models`` task)."""

    def __init__(self, capacity: int = 2,
                 loader: Optional[Callable[[str, str, str], Hosted]] = None,
                 idle_release: float = 0.0, clock: Callable[[], float] = time.monotonic):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._loader = loader or load_model
        self._models: "OrderedDict[Tuple[str, str, str], Hosted]" = OrderedDict()
        self._lock = threading.Lock()
        self.idle_release = max(float(idle_release or 0.0), 0.0)
        self.clock = clock
        self.last_used = clock()
        self.releases = 0
        #: Per model being asked for: its gate (one load at a time) and how many asks hold
        #: or wait on it. Dropped when the last of them is done, loaded or failed.
        self._loading: Dict[Tuple[str, str, str], list] = {}
        self.loads = 0

    def __contains__(self, key) -> bool:
        with self._lock:
            return tuple(key) in self._models

    def names(self) -> List[str]:
        """The names of the models held now, least recently used first."""
        with self._lock:
            return [key[0] for key in self._models]

    def get(self, name: str, quantize: str, device: str) -> Hosted:
        """The model for ``(name, quantize, device)``, loaded on first use and kept. Two
        tasks that want a model not yet held wait for one load (a lock per key, taken
        outside the cache's lock so other models stay usable meanwhile); the least
        recently used is dropped once more than ``capacity`` are held. A load that fails
        raises ``TaskError`` and leaves nothing cached; the next ask waiting on it (or one
        arriving meanwhile, which waits on the same gate) loads once. The gate goes when
        no ask holds or waits on it."""
        key = (name, quantize, device)
        with self._lock:
            self.last_used = self.clock()
            found = self._models.get(key)
            if found is not None:
                self._models.move_to_end(key)
                return found
            gate = self._loading.setdefault(key, [threading.Lock(), 0])
            gate[1] += 1
        try:
            with gate[0]:
                with self._lock:
                    found = self._models.get(key)
                    if found is not None:
                        return found
                hosted = self._loader(name, quantize, device)
                with self._lock:
                    self._models[key] = hosted
                    self.loads += 1
                    while len(self._models) > self.capacity:
                        self._models.popitem(last=False)
                return hosted
        finally:
            with self._lock:
                gate[1] -= 1
                if gate[1] == 0 and self._loading.get(key) is gate:
                    del self._loading[key]

    def release(self) -> List[str]:
        """Let every model go, and the card's memory with them (the morning: the senses take the
        card back). Returns their names. A model asked for again is loaded again."""
        with self._lock:
            names = [key[0] for key in self._models]
            self._models.clear()
            if names:
                self.releases += 1
        if names and "torch" in sys.modules:
            import gc

            gc.collect()
            torch = sys.modules["torch"]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return names

    def release_idle(self) -> List[str]:
        """``release`` when no task has asked for a model for ``idle_release`` seconds."""
        with self._lock:
            due = bool(self.idle_release and self._models and not self._loading
                       and self.clock() - self.last_used >= self.idle_release)
        return self.release() if due else []


# --------------------------------------------------------------- wire format
def _ids_bytes(tokens) -> bytes:
    import torch

    _require_little_endian()
    return tokens.detach().to("cpu", torch.int32).contiguous().numpy().tobytes()


def _ids_tensor(raw: bytes, rows: int, length: int):
    import torch

    _require_little_endian()
    if len(raw) != 4 * rows * length:
        raise Invalid("ids do not fill rows x length")
    return torch.frombuffer(bytearray(raw), dtype=torch.int32).view(rows, length).long()


def subvocab_payload(subvocab) -> bytes:
    """What of a sub-vocabulary a worker needs: the kept ids and their fingerprint."""
    return json.dumps({
        "teacher": subvocab.teacher, "teacher_vocab_size": subvocab.teacher_vocab_size,
        "kept": list(subvocab.kept), "fingerprint": subvocab.fingerprint,
    }, separators=(",", ":")).encode("utf-8")


def pack_targets_request(tokens, *, model: str, fingerprint: str, k: int,
                         temperature: float, quantize: str = "none",
                         placement: str = "auto", subvocab: Optional[bytes] = None
                         ) -> Tuple[dict, bytes]:
    """The (params, body) of a ``teacher_targets`` task for ``tokens`` ``[B, L]``."""
    rows, length = int(tokens.shape[0]), int(tokens.shape[1])
    params = {"model": model, "quantize": quantize, "device": placement, "k": int(k),
              "temperature": float(temperature), "tokenizer": fingerprint,
              "rows": rows, "length": length}
    head = b""
    if subvocab:
        head = bytes(subvocab)
        params["subvocab_bytes"] = len(head)
        params["subvocab_sha256"] = hashlib.sha256(head).hexdigest()
    return params, head + _ids_bytes(tokens)


def unpack_targets(meta: dict, body: bytes) -> dict:
    """A ``teacher_targets`` result as ``LanguageTeacher.targets`` returns it (on CPU)."""
    import torch

    _require_little_endian()
    rows, length, k = int(meta["rows"]), int(meta["length"]), int(meta["k"])
    count = rows * length * k
    if len(body) != 6 * count:
        raise ValueError(f"targets body is {len(body):,} bytes; expected {6 * count:,}")
    data = bytearray(body)
    indices = torch.frombuffer(data, dtype=torch.int32, count=count).view(rows, length, k)
    probabilities = torch.frombuffer(data, dtype=torch.float16, count=count,
                                     offset=4 * count).view(rows, length, k)
    out = {"indices": indices.long(), "probabilities": probabilities.float(),
           "temperature": float(meta["temperature"])}
    if meta.get("dropped_mass") is not None:
        out["dropped_mass"] = float(meta["dropped_mass"])
    return out


def pack_generate_request(input_ids, *, model: str, fingerprint: str,
                          max_new_tokens: int, greedy: bool, temperature: float,
                          top_p: float, quantize: str = "none", placement: str = "auto"
                          ) -> Tuple[dict, bytes]:
    """The (params, body) of a ``generate`` task for ``input_ids`` (``[L]`` or
    ``[B, L]``), the counterpart of ``pack_targets_request``."""
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    params = {"model": model, "quantize": quantize, "device": placement,
              "tokenizer": fingerprint, "rows": int(input_ids.shape[0]),
              "length": int(input_ids.shape[1]), "max_new_tokens": int(max_new_tokens),
              "greedy": bool(greedy), "temperature": float(temperature),
              "top_p": float(top_p)}
    return params, _ids_bytes(input_ids)


def unpack_texts(body: bytes) -> List[str]:
    """A ``generate`` result's texts, one per row; ``ValueError`` when the body is not a
    list of strings."""
    texts = json.loads(body.decode("utf-8")).get("texts")
    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        raise ValueError("generate result is not a list of texts")
    return texts


# ---------------------------------------------------------------- serving
def _check_vocabulary(hosted: Hosted, fingerprint: str) -> None:
    if fingerprint != hosted.fingerprint:
        raise TaskError(
            f"{MISMATCH}: {hosted.name} here speaks vocabulary {hosted.fingerprint[:12]}, "
            f"the caller reads {fingerprint[:12]}; its indices would name other tokens",
            permanent=True)


def _subvocabulary(hosted: Hosted, raw: bytes, digest: str):
    """The shipped cut, parsed once per sha256 and checked against this tokenizer."""
    with hosted.lock:
        if digest in hosted.subvocabs:
            hosted.subvocabs.move_to_end(digest)
            return hosted.subvocabs[digest]
    from brain.data.subvocab import SubVocabulary

    try:
        record = json.loads(raw.decode("utf-8"))
        cut = SubVocabulary(
            teacher=str(record.get("teacher", "")),
            teacher_vocab_size=int(record["teacher_vocab_size"]),
            kept=[int(i) for i in record["kept"]],
            fingerprint=record.get("fingerprint"),
        )
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise Invalid(f"the sub-vocabulary does not parse: {str(error)[:200]}") from None
    if cut.fingerprint is None or not cut.matches(hosted.tokenizer):
        raise TaskError(f"{MISMATCH}: the sub-vocabulary was not cut from {hosted.name}'s "
                        f"tokenizer", permanent=True)
    with hosted.lock:
        hosted.subvocabs[digest] = cut
        while len(hosted.subvocabs) > 4:
            hosted.subvocabs.popitem(last=False)
    return cut


def serve_targets(hosted: Hosted, ids: bytes, rows: int, length: int, k: int,
                  temperature: float, fingerprint: str, subvocab_raw: bytes = b"",
                  subvocab_digest: Optional[str] = None) -> Tuple[dict, bytes]:
    """Run a ``teacher_targets`` task on the worker: check the caller's vocabulary (and
    the sub-vocabulary cut, when one is shipped) against the hosted tokenizer, then return
    the top-``k`` targets as (meta, body) in the wire format the module docstring
    describes. Ids outside the vocabulary are refused as ``Invalid``."""
    import torch
    from brain.teacher import top_k_targets

    _check_vocabulary(hosted, fingerprint)
    cut = _subvocabulary(hosted, subvocab_raw, subvocab_digest) if subvocab_raw else None
    tokens = _ids_tensor(ids, rows, length)
    width = cut.size if cut is not None else hosted.vocab_size
    if int(tokens.min()) < 0 or int(tokens.max()) >= width:
        raise Invalid(f"ids outside the {width}-token vocabulary")
    started = time.monotonic()
    out = top_k_targets(hosted.core, hosted.tokenizer, tokens, k, temperature, cut)
    indices = out["indices"].to("cpu", torch.int32).contiguous()
    probabilities = out["probabilities"].to("cpu", torch.float16).contiguous()
    meta = {**hosted.report(), "rows": rows, "length": length,
            "k": int(indices.shape[-1]), "temperature": float(out["temperature"]),
            "dropped_mass": out.get("dropped_mass"), "width": width,
            "compute_seconds": round(time.monotonic() - started, 4)}
    return meta, indices.numpy().tobytes() + probabilities.numpy().tobytes()


def serve_generate(hosted: Hosted, ids: bytes, rows: int, length: int, fingerprint: str,
                   *, max_new_tokens: int, greedy: bool, temperature: float, top_p: float
                   ) -> Tuple[dict, bytes]:
    """Run a ``generate`` task on the worker: check the caller's vocabulary, generate
    ``max_new_tokens`` per row, and return (meta, body) with the texts as UTF-8 JSON.
    Greedy decoding ignores ``temperature`` and ``top_p``."""
    import torch

    _check_vocabulary(hosted, fingerprint)
    tokens = _ids_tensor(ids, rows, length)
    if int(tokens.min()) < 0 or int(tokens.max()) >= hosted.vocab_size:
        raise Invalid(f"ids outside the {hosted.vocab_size}-token vocabulary")
    started = time.monotonic()
    with torch.no_grad():
        texts = hosted.core.generate_text(
            input_ids=tokens.to(hosted.core.device), max_new_tokens=max_new_tokens,
            greedy=greedy, temperature=temperature if not greedy else 1.0,
            top_p=top_p if not greedy else 1.0)
    meta = {**hosted.report(), "rows": rows,
            "compute_seconds": round(time.monotonic() - started, 4)}
    return meta, json.dumps({"texts": [str(t) for t in texts]}).encode("utf-8")
