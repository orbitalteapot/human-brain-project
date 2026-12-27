"""Where a borrowed sense's frozen features come from.

The owner's rule: nothing that is not trained runs on the coordinator. DINOv2 and
Whisper run on the feature hosts, and the coordinator holds only their specs and their
weights' fingerprints. Two sources implement that, with one interface the trainer, the
conversation and ``Brain.encode`` call:

``HostFeatures``   the feature hosts (``brain.regionparallel.features.FeaturePool``):
                   media windows by id, read from each host's own corpus copy;
                   raw input (a camera, a microphone, an utterance) sent as it is.
                   In training, with no host serving an encoder, the step **pauses**
                   and says so once; it resumes when one joins. In conversation the
                   sense is simply unavailable, and the being is told so.
``LocalFeatures``  this machine runs the encoders — only when its owner passed
                   ``--encode-on-coordinator`` (a single-machine setup). It is the only
                   place on the coordinator a frozen encoder is ever built.

``encode(modality, raw, long=False, wait=False)`` is what ``Brain.encode`` / ``hear`` call
for raw input; ``submit(batch)`` / ``collect(ticket)`` / ``media(batch)`` give a media
batch's features as ``{"vision": {"patches", "cls"}, "hearing": {"frames"}}`` with
``[B, L, ...]`` tensors; ``digests()`` / ``expect(digests)`` carry the encoders'
fingerprints between a checkpoint and the hosts.
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Tuple

import torch

from . import frozen

Features = Dict[str, Dict[str, torch.Tensor]]


def describe_choice(encode_here: bool, hosts: bool) -> str:
    """Where a run's frozen encoders run, in one line — what preflight and train say."""
    if encode_here and hosts:
        return ("feature hosts, and this machine when none serves an encoder "
                "(--encode-on-coordinator)")
    if encode_here:
        return "this machine (--encode-on-coordinator): DINOv2 and Whisper run beside the core"
    return ("feature hosts only: with none serving an encoder training pauses until one "
            "does; this machine never runs a frozen encoder")


class FrameMemo:
    """The vision encoder's features of frames it was just asked for, by the frames' bytes.

    DINOv2 sees each frame of a window alone, so a frame's features do not depend on the
    window it came in. A live tick's window holds the newest frame and the seven before it,
    which the last tick's window held too; a relived stretch's windows share their frames
    the same way. Without this every frame went to the hosts eight times — at 448 px, 9.6 MB
    and 5.8 TFLOP (DINOv2-L) a tick where one new frame is 1.2 MB and 0.72. Exact: a frame
    is remembered by all of its bytes as they would go to the encoder, and only its own
    features are kept (the most recent ``capacity`` frames: ~70 MB at DINOv2-L's width)."""

    def __init__(self, capacity: int = 512):
        self.capacity = max(1, int(capacity))
        self.kept: "OrderedDict[bytes, Dict[str, torch.Tensor]]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(frame: torch.Tensor) -> bytes:
        """A frame's identity: a hash of all of its bytes, and its dtype."""
        data = frame.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        return hashlib.blake2b(memoryview(data.numpy()), digest_size=16).digest() + \
            str(frame.dtype).encode()

    def encode(self, video: torch.Tensor, ask: Callable[[torch.Tensor], Optional[Dict[str, torch.Tensor]]]
               ) -> Optional[Dict[str, torch.Tensor]]:
        """``video [..., T, 3, H, W]`` as the encoder would give it (``patches [..., T, P, D]``,
        ``cls [..., T, D]``), asking ``ask`` (``[1, n, 3, H, W]`` → features) only for the
        frames not remembered; None when ``ask`` gives nothing (no host now)."""
        lead = video.shape[:-3]
        flat = video.reshape(-1, *video.shape[-3:])
        keys = [self.key(frame) for frame in flat]
        missing: Dict[bytes, int] = {}
        for index, key in enumerate(keys):
            if key not in self.kept and key not in missing:
                missing[key] = index
        self.hits += len(keys) - len(missing)
        self.misses += len(missing)
        fresh: Dict[bytes, Dict[str, torch.Tensor]] = {}
        if missing:
            rows = list(missing.values())
            got = ask(flat[rows].reshape(1, len(rows), *flat.shape[1:]))
            if got is None:
                return None
            for slot, key in enumerate(missing):
                fresh[key] = {name: value.reshape(len(rows), *value.shape[2:])[slot].detach().cpu().clone()
                              for name, value in got.items()}
        parts = []
        for key in keys:
            features = fresh.get(key) or self.kept[key]
            parts.append(features)
        for key, features in fresh.items():
            self.kept[key] = features
        for key in keys:
            if key in self.kept:
                self.kept.move_to_end(key)
        while len(self.kept) > self.capacity:
            self.kept.popitem(last=False)
        return {name: torch.stack([part[name] for part in parts]).reshape(*lead, *parts[0][name].shape)
                for name in parts[0]}


def _frames(modality: str, raw: torch.Tensor) -> bool:
    """Whether ``raw`` is a vision window ``[B, T, 3, H, W]`` (what ``FrameMemo`` takes)."""
    return modality == frozen.VISION and raw.dim() == 5


class LocalFeatures:
    """The frozen encoders on this machine — the owner's explicit choice only."""

    where = "this machine"

    def __init__(self, specs: Dict[str, dict], device="cpu", chunk: int = 32):
        self.specs = dict(specs)
        self.device = torch.device(device)
        self.chunk = max(1, int(chunk))
        self.encoders: Dict[str, object] = {}
        self.memo = FrameMemo()

    def encoder(self, modality: str):
        """The frozen encoder for ``modality``, built here the first time it is asked for."""
        if modality not in self.encoders:
            self.encoders[modality] = frozen.build_encoder(self.specs[modality], self.device)
        return self.encoders[modality]

    def available(self, modality: str) -> bool:
        """Whether this machine can encode ``modality`` (it has a spec for it)."""
        return modality in self.specs

    def respecify(self, specs: Dict[str, dict], cfg=None) -> List[str]:
        """Encode with ``specs`` from now on (its scene grid grew, or the growth was taken
        back: ``brain/growth/ops.py``, ``sharpen``). Returns the encoders that changed."""
        changed = [n for n in set(specs) | set(self.specs)
                   if frozen.key(specs.get(n) or {}) != frozen.key(self.specs.get(n) or {})]
        self.specs = dict(specs)
        for name in changed:
            self.encoders.pop(name, None)
        if frozen.VISION in changed:
            self.memo = FrameMemo(self.memo.capacity)
        return changed

    def encode(self, modality: str, raw: torch.Tensor, long: bool = False,
               wait: bool = False) -> Optional[Dict[str, torch.Tensor]]:
        """Raw input's features, encoded here and returned on ``raw``'s device: hearing of any length
        window by window with ``long``, a vision window through the frame memo, anything else as the
        encoder gives it. ``wait`` is accepted for ``HostFeatures``' interface and changes nothing."""
        encoder = self.encoder(modality)
        if modality == frozen.HEARING and long:
            out = encoder.long(raw.reshape(-1, raw.shape[-1]))
        elif _frames(modality, raw):
            out = self.memo.encode(raw.detach().float(), encoder.features)
        else:
            out = encoder.features(raw)
        # A copy outside inference mode, on the caller's device: trainable layers take
        # it as input and autograd may keep it.
        return {k: v.to(raw.device).clone() for k, v in out.items()}

    def media(self, batch: dict) -> Features:
        """A media batch's features, ``[B, L, ...]``, encoded here in chunks of windows."""
        out: Features = {}
        for modality, key in ((frozen.VISION, "video"), (frozen.HEARING, "audio")):
            if modality not in self.specs:
                continue
            raw = batch[key]
            rows, length = raw.shape[:2]
            flat = raw.reshape(rows * length, *raw.shape[2:])
            encoder = self.encoder(modality)
            parts = [encoder.features(flat[i:i + self.chunk].to(self.device))
                     for i in range(0, flat.shape[0], self.chunk)]
            out[modality] = {name: torch.cat([p[name] for p in parts]).reshape(
                rows, length, *parts[0][name].shape[1:]) for name in parts[0]}
        return out

    def submit(self, batch: dict):
        """Nothing: there is no prefetch here, so ``media`` encodes a batch when it is asked."""
        return None              # nothing to prefetch: encoded when collected

    def collect(self, ticket) -> Features:
        """Never valid here: ``submit`` hands out no tickets."""
        raise RuntimeError("LocalFeatures has no tickets")

    def digests(self) -> Dict[str, str]:
        """The fingerprint of each encoder built so far, by sense."""
        return {name: encoder.digest() for name, encoder in self.encoders.items()}

    def expect(self, digests: Dict[str, str], log: Callable[[str], None] = print) -> None:
        """Check this machine's encoders against the fingerprints a checkpoint's senses were trained
        with, and log any that differ (they are still used)."""
        for name, digest in (digests or {}).items():
            if not digest or name not in self.specs:
                continue
            own = self.encoder(name).digest()
            if own != digest:
                log(f"!! The {name} encoder here ({own}) is not the one this brain grew up "
                    f"with ({digest}): its senses would see another world.")

    def describe(self) -> str:
        """Where its encoders run, in one line."""
        return describe_choice(True, False)


class HostFeatures:
    """The feature hosts, through a ``FeaturePool``; this machine encodes nothing."""

    where = "feature hosts"

    def __init__(self, pool, log: Callable[[str], None] = print, pause_after: float = 2.0):
        self.pool = pool
        self.log = log
        self.pause_after = pause_after
        self.paused: Optional[float] = None
        self.pauses = 0
        self.memo = FrameMemo()
        #: While the senses rest (``rest``): what the hosts served, and the fingerprints held.
        self.resting: Optional[Tuple[Dict[str, dict], Dict[str, str]]] = None

    @property
    def specs(self) -> Dict[str, dict]:
        """The encoder specs the hosts are asked to serve."""
        return self.pool.specs

    def rest(self) -> List[str]:
        """Its senses rest (the being asleep, its day relived): every host lets its encoders go and
        frees the card they held, for its teacher by night (``brain/night_teacher.py``), until
        ``wake``. The fingerprints its senses were trained with are kept. Returns what stopped."""
        if self.resting is not None:
            return []
        self.resting = (dict(self.pool.specs), dict(self.pool.reference))
        stopped = self.respecify({})
        self.log(f"[senses] resting for the night: the hosts let {', '.join(sorted(stopped)) or 'nothing'} go")
        return stopped

    def wake(self) -> List[str]:
        """Its senses back (before it wakes): every host serves its encoders again, held to the
        fingerprints they had. Returns what is served again."""
        if self.resting is None:
            return []
        specs, reference = self.resting
        self.resting = None
        served = self.respecify(specs)
        self.expect(reference, log=self.log)
        self.log(f"[senses] awake: the hosts serve {', '.join(sorted(served)) or 'nothing'} again")
        return served

    def available(self, modality: str) -> bool:
        """Whether a connected host serves ``modality`` now."""
        return self.pool.serving(modality)

    def respecify(self, specs: Dict[str, dict], cfg=None) -> List[str]:
        """The hosts serve ``specs`` from now on (``FeaturePool.respecify``)."""
        changed = self.pool.respecify(specs, cfg)
        if frozen.VISION in changed:
            self.memo = FrameMemo(self.memo.capacity)
        return changed

    # ------------------------------------------------------------- training
    def _waiting(self, what: str):
        """Pause (said once), and resume (said once), around a wait for features."""
        missing = self.pool.missing()
        if self.paused is None:
            self.paused = time.monotonic()
            self.pauses += 1
            here = getattr(self.pool, "local_device", None)
            missing = [m for m in missing if not here] or [
                name for name in self.pool.specs if not any(
                    name in w.encoders for w in self.pool.workers.values()
                    if w.ready and not w.gone)]
            reason = (f"no connected host serves {', '.join(missing)}" if missing
                      else "the feature hosts are behind")
            then = ("this machine encodes them after a short wait (--encode-on-coordinator)"
                    if here else "it resumes as soon as a host serves it (this machine does "
                    "not run frozen encoders without --encode-on-coordinator)")
            self.log(f"!! Training paused: {reason}. Waiting for {what}; {then}.")

    def _resumed(self) -> None:
        if self.paused is not None:
            self.log(f"Training resumed: features arrived after "
                     f"{time.monotonic() - self.paused:.0f} s.")
            self.paused = None

    def submit(self, batch: dict):
        """Ask the hosts for a media batch's features ahead of time; returns the ticket ``collect`` takes."""
        return self.pool.submit(batch)

    def collect(self, ticket) -> Features:
        """The features a ticket asked for. When they are slow to arrive, training says it is paused and
        waits for as long as it takes, and says when it resumes."""
        try:
            out = self.pool.collect(ticket, timeout=self.pause_after)
        except TimeoutError:
            self._waiting("this step's features")
            out = self.pool.collect(ticket)
        self._resumed()
        return out

    def media(self, batch: dict) -> Features:
        """A media batch's features from the hosts, waited for."""
        return self.collect(self.submit(batch))

    def encode(self, modality: str, raw: torch.Tensor, long: bool = False,
               wait: bool = False) -> Optional[Dict[str, torch.Tensor]]:
        """Raw input's features from a host. ``wait=False`` (conversation): None at
        once when no host serves the sense now. ``wait=True`` (training): pause."""
        tensor = raw.detach()
        if modality == frozen.HEARING:
            tensor = tensor.reshape(-1, tensor.shape[-1])
        tensor = tensor.to(torch.float16 if modality == frozen.VISION else torch.float32)
        if _frames(modality, tensor):
            # Only the frames it has not just seen go to a host (``FrameMemo``).
            out = self.memo.encode(tensor.cpu(), lambda part: self._ask(modality, part, wait))
        else:
            out = self._ask(modality, tensor, wait)
        if out is None:
            return None
        if modality == frozen.HEARING and not long:
            # A window's worth: the same positions a media window has.
            out = {"frames": out["frames"][:, : frozen.frames_per_window(self.specs[modality])]}
        return {k: v.to(raw.device) for k, v in out.items()}

    def _ask(self, modality: str, tensor: torch.Tensor, wait: bool):
        """Raw input's features from a host. Without ``wait`` it gives up after 30 seconds (or at once
        when no host serves the sense) and returns None; with ``wait`` it pauses training until a
        host answers."""
        if not wait:
            try:
                return self.pool.raw(modality, tensor, wait=False, timeout=30.0)
            except Exception:      # a host that left mid-request, or timed out
                return None
        try:
            out = self.pool.raw(modality, tensor, timeout=self.pause_after)
        except TimeoutError:
            self._waiting(f"{modality} features")
            out = self.pool.raw(modality, tensor)
        self._resumed()
        return out

    def digests(self) -> Dict[str, str]:
        """The fingerprints the hosts' encoders are held to, by sense."""
        return dict(self.pool.reference)

    def expect(self, digests: Dict[str, str], log: Callable[[str], None] = print) -> None:
        """The fingerprints this brain's senses were trained with: a host whose weights
        differ is refused from now on."""
        for name, digest in (digests or {}).items():
            if not digest:
                continue
            held = self.pool.reference.get(name)
            if held is not None and held != digest:
                log(f"!! The hosts' {name} encoder ({held}) is not the one this brain grew "
                    f"up with ({digest}); hosts with those weights are refused.")
                self.pool.reference[name] = digest
            else:
                self.pool.reference.setdefault(name, digest)

    def describe(self) -> str:
        """Where its encoders run, in one line."""
        return describe_choice(bool(getattr(self.pool, "local_device", None)), True)

    def lines(self) -> List[str]:
        """The pool's state as lines for a person to read: each host and what it serves."""
        return self.pool.describe()


def to_device(features: Optional[Features], device, dtype) -> Optional[Features]:
    """Every feature tensor moved to ``device`` and cast to ``dtype``; None stays None."""
    if features is None:
        return None
    return {modality: {name: value.to(device=device, dtype=dtype, non_blocking=True)
                       for name, value in parts.items()}
            for modality, parts in features.items()}


def window(features: Optional[Features], index: int) -> Optional[Features]:
    """One window of a media batch's features: ``[B, L, ...]`` → ``[B, ...]``."""
    if features is None:
        return None
    return {modality: {name: value[:, index] for name, value in parts.items()}
            for modality, parts in features.items()}


def synthetic_features(cfg, rows: int, length: int,
                       generator: Optional[torch.Generator] = None) -> Features:
    """Features of the right shape and kind (fp16, unit scale) for a media batch,
    without an encoder: what ``scripts/vram_probe.py`` measures the coordinator with
    (the encoders are on the hosts, so their memory is not this machine's)."""
    specs = frozen.specs_for(cfg)
    frames = cfg.video_frames

    def draw(*shape):
        return torch.randn(*shape, generator=generator).to(torch.float16)

    out: Features = {}
    if frozen.VISION in specs:       # only the senses the brain is made with
        vision = specs[frozen.VISION]
        side, width = frozen.grid_side(vision), frozen.feature_width(vision)
        out[frozen.VISION] = {"patches": draw(rows, length, frames, side * side, width),
                              "cls": draw(rows, length, frames, width)}
    if frozen.HEARING in specs:
        hearing = specs[frozen.HEARING]
        out[frozen.HEARING] = {"frames": draw(rows, length, frozen.frames_per_window(hearing),
                                              frozen.feature_width(hearing))}
    return out

