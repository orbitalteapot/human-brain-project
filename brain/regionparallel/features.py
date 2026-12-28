"""Frozen sense encoders served by many hosts: sharded, prefetched, re-sharded.

With the senses frozen (``encoders.py``), the network carries no gradient for them at
all. A host is a forward-only, stateless feature server: it is told which encoders to
serve, and then which windows to encode — each *shard* is one run of consecutive
windows of one file (a batch row's ``sequence_length`` windows) — reads them from its
own copy of the corpus, and returns their features in fp16. Frames never cross.

``FeaturePool`` is the coordinator's side:

* **Any host that can hold an encoder serves it** — GPU or CPU (slower). Each host
  measured its own throughput when it started; the pool keeps a number of shards in
  flight on each host proportional to it (``slots``), and once a host has returned
  shards, to the rate it actually delivered windows at. Fast hosts pull more.
* **Prefetch.** ``submit(batch)`` returns at once; ``stream(batches, depth)`` keeps
  ``depth`` batches submitted ahead of the one being trained on. A frozen encoder has
  no staleness, so its features can be computed as far ahead as memory allows, and the
  trainer waits only when the hosts together are slower than the step.
* **Hosts join and leave mid-run, and only throughput changes.** A host that connects
  is told to serve and starts taking shards; one that vanishes has its shards handed to
  the others (``resharded``); a shard running far longer than shards usually take is
  also sent to an idle host and the first answer wins; a host whose copy of a file
  differs is refused that shard and another host takes it.
* **A host's encoder must be the same function as everyone's.** Each reports its
  weights' fingerprint; a host that differs from the reference is not used.
* **Never a step without a sense.** If no host serves an encoder, the pool says so once
  and waits — training pauses until one joins. Only with ``local_device`` (the owner's
  ``--encode-on-coordinator``) does the coordinator encode a shard itself, after
  ``fallback_after`` seconds; otherwise it never builds a frozen encoder.
* **Raw input** — a live camera's frames, a microphone's sound, a speech-corpus
  utterance the coordinator's loader decoded — goes to a serving host as it is
  (``raw``) and comes back as features, the same function as a window from a host's
  own corpus copy.

``encode(window_ids) -> features`` is the interface the brain's senses call (the trainer
through ``brain/regions/sources.py``); ``metrics()`` reports bytes, waits, and each
host's share.
"""

from __future__ import annotations

import collections
import itertools
import json
import os
import statistics
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch

from . import wire
from .corpus import media_samples
from .encoders import build_encoder, spec_parameters
from .encoders import raw_only                                              # speaker
from .runner import RegionError

GIB = float(1 << 30)
HERE = "this machine"
#: What a host says it takes (``serving``'s ``takes``): frames as 8-bit pixels, a quarter of the
#: bytes of float32 and half of fp16, sent only where they are exact (``eight_bit``).
UINT8_FRAMES = "uint8-frames"
#: A live request not answered by any host within this many seconds is dropped (its late answer
#: no longer wanted by anyone); the moment it was for was perceived long before.
LIVE_EXPIRY = 10.0
#: Round trips of live requests kept per host for its latency (``FeaturePool.latency``).
LIVE_SAMPLES = 64


def eight_bit(frames: torch.Tensor) -> Optional[torch.Tensor]:
    """``frames`` as 8-bit pixels when that is exact (every value k/255, as a world's render or a
    camera's frame is after its ``/ 255``), else None. Exact means the host's ``/ 255`` gives back
    the very float32 values: nothing of the frame is lost by sending a quarter of the bytes."""
    if frames.dtype == torch.uint8:
        return frames
    if not frames.is_floating_point():
        return None
    values = frames.detach().to(torch.float32)
    pixels = (values * 255.0).round_().clamp_(0, 255)
    if not torch.equal(pixels / 255.0, values):
        return None
    return pixels.to(torch.uint8)


@dataclass(frozen=True)
class WindowId:
    """One window of a media file, as a host finds it in its own corpus copy."""

    path: str          # relative to the media root
    bytes: int         # the file's size: a different file under the same name is refused
    index: int         # window index within the file


def window_ids(batch: dict, root, length: Optional[int] = None) -> List[List[WindowId]]:
    """A media batch's windows, ``[rows][length]``."""
    length = int(length or batch["text"].shape[1])
    return [[WindowId(s["path"], s["bytes"], s["chunk"] * length + i) for i in range(length)]
            for s in media_samples(batch, root)]


@dataclass
class Shard:
    """A run of consecutive windows of one file for one encoder (or, with ``payload``, raw
    input the coordinator sent): where its features go in its ticket, which hosts it was
    sent to and when, which refused it, and its result or error."""

    id: str
    encoder: str
    path: str
    bytes: int
    start: int
    count: int
    ticket: "Ticket"
    slot: Tuple[int, int]                    # (row, first column) in the ticket
    attempts: int = 0
    avoid: set = field(default_factory=set)  # hosts that refused it
    sent: Dict[str, float] = field(default_factory=dict)
    queued_at: float = 0.0
    payload: Optional[Tuple[list, bytes]] = None   # raw input, packed: not a corpus read
    payload8: Optional[Tuple[list, bytes]] = None  # the same frames as 8-bit pixels (UINT8_FRAMES)
    live: bool = False                       # a live moment's: first in line, by latency, hedged
    late: Optional[Callable[[Dict[str, torch.Tensor]], None]] = None   # its answer after the deadline
    abandoned: bool = False                  # its waiter gave up at the deadline
    done: bool = False
    result: Optional[Dict[str, torch.Tensor]] = None
    error: Optional[str] = None


@dataclass
class Ticket:
    """One batch's features, coming."""

    key: int
    rows: int
    length: int
    shards: List[Shard] = field(default_factory=list)
    created: float = field(default_factory=time.perf_counter)
    finished: Optional[float] = None
    done: threading.Event = field(default_factory=threading.Event)
    bytes_in: int = 0
    bytes_out: int = 0
    waited: float = 0.0
    hosts: Dict[str, int] = field(default_factory=dict)

    @property
    def failed(self) -> Optional[str]:
        """The first error among the ticket's shards, or None."""
        return next((s.error for s in self.shards if s.error), None)


class _Worker:
    """The pool's view of one feature host: the encoders it serves (with their
    fingerprints), its shards in flight and its share of them (``slots``), what it has
    delivered, and whether it is gone."""

    def __init__(self, session, prior: float):
        self.session = session
        self.name = session.name
        self.prior = max(float(prior or 0.0), 1e-3)      # TFLOPS it measured
        self.encoders: Dict[str, str] = {}               # encoder -> digest
        self.ready = False
        self.in_flight: Dict[str, Shard] = {}
        self.windows = 0
        self.seconds = 0.0
        self.shards = 0
        self.slots = 1
        self.gone = False
        self.takes: set = set()                          # what it said it takes (UINT8_FRAMES)
        self.live_times: "collections.deque[float]" = collections.deque(maxlen=LIVE_SAMPLES)
        self.live_late = 0                               # live answers that came after the deadline

    def live_ms(self) -> Optional[float]:
        """The median round trip of its live requests (send to features back), in ms; None before
        its first."""
        return statistics.median(self.live_times) * 1000.0 if self.live_times else None

    @property
    def rate(self) -> float:
        """Windows per second it delivered, once it has returned two shards; None before
        (``weight`` then falls back to the TFLOPS it measured)."""
        return self.windows / self.seconds if self.shards >= 2 and self.seconds > 0 else None

    def weight(self, rates_known: bool) -> float:
        """Its weight in the share of slots: the rate it delivered once every host's is
        known, else the TFLOPS it measured at start."""
        return (self.rate or 0.0) if rates_known else self.prior


def _odd_geometry(spec: dict, said: Optional[dict]) -> str:
    """Why a host's vision encoder does not read frames as ``spec`` asks (its size, its
    pool), or "" — also when the host does not say (the fingerprint, which holds both, is
    checked then)."""
    if not isinstance(said, dict) or spec.get("kind") != "dinov2":
        return ""
    for name in ("image_size", "pool"):
        if name in said and name in spec and int(said[name]) != int(spec[name]):
            return (f"its vision encoder reads frames at {said.get('image_size')} px pooled "
                    f"{said.get('pool')}x{said.get('pool')}, not the {spec.get('image_size')} px "
                    f"pooled {spec.get('pool')}x{spec.get('pool')} asked for")
    return ""


def can_hold(capabilities: dict, spec: dict) -> Tuple[bool, str]:
    """Whether a host can hold an encoder: its largest GPU in fp16, else half its RAM
    in fp32 (on the CPU, slower). A stand-in is small enough for anything."""
    parameters = spec_parameters(spec)
    gpus = [g.get("memory") or 0 for g in capabilities.get("gpus") or [] if isinstance(g, dict)]
    if parameters is None:
        return True, "a small stand-in"
    if gpus and max(gpus) > 0:
        need = parameters * 2 * 1.5 + 0.5 * GIB
        return (max(gpus) >= need,
                f"needs ~{need / GIB:.1f} GiB in fp16; its GPU has {max(gpus) / GIB:.0f} GiB")
    memory = (capabilities.get("memory") or {}).get("total") or 0
    need = parameters * 4 * 1.5 + 0.5 * GIB
    return (memory * 0.5 >= need,
            f"no GPU: needs ~{need / GIB:.1f} GiB of RAM in fp32, has {memory / GIB:.0f} GiB")


class FeaturePool:
    """The coordinator's side of the feature hosts (the module docstring). ``server`` is
    the region port the hosts connect to; ``specs`` the encoders to serve, by name;
    ``slots_per_host`` the average shards in flight per host; ``straggler`` how many times
    the typical shard time a shard may take before an idle host is also sent it;
    ``max_attempts`` the refusals after which a shard fails; ``local_device`` lets this
    machine encode a shard no host serves after ``fallback_after`` seconds (a device, or a
    function of the encoder's name and spec giving its device: a life's standby);
    ``reference_digests`` the fingerprints the hosts' encoders must match (else the first
    host's is the reference); ``devices`` limits which hosts are used; ``raw_only`` is a
    life's pool, which never sends corpus windows. One scheduler thread (``_loop``) sends
    shards; the hosts' session reader threads deliver results (``_heard``). ``_lock``
    guards the shards and workers."""

    def __init__(self, server, specs: Dict[str, dict], media_root, cfg, *,
                 slots_per_host: int = 2, straggler: float = 4.0, max_attempts: int = 4,
                 local_device: Optional[str] = None, fallback_after: float = 30.0,
                 reference_digests: Optional[Dict[str, str]] = None,
                 devices: Optional[Sequence[str]] = None,
                 log: Callable[[str], None] = print, tick: float = 0.02, raw_only: bool = False):
        self.server = server
        self.cfg = cfg
        # A life's pool: it only ever sends its own raw input (a world's frames and sound),
        # never corpus windows, so a host without a media corpus can serve it every sense.
        self.raw_only = bool(raw_only)
        self.specs = dict(specs)
        self.media_root = Path(media_root)
        self.slots_per_host = max(1, int(slots_per_host))
        self.straggler = straggler
        self.max_attempts = max_attempts
        self.local_device = local_device
        self.fallback_after = fallback_after
        self.reference = dict(reference_digests or {})
        self.devices = set(devices) if devices else None
        self.log = log
        self.tick = tick
        self.workers: Dict[str, _Worker] = {}
        self.refused: Dict[str, str] = {}
        self.pending: List[Shard] = []
        self.shards: Dict[str, Shard] = {}
        self.resharded = 0
        self.duplicated = 0
        self.local_shards = 0
        self._said: set = set()
        self._ids = itertools.count(1)
        self._tickets = itertools.count(1)
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._local = None
        self._here = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    # ---------------------------------------------------------------- running
    def start(self) -> "FeaturePool":
        """Start the scheduler thread; returns itself."""
        self._thread = threading.Thread(target=self._loop, name="feature-pool", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the scheduler and give the hosts back (their sessions stay
        open, unclaimed)."""
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        with self._lock:
            for worker in self.workers.values():
                worker.session.listener = None
                worker.session.claimed = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()

    def _say_once(self, key: str, text: str) -> None:
        if key not in self._said:
            self._said.add(key)
            self.log(text)

    # ---------------------------------------------------------------- the work
    def submit(self, batch: dict, length: Optional[int] = None) -> Ticket:
        """Queue every window of a media batch, for every encoder; returns at once."""
        return self.submit_ids(window_ids(batch, self.media_root, length))

    def submit_ids(self, ids: Sequence[Sequence[WindowId]]) -> Ticket:
        """Queue every run of consecutive windows in ``ids`` (rows of window ids) as a
        shard for every windowed encoder; returns the ticket at once."""
        rows = len(ids)
        length = max((len(r) for r in ids), default=0)
        ticket = Ticket(key=next(self._tickets), rows=rows, length=length)
        now = time.monotonic()
        # A raw-only encoder (the speaker model) serves utterances, never windows.  # speaker
        windowed = [name for name, spec in self.specs.items() if not raw_only(spec)]
        for row, windows in enumerate(ids):
            for start, run in _runs(windows):
                for encoder in windowed:
                    shard = Shard(id=f"s{next(self._ids)}", encoder=encoder,
                                  path=run[0].path, bytes=run[0].bytes, start=run[0].index,
                                  count=len(run), ticket=ticket, slot=(row, start),
                                  queued_at=now)
                    ticket.shards.append(shard)
        with self._lock:
            for shard in ticket.shards:
                self.shards[shard.id] = shard
                self.pending.append(shard)
        self._wake.set()
        return ticket

    def collect(self, ticket: Ticket, timeout: Optional[float] = None) -> Dict[str, Dict[str, torch.Tensor]]:
        """The ticket's features — ``{encoder: {name: [rows, length, ...]}}`` — waiting
        for them if they are not here yet (the wait is recorded on the ticket)."""
        started = time.perf_counter()
        finished = ticket.done.wait(timeout)
        ticket.waited += time.perf_counter() - started
        if not finished:
            raise TimeoutError(f"features for batch {ticket.key} not ready in {timeout} s")
        if ticket.failed:
            raise RegionError(ticket.failed)
        out: Dict[str, Dict[str, torch.Tensor]] = {}
        for encoder in self.specs:
            parts = [s for s in ticket.shards if s.encoder == encoder]
            names = parts[0].result.keys() if parts else ()
            for name in names:
                example = parts[0].result[name]
                grid = torch.zeros(ticket.rows, ticket.length, *example.shape[1:],
                                   dtype=example.dtype)
                for shard in parts:
                    row, column = shard.slot
                    grid[row, column:column + shard.count] = shard.result[name]
                out.setdefault(encoder, {})[name] = grid
        with self._lock:
            for shard in ticket.shards:
                self.shards.pop(shard.id, None)
        return out

    def encode(self, ids: Sequence[Sequence[WindowId]], timeout: Optional[float] = None):
        """``encode(window_ids) -> features``: what a sense asks for, synchronously."""
        return self.collect(self.submit_ids(ids), timeout)

    def respecify(self, specs: Dict[str, dict], cfg=None) -> List[str]:
        """Serve ``specs`` from now on — a brain's scene grid grew, or the growth was taken
        back (``brain/growth/ops.py``, ``sharpen``): each changed encoder is asked of every
        host again, and its fingerprint taken afresh from the first host that serves it
        (the weights are the same; the function is not). Shards already sent finish as they
        were asked. Returns the encoders that changed."""
        from dataclasses import asdict

        from .encoders import key

        with self._lock:
            changed = [n for n in set(specs) | set(self.specs)
                       if key(specs.get(n) or {}) != key(self.specs.get(n) or {})]
            if not changed:
                return []
            self.specs = dict(specs)
            if cfg is not None:
                self.cfg = cfg
            for name in changed:
                self.reference.pop(name, None)
                for refused in [k for k in self.refused if k.endswith(f"/{name}")]:
                    del self.refused[refused]
            workers = [w for w in self.workers.values() if not w.gone]
            for worker in workers:
                for name in changed:
                    worker.encoders.pop(name, None)
                worker.ready = bool(worker.encoders)
        with self._here:
            # This machine's own encoders of what changed go too: built again for the new spec when
            # next needed, and their memory (a card's) given back meanwhile, as the senses rest.
            dropped = [n for n in changed if self._local and self._local["encoders"].pop(n, None) is not None]
        if dropped and torch.cuda.is_available():
            torch.cuda.empty_cache()
        for worker in workers:
            serve = {e: s for e, s in self.specs.items() if can_hold(worker.session.capabilities, s)[0]}
            try:
                worker.session.send("serve", encoders=serve, cfg=asdict(self.cfg), raw_only=self.raw_only)
            except (OSError, ValueError):
                self._lost(worker, "could not be told what to serve")
        self.log(f"Senses: the hosts are asked for {', '.join(sorted(changed))} as it is now.")
        self._wake.set()
        return changed

    def serving(self, encoder: str) -> bool:
        """Whether a connected host serves ``encoder`` now (or this machine may)."""
        with self._lock:
            return bool(self.local_device) or any(
                encoder in w.encoders for w in self.workers.values()
                if w.ready and not w.gone and w.session.lost is None)

    def missing(self) -> List[str]:
        """The encoders no connected host serves now."""
        return [name for name in self.specs if not self.serving(name)]

    def raw(self, encoder: str, tensor: torch.Tensor, timeout: Optional[float] = None,
            wait: bool = True) -> Optional[Dict[str, torch.Tensor]]:
        """Features of raw input (``[N, ...]`` frames or samples) from a serving host.

        ``wait=False``: None at once when no host serves the encoder now — a
        conversation is told its sense is unavailable rather than kept waiting."""
        if not wait and not self.serving(encoder):
            return None
        shard = self._raw_shard(encoder, tensor)
        with self._lock:
            self.shards[shard.id] = shard
            self.pending.append(shard)
        self._wake.set()
        ticket = shard.ticket
        finished = ticket.done.wait(timeout)
        with self._lock:
            self.shards.pop(shard.id, None)
        if not finished:
            shard.done = True
            raise TimeoutError(f"no {encoder} features for raw input in {timeout} s")
        if ticket.failed:
            raise RegionError(ticket.failed)
        return shard.result

    def _raw_shard(self, encoder: str, tensor: torch.Tensor, live: bool = False) -> Shard:
        """A shard of raw input. 8-bit frames go as they are to a host that takes them and, to one
        that does not, as the fp16 frames it always took (the very values: ``eight_bit``)."""
        tensor = tensor.detach().cpu()
        payload8 = None
        if tensor.dtype == torch.uint8:
            payload8 = wire.pack({"input": tensor})
            tensor = (tensor.to(torch.float32) / 255.0).to(torch.float16)
        ticket = Ticket(key=next(self._tickets), rows=1, length=1)
        shard = Shard(id=f"r{next(self._ids)}", encoder=encoder, path="", bytes=0, start=0,
                      count=int(tensor.shape[0]), ticket=ticket, slot=(0, 0), queued_at=time.monotonic(),
                      payload=wire.pack({"input": tensor}), payload8=payload8, live=live)
        ticket.shards.append(shard)
        return shard

    def live(self, encoder: str, tensor: torch.Tensor, deadline: float,
             late: Optional[Callable[[Dict[str, torch.Tensor]], None]] = None) -> Optional[Dict[str, torch.Tensor]]:
        """A live moment's features of raw input, within ``deadline`` seconds, or None. None at once
        when no host serves the encoder. The request goes first in line to the host with the
        shortest measured round trip; if no answer has come by half the deadline it is also sent to
        the next host that serves the encoder (the first answer wins). Past the deadline it gives up
        waiting but not the request: an answer that comes later (within ``LIVE_EXPIRY``) is given
        to ``late``, so a frame's features still reach the windows it stays in."""
        if not self.serving(encoder):
            return None
        shard = self._raw_shard(encoder, tensor, live=True)
        with self._lock:
            self.shards[shard.id] = shard
            self.pending.insert(0, shard)
        self._wake.set()
        ticket = shard.ticket
        if not ticket.done.wait(deadline / 2.0):
            self._hedge(shard)
            ticket.done.wait(deadline / 2.0)
        with self._lock:
            if not shard.done:
                shard.late, shard.abandoned = late, True
                return None
            self.shards.pop(shard.id, None)
        if ticket.failed:
            return None
        return shard.result

    def _hedge(self, shard: Shard) -> None:
        """A live request also sent to the next host that serves its encoder and has not got it."""
        with self._lock:
            if shard.done:
                return
            able = [w for w in self.workers.values() if w.ready and not w.gone and w.session.lost is None
                    and shard.encoder in w.encoders and w.name not in shard.sent and w.name not in shard.avoid]
            for worker in sorted(able, key=self._live_order):
                if self._send(worker, shard):
                    self.duplicated += 1
                    return

    def latency(self) -> Dict[str, Dict[str, object]]:
        """Each host's live round trips: their median and 95th percentile in ms, how many were
        measured, and how many answers came after the deadline (what the console shows)."""
        out = {}
        with self._lock:
            for name, worker in self.workers.items():
                times = sorted(worker.live_times)
                p95 = times[min(len(times) - 1, int(round(0.95 * (len(times) - 1))))] * 1000.0 if times else None
                out[name] = {"median_ms": round(worker.live_ms(), 1) if times else None,
                             "p95_ms": round(p95, 1) if p95 is not None else None, "measured": len(times),
                             "late": worker.live_late, "takes_uint8": UINT8_FRAMES in worker.takes,
                             "connected": worker.ready and not worker.gone and worker.session.lost is None}
        return out

    def stream(self, batches: Iterable[dict], depth: int = 4
               ) -> Iterator[Tuple[dict, Dict[str, Dict[str, torch.Tensor]], dict]]:
        """``(batch, features, report)``, with ``depth`` batches submitted ahead of the
        one yielded: the hosts encode while the trainer trains."""
        queue: List[Tuple[dict, Ticket]] = []
        iterator = iter(batches)
        exhausted = False
        while True:
            while not exhausted and len(queue) <= depth:
                try:
                    batch = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                queue.append((batch, self.submit(batch)))
            if not queue:
                return
            batch, ticket = queue.pop(0)
            features = self.collect(ticket)
            yield batch, features, self.report(ticket)

    def report(self, ticket: Ticket) -> dict:
        """The ticket's costs for the trainer's metrics: the seconds the trainer waited for
        it, bytes each way, its latency, and how many shards each host did."""
        return {"feature_wait": round(ticket.waited, 4),
                "feature_bytes_in": ticket.bytes_in,
                "feature_bytes_out": ticket.bytes_out,
                "feature_latency": round((ticket.finished or time.perf_counter())
                                         - ticket.created, 4),
                "feature_hosts": dict(ticket.hosts)}

    def metrics(self) -> dict:
        """The pool now: each serving host's encoders, shards done, delivered rate,
        measured TFLOPS, slots and shards in flight; shards pending, re-sharded, duplicated
        and encoded here; and the hosts refused, with why."""
        with self._lock:
            live = [w for w in self.workers.values() if not w.gone and w.ready]
            return {
                "hosts": {w.name: {"encoders": sorted(w.encoders), "shards": w.shards,
                                   "windows_per_s": round(w.rate, 3) if w.rate else None,
                                   "tflops": w.prior, "slots": w.slots,
                                   "in_flight": len(w.in_flight)} for w in live},
                "pending": len(self.pending), "resharded": self.resharded,
                "duplicated": self.duplicated, "local_shards": self.local_shards,
                "refused": dict(self.refused),
            }

    def describe(self) -> List[str]:
        """Who serves what, and each one's share of the shards in flight, with why."""
        info = self.metrics()["hosts"]
        total = sum(h["slots"] for h in info.values()) or 1
        lines = ["Feature servers (frozen encoders; shards in flight proportional to "
                 "measured throughput):"]
        for name, host in sorted(info.items()):
            speed = (f"{host['windows_per_s']} windows/s delivered" if host["windows_per_s"]
                     else f"{host['tflops']} TFLOPS measured")
            lines.append(f"  {name}: {', '.join(host['encoders'])} · {speed} · "
                         f"{host['slots'] / total:.0%} of slots")
        for name, why in sorted(self.refused.items()):
            lines.append(f"  {name}: not used — {why}")
        return lines

    # --------------------------------------------------------------- scheduler
    def _loop(self) -> None:
        """The scheduler thread: every ``tick`` (or when woken) take on hosts that
        connected and send pending shards; an error is said once and the loop goes on.
        Writes the status file every ``STATUS_EVERY`` seconds."""
        while not self._stop.is_set():
            self._wake.wait(self.tick)
            self._wake.clear()
            try:
                self._discover()
                self._dispatch()
            except Exception as error:          # never let the scheduler die silently
                self._say_once(f"error:{error}", f"!! feature pool: {type(error).__name__}: "
                                                 f"{error}")
            if time.monotonic() >= getattr(self, "_status_at", 0.0):
                self._status_at = time.monotonic() + STATUS_EVERY
                self.write_status()

    def write_status(self) -> Optional[Path]:
        """Which hosts serve this pool now, beside the device coordinator's status
        (``features.json`` next to the registry): a feature host connects to the feature
        port, not to the coordinator, so ``python -m brain.distributed status`` (``./hbp
        status``) would otherwise call it not connected while it serves every sense."""
        path = getattr(getattr(self.server, "registry", None), "path", None)
        if path is None:
            return None
        path = Path(path).with_name(FEATURES_STATUS)
        latency = self.latency()                  # each host's live round trips, for ./hbp status and the console
        with self._lock:
            hosts = {w.name: {"serves": sorted(w.encoders), "ready": bool(w.ready),
                              "latency": latency.get(w.name) or {}}
                     for w in self.workers.values() if not w.gone}
        try:
            temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps({"time": time.time(), "hosts": hosts}))
            os.replace(temporary, path)
        except OSError:
            return None
        return path

    def _discover(self) -> None:
        """Take on every connected region host not yet serving this pool: unclaimed or
        already the pool's, among ``devices`` when given, and able to hold at least one
        encoder (the others are recorded in ``refused`` with why). Each is told what to
        serve, and its ``serving``, ``features`` and ``shard_error`` frames are routed
        to ``_heard``."""
        with self.server._cond:
            sessions = list(self.server.sessions.values())
        for session in sessions:
            if session.lost is not None or session.name in self.workers \
                    and not self.workers[session.name].gone:
                continue
            if self.devices is not None and session.name not in self.devices:
                continue
            if session.claimed is not None and not session.claimed.startswith("features"):
                continue
            serve = {}
            for encoder, spec in self.specs.items():
                fits, why = can_hold(session.capabilities, spec)
                if fits:
                    serve[encoder] = spec
                else:
                    self.refused[f"{session.name}/{encoder}"] = why
            if not serve:
                continue
            tflops = ((session.capabilities.get("throughput") or {}).get("tflops")) or 0.0
            worker = _Worker(session, tflops)
            session.claimed = "features"
            session.listening = ("serving", "features", "shard_error")
            session.listener = lambda header, body, w=worker: self._heard(w, header, body)
            with self._lock:
                self.workers[session.name] = worker
            from dataclasses import asdict

            try:
                session.send("serve", encoders=serve, cfg=asdict(self.cfg), raw_only=self.raw_only)
            except (OSError, ValueError):
                self._lost(worker, "could not be told what to serve")

    def _heard(self, worker: _Worker, header: Optional[dict], body: bytes) -> None:
        """A frame from a host, on its session's reader thread (``header`` None: the
        session is lost). ``serving``: accept each encoder whose geometry is as asked and
        whose fingerprint matches the reference (the first host's fingerprint becomes it).
        ``features``: deliver the shard. ``shard_error``: avoid that host for the shard and
        queue it again, or fail it after ``max_attempts``."""
        if header is None:
            self._lost(worker, body or "connection lost")
            return
        kind = header.get("type")
        if kind == "serving":
            digests = header.get("encoders") or {}
            geometry = header.get("geometry") or {}
            accepted = {}
            for encoder, digest in digests.items():
                odd = _odd_geometry(self.specs.get(encoder) or {}, geometry.get(encoder))
                if odd:
                    # It does not read frames as asked (a host of other code): its features
                    # would be another sense, whatever its weights.
                    self.refused[f"{worker.name}/{encoder}"] = odd
                    self.log(f"!! {worker.name}: {odd}; not used for {encoder}")
                    continue
                reference = self.reference.setdefault(encoder, digest)
                if digest == reference:
                    accepted[encoder] = digest
                else:
                    self.refused[f"{worker.name}/{encoder}"] = (
                        f"its {encoder} encoder is not the other hosts' function: its weights, "
                        f"or the size it reads frames at and its pool, differ ({digest} ≠ "
                        f"{reference})")
                    self.log(f"!! {worker.name}: {self.refused[f'{worker.name}/{encoder}']}; "
                             f"not used for {encoder}")
            for encoder, reason in (header.get("failed") or {}).items():
                self.refused[f"{worker.name}/{encoder}"] = str(reason)[:200]
            with self._lock:
                worker.encoders = accepted
                worker.ready = bool(accepted)
                worker.takes = {str(x) for x in (header.get("takes") or [])}
            if accepted:
                self.log(f"  {worker.name} serves {', '.join(sorted(accepted))} "
                         f"({worker.prior} TFLOPS measured)")
        elif kind == "features":
            self._delivered(worker, header, body)
        elif kind == "shard_error":
            with self._lock:
                shard = self.shards.get(str(header.get("key")))
                worker.in_flight.pop(str(header.get("key")), None)
                if shard is not None and not shard.done:
                    shard.sent.pop(worker.name, None)
                    shard.avoid.add(worker.name)
                    shard.attempts += 1
                    message = str(header.get("message"))[:500]
                    if shard.attempts >= self.max_attempts:
                        self._fail(shard, f"{shard.path}: {message}")
                    elif not shard.sent:
                        self.pending.insert(0, shard)
                    self._say_once(f"refused:{worker.name}:{shard.path}",
                                   f"  {worker.name} cannot encode {shard.path} "
                                   f"({message}); another host will")
        self._wake.set()

    def _delivered(self, worker: _Worker, header: dict, body: bytes) -> None:
        """A shard's features arrived: count the host's windows and time (for its rate),
        and finish the shard. A duplicate that arrives second is dropped."""
        now = time.monotonic()
        with self._lock:
            shard_id = str(header.get("key"))
            shard = self.shards.get(shard_id)
            worker.in_flight.pop(shard_id, None)
            if shard is None or shard.done:
                return                                   # a duplicate that lost
            sent = shard.sent.pop(worker.name, now)
            worker.windows += shard.count
            worker.seconds += max(now - sent, 1e-6)
            worker.shards += 1
            if shard.live:
                worker.live_times.append(max(now - sent, 1e-6))
                if shard.abandoned:
                    worker.live_late += 1
            for other in list(shard.sent):               # the other copy is moot
                if other in self.workers:
                    self.workers[other].in_flight.pop(shard_id, None)
            shard.sent.clear()
        shard.result = wire.unpack(header.get("tensors") or [], body)
        self._finish(shard, worker.name, len(body))
        if shard.abandoned:
            with self._lock:
                self.shards.pop(shard.id, None)
        if shard.late is not None:
            # Its moment was perceived without it; what it would have been is still wanted (a
            # frame stays in the next windows), so it goes where the waiter said.
            try:
                shard.late(shard.result)
            except Exception as error:  # noqa: BLE001 - a late answer's use never stops the pool
                self._say_once(f"late:{type(error).__name__}", f"!! a late {shard.encoder} answer was "
                               f"not kept: {type(error).__name__}: {error}")

    def _finish(self, shard: Shard, host: str, nbytes: int) -> None:
        ticket = shard.ticket
        with self._lock:
            shard.done = True
            ticket.bytes_in += nbytes
            ticket.hosts[host] = ticket.hosts.get(host, 0) + 1
            if all(s.done for s in ticket.shards):
                ticket.finished = time.perf_counter()
                ticket.done.set()

    def _fail(self, shard: Shard, error: str) -> None:
        shard.error = error
        shard.done = True
        if all(s.done for s in shard.ticket.shards):
            shard.ticket.done.set()

    def _lost(self, worker: _Worker, reason: str) -> None:
        """A host left: its shards that no other host has are queued again, first
        in line."""
        with self._lock:
            if worker.gone:
                return
            worker.gone = True
            worker.ready = False
            back = []
            for shard in worker.in_flight.values():
                shard.sent.pop(worker.name, None)
                if not shard.done and not shard.sent:
                    back.append(shard)
            worker.in_flight.clear()
            self.pending[:0] = back
            self.resharded += len(back)
        self.log(f"  {worker.name} left ({reason}); {len(back)} shard(s) go to the others")
        self._wake.set()

    def _slots(self, live: List[_Worker]) -> None:
        known = all(w.rate for w in live)
        total = sum(w.weight(known) for w in live) or 1.0
        budget = self.slots_per_host * len(live)
        for worker in live:
            worker.slots = max(1, round(budget * worker.weight(known) / total))

    def _dispatch(self) -> None:
        """Send each pending shard to the free host (one with fewer shards in flight than
        its slots) that would finish it soonest, by its queue and weight; a shard no host
        can take waits, or is encoded here after ``fallback_after`` when this machine may.
        Then duplicate stragglers."""
        now = time.monotonic()
        with self._lock:
            live = [w for w in self.workers.values() if w.ready and not w.gone
                    and w.session.lost is None]
            self._slots(live)
            known = all(w.rate for w in live)
            remaining = []
            for shard in self.pending:
                if shard.done or HERE in shard.sent:
                    continue
                able = [w for w in live if shard.encoder in w.encoders
                        and w.name not in shard.avoid]
                free = [w for w in able if len(w.in_flight) < w.slots + (1 if shard.live else 0)]
                if not free:
                    remaining.append(shard)
                    if not able:
                        self._no_host(shard, now)
                    continue
                # The host that would finish it soonest: a live moment's by its measured round
                # trip (a host not yet measured first, so every host is), others by queue and weight.
                best = min(free, key=self._live_order if shard.live else
                           (lambda w: (len(w.in_flight) + 1) / w.weight(known)))
                if not self._send(best, shard):
                    remaining.append(shard)
            self.pending = remaining
            self._stragglers(live, now)
            self._expire(now)

    @staticmethod
    def _live_order(worker: _Worker) -> Tuple[bool, float, int]:
        """A live moment's order of hosts: not yet measured first, then by median round trip, then
        by what each has in flight."""
        ms = worker.live_ms()
        return (ms is not None, ms or 0.0, len(worker.in_flight))

    def _expire(self, now: float) -> None:
        """Live requests no host answered within ``LIVE_EXPIRY`` dropped: nobody waits for them."""
        for shard in [s for s in self.shards.values() if s.live and not s.done and now - s.queued_at > LIVE_EXPIRY]:
            shard.done, shard.late, shard.abandoned = True, None, True
            self.shards.pop(shard.id, None)
            for worker in self.workers.values():
                worker.in_flight.pop(shard.id, None)

    def _send(self, worker: _Worker, shard: Shard) -> bool:
        """Send one shard to a host: its raw input (8-bit frames to a host that takes them), or which
        windows to read from its own copy. False when the send fails (the host is found lost later)."""
        try:
            if shard.payload is not None:
                meta, data = shard.payload8 if shard.payload8 is not None and UINT8_FRAMES in worker.takes \
                    else shard.payload
                worker.session.send("encode_raw", data, key=shard.id, encoder=shard.encoder,
                                    tensors=meta)
            else:
                worker.session.send("encode", key=shard.id, encoder=shard.encoder,
                                    path=shard.path, bytes=shard.bytes, start=shard.start,
                                    count=shard.count)
        except (OSError, ValueError):
            return False
        shard.sent[worker.name] = time.monotonic()
        worker.in_flight[shard.id] = shard
        shard.ticket.bytes_out += 200 + (len(shard.payload[1]) if shard.payload else 0)
        return True

    def _stragglers(self, live: List[_Worker], now: float) -> None:
        """Send a shard that has run longer than ``straggler`` times the typical shard
        (plus a second) to an idle host that serves its encoder as well; the first
        answer wins."""
        times = [w.seconds / w.shards for w in live if w.shards]
        if not times:
            return
        typical = statistics.median(times)
        idle = [w for w in live if not w.in_flight]
        for worker in live:
            for shard in list(worker.in_flight.values()):
                if not idle or shard.done or len(shard.sent) > 1:
                    continue
                if now - shard.sent.get(worker.name, now) > self.straggler * typical + 1.0:
                    helper = next((w for w in idle if shard.encoder in w.encoders
                                   and w.name not in shard.avoid), None)
                    if helper is not None and self._send(helper, shard):
                        idle.remove(helper)
                        self.duplicated += 1

    def _no_host(self, shard: Shard, now: float) -> None:
        self._say_once(f"none:{shard.encoder}",
                       f"!! No connected host serves the {shard.encoder} encoder; its "
                       f"features wait for one" + (f" (or are encoded here after "
                       f"{self.fallback_after:.0f} s)" if self.local_device else "") + ".")
        if self.local_device and now - shard.queued_at >= self.fallback_after:
            shard.sent[HERE] = now
            self._say_once(f"here:{shard.encoder}",
                           f"  encoding {shard.encoder} on this machine until a host serves it")
            threading.Thread(target=self._encode_here, args=(shard,), daemon=True).start()

    def _encode_here(self, shard: Shard) -> None:
        """The coordinator encodes a shard itself — only when no host serves it."""
        from .corpus import MediaReader

        try:
            with self._here:
                if self._local is None:
                    self._local = {"encoders": {}, "reader": None}   # the corpus only when a window asks
                local = self._local
                if shard.done:
                    return                       # answered meanwhile, or a live moment's that expired
                if shard.encoder not in local["encoders"]:
                    spec = self.specs[shard.encoder]
                    # A life's standby chooses each encoder's device when it is first needed
                    # (brain/regionparallel/launch.py ``standby_device``): a card with room, else the CPU.
                    device = self.local_device(shard.encoder, spec) if callable(self.local_device) \
                        else self.local_device
                    local["encoders"][shard.encoder] = build_encoder(spec, device)
                    self._say_once(f"built:{shard.encoder}", f"  {shard.encoder} encoder built here on {device}")
                encoder = local["encoders"][shard.encoder]
                if shard.payload is not None:
                    shard.result = encoder.raw(wire.unpack(*shard.payload)["input"])
                else:
                    if local["reader"] is None:
                        local["reader"] = MediaReader(self.media_root, self.cfg)
                    windows = local["reader"].read(shard.path, shard.bytes, shard.start,
                                                   shard.count, encoder.modality)
                    shard.result = encoder(windows)
            with self._lock:
                self.local_shards += 1
            self._finish(shard, HERE, 0)
        except Exception as error:
            self._fail(shard, f"encoding {shard.path} here failed: {error}")


#: The feature pool's status file, beside the device registry (``FeaturePool.write_status``),
#: and how often it is written while the pool runs (seconds).
FEATURES_STATUS = "features.json"
STATUS_EVERY = 10.0


def _runs(windows: Sequence[WindowId]) -> List[Tuple[int, List[WindowId]]]:
    """Consecutive windows of one file, as (column, windows) runs."""
    runs: List[Tuple[int, List[WindowId]]] = []
    for column, window in enumerate(windows):
        if runs:
            start, run = runs[-1]
            last = run[-1]
            if window.path == last.path and window.bytes == last.bytes \
                    and window.index == last.index + 1:
                run.append(window)
                continue
        runs.append((column, [window]))
    return runs
