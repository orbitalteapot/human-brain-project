"""The body schema: the parts the self has, and what each one can do — measured.

The owner's requirement: *a new device added becomes part of the main brain, and it
instinctively must know its capabilities.* Before this, a device the owner enrolled
was compute the scheduler used; the self did not know it existed. ``Body`` is what the
self knows of the machines it is made of.

**What a part is.** This machine — the one the self runs on — and every device the
owner enrolled that has connected to this process's coordinator. A part that leaves
stays known (it is a part that is missing, which is different from one that never
was); a part its owner revokes is no longer a part at all.

**Measured, never named.** Everything about a part comes from what its worker measured
and said in its ``hello`` and heartbeats (``brain/distributed/capabilities.py``), what
its owner allows (its limits) and what the coordinator saw (connected, available, why
not). Its kind is read off those: a device that says it runs Android is a phone, one
with a GPU is a GPU PC, any other a CPU PC — never off the name it was paired under,
which is only a label its owner typed. What it offers the self is what its owner
declared and its worker can run: a hosted model (as teacher, voice, consultant), aux
brains by name and model, transcoding, vocabulary counting.

**Read-only to the self.** ``update(status)`` is called by the owner's code with the
coordinator's status rows (``brain/remote.py``: ``Nerves``). The self holds a
``BodyView``: it can read the parts, their channels and events, and a prior for each
advisor a part carries — nothing that changes the body or reaches a device. It has no
coordinator, and cannot enroll, revoke, start or command a part.

**Felt.** ``channels()`` is two interoceptive channels (``interoception.py``):
``parts_available`` (usable parts over known parts) and ``compute_available`` (the
share of known CPU cores, and of known GPU memory, usable now — averaged over the
two pools it knows). A part that leaves or goes on battery lowers them, which is how
losing a part registers in the self's state, not only in a list.

**Events.** Each update compares the parts with the last ones and records when a part
joins (or rejoins), leaves, becomes unavailable or returns, or is removed by its owner.
They are numbered so a reader can take the ones it has not seen (``events_since``)
without changing anything; the Mind writes them to the self-model's autobiography as
``kind="body"``.

**Innate priors.** ``prior(name, latency=)`` turns what is measured about an advisor a
part carries — the model's size where its server reports one, the memory a model sits
in and whether that is a GPU's, and how fast it answered once it has — into a score in
[0, 1] with the measurements it came from. ``Advisors`` holds it as a small pseudo-count
(``brain/agency/mind.py``): it orders advisors nobody has asked yet, and real answers
outweigh it within a few asks.

``describe()`` is a rendering of these fields in plain first-person sentences, like
``SelfModel.describe``: a field that was not measured is left out, never guessed.

**Senses.** With borrowed senses, sight and hearing are frozen encoders a part of the
body runs (a feature host), never this machine. When no part serves one, the owner's
code says so with ``sense(name, available=False, why=...)``: the self is told — an
``unavailable`` event (and ``returned`` when a part serves it again), a sentence in
``describe()`` — rather than this machine running the encoder in its place.

**Absent senses.** A sense the brain was made without (``cfg.modalities``,
``brain/modalities.py``) is not unavailable — there is nothing to wait for. The owner's
code says so once with ``made_without(...)``: ``describe()`` then says "I do not see; I
was made without sight", ``snapshot()`` lists it under ``absent``, and a report that
such a sense is dark or back is not taken (it records nothing, and raises no event).
Absent senses are not parts: ``parts_available`` and ``compute_available`` read the
machines exactly as before, so a brain made without sight does not feel itself
diminished by what it never had.
"""

from __future__ import annotations

import math
import os
import platform
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

GIB = float(1 << 30)
LOCAL = "this machine"
KINDS = (LOCAL, "GPU PC", "CPU PC", "phone")
# >>> embodiment: a body in a world (``world/api.py``, ``brain/embodiment/``) is a part
# too — the one it acts with. Not a machine: no cores, no GPU, never compute.
WORLD_BODY = "world body"
# <<< embodiment
#: Bulk work a part can do for the self's training, by task kind.
WORK = {"transcode": "transcoding", "vocab_count": "vocabulary counting"}
#: What a part is doing, by task kind, in words.
DOING = {"teacher_targets": "teaching", "generate": "generating text",
         "complete": "answering as an aux brain", **WORK}
MAX_EVENTS = 200


# ------------------------------------------------------------------ this machine
def probe_here() -> dict:
    """This machine's cores, memory and GPUs, measured here — the fallback when the
    owner's device layer cannot be imported to do it (``brain/remote.py`` passes that
    layer's own probe when it can)."""
    try:
        cores = len(os.sched_getaffinity(0)) or (os.cpu_count() or 1)
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    total = None
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                    break
    except (OSError, ValueError, IndexError):
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, ValueError, OSError):
            total = None
    gpus = []
    try:
        import torch

        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                gpus.append({"index": index, "kind": "cuda", "name": props.name,
                             "memory": int(props.total_memory)})
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            gpus.append({"index": 0, "kind": "mps", "name": "Apple MPS", "memory": None})
    except Exception:
        pass
    android = ("ANDROID_ROOT" in os.environ or "ANDROID_DATA" in os.environ
               or hasattr(sys, "getandroidapilevel"))
    return {"cpu_cores": cores, "memory": {"total": total}, "gpus": gpus,
            "platform": sys.platform, "machine": platform.machine(), "android": android,
            "battery": {"present": None, "charging": None, "percent": None}}


# ------------------------------------------------------------------- the parts
@dataclass(frozen=True)
class Offer:
    """One thing a part offers the self.

    ``role``: ``aux`` (an aux brain), ``model`` (a hosted model) or ``work`` (bulk work
    for training: transcoding, vocabulary counting). ``name`` is what the self calls it
    — ``<device>/<NAME>`` for an aux brain, ``remote:<device>:<model>`` for a model —
    and ``spec`` how an instrument is named on the command line.
    """

    role: str
    name: str
    part: str
    spec: str = ""
    model: Optional[str] = None
    backend: Optional[str] = None
    healthy: Optional[bool] = None
    parameters: Optional[int] = None
    uses: Tuple[str, ...] = ()

    @property
    def consultant(self) -> bool:
        """Whether the self can consult it: an aux brain or a hosted model, not bulk work."""
        return self.role in ("aux", "model")


@dataclass(frozen=True)
class Part:
    """One part of the body, as last measured."""

    name: str
    kind: str
    local: bool = False
    cores: Optional[int] = None
    cpu_share: float = 1.0                       # the owner's CPU limit on the part
    memory: Optional[int] = None                 # bytes
    gpus: Tuple[Tuple[str, Optional[int]], ...] = ()   # (name, memory in bytes)
    gpu_allowed: bool = True
    battery_present: Optional[bool] = None
    charging: Optional[bool] = None
    percent: Optional[int] = None
    offers: Tuple[Offer, ...] = ()
    #: Sustained matmul throughput the part measured on its own GPU (or CPU), in
    #: TFLOPS — reported by a region host (``brain/regionparallel``); None if unmeasured.
    throughput: Optional[float] = None
    connected: bool = True
    available: bool = True
    why: Optional[str] = None                    # why it is unavailable, in short words
    current: Tuple[str, ...] = field(default=(), compare=False)   # work running now

    @property
    def state(self) -> str:
        """``available``, ``not connected``, or ``unavailable:`` and why, in short words."""
        if not self.connected:
            return "not connected"
        if self.available:
            return "available"
        return f"unavailable: {self.why or 'its owner paused it'}"

    @property
    def usable(self) -> bool:
        """Whether the self can use the part now: connected and available."""
        return self.connected and self.available

    @property
    def usable_cores(self) -> float:
        """The CPU cores its owner lets the self use (cores times the CPU share)."""
        return float(self.cores or 0) * self.cpu_share

    @property
    def gpu_memory(self) -> float:
        """The GPU memory its owner lends the self, in bytes (0 when the GPU is not lent)."""
        if not self.gpu_allowed:
            return 0.0
        return float(sum(memory or 0 for _, memory in self.gpus))

    def consultants(self) -> List[Offer]:
        """The offers the self can consult: aux brains and hosted models."""
        return [offer for offer in self.offers if offer.consultant]


@dataclass(frozen=True)
class BodyEvent:
    """A change in the body: ``joined``, ``left``, ``unavailable``, ``returned`` or
    ``removed``."""

    seq: int
    time: float
    part: str
    kind: str
    text: str


@dataclass(frozen=True)
class Prior:
    """What is measured about an advisor before it has been asked, as a score in
    [0, 1], and the measurements it came from (``basis``)."""

    score: float
    basis: str


# --------------------------------------------------------------- reading rows
def _kind(capabilities: dict) -> str:
    """From what the device measured, never from its name."""
    if capabilities.get("android"):
        return "phone"
    if capabilities.get("gpus"):
        return "GPU PC"
    return "CPU PC"


def why_not(reason: Optional[str]) -> Optional[str]:
    """A worker's reason for not taking work (``Limits.available``), in short words."""
    if not reason:
        return None
    text = str(reason)
    if "not charging" in text:
        return "on battery"
    if "charging state is unknown" in text:
        return "charging state unknown"
    if text.startswith("outside active hours"):
        hours = text[len("outside active hours"):].strip()
        return f"outside its hours ({hours})" if hours else "outside its hours"
    return text[:120]


def _int(value) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value != value or value < 0:
        return None
    return int(value)


def _gpus(capabilities: dict) -> Tuple[Tuple[str, Optional[int]], ...]:
    found = []
    for gpu in capabilities.get("gpus") or []:
        if isinstance(gpu, dict):
            found.append((str(gpu.get("name") or "a GPU"), _int(gpu.get("memory"))))
    return tuple(found)


def _offers(name: str, row: dict, capabilities: dict) -> Tuple[Offer, ...]:
    """What a device offers the self, read from its status row and capabilities: each model its owner
    lets it host (as teacher, voice or consultant, by the tasks it takes), each aux brain its owner
    declared and its worker reported, and the bulk work in ``WORK`` it takes."""
    kinds = set(row.get("kinds") or [])
    limits = row.get("limits") or {}
    offers: List[Offer] = []
    if "generate" in kinds or "teacher_targets" in kinds:
        for model in limits.get("models") or []:
            if not isinstance(model, str) or not model:
                continue
            uses = tuple(use for use, kind in (("teacher", "teacher_targets"),
                                                ("voice", "generate"),
                                                ("consultant", "generate"))
                         if kind in kinds)
            spec = f"remote:{name}:{model}"
            offers.append(Offer(role="model", name=spec, part=name, spec=spec, model=model,
                                uses=uses))
    if "complete" in kinds:
        declared = set(limits.get("aux") or [])
        for entry in capabilities.get("aux") or []:
            if not isinstance(entry, dict) or entry.get("name") not in declared:
                continue
            aux = str(entry["name"])
            healthy = entry.get("healthy")
            offers.append(Offer(
                role="aux", name=f"{name}/{aux}", part=name,
                spec=f"remote:{name}:aux:{aux}",
                model=entry.get("model") if isinstance(entry.get("model"), str) else None,
                backend=entry.get("backend") if isinstance(entry.get("backend"), str) else None,
                healthy=healthy if isinstance(healthy, bool) else None,
                parameters=_int(entry.get("parameters"))))
    for kind, label in WORK.items():
        if kind in kinds:
            offers.append(Offer(role="work", name=label, part=name))
    return tuple(offers)


def _throughput(capabilities: dict) -> Optional[float]:
    measured = capabilities.get("throughput")
    value = measured.get("tflops") if isinstance(measured, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        return None
    return float(value)


def _part(name: str, capabilities: dict, *, local: bool = False, row: Optional[dict] = None
          ) -> Part:
    """One ``Part`` from what a device measured (``capabilities``) and the coordinator's ``row`` for it
    (its owner's limits, whether it is available and why not, what it is doing). This machine
    (``local``) is always available, uses all its cores and its GPU, and offers nothing."""
    row = row or {}
    limits = row.get("limits") or {}
    power = capabilities.get("battery") or {}
    present = power.get("present")
    charging = power.get("charging")
    share = limits.get("max_cpu", 1.0)
    try:
        share = min(max(float(share), 0.0), 1.0)
    except (TypeError, ValueError):
        share = 1.0
    available = True if local else bool(row.get("available"))
    current = tuple(str(c).split(":", 1)[0] for c in row.get("current") or [])
    return Part(
        name=name, kind=LOCAL if local else _kind(capabilities), local=local,
        cores=_int(capabilities.get("cpu_cores")), cpu_share=1.0 if local else share,
        memory=_int((capabilities.get("memory") or {}).get("total")),
        gpus=_gpus(capabilities),
        gpu_allowed=True if local else bool(limits.get("gpu", False)),
        battery_present=present if isinstance(present, bool) else None,
        charging=charging if isinstance(charging, bool) else None,
        percent=_int(power.get("percent")),
        offers=() if local else _offers(name, row, capabilities),
        throughput=_throughput(capabilities),
        connected=True,
        available=available,
        why=None if available else (why_not(row.get("reason")) or None),
        current=current,
    )


def _rows(status) -> List[dict]:
    if isinstance(status, dict):
        status = status.get("devices") or []
    return [row for row in status or [] if isinstance(row, dict) and row.get("name")]


def _scale(value: float, low: float, high: float) -> float:
    """``value`` placed between ``low`` and ``high`` on a log scale, clamped to [0, 1]."""
    if value <= 0:
        return 0.0
    return min(max(math.log(value / low) / math.log(high / low), 0.0), 1.0)


def _gib(value: Optional[float]) -> str:
    gib = (value or 0) / GIB
    return f"{gib:.0f} GiB" if gib >= 10 else f"{gib:.1f} GiB"


def _parameters(count: int) -> str:
    return f"{count / 1e9:.1f}B" if count >= 1e9 else f"{count / 1e6:.0f}M"


# ------------------------------------------------------------------- the body
class Body:
    """The parts the self has, kept current by the owner's code (``update``)."""

    def __init__(self, local: Optional[dict] = None, *, clock=time.time):
        self._lock = threading.Lock()
        self._clock = clock
        here = local if isinstance(local, dict) else probe_here()
        self._local = _part(LOCAL, here, local=True)
        self._parts: Dict[str, Part] = {}               # the owner's devices, by name
        self._events: Deque[BodyEvent] = deque(maxlen=MAX_EVENTS)
        self._seq = 0
        self.version = 0
        self.updated: Optional[float] = None
        self._senses: Dict[str, Tuple[bool, str]] = {}   # "sight"/"hearing" -> (usable, why)
        self._absent: Tuple[str, ...] = ()               # senses it was made without
        self._world: Optional[Part] = None               # embodiment: its body in a world
        self._feeling: Dict[str, object] = {}            # embodiment: that body, as felt

    # ---------------------------------------------------------------- update
    def update(self, status) -> List[BodyEvent]:
        """Take the coordinator's status rows (``Coordinator.status()``, or the
        ``status.json`` it writes) and return the events this update caused."""
        rows = _rows(status)
        with self._lock:
            before = dict(self._parts)
            after: Dict[str, Part] = {}
            events: List[BodyEvent] = []
            seen = set()
            for row in rows:
                name = str(row["name"])
                seen.add(name)
                old = before.get(name)
                if row.get("revoked"):
                    if old is not None:
                        events.append(self._event(name, "removed",
                                                  f"{name} was removed by its owner"))
                    continue
                capabilities = row.get("capabilities")
                if row.get("connected") and isinstance(capabilities, dict):
                    new = _part(name, capabilities, row=row)
                elif old is not None:
                    new = Part(**{**_fields(old), "connected": False, "available": False,
                                  "why": None, "current": ()})
                else:
                    continue                  # enrolled, never seen: nothing measured
                after[name] = new
                events.extend(self._compare(old, new))
            for name in before:                # gone from the registry altogether
                if name not in seen:
                    events.append(self._event(name, "removed",
                                              f"{name} was removed by its owner"))
            changed = after != before
            self._parts = after
            self.updated = self._clock()
            if changed or events:
                self.version += 1
            return events

    def _compare(self, old: Optional[Part], new: Part) -> List[BodyEvent]:
        """The events between a part's last measurement and this one: joined (or rejoined), and
        unavailable too if it arrived so; otherwise left, became unavailable, or returned."""
        name, out = new.name, []
        if old is None or (new.connected and not old.connected):
            if new.connected:
                again = old is not None
                text = (f"{name} {'rejoined' if again else 'joined'} my body: a {new.kind}"
                        + (f" carrying {_listing(new)}" if _listing(new) else ""))
                out.append(self._event(name, "joined", text))
                if not new.available:
                    out.append(self._event(name, "unavailable",
                                           f"{name} is {new.state}"))
            return out
        if old.connected and not new.connected:
            out.append(self._event(name, "left", f"{name} left: it is not connected"))
        elif old.available and not new.available and new.connected:
            out.append(self._event(name, "unavailable", f"{name} is {new.state}"))
        elif not old.available and new.available and new.connected:
            out.append(self._event(name, "returned", f"{name} is available again"))
        return out

    def _event(self, part: str, kind: str, text: str) -> BodyEvent:
        self._seq += 1
        event = BodyEvent(seq=self._seq, time=self._clock(), part=part, kind=kind,
                          text=text)
        self._events.append(event)
        return event

    def view(self) -> "BodyView":
        """What the self holds: this body, read-only."""
        return BodyView(self)

    def made_without(self, names) -> None:
        """The senses the brain was made without (``vision``/``sight``, ``hearing``):
        absent by design, not unavailable — set once by the owner's code."""
        from ..modalities import WORD

        words = tuple(sorted({WORD.get(str(n), str(n)) for n in names or ()}))
        with self._lock:
            if words != self._absent:
                self.version += 1
            self._absent = words
            for word in words:
                self._senses.pop(word, None)

    def absent(self) -> Tuple[str, ...]:
        """The senses it was made without, in its own words (``sight``, ``hearing``)."""
        with self._lock:
            return self._absent

    def sense(self, name: str, available: bool, why: str = "") -> Optional[BodyEvent]:
        """Whether a sense (``sight``, ``hearing``) can be used now — set by the owner's
        code when no part serves its encoder, or one does again. An event only on a
        change, so a sense that stays dark is said once. A sense it was made without
        is not reported on at all."""
        with self._lock:
            if name in self._absent:
                return None
            before = self._senses.get(name)
            self._senses[name] = (bool(available), why)
            if before is not None and before[0] == bool(available):
                return None
            if before is None and available:
                return None                      # usable from the start: nothing to say
            self.version += 1
            if available:
                return self._event(name, "returned", f"My {name} is available again")
            return self._event(name, "unavailable",
                               f"My {name} is unavailable" + (f": {why}" if why else ""))

    def senses(self) -> Dict[str, bool]:
        """Each sense the owner's code has reported on, and whether it is usable now."""
        with self._lock:
            return {name: usable for name, (usable, _) in self._senses.items()}

    # >>> embodiment ------------------------------------------------ a world body
    def inhabit(self, world: str, name: str, form: str = "") -> BodyEvent:
        """Its body in ``world`` (called ``name`` there) becomes one of its parts.
        ``form``: which body it is (``brain/embodiment/bodies.py``'s title, e.g. "a
        humanoid robot body like Tesla's Optimus"), said when given."""
        with self._lock:
            self._world = Part(name=f"{name} in {world}", kind=WORLD_BODY)
            self._feeling = {"form": form} if form else {}
            self.version += 1
            return self._event(self._world.name, "joined",
                               f"I have a body in {world}; there I am {name}"
                               + (f", in {form}" if form else ""))

    def feel(self, reading: Dict[str, object]) -> None:
        """How its world body is now (posture, holding, energy, rest, warmth, pain,
        health, asleep) — from its own proprioception and interoception."""
        with self._lock:
            if self._world is not None:
                form = self._feeling.get("form")
                self._feeling = {**({"form": form} if form else {}), **dict(reading)}

    def leave_world(self, why: str = "") -> Optional[BodyEvent]:
        """Its world body is no longer connected (it left the world, for ``why``); the ``left`` event, or
        None when it had no connected world body."""
        with self._lock:
            if self._world is None or not self._world.connected:
                return None
            self._world = Part(**{**_fields(self._world), "connected": False,
                                  "available": False, "why": why or None})
            self.version += 1
            return self._event(self._world.name, "left",
                               f"{self._world.name} left: I am not in the world now")

    def world_body(self) -> Optional[Dict[str, object]]:
        """Its world body's name, whether it is connected, and how it feels; None without one."""
        with self._lock:
            if self._world is None:
                return None
            return {"part": self._world.name, "connected": self._world.connected,
                    **self._feeling}
    # <<< embodiment

    # --------------------------------------------------------------- reading
    def parts(self) -> Tuple[Part, ...]:
        """This machine first, then the owner's devices by name (then its world body)."""
        with self._lock:
            return ((self._local,) + tuple(self._parts[k] for k in sorted(self._parts))
                    + ((self._world,) if self._world is not None else ()))   # embodiment

    def part(self, name: str) -> Optional[Part]:
        """The part called ``name``, or None."""
        return next((p for p in self.parts() if p.name == name), None)

    def channels(self) -> Dict[str, float]:
        """``parts_available`` and ``compute_available``, each in [0, 1]; 1.0 whole."""
        parts = self.parts()
        usable = [p for p in parts if p.usable]
        fractions = []
        cores = sum(p.usable_cores for p in parts)
        if cores > 0:
            fractions.append(sum(p.usable_cores for p in usable) / cores)
        memory = sum(p.gpu_memory for p in parts)
        if memory > 0:
            fractions.append(sum(p.gpu_memory for p in usable) / memory)
        return {"parts_available": len(usable) / len(parts),
                "compute_available": sum(fractions) / len(fractions) if fractions else 1.0}

    def offered(self) -> List[Offer]:
        """Every consultant a connected part carries (aux brains and hosted models),
        usable now or not."""
        return [offer for part in self.parts() if part.connected
                for offer in part.consultants()]

    def offer(self, name: str) -> Optional[Offer]:
        """The offer the self calls ``name``, from whichever part carries it; None if no part does."""
        for part in self.parts():
            for offer in part.offers:
                if offer.name == name:
                    return offer
        return None

    def usable(self, name: str) -> Optional[bool]:
        """Whether the part carrying advisor ``name`` is usable now; None if no part
        carries it."""
        offer = self.offer(name)
        if offer is None:
            return None
        part = self.part(offer.part)
        return bool(part and part.usable)

    def events_since(self, seq: int = 0) -> List[BodyEvent]:
        """The events numbered after ``seq``, oldest first (reading them changes nothing)."""
        with self._lock:
            return [e for e in self._events if e.seq > seq]

    def recent_events(self, limit: int = 8) -> List[BodyEvent]:
        """The last ``limit`` events, oldest first."""
        with self._lock:
            return list(self._events)[-limit:]

    # ----------------------------------------------------------------- prior
    def prior(self, name: str, latency: Optional[float] = None) -> Optional[Prior]:
        """An innate prior for advisor ``name`` from what is measured about it, or
        None if no part carries it.

        Three measurements, each placed on a log scale between a weak and a strong
        end and averaged over those that exist: the model's size where its server
        reports one (0.3B to 70B parameters); the memory a model sits in — a GPU's if
        the part has one, otherwise a quarter of its RAM, since a CPU reads memory
        roughly an order of magnitude slower (1 to 128 GiB); and, once one answer has
        arrived, how long it took (120 s to 1 s). A prior, not a verdict: ``Advisors``
        weighs it as a single pseudo-answer.
        """
        offer = self.offer(name)
        if offer is None:
            return None
        part = self.part(offer.part)
        terms: List[float] = []
        basis: List[str] = []
        if offer.parameters:
            terms.append(_scale(offer.parameters, 3e8, 7e10))
            basis.append(f"{_parameters(offer.parameters)} parameters, as its server "
                         f"reports")
        if part is not None:
            memory = max((m or 0 for _, m in part.gpus), default=0)
            if memory:
                terms.append(_scale(memory / GIB, 1.0, 128.0))
                basis.append(f"a GPU with {_gib(memory)}")
            elif part.memory:
                terms.append(_scale(part.memory / 4 / GIB, 1.0, 128.0))
                basis.append(f"a CPU with {_gib(part.memory)} of memory")
        if latency is not None and latency > 0:
            terms.append(1.0 - _scale(max(float(latency), 1.0), 1.0, 120.0))
            basis.append(f"answered in {float(latency):.1f} s")
        if not terms:
            return None
        return Prior(score=round(sum(terms) / len(terms), 4), basis="; ".join(basis))

    # -------------------------------------------------------------- rendering
    def describe(self) -> str:
        """The body in first-person sentences, rendered from measured fields only."""
        parts = self.parts()
        usable = sum(1 for p in parts if p.usable)
        if len(parts) == 1:
            lines = ["My body is this machine alone."]
        else:
            lines = [f"My body has {len(parts)} parts; {usable} of them "
                     f"{'is' if usable == 1 else 'are'} usable now."]
        for part in parts:
            if part.kind != WORLD_BODY:                                  # embodiment
                lines.append(_sentence(part))
        felt = self.world_body()                                         # embodiment
        if felt is not None:
            lines.append(_world_sentence(felt))
        channels = self.channels()
        if len(parts) > 1:
            lines.append(f"I can use {channels['parts_available']:.0%} of my parts and "
                         f"{channels['compute_available']:.0%} of my compute right now.")
        with self._lock:
            dark = [(n, why) for n, (usable, why) in sorted(self._senses.items()) if not usable]
        for name, why in dark:
            lines.append(f"My {name} is unavailable now" + (f": {why}." if why else "."))
        from ..modalities import made_without

        lines.extend(made_without(self.absent()))
        return " ".join(lines)

    def snapshot(self) -> Dict[str, object]:
        """The body as JSON-ready data, for the live view."""
        parts = []
        for part in self.parts():
            parts.append({
                "name": part.name, "kind": part.kind, "local": part.local,
                "state": part.state, "usable": part.usable, "connected": part.connected,
                "why": part.why, "cores": part.cores, "cpu_share": part.cpu_share,
                "memory": part.memory,
                "gpus": [{"name": n, "memory": m} for n, m in part.gpus],
                "throughput": part.throughput,
                "battery": ({"present": part.battery_present, "charging": part.charging,
                             "percent": part.percent}
                            if part.battery_present is not None else None),
                "offers": [{k: v for k, v in asdict(o).items() if k != "part"}
                           for o in part.offers],
                "current": list(part.current),
            })
        return {"parts": parts, "channels": self.channels(), "describe": self.describe(),
                "world_body": self.world_body(),                         # embodiment
                "senses": self.senses(), "absent": list(self.absent()),
                "events": [asdict(e) for e in self.recent_events(8)],
                "version": self.version, "updated": self.updated}


# >>> embodiment
def _world_sentence(felt: Dict[str, object]) -> str:
    """Its world body in words, from what it feels of it (fields it has not felt are
    left out)."""
    if not felt.get("connected", True):
        return f"My body {felt['part']} is not connected: I am not in that world now."
    bits = []
    if felt.get("asleep"):
        bits.append("asleep")
    elif felt.get("posture"):
        bits.append(str(felt["posture"]))
    if felt.get("holding"):
        bits.append(f"holding {felt['holding']}")
    for name in ("energy", "rest", "warmth", "pain", "health"):
        if isinstance(felt.get(name), (int, float)):
            bits.append(f"{name} {float(felt[name]):.2f}")
    form = f" ({felt['form']})" if felt.get("form") else ""
    return f"I have a body: {felt['part']}{form}" + (f" — {', '.join(bits)}." if bits else ".")
# <<< embodiment


def _fields(part: Part) -> dict:
    return {f: getattr(part, f) for f in Part.__dataclass_fields__}


def _listing(part: Part) -> str:
    names = [o.name for o in part.consultants()]
    return ", ".join(names)


def _compute(part: Part) -> List[str]:
    """A part's compute, in phrases: cores (and the share it may use), memory, GPUs, throughput and
    battery."""
    bits = []
    if part.cores:
        share = ("" if part.local or part.cpu_share >= 1.0 else
                 f" (I may use {part.cpu_share:.0%} of them)")
        bits.append(f"{part.cores} CPU cores{share}")
    if part.memory:
        bits.append(f"{_gib(part.memory)} of memory")
    for name, memory in part.gpus:
        bits.append(f"{name}" + (f" with {_gib(memory)}" if memory else ""))
    if part.throughput:
        bits.append(f"{part.throughput:g} TFLOPS measured")
    if part.gpus and not part.local and not part.gpu_allowed:
        bits.append("its GPU not lent to me")
    if part.battery_present is True:
        state = ("charging" if part.charging else
                 "not charging" if part.charging is False else "charging state unknown")
        bits.append(f"battery {part.percent}%, {state}" if part.percent is not None
                    else f"a battery, {state}")
    return bits


def _offer_text(offer: Offer) -> str:
    """One offer in words: an aux brain with its backend, model, size and health, or a model with its uses."""
    if offer.role == "aux":
        health = {True: "answering", False: "not answering"}.get(offer.healthy,
                                                                  "not checked yet")
        about = [x for x in (offer.backend, offer.model) if x]
        if offer.parameters:
            about.append(f"{_parameters(offer.parameters)} parameters")
        about.append(health)
        return f"the aux brain {offer.name} ({', '.join(about)})"
    if offer.role == "model":
        uses = _join(offer.uses, "or")
        return f"the model {offer.model}" + (f" (as {uses})" if uses else "")
    return offer.name


def _sentence(part: Part) -> str:
    """One part in a first-person sentence: what it is, its compute, what it offers, what it is doing
    now, and whether it is usable."""
    head = "This machine" if part.local else f"{part.name}, a {part.kind}"
    compute = _compute(part)
    text = head + (": " + ", ".join(compute) if compute else "") + "."
    if part.local:
        return text + " It runs me."
    offers = [_offer_text(o) for o in part.offers]
    if offers:
        text += " It offers " + _join(offers) + "."
    if part.current and part.connected:
        doing = sorted({DOING.get(kind, kind) for kind in part.current})
        text += f" It is {_join(doing)} now."
    if not part.connected:
        return text + " It is not connected."
    if part.available:
        return text + " It is usable now."
    return text + f" It is {part.state}."


def _join(items: Sequence[str], last: str = "and") -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {last} " + items[-1]


class BodyView:
    """The body as the self holds it: read-only, and without any way to the devices.

    Every method reads; none changes the body or reaches a coordinator. The owner's
    code keeps the ``Body`` itself current."""

    __slots__ = ("_body",)

    def __init__(self, body: Body):
        object.__setattr__(self, "_body", body)

    def __setattr__(self, name, value):
        raise AttributeError("the body schema is read-only to the self")

    @property
    def version(self) -> int:
        """The body's version, which grows whenever it changes."""
        return self._body.version

    def parts(self) -> Tuple[Part, ...]:
        """The parts (``Body.parts``)."""
        return self._body.parts()

    def part(self, name: str) -> Optional[Part]:
        """The part called ``name`` (``Body.part``)."""
        return self._body.part(name)

    def channels(self) -> Dict[str, float]:
        """The two interoceptive channels (``Body.channels``)."""
        return self._body.channels()

    def offered(self) -> List[Offer]:
        """Every consultant a connected part carries (``Body.offered``)."""
        return self._body.offered()

    def offer(self, name: str) -> Optional[Offer]:
        """The offer the self calls ``name`` (``Body.offer``)."""
        return self._body.offer(name)

    def usable(self, name: str) -> Optional[bool]:
        """Whether the part carrying advisor ``name`` is usable now (``Body.usable``)."""
        return self._body.usable(name)

    def prior(self, name: str, latency: Optional[float] = None) -> Optional[Prior]:
        """The innate prior for advisor ``name`` (``Body.prior``)."""
        return self._body.prior(name, latency=latency)

    def events_since(self, seq: int = 0) -> List[BodyEvent]:
        """The events numbered after ``seq`` (``Body.events_since``)."""
        return self._body.events_since(seq)

    def senses(self) -> Dict[str, bool]:
        """Each sense reported on and whether it is usable (``Body.senses``)."""
        return self._body.senses()

    def recent_events(self, limit: int = 8) -> List[BodyEvent]:
        """The last ``limit`` events (``Body.recent_events``)."""
        return self._body.recent_events(limit)

    def describe(self) -> str:
        """The body in first-person sentences (``Body.describe``)."""
        return self._body.describe()

    def snapshot(self) -> Dict[str, object]:
        """The body as JSON-ready data (``Body.snapshot``)."""
        return self._body.snapshot()
