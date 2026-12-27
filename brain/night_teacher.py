"""The night teacher: a teacher for the night's reading, on whatever is free, a GPU first.

The owner's rule: *use what's free, but always a GPU when one is available; a flexible system.*
The being's nights distil from a larger model of its own family when one is there. Where that
teacher comes from, in the owner's order (``choose``, which ``./hbp fit`` runs and shows):

1. **The teacher host on a card** (``./hbp fit``'s ``teacher`` part: a family model under
   transformers on a GPU PC's card, reached as the senses are), where fit placed one: a GPU.
2. **A teacher host by night on the card its senses hold by day** (the owner's laptop's RTX 2060):
   after the day is relived the senses rest (``rest_senses``: the feature hosts let their encoders
   go), and the largest of the family that fits that card (``teachers.largest_teacher``: the 2B in
   4-bit on 6 GB) is hosted there by the teacher worker beside them, through the distributed
   layer the feature host already uses (an enrolled device, its own join code, TLS-PSK: no new
   network). In the morning the life asks it to let the model go (``release_models``; idle, it
   lets go itself) and the senses come back before it wakes (``wake_senses``). Beside it the
   advisor's model keeps teaching on what is free (below): the two together (``Choir``).
3. **The advisor's model on a card of its own machine** with room for its layers (llama.cpp with
   ``--cpu-moe``: ~3.3 GB of a card, its routed experts in RAM, shared with the advisor's own
   server through the file both map): the ``night-teacher`` service, a second llama.cpp server on
   the advisor's GGUF giving hidden states (``--embeddings --pooling none``), the head multiplied
   by the life (``brain/llama_teacher.py``). It runs where the advisor does, on the advisor's own
   network, the one way the life reaches a model server (docs/advisor.md).
4. **The advisor's model on its machine's CPU**, with the threads the advisor has (half the cores):
   what the night's own training leaves.

Nothing on a trip (the trip has its own teacher: ``./hbp trip --teacher``), and nothing where no
advisor is placed. The plan (``brain/placement.py``: its ``night_teacher``) is what ``./hbp fit
--apply`` chose or the owner set (``./hbp place night-teacher MACHINE[:CARD]``, or ``off``).

**It never slows the night's own training past a limit** (``Governor``). Every step of the night's
training is timed, its wait for the teacher included; the steps the teacher did not touch are the
baseline of their kind (at the start of the night, whenever it is not computing, and in a few probe
steps every ``PROBE_EVERY``). What the steps it touched took over that baseline is its cost, and it
is asked again only while its cost is within ``limit`` of the night's training time, one request at
a time: a teacher on a card of its own is asked at every step; one on cores the training needs, or
one slow to answer, as often as the limit allows. So it takes more when the cores or the card are
free and less when training needs them. The limit is ``./hbp fit --measure``'s (``speed.tune_teacher_limit``: never under the noise of
a step's own time), or the owner's setting, or ``LIMIT``.

**On by default**: where the plan places it, ``./hbp up`` starts it and tells the life
(``ADDRESS_ENV``); a night without a teacher of its own takes it (``attach``), and one with its own
keeps that unless the owner prefers this one (``FIRST_ENV``). Never saved into the brain's config.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from collections import deque
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Sequence

#: The slowdown of the night's own training it may cause, without a measured one.
LIMIT = 0.10
#: Fewest CPU threads it computes with.
MIN_THREADS = 2
#: Teacher-free steps the baseline is the median of; steps the slowdown is judged on.
BASELINE_STEPS = 6
JUDGED_STEPS = 4
#: Every this many taught steps, ``PROBE_STEPS`` without it: the baseline kept current.
PROBE_EVERY = 200
PROBE_STEPS = 3

#: The life's settings (``./hbp up``'s life.env): its address (``llama:<url>#<gguf>``), its limit,
#: and whether it comes before a teacher of the night's own.
ADDRESS_ENV = "HBP_NIGHT_TEACHER"
LIMIT_ENV = "HBP_NIGHT_TEACHER_LIMIT"
FIRST_ENV = "HBP_NIGHT_TEACHER_FIRST"
#: The night teacher's server (deploy/compose.yaml, service night-teacher): its port on the
#: advisor's network.
PORT = 8091
#: A teacher host by night (``remote:auto:<model>``), and whether the senses rest for it.
HOST_ENV = "HBP_NIGHT_TEACHER_HOST"
REST_ENV = "HBP_NIGHT_SENSES_REST"
#: What its parts must be, for a card whose memory is free at night: the senses' encoders alone
#: (their host lets them go: ``rest_senses``).
RESTING = ("senses",)
#: A teacher host by night lets its model go this long after the last request (the worker's
#: ``--release-after``), should the morning's word not reach it.
RELEASE_AFTER = 900
#: The advisor yields for a night (``advisor_yields``): where the life says so to its server and the
#: night teacher's (deploy/compose.advisor.yaml: a volume the life writes and they read), and how much
#: of the machine's RAM it gives back then (``./hbp up``: its weights and working memory).
CONTROL_ENV = "HBP_ADVISOR_CONTROL"
CONTROL = "/run/hbp-advisor"
YIELD_FILE = "yield"
ADVISOR_NIGHT_ENV = "HBP_ADVISOR_NIGHT_GB"


def choose(teacher_card: Optional[Dict[str, object]], advisor: Optional[Dict[str, object]],
           cards: Sequence[Dict[str, object]], card_gb: float, trip: bool = False,
           resting: Sequence[Dict[str, object]] = ()) -> Dict[str, object]:
    """Where tonight's teacher is, in the owner's order (the module docstring): ``teacher_card``, the
    teacher host's place (``{"machine", "card"}``) where fit gave it a card; ``resting``, the cards whose
    senses rest at night and the teacher each would hold then (``{"machine", "index", "model",
    "gb"}``); ``advisor``, the advisor's place (``fit.advisor_place``'s entry) or None; ``cards``, the
    advisor's machine's cards with what each has free (``{"index", "free_gb"}``); ``card_gb``, what its
    layers need of a card. ``{"kind": "host"|"llama"|"", "machine", "card", "threads", "why"}``, a host
    by night with its ``model``, ``night_only`` and the advisor's model ``beside`` it; ``kind`` "" when
    none."""
    if trip:
        return {"kind": "", "why": "on a trip the trip's own teacher teaches (./hbp trip --teacher)"}
    if teacher_card:
        return {"kind": "host", "machine": teacher_card.get("machine"), "card": str(teacher_card.get("card")),
                "why": "the teacher host's card (a GPU)"}
    if resting:
        card = max(resting, key=lambda c: (float(c.get("gb") or 0.0), str(c.get("machine"))))
        out = {"kind": "host", "machine": card.get("machine"), "card": str(card.get("index")),
               "model": str(card.get("model")), "quantize": "4bit", "night_only": True,
               "why": (f"its senses rest at night: card {card.get('index')}'s room holds "
                       f"{str(card.get('model')).split('/')[-1]} in 4-bit ({float(card.get('gb') or 0):.1f} GB)")}
        beside = choose(None, advisor, cards, card_gb) if advisor else {}
        if beside.get("kind"):
            out["beside"] = beside
        return out
    if not advisor:
        return {"kind": "", "why": "no advisor is placed, whose model it would be"}
    threads = max(MIN_THREADS, int(advisor.get("threads") or MIN_THREADS))
    roomy = sorted((c for c in cards if float(c.get("free_gb", 0.0)) >= card_gb),
                   key=lambda c: -float(c.get("free_gb", 0.0)))
    if roomy:
        card = roomy[0]
        return {"kind": "llama", "machine": advisor.get("machine"), "card": str(card["index"]), "threads": threads,
                "card_gb": round(card_gb, 1),
                "why": f"card {card['index']} has {float(card['free_gb']):.1f} GB free for its layers: a GPU first"}
    return {"kind": "llama", "machine": advisor.get("machine"), "card": "cpu", "threads": threads,
            "why": f"no card of {advisor.get('machine')} has {card_gb:.1f} GB free: the advisor's share of its CPU"}


def words(entry: Optional[Dict[str, object]]) -> str:
    """The night teacher in a line, for ``./hbp fit`` and the console."""
    entry = entry or {}
    if entry.get("off"):
        return "by night, its teacher: off (the owner's choice)"
    if not entry.get("kind"):
        return f"by night, its teacher: none ({entry.get('why', 'not placed')})"
    if entry["kind"] == "host" and entry.get("night_only"):
        beside = entry.get("beside") or {}
        also = ""
        if beside.get("kind") == "llama":
            where = (f"{beside.get('machine')}'s CPU" if str(beside.get("card")) == "cpu"
                     else f"card {beside.get('card')} of {beside.get('machine')}")
            also = (f"; beside it, the advisor's model on {where}, {beside.get('threads')} threads, as far as "
                    f"slowing the night's training by at most {float(entry.get('limit') or LIMIT):.0%} allows")
        return (f"by night, its teacher: {str(entry.get('model')).split('/')[-1]} in 4-bit on card "
                f"{entry.get('card')} of {entry.get('machine')}, its senses resting there after the day is "
                f"relived{also}")
    if entry["kind"] == "host":
        return f"by night, its teacher: the teacher host on card {entry.get('card')} of {entry.get('machine')}"
    machine = entry.get("machine")
    where = f"{machine}'s CPU" if str(entry.get("card")) == "cpu" else \
        f"card {entry.get('card')} of {machine}, its experts in RAM"
    why = f" ({entry['why']})" if entry.get("why") else ""
    return (f"by night, its teacher: the advisor's model on {where}, {entry.get('threads')} threads, slowing "
            f"the night's training by at most {float(entry.get('limit') or LIMIT):.0%}{why}")


@dataclass
class Governor:
    """Keeps the night teacher from slowing the night's own training past ``limit``, over the
    night: the trainer reports every step (``observe``: its kind, its time, whether it was taught);
    the teacher asks before each request (``allow``) and says when it is done (``done``).

    A step the teacher touched (taught, or run while it was computing) costs what it took over the
    baseline of its kind (the median of steps it did not touch); a request is allowed only while
    those costs are within ``limit`` of all the night's training time, one request at a time. So a
    teacher that costs little (a card of its own, idle cores) is asked at every step, and one that
    costs much (cores the training needs, or slow answers it waits for) only as often as the limit
    allows: it takes more when they free up and less when training needs them."""

    limit: float = LIMIT
    log: Callable[[str], None] = print
    alone: Dict[str, Deque[float]] = field(default_factory=dict)
    cost: float = 0.0
    elapsed: float = 0.0
    in_flight: int = 0
    touched: bool = False
    since_probe: int = 0
    probing: int = 0
    asked: int = 0
    skipped: int = 0
    refused: int = 0

    @classmethod
    def from_env(cls, log: Callable[[str], None] = print) -> "Governor":
        """The limit ``./hbp fit --measure`` set or the owner chose (``LIMIT_ENV``), else ``LIMIT``."""
        try:
            limit = float(os.environ.get(LIMIT_ENV, "") or LIMIT)
        except ValueError:
            limit = LIMIT
        return cls(limit=limit if 0.0 < limit < 10.0 else LIMIT, log=log)

    def baseline(self, kind: str = "text") -> Optional[float]:
        """A ``kind`` step's time without the teacher, lately (None until ``BASELINE_STEPS``)."""
        steps = self.alone.get(kind) or ()
        return statistics.median(steps) if len(steps) >= BASELINE_STEPS else None

    def observe(self, kind: str, seconds: float, taught: bool) -> None:
        """One step of the night's own training (``kind``: text, media, speech, world) took
        ``seconds``, its wait for the teacher included; ``taught``: whether its targets were in it."""
        seconds = float(seconds)
        self.elapsed += seconds
        affected = taught or self.touched or self.in_flight > 0
        self.touched = False
        if not affected:
            self.alone.setdefault(kind, deque(maxlen=4 * BASELINE_STEPS)).append(seconds)
            if kind == "text" and self.probing:
                self.probing -= 1
            return
        base = self.baseline(kind)
        if base is not None:
            self.cost += seconds - base
        if taught:
            self.since_probe += 1
            if self.since_probe >= PROBE_EVERY:
                self.since_probe, self.probing = 0, PROBE_STEPS

    @property
    def share(self) -> float:
        """What the teacher has cost of the night's training time so far."""
        return max(0.0, self.cost) / max(self.elapsed, 1e-9)

    def allow(self) -> bool:
        """Whether the teacher may be asked now: a text baseline measured, no request still being
        answered, no probe under way, and its cost within ``limit``."""
        if self.baseline("text") is None or self.in_flight or self.probing:
            self.skipped += 1
            return False
        if self.cost > self.limit * self.elapsed:
            self.refused += 1
            self.skipped += 1
            return False
        self.asked += 1
        self.in_flight += 1
        self.touched = True
        return True

    def done(self) -> None:
        """A request it allowed was answered (or withdrawn)."""
        self.in_flight = max(0, self.in_flight - 1)
        self.touched = True

    def report(self) -> Dict[str, object]:
        """What it did tonight, for the night's report."""
        base = self.baseline("text")
        return {"asked": self.asked, "skipped": self.skipped, "over_limit": self.refused, "limit": self.limit,
                "cost": round(self.share, 3), "baseline_s": None if base is None else round(base, 3)}


class Choir:
    """Tonight's two teachers together, as one teacher's core: the host on a card (``host``, a
    ``LanguageTeacher`` whose core is remote) is asked for every step the advisor's model is not;
    the advisor's model (``advisor``, the llama.cpp teacher, its ``Governor`` attached) for each step
    its limit allows, the stronger of the two. The trainer sees one remote teacher."""

    remote = True
    quantization = "a teacher host and the advisor's model"

    def __init__(self, host, advisor):
        # The host's own core (the host teacher's core becomes this choir) and its words.
        self.host_core = host.core
        self.host_words = host.describe()
        self.advisor = advisor
        self.governor = getattr(advisor.core, "governor", None)
        self.asked = {"host": 0, "advisor": 0}
        self.collected = ""             # whose targets the step being trained has

    @property
    def mismatch(self) -> str:
        """Why the host's model does not speak the brain's vocabulary, once a device said so."""
        return str(getattr(self.host_core, "mismatch", None) or "")

    @property
    def model(self) -> str:
        """The host's model."""
        return str(getattr(self.host_core, "model", "") or "")

    @property
    def served(self) -> int:
        """Answers the host gave."""
        return int(getattr(self.host_core, "served", 0) or 0)

    def agrees(self, student) -> bool:
        """Whether both speak the brain's vocabulary (the host's was checked as it was loaded)."""
        return not self.mismatch and bool(self.advisor.agrees_with(student))

    def request(self, tokens, k: int, temperature: float, subvocab=None):
        """Tonight's targets for ``tokens``: the advisor's where its limit allows (its request then
        is already under way), else the host's."""
        asked = self.advisor.core.request(tokens, k, temperature, subvocab)
        member = "advisor"
        if asked.done() and not asked.cancelled() and asked.exception() is None and asked.result() is None:
            asked = self.host_core.request(tokens, k, temperature, subvocab)
            member = "host"
        asked.member = member  # type: ignore[attr-defined]
        self.asked[member] += 1
        return asked

    def _core(self, future):
        return self.advisor.core if getattr(future, "member", "host") == "advisor" else self.host_core

    def wait(self, future):
        """The targets a ``request`` future holds, waited for as its own teacher waits."""
        out = self._core(future).wait(future)
        self.collected = getattr(future, "member", "host") if out is not None else ""
        return out

    def cancel(self, future) -> None:
        """Withdraw a request not yet begun."""
        self._core(future).cancel(future)

    def observe_step(self, kind: str, seconds: float, taught: bool) -> None:
        """A step's time, for the advisor's governor (what the host's teaching costs is the night's
        baseline: the advisor is held to its limit beside it)."""
        observe = getattr(self.advisor.core, "observe_step", None)
        if observe is not None:
            observe(kind, seconds, bool(taught and self.collected == "advisor"))
        self.collected = ""

    def describe(self) -> str:
        """Both, in a line."""
        return f"{self.host_words}; beside it, as its limit allows, {self.advisor.describe()}"

    def release(self) -> List[str]:
        """The morning: the host lets its model go (``RemoteTeacherCore.release``)."""
        release = getattr(self.host_core, "release", None)
        return release() if release is not None else []


@dataclass
class Tonight:
    """What ``attach`` gave tonight's trainer: the teachers, the advisor's governor (or None), and
    what the morning must do (``release``)."""

    host: object = None
    governor: Optional[Governor] = None
    log: Callable[[str], None] = print

    def report(self) -> Dict[str, object]:
        """What tonight's teachers did, for the night's report."""
        out: Dict[str, object] = dict(self.governor.report()) if self.governor is not None else {}
        if self.host is not None:
            core = getattr(self.host, "core", None)
            out["host"] = str(getattr(core, "model", "") or getattr(core, "name", ""))
            out["host_served"] = int(getattr(core, "served", 0) or 0)
        return out

    def release(self) -> List[str]:
        """The morning: the host lets its model go, and its card with it, before the senses come
        back to that card. The names let go."""
        release = getattr(getattr(self.host, "core", None), "release", None)
        if release is None:
            return []
        let_go = release()
        self.log(f"[night teacher] the teacher host let {', '.join(let_go) or 'nothing'} go for the morning")
        return let_go


def _answering(teacher) -> bool:
    """Whether a remote teacher has a device that hosts it now (a local one always answers)."""
    capable = getattr(getattr(teacher, "core", None), "_capable", None)
    try:
        return bool(capable("teacher_targets")) if capable is not None else True
    except Exception:  # noqa: BLE001
        return False


def attach(trainer, log: Callable[[str], None] = print, advisor: bool = True) -> Optional[Tonight]:
    """Tonight's teachers where the plan places them, for a night without a teacher of its own that
    answers (or ``FIRST_ENV``): a teacher host by night (``HOST_ENV``) and the advisor's model
    (``ADDRESS_ENV``, governed; not on a night the advisor yields its memory, ``advisor`` False),
    together where both are (``Choir``): the trainer's teacher for this process only. Returns what
    tonight has (``Tonight``), or None (nothing placed or answering)."""
    host_name = os.environ.get(HOST_ENV, "").strip()
    name = os.environ.get(ADDRESS_ENV, "").strip() if advisor else ""
    if not (name or host_name):
        return None
    own = getattr(trainer, "teacher", None)
    if own is not None and getattr(own, "ready", False) and _answering(own) and not os.environ.get(FIRST_ENV):
        return None
    from .teacher import LanguageTeacher, TeacherSpec

    temperature = float(trainer.cfg.distillation_temperature)

    def load(spec: TeacherSpec):
        try:
            teacher = LanguageTeacher.load(spec)
        except Exception as error:  # noqa: BLE001 — a night goes on without it
            log(f"[night teacher] {spec.name} not here tonight ({error})")
            return None
        if not teacher.ready or not teacher.agrees_with(trainer.tokenizer):
            log(f"[night teacher] {spec.name} is not answering, or its vocabulary is not the being's")
            return None
        return teacher

    host = load(TeacherSpec(name=host_name, quantize="4bit", device="cuda", temperature=temperature)) \
        if host_name else None
    advisor = load(TeacherSpec(name=name, temperature=temperature)) if name else None
    governor = None
    if advisor is not None:
        governor = Governor.from_env(log=log)
        advisor.core.governor = governor
    if host is not None and advisor is not None:
        host.core = Choir(host, advisor)
        trainer.teacher = host
    elif host is not None or advisor is not None:
        trainer.teacher = host if host is not None else advisor
    else:
        return None
    limit = f", slowing the night's training by at most {governor.limit:.0%}" if governor is not None else ""
    log(f"[night teacher] {trainer.teacher.describe()}{limit}")
    return Tonight(host=trainer.teacher if host is not None else None, governor=governor, log=log)


def rest_senses(features, log: Callable[[str], None] = print) -> bool:
    """After the day is relived: where the plan hosts a teacher by night on the card the senses hold
    (``REST_ENV``), the senses rest (``HostFeatures.rest``: every feature host lets its encoders go).
    Whether they rest."""
    if not os.environ.get(REST_ENV) or not hasattr(features, "rest"):
        return False
    try:
        features.rest()
    except Exception as error:  # noqa: BLE001 — the teacher host then finds no room, and says so
        log(f"[senses] could not rest ({error}); the teacher host by night may find no room")
        return False
    return True


def wake_senses(features, tonight: Optional[Tonight], log: Callable[[str], None] = print) -> bool:
    """The morning, before it wakes: the teacher host lets its model go (``Tonight.release``), then the
    senses come back (``HostFeatures.wake``). Whether they were resting."""
    if getattr(features, "resting", None) is None:
        return False
    if tonight is not None:
        try:
            tonight.release()
        except Exception as error:  # noqa: BLE001 — it lets go itself when idle (RELEASE_AFTER)
            log(f"[night teacher] the teacher host was not asked to let go ({error})")
    features.wake()
    return True


# ------------------------------------------------------------------ the advisor yields for a night
def _control() -> Path:
    return Path(os.environ.get(CONTROL_ENV) or CONTROL) / YIELD_FILE


def advisor_yields(why: str, log: Callable[[str], None] = print) -> bool:
    """Tonight the advisor yields its memory to the night's training (``NightPlan.advisor_yields``:
    with it resident the night would rest, or train less than it can): its server and the night
    teacher's let their model go until ``advisor_back`` (their entrypoints watch for the file this
    writes), and a consult meanwhile says it is asleep tonight (``advisor_asleep``). Whether it was
    told (a machine without the advisor's control folder: not)."""
    path = _control()
    if not path.parent.is_dir():
        return False
    try:
        path.write_text(json.dumps({"why": str(why), "since": time.time()}), encoding="utf-8")
    except OSError as error:
        log(f"[advisor] could not tell the advisor to yield ({error}); tonight's plan counts it gone")
        return False
    log(f"[advisor] it yields its memory to tonight's training: {why}")
    return True


def advisor_back(log: Callable[[str], None] = print) -> bool:
    """Before it wakes: the advisor's server (and the night teacher's) start again. Whether it had
    yielded."""
    path = _control()
    if not path.exists():
        return False
    try:
        path.unlink()
    except OSError as error:
        log(f"[advisor] could not call the advisor back ({error})")
        return False
    log("[advisor] back for the day")
    return True


def advisor_asleep() -> str:
    """Why the advisor cannot be consulted tonight ("" when it can): it yielded its memory."""
    return ("it is asleep tonight: it gave its memory to the night's training, and is back by morning"
            if _control().exists() else "")
