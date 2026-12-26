"""The night teacher: a teacher for the night's reading, on whatever is free, a GPU first.

The owner's rule: *use what's free, but always a GPU when one is available; a flexible system.*
The being's nights distil from a larger model of its own family when one is there. Where that
teacher comes from, in the owner's order (``choose``, which ``./hbp fit`` runs and shows):

1. **The teacher host on a card** (``./hbp fit``'s ``teacher`` part: a family model under
   transformers on a GPU PC's card, reached as the senses are), where fit placed one: a GPU.
2. **The advisor's model on a card of its own machine** with room for its layers (llama.cpp with
   ``--cpu-moe``: ~3.3 GB of a card, its routed experts in RAM, shared with the advisor's own
   server through the file both map): the ``night-teacher`` service, a second llama.cpp server on
   the advisor's GGUF giving hidden states (``--embeddings --pooling none``), the head multiplied
   by the life (``brain/llama_teacher.py``). It runs where the advisor does, on the advisor's own
   network, the one way the life reaches a model server (docs/advisor.md).
3. **The advisor's model on its machine's CPU**, with the threads the advisor has (half the cores):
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

import os
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, Optional, Sequence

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


def choose(teacher_card: Optional[Dict[str, object]], advisor: Optional[Dict[str, object]],
           cards: Sequence[Dict[str, object]], card_gb: float, trip: bool = False) -> Dict[str, object]:
    """Where tonight's teacher is, in the owner's order (the module docstring): ``teacher_card``, the
    teacher host's place (``{"machine", "card"}``) where fit gave it a card; ``advisor``, the advisor's
    place (``fit.advisor_place``'s entry) or None; ``cards``, the advisor's machine's cards with what
    each has free (``{"index", "free_gb"}``); ``card_gb``, what its layers need of a card.
    ``{"kind": "host"|"llama"|"", "machine", "card", "threads", "why"}``; ``kind`` "" when none."""
    if trip:
        return {"kind": "", "why": "on a trip the trip's own teacher teaches (./hbp trip --teacher)"}
    if teacher_card:
        return {"kind": "host", "machine": teacher_card.get("machine"), "card": str(teacher_card.get("card")),
                "why": "the teacher host's card (a GPU)"}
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


def attach(trainer, log: Callable[[str], None] = print) -> Optional[Governor]:
    """Tonight's teacher, the advisor's model where the plan places it (``ADDRESS_ENV``), for a
    night without a teacher of its own (or ``FIRST_ENV``): the trainer's teacher for this process
    only, governed. Returns the governor, or None (nothing placed, or it is not answering)."""
    name = os.environ.get(ADDRESS_ENV, "").strip()
    if not name:
        return None
    own = getattr(trainer, "teacher", None)
    if own is not None and getattr(own, "ready", False) and not os.environ.get(FIRST_ENV):
        return None
    from .teacher import LanguageTeacher, TeacherSpec

    try:
        teacher = LanguageTeacher.load(TeacherSpec(name=name, temperature=float(trainer.cfg.distillation_temperature)))
    except Exception as error:  # noqa: BLE001 — a night goes on without it
        log(f"[night teacher] not here tonight ({error})")
        return None
    if not teacher.ready or not teacher.agrees_with(trainer.tokenizer):
        log("[night teacher] not answering, or its vocabulary is not the being's: tonight without it")
        return None
    governor = Governor.from_env(log=log)
    teacher.core.governor = governor
    trainer.teacher = teacher
    log(f"[night teacher] {teacher.describe()}, slowing the night's training by at most {governor.limit:.0%}")
    return governor
