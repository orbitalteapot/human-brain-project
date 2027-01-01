"""Improving itself: it reads where it is weakest, chooses how to get better, keeps what works.

The owner's expectation is that it uses its tools actively to improve itself. This is
how, every night (the ``improve`` phase of ``night.py``) and on demand.

**What to improve is measured, not guessed.** A cycle begins with a survey
(``brain/eval/improvement.survey``): every family it can be quizzed on, on structures it
never practises; whether its "will I get this right?" comes out right; whether its
confidence separates right from wrong (calibration); how much of held-out text it would
have said itself; and anything else registered with :func:`register_probe` (an embodied
or memory battery, where the brain has one). What it lived by day — competence from
conversation and practice in its self-model — is read beside it. Each is put on one
scale, the share of the way from chance to perfect, and the weakest is the target. The
reason is stated in a sentence and logged: what it scored, against what chance, on how
many items, and whether it overrates itself there. A target it has failed to move three
times running is set aside for two nights, as a person puts down what is not yielding.

**How to improve is its choice among four means**, each measured before and after on the
target and on a control domain it was not aimed at, kept only if the target rose more
than the control (``improvement.judge``), and credited — the way it learns which advisor
to ask and which way of training pays — so that over its life it learns which means
work for which kind of weakness:

* **practice** — questions of the target family lived as turns (its policy may look
  again, ask, recall, think, consult, or use a helper it wrote for that family), then
  learned from through sleep's guarded step; undone whole if the target did not rise;
* **helper** — it writes a small program for the target: its voice writes one from
  examples when it has a voice, and otherwise it tries the helpers it knows how to write
  (a calculator, a weekday counter, a list sorter). Each candidate is approved by itself
  only where the owner allows it and containment holds (``ToolBox.self_approve``: your
  files hidden, no network, nothing writable outside its own directory), first in a
  scratch toolbox, and must pass tests of its own — the right answers to questions it
  practises — before it is measured. It is installed only if *using* it raised held-out
  accuracy beyond the control. It then appears in its tool catalogue and is used by day;
* **code** — a change to its own code for the target, written by the owner's code writer
  where there is one (``code_writer``: the Claude model the owner chose, asked at night through
  ``world/code_relay.py``), else by its voice (``Mind.write_change``), and the gate decides (the
  whole test suite, contained). The gate is a process of its own, as another account
  (``brain/guard/gatekeeper.py``): this side only sends the diff and reads the verdict, and
  cannot write its code itself. A
  change kept in ``auto`` mode runs from the next start, so its effect is measured the
  following night, against the same control, and a change that made things worse is
  undone with the gate's undo, asked of the same process;
* **tune** — its core trained on the target's material the way the Tuner has learned
  works for it (``tuning.py``), growth included, under sleep's guard.

**It uses what it made.** Each night it lives a few questions of every family it has a
helper for, with ``use_tool`` offered to its policy and credited by whether the answer
it then gave was right; how often it reached for the helper and how right it was when it
did and did not are logged (``<checkpoint>.tooluse.jsonl``). By day a helper is in its
catalogue, and with no voice to propose a call its policy's ``use_tool`` calls its
helpers directly with what it heard.

**It keeps to its time.** Every part of a cycle has a deadline cut from the phase's budget,
and looks at it between items, whatever the brain's size: the survey a third of what is left
(an item of each family in turn, so a survey cut short still covers them all, and before and
after are compared on the items both scored), the lived tool session and the measurement of
an earlier code change a share each, the means what is left but the time to measure again,
and the gate's test run what is left when the change is proposed. What the deadline cut short
is said in the report (``cut_short``) and its summary: how many items per family the survey
scored, of how many.

**What it cannot touch.** The measurement, the item families and the judgement are in
``brain/eval/``, which the gate will not let it change; the night that runs this phase
and practice's scoring are protected too. This module — how it chooses — is its own to
change, through the gate, under tests it cannot edit.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..eval import improvement as M
from . import practice as P

PROCESS_STARTED = time.time()

MEANS: Tuple[str, ...] = ("practice", "helper", "tune", "code")
#: Shares of what is left of a cycle's time: measuring an earlier code change, living with
#: its helpers, and the survey of where it is weakest (the rest: a means, and measuring again).
SETTLE_SHARE, LIVED_SHARE, SURVEY_SHARE = 0.15, 0.1, 1.0 / 3.0
#: Less than this many seconds to train in is no time to train: nothing is started.
MIN_LEARN_SECONDS = 1.0
DESCRIBED = {"practice": "practise it", "helper": "write a helper for it",
             "tune": "tune its core on it", "code": "change its own code for it"}
#: Lived domains with no measure at night: read and reported, never a target here.
DAY_ONLY = ("using_tools", "writing_tools")


# ------------------------------------------------------------------ settings
@dataclass
class ImproveConfig:
    """How a cycle of improving itself runs: how many items a survey and each means use, what a
    helper must pass, the forgetting allowed, when a target that does not move is set aside and
    for how long, and the least time a code change is given."""

    n: int = 24                     # items per domain in a survey
    practice_items: int = 60        # questions lived by the practice means
    examples: int = 8               # its own tests of a helper (practised questions)
    helper_pass: float = 0.8        # share of its tests a helper must pass
    lived_items: int = 8            # questions per helper family lived each night
    max_forgetting: float = 0.02
    batch_size: int = 4
    eval_windows: int = 16
    max_steps: Optional[int] = None
    set_aside_after: int = 3        # failed cycles in a row on one target ...
    set_aside_nights: int = 2       # ... and it is put down for this many nights
    min_code_minutes: float = 5.0   # a code change needs time for the whole suite
    families: Optional[Tuple[str, ...]] = None   # what a survey quizzes (default: every family)


# ------------------------------------------------------------------ weaknesses
@dataclass
class Weakness:
    """One thing measured about it tonight (or lived by day): its value against chance, on how
    many items, whether held out, how much it overrates itself there, and whether it can be
    measured at night at all."""

    domain: str
    value: float
    chance: float
    n: int
    source: str = "measured tonight"     # or "lived"
    held_out: bool = True
    overconfidence: float = 0.0
    measurable: bool = True

    @property
    def score(self) -> float:
        """Where it stands on one scale: the share of the way from chance (0) to perfect (1)."""
        return (self.value - self.chance) / max(1.0 - self.chance, 1e-6)

    @property
    def kind(self) -> str:
        """The kind of weakness this is (``kind_of``)."""
        return kind_of(self.domain)


def question_family(domain: str) -> str:
    """The family of questions ``domain`` asks, if it is one (self-prediction is not: it
    wraps the others)."""
    family = M.family_of(domain)
    return family if family and family != "self_prediction" else ""


def kind_of(domain: str) -> str:
    """The kind of weakness a domain is, which credit is shared across: self-prediction, a tool
    family, a question family, calibration, conversation, or other."""
    family = M.family_of(domain)
    if domain == M.SELF_PREDICTION:
        return "self_prediction"
    if family and M.is_tool_family(family):
        return "tool_family"
    if family:
        return "family"
    if domain == M.CALIBRATION:
        return "calibration"
    if domain == M.CONVERSATION:
        return "conversation"
    return "other"


#: Further measures: domain -> (probe, the means that apply). A probe takes the cycle's
#: context and returns an ``improvement.Score`` or None (not measurable now: a brain with no
#: body has no body to test). This is where an embodied battery or a memory battery joins
#: what it reads about itself: ``brain/eval/probes.py``'s are registered below. A probe that
#: takes them is given the survey's ``deadline`` (looked at before every item, as the survey
#: does), ``limit`` (the items an earlier survey it is compared with scored) and ``seed``.
PROBES: Dict[str, Tuple[Callable[..., Optional[M.Score]], Tuple[str, ...]]] = {}
#: The items each probe plans, when it said (what a survey cut short by its deadline is
#: measured against).
PROBE_ITEMS: Dict[str, int] = {}


def register_probe(domain: str, probe: Callable[..., Optional[M.Score]],
                   means: Sequence[str] = ("tune", "code"), items: Optional[int] = None) -> None:
    """Add a further measure to every survey: ``probe`` for ``domain``, with the means that can
    apply to it and, when known, how many items it plans."""
    PROBES[domain] = (probe, tuple(m for m in means if m in MEANS))
    if items is not None:
        PROBE_ITEMS[domain] = int(items)


def register_standard_probes() -> List[str]:
    """The body and memory batteries (``brain/eval/probes.py``) in the night's survey; each
    measures only a brain that has what it tests. Returns their domains."""
    from ..eval.probes import STANDARD

    for domain, (probe, items, means) in STANDARD.items():
        register_probe(domain, probe, means, items=items)
    return list(STANDARD)


def _probe(probe, ctx: "Context", **given) -> Optional[M.Score]:
    """``probe(ctx, ...)`` with only the keywords it takes (one written for ``probe(ctx)``
    alone still works, and is not cut short by the deadline)."""
    import inspect

    try:
        accepted = inspect.signature(probe).parameters
    except (TypeError, ValueError):
        return probe(ctx)
    if any(p.kind == p.VAR_KEYWORD for p in accepted.values()):
        return probe(ctx, **given)
    return probe(ctx, **{k: v for k, v in given.items() if k in accepted})


def weaknesses(measured: M.Survey, self_model=None, extra: Dict[str, M.Score] = None) -> List[Weakness]:
    """Everything it knows about where it fails: tonight's measurements first, and what
    it lived (its self-model's competence) for whatever was not measured tonight."""
    found: Dict[str, Weakness] = {}
    competence = getattr(self_model, "competence", {}) or {}
    for domain, score in list(measured.scores.items()) + list((extra or {}).items()):
        lived = competence.get(domain)
        found[domain] = Weakness(domain, score.value, score.chance, score.n,
                                 held_out=score.held_out,
                                 overconfidence=float(lived.overconfidence) if lived and lived.attempts >= 20 else 0.0)
    for domain, entry in competence.items():
        if domain in found or entry.attempts < 20:
            continue
        found[domain] = Weakness(domain, entry.accuracy, 0.0, entry.attempts, source="lived",
                                 held_out=False, overconfidence=entry.overconfidence,
                                 measurable=False)
    return sorted(found.values(), key=lambda w: w.score)


# ------------------------------------------------------------------ what it has learned
@dataclass
class Record:
    """What one means has done for one domain: how often tried, the total outcome, how often kept."""

    tries: int = 0
    total: float = 0.0
    kept: int = 0

    @property
    def mean(self) -> float:
        """The mean outcome (0 before it is tried)."""
        return self.total / self.tries if self.tries else 0.0


@dataclass
class Improver:
    """What it has learned about improving itself, and what is still in flight."""

    records: Dict[str, Dict[str, Record]] = field(default_factory=dict)  # domain -> means
    history: List[Dict[str, object]] = field(default_factory=list)
    helpers: Dict[str, Dict[str, object]] = field(default_factory=dict)  # name -> what it is for
    awaiting: Optional[Dict[str, object]] = None   # a code change measured at the next start
    aside: Dict[str, int] = field(default_factory=dict)                  # domain -> nights left
    cycles: int = 0
    seed: int = 0

    # ---------------------------------------------------------------- target
    def choose_target(self, found: Sequence[Weakness], min_n: int = 6) -> Tuple[Optional[Weakness], str]:
        """The weakest of what it can measure (on at least ``min_n`` items), skipping what it has
        set aside unless that is all there is, and the reason, as a sentence."""
        candidates = [w for w in found if w.measurable and w.n >= min_n]
        if not candidates:
            return None, "nothing it can measure has enough items yet"
        usable = [w for w in candidates if self.aside.get(w.domain, 0) <= 0] or candidates
        target = min(usable, key=lambda w: (w.score, -w.overconfidence))
        unit = "of held-out text it would have said itself" if target.domain == M.CONVERSATION else (
            "AUROC" if target.domain == M.CALIBRATION else "right")
        reason = (f"{target.domain} is its weakest: {target.value:.0%} {unit} where chance is "
                  f"{target.chance:.0%}, over {target.n} "
                  f"{'held-out ' if target.held_out else ''}items measured tonight — the "
                  f"lowest of the {len(candidates)} things it measured")
        if target.overconfidence > 0.1:
            reason += ", and it overrates itself there"
        put_down = sorted(d for d in self.aside if self.aside[d] > 0 and d != target.domain)
        if put_down:
            reason += f" (set aside for now: {', '.join(put_down)})"
        lived = [w for w in found if not w.measurable and w.score <= target.score]
        if lived:
            reason += (f"; by day it is weaker still at {', '.join(w.domain for w in lived)}, "
                       f"which it cannot measure tonight")
        return target, reason

    # ----------------------------------------------------------------- means
    def record(self, domain: str, means: str) -> Record:
        """The record of ``means`` on ``domain``, made on first use."""
        return self.records.setdefault(domain, {}).setdefault(means, Record())

    def kind_mean(self, kind: str, means: str) -> Tuple[float, int]:
        """The mean outcome of ``means`` over every domain of ``kind``, and how many tries that
        is."""
        rows = [r[means] for d, r in self.records.items() if kind_of(d) == kind and means in r]
        tries = sum(r.tries for r in rows)
        return (sum(r.total for r in rows) / tries if tries else 0.0), tries

    def choose_means(self, domain: str, feasible: Dict[str, str], temperature: float = 1.0
                     ) -> Tuple[Optional[str], str]:
        """``feasible``: means -> "" if it can be tried now, else why not."""
        options = [m for m in MEANS if not feasible.get(m)]
        if not options:
            return None, "no means can be tried tonight: " + "; ".join(
                f"{m}: {why}" for m, why in feasible.items() if why)
        kind = kind_of(domain)
        untried = [m for m in options if self.record(domain, m).tries == 0]
        if untried:
            # What worked for this kind of weakness elsewhere goes first.
            ranked = sorted(untried, key=lambda m: (-self.kind_mean(kind, m)[0], MEANS.index(m)))
            pick = ranked[0]
            mean, tries = self.kind_mean(kind, pick)
            return pick, ("not tried on it yet" + (f"; on other {kind.replace('_', ' ')} weaknesses it "
                                                    f"averaged {mean:+.1%} over {tries}" if tries else ""))
        rng = random.Random(self.seed + self.cycles)
        # Outcomes are shares of the way to perfect (a cycle moves one by hundredths): at
        # temperature 1, a means whose mean is 0.05 better is e times as likely.
        scale = max(float(temperature), 0.05) * 0.05
        weights = [math.exp(self.record(domain, m).mean / scale) for m in options]
        pick = rng.choices(options, weights=weights)[0]
        entry = self.record(domain, pick)
        return pick, f"averaged {entry.mean:+.1%} on it over {entry.tries} tries, kept {entry.kept}"

    def credit(self, domain: str, means: str, net: float, kept: bool) -> float:
        """Credit ``means`` on ``domain`` with a cycle's net gain, never positive when it was not
        kept (and 0 when not finite). Returns the outcome credited."""
        outcome = float(net) if kept else min(float(net), 0.0)
        if not math.isfinite(outcome):
            outcome = 0.0
        entry = self.record(domain, means)
        entry.tries += 1
        entry.total += outcome
        entry.kept += int(kept)
        return outcome

    def after_cycle(self, domain: str, kept: bool, config: ImproveConfig) -> None:
        """Count a night off every target set aside, and set ``domain`` aside when the last
        ``set_aside_after`` cycles on it all failed."""
        for key in list(self.aside):
            self.aside[key] -= 1
            if self.aside[key] <= 0:
                del self.aside[key]
        recent = [h for h in self.history if h.get("target") == domain and "means" in h]
        recent = recent[-config.set_aside_after:]
        if (not kept and len(recent) >= config.set_aside_after
                and not any(h.get("kept") for h in recent)):
            self.aside[domain] = config.set_aside_nights

    # ------------------------------------------------------------- persistence
    def state(self) -> Dict[str, object]:
        """What to save: the records, the last 200 cycles, its helpers, what awaits measuring, and
        what is set aside."""
        return {"records": {d: {m: asdict(r) for m, r in rs.items()} for d, rs in self.records.items()},
                "history": self.history[-200:], "helpers": self.helpers, "awaiting": self.awaiting,
                "aside": self.aside, "cycles": self.cycles, "seed": self.seed}

    def load_state(self, state: Dict[str, object]) -> None:
        """Take back what ``state`` saved."""
        self.records = {d: {m: Record(**r) for m, r in dict(rs).items()}
                        for d, rs in dict(state.get("records") or {}).items()}
        self.history = list(state.get("history") or [])
        self.helpers = dict(state.get("helpers") or {})
        self.awaiting = state.get("awaiting")
        self.aside = {str(k): int(v) for k, v in dict(state.get("aside") or {}).items()}
        self.cycles = int(state.get("cycles", 0))
        self.seed = int(state.get("seed", 0))


def improve_path(checkpoint) -> Path:
    """Where the improver of ``checkpoint`` is kept: ``<checkpoint>.improve.json``."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.name + ".improve.json")


def load_improver(checkpoint, log: Callable[[str], None] = print) -> Improver:
    """The improver kept beside ``checkpoint``; a new one when there is none. One whose file
    cannot be made sense of is never dropped quietly: the file is kept aside
    (``<checkpoint>.improve.json.unreadable-<when>``), that is said, with any change to its own
    code the file shows was waiting to be measured (and undone, if it made things worse),
    since its measurement goes with the record; the new improver's ``unreadable`` says it
    too (the night's report). A file it cannot read at all (``OSError``) is raised: nothing is
    written over it."""
    improver = Improver()
    path = improve_path(checkpoint)
    if not path.exists():
        return improver
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        improver.load_state(json.loads(text))
        return improver
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        aside = path.with_name(f"{path.name}.unreadable-{time.strftime('%Y%m%d-%H%M%S')}")
        os.replace(path, aside)
        waiting = list(dict.fromkeys(re.findall(r'"change"\s*:\s*"([^"]+)"', text)))
        said = (f"its record of how it improves itself ({path.name}) could not be read "
                f"({type(error).__name__}: {error}); it is kept as {aside.name} and a new record begins")
        said += (f". A change to its own code it kept was waiting to be measured ({', '.join(waiting)}): "
                 f"its measurement is lost with the record, so it is not judged or undone by itself; "
                 f"look at it with the gate's record (/improve-status)" if waiting else
                 ". If a change to its own code was waiting to be measured, it is not judged or undone "
                 "by itself now: look at the gate's record (/improve-status)")
        log(f"[improve] {said}")
        fresh = Improver()
        fresh.unreadable = said
        return fresh


def save_improver(improver: Improver, checkpoint) -> Path:
    """Write the improver beside ``checkpoint`` (atomically). Returns the path."""
    path = improve_path(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(improver.state(), indent=1, default=str), encoding="utf-8")
    temporary.replace(path)
    return path


# ------------------------------------------------------------------ helpers it can write
ARITHMETIC = r'''import ast
import re

ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub,
           ast.Mult, ast.USub, ast.UAdd)


def run(question):
    """Work out an arithmetic question such as 'What is 37 + 48 - 5?'."""
    match = re.search(r"what is\s+([0-9+\-* ()]+?)\s*\?", str(question), re.IGNORECASE)
    if not match:
        return None
    try:
        tree = ast.parse(match.group(1), mode="eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED):
            return None
        if isinstance(node, ast.Constant) and not isinstance(node.value, int):
            return None
    return eval(compile(tree, "<arithmetic>", "eval"), {"__builtins__": {}}, {})
'''

WEEKDAYS = r'''import re

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def run(question):
    """Count days of the week forward or back: 'Today is Tuesday. What day will it be in 10 days?'."""
    text = str(question).lower()
    today = re.search(r"today is (\w+)", text)
    if not today or today.group(1) not in DAYS:
        return None
    later = re.search(r"in (\d+) days?", text)
    earlier = re.search(r"(\d+) days? ago", text)
    if later:
        shift = int(later.group(1))
    elif earlier:
        shift = -int(earlier.group(1))
    else:
        return None
    return DAYS[(DAYS.index(today.group(1)) + shift) % 7].capitalize()
'''

SORTER = r'''import re


def run(question):
    """Pick from a list of numbers: the smallest, the largest, or the middle one when sorted."""
    line = str(question).split("\n")[0].lower()
    head, _, listed = line.partition(":")
    numbers = [int(n) for n in re.findall(r"-?\d+", listed)]
    if len(numbers) < 2:
        return None
    if "smallest" in head:
        return min(numbers)
    if "largest" in head:
        return max(numbers)
    if "middle" in head:
        return sorted(numbers)[len(numbers) // 2]
    return None
'''

#: The helpers it knows how to write without a voice: name stem -> (description, source).
BLUEPRINTS: Dict[str, Tuple[str, str]] = {
    "calculator": ("works out arithmetic questions (+, -, *)", ARITHMETIC),
    "weekdays": ("counts days of the week forward and back", WEEKDAYS),
    "sorter": ("picks the smallest, largest or middle of a list of numbers", SORTER),
}


def is_helper(tool) -> bool:
    """A helper: a tool it wrote that takes the whole question (``question``)."""
    return bool(getattr(tool, "authored", False)) and list(getattr(tool, "parameters", {})) == ["question"]


def helpers_of(toolbox) -> List[str]:
    """The names of the helpers in ``toolbox`` (``is_helper``), sorted."""
    return sorted(name for name, tool in getattr(toolbox, "tools", {}).items() if is_helper(tool))


# ------------------------------------------------------------------ by day
def has_helpers(mind) -> bool:
    """For ``Mind._feasible``: it can use a tool without a voice when it wrote helpers."""
    return bool(helpers_of(mind.toolbox))


def use_helper(mind, heard: str) -> Optional[str]:
    """``use_tool`` with no voice to propose a call: its helpers, asked about what it
    heard, the first that answers. None when there is a voice to propose the call."""
    if mind.instruments.voice is not None:
        return None
    names = helpers_of(mind.toolbox)
    if not names:
        return None
    for name in names:
        result = mind.toolbox.call(name, question=heard)
        if result.ok and result.value is not None:
            mind._record("using_tools", 1.0)
            return result.render()
    mind._record("using_tools", 0.0)
    return f"[use_tool] none of its helpers ({', '.join(names)}) applies to this"


# ------------------------------------------------------------------ the context of a cycle
@dataclass
class Context:
    """What a cycle works with: the Mind, the trainer and its material, the corpus and journal,
    held-out text, the self-change gate, the tuner, the settings, and where its logs and life
    memory are."""

    mind: object
    trainer: object = None
    material: P.Material = field(default_factory=P.Material)
    corpus: Optional[Path] = None          # the ordinary text, without the journal
    journal: Optional[Path] = None
    texts: List[str] = field(default_factory=list)       # held-out text (grounded_production)
    gate: object = None
    tuner: object = None
    config: ImproveConfig = field(default_factory=ImproveConfig)
    seed: int = 0
    logs: Optional[Path] = None            # the checkpoint prefix its logs go beside
    log: Callable[[str], None] = lambda message: None
    state: Optional[Path] = None           # its mind state (a life memory lives beside it)
    code_writer: object = None             # the owner's writer of its code changes (world/code_relay.py)

    @property
    def toolbox(self):
        """The Mind's toolbox."""
        return self.mind.toolbox

    @property
    def voice(self):
        """The Mind's voice (None without one)."""
        return self.mind.instruments.voice


def helper_families(improver: Improver, toolbox) -> Dict[str, str]:
    """family -> the helper it uses for it (kept, and present in its toolbox)."""
    out: Dict[str, str] = {}
    for name, info in sorted(improver.helpers.items(), key=lambda kv: -float(kv[1].get("net", 0.0))):
        family = str(info.get("family", ""))
        if family and name in toolbox and family not in out:
            out[family] = name
    return out


# ------------------------------------------------------------------ living questions
@dataclass
class Lived:
    """One question lived. ``outcome`` is about its own answer (what its confidence and
    self-prediction are about, and what metacognition trains on); ``correct`` is whether
    the answer it gave — its helper's, if it used one — was right."""

    outcome: P.Outcome
    correct: float = 0.0
    used_tool: bool = False
    helper: str = ""

    def row(self) -> Dict[str, object]:
        """The lived question as a record row: its own answer's outcome, the answer given, and
        whether a helper gave it."""
        return {**self.outcome.row(), "own_correct": self.outcome.correct, "correct": self.correct,
                "used_tool": self.used_tool, "helper": self.helper}


@contextlib.contextmanager
def _lived_actions(mind, current: Dict[str, object], helpers: Dict[str, str]):
    """As practice, except that ``use_tool`` is part of the world for a family it wrote
    a helper for."""
    from ..regions.basal_ganglia import ACTIONS
    from .thinking import can_think

    session = mind.session
    original = mind.__dict__.get("_feasible")

    def feasible() -> List[bool]:
        able = {"attend": True, "ask": True, "consult": bool(mind.consultable()),
                "use_tool": str(current.get("family", "")) in helpers, "read": False,
                "replay": len(session.episodic) > 0, "report": True, "think": can_think(mind)}
        return [able[a] for a in ACTIONS]

    mind._feasible = feasible
    try:
        yield
    finally:
        if original is None:
            del mind._feasible
        else:
            mind._feasible = original


def practise_lived(mind, items: Sequence[P.Item], *, helpers: Optional[Dict[str, str]] = None,
                   correctness=None, where: str = "improve", deadline: Optional[float] = None,
                   config: Optional[P.PracticeConfig] = None) -> List[Lived]:
    """Questions lived as turns, as ``practice.practise_one`` lives them, with one thing
    added: for a family it has a helper for, ``use_tool`` is offered to its policy, and
    choosing it calls the helper on the question. The reward of every choice includes
    whether the answer it then gave was right, so reaching for the helper is credited
    exactly when it helps."""
    helpers = dict(helpers or {})
    config = config or P.PracticeConfig()
    session = mind.session
    current: Dict[str, object] = {}
    lived: List[Lived] = []
    with P.quiet(session), _lived_actions(mind, current, helpers):
        for item in items:
            if deadline is not None and time.monotonic() >= deadline:
                break
            if not M.is_tool_family(item.family) and config.is_held_out(item.family, item.structure):
                raise ValueError(f"{item.family}/{item.structure} is held out: measured, never practised")
            if M.is_tool_family(item.family) and item.structure in M.TOOL_HELD_OUT[item.family]:
                raise ValueError(f"{item.family}/{item.structure} is held out: measured, never practised")
            current["family"] = item.family
            mind._account_for_calls_outside_turns()
            calls_at_start = mind.instruments.calls
            P.perceive_item(session, item)
            mind._heard = item.heard()
            mind.choose_goal()
            predicted = P.predict_self(session, item)
            chosen, taken = [], []
            thought, tool_value, used = "", None, False
            mind.thought = None
            for step in range(max(int(mind.max_deliberation), 1)):
                mind._step = step
                choice = mind.decide()
                before = mind.confidence()
                chosen.append(choice["action"])
                if choice["action"] == "report":
                    mind._log_report(choice, before)
                    break
                who = ""
                if choice["action"] == "use_tool":
                    name = helpers[item.family]
                    result = mind.toolbox.call(name, question=item.heard())
                    detail = result.render()
                    if result.ok and M.matching_option(item.options, result.value) is not None:
                        tool_value, used = result.value, True
                    mind._record("using_tools", float(result.ok and result.value is not None))
                else:
                    detail, who = P._act(mind, item, choice["action"])
                if detail and choice["action"] != "think":
                    session.perceive(detail)
                if choice["action"] == "think":
                    thought = detail
                taken.append((step, choice, before, mind.confidence(), detail, who))
            result = M.answer_item(session, item, tool_value=tool_value, thought=thought)
            correct = result["correct"]
            bonus = config.reward_weight * (correct - item.chance)
            for step, choice, before, after, detail, who in taken:
                reward = (after - before) + bonus
                if mind.want:
                    reward += 0.5 * mind.progress_on_goal()
                if who:
                    mind.advisors.credit(who, f"practice:{item.family}", (after - before) + bonus)
                mind._step = step
                mind._log(choice, before, after, detail, reward, instrument=who)
            own = result["own_correct"]
            domain = M.domain_of(item.family)
            mind.self_model.observe_outcome(domain, correct=correct, confidence=result["confidence"])
            session.curiosity.observe(f"competence:{domain}", 1.0 - correct)
            right = predicted["will_be_right"]
            mind.self_model.observe_outcome(M.SELF_PREDICTION, correct=float((right > 0.5) == bool(own)),
                                            confidence=max(right, 1.0 - right))
            if correctness is not None:
                correctness.record(result["confidence"], own)
            mind._close_turn(chosen, calls_at_start)
            outcome = P.Outcome(
                family=item.family, structure=item.structure, held_out=False, correct=own,
                confidence=result["confidence"], chance=item.chance,
                chosen=item.options[result["choice"]], answer=item.correct,
                question=item.heard()[:200], predicted_right=right,
                predicted_ask=predicted["will_ask"], asked=any(a in P.HELP for a in chosen),
                actions=[a for a in chosen if a != "report"], where=where,
                belief=str(item.meta.get("belief", "")), text=item.text(),
                self_text=item.self_prompt("will_be_right") + ("yes" if own else "no") + "\n",
                memory=result["memory"], evidence=result["evidence"], thought=thought,
                prompt=item.prompt())
            lived.append(Lived(outcome, correct, used, helpers.get(item.family, "")))
    return lived


# ------------------------------------------------------------------ the means
def _practised(ctx: Context, target: str, count: int, rng: random.Random) -> List[P.Item]:
    """Questions it may practise for ``target`` — never a structure it is measured on."""
    family = question_family(target)
    if family and M.is_tool_family(family):
        return M.tool_items(family, count, rng, held=False)
    if family and family in P.FAMILIES and family != "self_prediction":
        return P.practice_items(ctx.material, count, rng, families=[family])
    if target == M.CONVERSATION:
        return P.practice_items(ctx.material, count, rng, families=["reading"])
    if target in (M.SELF_PREDICTION, M.CALIBRATION):
        items = P.practice_items(ctx.material, count, rng)
        tools = [M.tool_items(f, max(count // 6, 1), rng, held=False) for f in M.TOOL_FAMILIES]
        items += [i for group in tools for i in group]
        rng.shuffle(items)
        return items[:count]
    return []


def _learn(ctx: Context, texts: Sequence[str], minutes: float, plan: Optional[str] = None,
           budget=None) -> Dict[str, object]:
    """Train the core on ``texts`` through sleep's guard (or the Tuner's ``plan``)."""
    from ..selfhood import SelfModel
    from .sleep import sleep
    from .tuning import tune

    trainer, config = ctx.trainer, ctx.config
    if minutes * 60.0 < MIN_LEARN_SECONDS and config.max_steps is None:
        return {"slept": False, "kept": False, "reason": "no time was left to train"}
    with tempfile.TemporaryDirectory(prefix="improve-") as directory:
        material = Path(directory) / "material.txt"
        material.write_text(P.pack(list(texts), trainer.cfg), encoding="utf-8")
        options = dict(minutes=max(minutes, 0.0), since=0, batch_size=config.batch_size,
                       max_forgetting=config.max_forgetting, eval_windows=config.eval_windows,
                       seed=ctx.seed)
        if config.max_steps is not None:
            options["max_steps"] = config.max_steps
        if plan is None:
            return sleep(trainer, material, ctx.corpus, None, SelfModel(), journal_share=0.5, **options)
        return tune(trainer, plan, material, ctx.corpus, None, SelfModel(), budget=budget, **options)


def means_practice(ctx: Context, improver: Improver, target: str, deadline: float) -> Dict[str, object]:
    """The ``practice`` means: live questions of the target as turns (with its helpers offered),
    then learn from them through sleep's guard; for calibration or self-prediction, train its
    confidence too once the learning is kept. Returns what ran and whether the brain changed."""
    if ctx.trainer is None or ctx.corpus is None:
        return {"ran": False, "detail": "no core to train here"}
    rng = random.Random(f"{ctx.seed}:practice:{target}")
    items = _practised(ctx, target, ctx.config.practice_items, rng)
    if not items:
        return {"ran": False, "detail": "nothing to practise it on yet"}
    budget = max(deadline - time.monotonic(), 0.0)
    lived = practise_lived(ctx.mind, items, helpers=helper_families(improver, ctx.toolbox),
                           correctness=getattr(ctx.trainer, "correctness", None),
                           deadline=time.monotonic() + 0.4 * budget)
    ctx.mind.improve()
    if not lived:
        return {"ran": False, "detail": "no time to practise anything"}
    texts = [one.outcome.text for one in lived] + [one.outcome.self_text for one in lived]
    report = _learn(ctx, texts, (deadline - time.monotonic()) / 60.0 * 0.85)
    detail = f"lived {len(lived)} questions ({sum(one.correct for one in lived) / len(lived):.0%} right)"
    if report.get("slept"):
        detail += (f", learned from them {report.get('learned', 0.0):+.3f} nats, forgetting "
                   f"{report.get('forgetting', 0.0):+.2%}" + ("" if report.get("kept") else " — sleep's guard undid it"))
        if report.get("kept") and target in (M.CALIBRATION, M.SELF_PREDICTION):
            meta = P.train_metacognition(ctx.trainer, [one.outcome for one in lived], deadline=deadline,
                                         seed=ctx.seed)
            detail += f"; confidence trained ({meta.get('meta_reason', '')})"
    else:
        detail += f", did not learn from them: {report.get('reason', '')}"
    return {"ran": True, "detail": detail, "changed": bool(report.get("kept")),
            "lived": [one.row() for one in lived]}


def means_tune(ctx: Context, improver: Improver, target: str, deadline: float) -> Dict[str, object]:
    """The ``tune`` means: the core trained on the target's material (and, for conversation, the
    journal) with the plan its tuner chooses, growth included, under sleep's guard; the plan is
    credited with what the round did."""
    if ctx.trainer is None or ctx.corpus is None or ctx.tuner is None:
        return {"ran": False, "detail": "no core or tuner here"}
    rng = random.Random(f"{ctx.seed}:tune:{target}")
    texts = [item.text() for item in _practised(ctx, target, ctx.config.practice_items, rng)]
    if target == M.CONVERSATION and ctx.journal is not None and Path(ctx.journal).exists():
        texts += [block for block in Path(ctx.journal).read_text(encoding="utf-8").split("\n\n") if block.strip()]
    if not texts:
        return {"ran": False, "detail": "nothing to tune it on yet"}
    plan, why = ctx.tuner.choose(ctx.trainer.model, ctx.trainer.cfg)
    report = _learn(ctx, texts, (deadline - time.monotonic()) / 60.0 * 0.9, plan=plan,
                    budget=getattr(ctx.tuner, "budget", None))
    if report.get("slept"):
        ctx.tuner.credit(plan, report)
    from .tuning import describe_round

    return {"ran": bool(report.get("slept")), "detail": describe_round(report, why),
            "changed": bool(report.get("kept")), "grew": bool(report.get("grew")), "plan": plan}


def _scratch(toolbox):
    from .tools import ToolBox

    box = ToolBox(workspace=Path(tempfile.mkdtemp(prefix="helper-trial-")), timeout=toolbox.timeout)
    box.self_approval = toolbox.self_approval
    box.hidden = list(toolbox.hidden)
    return box


def _voice_helper(ctx: Context, family: str, examples: Sequence[P.Item]) -> Optional[Dict[str, str]]:
    """Its voice writes a helper from examples — its own act, licensed as ``use_tool``."""
    from .mind import _first_json, _tool_spec_problem

    mind = ctx.mind
    if mind.instruments.voice is None:
        return None
    shown = "\n".join(f"  Q: {item.question}   A: {item.correct}" for item in examples[:5])
    prompt = (
        "Write a small Python helper for a developing mind. It answers questions like these "
        f"(the right answers follow A:):\n{shown}\n"
        "It is given the whole question as text and returns the answer, or None for a question "
        "it cannot answer. It runs in a sandbox with no network. Reply with JSON only: "
        '{"write_tool": {"name": "helper_' + family + '", "description": "...", '
        '"source": "def run(question):\\n    ...", "parameters": {"question": "str"}}}\nJSON:')
    mind._account_for_calls_outside_turns()
    mark = mind.instruments.calls
    previous, mind.instruments.acting = mind.instruments.acting, "use_tool"
    try:
        text = mind.instruments.word(prompt, max_new_tokens=600, purpose="tool")
    except Exception:  # noqa: BLE001 — a voice failing is a result
        text = ""
    finally:
        mind.instruments.acting = previous
        entries = mind.instruments.since(mark)
        mind._calls_accounted = mind.instruments.calls
        if entries:
            mind._unwritten_row("instruments", mind._instrument_record(["use_tool"], entries,
                                                                       "self-improvement"))
    call = _first_json(text or "") or {}
    spec = call.get("write_tool", call)
    if _tool_spec_problem(spec) or list((spec.get("parameters") or {"question": "str"})) != ["question"]:
        return None
    return {"description": str(spec["description"])[:200], "source": spec["source"], "by": "its voice"}


def _passes(box, name: str, examples: Sequence[P.Item]) -> float:
    right = 0
    for item in examples:
        result = box.call(name, question=item.heard())
        right += int(result.ok and M.matching_option(item.options, result.value) == item.answer)
    return right / max(len(examples), 1)


def means_helper(ctx: Context, improver: Improver, target: str, deadline: float) -> Dict[str, object]:
    """Write a helper in a scratch toolbox, test it on what it practises; the trial then
    measures using it. Installing it in its own toolbox happens only if it is kept."""
    family = question_family(target)
    if not family:
        return {"ran": False, "detail": f"{target} is not a kind of question a helper can answer"}
    rng = random.Random(f"{ctx.seed}:helper:{target}")
    examples = M.family_items(family, ctx.material, ctx.config.examples, rng, held=False)
    if not examples:
        return {"ran": False, "detail": "no questions to test a helper on"}
    candidates: List[Dict[str, str]] = []
    written = _voice_helper(ctx, family, examples)
    if written is not None:
        candidates.append(written)
    candidates += [{"description": description, "source": source, "by": f"its {stem} blueprint"}
                   for stem, (description, source) in BLUEPRINTS.items()]
    box = _scratch(ctx.toolbox)
    tried = []
    try:
        for index, candidate in enumerate(candidates):
            if time.monotonic() >= deadline:
                break
            name = f"trial_{index}"
            try:
                box.propose(name, candidate["description"], candidate["source"], question="str")
                box.self_approve(name)
            except (ValueError, KeyError, PermissionError) as error:
                tried.append(f"{candidate['by']}: {type(error).__name__}: {str(error)[:80]}")
                box.reject(name)
                continue
            rate = _passes(box, name, examples)
            tried.append(f"{candidate['by']} passed {rate:.0%} of its tests")
            if rate >= ctx.config.helper_pass:
                return {"ran": True, "detail": f"wrote a helper ({candidate['by']}); it passed "
                                               f"{rate:.0%} of its own tests on {len(examples)} practised questions",
                        "box": box, "trial": name, "candidate": candidate, "family": family,
                        "passed": rate, "tried": tried}
        shutil.rmtree(box.workspace, ignore_errors=True)
        return {"ran": False, "detail": "no helper it could write passed its tests (" + "; ".join(tried) + ")",
                "tried": tried}
    except BaseException:
        shutil.rmtree(box.workspace, ignore_errors=True)
        raise


def install_helper(ctx: Context, improver: Improver, applied: Dict[str, object], net: float) -> str:
    """A kept helper goes into its own toolbox, approved by itself, saved to disk."""
    family, candidate = applied["family"], applied["candidate"]
    toolbox = ctx.toolbox
    name, k = f"helper_{family}", 2
    while name in toolbox or name in toolbox.pending:
        name, k = f"helper_{family}_{k}", k + 1
    toolbox.propose(name, f"[helper for {family}] {candidate['description']}", candidate["source"],
                    question="str")
    toolbox.self_approve(name)
    toolbox.save_authored()
    improver.helpers[name] = {"family": family, "by": candidate["by"], "net": round(float(net), 4),
                              "passed": applied.get("passed"), "written": M.stamp()}
    ctx.mind.self_model.remember_self(        # its record, as data: no first-person line
        kind="change", text=f"helper written: {name}, for {family} questions; self-approved, runs "
                            f"contained, kept: accuracy {net:+.0%} beyond the control",
        state=ctx.mind.state(), salience=0.7)
    return name


def means_code(ctx: Context, improver: Improver, target: str, reason: str, deadline: float,
               measured: Optional[Dict[str, float]] = None) -> Dict[str, object]:
    """The ``code`` means: a change to its own code for the target, written by the owner's code
    writer where there is one, else by its voice, and handed to the gate. The gate's test run gets
    only what is left of the deadline once the change is written."""
    gate, mind = ctx.gate, ctx.mind
    writer = _writer(ctx)
    if gate is None or (mind.instruments.voice is None and writer is None):
        return {"ran": False, "detail": "no gate or no voice to write code with"}
    previous_timeout, propose = gate.timeout, gate.propose

    def within_time(why, diff):
        # Its voice took its time writing the change: the whole suite gets what is left
        # now, not what was left before it began.
        gate.timeout = max(min(previous_timeout, deadline - time.monotonic()), 1.0)
        return propose(why, diff)

    gate.propose = within_time
    mind.selfchange = gate
    try:
        if writer is not None:
            said = _code_writer_change(ctx, writer, target, reason, deadline, measured)
        else:
            said = mind.write_change(change_reason(target, reason))
    finally:
        gate.timeout = previous_timeout
        if vars(gate).get("propose") is within_time:
            del gate.propose
    change = mind.last_change
    if change is None:
        return {"ran": False, "detail": said}
    return {"ran": True, "detail": said, "change": change.id, "status": change.status}


def change_reason(target: str, reason: str) -> str:
    """Why a change to its code is asked for, as plain data for the code writer and the gate (the
    target it measured weakest, and the measurement): never a first-person line ("I want ...")
    put in its mouth."""
    return f"goal: better at {target}; measured: {reason}"


def _writer(ctx: Context):
    """The owner's code writer, where the night has one that is set up (else its voice writes
    its code changes, if it has one)."""
    writer = getattr(ctx, "code_writer", None)
    return writer if writer is not None and writer.present() else None


def _code_writer_change(ctx: Context, writer, target: str, reason: str, deadline: float,
                        measured: Optional[Dict[str, float]]) -> str:
    """The change written by the owner's code writer (``world/code_relay.py``: only by night,
    within the owner's budget, only code and its test results leaving the house), put to the
    gate exactly as one its voice wrote."""
    from world.code_relay import evidence, night_change

    mind = ctx.mind
    mind.last_change = None
    why = change_reason(target, reason)
    said, change = night_change(writer, ctx.gate, why, evidence(measured, ctx.gate), deadline, log=ctx.log)
    if change is not None:
        mind.last_change = change
        mind.self_model.remember_self(    # its record, as data: no first-person line
            kind="change", text=f"code change by the code writer ({', '.join(change.files) or 'nothing'}) for "
                                f"{why[:120]}: {change.status} — {change.detail[:120]}",
            state=mind.state(), age_years=mind.session.state.age_years,
            salience=0.8 if change.status == "applied" else 0.4)
    return said


# ------------------------------------------------------------------ the cycle
def feasibility(ctx: Context, improver: Improver, target: str, minutes_left: float) -> Dict[str, str]:
    """means -> "" if it can be tried on ``target`` now, else why not."""
    from ..guard import containment

    family = question_family(target)
    registered = PROBES.get(target)
    allowed = registered[1] if registered else MEANS
    out: Dict[str, str] = {}
    core = ctx.trainer is not None and ctx.corpus is not None
    out["practice"] = ("" if core and (family or target in (M.CONVERSATION, M.SELF_PREDICTION, M.CALIBRATION))
                       else "nothing to practise it on" if core else "no core to train here")
    if not family:
        out["helper"] = "a helper answers questions, and this is not a kind of question"
    elif family in helper_families(improver, ctx.toolbox):
        out["helper"] = "it already uses a helper for these"
    elif not getattr(ctx.toolbox, "self_approval", False):
        out["helper"] = "the owner has not allowed it to approve its own helpers"
    elif not containment.available()[0]:
        out["helper"] = f"containment does not hold here ({containment.available()[1]})"
    else:
        out["helper"] = ""
    out["tune"] = "" if core and ctx.tuner is not None else "no core or tuner here"
    writer = _writer(ctx) if ctx.gate is not None else None
    # The gate is the gate's own process (brain/guard/gatekeeper.py): it may not answer, or
    # self-change may be off here because it cannot be made safe; either says why.
    unavailable = getattr(ctx.gate, "unavailable", None)
    closed = unavailable() if callable(unavailable) else ""
    if ctx.gate is None:
        out["code"] = "no gate to change its code through"
    elif closed:
        out["code"] = closed
    elif ctx.voice is None and writer is None:
        given = getattr(ctx, "code_writer", None)
        out["code"] = given.unavailable() if given is not None else "no voice to write code with"
    elif getattr(ctx.gate, "mode", "off") == "off":
        out["code"] = "the owner has switched self-change off"
    elif improver.awaiting:
        out["code"] = "a change it made is still waiting to be measured"
    elif minutes_left < ctx.config.min_code_minutes:
        out["code"] = f"less than {ctx.config.min_code_minutes:g} minutes for the whole test suite"
    else:
        out["code"] = writer.unavailable() if writer is not None else ""
    return {m: (why if m in allowed else "does not apply to this measure") for m, why in out.items()}


def _score_from(row: Dict[str, object]) -> M.Score:
    return M.Score(str(row["domain"]), float(row["value"]), float(row.get("chance", 0.0)),
                   int(row.get("n", 0)), True, list(row.get("outcomes") or []),
                   items=[str(k) for k in row.get("items") or []])


def _kept_row(score: M.Score) -> Dict[str, object]:
    """A score as an awaiting code change keeps it: its row, outcomes and which items."""
    return {**score.row(), "outcomes": score.outcomes, "items": score.keys()}


def settle(ctx: Context, improver: Improver, measure, deadline: Optional[float] = None
           ) -> Optional[Dict[str, object]]:
    """A code change from an earlier night, measured now that it runs — undone if it
    made things worse than the control. ``deadline``: the measurement's (monotonic)."""
    waiting = improver.awaiting
    if not waiting or ctx.gate is None:
        return None
    unavailable = getattr(ctx.gate, "unavailable", None)
    closed = unavailable() if callable(unavailable) else ""
    if closed:                         # the gate's own process does not answer tonight: it waits
        return {"settled": "waiting", "detail": f"change {waiting['change']} cannot be looked at tonight: {closed}"}
    change = ctx.gate.changes.get(str(waiting["change"]))
    if change is None:
        improver.awaiting = None
        return {"settled": "forgotten", "detail": "the gate has no record of it any more"}
    if change.status == "new":
        return {"settled": "waiting", "detail": f"change {change.id} still waits for the owner"}
    domain = str(waiting["domain"])
    if change.status != "applied":
        improver.awaiting = None
        improver.credit(domain, "code", 0.0, False)
        return {"settled": change.status, "detail": f"change {change.id} was {change.status}; nothing to measure"}
    if change.decided > PROCESS_STARTED:
        return {"settled": "waiting", "detail": f"change {change.id} was kept during this run; "
                                                f"it is measured from the next start"}
    control = str(waiting.get("control") or "")
    now = measure([d for d in (domain, control) if d], int(waiting["seed"]), deadline)
    before = _score_from(waiting["before"])
    control_before = _score_from(waiting["control_before"]) if waiting.get("control_before") else None
    if domain not in now.scores:
        return {"settled": "waiting", "detail": f"{domain} cannot be measured tonight"
                + (f" (its measurement was {now.coverage()})" if now.cut else ""), "cut": now.coverage()}
    verdict = M.judge(before, now.scores[domain], control_before,
                      now.scores.get(control) if control_before is not None else None)
    worse = verdict.net < 0
    if worse:
        try:
            ctx.gate.undo(change.id)
            undone = "undone with the gate's undo"
        except (ValueError, RuntimeError) as error:
            undone = f"could not be undone ({error})"
    else:
        undone = "kept"
    improver.awaiting = None
    outcome = improver.credit(domain, "code", verdict.net, not worse)
    ctx.mind.self_model.remember_self(
        kind="change", text=f"The change I made to my own code for {domain} ({change.id}) was "
                            f"measured a night later: {verdict.describe()}; {undone}",
        state=ctx.mind.state(), salience=0.7)
    row = {"time": M.stamp(), "settled": "measured", "change": change.id, "target": domain,
           "means": "code", "verdict": asdict(verdict), "kept": not worse, "credited": outcome,
           "detail": undone, "cut": now.coverage(),
           "summary": f"measured its code change {change.id} for {domain} a night later: "
                      f"{verdict.describe().rsplit(' — ', 1)[0]} — {undone}"}
    improver.history.append(row)
    return row


def _restore(trainer, snapshot, applied: Dict[str, object]) -> None:
    if applied.get("grew"):
        from .tuning import undo_last_growth

        undo_last_growth(trainer)          # whichever way it grew, as it was before
    snapshot.restore(trainer)


def lived_tool_session(ctx: Context, improver: Improver, deadline: float,
                       cut: Optional[List[str]] = None) -> Dict[str, Dict[str, float]]:
    """A few questions of every family it has a helper for, lived with ``use_tool``
    offered: its policy learns from outcomes whether to reach for the helper. ``cut``:
    told when the deadline came before every question was lived."""
    helpers = helper_families(improver, ctx.toolbox)
    if not helpers:
        return {}
    rng = random.Random(f"{ctx.seed}:lived")
    items: List[P.Item] = []
    for family in sorted(helpers):
        items += M.tool_items(family, ctx.config.lived_items, rng, held=False) if M.is_tool_family(family) \
            else M.family_items(family, ctx.material, ctx.config.lived_items, rng, held=False)
    rng.shuffle(items)
    lived = practise_lived(ctx.mind, items, helpers=helpers, where="improve:lived", deadline=deadline,
                           correctness=getattr(ctx.trainer, "correctness", None))
    if cut is not None and len(lived) < len(items):
        cut.append(f"it lived {len(lived)} of {len(items)} questions with its helpers")
    if lived:
        ctx.mind.improve(minimum=1)
    rows = [one.row() for one in lived]
    if ctx.logs is not None and rows:
        path = Path(f"{ctx.logs}.tooluse.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, default=str) + "\n")
    return M.tool_use(rows)


def _survey(ctx: Context, domains: Optional[Sequence[str]], seed: int, toolbox,
            helpers: Dict[str, str], deadline: Optional[float] = None,
            limits: Optional[Dict[str, int]] = None) -> M.Survey:
    """The protected survey, plus any registered probe, on ``domains`` (None: all), within
    ``deadline`` (monotonic; looked at between items) and ``limits`` (domain -> items:
    those an earlier survey it is compared with scored)."""
    measured = M.survey(ctx.mind, ctx.material, n=ctx.config.n, seed=seed, domains=domains,
                        families=ctx.config.families, toolbox=toolbox, helpers=helpers,
                        texts=ctx.texts, deadline=deadline, limits=limits)
    for domain, (probe, _) in PROBES.items():
        if domains is None or domain in domains:
            if deadline is not None and time.monotonic() >= deadline:
                measured.cut = True
                measured.missing[domain] = "its deadline came before it"
                continue
            limit = (limits or {}).get(domain)
            score = _probe(probe, ctx, deadline=deadline, limit=limit, seed=seed)
            if score is not None:
                measured.scores[domain] = score
                planned = PROBE_ITEMS.get(domain, score.n)
                planned = min(planned, int(limit)) if limit is not None else planned
                # Its items count as answered, so the survey it is compared with asks the same.
                measured.planned[domain], measured.answered[domain] = max(planned, score.n), score.n
                if score.n < planned:
                    measured.cut = True
    return measured


def cycle(ctx: Context, improver: Improver, minutes: float) -> Dict[str, object]:
    """One improvement cycle within ``minutes``. Returns a report with ``summary``."""
    from .sleep import _Snapshot

    started = time.monotonic()
    deadline = started + max(float(minutes), 0.0) * 60.0
    config, say = ctx.config, ctx.log
    cut: List[str] = []                    # what its deadline cut short, said in the report

    def share(of: float) -> float:
        """A deadline ``of`` what is left of the cycle's time."""
        now = time.monotonic()
        return now + of * max(deadline - now, 0.0)

    def measure(domains: Optional[Sequence[str]], seed: int, by: Optional[float] = None,
                limits: Optional[Dict[str, int]] = None) -> M.Survey:
        return _survey(ctx, domains, seed, ctx.toolbox, helper_families(improver, ctx.toolbox),
                       deadline=by, limits=limits)

    report: Dict[str, object] = {"time": M.stamp(), "cycle": improver.cycles + 1, "kept": False,
                                 "changed_brain": False}
    improver.cycles += 1
    settled = settle(ctx, improver, measure, share(SETTLE_SHARE))
    if settled is not None:
        report["settled"] = settled
        if settled.get("cut"):
            cut.append(f"measuring its earlier code change was {settled['cut']}")

    # 1. using what it made
    lived = lived_tool_session(ctx, improver, share(LIVED_SHARE), cut)
    if lived:
        report["tool_use"] = lived

    # 2. what to improve
    began = time.monotonic()
    seed = ctx.seed
    measured = measure(None, seed, share(SURVEY_SHARE))
    report["surveyed"] = measured.scored()                 # items per family it scored
    report["survey"] = measured.coverage() or f"all {config.n} items per family"
    if measured.cut:
        cut.append(f"its survey was {measured.coverage()}")
    found = weaknesses(measured, ctx.mind.self_model)
    report["measured"] = {d: round(s.value, 4) for d, s in measured.scores.items()}
    target, reason = improver.choose_target(found, min_n=min(6, config.n))
    if target is None:
        report["summary"] = f"nothing to aim at: {reason}"
        _cut_short(report, cut)
        improver.history.append({k: v for k, v in report.items() if k != "settled"})
        _log(ctx, report)                  # its night's log has every cycle, this one too
        return report
    report.update(target=target.domain, reason=reason)
    say(f"[improve] target: {reason}")
    measuring = time.monotonic() - began

    # 3. how
    left = (deadline - time.monotonic()) / 60.0
    feasible = feasibility(ctx, improver, target.domain, left)
    means, why = improver.choose_means(target.domain, feasible)
    report.update(means=means, why=why, feasible={m: w or "yes" for m, w in feasible.items()})
    if means is None:
        report["summary"] = f"aimed at {target.domain}; {why}"
        _cut_short(report, cut)
        improver.history.append(dict(report))
        return report
    say(f"[improve] means: {means} ({why})")

    # The control: a question family it is not aiming at, nearest in level to the target.
    itemwise = [w for w in found if w.measurable and w.domain != target.domain
                and question_family(w.domain) and w.domain in measured.scores]
    comparable = bool(question_family(target.domain))
    control = (min(itemwise, key=lambda w: abs(w.score - target.score)).domain
               if itemwise and comparable else "")
    if not control:
        report["control_note"] = "no comparable domain: kept only if it rises beyond chance"
    before = measured.scores[target.domain]
    control_before = measured.scores.get(control) if control else None

    # 4. try it, leaving the time to measure again (as long as the survey took, and a
    # little more, at most half of what is left)
    reserve = min(measuring * 1.2 + 2.0, 0.5 * (deadline - time.monotonic()))
    means_deadline = deadline - max(reserve, 0.0)
    snapshot = _Snapshot(ctx.trainer) if means in ("practice", "tune") and ctx.trainer is not None else None
    if means == "practice":
        applied = means_practice(ctx, improver, target.domain, means_deadline)
    elif means == "tune":
        applied = means_tune(ctx, improver, target.domain, means_deadline)
    elif means == "helper":
        applied = means_helper(ctx, improver, target.domain, means_deadline)
    else:
        applied = means_code(ctx, improver, target.domain, reason, means_deadline, report.get("measured"))
    report["detail"] = applied.get("detail", "")
    if applied.get("lived"):
        report["lived_accuracy"] = sum(r["correct"] for r in applied["lived"]) / len(applied["lived"])

    if not applied.get("ran"):
        improver.credit(target.domain, means, 0.0, False)
        report["summary"] = (f"aimed at {target.domain}; chose to {DESCRIBED[means]} ({why}): "
                             f"{applied.get('detail', '')}")
        _cut_short(report, cut)
        _finish(ctx, improver, report, target.domain, False)
        return report

    if means == "code":
        status = applied.get("status")
        if status in ("applied", "new"):
            improver.awaiting = {"change": applied["change"], "domain": target.domain, "control": control,
                                 "seed": seed, "before": _kept_row(before),
                                 "control_before": _kept_row(control_before) if control_before else None,
                                 "since": M.stamp()}
            report["summary"] = (f"aimed at {target.domain}; changed its own code ({status}): "
                                 f"{applied['detail']} — measured from the next start")
            report["awaiting"] = applied["change"]
        else:
            improver.credit(target.domain, "code", 0.0, False)
            report["summary"] = f"aimed at {target.domain}; its code change was {status}: {applied['detail']}"
        _cut_short(report, cut)
        _finish(ctx, improver, report, target.domain, False)
        return report

    # 5. measure everything again on the same items (those the survey scored), judge on
    # the items both scored, keep or undo
    trial_helpers: Dict[str, object] = dict(helper_families(improver, ctx.toolbox))
    if means == "helper":
        trial_helpers[applied["family"]] = (applied["box"], applied["trial"])
    after = _survey(ctx, None, seed, ctx.toolbox, trial_helpers, deadline=deadline,
                    limits=measured.scored())
    if after.cut:
        cut.append(f"measuring again after it was {after.coverage()}")
    if target.domain not in after.scores:
        verdict = None
    else:
        verdict = M.judge(before, after.scores[target.domain], control_before,
                          after.scores.get(control) if control_before is not None else None,
                          surveyed=measured, resurveyed=after)
    kept = bool(verdict and verdict.kept)
    if means == "helper":
        try:
            if kept:
                report["helper"] = install_helper(ctx, improver, applied, verdict.net)
        finally:
            shutil.rmtree(applied["box"].workspace, ignore_errors=True)
    elif snapshot is not None and not kept:
        _restore(ctx.trainer, snapshot, applied)          # the whole trial, policy included
    report["changed_brain"] = bool(kept and snapshot is not None)
    report["kept"] = kept
    if verdict is not None:
        report["verdict"] = asdict(verdict)
        report["credited"] = improver.credit(target.domain, means, verdict.net, kept)
        report["summary"] = (f"aimed at {target.domain}; chose to {DESCRIBED[means]} ({why}): "
                             f"{verdict.describe()}")
    else:
        improver.credit(target.domain, means, 0.0, False)
        report["summary"] = f"aimed at {target.domain}; chose to {DESCRIBED[means]}; could not measure it after"
    _cut_short(report, cut)
    _finish(ctx, improver, report, target.domain, kept)
    return report


def _cut_short(report: Dict[str, object], cut: Sequence[str]) -> None:
    """What the cycle's deadline cut short, in its report and at the end of its summary."""
    if cut:
        report["cut_short"] = "; ".join(cut)
        report["summary"] = f"{report.get('summary', '')} (cut short by its time: {report['cut_short']})"


def _finish(ctx: Context, improver: Improver, report: Dict[str, object], domain: str, kept: bool) -> None:
    row = {k: v for k, v in report.items() if k not in ("measured",)}
    improver.history.append(row)
    improver.history = improver.history[-200:]
    improver.after_cycle(domain, kept, ctx.config)
    ctx.mind.self_model.remember_self(kind="improve", text=str(report.get("summary", ""))[:600],
                                      state=ctx.mind.state(), salience=0.7 if kept else 0.4)
    _log(ctx, report)


def _log(ctx: Context, report: Dict[str, object]) -> None:
    """The cycle's row in its night's log (``<checkpoint>.improve.jsonl``): every cycle, one that
    found nothing to aim at (its survey cut short, say) as well as one that acted."""
    if ctx.logs is not None:
        path = Path(f"{ctx.logs}.improve.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(report, default=str) + "\n")


# ------------------------------------------------------------------ the night
def held_out_texts(corpus, cfg, count: int, seed: int) -> List[str]:
    """The text sleep holds out with the same seed and count: never replayed, so a fair
    measure of how much of new text it would have said itself."""
    from ..data.tokenizer import tokenizer_for
    from .sleep import corpus_paths, held_out_windows

    if corpus is None:
        return []
    try:
        paths = corpus_paths(corpus, Path(tempfile.gettempdir()) / "no-journal.txt")
        windows = held_out_windows(paths, cfg, 1, count, seed)
    except (OSError, ValueError):
        return []
    tokenizer = tokenizer_for(cfg)
    texts = [tokenizer.decode(w.reshape(-1).tolist()).strip("\n") for w in windows]
    return [t for t in texts if t.strip()]


@contextlib.contextmanager
def night_context(trainer, journal, corpus, episodic=None, self_model=None, *, checkpoint,
                  state=None, workspace=Path("workspace"), voice=None, gate=None, tuner=None,
                  self_approval: bool = True, hidden: Sequence[Path] = (),
                  config: Optional[ImproveConfig] = None, seed: int = 0,
                  log: Optional[Callable[[str], None]] = None, code_writer=None):
    """The being as it is at night, assembled for a cycle: a session and a Mind on the
    trainer's brain, its own toolbox (with the helpers it wrote, restored), the
    material its questions are made from, and held-out text. The policy's precision and
    the brain's mode are put back afterwards."""
    from ..interface import InteractionSession
    from ..memory import EpisodicStore, MindState
    from .mind import Instruments, Mind
    from .tools import ToolBox

    config = config or ImproveConfig()
    model, cfg = trainer.model, trainer.cfg
    life = self_model if self_model is not None else trainer.self_model
    toolbox = ToolBox(workspace=Path(workspace))
    toolbox.self_approval = bool(self_approval)
    toolbox.hidden = [Path(p) for p in hidden]
    toolbox.restore(Path(workspace) / "tools")
    ganglia_dtype = next(model.basal_ganglia.parameters()).dtype
    was_training = model.training
    with P.corpus_without(corpus, [journal], log=log) as ordinary:
        texts = held_out_texts(ordinary, cfg, config.eval_windows, seed)
        loaded = MindState.load_or_new(state) if state is not None else MindState()
        rng = random.Random(seed)
        material = P.Material(
            transcript=[(t.speaker, t.text) for t in loaded.transcript],
            episodes=P._episodes(episodic), journal=P.parse_journal(journal),
            passages=P.passages_from_corpus(ordinary, rng, exclude_texts=texts))
        episodes = episodic if episodic is not None else EpisodicStore(
            cfg.model_dim, max(int(cfg.episodic_capacity), 1), identity_dim=cfg.identity_dim)
        session = InteractionSession(
            model, cfg, trainer.device, episodic=episodes, ear_backend="learned",
            state=MindState(experience_seconds=float(trainer.curriculum.experience_seconds)))
        session.senses_reporter = lambda *_: None
        mind = Mind(session, instruments=Instruments(voice=voice), toolbox=toolbox, self_model=life)
        if tuner is not None:
            mind.tuner = tuner
        mind.selfchange = gate
        try:
            yield Context(mind=mind, trainer=trainer, material=material, corpus=Path(ordinary),
                          journal=Path(journal) if journal else None, texts=texts, gate=gate,
                          tuner=tuner, config=config, seed=int(seed),
                          logs=Path(checkpoint) if checkpoint else None,
                          log=log or (lambda message: None), state=Path(state) if state else None,
                          code_writer=code_writer)
        finally:
            model.basal_ganglia.to(ganglia_dtype)
            model.train(was_training)


def improve_phase(trainer, journal, corpus, episodic=None, self_model=None, *, checkpoint,
                  state=None, workspace=Path("workspace"), voice=None, gate=None, tuner=None,
                  self_approval: bool = True, hidden: Sequence[Path] = (),
                  config: Optional[ImproveConfig] = None, seed: Optional[int] = None,
                  log: Optional[Callable[[str], None]] = None, code_writer=None, **options):
    """The night's ``improve`` phase (``brain/agency/night.py``): minutes -> report.

    ``voice``: a borrowed model its helpers and code changes may be written with (none:
    it writes helpers from what it knows, and cannot change its code). ``code_writer``: the
    owner's writer of its code changes (``world/code_relay.py``'s client), which writes them
    in the voice's place. ``gate``: the owner's self-change gate as the life reaches it
    (``brain/guard/gatekeeper.connect``: the gate's own process, or off and why).
    ``self_approval`` and ``hidden`` are the owner's settings
    for helpers, as in ``talk.py``. Other keywords set :class:`ImproveConfig` fields.
    """
    config = config or ImproveConfig(**{k: v for k, v in options.items()
                                        if k in ImproveConfig.__dataclass_fields__})
    register_standard_probes()             # its body and its memory, where it has them

    def run(minutes: float) -> Dict[str, object]:
        started = time.monotonic()
        improver = load_improver(checkpoint, log=log or print)
        night_seed = int(time.time()) if seed is None else int(seed) + improver.cycles
        try:
            with night_context(trainer, journal, corpus, episodic, self_model, checkpoint=checkpoint,
                               state=state, workspace=workspace, voice=voice, gate=gate, tuner=tuner,
                               self_approval=self_approval, hidden=hidden, config=config,
                               seed=night_seed, log=log, code_writer=code_writer) as ctx:
                left = minutes - (time.monotonic() - started) / 60.0
                report = cycle(ctx, improver, max(left, 0.0))
                ctx.mind.write_logs(str(checkpoint))
        finally:
            save_improver(improver, checkpoint)
        changed = bool(report.get("changed_brain") or report.get("tool_use"))
        summary = str(report.get("summary", ""))
        if getattr(improver, "unreadable", ""):
            summary = f"{improver.unreadable}. {summary}"
        result = {"summary": summary, "kept": changed,
                  "report": {k: v for k, v in report.items() if isinstance(v, (int, float, str, bool))}}
        if report.get("cut_short"):
            result["cut_short"] = str(report["cut_short"])       # brain/agency/night.py says so
        return result
    return run


# ------------------------------------------------------------------ telling the owner
def status_lines(improver: Improver, mind=None, tool_rows: Sequence[Dict[str, object]] = ()) -> List[str]:
    """``/improve-status``: what it aimed at, what it chose, what happened, and what it
    has learned about its means."""
    lines = [f"Improving itself: {improver.cycles} cycle(s)."]
    judged = [h for h in improver.history if h.get("target") and h.get("summary")]
    if not judged:
        lines.append("  It has not aimed at anything yet (the improve phase runs at night).")
    for row in judged[-3:]:
        lines.append(f"  [{row.get('time', '')}] {row.get('summary', '')}")
        if row.get("reason"):
            lines.append(f"      why that target: {row['reason']}")
        if row.get("detail") and row.get("means") != "code":
            lines.append(f"      what it did: {row['detail']}")
    if improver.awaiting:
        lines.append(f"  Waiting: code change {improver.awaiting['change']} for {improver.awaiting['domain']}, "
                     f"measured from the next start against {improver.awaiting.get('control') or 'no control'}.")
    if improver.records:
        lines.append("  What it has learned about its means (net effect on the target, beyond its control):")
        for domain in sorted(improver.records):
            for means, entry in sorted(improver.records[domain].items()):
                if entry.tries:
                    lines.append(f"    {domain:28s} {means:8s} tried {entry.tries:2d}, kept {entry.kept:2d}, "
                                 f"mean {entry.mean:+.1%}")
        overall = M.means_report(improver.history)
        if overall:
            lines.append("  Overall: " + "; ".join(
                f"{m} {r['tries']}x, kept {int(r['kept'])}, target {r['mean_target_gain']:+.1%} vs control "
                f"{r['mean_control_gain']:+.1%}" for m, r in sorted(overall.items())))
    if improver.helpers:
        use = M.tool_use(tool_rows)
        lines.append("  Helpers it wrote and kept:")
        for name, info in sorted(improver.helpers.items()):
            family = str(info.get("family", ""))
            line = (f"    {name} ({family}, {info.get('by', '')}): using it raised accuracy "
                    f"{float(info.get('net', 0.0)):+.0%} beyond the control")
            if family in use:
                u = use[family]
                line += (f"; it reached for it in {u['use_rate']:.0%} of {u['n']} lived questions, right "
                         f"{_pct(u['accuracy_used'])} when it did and {_pct(u['accuracy_unused'])} when not")
            lines.append(line)
    if improver.aside:
        lines.append("  Set aside for now: " + ", ".join(f"{d} ({n} more night(s))" for d, n in improver.aside.items()))
    if mind is not None:
        # Over the decisions it keeps (the newest MAX_DECISIONS), counted without
        # reading them back from their file.
        value = mind.instrument_value()
        chosen = sum(int(v["times"]) for v in value.values())
        tools = value.get("use_tool")
        if chosen:
            lines.append(f"  By day: use_tool chosen {int(tools['times']) if tools else 0} of {chosen} times"
                         + (f", mean reward {tools['mean_reward']:+.3f}" if tools else ""))
    return lines


def _pct(value: float) -> str:
    return f"{value:.0%}" if isinstance(value, float) and math.isfinite(value) else "n/a"


def status_command(checkpoint, mind=None) -> List[str]:
    """What ``talk.py`` prints for ``/improve-status``."""
    improver = load_improver(checkpoint)
    rows = M.read_log(f"{checkpoint}.tooluse.jsonl")
    return status_lines(improver, mind, rows[-500:])
