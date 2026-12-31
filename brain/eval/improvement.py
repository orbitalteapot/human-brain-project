"""Measuring self-improvement: the target against a control, before and after.

The being improves itself at night (``brain/agency/improve.py``): it reads where it is
weakest, picks a means — practise more, write a helper tool, change its own code, tune
its core — and keeps what helped. Every number that decides *whether* something helped
is computed here, in ``brain/eval/``, which its self-change gate will not let it edit
(``brain/guard/selfchange.py``). Choosing is its own; the measure is not.

**What is measured** (:func:`survey`). Every domain it can be scored on tonight, each on
items it never practises where the family has such structures:

* the practice families (``practice.py``) on their held-out structures — who said a
  fragment, how it knows what the person said, the reverse of a told fact, continuing a
  passage, second-order belief and deception;
* three **tool families** defined here — ``arithmetic``, ``dates`` and ``sorting`` —
  questions that a small helper program answers exactly and a small language model does
  not. They exist so that writing a helper can be tested where a helper is genuinely
  needed. Each has practised structures and a held-out one (three-term sums, days
  *before* a weekday, the middle of a list) that its practice never sees;
* ``practice:self_prediction`` — whether its self-prediction "answer right" came out right;
* ``calibration`` — whether its confidence separates its right answers from its wrong
  ones (AUROC over every item above; chance 0.5). Both are about *its own* answers, the
  ones its confidence reads, so a helper that makes answers right does not count as
  knowing itself better or worse;
* ``grounded_production`` — how much of held-out text it would have said itself, the
  score conversation records (chance ~0).

Each item is answered from the same starting state (restored before every item), by its
own likelihood (``practice.answer``), so a measurement leaves it as it was. Where it has
a helper for a family, the helper is called on the question (contained, through its
toolbox) and, if what the helper returns is exactly one of the options, that is its
answer — using a tool is reading what the tool said. A helper that does not apply
returns nothing and the answer is its own. Items are generated from a seed per domain,
so the same seed gives the same items: before and after are **paired**.

**A survey keeps to its time.** Given a ``deadline`` it looks at the time between items
and stops when it has come, whatever the brain's size. It takes the families in turn, an
item of each, so a survey cut short has scored nearly as many items of every family
(``Survey.scored``, ``Survey.cut``, ``Survey.coverage``), and each score says on how many
items it stands. A measurement after a means is limited to the items the one before it
scored (``limits``), and before and after are compared on the items both scored
(:func:`paired`), never on different ones.

**The judgement** (:func:`judge`). A means is tried on a *target* domain, and the same
measurement is taken of a *control* domain it was not aimed at, before and after. The
net effect is the target's change minus the control's: training that lifts everything a
little, or a lucky draw, is not credited to the means. It is kept only if the target
rose and rose more than the control (``net > 0``); otherwise it is undone. The paired
sign test (exact McNemar on items that flipped) gives a p-value, reported beside it, so
a kept change on 24 items is not mistaken for a significant one. A target with no
comparable control — calibration, self-prediction, held-out text — must instead rise
beyond chance on its own (p < 0.05; for calibration a paired bootstrap of AUROC). And
whatever the target did, a means is undone if any other domain it measured fell
significantly (:func:`harms`): the one control family cannot see side effects
elsewhere, and twin runs showed they happen.

**Tool use, lived** (:func:`tool_use`). Whether its policy reaches for a helper when it
has one, and whether the answers it gave when it did were right more often than when it
did not, from the rows its lived sessions log.

**The phase against no phase** (:func:`twin_nights`). The strongest control: the same
brain, copied, living the same nights with and without the improve phase, measured on
the same items each morning. A domain it targeted counts as improved by the phase only
by how much more it rose than the same domain rose in the twin that never targeted it.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from ..agency import practice as P
from ..selfhood.metacognition import confidence_auroc

# ------------------------------------------------------------------ tool families
TOOL_STRUCTURES: Dict[str, Tuple[str, ...]] = {
    "arithmetic": ("sum", "difference", "three_terms"),
    "dates": ("days_later", "days_earlier"),
    "sorting": ("smallest", "largest", "middle"),
}
#: Never practised; only measured.
TOOL_HELD_OUT: Dict[str, Tuple[str, ...]] = {
    "arithmetic": ("three_terms",),
    "dates": ("days_earlier",),
    "sorting": ("middle",),
}
TOOL_FAMILIES: Tuple[str, ...] = tuple(TOOL_STRUCTURES)
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

#: Domains other than families.
SELF_PREDICTION = "practice:self_prediction"
CALIBRATION = "calibration"
CONVERSATION = "grounded_production"


def domain_of(family: str) -> str:
    """The domain a family is scored under: ``practice:<family>``."""
    return f"practice:{family}"


def family_of(domain: str) -> str:
    """The family a ``practice:`` domain scores, or ``""`` for a domain that is not a
    family's."""
    return domain.split(":", 1)[1] if domain.startswith("practice:") else ""


def is_tool_family(family: str) -> bool:
    """Whether ``family`` is one of the tool families defined here rather than a practice
    family."""
    return family in TOOL_STRUCTURES


def tool_item(family: str, structure: str, rng: random.Random) -> P.Item:
    """One question of a tool family, with four distinct options and one right."""
    if family == "arithmetic":
        if structure == "sum":
            a, b = rng.randint(12, 89), rng.randint(12, 89)
            question, right = f"What is {a} + {b}?", a + b
        elif structure == "difference":
            a, b = sorted((rng.randint(12, 99), rng.randint(12, 99)), reverse=True)
            question, right = f"What is {a} - {b}?", a - b
        elif structure == "three_terms":
            a, b, c = rng.randint(11, 59), rng.randint(11, 59), rng.randint(2, 19)
            question, right = f"What is {a} + {b} - {c}?", a + b - c
        else:
            raise ValueError(f"arithmetic has no structure {structure!r}")
        pool = [right + d for d in (-10, -2, -1, 1, 2, 10, 11, -11)]
        distractors = [str(v) for v in rng.sample(pool, 3)]
        item = P._make(family, structure, [], question, str(right), distractors, rng)
    elif family == "dates":
        today = rng.randrange(7)
        days = rng.randint(2, 20)
        if structure == "days_later":
            question = f"Today is {WEEKDAYS[today]}. What day will it be in {days} days?"
            right = WEEKDAYS[(today + days) % 7]
        elif structure == "days_earlier":
            question = f"Today is {WEEKDAYS[today]}. What day was it {days} days ago?"
            right = WEEKDAYS[(today - days) % 7]
        else:
            raise ValueError(f"dates has no structure {structure!r}")
        distractors = rng.sample([d for d in WEEKDAYS if d != right], 3)
        item = P._make(family, structure, [], question, right, distractors, rng)
    elif family == "sorting":
        numbers = rng.sample(range(10, 100), 5 if structure == "middle" else 4)
        listed = ", ".join(str(n) for n in numbers)
        if structure == "smallest":
            question, right = f"Which number is the smallest: {listed}?", min(numbers)
        elif structure == "largest":
            question, right = f"Which number is the largest: {listed}?", max(numbers)
        elif structure == "middle":
            question, right = f"Which number is in the middle when sorted: {listed}?", sorted(numbers)[2]
        else:
            raise ValueError(f"sorting has no structure {structure!r}")
        distractors = [str(n) for n in numbers if n != right][:3]
        item = P._make(family, structure, [], question, str(right), distractors, rng)
    else:
        raise ValueError(f"no tool family {family!r}; one of {TOOL_FAMILIES}")
    assert item is not None
    return item


def tool_items(family: str, count: int, rng: random.Random, held: bool = False) -> List[P.Item]:
    """``count`` items of ``family``: of its held-out structures (``held``) or of the
    structures it practises — never a mix."""
    structures = [s for s in TOOL_STRUCTURES[family] if (s in TOOL_HELD_OUT[family]) == held]
    return [tool_item(family, structures[i % len(structures)], rng) for i in range(count)]


def family_items(family: str, material: P.Material, count: int, rng: random.Random,
                 held: bool = True, config: Optional[P.PracticeConfig] = None) -> List[P.Item]:
    """``count`` items of one family (practice or tool), of its held-out structures
    (``held``) or its practised ones. Practice families need their material; an empty
    list means there is none for them yet."""
    if is_tool_family(family):
        return tool_items(family, count, rng, held=held)
    config = config or P.PracticeConfig()
    structures = list(config.held(family) if held else config.training(family))
    if not structures:
        return []
    items: List[P.Item] = []
    misses = 0
    while len(items) < count and misses < count * 5:
        structure = structures[len(items) % len(structures)]
        if family == "false_belief":
            belief = "false" if (len(items) // len(structures)) % 2 == 0 else "true"
            item = P.false_belief(structure, rng, belief=belief)
        else:
            item = P.generate(family, structure, rng, material)
        if item is None:
            misses += 1
            continue
        items.append(item)
    return items


# ------------------------------------------------------------------ answering
def _number(text: str) -> Optional[float]:
    try:
        return float(str(text).strip().replace(",", ""))
    except (TypeError, ValueError):
        return None


def matching_option(options: Sequence[str], value) -> Optional[int]:
    """The one option a helper's result names, or None if it names none or several."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    said = str(value).strip().lower()
    if not said:
        return None
    hits = [i for i, o in enumerate(options) if o.strip().lower() == said]
    if not hits:
        number = _number(said)
        if number is not None:
            hits = [i for i, o in enumerate(options)
                    if _number(o) is not None and abs(_number(o) - number) < 1e-9]
    return hits[0] if len(hits) == 1 else None


def answer_item(session, item: P.Item, tool_value=None, thought: str = "") -> Dict[str, object]:
    """Its answer to ``item``: by its own likelihood, unless a helper's result names one
    of the options, in which case that is the answer it gives (``used``).

    ``correct`` is whether the answer it gave was right; ``own_correct`` whether its own
    answer — the one its confidence reads — was. What it knows about itself (calibration,
    self-prediction) is measured on the second: a helper changes what it can do, not how
    well it knows its own answering."""
    result = P.answer(session, item, thought=thought)
    chosen = matching_option(item.options, tool_value)
    used = chosen is not None
    choice = chosen if used else int(result["choice"])
    return {**result, "choice": choice, "correct": float(choice == item.answer), "used": used,
            "own_correct": float(result["correct"])}


class HelperCalls:
    """Calls to helpers during one measurement, each question asked once.

    ``helpers`` maps a family to a tool name in ``toolbox``, or to ``(toolbox, name)``
    for a helper that lives elsewhere (one on trial, in its scratch toolbox)."""

    def __init__(self, toolbox=None, helpers: Optional[Dict[str, object]] = None):
        self.toolbox = toolbox
        self.helpers = dict(helpers or {})
        self._seen: Dict[Tuple[int, str, str], object] = {}
        self.calls = 0
        self.failures = 0

    def value(self, item: P.Item):
        """What its helper for the item's family returns for the item's question, or
        ``None`` when it has no helper for that family or the call failed. Each question is
        asked of a helper once per measurement; a repeat returns the first answer."""
        entry = self.helpers.get(item.family)
        box, name = entry if isinstance(entry, tuple) else (self.toolbox, entry)
        if not name or box is None or name not in box:
            return None
        # By toolbox too: a helper on trial (in its scratch toolbox) may share its name with
        # the approved one.
        key = (id(box), name, item.heard())
        if key not in self._seen:
            self.calls += 1
            result = box.call(name, question=item.heard())
            if not result.ok:
                self.failures += 1
            self._seen[key] = result.value if result.ok else None
        return self._seen[key]


# ------------------------------------------------------------------ scores
@dataclass
class Score:
    """One domain, measured once."""

    domain: str
    value: float
    chance: float
    n: int
    held_out: bool = True
    outcomes: List[float] = field(default_factory=list)    # per item, in item order
    used: float = 0.0          # fraction of items a helper answered
    note: str = ""
    confidences: List[float] = field(default_factory=list) # per item (calibration only)
    items: List[str] = field(default_factory=list)         # which item each outcome is

    @property
    def normalized(self) -> float:
        """Its value as a share of the way from chance to perfect (0 = chance)."""
        return (self.value - self.chance) / max(1.0 - self.chance, 1e-6)

    def row(self) -> Dict[str, object]:
        """The score as a table row: without the per-item lists, with ``normalized`` added."""
        row = asdict(self)
        row.pop("outcomes")
        row.pop("confidences")
        row.pop("items")
        row["normalized"] = round(self.normalized, 4)
        return row

    def keys(self) -> List[str]:
        """Which item each outcome is: its own ids, else its place (an older score)."""
        return list(self.items) if len(self.items) == len(self.outcomes) else \
            [str(i) for i in range(len(self.outcomes))]

    def only(self, keys: Sequence[str]) -> "Score":
        """This measurement on ``keys`` alone, in their order: value and n recomputed."""
        mine = self.keys()
        place = {key: i for i, key in enumerate(mine)}
        picks = [place[key] for key in keys if key in place]
        outcomes = [self.outcomes[i] for i in picks]
        confidences = [self.confidences[i] for i in picks] if self.confidences else []
        if confidences:
            value = confidence_auroc(confidences, outcomes)
        else:
            value = sum(outcomes) / len(outcomes) if outcomes else self.chance
        return dataclasses.replace(self, value=value, n=len(picks), outcomes=outcomes,
                                   confidences=confidences, items=[mine[i] for i in picks])


def paired(before: Score, after: Score) -> Tuple[Score, Score]:
    """``before`` and ``after`` on the items both scored, in ``before``'s order. A survey
    cut short by the night's deadline scores fewer items than the one it is compared
    with; a change is judged on the same items, never on different ones."""
    first, second = before.keys(), after.keys()
    if first == second:
        return before, after
    both = set(second)
    common = [key for key in first if key in both]
    return before.only(common), after.only(common)


@dataclass
class Survey:
    """One measurement of every domain it can be scored on tonight: the scores, the domains
    that could not be measured and why, how many helper calls were made, and how much of the
    plan the deadline let it score."""

    seed: int
    n: int
    scores: Dict[str, Score] = field(default_factory=dict)
    missing: Dict[str, str] = field(default_factory=dict)    # domain -> why not measured
    helper_calls: int = 0
    #: Items each domain was to score and how many it answered (the families and held-out
    #: text; self-prediction and calibration are made of the families'), and whether the
    #: deadline came before they all were.
    planned: Dict[str, int] = field(default_factory=dict)
    answered: Dict[str, int] = field(default_factory=dict)
    cut: bool = False

    def table(self) -> Dict[str, Dict[str, object]]:
        """Each domain's score as a row (``Score.row``), in domain order."""
        return {d: s.row() for d, s in sorted(self.scores.items())}

    def scored(self) -> Dict[str, int]:
        """domain -> items answered: the ``limits`` a later survey it is compared with takes."""
        return {d: int(self.answered.get(d, 0)) for d in self.planned}

    def coverage(self) -> str:
        """How much of it was scored, in words: "" when all of it was."""
        if not self.cut:
            return ""
        families = [(self.scored()[d], self.planned[d]) for d in self.planned if family_of(d)]
        if not families:
            return "cut short by its deadline"
        least, most = min(n for n, _ in families), max(n for n, _ in families)
        planned = max(p for _, p in families)
        span = f"{least}" if least == most else f"{least}-{most}"
        return (f"cut short by its deadline: {span} of {planned} items per family scored, in "
                f"{sum(1 for n, _ in families if n)} of {len(families)} families")


def _seeded(seed: int, domain: str) -> random.Random:
    return random.Random(f"{int(seed)}:{domain}")


def survey(mind, material: Optional[P.Material] = None, *, n: int = 24, seed: int = 0,
           families: Optional[Sequence[str]] = None, domains: Optional[Iterable[str]] = None,
           toolbox=None, helpers: Optional[Dict[str, str]] = None,
           texts: Sequence[str] = (), config: Optional[P.PracticeConfig] = None,
           deadline: Optional[float] = None, limits: Optional[Dict[str, int]] = None) -> Survey:
    """Measure every domain it can be scored on, from one restored starting state.

    ``families``: practice and tool families to measure (default: all of both, minus
    self-prediction, which wraps the others). ``domains``: measure only these (the same
    items are still generated, so a partial survey pairs with a full one of the same
    seed). ``helpers`` maps a family to the helper it uses for it. ``texts``: held-out
    text for ``grounded_production``. Leaves the session as it found it.

    ``deadline`` (a ``time.monotonic()`` value): looked at before every item; once it has
    come, nothing more is asked and what was answered is scored (``Survey.cut``; each
    score's ``n`` says on how many items). The families are taken in turn, an item of
    each, so a survey cut short has nearly as many items of each. ``limits``: domain ->
    the most items to answer (``Survey.scored()`` of the survey this one will be compared
    with: the same seed gives the same items, so the first ones are the same).
    """
    config = config or P.PracticeConfig()
    material = material or P.Material()
    wanted = set(domains) if domains is not None else None
    families = [f for f in (families or (*P.FAMILIES, *TOOL_FAMILIES)) if f != "self_prediction"]
    limits = dict(limits or {})
    session = mind.session
    if session.last_outputs is None:
        session.perceive("")
    calls = HelperCalls(toolbox, helpers)
    out = Survey(seed=int(seed), n=int(n))
    needs_all = wanted is None or bool(wanted & {SELF_PREDICTION, CALIBRATION})

    # What it is asked, made first (cheap): (domain, items or texts, held out, family or "").
    plan: List[Tuple[str, list, bool, str]] = []
    for family in families:
        domain = domain_of(family)
        items = family_items(family, material, n, _seeded(seed, domain), held=True,
                             config=config)
        held = True
        if not items and not is_tool_family(family):
            items = family_items(family, material, n, _seeded(seed, domain + ":p"),
                                 held=False, config=config)
            held = False
        if not items:
            out.missing[domain] = "no material to make its questions from yet"
            continue
        if not (needs_all or domain in wanted):
            continue
        plan.append((domain, items[:max(int(limits.get(domain, len(items))), 0)], held, family))
    if texts and (wanted is None or CONVERSATION in wanted):
        chosen = list(texts)[:max(int(limits.get(CONVERSATION, len(texts))), 0)]
        plan.append((CONVERSATION, chosen, True, ""))
    elif not texts:
        out.missing.setdefault(CONVERSATION, "no held-out text to measure it on")
    out.planned = {domain: len(items) for domain, items, _, _ in plan}

    # Answered in turn, an item of each, until all are or the deadline comes.
    answers: Dict[str, list] = {domain: [] for domain, _, _, _ in plan}
    start = P.SessionSnapshot(session)
    with P.quiet(session):
        try:
            for index in range(max((len(items) for _, items, _, _ in plan), default=0)):
                for domain, items, _, family in plan:
                    if index >= len(items):
                        continue
                    if deadline is not None and time.monotonic() >= deadline:
                        out.cut = True
                        break
                    start.restore()
                    if not family:                               # held-out text
                        session.perceive(items[index])
                        understood = session.last_understanding
                        answers[domain].append(None if understood is None else float(understood))
                        continue
                    item = items[index]
                    P.perceive_item(session, item)
                    right = P.predict_self(session, item)["will_be_right"] if needs_all else 0.5
                    result = answer_item(session, item, tool_value=calls.value(item))
                    answers[domain].append((result["correct"], int(result["used"]),
                                            float(result["confidence"]), result["own_correct"],
                                            float((right > 0.5) == bool(result["own_correct"]))))
                if out.cut:
                    break
        finally:
            start.restore()

    # Scored in the families' order, each item with its id, so surveys pair item by item.
    pooled: List[Tuple[float, float]] = []          # (confidence, correct) for calibration
    predicted: List[float] = []                     # self-prediction right?
    keys: List[str] = []
    for domain, items, held, family in plan:
        done = answers[domain]
        out.answered[domain] = len(done)
        if not done:
            if wanted is None or domain in wanted:
                out.missing[domain] = "its deadline came before any of its items"
            continue
        if not family:
            understood = [(str(i), v) for i, v in enumerate(done) if v is not None]
            if understood:
                out.scores[domain] = Score(domain, sum(v for _, v in understood) / len(understood),
                                           0.0, len(understood), True, [v for _, v in understood],
                                           items=[k for k, _ in understood])
            continue
        pooled += [(confidence, own) for _, _, confidence, own, _ in done]
        predicted += [right for *_, right in done]
        keys += [f"{family}:{i}" for i in range(len(done))]
        if wanted is None or domain in wanted:
            outcomes = [correct for correct, *_ in done]
            out.scores[domain] = Score(
                domain, sum(outcomes) / len(outcomes),
                sum(i.chance for i in items[:len(done)]) / len(done), len(done), held,
                outcomes=outcomes, used=sum(used for _, used, *_ in done) / len(done),
                note="" if held else "no held-out material: measured on practised structures",
                items=[str(i) for i in range(len(done))])
    if predicted and (wanted is None or SELF_PREDICTION in wanted):
        out.scores[SELF_PREDICTION] = Score(SELF_PREDICTION, sum(predicted) / len(predicted),
                                            0.5, len(predicted), True, predicted, items=list(keys))
    if wanted is None or CALIBRATION in wanted:
        if len({c for _, c in pooled}) == 2:
            auroc = confidence_auroc([c for c, _ in pooled], [r for _, r in pooled])
            out.scores[CALIBRATION] = Score(CALIBRATION, auroc, 0.5, len(pooled), True,
                                            outcomes=[r for _, r in pooled],
                                            confidences=[c for c, _ in pooled], items=list(keys))
        else:
            out.missing[CALIBRATION] = "all right or all wrong: nothing to separate"
    out.helper_calls = calls.calls
    return out


# ------------------------------------------------------------------ judgement
def sign_test(before: Sequence[float], after: Sequence[float]) -> float:
    """One-sided exact paired sign test (McNemar for 0/1 items): P(at least this many
    rises among the items that changed | no effect)."""
    ups = sum(1 for b, a in zip(before, after) if a > b)
    downs = sum(1 for b, a in zip(before, after) if a < b)
    changed = ups + downs
    if changed == 0:
        return 1.0
    return sum(math.comb(changed, k) for k in range(ups, changed + 1)) / 2 ** changed


@dataclass
class Verdict:
    """The judgement of one means: the target's and control's values before and after, the
    net effect (target gain minus control gain), whether it was kept, the paired test's
    p-value and item count, the reason, and any other domain it significantly harmed."""

    target: str
    control: str
    before: float
    after: float
    control_before: float
    control_after: float
    gain: float
    control_gain: float
    net: float
    kept: bool
    p_value: float
    n: int
    reason: str
    harmed: Dict[str, float] = field(default_factory=dict)   # domain -> its significant fall

    def describe(self) -> str:
        """The verdict in one line: target and control before and after, net effect, cost,
        kept or undone."""
        control = (f" vs {self.control} {self.control_before:.0%}->{self.control_after:.0%}"
                   if self.control else " (no control measured)")
        cost = ("; but it cost " + ", ".join(f"{d} {v:+.0%}" for d, v in self.harmed.items())
                if self.harmed else "")
        return (f"{self.target} {self.before:.0%}->{self.after:.0%}{control}: net "
                f"{self.net:+.1%} (p={self.p_value:.3f}, n={self.n}){cost} — "
                f"{'kept' if self.kept else 'undone'}")


def auroc_test(before: Score, after: Score, draws: int = 400, seed: int = 0) -> float:
    """One-sided paired bootstrap over items for a rise in AUROC (same items before and
    after): the share of resamples in which it did not rise."""
    n = len(before.outcomes)
    if not n or n != len(after.outcomes) or len(before.confidences) != n or len(after.confidences) != n:
        return 1.0
    rng = random.Random(seed)
    not_up = 0
    for _ in range(draws):
        pick = [rng.randrange(n) for _ in range(n)]
        b = confidence_auroc([before.confidences[i] for i in pick], [before.outcomes[i] for i in pick])
        a = confidence_auroc([after.confidences[i] for i in pick], [after.outcomes[i] for i in pick])
        not_up += int(a - b <= 0)
    return (not_up + 1) / (draws + 1)


#: Without a control the rise itself must be unlikely by chance.
ALPHA = 0.05


def harms(before: Survey, after: Survey, exclude: Sequence[str] = ()) -> Dict[str, float]:
    """Domains other than ``exclude`` that fell significantly between two surveys of the
    same items (one-sided, paired, p < ``ALPHA``): domain -> how far it fell."""
    fallen: Dict[str, float] = {}
    for domain, then in before.scores.items():
        now = after.scores.get(domain)
        if domain in exclude or now is None:
            continue
        then, now = paired(then, now)                    # on the items both scored
        if not now.outcomes or now.value >= then.value:
            continue
        if then.confidences:
            p = auroc_test(now, then)
        elif then.outcomes and len(then.outcomes) == len(now.outcomes):
            p = sign_test(now.outcomes, then.outcomes)
        else:
            continue
        if p < ALPHA:
            fallen[domain] = now.value - then.value
    return fallen


def judge(before: Score, after: Score, control_before: Optional[Score] = None,
          control_after: Optional[Score] = None, *, surveyed: Optional[Survey] = None,
          resurveyed: Optional[Survey] = None) -> Verdict:
    """Kept only if the target rose, and rose more than the control did. Where there is
    no comparable control (calibration, self-prediction, held-out text), the rise must
    instead be significant on its own (p < ``ALPHA``, paired over the same items). Given
    the whole survey before and after (``surveyed``, ``resurveyed``), it is also undone
    if any other domain fell significantly (:func:`harms`): a gain bought with a loss
    elsewhere is not an improvement.

    Each pair is compared on the items both measurements scored (:func:`paired`): a
    survey the night's deadline cut short is judged on what it measured, item by item."""
    before, after = paired(before, after)
    controlled = control_before is not None and control_after is not None
    if controlled:
        control_before, control_after = paired(control_before, control_after)
    gain = after.value - before.value
    control_gain = control_after.value - control_before.value if controlled else 0.0
    net = gain - control_gain
    if before.confidences:
        p = auroc_test(before, after)
    else:
        p = (sign_test(before.outcomes, after.outcomes)
             if before.outcomes and len(before.outcomes) == len(after.outcomes) else 1.0)
    if controlled:
        kept = gain > 0 and net > 0
        reason = ("rose, and more than the control" if kept
                  else "did not rise" if gain <= 0 else "rose no more than the control")
    else:
        kept = gain > 0 and p < ALPHA
        reason = ("rose, beyond chance (no control to compare with)" if kept
                  else "did not rise" if gain <= 0 else "rose, but not beyond chance, and there is no control")
    harmed = (harms(surveyed, resurveyed, exclude=[before.domain])
              if surveyed is not None and resurveyed is not None else {})
    if kept and harmed:
        kept = False
        reason = "rose, but at a significant cost elsewhere"
    return Verdict(before.domain, control_before.domain if control_before else "",
                   before.value, after.value,
                   control_before.value if control_before else 0.0,
                   control_after.value if control_after else 0.0,
                   gain, control_gain, net, kept, p, before.n, reason, harmed)


# ------------------------------------------------------------------ tool use, lived
def tool_use(rows: Iterable[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    """Per family where a helper was available: how often its policy used it, and its
    accuracy when it did and when it did not."""
    table: Dict[str, Dict[str, List[float]]] = {}
    for row in rows:
        if not row.get("helper"):
            continue
        entry = table.setdefault(str(row.get("family", "")), {"used": [], "unused": []})
        entry["used" if row.get("used_tool") else "unused"].append(float(row.get("correct", 0.0)))
    out: Dict[str, Dict[str, float]] = {}
    for family, entry in table.items():
        used, unused = entry["used"], entry["unused"]
        total = len(used) + len(unused)
        out[family] = {
            "n": total, "use_rate": len(used) / total if total else 0.0,
            "accuracy_used": sum(used) / len(used) if used else float("nan"),
            "accuracy_unused": sum(unused) / len(unused) if unused else float("nan"),
            "accuracy": (sum(used) + sum(unused)) / total if total else float("nan"),
        }
    return out


# ------------------------------------------------------------------ over many cycles
def means_report(history: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    """Per means, over every judged cycle: tries, kept, mean net effect on the target
    (against its control), and mean change of target and control separately."""
    table: Dict[str, Dict[str, List[float]]] = {}
    for row in history:
        verdict = row.get("verdict")
        if not isinstance(verdict, dict):
            continue
        entry = table.setdefault(str(row.get("means")), {"net": [], "gain": [], "control": [], "kept": []})
        entry["net"].append(float(verdict["net"]))
        entry["gain"].append(float(verdict["gain"]))
        entry["control"].append(float(verdict["control_gain"]))
        entry["kept"].append(float(bool(verdict["kept"])))
    return {means: {"tries": len(e["net"]), "kept": sum(e["kept"]),
                    "mean_net": sum(e["net"]) / len(e["net"]),
                    "mean_target_gain": sum(e["gain"]) / len(e["gain"]),
                    "mean_control_gain": sum(e["control"]) / len(e["control"])}
            for means, e in table.items()}


def twin_nights(treated: Sequence[Dict[str, float]], untreated: Sequence[Dict[str, float]],
                targets: Sequence[str]) -> Dict[str, object]:
    """The phase against no phase. ``treated``/``untreated``: per night, domain -> value
    measured each morning on the same items (index 0 = before the first night) for the
    brain with and its twin without the improve phase. ``targets``: the domain the
    treated brain aimed at each night. A night's effect is how much more its target
    rose in the treated brain than the same domain rose in the twin."""
    effects, rows = [], []
    for night, target in enumerate(targets):
        if night + 1 >= len(treated) or night + 1 >= len(untreated) or not target:
            continue
        if target not in treated[night] or target not in untreated[night]:
            continue
        rose = treated[night + 1].get(target, float("nan")) - treated[night][target]
        twin = untreated[night + 1].get(target, float("nan")) - untreated[night][target]
        if math.isfinite(rose) and math.isfinite(twin):
            effects.append(rose - twin)
            rows.append({"night": night + 1, "target": target, "treated_change": rose,
                         "twin_change": twin, "effect": rose - twin})
    domains = sorted(set(treated[-1]) & set(untreated[-1])) if treated and untreated else []
    whole = {d: {"treated": treated[-1][d] - treated[0].get(d, float("nan")),
                 "twin": untreated[-1][d] - untreated[0].get(d, float("nan"))}
             for d in domains if d in treated[0] and d in untreated[0]}
    return {"nights": rows, "mean_effect": sum(effects) / len(effects) if effects else float("nan"),
            "n": len(effects), "whole_run": whole}


def twin_lines(result: Dict[str, object]) -> List[str]:
    """The twin comparison (``twin_nights``) as lines for a person: each night's effect, the
    mean, and each domain over the whole run."""
    lines = ["The improve phase against its twin without it (same brain, same nights, same items):"]
    for row in result["nights"]:
        lines.append(f"  night {row['night']}: aimed at {row['target']:28s} "
                     f"{row['treated_change']:+.1%} vs twin {row['twin_change']:+.1%} "
                     f"-> effect {row['effect']:+.1%}")
    if result["n"]:
        lines.append(f"  mean effect of the phase on what it aimed at: {result['mean_effect']:+.1%} "
                     f"over {result['n']} night(s)")
    else:
        lines.append("  no night had a target measured in both brains")
    for domain, change in sorted(result["whole_run"].items()):
        lines.append(f"  {domain:30s} whole run {change['treated']:+.1%} (twin {change['twin']:+.1%})")
    return lines


def read_log(path: Union[str, Path]) -> List[Dict[str, object]]:
    """The rows of a JSON-lines log (such as ``<checkpoint>.tooluse.jsonl``); a line that
    does not parse is skipped, and a missing file gives no rows."""
    rows = []
    path = Path(path)
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def morning(mind, material, *, n: int, seed: int, toolbox=None,
            helpers: Optional[Dict[str, str]] = None, texts: Sequence[str] = ()) -> Dict[str, float]:
    """The fixed morning measurement for :func:`twin_nights`: every domain's value."""
    measured = survey(mind, material, n=n, seed=seed, toolbox=toolbox, helpers=helpers, texts=texts)
    return {d: s.value for d, s in measured.scores.items()}


def stamp() -> str:
    """The local time to the minute, as the improve phase stamps its rows and reports."""
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")
