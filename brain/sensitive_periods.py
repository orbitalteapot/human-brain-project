"""Sensitive periods: how plastic each part of the brain is, by its age.

In people the parts do not stay equally plastic for life. The primary senses have **critical
periods** early on: binocular vision and the cortex's map of sound are shaped in the first months
and years and settle first (Hubel & Wiesel 1970; Hensch 2005; Werker & Hensch 2015); the motor
system and the cerebellum a little after; language's sensitive period runs through childhood
(phonetic narrowing within the first year, grammar into adolescence: Kuhl 2004; Newport 1990);
subcortical regulation in childhood; association cortex later; and the front of the brain (the
prefrontal workspace, the self, the anterior cingulate, the default mode network) matures last and
stays plastic longest, into the twenties (Huttenlocher & Dabholkar 1997; Gogtay et al. 2004;
Larsen & Luna 2018). The hippocampus keeps its plasticity for life, and so does the entorhinal cortex
beside it (the inner compass: its maps are made anew in every new place, at any age).

**The rule** (``Period``): each kind of part is fully plastic (1) until its ``peak`` age, then its
plasticity halves every ``half`` years down to its ``floor``::

    plasticity(age) = 1                                               age <= peak
                    = floor + (1 - floor) * 0.5 ** ((age - peak) / half)   after

The ages are the life's developmental age in years (``Curriculum.age_years``: experience consumed
over ``cfg.lifetime_experience_hours``, mapped onto ``cfg.years``), the clock its curriculum runs on.

**Where it applies**: the day's fast traces (``brain/plasticity.py``: a pathway's trace by its
target's part, ``brain/plasticity_layers.py``: every layer by its part) write at ``eta x
plasticity``; the day's own small steps (``brain/day_learning.py``: the cerebellum's and the
critic's) at ``lr x plasticity``; and the night's training at each part's rate (``install_night``:
each part's parameters stepped at the night's learning rate times its plasticity).

**The instincts fade by the same rule** (``INSTINCTS``): each innate circuit's strength, full at
birth, then halving down to a floor, as the primitive reflexes give way to the cortex in the first
year (``brain/regions/instincts.py``); the tuning of their gains by day goes at the brainstem's
plasticity (the body's kind).

**Configurable at birth**: ``cfg.sensitive_periods`` (``--born-with sensitive_periods=...``):
``human`` (the table below), ``off`` (every part fully plastic at every age, as before), or
``human`` with any kind changed, ``human,senses=1/2/0.2,front=25/20/0.6`` (peak/half/floor).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

#: The kinds of part, as development orders them.
KINDS: Tuple[str, ...] = ("senses", "body", "language", "regulation", "association", "front", "memory")


@dataclass(frozen=True)
class Period:
    """A kind's sensitive period: fully plastic until ``peak`` (years), then halving every ``half``
    years down to ``floor``."""

    peak: float
    half: float
    floor: float

    def at(self, age: float) -> float:
        """Its plasticity at ``age`` years, in [floor, 1]."""
        age = max(float(age), 0.0)
        if age <= self.peak or not math.isfinite(self.peak):
            return 1.0
        floor = min(max(float(self.floor), 0.0), 1.0)
        return floor + (1.0 - floor) * 0.5 ** ((age - self.peak) / max(float(self.half), 1e-9))


#: The human table (years of the curriculum's life): the senses settle first, the front last; memory
#: (the hippocampus) stays plastic for life.
HUMAN: Dict[str, Period] = {
    "senses": Period(0.5, 1.5, 0.15),
    "body": Period(1.0, 3.0, 0.25),
    "language": Period(2.0, 5.0, 0.25),
    "regulation": Period(4.0, 8.0, 0.35),
    "association": Period(8.0, 10.0, 0.4),
    "front": Period(16.0, 15.0, 0.5),
    "memory": Period(float("inf"), 1.0, 1.0),
}

#: How each innate circuit (``brain/regions/instincts.py``) fades as the cortex takes over, in the same
#: rule (``Period``: its strength, not its plasticity): the newborn's orienting to faces and voices gives
#: way to the cortex's by about two months (Johnson & Morton 1991), rooting by four, the Moro startle by
#: six (Zafeiriou 2004), while an adult's startle and withdrawal remain, weaker (their floors).
INSTINCTS: Dict[str, Period] = {
    "withdrawal": Period(0.5, 1.0, 0.3),
    "orienting": Period(0.15, 0.25, 0.1),
    "startle": Period(0.3, 0.5, 0.25),
    "seeking": Period(0.3, 0.5, 0.1),
}

#: Each top-level part of a ``Brain`` (and the night trainer's narrative cortex), by kind.
PARTS: Dict[str, str] = {
    "visual_cortex": "senses", "auditory_cortex": "senses", "scene_cortex": "senses",
    "motor_cortex": "body", "cerebellum": "body", "brainstem": "body",
    "language_cortex": "language", "language_production": "language", "lexicon": "language",
    "voice_bridge": "language",
    "thalamus": "regulation", "basal_ganglia": "regulation", "hypothalamus": "regulation",
    "amygdala": "regulation", "vta": "regulation", "locus_coeruleus": "regulation",
    "basal_forebrain": "regulation",
    "parietal": "association", "temporoparietal": "association", "association": "association",
    "social": "association", "inquiry": "association",
    "prefrontal_cortex": "front", "self_cortex": "front", "anterior_cingulate": "front",
    "default_mode": "front", "insula": "front",
    "hippocampus": "memory", "narrative": "memory",
    # The inner compass (brain/regions/compass.py: the entorhinal cortex's head direction and grid, the
    # hippocampus's places) is the hippocampal formation's, plastic for life as the hippocampus is: an
    # adult's place cells and grid cells form a new map in every new place it comes to (Wilson &
    # McNaughton 1993; Leutgeb et al. 2005; Barry et al. 2012), and its head-direction cells learn which
    # landmarks to trust at any age (Knierim, Kudrimoti & McNaughton 1995). A new house, or a body that
    # turns and steps differently, is learned whenever it comes.
    "entorhinal": "memory",
}

#: A connectome target (``regions/connectome.py``'s ``TARGET_REGIONS``) by the kind of part it enters:
#: a pathway's trace, and a pathway's weights at night, are as plastic as what they feed.
TARGETS: Dict[str, str] = {
    "senses": "senses", "thalamus": "regulation", "hippocampus": "memory", "cerebellum": "body",
    "basal_ganglia": "regulation", "hypothalamus": "regulation", "self": "front",
    "production": "language", "motor": "body",
}


def parse(spec: str) -> Optional[Dict[str, Period]]:
    """``cfg.sensitive_periods`` as a table: ``off`` -> None (every part fully plastic); ``human``,
    optionally followed by ``,kind=peak/half/floor`` changes. A word it does not know is an error that
    says which."""
    spec = str(spec or "human").strip()
    if spec == "off":
        return None
    head, *changes = [part.strip() for part in spec.split(",") if part.strip()]
    if head != "human":
        raise ValueError(f"sensitive_periods is 'human' or 'off' (optionally 'human,kind=peak/half/floor'), "
                         f"not {spec!r}")
    table = dict(HUMAN)
    for change in changes:
        kind, _, numbers = change.partition("=")
        kind = kind.strip()
        if kind not in KINDS:
            raise ValueError(f"sensitive_periods: no kind {kind!r}; the kinds are {', '.join(KINDS)}")
        try:
            peak, half, floor = (float(x) for x in numbers.split("/"))
        except ValueError:
            raise ValueError(f"sensitive_periods: {change!r} is not kind=peak/half/floor") from None
        table[kind] = Period(peak, half, floor)
    return table


def kind_of(name: str) -> str:
    """The kind of the part a parameter or layer ``name`` belongs to (its top-level module; a
    connectome pathway's by its target), ``association`` for a part the table does not name."""
    top = name.split(".")[0]
    if top == "connectome":
        for piece in name.split("."):
            if "->" in piece:
                return TARGETS.get(piece.split("->")[1], "association")
        return "association"
    return PARTS.get(top, "association")


class Periods:
    """The brain's sensitive periods (``cfg.sensitive_periods``): each part's plasticity at an age."""

    def __init__(self, cfg=None, spec: Optional[str] = None):
        self.spec = str(spec if spec is not None else getattr(cfg, "sensitive_periods", "human"))
        self.table = parse(self.spec)

    @property
    def on(self) -> bool:
        """Whether plasticity depends on age at all (``off``: never)."""
        return self.table is not None

    def kind(self, kind: str, age: float) -> float:
        """A kind's plasticity at ``age`` years (1 with the periods off)."""
        if self.table is None:
            return 1.0
        period = self.table.get(kind)
        return period.at(age) if period is not None else 1.0

    def rate(self, name: str, age: float) -> float:
        """The plasticity of the part ``name`` belongs to, at ``age`` years."""
        return self.kind(kind_of(name), age)

    def target(self, target: str, age: float) -> float:
        """A connectome target's plasticity at ``age`` years (what a pathway into it learns at)."""
        return self.kind(TARGETS.get(target, "association"), age)

    def rates(self, age: float) -> Dict[str, float]:
        """Every kind's plasticity at ``age`` years."""
        return {kind: round(self.kind(kind, age), 4) for kind in KINDS}

    def describe(self, age: float) -> str:
        """One line: each kind's plasticity at ``age`` years."""
        if self.table is None:
            return "sensitive periods off: every part fully plastic"
        return (f"at {age:.2f} years: " + ", ".join(f"{k} {v:.2f}" for k, v in self.rates(age).items()))


def age_years(cfg, experience_seconds: float) -> float:
    """The developmental age in years the curriculum gives ``experience_seconds`` of experience
    (``Curriculum.age_years``: its share of ``cfg.target_experience_seconds``, mapped onto
    ``cfg.years``)."""
    target = float(getattr(cfg, "target_experience_seconds", 0.0) or 0.0)
    years = float(getattr(cfg, "years", 0.0) or 0.0)
    if target <= 0 or years <= 0:
        return 0.0
    return min(max(float(experience_seconds) / target, 0.0), 1.0) * years


def install_night(trainer, periods: Periods, age: float, log: Callable[[str], None] = print
                  ) -> Optional[Dict[str, float]]:
    """The night's learning rate per part: the trainer's optimizer steps each part's parameters at
    the night's rate times the part's plasticity at ``age`` years. An optimizer's learning rate is
    one per group (the trainer's two: matrices with weight decay, the rest without), and Adam's update
    does not scale with its gradient, so the rate is applied where it is used: each step is taken once
    per distinct plasticity, with only that class's gradients present and the groups' rates scaled
    (every parameter is stepped exactly once, at its own rate; its moments are its own). Nothing is
    wrapped when every part is at full rate (an infant's night). Returns the rates by kind, or None
    when nothing was installed (the periods are off, all at 1, or the optimizer's groups are not
    named by parameter: ``trainer._group_names``)."""
    if not periods.on:
        return None
    optimizer = getattr(trainer, "optimizer", None)
    names = getattr(trainer, "_group_names", None)
    if optimizer is None or not names or len(names) != len(optimizer.param_groups) or any(
            len(n) != len(g["params"]) for n, g in zip(names, optimizer.param_groups)):
        log("[periods] the night's optimizer groups are not named by parameter: every part at the night's rate")
        return None
    rate_of: Dict[int, float] = {}
    for group, group_names in zip(optimizer.param_groups, names):
        for parameter, name in zip(group["params"], group_names):
            rate_of[id(parameter)] = round(periods.rate(name, age), 6)
    classes = sorted(set(rate_of.values()))
    rates = periods.rates(age)
    if all(abs(rate - 1.0) < 1e-6 for rate in classes):
        log(f"[periods] the night trains every part at its full rate ({periods.describe(age)})")
        return rates
    original = getattr(optimizer, "_hbp_unscaled_step", None) or optimizer.step
    optimizer._hbp_unscaled_step = original

    def rate_of_parameter(parameter) -> float:
        """A parameter's plasticity; one that joined the optimizer since (a pathway the night formed, a
        layer it grew: ``optim.attach_parameters``) found by its name in the trainer's groups now."""
        found = rate_of.get(id(parameter))
        if found is None:
            found = 1.0
            for group, group_names in zip(optimizer.param_groups, getattr(trainer, "_group_names", None) or ()):
                for other, name in zip(group["params"], group_names):
                    if other is parameter:
                        found = round(periods.rate(name, age), 6)
            rate_of[id(parameter)] = found
        return found

    def step(closure=None):
        """One step of the night: each plasticity class in turn, at its rate (see ``install_night``)."""
        if closure is not None:
            return original(closure)
        held: List[Tuple[object, object]] = [(p, p.grad) for g in optimizer.param_groups for p in g["params"]
                                             if p.grad is not None]
        rates_before = [g["lr"] for g in optimizer.param_groups]
        result = None
        try:
            for rate in sorted({rate_of_parameter(p) for p, _ in held}):
                for parameter, grad in held:
                    parameter.grad = grad if rate_of_parameter(parameter) == rate else None
                for group, before in zip(optimizer.param_groups, rates_before):
                    group["lr"] = before * rate
                result = original()
        finally:
            for parameter, grad in held:
                parameter.grad = grad
            for group, before in zip(optimizer.param_groups, rates_before):
                group["lr"] = before
        return result

    optimizer.step = step
    log(f"[periods] the night trains each part at its plasticity ({periods.describe(age)})")
    return rates

