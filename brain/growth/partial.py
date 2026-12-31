"""Training less when the brain no longer fits its machines: how tonight trains.

The owner's decision, for a living brain that no longer fits the hardware (a machine
removed, or the brain moved to a smaller one): **keep it whole, train less.** It keeps
living by day as long as running it fits; its nights train only what fits, or wait until
the hardware is back; nothing it learned is lost.

This module decides how a night trains from the budget measured at its start
(``budget.py``), and from nothing else. It is plain arithmetic on numbers — no tensor, no
device — so the night (``brain/regionparallel/lifecore.py``, ``live_in_world.py``,
``night.py``) and the owner's commands can ask it alike. There are four ways a night trains:

==========  ==============================================================================
whole       everything fits this machine: the night trains the whole brain, as always
across      the brain fits this Spark and the core shards that came: it trains across them
            (``lifecore.py``), as always
partial     only k of its L workspace layers can train beside the rest of the brain: those
            k train tonight, and the others are frozen for the whole night — their weights
            are there for every forward pass, but they get no gradients and their optimizer
            moments are not on the device (``frozen.py`` keeps them, on disk). Where that
            trains every layer sooner, the language's layers take turns too (``Costs.best``);
            where not one layer fits beside the rest of the brain training, even at one row a
            step, only the smallest useful part trains: the rest of the brain is frozen too
            (``core_frozen``; ``plan_night``'s ``smallest``, which ``frozen.plan_tonight`` asks for
            once fewer rows did not help)
rest        not one workspace or language layer can train, even with everything else frozen,
            at one row a step (``frozen.fewer_rows``): nothing trains tonight, and it says why
==========  ==============================================================================

**What each part costs** (``Costs``, read from a ``budget.Budget``: the cost model growth
uses, at the bytes per parameter of the optimizer the trainer builds)::

    what the training state may reach   the budget's ``for_state``: the device less its
                                        headroom and what stays resident (activations, the
                                        episodic stores, the living brain's own copy, undo
                                        snapshots...), the owner's limit included
      >= the rest of the brain          everything outside the workspace's layers, training:
                                        weights, gradients, moments, its share of the slow copy
       + k   layers that train          weights, gradients, moments and a whole slow copy each
       + L-k layers that are frozen     weights and slow copy only

**What trains besides the workspace.** The rest of the brain — the readers, speech, memory,
self, choosing, drives and the pathways between them — trains on every partial night that
can hold it: the night's text phases (consolidate, practice) train those parts (a text step
never passes through the workspace). The language's stacks of layers — speech's decoder,
reading's encoder, the stacks of like layers outside the workspace (``budget.language_layers``)
— may take turns as the workspace's do, in a rotation of their own; the vocabulary, the heads
and every region still train every night.

**Every layer trains within the fewest nights, so more room never trains less**
(``Costs.best``). Of every split between workspace layers and language layers that fits, a
night takes the one under which the stack that trains least tonight trains the largest share
of its layers, then the most of both: its whole language where that is best, its language's
layers in turn otherwise. Every split that fits in less room fits in more, so more room never
chooses a worse one. (Before, the language took turns only where not one workspace layer fitted
beside it: small-donor on a 17 GB card trained 1 of its 12 workspace layers with nothing beside
it, and 4 of 12 and 5 of its 28 language layers with 1.5 GB taken: docs/local-test-report.md,
issue 5.) ``trained`` compares two plans the same way. Where nothing fits at the night's rows a
step, fewer rows are planned (``frozen.fewer_rows``); where nothing fits at one row, the
smallest useful part (above). Only when not one layer fits, with everything else frozen, at one
row a step does the night rest.

**Which layers.** By rotation (``rotation``): tonight's k layers follow on from where the
last partial night stopped, wrapping round past the last layer, so over ``ceil(L / k)``
nights every layer has trained. Where the rotation stands is kept beside the checkpoint
(``<checkpoint>.rotation.json``, ``Rotation``), as the night's ledger is, and it moves on
only when a night's training is saved: a night abandoned, or one that kept nothing, leaves
the same layers for the next.

**Growth waits** on a night that cannot train the whole brain: the brain does not fit, so it
has no room to grow into (``frozen.py``; ``ops.check`` refuses every kind of growth then).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

GB = 1e9

#: The ways a night trains.
WHOLE, ACROSS, PARTIAL, REST = "whole", "across", "partial", "rest"
MODES = (WHOLE, ACROSS, PARTIAL, REST)

#: Beside the checkpoint: where the rotation of partial nights stands (``Rotation``).
ROTATION_SUFFIX = ".rotation.json"
#: How many saved nights the rotation file remembers.
HISTORY = 30


def _gb(value: float) -> str:
    """Bytes in words for the owner: ``12.34 GB``, or ``40.2 MB`` under a gigabyte."""
    return f"{value / GB:.2f} GB" if abs(value) >= GB else f"{value / 1e6:.1f} MB"


# ------------------------------------------------------------------ what each part costs
@dataclass(frozen=True)
class Costs:
    """What each part of a night's training state costs on one machine, in bytes, the
    allocator's slack included.

    ``holds``: what the training state may reach there; ``rest``: everything outside the
    workspace's layers, training; ``trained_layer``: one workspace layer that trains (its
    weights, gradients, optimizer moments and whole slow copy); ``frozen_layer``: one that
    does not (its weights and slow copy: forward passes still run through it); ``layers``:
    how many the workspace has. ``limited``: ``holds`` is the owner's limit, not the
    machine's memory."""

    holds: float
    rest: float
    trained_layer: float
    frozen_layer: float
    layers: int
    device: str = ""
    optimizer: str = ""
    limited: bool = False
    #: The language's stacks' layers (``budget.language_layers``: speech's decoder, reading's
    #: encoder), and what one costs training and frozen (on average): part of ``rest`` while
    #: they all train, taking turns too when not one workspace layer fits beside them (``turns``).
    language: int = 0
    language_trained: float = 0.0
    language_frozen: float = 0.0
    #: The rest of the brain outside the workspace's and the language's layers frozen too: its
    #: weights and slow copy only (``core``'s parameters without gradients or moments), for the
    #: smallest useful part (``best(core_trains=False)``); 0: not known, never frozen.
    core_frozen: float = 0.0

    def need(self, trained: int) -> float:
        """Bytes of training state when ``trained`` of the workspace's layers train and the
        others are frozen."""
        trained = max(0, min(int(trained), self.layers))
        return self.rest + trained * self.trained_layer + (self.layers - trained) * self.frozen_layer

    @property
    def whole(self) -> float:
        """Bytes of the whole brain's training state: every layer training."""
        return self.need(self.layers)

    @property
    def resident(self) -> float:
        """What must be there for anything to train: the rest of the brain training, and
        every workspace layer's weights and slow copy."""
        return self.need(0)

    @property
    def core(self) -> float:
        """What trains whenever anything trains, the language's layers taking turns too: the rest
        of the brain less its language stacks (the vocabulary, the heads, every region)."""
        return max(self.rest - self.language * self.language_trained, 0.0)

    def need_turns(self, trained: int, spoken: int) -> float:
        """Bytes of training state when ``trained`` workspace layers and ``spoken`` of the language's
        layers train, every other one frozen."""
        trained = max(0, min(int(trained), self.layers))
        spoken = max(0, min(int(spoken), self.language))
        return (self.core + trained * self.trained_layer + (self.layers - trained) * self.frozen_layer
                + spoken * self.language_trained + (self.language - spoken) * self.language_frozen)

    def need_parts(self, trained: int, spoken: int, core_trains: bool = True) -> float:
        """``need_turns``, with the rest of the brain frozen too when not ``core_trains``."""
        need = self.need_turns(trained, spoken)
        return need if core_trains else need - self.core + self.core_frozen

    def coverage(self, trained: int, spoken: int) -> Tuple[float, float]:
        """How much of each stack ``trained`` workspace layers and ``spoken`` language layers are:
        ``(the least covered stack's share, both shares together)`` — a stack without layers counts
        as whole. ``1 / the first`` is how many nights it takes every layer to have trained."""
        shares = [min(int(trained), self.layers) / self.layers if self.layers > 0 else 1.0,
                  min(int(spoken), self.language) / self.language if self.language > 0 else 1.0]
        return min(shares), sum(shares)

    def best(self, core_trains: bool = True) -> Tuple[int, int]:
        """The workspace and language layers to train tonight beside the rest of the brain (frozen
        too when not ``core_trains``): of every split that fits, the one under which every layer has
        trained soonest — the largest share of the least covered stack (``coverage``) — then the
        most of both, then the most workspace layers. ``(0, 0)`` when not one layer fits. The
        language's layers all train (``spoken == language``) where that is best. Every split that
        fits in less room fits in more, so more room never trains less."""
        if self.layers <= 0 and self.language <= 0:
            return (0, 0)
        if not core_trains and self.core_frozen <= 0:
            return (0, 0)
        extra = self.language_trained - self.language_frozen
        chosen, score = (0, 0), None
        for trained in range(self.layers + 1):
            base = self.need_parts(trained, 0, core_trains)
            if base > self.holds:
                break
            if self.language <= 0:
                spoken = 0
            elif extra <= 0:
                spoken = self.language
            else:
                spoken = max(0, min(int((self.holds - base) // extra), self.language))
            if trained + spoken < 1:
                continue
            ranked = (*self.coverage(trained, spoken), trained)
            if score is None or ranked > score:
                chosen, score = (trained, spoken), ranked
        return chosen

    def turns(self) -> Tuple[int, int]:
        """When not one workspace layer can train beside the whole language: how many workspace
        layers and how many of the language's layers can train, both taking turns, given one at a
        time and in turn (a workspace layer first) while they fit. ``(0, 0)`` when not one does."""
        if self.language <= 0 or self.need_turns(0, 0) > self.holds:
            return (0, 0)
        trained = spoken = 0
        workspace_next = True
        while trained < self.layers or spoken < self.language:
            options = [w for w in ((True, False) if workspace_next else (False, True))
                       if (trained < self.layers if w else spoken < self.language)]
            for workspace in options:
                more = (trained + 1, spoken) if workspace else (trained, spoken + 1)
                if self.need_turns(*more) <= self.holds:
                    trained, spoken = more
                    break
            else:
                break
            workspace_next = not workspace_next
        return trained, spoken

    def trainable_layers(self) -> int:
        """How many workspace layers can train beside the rest of the brain: ``layers`` when
        the whole brain fits, 0 when not even one does."""
        if self.whole <= self.holds:
            return self.layers
        extra = self.trained_layer - self.frozen_layer      # a layer's gradients and moments
        left = self.holds - self.resident
        if left < 0 or extra <= 0:
            return 0
        # Fewer than all of them (the whole did not fit), whatever the rounding says.
        return max(0, min(int(left // extra), self.layers - 1))


def costs_of(budget, cap: Optional[float] = None) -> Costs:
    """The ``Costs`` of a one-machine ``budget.Budget`` (measured on a trainer, or counted
    from a checkpoint's config with ``measure_config``), ``cap`` bytes at most (the owner's
    limit on the training state, if it is not already the budget's own).

    The rest of the brain is the budget's training state less the workspace's layers at
    their own cost — the arithmetic ``CoreBudget`` uses — so the whole brain fits here
    exactly when the budget says its state fits (``state <= for_state``). A workspace layer's
    cost includes the self cortex's layers paired with it (``paired``), which train and rest
    with it: the self cortex is as deep as the workspace, and on a night that cannot hold
    both whole they take turns together."""
    slack = 1.0 + float(getattr(budget, "slack", 0.0) or 0.0)
    per_layer = int(budget.per_layer) + int(getattr(budget, "paired_per_layer", 0) or 0)
    layers = int(getattr(budget, "layers", 0) or 0)
    weight = float(getattr(budget, "weight_bytes", 2.0) or 2.0)
    trained = per_layer * float(budget.grown_bytes_per_parameter) * slack
    frozen = per_layer * 2.0 * weight * slack
    # The language's layers: reading's mirrored by the slow copy (as a workspace layer), speech's not.
    spoken = int(getattr(budget, "language_layers", 0) or 0)
    mirrored = float(getattr(budget, "language_mirrored", 0) or 0)
    plain = float(getattr(budget, "language_plain", 0) or 0)
    grown = float(budget.grown_bytes_per_parameter)
    language_trained = (mirrored * grown + plain * (grown - weight)) * slack / spoken if spoken else 0.0
    language_frozen = (mirrored * 2.0 * weight + plain * weight) * slack / spoken if spoken else 0.0
    rest = max(float(budget.state) - layers * trained, 0.0)
    # The rest of the brain outside the stacks, frozen too: its parameters at their weights and slow
    # copy (the share the slow copy mirrors, from the budget's own bytes a parameter), not trained.
    core = max(rest - spoken * language_trained, 0.0)
    per_parameter = float(getattr(budget, "bytes_per_parameter", 0.0) or 0.0)
    core_frozen = 0.0
    if per_parameter > 0:
        from ..hardware import optimizer_state_bytes

        unmirrored = optimizer_state_bytes("8bit" in str(getattr(budget, "optimizer", "")).lower(),
                                           "bf16" if weight == 2.0 else "fp32", 0.0)
        mirrored_share = min(max((per_parameter - unmirrored) / weight, 0.0), 1.0)
        core_frozen = core * weight * (1.0 + mirrored_share) / per_parameter
    holds = float(budget.for_state)
    own = getattr(budget, "cap", None)
    limits = [c for c in (own, cap) if c is not None]
    limited = False
    if limits:
        limit = min(limits)
        memory = (float(budget.total) - float(budget.headroom) - sum(budget.neighbours.values())
                  - sum(budget.resident.values()))
        limited = limit < memory
        holds = min(holds, limit)
    return Costs(holds=max(holds, 0.0), rest=rest, trained_layer=trained, frozen_layer=frozen,
                 layers=layers, device=str(getattr(budget, "device", "")),
                 optimizer=str(getattr(budget, "optimizer", "")), limited=limited,
                 language=spoken, language_trained=language_trained, language_frozen=language_frozen,
                 core_frozen=core_frozen)


# ------------------------------------------------------------------ which layers
def paired(index: int, workspace: int, selves: int) -> Tuple[int, ...]:
    """The self cortex's layers (of ``selves``) that train and rest with workspace layer
    ``index`` (of ``workspace``) on a partial night: spread evenly, each self-cortex layer
    with the workspace layer at the same depth (one each when they are as deep)."""
    workspace, selves = int(workspace), int(selves)
    if workspace <= 0:
        return ()
    return tuple(j for j in range(selves) if j * workspace // selves == int(index))


def rotation(start: int, count: int, total: int) -> Tuple[int, ...]:
    """The ``count`` workspace layers that train tonight: from ``start`` on, wrapping round
    past the last of ``total``. Successive nights that start where the last one stopped
    cover every layer in ``ceil(total / count)`` nights."""
    total, count = int(total), int(count)
    if total <= 0 or count <= 0:
        return ()
    count = min(count, total)
    start = int(start) % total
    return tuple((start + i) % total for i in range(count))


def layer_words(layers: Sequence[int]) -> str:
    """Layers in words, by runs: ``layers 2..4``, ``layers 7 and 0..1``, ``layer 3``."""
    runs: List[List[int]] = []
    for index in layers:
        if runs and int(index) == runs[-1][1] + 1:
            runs[-1][1] = int(index)
        else:
            runs.append([int(index), int(index)])
    if not runs:
        return "no layers"
    parts = [f"{a}..{b}" if b > a else f"{a}" for a, b in runs]
    head = "layer" if len(layers) == 1 else "layers"
    return f"{head} " + (parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1])


# ------------------------------------------------------------------ the plan
@dataclass(frozen=True)
class NightPlan:
    """How tonight trains (``plan_night``): its ``mode`` (``WHOLE``, ``ACROSS``,
    ``PARTIAL`` or ``REST``), the workspace ``layers`` that train (every one for a whole
    brain, none when it rests), how many it has (``total``), and why, in plain English
    (``reason``). ``need`` is what the whole brain's training state needs and ``holds``
    what the machine (or machines) hold for it, in bytes; ``start`` is where the rotation
    stood. Where the language's layers take turns too (``Costs.turns``), ``language`` are tonight's
    (of ``language_total``, its rotation from ``language_start``); ``language_total`` 0: every one
    trains. ``rows``: the rows a step the night trains at, where fewer than it asked for fit (0: as
    asked)."""

    mode: str
    layers: Tuple[int, ...]
    total: int
    reason: str
    need: float = 0.0
    holds: float = 0.0
    start: int = 0
    device: str = ""
    language: Tuple[int, ...] = ()
    language_total: int = 0
    language_start: int = 0
    rows: int = 0
    #: The advisor yields its memory tonight (``frozen.plan_tonight``, ``brain/night_teacher.py``):
    #: with it resident the night would rest, or train less than it can.
    advisor_yields: bool = False
    #: Only the smallest useful part trains: tonight's layers, and the rest of the brain is frozen
    #: too (``Costs.best(core_trains=False)``; ``frozen.freeze``), where even every layer frozen
    #: leaves no room for the rest of it to train.
    core_frozen: bool = False

    @property
    def trains(self) -> bool:
        """Whether anything trains tonight."""
        return self.mode != REST

    @property
    def whole(self) -> bool:
        """Whether the whole brain trains tonight (on one machine or across several)."""
        return self.mode in (WHOLE, ACROSS)

    @property
    def frozen(self) -> Tuple[int, ...]:
        """The workspace layers frozen tonight (every one when it rests)."""
        mine = set(self.layers)
        return tuple(i for i in range(self.total) if i not in mine)

    @property
    def next(self) -> int:
        """Where the rotation goes once tonight's training is saved: on past tonight's
        layers after a partial night, where it was after any other."""
        if self.mode != PARTIAL or self.total <= 0:
            return int(self.start)
        return (int(self.start) + len(self.layers)) % self.total

    @property
    def language_frozen(self) -> Tuple[int, ...]:
        """The language's layers frozen tonight (none unless they take turns)."""
        if not self.language_total:
            return ()
        mine = set(self.language)
        return tuple(i for i in range(self.language_total) if i not in mine)

    @property
    def language_next(self) -> int:
        """Where the language's rotation goes once tonight's training is saved."""
        if self.mode != PARTIAL or not self.language_total:
            return int(self.language_start)
        return (int(self.language_start) + len(self.language)) % self.language_total

    def _language_words(self) -> str:
        spoken = (f" and {len(self.language)} of its {self.language_total} language layers"
                  if self.language_total else "")
        return spoken + (", the rest of the brain frozen too" if self.core_frozen else "")

    def trains_words(self) -> str:
        """What trains tonight, in a few words: ``trains 3 of 8 workspace layers (layers
        2..4)`` (and how many of its language layers, when they take turns too), ``trains the
        whole brain``, ``rests``."""
        if self.mode == PARTIAL:
            return (f"trains {len(self.layers)} of {self.total} workspace layers "
                    f"({layer_words(self.layers)}){self._language_words()}")
        return "rests" if self.mode == REST else "trains the whole brain"

    def line(self) -> str:
        """The night's report line: ``trained 3 of 8 layers (layers 2..4); the rest on the
        next nights`` after a partial night, ``rested: <why>`` after a night that trained
        nothing, and nothing after a night that trained the whole brain."""
        yielded = "; the advisor yielded its memory for it" if self.advisor_yields else ""
        if self.mode == PARTIAL:
            return (f"trained {len(self.layers)} of {self.total} layers ({layer_words(self.layers)})"
                    f"{self._language_words()}; the rest on the next nights{yielded}")
        if self.mode == REST:
            return f"rested: {self.reason}"
        return yielded[2:]

    def as_dict(self) -> Dict[str, object]:
        """The plan, JSON-ready (``from_dict`` reads it back), with its report line."""
        out = asdict(self)
        out["layers"] = list(self.layers)
        out["language"] = list(self.language)
        out["line"] = self.line()
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "NightPlan":
        """A plan from ``as_dict``'s figures (unknown keys ignored)."""
        names = {f for f in cls.__dataclass_fields__}
        fields = {k: v for k, v in dict(data).items() if k in names}
        fields["layers"] = tuple(int(i) for i in fields.get("layers") or ())
        fields["language"] = tuple(int(i) for i in fields.get("language") or ())
        return cls(**fields)


def _is_core(budget) -> bool:
    """Whether ``budget`` is the machines' (``budget.CoreBudget``), not one machine's."""
    return hasattr(budget, "spark") and hasattr(budget, "stages_used")


def trained(plan: NightPlan) -> float:
    """How much of the brain ``plan`` trains, to compare two plans: the whole brain most, a rest
    least; between them, as ``Costs.best`` chooses, the share of the least covered stack (its
    workspace, its language, the rest of the brain) that trains tonight — every layer has trained
    within ``1 /`` that many nights — then the shares together. Only the smallest useful part (the
    rest of the brain frozen: ``core_frozen``) is less than any night that trains the rest."""
    if plan.mode in (WHOLE, ACROSS):
        return float("inf")
    if plan.mode == REST:
        return -1.0
    shares = [len(plan.layers) / plan.total if plan.total else 1.0,
              len(plan.language) / plan.language_total if plan.language_total else 1.0]
    least = 0.0 if plan.core_frozen else min(shares)
    return least + 1e-3 * sum(shares)


def plan_night(budget, *, start: int = 0, absent: str = "", where: str = "", language_start: int = 0,
               smallest: bool = False) -> NightPlan:
    """How tonight trains, decided from ``budget`` measured at its start.

    ``budget`` is one of:

    * a ``budget.CoreBudget`` — this Spark and the core shards that came: **across** them
      when the brain, as it is, fits them (the cut is the budget's), otherwise as this Spark
      alone, below, with the owner's limit;
    * a ``budget.Budget`` — one machine (``measure`` on a trainer, or ``measure_config`` from
      a checkpoint's config, without loading it);
    * a ``Costs`` — the figures themselves.

    On one machine: **whole** when the whole brain's training state fits; **partial** when
    some workspace layers can train beside the rest of the brain and every layer's weights
    and slow copy — as many as fit, chosen by ``rotation`` from ``start`` (``Rotation.start``
    reads it beside the checkpoint); else **partial** with the language's layers taking turns
    too (``Costs.turns``: tonight's from ``language_start``, ``Rotation.language_next``), when
    some workspace or language layers fit beside the rest; with ``smallest`` (``frozen.plan_tonight``, once
    fewer rows a step did not help), **partial** with the rest of the brain frozen too
    (``NightPlan.core_frozen``) when the layers that fit then train the smallest useful part; **rest**
    only when not one does. ``absent`` says, in words,
    what did not come tonight (``spark2 did not come``) and is told in the reason; ``where``
    names the machine in it (``this Spark`` across machines, ``this machine`` otherwise).

    Pure arithmetic: nothing is measured, loaded or written here."""
    total_layers = None
    if _is_core(budget):
        layers, hidden = int(budget.layers), int(budget.hidden)
        able, why = budget.fits(layers, hidden)
        used = budget.stages_used() if able else []
        if able and used:
            names = ", ".join(s.name for s in used)
            reason = (f"across this Spark and {names}: {budget.describe_cut()}"
                      + (f" ({absent})" if absent else ""))
            return NightPlan(ACROSS, tuple(range(layers)), layers, reason,
                             need=float(budget.training_state(layers, hidden)), holds=float(budget.for_state),
                             start=int(start), device=str(budget.device))
        if not absent:
            absent = ("no core shard came" if not budget.online else
                      "no core shard that came can hold a layer" if able else why)
        costs = costs_of(budget.spark, cap=budget.cap)
        where = where or "this Spark"
        total_layers = layers
    elif isinstance(budget, Costs):
        costs = budget
    else:
        costs = costs_of(budget)
    where = where or "this machine"
    total = int(total_layers if total_layers is not None else costs.layers)
    limit = " (your limit)" if costs.limited else ""
    shards = f"; {absent}" if absent else ""
    common = dict(need=costs.whole, holds=costs.holds, start=int(start) % total if total else 0,
                  device=costs.device)
    if costs.whole <= costs.holds:
        if absent:
            reason = f"{absent}: tonight it trains on {where} alone, which holds it"
        else:
            reason = (f"its whole training state ({_gb(costs.whole)}) fits {where} "
                      f"({_gb(costs.holds)}{limit}): every part trains")
        return NightPlan(WHOLE, tuple(range(total)), total, reason, **common)
    # The layers that train tonight, so that every layer has trained within the fewest nights
    # (``Costs.best``): more room never trains less (docs/local-test-report.md, issue 5).
    trained, spoken = costs.best()
    if trained + spoken >= 1 and (costs.language <= 0 or spoken >= costs.language):
        layers = rotation(start, trained, total)
        reason = (f"its whole training state needs {_gb(costs.whole)} and {where} holds "
                  f"{_gb(costs.holds)}{limit}{shards}: tonight {trained} of its {total} workspace "
                  f"layers train ({layer_words(layers)}) beside the rest of the brain, and the "
                  f"other {total - trained} stay as they are, frozen; they train on the next nights")
        return NightPlan(PARTIAL, layers, total, reason, **common)
    core_trains = trained + spoken >= 1
    if not core_trains and smallest:
        trained, spoken = costs.best(core_trains=False)
    if trained + spoken >= 1:
        layers = rotation(start, trained, total)
        speaking = rotation(language_start, spoken, costs.language)
        tonight = (f"tonight {trained} of its {total} workspace layers ({layer_words(layers)}) and {spoken} of "
                   f"its {costs.language} language layers ({layer_words(speaking)}) train")
        if core_trains:
            reason = (f"its whole training state needs {_gb(costs.whole)} and {where} holds "
                      f"{_gb(costs.holds)}{limit}{shards}; its language's layers take turns too, so that "
                      f"every layer has trained within the fewest nights: {tonight} beside the rest of the "
                      f"brain, the others frozen; they train on the next nights")
        else:
            reason = (f"its whole training state needs {_gb(costs.whole)} and {where} holds "
                      f"{_gb(costs.holds)}{limit}{shards}; not one layer can train beside the rest of the brain "
                      f"training ({_gb(costs.core)} of it), so only the smallest useful part trains: {tonight}, "
                      f"and the rest of the brain is frozen too; the others take their turns on the next nights")
        return NightPlan(PARTIAL, layers, total, reason, language=speaking, language_total=costs.language,
                         language_start=int(language_start) % costs.language if costs.language else 0,
                         core_frozen=not core_trains, **common)
    if costs.resident > costs.holds:
        inside = (f"the rest of the brain training and every workspace layer's weights and slow "
                  f"copy alone need {_gb(costs.resident)}")
    else:
        inside = (f"beside the rest of the brain training and every workspace layer's weights and "
                  f"slow copy ({_gb(costs.resident)}), not one workspace layer can train (each "
                  f"needs {_gb(costs.trained_layer - costs.frozen_layer)} more)")
    reason = (f"its training state needs {_gb(costs.whole)} and {where} holds {_gb(costs.holds)}"
              f"{limit}; {inside}{shards}: nothing trains tonight")
    return NightPlan(REST, (), total, reason, **common)


# ------------------------------------------------------------------ the rotation
class Rotation:
    """Where the rotation of partial nights stands, kept beside the checkpoint
    (``<checkpoint>.rotation.json``) as the night's ledger is: the next workspace layer to
    train, and the last ``HISTORY`` nights that trained only part of the brain.

    It is written only when a partial night's training is saved (``saved``), so a night
    abandoned, or one that kept nothing, leaves the same layers for the next. Reading never
    fails: a missing or unreadable file starts at layer 0; writing is best effort and said
    in the log when it fails (the next night then trains the same layers again)."""

    def __init__(self, path, log=print):
        self.path = Path(path)
        self.log = log

    @classmethod
    def beside(cls, checkpoint, log=print) -> "Rotation":
        """The rotation of the being whose checkpoint is ``checkpoint``."""
        checkpoint = Path(checkpoint)
        return cls(checkpoint.with_name(checkpoint.name + ROTATION_SUFFIX), log=log)

    def read(self) -> Dict[str, object]:
        """The file's contents; empty when there is none or it cannot be read."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def start(self, total: int) -> int:
        """The first layer tonight's rotation trains, for a workspace of ``total`` layers
        (one that grew or shrank since keeps its place, wrapped round)."""
        try:
            following = int(self.read().get("next", 0))
        except (TypeError, ValueError):
            following = 0
        return following % int(total) if int(total) > 0 else 0

    def language_next(self) -> int:
        """Where the language's rotation stands (``NightPlan.language_next``; ``plan_night`` wraps it
        round its layers)."""
        try:
            return max(int(self.read().get("language_next", 0)), 0)
        except (TypeError, ValueError):
            return 0

    def saved(self, plan: NightPlan, when: Optional[float] = None) -> None:
        """A partial night's training was saved: the rotation moves on past its layers
        (``plan.next``), and the night is remembered. Any other plan changes nothing."""
        if plan.mode != PARTIAL:
            return
        data = self.read()
        history = list(data.get("nights") or [])[-(HISTORY - 1):]
        history.append({"at": float(time.time() if when is None else when), "layers": list(plan.layers),
                        "total": int(plan.total)})
        data.update(next=int(plan.next), total=int(plan.total), nights=history)
        if plan.language_total:
            history[-1]["language"] = list(plan.language)
            data.update(language_next=int(plan.language_next), language_total=int(plan.language_total))
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + ".tmp")
            temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(temporary, self.path)
        except OSError as error:
            self.log(f"[night] where the rotation of partial nights stands ({self.path}) was not "
                     f"written: {error}; the next night trains the same layers again")
