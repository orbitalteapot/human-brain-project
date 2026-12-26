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
            moments are not on the device (``frozen.py`` keeps them, on disk)
rest        not even one workspace layer can train beside what must stay resident:
            nothing trains tonight, and it says why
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
self, choosing, drives and the pathways between them — trains in full whenever anything
trains. That is a choice, and these are its reasons: the night's text phases (consolidate,
practice) train exactly those parts (a text step never passes through the workspace), so a
night that froze them would barely train at all; they feed one another in every objective,
with no stack of like layers that could take turns; and what outgrows a machine is the
workspace — it is what grows (``ops.py``) — while the rest is the size the brain was born
with. So when the rest of the brain and the frozen layers' weights leave no room for one
workspace layer, the night rests: the brain is never trained in pieces smaller than that.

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
    trained = per_layer * float(budget.grown_bytes_per_parameter) * slack
    frozen = per_layer * 2.0 * float(getattr(budget, "weight_bytes", 2.0) or 2.0) * slack
    rest = max(float(budget.state) - layers * trained, 0.0)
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
                 optimizer=str(getattr(budget, "optimizer", "")), limited=limited)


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
    stood."""

    mode: str
    layers: Tuple[int, ...]
    total: int
    reason: str
    need: float = 0.0
    holds: float = 0.0
    start: int = 0
    device: str = ""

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

    def trains_words(self) -> str:
        """What trains tonight, in a few words: ``trains 3 of 8 workspace layers (layers
        2..4)``, ``trains the whole brain``, ``rests``."""
        if self.mode == PARTIAL:
            return (f"trains {len(self.layers)} of {self.total} workspace layers "
                    f"({layer_words(self.layers)})")
        return "rests" if self.mode == REST else "trains the whole brain"

    def line(self) -> str:
        """The night's report line: ``trained 3 of 8 layers (layers 2..4); the rest on the
        next nights`` after a partial night, ``rested: <why>`` after a night that trained
        nothing, and nothing after a night that trained the whole brain."""
        if self.mode == PARTIAL:
            return (f"trained {len(self.layers)} of {self.total} layers ({layer_words(self.layers)}); "
                    f"the rest on the next nights")
        if self.mode == REST:
            return f"rested: {self.reason}"
        return ""

    def as_dict(self) -> Dict[str, object]:
        """The plan, JSON-ready (``from_dict`` reads it back), with its report line."""
        out = asdict(self)
        out["layers"] = list(self.layers)
        out["line"] = self.line()
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "NightPlan":
        """A plan from ``as_dict``'s figures (unknown keys ignored)."""
        names = {f for f in cls.__dataclass_fields__}
        fields = {k: v for k, v in dict(data).items() if k in names}
        fields["layers"] = tuple(int(i) for i in fields.get("layers") or ())
        return cls(**fields)


def _is_core(budget) -> bool:
    """Whether ``budget`` is the machines' (``budget.CoreBudget``), not one machine's."""
    return hasattr(budget, "spark") and hasattr(budget, "stages_used")


def plan_night(budget, *, start: int = 0, absent: str = "", where: str = "") -> NightPlan:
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
    reads it beside the checkpoint); **rest** when not one can. ``absent`` says, in words,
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
    count = costs.trainable_layers()
    limit = " (your limit)" if costs.limited else ""
    shards = f"; {absent}" if absent else ""
    common = dict(need=costs.whole, holds=costs.holds, start=int(start) % total if total else 0,
                  device=costs.device)
    if count >= costs.layers and costs.whole <= costs.holds:
        if absent:
            reason = f"{absent}: tonight it trains on {where} alone, which holds it"
        else:
            reason = (f"its whole training state ({_gb(costs.whole)}) fits {where} "
                      f"({_gb(costs.holds)}{limit}): every part trains")
        return NightPlan(WHOLE, tuple(range(total)), total, reason, **common)
    if count >= 1:
        layers = rotation(start, count, total)
        reason = (f"its whole training state needs {_gb(costs.whole)} and {where} holds "
                  f"{_gb(costs.holds)}{limit}{shards}: tonight {count} of its {total} workspace "
                  f"layers train ({layer_words(layers)}) beside the rest of the brain, and the "
                  f"other {total - count} stay as they are, frozen; they train on the next nights")
        return NightPlan(PARTIAL, layers, total, reason, **common)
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
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + ".tmp")
            temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(temporary, self.path)
        except OSError as error:
            self.log(f"[night] where the rotation of partial nights stands ({self.path}) was not "
                     f"written: {error}; the next night trains the same layers again")
