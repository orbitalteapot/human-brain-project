"""Tuning its core: it chooses how to train itself, and keeps what helps.

Sleep (``sleep.py``) consolidates what it was told, with fixed settings, and undoes
itself if the brain forgot. Tuning is the same measured step with the choice handed to
the self: *how* to train — how fast, how much of what is new against what it already
knew, how long — and whether to **grow**. It learns which of those work for it from
what each did, the way it learns which advisor to ask.

**The plans are bounded.** It picks among ``PLANS``, not arbitrary numbers: learning
rate between half and twice the schedule's, at most a few hundred steps, at most half
of each batch new material. A choice outside what has been tested would be a way to
damage itself faster than the guard can measure.

**Every plan is measured and kept only if it helps.** The guard is sleep's: held-out
loss on text it never trains on must not rise by more than ``max_forgetting``, or every
weight, the target, the clock and the schedule are restored. The outcome credited to
the plan is what it learned (journal loss down, in nats) minus a heavy penalty for any
forgetting, so a plan that learns fast by overwriting is valued below one that learns
slowly and keeps the rest.

**Growing**, five ways (``brain/growth/ops.py``, each keeping what the brain computes
at the moment it grows): its workspace gains a layer born as the identity (``grow``),
its workspace's feed-forward gains units whose outgoing weights start at zero
(``widen``), its self cortex does either (``grow_self``, ``widen_self``:
docs/brain-anatomy.md), or its episodic stores may hold more (``remember``, only when they
are nearly full). The optimizer keeps every existing parameter's statistics; the slow-moving
target copy grows with it. The night's text steps never pass through the workspace, so
the round reads its rows as *moments* too, as the connect phase does
(``brain/connectome_training.py``): after every text step, a step on the same rows that
moves only what grew (the new layer, or the new units, tried as a feed-forward of their
own until they are kept). A layer or units stay only if the round is kept and held-out
moments are better with them than without them (a lesion); then the units are folded
into the feed-forward. Otherwise the growth is taken out again. Growth is only
considered once ordinary tuning has stopped helping — capacity is what it asks for when
practice no longer pays — and the ways to grow are chosen among by the same credit as
every plan: untried first, then by what each did for it.

**Where it is needed** (``choose_by_need``, ``brain/growth/need.py``): each part — the
workspace, the self cortex, every region with layers of its own, the stores, the pathways —
has a need measured at night from its own signals (its objective's error stuck high, its
activations saturating its width, a store nearly full, a pathway's evidence). The neediest
that fits grows first: a region gains units or a layer of its own (``grow_region``,
``widen_region``: ``brain/growth/regions.py``), two regions a pathway (``connect``), the
workspace, the self cortex or the stores as before; the round's ``target`` names the part.
The same rules hold for each: function-preserving, trained on moments, kept only by a
lesion, judged by the continuity battery, undone past the budget.

**No ceiling but the budget.** No count of layers, no widest width: the memory budget is the
only limit on size (and the continuity battery the only one on change); the operations
measure that budget themselves, so a tuner cannot talk them past it.

**The memory budget is measured, never assumed** (``brain/growth/budget.py``): the core
device's memory, less what stays resident beside the training state and a headroom,
measured again at every start and every night, so new hardware raises it by itself. A
tuner nobody measured a budget for does not grow at all. What a parameter costs follows
the optimizer actually in use (8-bit moments or fp32 ones, ``bytes_per_parameter``).
The owner's ``--memory-budget-gb`` can only lower it.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


@dataclass(frozen=True)
class Plan:
    """One way to train itself for a round: the learning rate's scale, the share of new material
    in each batch, the steps, and whether (and how) it grows."""

    lr_scale: float = 1.0
    journal_share: float = 0.25
    steps: int = 200
    grow: str = ""          # "", or the kind of growth (brain/growth/ops.py: KINDS)


PLANS: Dict[str, Plan] = {
    "gentle": Plan(lr_scale=0.5, journal_share=0.25, steps=100),
    "steady": Plan(lr_scale=1.0, journal_share=0.25, steps=200),
    "focused": Plan(lr_scale=1.0, journal_share=0.5, steps=200),
    "intense": Plan(lr_scale=2.0, journal_share=0.25, steps=300),
    "grow": Plan(lr_scale=1.0, journal_share=0.25, steps=300, grow="deepen"),
    "widen": Plan(lr_scale=1.0, journal_share=0.25, steps=300, grow="widen"),
    "remember": Plan(lr_scale=1.0, journal_share=0.25, steps=200, grow="memory"),
    # The self cortex grows the same ways, and is kept only where it helped (docs/brain-anatomy.md).
    "grow_self": Plan(lr_scale=1.0, journal_share=0.25, steps=300, grow="deepen_self"),
    "widen_self": Plan(lr_scale=1.0, journal_share=0.25, steps=300, grow="widen_self"),
    # A region's own layers, and a pathway between two regions, grow where a part's measured need
    # asks (brain/growth/need.py): chosen by ``choose_by_need``, with the part as the round's target.
    "grow_region": Plan(lr_scale=1.0, journal_share=0.25, steps=300, grow="deepen_region"),
    "widen_region": Plan(lr_scale=1.0, journal_share=0.25, steps=300, grow="widen_region"),
    "connect": Plan(lr_scale=1.0, journal_share=0.25, steps=200, grow="pathway"),
}
#: The plans a part's need asks for: by the part (a region, or one of these) and what it asks.
NEED_PLANS = {("workspace", "deepen"): "grow", ("workspace", "widen"): "widen",
              ("self_cortex", "deepen"): "grow_self", ("self_cortex", "widen"): "widen_self",
              ("memory", "memory"): "remember", ("pathways", "pathway"): "connect",
              ("region", "deepen"): "grow_region", ("region", "widen"): "widen_region"}
#: Growth plans that need a target part (chosen by need only).
TARGETED = ("grow_region", "widen_region", "connect")
#: The plans that grow it, in the order an untried one is offered.
GROWTH_PLANS = tuple(name for name, plan in PLANS.items() if plan.grow)
GROWTH_LABEL = {"deepen": "+1 layer", "widen": "+units", "memory": "+memory",
                "deepen_self": "+1 self", "widen_self": "+self units", "deepen_region": "+region layer",
                "widen_region": "+region units", "pathway": "+pathway"}
FORGETTING_PENALTY = 10.0      # nats of credit lost per unit of relative forgetting
PLATEAU = 0.01                 # learned below this (nats) counts as practice not paying
#: Weights + gradients + 8-bit Adam moments + the slow copy, in bf16: the presets' figure. A
#: tuner uses the measured optimizer's own (``Tuner.bytes_per_parameter``, from the budget):
#: plain AdamW keeps fp32 moments and costs almost twice this.
BYTES_PER_PARAMETER = 7.4


@dataclass
class PlanRecord:
    """What one plan has done for it: how often tried, the total outcome, how often kept."""

    tries: int = 0
    total: float = 0.0
    kept: int = 0

    @property
    def mean(self) -> float:
        """The mean outcome of the plan, in nats (0 before it is tried)."""
        return self.total / self.tries if self.tries else 0.0


@dataclass
class Tuner:
    """What it has learned about how to train itself."""

    records: Dict[str, PlanRecord] = field(default_factory=dict)
    history: List[Dict[str, object]] = field(default_factory=list)
    #: Kept for what older tuners saved; not a ceiling: the measured budget is the only limit on
    #: size (``can_grow``), and the continuity battery the only one on change.
    max_layers: int = 0
    #: What the training state may reach: measured (``set_budget``), never carried from
    #: an earlier start. None — nobody measured one here — means it does not grow.
    memory_budget_bytes: Optional[float] = None
    seed: int = 0
    #: Bytes per parameter of the optimizer in use (the budget's measurement).
    bytes_per_parameter: float = BYTES_PER_PARAMETER
    budget: Optional[object] = field(default=None, repr=False, compare=False)
    #: The last budget measured, for reading (``state``); never used to decide.
    last_budget: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self):
        for name in PLANS:
            self.records.setdefault(name, PlanRecord())
        self._random = random.Random(self.seed + len(self.history))

    # ---------------------------------------------------------------- budget
    def set_budget(self, budget, cap_gb: Optional[float] = None) -> None:
        """The budget measured now (``brain.growth.measure``): what growth may reach."""
        if cap_gb:
            budget.with_cap(cap_gb)
        self.budget = budget
        self.memory_budget_bytes = float(budget.for_state)
        self.bytes_per_parameter = float(budget.bytes_per_parameter)
        self.last_budget = {"room_gb": round(budget.room / 1e9, 3),
                            "for_state_gb": round(budget.for_state / 1e9, 3),
                            "layers_left": budget.layers_left, "device": budget.device,
                            "optimizer": budget.optimizer, "measured_at": budget.measured_at}

    def room(self) -> str:
        """The measured memory budget, in one line."""
        from ..growth.budget import report_line

        return report_line(self.budget)

    # --------------------------------------------------------------- choosing
    def plateaued(self, window: int = 3) -> bool:
        """Whether ordinary tuning has stopped paying: each of the last ``window`` rounds that did
        not grow learned less than ``PLATEAU`` nats."""
        recent = [h for h in self.history if h["plan"] not in GROWTH_PLANS][-window:]
        return len(recent) >= window and all(float(h["learned"]) < PLATEAU for h in recent)

    def _fits(self, parameters: int, activation: float = 0.0, resident: float = 0.0,
              what: str = "it") -> Tuple[bool, str]:
        if self.memory_budget_bytes is None:
            return False, "no memory budget was measured here; growth waits for a night that measures one"
        if self.budget is not None:
            able, why = self.budget.allows(parameters, activation, resident)
            if not able:
                return False, f"{what} does not fit: {why}"
            return True, why
        return True, "within the budget"

    def can_grow(self, model, cfg, kind: str = "deepen", stores=()) -> Tuple[bool, str]:
        """Whether it may grow ``kind`` now (``brain/growth/ops.py``'s kinds), and why."""
        from ..growth import ops

        if kind in ("deepen_region", "widen_region", "pathway"):
            return False, "grown where a part's measured need asks for it (choose_by_need)"
        part = "self" if kind.endswith("_self") else "workspace"
        kind = kind[: -len("_self")] if part == "self" else kind
        region, attribute = ops.STACKS[part]
        stack = getattr(getattr(model, region, None), attribute, None)
        words = ops.STACK_WORDS[part]
        if not hasattr(stack, "layers") or not len(stack.layers):
            return False, f"{words} is not a stack it can extend"
        if kind == "deepen":
            per_layer = sum(p.numel() for p in stack.layers[-1].parameters())
            act = self.budget.layer_activation if self.budget is not None else 0.0
            able, why = self._fits(per_layer, act, what="a layer")
            if able and self.budget is None:
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                needed = (trainable + per_layer) * self.bytes_per_parameter
                if needed > self.memory_budget_bytes:
                    able, why = False, (f"a layer would bring training to {needed / 1e9:.1f} GB, "
                                        f"over the {self.memory_budget_bytes / 1e9:.1f} GB budget")
        elif kind == "widen":
            ffn = getattr(stack.layers[-1], "ffn", None)
            down = getattr(ffn, "down_proj", None)
            if down is None:
                return False, f"{words} has no gated feed-forward to widen"
            hidden, dim = down.weight.shape[1], down.weight.shape[0]
            units = ops.widen_step(hidden)
            count = 3 * dim * units * (ops.layer_count(model) if part == "workspace" else len(stack.layers))
            act = self.budget.unit_activation * units if self.budget is not None else 0.0
            able, why = self._fits(count, act, what=f"{units} more units a layer")
        elif kind == "memory":
            held = [s for s in stores if s is not None]
            if not held or not any(len(s) >= ops.MEMORY_FULL * s.capacity for s in held):
                return False, "its memory is not nearly full"
            extra = ops.memory_step(cfg.episodic_capacity) - cfg.episodic_capacity
            per = self.budget.episode_bytes if self.budget is not None else 0.0
            able, why = self._fits(0, resident=extra * per, what=f"{extra:,} more episodes")
        else:
            return False, f"no such growth: {kind}"
        if not able:
            return False, why
        if not self.plateaued():
            return False, "ordinary tuning is still paying off"
        return True, "practice has stopped paying; asking for capacity"

    def growth_options(self, model, cfg, stores=()) -> Dict[str, Tuple[bool, str]]:
        """Every growth plan: whether it may be chosen now, and why."""
        return {name: self.can_grow(model, cfg, PLANS[name].grow, stores) for name in GROWTH_PLANS}

    def plan_for(self, need) -> Optional[str]:
        """The plan a part's need (``brain/growth/need.py``) asks for, or None."""
        key = need.part if need.part in ("workspace", "self_cortex", "memory", "pathways") else "region"
        return NEED_PLANS.get((key, need.asks))

    def choose_by_need(self, model, cfg, found, stores=(), urgent: float = 0.8
                       ) -> Optional[Tuple[str, str, object]]:
        """Growth where it is needed: the neediest part (``found``: ``need.needs``, ranked) whose need
        is at least ``need.NEED_FLOOR``, that the night can grow (its moments reach it) and whose
        growth fits the measured budget, tried in turn. Only once practice has stopped paying, or
        for a need of at least ``urgent``. Returns ``(plan, why, need)``, or None (the plans' own
        choice then)."""
        from ..growth import need as needs_

        if self.memory_budget_bytes is None:
            return None
        plateaued = self.plateaued()
        for found_need in found:
            if found_need.score < needs_.NEED_FLOOR or found_need.waits:
                continue
            if not plateaued and found_need.score < urgent:
                continue
            plan = self.plan_for(found_need)
            if plan is None:
                continue
            if plan not in TARGETED:
                able, _ = self.can_grow_now(model, cfg, PLANS[plan].grow, stores)
                if not able:
                    continue
            return plan, f"{needs_.WORDS.get(found_need.part, 'its ' + found_need.part)} needs it most " \
                         f"(need {found_need.score:.2f}: {found_need.why})", found_need
        return None

    def can_grow_now(self, model, cfg, kind: str, stores=()) -> Tuple[bool, str]:
        """``can_grow`` without the wait for practice to stop paying (a measured need asked)."""
        history, self.history = self.history, [{"plan": "steady", "learned": 0.0}] * 3 + list(self.history)
        try:
            return self.can_grow(model, cfg, kind, stores)
        finally:
            self.history = history

    def choose(self, model=None, cfg=None, temperature: float = 1.0, stores=()) -> Tuple[str, str]:
        """A plan, and why. Growth first when practice has stopped paying and a way to
        grow fits (among the ways, untried first, then by what each did for it); otherwise
        untried plans first, then by what each has done for it, at the temperature its
        affect sets."""
        temperature_ = max(float(temperature), 0.05)
        if model is not None:
            able = [n for n, (ok, _) in self.growth_options(model, cfg, stores).items() if ok]
            if able:
                untried = [n for n in able if self.records[n].tries == 0]
                if untried:
                    return untried[0], (f"practice has stopped paying; asking for capacity "
                                        f"({PLANS[untried[0]].grow}, not tried yet)")
                weights = [math.exp(self.records[n].mean / (0.1 * temperature_)) for n in able]
                pick = self._random.choices(able, weights=weights)[0]
                return pick, (f"practice has stopped paying; {PLANS[pick].grow} averaged "
                              f"{self.records[pick].mean:+.3f} nats over {self.records[pick].tries} tries")
        options = [n for n in PLANS if n not in GROWTH_PLANS]
        untried = [n for n in options if self.records[n].tries == 0]
        if untried:
            return untried[0], "not tried yet"
        temperature = max(float(temperature), 0.05)
        weights = [math.exp(self.records[n].mean / (0.1 * temperature)) for n in options]
        pick = self._random.choices(options, weights=weights)[0]
        return pick, f"averaged {self.records[pick].mean:+.3f} nats over {self.records[pick].tries} tries"

    # ---------------------------------------------------------------- credit
    def credit(self, plan: str, report: Dict[str, object]) -> float:
        """Credit ``plan`` with one round's outcome: what it learned minus ``FORGETTING_PENALTY``
        times what it forgot, never positive when the round was undone, and a failure when the
        numbers are not finite. Returns the outcome; the last 200 are kept in the history."""
        learned = float(report.get("learned", 0.0) or 0.0)
        forgetting = max(0.0, float(report.get("forgetting", 0.0) or 0.0))
        kept = bool(report.get("kept"))
        if not (math.isfinite(learned) and math.isfinite(forgetting)):
            learned, forgetting, kept = 0.0, 1.0, False
        outcome = learned - FORGETTING_PENALTY * forgetting
        if not kept:
            outcome = min(outcome, 0.0)
        record = self.records[plan]
        record.tries += 1
        record.total += outcome
        record.kept += int(kept)
        self.history.append({"plan": plan, "learned": learned if kept else 0.0,
                             "forgetting": forgetting, "kept": kept, "outcome": outcome})
        self.history = self.history[-200:]
        return outcome

    def describe(self) -> str:
        """Every plan and what it has done for it, for its owner, with the memory budget."""
        lines = ["How it tunes itself (mean outcome in nats: learned minus forgetting):",
                 f"  {self.room()}"]
        for name, plan in PLANS.items():
            r = self.records[name]
            lines.append(f"  {name:12s} lr x{plan.lr_scale:<4g} new {plan.journal_share:.0%} "
                         f"{plan.steps:4d} steps {GROWTH_LABEL.get(plan.grow, ''):14s} "
                         f"tried {r.tries:3d}, kept {r.kept:3d}, mean {r.mean:+.4f}")
        return "\n".join(lines)

    def state(self) -> Dict[str, object]:
        """What to save: the plans' records, the history, the layer cap and the last budget
        measured."""
        return {"records": {k: asdict(v) for k, v in self.records.items()},
                "history": list(self.history), "max_layers": self.max_layers,
                "last_budget": dict(self.last_budget)}

    def load_state(self, state: Dict[str, object]) -> None:
        """What it learned about training itself. The memory budget is not carried: it is
        measured again where the tuner is used (a stored figure may be another machine's)."""
        for name, row in dict(state.get("records") or {}).items():
            if name in PLANS:
                self.records[name] = PlanRecord(**row)
        self.history = list(state.get("history") or [])
        self.max_layers = 0              # an older tuner's ceiling is not carried: the budget decides
        self.last_budget = dict(state.get("last_budget") or {})


# ------------------------------------------------------------------ growing
# The operations are brain/growth/ops.py (protected): they measure the budget themselves.
def identity_block(template: nn.Module) -> nn.Module:
    """A copy of ``template`` that computes the identity until training moves it."""
    from ..growth.ops import identity_block as block

    return block(template)


def grow(trainer, budget=None):
    """Append an identity layer to the workspace — model, target and optimizer
    (``brain.growth.ops.deepen``: refused past the budget)."""
    from ..growth.ops import deepen

    return deepen(trainer, budget)


def ungrow(growth) -> None:
    """Take a growth back, leaving everything as it was before it."""
    growth.take_back()


def undo_last_growth(trainer) -> bool:
    """Take back the newest growth not yet undone (``improve``'s trial that was not kept)."""
    for growth in reversed(list(getattr(trainer, "growths", []))):
        if not growth.undone:
            growth.take_back()
            return True
    return False


# -------------------------------------------------------------------- tuning
def _set_lr(trainer, base: List[float], scale: float) -> None:
    scheduler = trainer.scheduler
    scheduler.base_lrs = [b * scale for b in base]
    factors = [fn(scheduler.last_epoch) for fn in getattr(scheduler, "lr_lambdas", [])] or [1.0]
    for i, (group, b) in enumerate(zip(trainer.optimizer.param_groups, scheduler.base_lrs)):
        group["lr"] = b * factors[min(i, len(factors) - 1)]


def _held_out_moments(trainer, journal, corpus, options) -> List[torch.Tensor]:
    """Held-out windows of the ordinary corpus, as the round's guard draws them."""
    from .sleep import corpus_paths, held_out_windows

    paths = corpus_paths(Path(corpus), Path(journal))
    return held_out_windows(paths, trainer.cfg, int(options["sequence_length"]),
                            int(options.get("eval_windows", 32)), int(options.get("seed", 0)))


def tune(trainer, plan_name: str, journal, corpus, episodic=None, self_model=None,
         run: Optional[Callable] = None, budget=None, stores=(), trained=(),
         target: str = "", measured=None, **options) -> Dict[str, object]:
    """One round of the plan: grow if it says so, train with sleep's guard, keep or undo.

    What grew is trained on the round's rows read as moments (the module docstring) and
    kept only if the round is and a lesion on held-out moments says it helps: ``lesion``
    is the held-out moment loss without it minus with it. ``budget``: the tuner's
    measured budget (the operation measures again, and the tighter holds); ``stores``: the
    episodic stores a ``remember`` round grows with the trainer's; ``trained``: growths
    the owner asked for tonight, trained the same way but never judged or taken out.
    ``target``: the part a targeted plan grows (a region's name or a site's path; a pathway's
    name), and ``measured``: what the night's moments showed of each part (``need.Measured``:
    which site of the region is most saturated, the rows it carries)."""
    from ..connectome_training import alongside, held_out_loss, moments_step, reading_gate
    from ..growth import ops
    from .sleep import sleep

    run = run or sleep
    plan = PLANS[plan_name]
    base = list(trainer.scheduler.base_lrs)
    growth = None
    if plan.grow:
        try:
            # A layer through this module's ``grow`` (which measures for itself, with the
            # trainer's own measuring options); units and memory through the operations.
            if plan.grow in ("deepen_region", "widen_region"):
                from ..growth import regions

                if not target:
                    raise ops.Refused("no region was named for it to grow")
                growth = regions.grow(trainer, plan.grow, target, budget=budget, seed=trainer.steps,
                                      fold=False, saturation=getattr(measured, "saturation", None),
                                      rows=getattr(measured, "rows", None))
            elif plan.grow == "pathway":
                from ..growth import regions

                if not target:
                    raise ops.Refused("no pathway was named for it to form")
                growth = regions.pathway(trainer, target, budget=budget)
            else:
                growth = (grow(trainer) if plan.grow == "deepen" else
                          ops.grow(trainer, plan.grow, budget=budget, stores=[episodic, *stores],
                                   seed=trainer.steps, fold=False))
        except ops.Refused as refused:
            return {"plan": plan_name, "slept": False, "kept": False, "grew": False,
                    "reason": f"it did not grow: {refused}",
                    "workspace_layers": ops.layer_count(trainer.model)}
    owners = [g for g in trained if g is not None and not g.undone]
    learning = [p for g in ([growth] if growth is not None else []) + owners for p in g.params]
    layers = ops.layer_count(trainer.model)
    seen: List[float] = []
    gate = None
    try:
        _set_lr(trainer, base, plan.lr_scale)
        options.setdefault("max_steps", plan.steps)
        options.setdefault("journal_share", plan.journal_share)
        if not learning:
            report = run(trainer, journal, corpus, episodic, self_model, **options)
        else:
            # Moments need two rows at least for the world model's prediction of the next.
            options.setdefault("sequence_length",
                               max(2, min(int(trainer.cfg.sequence_length), 4)))
            gate = reading_gate(trainer)
            with alongside(trainer, lambda rows: moments_step(trainer, rows, gate, learning)) as seen:
                report = run(trainer, journal, corpus, episodic, self_model, **options)
    except BaseException:
        if growth is not None:
            ungrow(growth)
        for asked in owners:              # the owner's growth stays: as it was asked
            asked.settle()
        raise
    finally:
        _set_lr(trainer, base, 1.0)
    if growth is not None and report.get("kept") and growth.params:
        held_out = _held_out_moments(trainer, journal, corpus, options)
        batch = int(options.get("batch_size", 4))
        with_it = held_out_loss(trainer, held_out, gate, batch)
        with growth.without():
            without = held_out_loss(trainer, held_out, gate, batch)
        report["lesion"] = without - with_it
        report["moment_loss_trained"] = (seen[0], seen[-1]) if seen else None
        if not report["lesion"] > 0.0:
            ungrow(growth)
    elif growth is not None and not report.get("kept"):
        ungrow(growth)
    if growth is not None and not growth.undone:
        growth.settle()                   # widened units folded into the feed-forward
    for asked in owners:
        asked.settle()
    if owners and seen:
        report.setdefault("moment_loss_trained", (seen[0], seen[-1]))
    report["plan"] = plan_name
    report["grew"] = bool(growth is not None and not growth.undone)
    if growth is not None:
        report["growth"] = growth.row()
    report["workspace_layers"] = ops.layer_count(trainer.model)
    report["workspace_layers_tried"] = layers
    return report


def describe_round(report: Dict[str, object], why: str = "") -> str:
    """One line on a tuning round: the plan, what it learned and forgot, and whether it was kept."""
    plan = report.get("plan", "?")
    head = f"Tuned with '{plan}'" + (f" ({why})" if why else "")
    if not report.get("slept"):
        return f"{head}: did not run — {report.get('reason', 'nothing to train on')}"
    kept = "kept" if report.get("kept") else "undone"
    grew = ""
    if plan in GROWTH_PLANS:
        growth = dict(report.get("growth") or {})
        grew = (f"; {growth.get('detail', 'it grew')}" if report.get("grew")
                else "; the growth was taken out again")
    return (f"{head}: {report.get('steps', 0)} steps, learned {report.get('learned', 0.0):+.4f} nats, "
            f"forgetting {report.get('forgetting', 0.0):+.2%} — {kept}{grew}")
