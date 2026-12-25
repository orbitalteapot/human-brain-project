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

**Growing.** Its workspace can gain a layer. The new block is appended with its two
output projections at zero, so it is an exact identity: the brain computes precisely
what it did before, and the block only begins to matter as training moves those
projections. The optimizer keeps every existing parameter's statistics; the new ones
start fresh; the slow-moving target copy grows with it. If the round that follows is
not kept, the layer is taken out again. Growth is only considered once ordinary tuning
has stopped helping — capacity is what it asks for when practice no longer pays — and
never past ``max_layers`` or the memory budget.

**The memory budget is measured, never assumed** (``brain/growth/budget.py``): the core
device's memory, less what stays resident beside the training state and a headroom,
measured again at every start and every night, so new hardware raises it by itself. A
tuner nobody measured a budget for does not grow at all. What a parameter costs follows
the optimizer actually in use (8-bit moments or fp32 ones, ``bytes_per_parameter``).
The owner's ``--memory-budget-gb`` can only lower it.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..optim import attach_parameters, detach_parameters


@dataclass(frozen=True)
class Plan:
    lr_scale: float = 1.0
    journal_share: float = 0.25
    steps: int = 200
    grow: bool = False


PLANS: Dict[str, Plan] = {
    "gentle": Plan(lr_scale=0.5, journal_share=0.25, steps=100),
    "steady": Plan(lr_scale=1.0, journal_share=0.25, steps=200),
    "focused": Plan(lr_scale=1.0, journal_share=0.5, steps=200),
    "intense": Plan(lr_scale=2.0, journal_share=0.25, steps=300),
    "grow": Plan(lr_scale=1.0, journal_share=0.25, steps=300, grow=True),
}
FORGETTING_PENALTY = 10.0      # nats of credit lost per unit of relative forgetting
PLATEAU = 0.01                 # learned below this (nats) counts as practice not paying
#: Weights + gradients + 8-bit Adam moments + the slow copy, in bf16: the presets' figure. A
#: tuner uses the measured optimizer's own (``Tuner.bytes_per_parameter``, from the budget):
#: plain AdamW keeps fp32 moments and costs almost twice this.
BYTES_PER_PARAMETER = 7.4


@dataclass
class PlanRecord:
    tries: int = 0
    total: float = 0.0
    kept: int = 0

    @property
    def mean(self) -> float:
        return self.total / self.tries if self.tries else 0.0


@dataclass
class Tuner:
    """What it has learned about how to train itself."""

    records: Dict[str, PlanRecord] = field(default_factory=dict)
    history: List[Dict[str, object]] = field(default_factory=list)
    max_layers: int = 48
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
        from ..growth.budget import report_line

        return report_line(self.budget)

    # --------------------------------------------------------------- choosing
    def plateaued(self, window: int = 3) -> bool:
        recent = [h for h in self.history if h["plan"] != "grow"][-window:]
        return len(recent) >= window and all(float(h["learned"]) < PLATEAU for h in recent)

    def can_grow(self, model, cfg) -> Tuple[bool, str]:
        if not hasattr(model.prefrontal_cortex.workspace, "layers"):
            return False, "its workspace is not a stack it can extend"
        layers = len(model.prefrontal_cortex.workspace.layers)
        if layers >= self.max_layers:
            return False, f"its workspace already has {layers} layers, the most allowed"
        if self.memory_budget_bytes is None:
            return False, "no memory budget was measured here; growth waits for a night that measures one"
        per_layer = sum(p.numel() for p in model.prefrontal_cortex.workspace.layers[-1].parameters())
        if self.budget is not None:
            able, why = self.budget.allows(per_layer, self.budget.layer_activation)
            if not able:
                return False, f"a layer does not fit: {why}"
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        needed = (trainable + per_layer) * self.bytes_per_parameter
        if needed > self.memory_budget_bytes:
            return False, (f"a layer would bring training to {needed / 1e9:.1f} GB, over the "
                           f"{self.memory_budget_bytes / 1e9:.1f} GB budget")
        if not self.plateaued():
            return False, "ordinary tuning is still paying off"
        return True, "practice has stopped paying; asking for capacity"

    def choose(self, model=None, cfg=None, temperature: float = 1.0) -> Tuple[str, str]:
        """A plan, and why. Untried plans first; then by what each has done for it,
        at the temperature its affect sets."""
        options = [n for n in PLANS if n != "grow"]
        if model is not None:
            able, why_not = self.can_grow(model, cfg)
            if able:
                return "grow", why_not
        untried = [n for n in options if self.records[n].tries == 0]
        if untried:
            return untried[0], "not tried yet"
        temperature = max(float(temperature), 0.05)
        weights = [math.exp(self.records[n].mean / (0.1 * temperature)) for n in options]
        pick = self._random.choices(options, weights=weights)[0]
        return pick, f"averaged {self.records[pick].mean:+.3f} nats over {self.records[pick].tries} tries"

    # ---------------------------------------------------------------- credit
    def credit(self, plan: str, report: Dict[str, object]) -> float:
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
        lines = ["How it tunes itself (mean outcome in nats: learned minus forgetting):",
                 f"  {self.room()}"]
        for name, plan in PLANS.items():
            r = self.records[name]
            lines.append(f"  {name:8s} lr x{plan.lr_scale:<4g} new {plan.journal_share:.0%} "
                         f"{plan.steps:4d} steps{' +1 layer' if plan.grow else '':9s}  "
                         f"tried {r.tries:3d}, kept {r.kept:3d}, mean {r.mean:+.4f}")
        return "\n".join(lines)

    def state(self) -> Dict[str, object]:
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
        self.max_layers = int(state.get("max_layers", self.max_layers))
        self.last_budget = dict(state.get("last_budget") or {})


# ------------------------------------------------------------------ growing
def identity_block(template: nn.Module) -> nn.Module:
    """A copy of ``template`` that computes the identity until training moves it."""
    block = copy.deepcopy(template)
    with torch.no_grad():
        block.attention.o_proj.weight.zero_()
        block.ffn.down_proj.weight.zero_()
    return block


@dataclass
class Growth:
    block: nn.Module
    replica: Optional[nn.Module]
    params: List[nn.Parameter]


def grow(trainer) -> Growth:
    """Append an identity block to the workspace — model, target and optimizer."""
    workspace = trainer.model.prefrontal_cortex.workspace
    block = identity_block(workspace.layers[-1])
    workspace.layers.append(block)
    replica = None
    target = getattr(trainer, "target", None)
    if target is not None and "prefrontal_cortex" in target:
        replica = copy.deepcopy(block)
        for param in replica.parameters():
            param.requires_grad_(False)
        target["prefrontal_cortex"].workspace.layers.append(replica)
    params = [p for p in block.parameters() if p.requires_grad]
    attach_parameters(trainer, params)
    trainer.cfg.transformer_layers = len(workspace.layers)
    return Growth(block, replica, params)


def ungrow(trainer, growth: Growth) -> None:
    """Take a grown layer out again, leaving everything as it was before ``grow``."""
    workspace = trainer.model.prefrontal_cortex.workspace
    if workspace.layers[-1] is growth.block:
        del workspace.layers[-1]
    target = getattr(trainer, "target", None)
    if growth.replica is not None and target is not None:
        layers = target["prefrontal_cortex"].workspace.layers
        if layers[-1] is growth.replica:
            del layers[-1]
    detach_parameters(trainer, growth.params)
    trainer.cfg.transformer_layers = len(workspace.layers)


# -------------------------------------------------------------------- tuning
def _set_lr(trainer, base: List[float], scale: float) -> None:
    scheduler = trainer.scheduler
    scheduler.base_lrs = [b * scale for b in base]
    factors = [fn(scheduler.last_epoch) for fn in getattr(scheduler, "lr_lambdas", [])] or [1.0]
    for i, (group, b) in enumerate(zip(trainer.optimizer.param_groups, scheduler.base_lrs)):
        group["lr"] = b * factors[min(i, len(factors) - 1)]


def tune(trainer, plan_name: str, journal, corpus, episodic=None, self_model=None,
         run: Optional[Callable] = None, **options) -> Dict[str, object]:
    """One round of the plan: grow if it says so, train with sleep's guard, keep or undo."""
    from .sleep import sleep

    run = run or sleep
    plan = PLANS[plan_name]
    base = list(trainer.scheduler.base_lrs)
    growth = grow(trainer) if plan.grow else None
    layers = len(trainer.model.prefrontal_cortex.workspace.layers)
    try:
        _set_lr(trainer, base, plan.lr_scale)
        options.setdefault("max_steps", plan.steps)
        options.setdefault("journal_share", plan.journal_share)
        report = run(trainer, journal, corpus, episodic, self_model, **options)
    except BaseException:
        if growth is not None:
            ungrow(trainer, growth)
        raise
    finally:
        _set_lr(trainer, base, 1.0)
    if growth is not None and not report.get("kept"):
        ungrow(trainer, growth)
    report["plan"] = plan_name
    report["grew"] = bool(growth is not None and report.get("kept"))
    report["workspace_layers"] = len(trainer.model.prefrontal_cortex.workspace.layers)
    report["workspace_layers_tried"] = layers
    return report


def describe_round(report: Dict[str, object], why: str = "") -> str:
    plan = report.get("plan", "?")
    head = f"Tuned with '{plan}'" + (f" ({why})" if why else "")
    if not report.get("slept"):
        return f"{head}: did not run — {report.get('reason', 'nothing to train on')}"
    kept = "kept" if report.get("kept") else "undone"
    grew = ""
    if plan == "grow":
        grew = (f"; workspace now {report['workspace_layers']} layers" if report.get("grew")
                else "; the new layer was taken out again")
    return (f"{head}: {report.get('steps', 0)} steps, learned {report.get('learned', 0.0):+.4f} nats, "
            f"forgetting {report.get('forgetting', 0.0):+.2%} — {kept}{grew}")
