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
start fresh; the slow-moving target copy grows with it. The night's text steps never
pass through the workspace, so the round reads its rows as *moments* too, as the
connect phase does (``brain/connectome_training.py``): after every text step, a step
on the same rows that moves only the new block. It stays only if the round is kept and
held-out moments are better with it than without it (a lesion); otherwise it is taken
out again. Growth is only considered once ordinary tuning has stopped helping —
capacity is what it asks for when practice no longer pays — and never past
``max_layers`` or a memory budget the owner sets.
"""

from __future__ import annotations

import contextlib
import copy
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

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
BYTES_PER_PARAMETER = 7.4      # weights + gradients + Adam moments + master copy, mixed precision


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
    memory_budget_bytes: Optional[float] = None
    seed: int = 0

    def __post_init__(self):
        for name in PLANS:
            self.records.setdefault(name, PlanRecord())
        self._random = random.Random(self.seed + len(self.history))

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
        if self.memory_budget_bytes is not None:
            per_layer = sum(p.numel() for p in model.prefrontal_cortex.workspace.layers[-1].parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            needed = (trainable + per_layer) * BYTES_PER_PARAMETER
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
        lines = ["How it tunes itself (mean outcome in nats: learned minus forgetting):"]
        for name, plan in PLANS.items():
            r = self.records[name]
            lines.append(f"  {name:8s} lr x{plan.lr_scale:<4g} new {plan.journal_share:.0%} "
                         f"{plan.steps:4d} steps{' +1 layer' if plan.grow else '':9s}  "
                         f"tried {r.tries:3d}, kept {r.kept:3d}, mean {r.mean:+.4f}")
        return "\n".join(lines)

    def state(self) -> Dict[str, object]:
        return {"records": {k: asdict(v) for k, v in self.records.items()},
                "history": list(self.history), "max_layers": self.max_layers,
                "memory_budget_bytes": self.memory_budget_bytes}

    def load_state(self, state: Dict[str, object]) -> None:
        for name, row in dict(state.get("records") or {}).items():
            if name in PLANS:
                self.records[name] = PlanRecord(**row)
        self.history = list(state.get("history") or [])
        self.max_layers = int(state.get("max_layers", self.max_layers))
        self.memory_budget_bytes = state.get("memory_budget_bytes", self.memory_budget_bytes)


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


@contextlib.contextmanager
def _without(trainer, growth: Growth) -> Iterator[None]:
    """The workspace with the grown block taken out, for a lesion."""
    layers = trainer.model.prefrontal_cortex.workspace.layers
    index = next(i for i, layer in enumerate(layers) if layer is growth.block)
    del layers[index]
    try:
        yield
    finally:
        layers.insert(index, growth.block)


def _held_out_moments(trainer, journal, corpus, options) -> List[torch.Tensor]:
    """Held-out windows of the ordinary corpus, as the round's guard draws them."""
    from .sleep import corpus_paths, held_out_windows

    paths = corpus_paths(Path(corpus), Path(journal))
    return held_out_windows(paths, trainer.cfg, int(options["sequence_length"]),
                            int(options.get("eval_windows", 32)), int(options.get("seed", 0)))


def tune(trainer, plan_name: str, journal, corpus, episodic=None, self_model=None,
         run: Optional[Callable] = None, **options) -> Dict[str, object]:
    """One round of the plan: grow if it says so, train with sleep's guard, keep or undo.

    A grown block is trained on the round's rows read as moments (the module
    docstring), and kept only if the round is and a lesion on held-out moments says it
    helps: ``lesion`` is the held-out moment loss without it minus with it."""
    from ..connectome_training import alongside, held_out_loss, moments_step, reading_gate
    from .sleep import sleep

    run = run or sleep
    plan = PLANS[plan_name]
    base = list(trainer.scheduler.base_lrs)
    growth = grow(trainer) if plan.grow else None
    layers = len(trainer.model.prefrontal_cortex.workspace.layers)
    seen: List[float] = []
    try:
        _set_lr(trainer, base, plan.lr_scale)
        options.setdefault("max_steps", plan.steps)
        options.setdefault("journal_share", plan.journal_share)
        if growth is None:
            report = run(trainer, journal, corpus, episodic, self_model, **options)
        else:
            # Moments need two rows at least for the world model's prediction of the next.
            options.setdefault("sequence_length",
                               max(2, min(int(trainer.cfg.sequence_length), 4)))
            gate = reading_gate(trainer)
            with alongside(trainer, lambda rows: moments_step(trainer, rows, gate,
                                                              growth.params)) as seen:
                report = run(trainer, journal, corpus, episodic, self_model, **options)
    except BaseException:
        if growth is not None:
            ungrow(trainer, growth)
        raise
    finally:
        _set_lr(trainer, base, 1.0)
    if growth is not None and report.get("kept"):
        held_out = _held_out_moments(trainer, journal, corpus, options)
        batch = int(options.get("batch_size", 4))
        with_it = held_out_loss(trainer, held_out, gate, batch)
        with _without(trainer, growth):
            without = held_out_loss(trainer, held_out, gate, batch)
        report["lesion"] = without - with_it
        report["moment_loss_trained"] = (seen[0], seen[-1]) if seen else None
        if not report["lesion"] > 0.0:
            ungrow(trainer, growth)
    elif growth is not None:
        ungrow(trainer, growth)
    report["plan"] = plan_name
    report["grew"] = bool(growth is not None
                          and growth.block in trainer.model.prefrontal_cortex.workspace.layers)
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
