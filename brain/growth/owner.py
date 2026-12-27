"""Growth the owner asks for: ``./hbp grow``, after adding hardware.

The night grows the core on its own only when practice stops paying, and one step at a
time. When the owner gives the brain more to live on — more memory, a second machine —
they can ask for the largest brain the resources now allow:

* **Planned from what is there now.** The budget is measured again on the core's device
  (``budget.py``); the plan spends most of the room to grow (``SPEND``: the rest is
  left for the estimates' error) on a deeper and wider workspace, alternately, and on a
  larger memory when its stores are filling. ``./hbp grow --plan`` shows it and changes
  nothing.
* **Reached over the next nights, in steps.** Asking writes the plan beside the
  checkpoint (``<checkpoint>.growth.json``). Each night, before it tunes, the night takes
  the next step (``tonight``): one layer, a quarter more width, or half again the
  memory — each function-preserving and checked against the budget measured that night
  (a step that no longer fits waits, and says so). The round that follows trains what it
  added on its rows read as moments (the night's text never reaches the workspace) under
  sleep's guard; the guard may undo the round's weights, never the growth, and no lesion
  judges it: the owner asked for it, and a grown part at birth computes nothing new. The
  life's days train it further.
* **Across the machines the owner added.** Where core shards are enrolled
  (``./hbp add NAME --roles core``), the budget is the machines' (``budget.CoreBudget``):
  every shard that answers counts its own memory, one that does not is shown and not
  counted, and the plan says how the target would be cut across them. Each night's step is
  checked against the machines that came that night.
* **Sharper sight, when asked** (``--sight``): borrowed vision's scene grid twice as fine
  (8x8 to 16x16 tokens a frame, ``ops.sharpen``), offered only when the budget measured
  now has room for what it costs every step (``ops.sight_cost``: four times the tokens
  through the slots and the decoder, and vision's features in flight); its step comes
  first, and a night takes it only if the budget it measures then allows it too.
* **Never shrinks.** A plan's target is never below the brain's current size in any
  dimension, and nothing here takes anything away.
* **Keeps its identity.** The brain is the same brain, grown: the checks of
  ``brain/eval/growth.py`` hold at every step (tests/test_growth_owner.py).
* **Recorded as growth.** Each step is a ``growth`` episode in its autobiography ("I
  grew, as my owner asked: ...") and, where a life keeps one, a ``night`` row with phase
  ``growth`` in the research record.
* **Still itself, measured** (``brain/eval/continuity_of_self.py``): where the night gives the
  battery (``continuity``), each step is taken between two of its runs — recall of its own
  episodes, the people it knows, its name and how it describes itself, its choices, its
  self-model's account of its state, its life story — and judged against what an ordinary
  night changes (measured on its own nights, never guessed). A step past that is undone at
  once, the plan keeps why (``undone``; ``status`` says it), and the battery's row goes to
  the record. Until three ordinary nights are measured there is nothing to judge against,
  and the step waits.

Only the owner's commands write a plan (``python -m brain.growth grow``, ``./hbp grow``);
nothing the being can run imports this module (tests/test_growth_owner.py).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from . import ops
from .budget import Budget, GB

#: Share of the room to grow a plan spends; the rest stays for the estimates' error.
SPEND = 0.85
#: Share of the room memory may take in a plan, when the stores are filling.
MEMORY_SHARE = 0.15
#: The deepest workspace a plan reaches (the tuner's ``max_layers``).
MAX_LAYERS = 48


def memory_filling(checkpoint: Path) -> bool:
    """Whether the episodic store beside ``checkpoint`` is at least half full (growth plans
    memory only for a store that is filling), read without loading it
    (``EpisodicStore.counts``); True where it is not known (planned as filling)."""
    from ..memory.episodic import EpisodicStore

    checkpoint = Path(checkpoint)
    counted = EpisodicStore.counts(checkpoint.with_name(checkpoint.name + ".episodes"))
    if counted is None:
        return True
    count, capacity = counted
    return count >= 0.5 * max(capacity, 1)


def plan_path(checkpoint: Path) -> Path:
    """Where the owner's growth plan for ``checkpoint`` is kept:
    ``<checkpoint>.growth.json`` beside it."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.name + ".growth.json")


@dataclass
class Shape:
    """The brain's size in the dimensions a plan grows: workspace layers, their
    feed-forward width, the episodic stores' capacity, trainable parameters, and the
    scene grid."""

    layers: int
    hidden: int                 # the workspace feed-forward's units
    capacity: int               # episodes
    parameters: int = 0         # trainable
    grid: int = 0               # borrowed vision's scene grid, tokens a side (0: no such sight)
    width: int = 0              # the residual width, model_dim (0: not planned)
    self_layers: int = 0        # the self cortex's depth (0: not planned)
    memory_width: int = 0       # the memory's width, memory_dim (0: not planned)
    value_heads: int = 0        # the DeltaNet layers' value heads (0: not planned, or none)

    def at_least(self, other: "Shape") -> "Shape":
        """The larger of the two in every dimension: a plan's target never
        shrinks anything."""
        return Shape(max(self.layers, other.layers), max(self.hidden, other.hidden),
                     max(self.capacity, other.capacity), max(self.parameters, other.parameters),
                     max(self.grid, other.grid), max(self.width, other.width),
                     max(self.self_layers, other.self_layers), max(self.memory_width, other.memory_width),
                     max(self.value_heads, other.value_heads))

    def describe(self) -> str:
        """The shape in words for the owner."""
        return (f"{self.layers} workspace layers x {self.hidden} feed-forward units, memory "
                f"{self.capacity:,} episodes"
                + (f", scene grid {self.grid}x{self.grid}" if self.grid else "")
                + (f", width {self.width}" if self.width else "")
                + (f", a self cortex of {self.self_layers} layers" if self.self_layers else "")
                + (f", {self.parameters / 1e9:.2f}B trainable" if self.parameters else "")
                + (f", a memory {self.memory_width} wide" if self.memory_width else "")
                + (f", {self.value_heads} DeltaNet value heads" if self.value_heads else ""))


def _grid(cfg) -> int:
    from ..hardware import scene_grid

    return scene_grid(cfg)


def shape_of(cfg, budget: Budget) -> Shape:
    """The brain's shape now, from its config and the budget measured on it."""
    # The width measured on the brain itself where the budget has it: a donor's workspace is
    # as wide as its donor made it, not the block's default.
    hidden = int(getattr(budget, "hidden", 0) or 0) or int(getattr(cfg, "workspace_ffn_hidden", 0) or 0) \
        or ops.default_hidden(cfg.model_dim)
    return Shape(int(cfg.transformer_layers), hidden, int(cfg.episodic_capacity), budget.trainable,
                 _grid(cfg), int(cfg.model_dim), _self_layers(cfg), int(cfg.memory_dim), _value_heads(cfg))


def _self_layers(cfg) -> int:
    layers = int(getattr(cfg, "self_cortex_layers", -1))
    return int(cfg.transformer_layers) if layers < 0 else layers


def preset_shape(name: str, cfg) -> Shape:
    """A preset's shape for a living brain to grow toward (``./hbp grow --to PRESET``): its width,
    workspace depth, the self cortex's depth and its memory; the feed-forward as the brain's own
    (``widen`` steps grow it only where the budget is planned for it)."""
    from ..config import PRESETS, Config, apply_preset

    if name not in PRESETS:
        raise ops.Refused(f"no preset {name!r}")
    want = apply_preset(Config(), name)
    return Shape(int(want.transformer_layers), 0, int(want.episodic_capacity), 0, 0,
                 int(want.model_dim), _self_layers(want), int(want.memory_dim), _value_heads(want, sized=True))


def _value_heads(cfg, sized: bool = False) -> int:
    """The DeltaNet layers' value heads of ``cfg``'s donor (``sized``: a preset's, counted from its
    donor's recorded shape where it is not here), 0 without a donor's hybrid layers."""
    from . import dimensions

    if sized and not (getattr(cfg, "donor_shape", "") or "").strip():
        from ..hardware import sized as counted

        try:
            with counted(cfg) as (cfg, _):
                return dimensions.value_heads(cfg)[1]
        except (dimensions.Refused, Exception):  # noqa: BLE001 — a preset without a donor
            return 0
    try:
        return dimensions.value_heads(cfg)[1]
    except dimensions.Refused:
        return 0


def sight_offer(cfg, budget) -> Dict[str, object]:
    """Whether its sight may grow finer now, and what that costs: ``{"able", "why",
    "grid", "to", "gb"}`` — offered only when the budget measured now has the room."""
    from .budget import NIGHT_BATCH

    grid = _grid(cfg)
    why = ops.can_sharpen(cfg)
    need = 0.0
    if not why:
        cost = ops.sight_cost(cfg, NIGHT_BATCH * int(cfg.sequence_length))
        extra = cost["activation"] + cost["resident"]
        need = budget.cost(int(cost["parameters"]), 0.0, extra)
        able, said = budget.allows(int(cost["parameters"]), 0.0, extra)
        why = None if able else f"it does not fit: {said}"
    return {"able": why is None, "why": why or "", "grid": grid, "to": 2 * grid if grid else 0,
            "gb": need / GB}


def layer_parameters(budget: Budget, cfg, hidden: int, now_hidden: int) -> int:
    """One workspace layer's parameters at feed-forward width ``hidden``."""
    return int(budget.per_layer + 3 * cfg.model_dim * (hidden - now_hidden))


def largest_across(cfg, budget, memory_filling: bool = True, max_layers: int = MAX_LAYERS,
                   spend: float = SPEND) -> Shape:
    """``largest`` across the Spark and its core shards (``budget.CoreBudget``): memory
    first when the stores are filling (it stays on the Spark), then depth and width
    alternately while the machines can still cut it so every stage holds its own, the
    living brain's weights still fit the Spark's day, and the owner's limit holds; each
    machine's room counted at ``spend``."""
    now = shape_of(cfg, budget)
    target = Shape(now.layers, now.hidden, now.capacity, now.parameters)
    resident = 0.0
    if memory_filling and budget.episode_bytes > 0:
        counts = budget.counts(now.layers, now.hidden)
        spare = max(counts[0] - budget.bounds()[1], 0) * budget.spark_layer_cost(now.hidden)
        best = target.capacity
        while True:
            more = ops.memory_step(best)
            cost = (more - now.capacity) * budget.episode_bytes
            if cost > spare * spend * MEMORY_SHARE or not budget.fits(now.layers, now.hidden, spend, cost)[0]:
                break
            best = more
        resident = (best - now.capacity) * budget.episode_bytes
        target.capacity = best
    ceiling = int(ops.MAX_WIDTH_RATIO * ops.default_hidden(cfg.model_dim))
    deeper, stuck = True, 0
    while stuck < 2:
        if deeper and target.layers < max_layers and budget.fits(target.layers + 1, target.hidden, spend, resident)[0]:
            target.layers += 1
            stuck = 0
        elif not deeper and target.hidden + ops.widen_step(target.hidden) <= ceiling and \
                budget.fits(target.layers, target.hidden + ops.widen_step(target.hidden), spend, resident)[0]:
            target.hidden += ops.widen_step(target.hidden)
            stuck = 0
        else:
            stuck += 1
        deeper = not deeper
    target.parameters = budget.parameters_at(target.layers, target.hidden)
    return target.at_least(now)


def largest(cfg, budget: Budget, memory_filling: bool = True, max_layers: int = MAX_LAYERS,
            spend: float = SPEND) -> Shape:
    """The largest shape the budget allows from ``cfg``'s brain: depth and width added
    alternately while they fit, memory first when its stores are filling."""
    if hasattr(budget, "fits"):
        return largest_across(cfg, budget, memory_filling, max_layers, spend)
    now = shape_of(cfg, budget)
    target = Shape(now.layers, now.hidden, now.capacity, now.parameters)
    room = budget.room * spend
    if memory_filling and budget.episode_bytes > 0:
        best = target.capacity
        while True:
            more = ops.memory_step(best)
            cost = (more - now.capacity) * budget.episode_bytes
            if cost > room * MEMORY_SHARE:
                break
            best = more
        room -= (best - now.capacity) * budget.episode_bytes
        target.capacity = best
    ceiling = int(ops.MAX_WIDTH_RATIO * ops.default_hidden(cfg.model_dim))
    deeper = True
    stuck = 0
    while stuck < 2:
        if deeper and target.layers < max_layers:
            count = layer_parameters(budget, cfg, target.hidden, now.hidden)
            cost = budget.cost(count, budget.layer_activation)
            if cost <= room:
                room -= cost
                target.layers += 1
                target.parameters += count
                stuck = 0
            else:
                stuck += 1
        elif not deeper:
            units = ops.widen_step(target.hidden)
            count = 3 * cfg.model_dim * units * target.layers
            cost = budget.cost(count, budget.unit_activation * units)
            if target.hidden + units <= ceiling and cost <= room:
                room -= cost
                target.hidden += units
                target.parameters += count
                stuck = 0
            else:
                stuck += 1
        else:
            stuck += 1
        deeper = not deeper
    return target.at_least(now)


def steps_between(now: Shape, target: Shape) -> List[str]:
    """The nightly steps from ``now`` to ``target``, in order: sharper sight (when asked),
    memory, then deeper and wider alternately."""
    out: List[str] = []
    if target.width and target.width > now.width:
        out.append("width")             # first: what grows after it grows at the new width
    if target.memory_width and target.memory_width > now.memory_width:
        out.append("memory_width")      # the memory's width (dimensions.py)
    if now.value_heads and target.value_heads > now.value_heads:
        out.append("value_heads")       # the DeltaNet layers' value heads (dimensions.py)
    if now.grid and target.grid > now.grid:
        out.append("sharpen")
    capacity = now.capacity
    while capacity < target.capacity:
        capacity = min(ops.memory_step(capacity), target.capacity)
        out.append("memory")
    layers, hidden = now.layers, now.hidden
    deeper = True
    while layers < target.layers or hidden < target.hidden:
        if deeper and layers < target.layers:
            layers += 1
            out.append("deepen")
        elif hidden < target.hidden:
            hidden = min(hidden + ops.widen_step(hidden), target.hidden)
            out.append("widen")
        deeper = not deeper
    out += ["deepen_self"] * max(0, int(target.self_layers or 0) - int(now.self_layers or 0))
    return out


@dataclass
class OwnerPlan:
    """What the owner asked for, and how far the nights have taken it."""

    asked_at: float
    start: Dict[str, int]
    target: Dict[str, int]
    per_night: int = 1
    budget: Dict[str, object] = field(default_factory=dict)
    done: List[Dict[str, object]] = field(default_factory=list)
    waited: List[Dict[str, object]] = field(default_factory=list)
    status: str = "growing"
    #: Steps the continuity battery undid (``brain/eval/continuity_of_self.py``): what, why, when.
    undone: List[Dict[str, object]] = field(default_factory=list)

    def save(self, path: Path) -> Path:
        """Write the plan to ``path`` atomically (a temporary file renamed over it);
        returns the path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")
        os.replace(temporary, path)
        return path

    @classmethod
    def load(cls, path: Path) -> Optional["OwnerPlan"]:
        """The plan saved at ``path``, or None when there is none or it does not read
        (fields this version does not know are ignored)."""
        path = Path(path)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        except (OSError, ValueError, TypeError):
            return None


def describe_plan(cfg, budget: Budget, target: Shape, per_night: int = 1,
                  sight: Optional[Dict[str, object]] = None) -> List[str]:
    """What ``./hbp grow --plan`` shows: the budget measured now, the brain's shape and
    the target's, the cut across the machines when there are shards, sharper sight when
    it was asked about (``sight``: its grid, the grid it would go to, its cost, and
    whether it is offered), and the steps and nights to get there (``per_night`` steps
    a night)."""
    now = shape_of(cfg, budget)
    steps = steps_between(now, target)
    nights = -(-len(steps) // max(per_night, 1)) if steps else 0
    across = hasattr(budget, "fits")
    lines = [("Room across this Spark and its core shards (measured now):" if across else
              "Room on this machine (measured now):"), *[f"  {line}" for line in budget.lines()],
             f"Now:    {now.describe()}",
             f"Target: {target.describe()}"]
    if across:
        lines.append(f"Cut at the target: {budget.describe_cut(target.layers, target.hidden)}")
        offline = [s.name for s in budget.shards if not s.online]
        if offline:
            lines.append(f"Not counted (not reachable now): {', '.join(offline)} — when they answer, "
                         f"ask again for the larger brain they allow")
    if sight is not None and sight.get("grid"):
        if sight["able"]:
            lines.append(f"Sharper sight: its scene grid {sight['grid']}x{sight['grid']} -> {sight['to']}x"
                         f"{sight['to']} (~{sight['gb']:.1f} GB more each step: four times the tokens "
                         f"through the slots and the decoder, and vision's features in flight)"
                         + ("; asked for: its step comes first" if target.grid > now.grid else
                            "; ask with --sight"))
        else:
            lines.append(f"Sharper sight: not offered now ({sight['why']})")
    if not steps:
        lines.append("Nothing to grow: it is already the largest " + ("these machines allow" if across else
                     "this machine allows") + " (add memory or a machine, then ask again).")
        return lines
    added = target.parameters - now.parameters
    lines.append(f"Growth: +{added / 1e6:.0f}M parameters, ~{budget.cost(added) / GB:.1f} GB of "
                 f"training state, in {len(steps)} steps over {nights} night{'s' if nights != 1 else ''} "
                 f"({', '.join(f'{steps.count(k)} {k}' for k in ops.KINDS if k in steps)})")
    lines.append("Each step keeps what it computes and who it is; the round after it trains the new "
                 "capacity; it never shrinks; each step is in its autobiography and the record.")
    return lines


def ask(checkpoint: Path, cfg, budget: Budget, per_night: int = 1,
        memory_filling: bool = True, sight: bool = False, toward: Optional[Shape] = None) -> OwnerPlan:
    """The owner asks: the largest shape now, written beside the checkpoint; with
    ``sight``, a scene grid twice as fine too, when the budget allows it now. ``toward``: a shape
    asked for besides (``--width``, ``--to PRESET``): the plan reaches it in every dimension it
    names, each step checked against the budget measured that night."""
    now = shape_of(cfg, budget)
    target = largest(cfg, budget, memory_filling=memory_filling).at_least(now)
    if toward is not None:
        target = target.at_least(toward)
    if sight:
        offer = sight_offer(cfg, budget)
        if not offer["able"]:
            raise ops.Refused(f"sharper sight is not offered now: {offer['why']}")
        target.grid = int(offer["to"])
    plan = OwnerPlan(asked_at=time.time(), start=asdict(now), target=asdict(target),
                     per_night=max(int(per_night), 1),
                     budget={"device": budget.device, "room_gb": round(budget.room / GB, 3),
                             "for_state_gb": round(budget.for_state / GB, 3),
                             "optimizer": budget.optimizer},
                     status="growing" if steps_between(now, target) else "reached")
    plan.save(plan_path(checkpoint))
    return plan


def _current(trainer) -> Shape:
    """The brain's shape now, units on trial included (they are folded in by morning)."""
    stack = ops.workspace(trainer.model)
    ffn = ops._swiglu(stack.layers[-1])
    hidden = 0
    if ffn is not None:
        trial = ffn._modules.get("extra")
        hidden = ffn.down_proj.in_features + (trial.down_proj.in_features if trial is not None else 0)
    try:
        self_layers = len(ops.stack_of(trainer.model, "self").layers)
    except ops.Refused:
        self_layers = 0
    return Shape(ops.layer_count(trainer.model), hidden, int(trainer.cfg.episodic_capacity),
                 sum(p.numel() for p in trainer._trainable), _grid(trainer.cfg), int(trainer.cfg.model_dim),
                 self_layers, int(trainer.cfg.memory_dim), _value_heads(trainer.cfg))


def _take(trainer, kind: str, now: "Shape", target: "Shape", plan: "OwnerPlan", budget, stores,
          fold: bool) -> ops.Growth:
    """One step of the plan, as the operations take it (``Refused`` when it does not fit)."""
    if kind == "widen":
        units = min(ops.widen_step(now.hidden), target.hidden - now.hidden)
        return ops.widen(trainer, units=units, budget=budget, seed=len(plan.done), fold=fold)
    if kind == "memory":
        return ops.grow_memory(trainer, stores, capacity=min(ops.memory_step(now.capacity),
                                                             target.capacity), budget=budget)
    if kind == "sharpen":
        return ops.sharpen(trainer, budget)
    if kind == "width":
        from . import width

        return width.widen(trainer, int(target.width), budget=budget, stores=stores, seed=len(plan.done))
    if kind == "deepen_self":
        return ops.deepen(trainer, budget, part="self")
    if kind in ("memory_width", "value_heads"):
        from . import dimensions

        if kind == "memory_width":
            return dimensions.widen_memory(trainer, int(target.memory_width), budget=budget, seed=len(plan.done))
        return dimensions.more_value_heads(trainer, int(target.value_heads), budget=budget, seed=len(plan.done))
    return ops.deepen(trainer, budget)


def tonight(trainer, checkpoint: Path, budget: Optional[Budget] = None, stores: Sequence = (),
            record: Optional[Callable[[Dict[str, object]], None]] = None,
            log: Callable[[str], None] = print, fold: bool = True,
            continuity: Optional[Callable[[], object]] = None,
            measured: Optional[Callable[[Dict[str, object]], None]] = None) -> List[ops.Growth]:
    """Tonight's steps of the owner's plan, if one is waiting. Returns what grew.
    ``fold=False``: new units stay beside the feed-forward until ``settle()`` (the night
    trains them alone on its moments first, ``tuning.tune(trained=...)``).

    ``continuity``: the being as it is now (``continuity_of_self.Being``), for the battery
    to run before and after each step (the module docstring); ``measured`` gets the battery's
    row for the research record. Without it the steps are taken as before (a caller that
    measures nothing)."""
    path = plan_path(checkpoint)
    plan = OwnerPlan.load(path)
    if plan is None or plan.status != "growing":
        return []
    target = Shape(**plan.target)
    grown: List[ops.Growth] = []
    nights = None
    if continuity is not None:
        from ..eval.continuity_of_self import NightLog

        nights = NightLog.beside(checkpoint)
    for _ in range(max(int(plan.per_night), 1)):
        now = _current(trainer)
        steps = steps_between(Shape(now.layers, now.hidden, now.capacity, grid=now.grid, width=now.width,
                                    self_layers=now.self_layers, memory_width=now.memory_width,
                                    value_heads=now.value_heads), target)
        if not steps:
            plan.status = "reached"
            break
        kind = steps[0]
        waiting = nights.waiting() if nights is not None else ""
        if waiting:
            plan.waited.append({"at": time.time(), "kind": kind, "why": waiting})
            plan.waited = plan.waited[-20:]
            log(f"[growth] the owner's next step ({kind}) waits: {waiting}")
            break
        try:
            if nights is None:
                growth = _take(trainer, kind, now, target, plan, budget, stores, fold)
            else:
                from ..eval.continuity_of_self import guarded

                watched = guarded(lambda kind=kind, now=now: _take(trainer, kind, now, target, plan,
                                                                   budget, stores, fold),
                                  continuity, nights, kind="growth", what=f"{kind}, as the owner asked",
                                  record=measured, say=log)
                growth = watched.result
                if watched.undone:
                    plan.undone.append({"at": time.time(), "kind": kind, "detail": growth.detail,
                                        "why": watched.verdict.words()})
                    plan.undone = plan.undone[-20:]
                    log(f"[growth] the owner's step ({growth.detail}) was undone: it did not stay "
                        f"itself ({watched.verdict.words()})")
                    break
        except ops.Refused as refused:
            plan.waited.append({"at": time.time(), "kind": kind, "why": str(refused)})
            plan.waited = plan.waited[-20:]
            log(f"[growth] the owner's next step ({kind}) waits: {refused}")
            break
        growth.after["by"] = "the owner"
        grown.append(growth)
        row = dict(growth.row(), by="the owner", step=len(plan.done) + 1,
                   target=dict(plan.target))
        plan.done.append(row)
        text = f"I grew, as my owner asked: {growth.detail}."
        self_model = getattr(trainer, "self_model", None)
        if self_model is not None and hasattr(self_model, "remember_self"):
            self_model.remember_self(kind="growth", text=text, salience=0.7)
        if record is not None:
            try:
                record(row)
            except Exception as error:  # noqa: BLE001 — the record's failure never undoes growth
                log(f"[growth] not recorded: {type(error).__name__}: {error}")
        log(f"[growth] {text}")
    if not steps_between(_current(trainer), target):
        plan.status = "reached"
    plan.save(path)
    return grown


def status(checkpoint: Path) -> str:
    """One line on the growth the owner asked for: its status, target and steps taken, and
    why the last night waited, if it did."""
    plan = OwnerPlan.load(plan_path(checkpoint))
    if plan is None:
        return "no growth asked for"
    target = Shape(**plan.target)
    text = (f"{plan.status}: toward {target.describe()}; {len(plan.done)} step"
            f"{'s' if len(plan.done) != 1 else ''} taken")
    if plan.waited and plan.status == "growing":
        text += f"; last waited: {plan.waited[-1]['why']}"
    if plan.undone:
        last = plan.undone[-1]
        text += (f"; {len(plan.undone)} step{'s' if len(plan.undone) != 1 else ''} undone to keep it "
                 f"itself, the last ({last.get('detail', last.get('kind'))}): {last.get('why')}")
    return text
