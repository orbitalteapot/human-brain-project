"""A night that trains part of the workspace: its frozen layers, and their moments kept safe.

``partial.py`` decides how tonight trains; when only some workspace layers can train
(``PARTIAL``), this module makes it so on the night's trainer, and keeps the promise that
comes with it: **a layer's optimizer state is never reset by having been frozen.**

* ``plan_tonight``: the plan from the budget counted from the checkpoint's config (the
  optimizer the trainer will build, the life's copy resident), before any trainer exists —
  a night that rests never builds one — and where the rotation stands beside the checkpoint.
* ``freeze`` (on the night's trainer as soon as it is built, before it loads its
  checkpoint): the frozen layers' parameters stop requiring gradients and leave the
  optimizer (``optim.detach_parameters``) — no gradients and no optimizer moments for them
  on the device. Their weights stay, for every forward pass (gradients still flow *through*
  them to the layers below), and their slow copy keeps following them as it does every
  night (towards weights that do not move).
* ``Frozen.take`` (``LifespanTrainer.load``, which reads the checkpoint mapped from disk
  while layers are frozen): the frozen layers' moments are taken out of the checkpoint by
  parameter name, never copied to the device: they stay in the file's pages, on disk, and the
  rest of the optimizer's state loads as a whole night's would.
* ``Frozen.merged`` (``LifespanTrainer.save``): the morning's checkpoint has them back, by
  name, each in the place a whole night's trainer gives it, beside the moments of the
  layers that trained — so the next night that trains those layers loads them as it loads
  any, their step counts where they stopped.
* ``Frozen.saved`` (after that save): the rotation moves on past tonight's layers
  (``partial.Rotation``).

Growth waits on such a night: ``ops.check`` refuses every kind while a trainer has frozen
layers, and ``budget.measure`` counts them, so the budget it reports is the whole brain's —
which does not fit — and its room to grow is none.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from .partial import ACROSS, PARTIAL, REST, WHOLE, NightPlan, Rotation, plan_night, trained


def frozen_of(trainer) -> Optional["Frozen"]:
    """The trainer's frozen layers (``freeze``), or None when it trains the whole brain."""
    return getattr(trainer, "frozen", None)


class Frozen:
    """Tonight's frozen workspace layers on one trainer: which parameters (by name, with the
    optimizer group each belongs to), how many, the optimizer's groups by name as they were
    before freezing (where every parameter goes back), and the frozen layers' moments, taken
    from the checkpoint (``take``) or off the device (``freeze`` after a load)."""

    def __init__(self, plan: NightPlan, names: Dict[str, int], order: List[List[str]], parameters: int,
                 rotation: Optional[Rotation] = None):
        self.plan = plan
        #: Each frozen parameter's name, and the optimizer group it belongs to.
        self.names = dict(names)
        #: The trainer's optimizer groups by parameter name before any was frozen.
        self.order = [list(group) for group in order]
        #: How many parameters are frozen.
        self.parameters = int(parameters)
        #: The frozen parameters' optimizer entries, by name: never on the device.
        self.moments: Dict[str, dict] = {}
        self.rotation = rotation

    def take(self, checkpoint: dict) -> int:
        """Take the frozen layers' optimizer entries out of ``checkpoint`` (as the trainer's
        ``load`` has it, mapped from disk) by parameter name; the trainer then loads the rest
        by name as one machine's. An older checkpoint without its optimizer's names is read as
        a whole trainer of this shape lays its groups out, when it has as many parameters.
        Returns how many entries were found."""
        optimizer = checkpoint.get("optimizer") or {}
        state = optimizer.get("state") or {}
        saved = checkpoint.get("optimizer_names")
        if not saved and state:
            count = sum(len(group.get("params") or []) for group in optimizer.get("param_groups") or [])
            if count == sum(len(group) for group in self.order):
                saved = checkpoint["optimizer_names"] = [list(group) for group in self.order]
        if not saved:
            return 0
        flat = [name for group in saved for name in group]
        for index, entry in state.items():
            index = int(index)
            if index < len(flat) and flat[index] in self.names:
                self.moments[flat[index]] = entry
        return len(self.moments)

    def merged(self, state: dict, names: List[List[str]]) -> Tuple[dict, List[List[str]]]:
        """The optimizer's ``state`` (laid out as ``names``, the trainer's groups now) with
        the frozen layers' entries back in: every parameter in the place it had before
        freezing (parameters added tonight, a pathway formed, after them in their group), as
        a whole night's trainer lays them out. Returns the state and its groups by name."""
        from ..regionparallel.assemble import merge_optimizer_states

        current = [list(group) for group in names]
        whole: List[List[str]] = []
        for index, group in enumerate(current):
            here = set(group)
            before = self.order[index] if index < len(self.order) else []
            kept = [n for n in before if n in here or self.names.get(n) == index]
            seen = set(kept)
            whole.append(kept + [n for n in group if n not in seen])
        merged = merge_optimizer_states([(current, state)], whole)
        flat = [name for group in whole for name in group]
        for index, name in enumerate(flat):
            if name in self.moments:
                merged["state"][index] = self.moments[name]
        return merged, whole

    def saved(self) -> None:
        """Tonight's training was saved: the rotation moves on past tonight's layers."""
        if self.rotation is not None:
            self.rotation.saved(self.plan)

    def describe(self) -> str:
        """The frozen layers in words, for the log."""
        language = (f" and {len(self.plan.language_frozen)} language layers" if self.plan.language_total else "")
        return (f"{self.plan.trains_words()}; {len(self.plan.frozen)} frozen{language} "
                f"({self.parameters / 1e6:.1f}M parameters, their optimizer moments "
                f"{len(self.moments)} entries kept off the device)")


def freeze(trainer, plan: Optional[NightPlan], checkpoint=None, log: Callable[[str], None] = print
           ) -> Optional[Frozen]:
    """Freeze tonight's other workspace layers on ``trainer``, the self cortex's layers paired
    with them (``partial.paired``), and, where the language's layers take turns too
    (``plan.language_total``), tonight's other language layers (``budget.language_layers``), and
    where only the smallest useful part trains (``plan.core_frozen``), every other parameter of the
    brain (``plan`` is ``PARTIAL``; any other plan changes nothing and returns None): their
    parameters stop requiring gradients
    and leave the optimizer, so the optimizer never makes moments for them on the device.
    Called on a trainer just built, before it loads its checkpoint (``take`` then keeps their
    moments on disk); on one that already holds their moments, they are moved off the device
    to the CPU. ``checkpoint``: whose rotation moves on when tonight's training is saved."""
    from ..optim import detach_parameters
    from .budget import language_layers, self_cortex_layers, workspace_of
    from .partial import paired

    if plan is None or plan.mode != PARTIAL:
        return None
    if frozen_of(trainer) is not None:
        raise RuntimeError("this trainer's layers are frozen already")
    stack = workspace_of(trainer.model)
    count = len(stack.layers) if stack is not None else 0
    if count != plan.total:
        raise ValueError(f"tonight's plan is for {plan.total} workspace layers and this brain has {count}")
    names = {id(p): n for n, p in trainer.model.named_parameters()}
    order = [list(group) for group in trainer._group_names]
    group_of = {name: index for index, group in enumerate(order) for name in group}
    params = [p for index in plan.frozen for p in stack.layers[index].parameters() if p.requires_grad]
    # The self cortex's layers rest with the workspace layer each is paired with (``partial.paired``).
    selves = self_cortex_layers(trainer.model)
    params += [p for index in plan.frozen for j in paired(index, count, len(selves))
               for p in selves[j].parameters() if p.requires_grad]
    if plan.language_total:
        # The language's layers taking turns too: tonight's others rest, as the workspace's do.
        spoken = language_layers(trainer.model)
        if len(spoken) != plan.language_total:
            raise ValueError(f"tonight's plan is for {plan.language_total} language layers and this brain "
                             f"has {len(spoken)}")
        params += [p for index in plan.language_frozen for p in spoken[index].parameters() if p.requires_grad]
    if getattr(plan, "core_frozen", False):
        # Only the smallest useful part trains (``partial.plan_night``): every other parameter of the
        # brain rests too, tonight's workspace layers, their self-cortex layers and language layers apart.
        keep = {id(p) for index in plan.layers for p in stack.layers[index].parameters()}
        keep |= {id(p) for index in plan.layers for j in paired(index, count, len(selves))
                 for p in selves[j].parameters()}
        if plan.language_total:
            keep |= {id(p) for index in plan.language for p in spoken[index].parameters()}
        chosen = {id(p) for p in params}
        params += [p for p in trainer.model.parameters()
                   if p.requires_grad and id(p) not in keep and id(p) not in chosen]
    held = {}
    for param in params:
        entry = trainer.optimizer.state.get(param)
        if entry:                                  # frozen after a load: off the device
            held[names[id(param)]] = {k: (v.detach().to("cpu") if hasattr(v, "detach") else v)
                                      for k, v in entry.items()}
    detach_parameters(trainer, params)
    for param in params:
        param.requires_grad_(False)
        param.grad = None
    holder = Frozen(plan, {names[id(p)]: group_of.get(names[id(p)], 0 if p.ndim > 1 else 1) for p in params},
                    order, sum(p.numel() for p in params),
                    rotation=Rotation.beside(checkpoint, log=log) if checkpoint is not None else None)
    holder.moments.update(held)
    trainer.frozen = holder
    log(f"[night] {holder.describe()}")
    return holder


def fewer_rows(rows: int) -> List[int]:
    """The rows a step to plan a night at, as many as asked first, then halved down to one: a step's
    activations shrink with its rows, and a night trains at fewer rather than rest."""
    out = [max(int(rows), 1)]
    while out[-1] > 1:
        out.append(out[-1] // 2)
    return out


def plan_tonight(cfg, device, checkpoint=None, *, life_copy: bool = True, batch: int = 4,
                 cap_gb: Optional[float] = None, where: str = "", memory: Optional[dict] = None,
                 optimizer: Optional[str] = None) -> NightPlan:
    """Tonight's plan on this machine alone (``partial.plan_night``), from the budget of the
    brain ``cfg`` describes counted on the meta device (``budget.measure_config``: the
    optimizer the trainer will build here, ``life_copy`` the living brain's weights resident
    beside the night's, ``batch`` rows a step, ``cap_gb`` the owner's limit), and where the
    rotation stands beside ``checkpoint``. Where nothing fits at ``batch`` rows a step, at fewer
    (``fewer_rows``): the plan then says its ``rows``, which the night trains at. ``memory`` and
    ``optimizer``: another machine's, as ``budget.planned_memory`` describes it, instead of this
    one's. Nothing is loaded and no trainer is built."""
    import dataclasses

    from .budget import measure_config

    rotation = Rotation.beside(checkpoint) if checkpoint is not None else None

    def planned(memory) -> NightPlan:
        plan = None
        # The rest of the brain training at as many rows a step as fit; only where none does, the
        # smallest useful part (``plan_night``'s ``smallest``: a PC with little memory never rests
        # for ever), again at as many rows as fit.
        for smallest in (False, True):
            for rows in fewer_rows(batch):
                budget = measure_config(cfg, device, batch=rows, life_copy=life_copy, cap_gb=cap_gb, memory=memory,
                                        optimizer=optimizer)
                start = rotation.start(budget.layers) if rotation is not None else 0
                tried = plan_night(budget, start=start, where=where, smallest=smallest,
                                   language_start=rotation.language_next() if rotation is not None else 0)
                if tried.trains:
                    if rows < int(batch):
                        tried = dataclasses.replace(tried, rows=rows, reason=f"{tried.reason} (at {rows} "
                                                    f"row{'s' if rows != 1 else ''} a step: {batch} do not fit)")
                    return tried
                if not smallest:
                    plan = tried                     # why it rests, at the fewest rows
        return plan
    plan = planned(memory)
    advisor = advisor_share(memory)
    if plan.mode in (WHOLE, ACROSS) or advisor <= 0:
        return plan
    # Where the advisor's memory keeps the night from training what it could, it yields for the
    # night (brain/night_teacher.py): planned again without it, taken where that trains more.
    if memory is not None and memory.get("planned"):
        without = dict(memory, neighbours={k: v for k, v in (memory.get("neighbours") or {}).items()
                                           if "advisor" not in k})
        alternative = planned(without)
    else:
        from .budget import yielding

        with yielding(advisor):
            alternative = planned(None)
    if trained(alternative) > trained(plan):
        return dataclasses.replace(alternative, advisor_yields=True,
                                   reason=f"{alternative.reason}; the advisor yields its memory tonight "
                                          f"({advisor:.1f} GB), as with it resident the night would "
                                          f"{'rest' if plan.mode == REST else 'train less'}")
    return plan


def advisor_share(memory: Optional[dict] = None) -> float:
    """GB of this machine's RAM the advisor gives back by yielding for a night: a described machine's
    neighbours that are the advisor's, else what ``./hbp up`` said (``HBP_ADVISOR_NIGHT_GB``)."""
    import os

    from ..night_teacher import ADVISOR_NIGHT_ENV

    if memory is not None and memory.get("planned"):
        return sum(float(v) for k, v in (memory.get("neighbours") or {}).items() if "advisor" in k) / 1e9
    try:
        return max(float(os.environ.get(ADVISOR_NIGHT_ENV) or 0.0), 0.0)
    except ValueError:
        return 0.0
