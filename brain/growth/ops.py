"""The ways the core grows, each keeping what the brain computes at the moment it grows.

**Deeper** (``deepen``): a workspace layer appended as a copy of the last with its two
output projections at zero — attention's ``o_proj`` and the feed-forward's
``down_proj`` — so the block adds exactly zero to the residual stream and the brain
computes precisely what it did. Training moves those projections and the layer begins
to matter.

**Wider** (``widen``): new hidden units in every workspace layer's feed-forward
(SwiGLU), Net2Net-style. Net2Net's wider network copies existing units and splits their
outgoing weights between the copies; the copies then receive the same gradient as the
original for ever (under Adam even when the split is unequal: the update is the same
up to a constant ratio), so they never become different units. Here each new unit
takes the *incoming* weights of an existing unit (chosen at random) with a little noise,
and its *outgoing* weights start at zero: the network's outputs are unchanged at the
moment of growth (to float rounding: the sums are over more terms, of which the new ones
are exact zeros), the new units begin from features the brain already uses, and they
diverge from the first step, because their outgoing weights receive their own gradient.
The model's width (``model_dim``) is the whole brain's residual stream and is not
widened here; the workspace's feed-forward is the workspace's own width, and most of
its parameters.

**Remembering more** (``grow_memory``): the episodic stores' capacity raised. Every
episode stays and is found as before; memory is still taken as the store fills, but the
budget counts the whole capacity.

**Every kind refuses past the budget** (``budget.py``), measured inside the operation
on the trainer's own device — a budget a caller passes can only make it stricter — and
records itself on the trainer, so that the night (``brain/agency/night.py``) can check
the brain it ends with and undo what does not fit (``enforce``). Each returns a
``Growth`` that can be undone, leaving the brain as it was before (the night undoes a
growth whose round was not kept).

**The optimizer follows.** New parameters join the trainer's optimizer with no state
(as a fresh optimizer starts them). A widened tensor keeps its own parameter object and
every existing entry of its Adam moments; the new entries start with a first moment of
zero and the second moment of the unit they were copied from, so their first steps are
of the ordinary size (plain AdamW's moments; an 8-bit optimizer's quantized state is
not extended in place: that tensor's moments restart, and the growth says so). The slow
target (EMA copy) grows identically, so it computes what it did too.

**Across machines.** When the workspace's later layers train on core shards
(``brain/regionparallel/pipeline.py``), each kind grows where the layers are, as one
machine would grow them: a layer is appended on the last stage as a copy of the last
layer; new units are drawn on every stage from the same seeded generator in the same
order (a shard first draws, and drops, what the layers before its own drew), so the
weights are the one machine's; trying, lesioning, folding and undoing happen on every
stage together. The budget is the machines' (``budget.CoreBudget``): a layer must fit
on a stage, every new parameter costs the living copy on the Spark too. ``recut``
moves whole layers between stages afterwards, so the cut follows each machine's room.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from .budget import Budget, measure

#: The kinds, by the names the night's plans use.
KINDS = ("deepen", "widen", "memory")
#: The most a workspace layer's feed-forward may be widened to, as a multiple of the
#: block's default width (the deepening counterpart is the tuner's ``max_layers``).
MAX_WIDTH_RATIO = 4.0
#: Each widening adds this share of the current width (at least 64 units, a multiple of 64).
WIDEN_SHARE = 0.25
#: Each memory growth multiplies the stores' capacity by this.
MEMORY_FACTOR = 1.5
#: A store this full may ask for more.
MEMORY_FULL = 0.9


class Refused(RuntimeError):
    """The growth does not fit, or this brain cannot grow that way."""


@dataclass
class Growth:
    """One growth that happened: what, how much, and how to take it back."""

    kind: str
    detail: str
    parameters: int = 0                       # parameters added
    params: List[nn.Parameter] = field(default_factory=list)   # new parameter objects
    block: Optional[nn.Module] = None         # deepen: the new layer
    replica: Optional[nn.Module] = None       # deepen: its slow copy
    before: Dict[str, object] = field(default_factory=dict)
    after: Dict[str, object] = field(default_factory=dict)
    restarted: int = 0                        # tensors whose moments restarted
    undo: Callable[[], None] = field(default=lambda: None, repr=False)
    undone: bool = False
    at: float = field(default_factory=time.time)
    #: Without what grew, for a lesion (a context manager), and making it permanent
    #: (widen: the units it is trying folded into the feed-forward).
    lesion: Optional[Callable[[], object]] = field(default=None, repr=False)
    settle: Callable[[], None] = field(default=lambda: None, repr=False)

    def take_back(self) -> None:
        if not self.undone:
            self.undo()
            self.undone = True

    def without(self):
        return self.lesion() if self.lesion is not None else contextlib.nullcontext()

    def row(self) -> Dict[str, object]:
        return {"kind": self.kind, "detail": self.detail, "parameters": self.parameters,
                "before": dict(self.before), "after": dict(self.after),
                "moments_restarted": self.restarted, "at": self.at}


# ------------------------------------------------------------------ helpers
def workspace(model) -> nn.Module:
    stack = getattr(getattr(model, "prefrontal_cortex", None), "workspace", None)
    if stack is None or not hasattr(stack, "layers") or not len(stack.layers):
        raise Refused("its workspace is not a stack of layers it can grow")
    return stack


def pipeline_of(trainer):
    """The core pipeline the trainer's workspace runs through, when its later layers are on
    core shards (``brain/regionparallel/pipeline.py``); None on one machine."""
    pipe = getattr(trainer, "core_pipeline", None)
    return pipe if pipe is not None and getattr(pipe, "installed", False) else None


def layer_count(model) -> int:
    """The workspace's layers, wherever they are: the pipelined stack says how many it has
    in all (``total_layers``), a stack on one machine is counted."""
    stack = getattr(getattr(model, "prefrontal_cortex", None), "workspace", None)
    if stack is None or not hasattr(stack, "layers"):
        return 0
    return int(getattr(stack, "total_layers", None) or len(stack.layers))


def _target_workspace(trainer) -> Optional[nn.Module]:
    target = getattr(trainer, "target", None)
    if target is not None and "prefrontal_cortex" in target:
        return target["prefrontal_cortex"].workspace
    return None


def _swiglu(layer):
    from ..nn import SwiGLU

    ffn = getattr(layer, "ffn", None)
    return ffn if isinstance(ffn, SwiGLU) else None


def default_hidden(dim: int) -> int:
    return 256 * ((int(8 * dim / 3) + 255) // 256)


def _options(trainer) -> Dict[str, object]:
    """How the owner's code measures this trainer's budget (``trainer.growth_measure``:
    the life's copy resident, the batch, the owner's limit), set where it is built."""
    return dict(getattr(trainer, "growth_measure", None) or {})


def check(trainer, parameters: int, activation: float = 0.0, resident: float = 0.0,
          budget: Optional[Budget] = None, what: str = "it", shape: Optional[tuple] = None) -> Budget:
    """The budget measured now, the tighter with ``budget`` (its limits; the training
    state is always the trainer's as it is now, so a budget measured before an earlier
    growth cannot be spent twice); raises ``Refused`` when growth costing this does not fit.
    ``shape``: ("deepen",) or ("widen", units), where the growth goes across machines."""
    if budget is not None:
        if hasattr(budget, "now"):
            budget = budget.now(trainer)                 # the machines' budget, at this shape
        else:
            now = sum(p.numel() for p in getattr(trainer, "_trainable", None) or
                      [p for p in trainer.model.parameters() if p.requires_grad])
            budget = dataclasses.replace(budget, trainable=int(now))
    measured = measure(trainer, **_options(trainer)).tighter(budget)
    if shape is not None and hasattr(measured, "allows_shape"):
        able, why = measured.allows_shape(shape, resident)
    else:
        able, why = measured.allows(parameters, activation, resident)
    if not able:
        raise Refused(f"{what} does not fit: {why}")
    return measured


def _remember(trainer, growth: Growth) -> Growth:
    if not hasattr(trainer, "growths"):
        trainer.growths = []
    trainer.growths.append(growth)
    return growth


def _record_config(trainer) -> None:
    stack = workspace(trainer.model)
    trainer.cfg.transformer_layers = layer_count(trainer.model)
    hidden = None
    ffn = _swiglu(stack.layers[-1])
    if ffn is not None:
        hidden = ffn.down_proj.in_features
        dim = ffn.down_proj.out_features
        trainer.cfg.workspace_ffn_hidden = 0 if hidden == default_hidden(dim) else int(hidden)


# ------------------------------------------------------------------ deeper
def identity_block(template: nn.Module) -> nn.Module:
    """A copy of ``template`` that computes the identity until training moves it."""
    block = copy.deepcopy(template)
    with torch.no_grad():
        block.attention.o_proj.weight.zero_()
        block.ffn.down_proj.weight.zero_()
    return block


def deepen(trainer, budget: Optional[Budget] = None) -> Growth:
    """Append an identity layer to the workspace — model, slow target and optimizer."""
    from ..optim import attach_parameters

    pipe = pipeline_of(trainer)
    if pipe is not None:
        return _deepen_across(trainer, pipe, budget)
    stack = workspace(trainer.model)
    template = stack.layers[-1]
    if not hasattr(getattr(template, "attention", None), "o_proj") or _swiglu(template) is None:
        raise Refused("its workspace's blocks cannot be grown as the identity")
    count = sum(p.numel() for p in template.parameters())
    probe = budget or measure(trainer, **_options(trainer))
    check(trainer, count, probe.layer_activation, budget=budget, what="a workspace layer")
    before = len(stack.layers)
    block = identity_block(template)
    stack.layers.append(block)
    replica = None
    target = _target_workspace(trainer)
    if target is not None:
        replica = copy.deepcopy(block)
        for param in replica.parameters():
            param.requires_grad_(False)
        target.layers.append(replica)
    params = [p for p in block.parameters() if p.requires_grad]
    attach_parameters(trainer, params)
    _record_config(trainer)

    def undo() -> None:
        from ..optim import detach_parameters

        if stack.layers[-1] is block:
            del stack.layers[-1]
        if replica is not None and target is not None and target.layers[-1] is replica:
            del target.layers[-1]
        detach_parameters(trainer, params)
        _record_config(trainer)

    @contextlib.contextmanager
    def lesion():
        index = next(i for i, layer in enumerate(stack.layers) if layer is block)
        del stack.layers[index]
        try:
            yield
        finally:
            stack.layers.insert(index, block)

    growth = Growth("deepen", f"its workspace grew from {before} to {before + 1} layers",
                    parameters=count, params=params, block=block, replica=replica,
                    before={"layers": before}, after={"layers": before + 1}, undo=undo,
                    lesion=lesion)
    return _remember(trainer, growth)


def _deepen_across(trainer, pipe, budget: Optional[Budget]) -> Growth:
    """``deepen`` with the workspace pipelined: the last stage (a core shard) appends the
    copy of the last layer, its slow copy and its parameters in its optimizer; this machine
    records the new depth. The layer is tried as one machine tries it: ``growth.params``
    is the pipeline's anchor, so a moments step reaches it on the shard."""
    stack = workspace(trainer.model)
    template = stack.layers[-1]               # the same block as every layer, here
    if not hasattr(getattr(template, "attention", None), "o_proj") or _swiglu(template) is None:
        raise Refused("its workspace's blocks cannot be grown as the identity")
    count = sum(p.numel() for p in template.parameters())
    check(trainer, count, budget=budget, what="a workspace layer", shape=("deepen",))
    before = layer_count(trainer.model)
    ident = pipe.grow_deepen()
    _record_config(trainer)

    def undo() -> None:
        pipe.undo_growth(ident)
        _record_config(trainer)

    @contextlib.contextmanager
    def lesion():
        pipe.lesion_growth(ident, True)
        try:
            yield
        finally:
            pipe.lesion_growth(ident, False)

    growth = Growth("deepen", f"its workspace grew from {before} to {before + 1} layers",
                    parameters=count, params=[pipe.anchor], before={"layers": before},
                    after={"layers": before + 1, "where": "the last core shard"}, undo=undo,
                    lesion=lesion, settle=lambda: pipe.settle_growth(ident))
    return _remember(trainer, growth)


# ------------------------------------------------------------------ wider
def widen_step(hidden: int) -> int:
    return max(64, int(round(hidden * WIDEN_SHARE / 64.0)) * 64)


def _extend_rows(tensor: torch.Tensor, rows: torch.Tensor, dim: int, fill=None) -> torch.Tensor:
    extra = tensor.index_select(dim, rows) if fill is None else fill
    return torch.cat([tensor, extra.to(tensor.dtype)], dim=dim)


def _shrink_moments(optimizer, param: nn.Parameter, size: int, dim: int) -> None:
    state = optimizer.state.get(param)
    if not state:
        return
    for key, value in list(state.items()):
        if torch.is_tensor(value) and value.numel() > 1 and value.dim() > dim and value.shape[dim] > size:
            state[key] = value.narrow(dim, 0, size).clone()


def _set(param: nn.Parameter, value: torch.Tensor) -> None:
    param.grad = None
    param.data = value.contiguous()


def _widen_ffn(ffn, new_gate: torch.Tensor, new_up: torch.Tensor,
               new_down: Optional[torch.Tensor] = None) -> None:
    """New units with these incoming weights, and these outgoing ones (zero by default)."""
    with torch.no_grad():
        gate, up, down = ffn.gate_proj.weight, ffn.up_proj.weight, ffn.down_proj.weight
        if new_down is None:
            new_down = down.new_zeros(down.shape[0], new_gate.shape[0])
        _set(gate, torch.cat([gate, new_gate.to(gate)], 0))
        _set(up, torch.cat([up, new_up.to(up)], 0))
        _set(down, torch.cat([down, new_down.to(down)], 1))
    hidden = down.shape[1]
    ffn.gate_proj.out_features = ffn.up_proj.out_features = hidden
    ffn.down_proj.in_features = hidden


def _narrow_ffn(ffn, hidden: int) -> None:
    with torch.no_grad():
        for linear, dim in ((ffn.gate_proj, 0), (ffn.up_proj, 0), (ffn.down_proj, 1)):
            _set(linear.weight, linear.weight.narrow(dim, 0, hidden).clone())
    ffn.gate_proj.out_features = ffn.up_proj.out_features = hidden
    ffn.down_proj.in_features = hidden


def _trial(dim: int, new_gate: torch.Tensor, new_up: torch.Tensor, grad: bool) -> nn.Module:
    """The units being tried, as a SwiGLU of their own (``SwiGLU.forward`` adds it)."""
    from ..nn import SwiGLU

    units = SwiGLU(dim, hidden=new_gate.shape[0])
    with torch.no_grad():
        units.to(device=new_gate.device, dtype=new_gate.dtype)
        units.gate_proj.weight.copy_(new_gate)
        units.up_proj.weight.copy_(new_up)
        units.down_proj.weight.zero_()
    for param in units.parameters():
        param.requires_grad_(grad)
    return units


#: Adam's second moments, as torch's AdamW and bitsandbytes (its fp32 state, for a small
#: tensor) name them.
SECOND_MOMENTS = ("exp_avg_sq", "max_exp_avg_sq", "state2")


def _carry_moments(optimizer, main: nn.Parameter, old: torch.Size, extra: Optional[nn.Parameter],
                   source: torch.Tensor, dim: int) -> bool:
    """``main``'s Adam moments laid out for its new shape: its own entries kept; the new
    entries the trial units' own (rescaled to ``main``'s step count, so their bias
    correction stays right), or, for units never stepped, a first moment of zero and the
    copied unit's second moment. False when they had to restart (an 8-bit state)."""
    state = optimizer.state.get(main)
    if not state:
        return True
    plain = all(not torch.is_tensor(v) or v.numel() <= 1 or
                (type(v) is torch.Tensor and v.shape == old and v.is_floating_point())
                for v in state.values())
    if not plain:
        optimizer.state.pop(main, None)
        return False
    theirs = optimizer.state.get(extra) if extra is not None else None
    betas = next((g.get("betas", (0.9, 0.999)) for g in optimizer.param_groups
                  if any(p is main for p in g["params"])), (0.9, 0.999))
    step = float(state.get("step", 0) or 0)
    for key, value in list(state.items()):
        if not torch.is_tensor(value) or value.numel() <= 1:
            continue
        mine = theirs.get(key) if theirs else None
        if torch.is_tensor(mine) and mine.dim() == value.dim():
            beta = betas[1] if key in SECOND_MOMENTS else betas[0]
            own = float(theirs.get("step", 0) or 0)
            scale = (1 - beta ** step) / (1 - beta ** own) if own > 0 and step > 0 else 1.0
            state[key] = torch.cat([value, (mine * scale).to(value.dtype)], dim=dim)
        elif key in SECOND_MOMENTS:
            state[key] = _extend_rows(value, source, dim)        # the copied unit's scale
        else:
            shape = list(value.shape)
            shape[dim] = source.numel()
            state[key] = _extend_rows(value, source, dim, fill=value.new_zeros(shape))
    return True


def draws(generator: torch.Generator, hidden: int, units: int, gate: torch.Tensor,
          up: torch.Tensor, noise: float):
    """One layer's draws for ``units`` new units: which existing unit each copies, and the
    noise on its incoming weights (scaled by the layer's own weights)."""
    rows = torch.randint(0, hidden, (units,), generator=generator)
    gate_noise = torch.randn(units, gate.shape[1], generator=generator) * float(
        gate.detach().float().std()) * noise
    up_noise = torch.randn(units, up.shape[1], generator=generator) * float(
        up.detach().float().std()) * noise
    return rows, gate_noise, up_noise


def skip_draws(generator: torch.Generator, hidden: int, units: int, dim: int, layers: int) -> None:
    """What ``layers`` earlier layers drew, drawn and dropped: a core shard's layers then
    draw exactly what they draw on one machine."""
    for _ in range(int(layers)):
        torch.randint(0, hidden, (units,), generator=generator)
        torch.randn(units, dim, generator=generator)
        torch.randn(units, dim, generator=generator)


class Widening:
    """New units in a run of gated feed-forwards (and their slow copies): drawn, tried as a
    SwiGLU of their own beside each, then folded in (moments and all) or taken out. The one
    implementation, on one machine and on a core shard: ``optimizer`` returns the optimizer
    their moments are in, ``attach``/``detach`` put parameters into it and take them out;
    ``skip``: the layers before these, whose draws are dropped."""

    def __init__(self, ffns: Sequence, replicas: Sequence, optimizer: Callable[[], object],
                 attach: Callable[[List[nn.Parameter]], None],
                 detach: Callable[[List[nn.Parameter]], None], units: int, seed: int = 0,
                 noise: float = 1e-2, skip: int = 0):
        self.ffns, self.replicas = list(ffns), list(replicas)
        self.optimizer, self.attach, self.detach = optimizer, attach, detach
        self.hidden = self.ffns[0].down_proj.in_features
        self.dim = self.ffns[0].down_proj.out_features
        self.units = int(units)
        generator = torch.Generator().manual_seed(int(seed))
        skip_draws(generator, self.hidden, self.units, self.dim, skip)
        self.rows_of: List[torch.Tensor] = []
        for index, ffn in enumerate(self.ffns):
            gate, up = ffn.gate_proj.weight, ffn.up_proj.weight
            rows, gate_noise, up_noise = draws(generator, self.hidden, self.units, gate, up, noise)
            rows = rows.to(gate.device)
            self.rows_of.append(rows)
            with torch.no_grad():
                new_gate = gate.index_select(0, rows) + gate_noise.to(gate)
                new_up = up.index_select(0, rows) + up_noise.to(up)
            ffn.extra = _trial(self.dim, new_gate, new_up, grad=True)
            if index < len(self.replicas) and self.replicas[index] is not None:
                self.replicas[index].extra = _trial(self.dim, new_gate, new_up, grad=False)
        self.params = [p for f in self.ffns for p in f.extra.parameters()]
        self.attach(self.params)
        self.folded = False
        self.restarted = 0

    def settle(self) -> None:
        if self.folded:
            return
        optimizer = self.optimizer()
        for ffn, rows in zip(self.ffns, self.rows_of):
            extra = ffn.extra
            olds = (ffn.gate_proj.weight.shape, ffn.up_proj.weight.shape, ffn.down_proj.weight.shape)
            _widen_ffn(ffn, extra.gate_proj.weight.detach(), extra.up_proj.weight.detach(),
                       extra.down_proj.weight.detach())
            for main, old, mine, dim_ in ((ffn.gate_proj.weight, olds[0], extra.gate_proj.weight, 0),
                                          (ffn.up_proj.weight, olds[1], extra.up_proj.weight, 0),
                                          (ffn.down_proj.weight, olds[2], extra.down_proj.weight, 1)):
                if not _carry_moments(optimizer, main, old, mine, rows, dim_):
                    self.restarted += 1
        for replica in self.replicas:
            if replica is not None and replica._modules.get("extra") is not None:
                extra = replica.extra
                _widen_ffn(replica, extra.gate_proj.weight.detach(), extra.up_proj.weight.detach(),
                           extra.down_proj.weight.detach())
                del replica.extra
        for ffn in self.ffns:
            del ffn.extra
        self.detach(self.params)
        self.folded = True

    def undo(self) -> None:
        if not self.folded:
            for module in [*self.ffns, *[r for r in self.replicas if r is not None]]:
                if module._modules.get("extra") is not None:
                    del module.extra
            self.detach(self.params)
            return
        optimizer = self.optimizer()
        for ffn in self.ffns:
            _narrow_ffn(ffn, self.hidden)
            for param, dim_ in ((ffn.gate_proj.weight, 0), (ffn.up_proj.weight, 0),
                                (ffn.down_proj.weight, 1)):
                _shrink_moments(optimizer, param, self.hidden, dim_)
        for replica in self.replicas:
            if replica is not None:
                _narrow_ffn(replica, self.hidden)

    @contextlib.contextmanager
    def lesion(self):
        held = [(ffn, ffn._modules.pop("extra", None)) for ffn in self.ffns]
        try:
            yield
        finally:
            for ffn, extra in held:
                if extra is not None:
                    ffn._modules["extra"] = extra


def widen(trainer, units: Optional[int] = None, budget: Optional[Budget] = None,
          seed: int = 0, noise: float = 1e-2, fold: bool = True) -> Growth:
    """``units`` more hidden units in every workspace layer's feed-forward (by default a
    quarter of the width, at least 64), the outputs unchanged at the moment of growth.

    ``fold=False``: the units are tried first as a SwiGLU of their own beside each layer's
    (``growth.params`` are theirs alone, so a night can train only them, and
    ``growth.without()`` silences them for a lesion); ``growth.settle()`` folds them into
    the feed-forward, moments and all. ``fold=True`` folds at once.

    With the workspace pipelined (``pipeline_of``), this machine's layers widen here and
    every core shard widens its own, from the same draws."""
    from ..optim import attach_parameters, detach_parameters

    stack = workspace(trainer.model)
    ffns = [_swiglu(layer) for layer in stack.layers]
    if any(f is None for f in ffns):
        raise Refused("its workspace's blocks have no gated feed-forward to widen")
    hidden = ffns[0].down_proj.in_features
    if any(f.down_proj.in_features != hidden for f in ffns):
        raise Refused("its workspace's layers are not all the same width")
    if any(f._modules.get("extra") is not None for f in ffns):
        raise Refused("its workspace is already trying new units")
    dim = ffns[0].down_proj.out_features
    units = int(units or widen_step(hidden))
    ceiling = int(MAX_WIDTH_RATIO * default_hidden(dim))
    if hidden + units > ceiling:
        raise Refused(f"its workspace is {hidden} units wide; {hidden + units} would pass the "
                      f"{ceiling} allowed ({MAX_WIDTH_RATIO:g}x the block's own width)")
    pipe = pipeline_of(trainer)
    layers = layer_count(trainer.model)
    count = 3 * dim * units * layers
    probe = budget or measure(trainer, **_options(trainer))
    check(trainer, count, probe.unit_activation * units, budget=budget,
          what=f"{units} more units in each of its {layers} workspace layers",
          shape=("widen", units) if pipe is not None else None)
    target = _target_workspace(trainer)
    replicas = [_swiglu(layer) for layer in target.layers] if target is not None else []
    widening = Widening(ffns, replicas, lambda: trainer.optimizer,
                        lambda params: attach_parameters(trainer, params),
                        lambda params: detach_parameters(trainer, params), units, seed, noise)
    ident = pipe.grow_widen(units, seed, noise) if pipe is not None else None
    params = list(widening.params) + ([pipe.anchor] if pipe is not None else [])
    growth = Growth("widen", f"its workspace's feed-forward grew from {hidden} to {hidden + units} "
                             f"units in each of {layers} layers",
                    parameters=count, params=params, before={"ffn_hidden": hidden},
                    after={"ffn_hidden": hidden + units})

    def settle() -> None:
        if widening.folded or growth.undone:
            return
        widening.settle()
        if pipe is not None:
            pipe.settle_growth(ident)
            widening.restarted += pipe.restarted(ident)
        growth.restarted = widening.restarted
        if growth.restarted:
            growth.detail += f"; {growth.restarted} tensors' 8-bit moments restarted"
        _record_config(trainer)

    def undo() -> None:
        widening.undo()
        if pipe is not None:
            pipe.undo_growth(ident)
        _record_config(trainer)

    @contextlib.contextmanager
    def lesion():
        with widening.lesion():
            if pipe is None:
                yield
                return
            pipe.lesion_growth(ident, True)
            try:
                yield
            finally:
                pipe.lesion_growth(ident, False)

    growth.undo, growth.settle, growth.lesion = undo, settle, lesion
    _record_config(trainer)
    if fold:
        settle()
    return _remember(trainer, growth)


# ------------------------------------------------------------------ memory
def memory_step(capacity: int) -> int:
    return int(capacity * MEMORY_FACTOR)


def grow_memory(trainer, stores: Sequence = (), capacity: Optional[int] = None,
                budget: Optional[Budget] = None) -> Growth:
    """The episodic stores' capacity raised to ``capacity`` (by default half again)."""
    cfg = trainer.cfg
    before = int(cfg.episodic_capacity)
    capacity = int(capacity or memory_step(before))
    if capacity <= before:
        raise Refused(f"its memory already holds {before:,} episodes")
    held = [s for s in dict.fromkeys([getattr(trainer, "episodic", None), *stores]) if s is not None]
    count = max(len(held), int(dict(getattr(trainer, "growth_measure", None) or {}).get("stores", 2)))
    per_episode = count * (cfg.model_dim + getattr(cfg, "identity_dim", 128)) * 2.0
    check(trainer, 0, resident=(capacity - before) * per_episode, budget=budget,
          what=f"memory for {capacity - before:,} more episodes")
    previous = [s.grow_capacity(capacity) for s in held]
    cfg.episodic_capacity = capacity

    def undo() -> None:
        for store, old in zip(held, previous):
            store.shrink_capacity(max(old, before))
        cfg.episodic_capacity = before

    growth = Growth("memory", f"its memory grew from {before:,} to {capacity:,} episodes",
                    before={"episodic_capacity": before}, after={"episodic_capacity": capacity},
                    undo=undo)
    return _remember(trainer, growth)


def memory_full(trainer, stores: Sequence = ()) -> bool:
    held = [s for s in dict.fromkeys([getattr(trainer, "episodic", None), *stores]) if s is not None]
    return any(len(s) >= MEMORY_FULL * s.capacity for s in held)


# ------------------------------------------------------------------ any
def grow(trainer, kind: str, budget: Optional[Budget] = None, stores: Sequence = (),
         seed: int = 0, fold: bool = True) -> Growth:
    """``fold=False``: a widening is tried first (``widen``); every kind is settled by
    ``growth.settle()`` (a no-op for the others)."""
    if kind == "deepen":
        return deepen(trainer, budget)
    if kind == "widen":
        return widen(trainer, budget=budget, seed=seed, fold=fold)
    if kind == "memory":
        return grow_memory(trainer, stores, budget=budget)
    raise Refused(f"no such growth: {kind!r}")


def enforce(trainer, budget: Optional[Budget], since: int = 0) -> List[Growth]:
    """Undo the trainer's growths from ``since`` on, newest first, until its training
    state fits ``budget`` again — what the night checks after its rounds, whatever code
    grew the brain. Returns what was undone."""
    if budget is None:
        return []
    undone: List[Growth] = []
    growths = list(getattr(trainer, "growths", []))[since:]
    for growth in reversed(growths):
        if hasattr(budget, "holds"):
            # The machines' budget: the brain as it is now, cut across them, must fit.
            if budget.holds(trainer):
                break
        else:
            state = sum(p.numel() for p in trainer._trainable) * budget.bytes_per_parameter
            if state <= budget.for_state:
                break
        if not growth.undone:
            growth.take_back()
            undone.append(growth)
    return undone


def recut(trainer, log: Callable[[str], None] = print) -> Optional[List[int]]:
    """After growth: the stages cut again, so each machine holds the layers its room says
    (``brain/regionparallel/pipeline.py``: whole layers move between neighbouring stages,
    weights, slow copy and moments, nothing else changes). Nothing on one machine.
    Returns the new bounds, or None when nothing moved."""
    pipe = pipeline_of(trainer)
    if pipe is None:
        return None
    return pipe.recut(trainer, log=log)


# ------------------------------------------------------------------ the living brain
def follow_shape(model: nn.Module, layers: int, hidden: int, cfg=None, stores: Sequence = ()) -> List[str]:
    """``follow`` from a shape (``layers`` workspace layers of ``hidden`` feed-forward
    units), for a night whose workspace was cut across machines: its trainer never holds
    the whole stack, its checkpoint and config do."""
    changed = []
    mine = workspace(model)
    if len(mine.layers) < layers:
        for _ in range(layers - len(mine.layers)):
            mine.layers.append(identity_block(mine.layers[-1]))
        changed.append(f"{layers} workspace layers")
    ffn = _swiglu(mine.layers[-1])
    if hidden and ffn is not None and ffn.down_proj.in_features != hidden:
        from ..nn import resize_feedforward

        resize_feedforward(mine, hidden)
        changed.append(f"feed-forward {hidden} units")
    if cfg is not None:
        for store in stores:
            if store is not None and store.capacity < cfg.episodic_capacity:
                store.grow_capacity(cfg.episodic_capacity)
                changed.append(f"memory {cfg.episodic_capacity:,} episodes")
    return changed


def follow(model: nn.Module, grown: nn.Module, cfg=None, stores: Sequence = ()) -> List[str]:
    """Make ``model`` (the living brain) the shape of ``grown`` (the night's), so the
    grown weights load into it: layers appended as copies of its last, feed-forwards
    widened, stores' capacity raised to ``cfg``'s. Returns what changed."""
    changed = []
    mine, theirs = workspace(model), workspace(grown)
    if len(mine.layers) < len(theirs.layers):
        for _ in range(len(theirs.layers) - len(mine.layers)):
            mine.layers.append(identity_block(mine.layers[-1]))
        changed.append(f"{len(theirs.layers)} workspace layers")
    width = _swiglu(theirs.layers[-1])
    if width is not None and _swiglu(mine.layers[-1]) is not None \
            and _swiglu(mine.layers[-1]).down_proj.in_features != width.down_proj.in_features:
        from ..nn import resize_feedforward

        resize_feedforward(mine, width.down_proj.in_features)
        changed.append(f"feed-forward {width.down_proj.in_features} units")
    if cfg is not None:
        for store in stores:
            if store is not None and store.capacity < cfg.episodic_capacity:
                store.grow_capacity(cfg.episodic_capacity)
                changed.append(f"memory {cfg.episodic_capacity:,} episodes")
    return changed
