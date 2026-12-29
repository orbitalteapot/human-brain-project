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

**The self cortex grows the same two ways** (``deepen_self``, ``widen_self``;
``brain/regions/self_cortex.py``): its stack is the donor's layers too, so a layer appended
as a copy of its last with the outputs at zero, or units added to every layer's feed-forward,
keep what it computes exactly as the workspace's do. It stays on the core's machine, so its
growth is always this machine's. The night's tuner offers them beside the workspace's and
keeps whichever its measurements say helped (``brain/agency/tuning.py``).

**The regions grow too** (``regions.py``): every other region's own layers — a stack of
blocks, or a hidden layer of its own — gain units or a layer of their own the same
function-preserving ways, inside the region's own module (so the lesion study finds a grown
region whole); and two regions may gain a pathway (``regions.pathway``). The night chooses
where by each part's measured need (``need.py``).

**No ceiling but the budget.** No count of layers and no widest width limits growth: every
kind is refused only past the measured budget (and judged by the continuity battery).

**Remembering more** (``grow_memory``): the episodic stores' capacity raised. Every
episode stays and is found as before; memory is still taken as the store fills, but the
budget counts the whole capacity.

**Sharper** (``sharpen``): borrowed vision's scene grid twice as fine (8x8 to 16x16
tokens a frame: at 448 px DINOv2's 32x32 patches pooled 2x2 rather than 4x4). Each fine
token begins as its parent — the children's features pooled back to the coarse grid, the
parent's position — and a gate a channel wide, zero at birth, opens them to their own
(``brain/regions/borrowed.py``: ``grow_grid``): the slots, and everything the core takes
from them, are what they were (to float rounding; the hosts' features differ from the
coarse grid's by their own fp16 rounding). The feature hosts are asked for the finer grid
from then on. It costs one gate's parameters and, every step, the slots' grouping and the
decoder over four times the tokens (``brain.hardware.grid_activation_bytes``) and four
times vision's features in flight. Never chosen by the night's tuner: the owner asks for
it (``./hbp grow --sight``), and a night applies it when the budget measured then allows.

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
KINDS = ("deepen", "widen", "memory", "sharpen", "deepen_self", "widen_self")
#: The stacks that grow, and where each is: the workspace, and the self's cortex.
STACKS = {"workspace": ("prefrontal_cortex", "workspace"), "self": ("self_cortex", "stack")}
#: What each stack is called where a growth says what it did.
STACK_WORDS = {"workspace": "its workspace", "self": "its self cortex"}
#: The finest scene grid borrowed vision grows to (DINOv2's 32x32 patches at 448 px, 2x2).
MAX_GRID = 16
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
        """Undo the growth, once: a second call does nothing."""
        if not self.undone:
            self.undo()
            self.undone = True

    def without(self):
        """A context manager under which the brain computes without what grew (a lesion, to
        measure what the growth does); a growth that cannot be lesioned changes nothing."""
        return self.lesion() if self.lesion is not None else contextlib.nullcontext()

    def row(self) -> Dict[str, object]:
        """The growth as a JSON-ready row for the night's report and the owner's plan."""
        return {"kind": self.kind, "detail": self.detail, "parameters": self.parameters,
                "before": dict(self.before), "after": dict(self.after),
                "moments_restarted": self.restarted, "at": self.at}


# ------------------------------------------------------------------ helpers
def stack_of(model, part: str = "workspace") -> nn.Module:
    """The brain's ``part`` stack (``STACKS``: the workspace, or the self cortex); ``Refused``
    when it has none with layers to grow."""
    region, attribute = STACKS[part]
    stack = getattr(getattr(model, region, None), attribute, None)
    if stack is None or not hasattr(stack, "layers") or not len(stack.layers):
        raise Refused(f"{STACK_WORDS[part]} is not a stack of layers it can grow")
    return stack


def workspace(model) -> nn.Module:
    """The brain's workspace stack; ``Refused`` when it has none with layers to grow."""
    return stack_of(model, "workspace")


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


def _target_workspace(trainer, part: str = "workspace") -> Optional[nn.Module]:
    region, attribute = STACKS[part]
    target = getattr(trainer, "target", None)
    if target is not None and region in target:
        return getattr(target[region], attribute)
    return None


def _swiglu(layer):
    from ..nn import SwiGLU

    ffn = getattr(layer, "ffn", None)
    return ffn if isinstance(ffn, SwiGLU) else None


def default_hidden(dim: int) -> int:
    """A SwiGLU feed-forward's default width for model width ``dim``: 8/3 of it, rounded up
    to a multiple of 256."""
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
    ``shape``: ("deepen",) or ("widen", units), where the growth goes across machines.
    A trainer with layers frozen tonight (``frozen.py``) refuses every growth: the brain does
    not fit its machine, so there is no room to grow into."""
    frozen = getattr(trainer, "frozen", None)
    if frozen is not None:
        raise Refused(f"tonight {frozen.plan.trains_words()}, because the whole brain does not fit "
                      f"this machine: {what} waits for a night that trains it whole")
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
    """``growth`` kept on the trainer (``trainer.growths``), and on the offload path the card
    following it now, when it is taken back and when it settles (``_offload_follows``)."""
    if not hasattr(trainer, "growths"):
        trainer.growths = []
    trainer.growths.append(growth)
    _offload_follows(trainer)
    undo, settle = growth.undo, growth.settle

    def undone() -> None:
        undo()
        _offload_follows(trainer)

    def settled() -> None:
        settle()
        _offload_follows(trainer)

    growth.undo, growth.settle = undone, settled
    return growth


def _offload_follows(trainer) -> None:
    """On the offload path (``trainer.offload``, ``brain/offload.py``), what growth added to the
    trainer's brain and slow copy goes to the card at once, and what it took back leaves it
    (``Offload.refresh``); a grown layer would otherwise compute on the CPU until morning."""
    offload = getattr(trainer, "offload", None)
    if offload is not None:
        offload.refresh()
    placement = getattr(trainer, "device_map", None)
    if placement is not None:
        # The brain across a machine's cards (brain/regionparallel/devicemap.py): what grew takes its
        # card from the map, with its slow copy and moments; what was taken back leaves it.
        placement.refresh()


def _record_config(trainer, part: str = "workspace") -> None:
    """Keep the trainer's config the shape ``part``'s stack has now (its depth, its
    feed-forward's width), so the grown brain rebuilds as it is."""
    stack = stack_of(trainer.model, part)
    if part == "self":
        trainer.cfg.self_cortex_layers = len(stack.layers)
    else:
        trainer.cfg.transformer_layers = layer_count(trainer.model)
    hidden = None
    ffn = _swiglu(stack.layers[-1])
    if ffn is not None:
        hidden = ffn.down_proj.in_features
        dim = ffn.down_proj.out_features
        width = 0 if hidden == default_hidden(dim) else int(hidden)
        if part == "self":
            trainer.cfg.self_cortex_ffn_hidden = width
        else:
            trainer.cfg.workspace_ffn_hidden = width


def _here(stack: nn.Module, words: str) -> None:
    """``Refused`` when part of ``stack`` is on a core shard as a part of the brain
    (``brain/regionparallel/remote.py``): it grows where its layers are only through the workspace's
    pipeline; the map brings it home (``recut``) before it grows."""
    if any("_hbp_remote" in module.__dict__ for module in stack.modules()):
        raise Refused(f"{words} has layers on another machine: it grows once the map brings them to this one")


# ------------------------------------------------------------------ deeper
def identity_block(template: nn.Module) -> nn.Module:
    """A copy of ``template`` that computes the identity until training moves it."""
    block = copy.deepcopy(template)
    with torch.no_grad():
        block.attention.o_proj.weight.zero_()
        block.ffn.down_proj.weight.zero_()
    return block


def deepen(trainer, budget: Optional[Budget] = None, part: str = "workspace") -> Growth:
    """Append an identity layer to the workspace (``part="self"``: to the self cortex) —
    model, slow target and optimizer."""
    from ..optim import attach_parameters

    pipe = pipeline_of(trainer) if part == "workspace" else None
    if pipe is not None:
        return _deepen_across(trainer, pipe, budget)
    words = STACK_WORDS[part]
    stack = stack_of(trainer.model, part)
    _here(stack, words)
    template = stack.layers[-1]
    if not hasattr(getattr(template, "attention", None), "o_proj") or _swiglu(template) is None:
        raise Refused(f"{words}'s blocks cannot be grown as the identity")
    count = sum(p.numel() for p in template.parameters())
    probe = budget or measure(trainer, **_options(trainer))
    check(trainer, count, probe.layer_activation, budget=budget, what=f"a layer of {words}")
    before = len(stack.layers)
    block = identity_block(template)
    stack.layers.append(block)
    replica = None
    target = _target_workspace(trainer, part)
    if target is not None:
        replica = copy.deepcopy(block)
        for param in replica.parameters():
            param.requires_grad_(False)
        target.layers.append(replica)
    params = [p for p in block.parameters() if p.requires_grad]
    attach_parameters(trainer, params)
    _record_config(trainer, part)

    def undo() -> None:
        from ..optim import detach_parameters

        if stack.layers[-1] is block:
            del stack.layers[-1]
        if replica is not None and target is not None and target.layers[-1] is replica:
            del target.layers[-1]
        detach_parameters(trainer, params)
        _record_config(trainer, part)

    @contextlib.contextmanager
    def lesion():
        index = next(i for i, layer in enumerate(stack.layers) if layer is block)
        del stack.layers[index]
        try:
            yield
        finally:
            stack.layers.insert(index, block)

    growth = Growth("deepen" if part == "workspace" else "deepen_self",
                    f"{words} grew from {before} to {before + 1} layers",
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
    """Units one widening adds to a feed-forward of ``hidden`` units: ``WIDEN_SHARE`` of
    it, in multiples of 64 and at least 64."""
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
        """Make the tried units permanent: fold each trial feed-forward into the one it
        sits beside (and the slow copies likewise), carrying the trial units' Adam moments
        into the widened tensors, then take the trial parameters out of the optimizer. A
        tensor whose moments could not be carried (an 8-bit state) restarts, counted in
        ``restarted``. Folding twice does nothing."""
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
        """Take the units back out. Before ``settle``, the trial feed-forwards are removed
        and their parameters leave the optimizer; after, each feed-forward (and slow copy)
        is narrowed back to its old width and its moments with it."""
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
        """While inside, every feed-forward computes without its trial units (they are put
        back on the way out). Only before ``settle``: folded units cannot be lesioned."""
        held = [(ffn, ffn._modules.pop("extra", None)) for ffn in self.ffns]
        try:
            yield
        finally:
            for ffn, extra in held:
                if extra is not None:
                    ffn._modules["extra"] = extra


def widen(trainer, units: Optional[int] = None, budget: Optional[Budget] = None,
          seed: int = 0, noise: float = 1e-2, fold: bool = True, part: str = "workspace") -> Growth:
    """``units`` more hidden units in every workspace layer's feed-forward (by default a
    quarter of the width, at least 64), the outputs unchanged at the moment of growth.

    ``fold=False``: the units are tried first as a SwiGLU of their own beside each layer's
    (``growth.params`` are theirs alone, so a night can train only them, and
    ``growth.without()`` silences them for a lesion); ``growth.settle()`` folds them into
    the feed-forward, moments and all. ``fold=True`` folds at once.

    With the workspace pipelined (``pipeline_of``), this machine's layers widen here and
    every core shard widens its own, from the same draws. ``part="self"``: the self cortex's
    layers instead (always this machine's)."""
    from ..optim import attach_parameters, detach_parameters

    words = STACK_WORDS[part]
    stack = stack_of(trainer.model, part)
    _here(stack, words)
    ffns = [_swiglu(layer) for layer in stack.layers]
    if any(f is None for f in ffns):
        raise Refused(f"{words}'s blocks have no gated feed-forward to widen")
    hidden = ffns[0].down_proj.in_features
    if any(f.down_proj.in_features != hidden for f in ffns):
        raise Refused(f"{words}'s layers are not all the same width")
    if any(f._modules.get("extra") is not None for f in ffns):
        raise Refused(f"{words} is already trying new units")
    dim = ffns[0].down_proj.out_features
    units = int(units or widen_step(hidden))
    # No widest width: the budget (``check``) is the only limit on size.
    pipe = pipeline_of(trainer) if part == "workspace" else None
    layers = layer_count(trainer.model) if part == "workspace" else len(stack.layers)
    count = 3 * dim * units * layers
    probe = budget or measure(trainer, **_options(trainer))
    check(trainer, count, probe.unit_activation * units, budget=budget,
          what=f"{units} more units in each of the {layers} layers of {words}",
          shape=("widen", units) if pipe is not None else None)
    target = _target_workspace(trainer, part)
    replicas = [_swiglu(layer) for layer in target.layers] if target is not None else []
    widening = Widening(ffns, replicas, lambda: trainer.optimizer,
                        lambda params: attach_parameters(trainer, params),
                        lambda params: detach_parameters(trainer, params), units, seed, noise)
    ident = pipe.grow_widen(units, seed, noise) if pipe is not None else None
    params = list(widening.params) + ([pipe.anchor] if pipe is not None else [])
    growth = Growth("widen" if part == "workspace" else "widen_self",
                    f"{words}'s feed-forward grew from {hidden} to {hidden + units} "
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
        _record_config(trainer, part)

    def undo() -> None:
        widening.undo()
        if pipe is not None:
            pipe.undo_growth(ident)
        _record_config(trainer, part)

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
    _record_config(trainer, part)
    if fold:
        settle()
    return _remember(trainer, growth)


# ------------------------------------------------------------------ memory
def memory_step(capacity: int) -> int:
    """The capacity one memory growth raises ``capacity`` to (``MEMORY_FACTOR``
    times it)."""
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
    """Whether any episodic store (the trainer's, and ``stores``) is at least
    ``MEMORY_FULL`` of its capacity: the sign that remembering more would be used."""
    held = [s for s in dict.fromkeys([getattr(trainer, "episodic", None), *stores]) if s is not None]
    return any(len(s) >= MEMORY_FULL * s.capacity for s in held)


# ------------------------------------------------------------------ sharper
def _vision_spec(cfg):
    from ..regions import frozen

    return frozen.specs_for(cfg).get(frozen.VISION)


def sight_cost(cfg, windows: int) -> Dict[str, float]:
    """What a scene grid twice as fine costs a trainer stepping ``windows`` windows: its
    gate's ``parameters``, the step's ``activation`` bytes beyond the coarse grid's
    (``brain.hardware.grid_activation_bytes``) and the ``resident`` bytes of vision's
    features in flight (the trainer's prefetch: ``feature_depth`` + 1 batches)."""
    from ..hardware import grid_activation_bytes
    from ..regions import frozen

    grid = int(getattr(cfg, "vision_grid", 8))
    finer = dataclasses.replace(cfg, vision_grid=2 * grid, vision_grid_from=grid, vision_pool=0)
    before, after = _vision_spec(cfg), _vision_spec(finer)
    if before is None or after is None:
        return {"parameters": 0, "activation": 0.0, "resident": 0.0}
    flight = (frozen.feature_bytes(after, cfg) - frozen.feature_bytes(before, cfg)) * windows * 5
    return {"parameters": int(cfg.model_dim),
            "activation": grid_activation_bytes(finer, windows) - grid_activation_bytes(cfg, windows),
            "resident": float(flight)}


def can_sharpen(cfg) -> Optional[str]:
    """Why its sight cannot grow finer, or None."""
    from ..regions import frozen

    if getattr(cfg, "senses", "grown") != "pretrained" or "vision" not in cfg.modalities:
        return "its sight is not borrowed (a grown eye's patches are its own size)"
    if int(getattr(cfg, "vision_grid_from", 0) or 0):
        return f"its scene grid grew once already ({cfg.vision_grid}x{cfg.vision_grid})"
    if int(getattr(cfg, "vision_pool", 0) or 0):
        return "its config fixes the vision pool (vision_pool): the grid does not follow the image"
    grid = int(cfg.vision_grid)
    if 2 * grid > MAX_GRID:
        return f"its scene grid is {grid}x{grid}; {MAX_GRID}x{MAX_GRID} is the finest it grows to"
    spec = _vision_spec(dataclasses.replace(cfg, vision_grid=2 * grid, vision_grid_from=grid))
    if spec is None or frozen.grid_side(spec) != 2 * grid:
        return (f"at {cfg.image_size} px its encoder's patches do not make a {2 * grid}x{2 * grid} "
                f"grid")
    return None


def _sources(trainer) -> List[object]:
    found = []
    for source in (getattr(trainer, "sense_features", None),
                   getattr(trainer.model, "feature_source", None)):
        if source is not None and hasattr(source, "respecify") and all(source is not s for s in found):
            found.append(source)
    return found


def _cortices(trainer) -> List[nn.Module]:
    out = [trainer.model.visual_cortex]
    target = getattr(trainer, "target", None)
    if target is not None and "visual_cortex" in target:
        out.append(target["visual_cortex"])
    return out


def sharpen(trainer, budget: Optional[Budget] = None) -> Growth:
    """Borrowed vision's scene grid twice as fine (``brain/regions/borrowed.py``:
    ``grow_grid``) — model, slow target, optimizer, the config and the feature hosts."""
    from ..optim import attach_parameters, detach_parameters
    from ..regions import frozen
    from .budget import NIGHT_BATCH

    cfg = trainer.cfg
    cortex = getattr(trainer.model, "visual_cortex", None)
    why = can_sharpen(cfg) or (None if getattr(cortex, "borrowed", False) and hasattr(cortex, "grow_grid")
                               else "its visual cortex cannot grow a grid")
    if why:
        raise Refused(why)
    grid = int(cfg.vision_grid)
    cost = sight_cost(cfg, NIGHT_BATCH * int(cfg.sequence_length))
    # The gate's parameters, the activations and the features in flight are all on the
    # machine vision trains on (the Spark, never a core shard): counted as staying there.
    check(trainer, cost["parameters"], 0.0, cost["activation"] + cost["resident"], budget=budget,
          what=f"a {2 * grid}x{2 * grid} scene grid")
    before_spec = _vision_spec(cfg)
    cfg.vision_grid, cfg.vision_grid_from = 2 * grid, grid
    after_spec = _vision_spec(cfg)
    gates = []
    for index, module in enumerate(_cortices(trainer)):
        module.set_grid(2 * grid, grid)
        gate = module.grow_grid(grid)
        module.spec = dict(after_spec)
        if index:
            gate.requires_grad_(False)                  # the slow copy's, moved by the EMA
        gates.append(gate)
    attach_parameters(trainer, gates[:1])
    held = getattr(trainer, "_sense_digests", None)
    if isinstance(held, dict):
        held.pop(frozen.VISION, None)        # the coarse grid's fingerprint is another function's
    for source in _sources(trainer):
        source.respecify(frozen.specs_for(cfg), cfg)

    def undo() -> None:
        cfg.vision_grid, cfg.vision_grid_from = grid, 0
        for module in _cortices(trainer):
            module.set_grid(grid, 0)
            module.spec = dict(before_spec)
        detach_parameters(trainer, gates[:1])
        if isinstance(held, dict):
            held.pop(frozen.VISION, None)
        for source in _sources(trainer):
            source.respecify(frozen.specs_for(cfg), cfg)

    @contextlib.contextmanager
    def lesion():
        kept = [gate.detach().clone() for gate in gates]
        with torch.no_grad():
            for gate in gates:
                gate.zero_()
        try:
            yield
        finally:
            with torch.no_grad():
                for gate, value in zip(gates, kept):
                    gate.copy_(value)

    growth = Growth("sharpen", f"its sight grew finer: its scene grid from {grid}x{grid} to "
                    f"{2 * grid}x{2 * grid} tokens a frame",
                    parameters=cost["parameters"], params=gates[:1],
                    before={"vision_grid": grid, "pool": before_spec.get("pool")},
                    after={"vision_grid": 2 * grid, "pool": after_spec.get("pool")},
                    undo=undo, lesion=lesion)
    return _remember(trainer, growth)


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
    if kind == "sharpen":
        return sharpen(trainer, budget)
    if kind == "deepen_self":
        return deepen(trainer, budget, part="self")
    if kind == "widen_self":
        return widen(trainer, budget=budget, seed=seed, fold=fold, part="self")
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


def recut(trainer, log: Callable[[str], None] = print, budget=None) -> Optional[List[int]]:
    """After growth: the stages cut again, so each machine holds the layers its room says
    (``brain/regionparallel/pipeline.py``: whole layers move between neighbouring stages,
    weights, slow copy and moments, nothing else changes). Nothing on one machine.
    ``budget``: the machines' (``CoreBudget``), whose cut gives each card layers by its speed
    within what its memory holds (``cards.py``); used where it cuts as many stages as there are.
    Returns the new bounds, or None when nothing moved. The whole brain across a machine's cards
    (``trainer.device_map``: ``brain/regionparallel/devicemap.py``) is placed again by its map made
    anew (``Placement.replan``): whole layers and parts move with their slow copy and moments."""
    placement = getattr(trainer, "device_map", None)
    if placement is not None and getattr(placement, "replan", None) is not None:
        before = dict(placement.map.assign)
        placement.recut(placement.replan(trainer))
        if placement.map.assign != before:
            log(f"[cards] cut again: {placement.describe()}")
    pipe = pipeline_of(trainer)
    if pipe is None:
        return None
    bounds = None
    if budget is not None and hasattr(budget, "now"):
        try:
            cut = budget.now(trainer).bounds()
        except Exception:  # noqa: BLE001 — the pipeline's own shares then
            cut = None
        if cut is not None and len(cut) == pipe.stages + 1:
            bounds = cut
    return pipe.recut(trainer, bounds=bounds, log=log)


# ------------------------------------------------------------------ the living brain
def follow_width(model: nn.Module, cfg, stores: Sequence = ()) -> List[str]:
    """The living brain at ``cfg``'s residual width when the night's grew wider (``width.py``):
    widened as the night's was (its weights are loaded over it next), its stores padded."""
    have = int(getattr(getattr(model, "cfg", None), "model_dim", 0) or 0)
    if cfg is None or not have or int(cfg.model_dim) <= have:
        return []
    from . import width

    width.widen_brain(model, model.cfg, int(cfg.model_dim), check=False)
    for store in stores:
        if store is not None:
            width.pad_store(store, int(cfg.model_dim))
    return [f"width {cfg.model_dim}"]


def follow_dimensions(model: nn.Module, cfg) -> List[str]:
    """The living brain at ``cfg``'s memory width and DeltaNet value heads when the night's grew them
    (``dimensions.py``): grown as the night's were (its weights are loaded over it next)."""
    from . import dimensions

    held = getattr(model, "cfg", None)
    if cfg is None or held is None:
        return []
    out = []
    if int(getattr(cfg, "memory_dim", 0) or 0) > int(getattr(held, "memory_dim", 0) or 0):
        dimensions.grow_memory(model, held, int(cfg.memory_dim), check=False)
        out.append(f"memory {cfg.memory_dim}")
    try:
        want, have = dimensions.value_heads(cfg)[1], dimensions.value_heads(held)[1]
    except dimensions.Refused:
        want = have = 0
    if want > have:
        dimensions.grow_heads(model, held, want, check=False)
        out.append(f"value heads {want}")
    return out


def follow_sight(model: nn.Module, cfg) -> List[str]:
    """The living brain's visual cortex at ``cfg``'s scene grid (a night's ``sharpen``, or
    its undoing): its grid and gate as the night's, so the grown weights load into it."""
    cortex = getattr(model, "visual_cortex", None)
    if cfg is None or cortex is None or not hasattr(cortex, "grow_grid"):
        return []
    grown_from = int(getattr(cfg, "vision_grid_from", 0) or 0)
    if grown_from and not cortex.coarse_side:
        cortex.set_grid(int(cfg.vision_grid), grown_from)
        cortex.grow_grid(grown_from)
        cortex.spec = dict(_vision_spec(cfg) or cortex.spec)
        return [f"scene grid {cfg.vision_grid}x{cfg.vision_grid}"]
    if not grown_from and cortex.coarse_side:
        cortex.set_grid(int(cfg.vision_grid), 0)
        cortex.spec = dict(_vision_spec(cfg) or cortex.spec)
        return [f"scene grid {cfg.vision_grid}x{cfg.vision_grid}"]
    return []


def follow_regions(model: nn.Module, cfg) -> List[str]:
    """The living brain's regions at the shape the night's grew them to (``regions.py``: their
    blocks, units and layers of their own, from ``cfg.grown_regions``), so their weights load."""
    from . import regions

    return regions.follow(model, cfg)


def follow_shape(model: nn.Module, layers: int, hidden: int, cfg=None, stores: Sequence = ()) -> List[str]:
    """``follow`` from a shape (``layers`` workspace layers of ``hidden`` feed-forward
    units), for a night whose workspace was cut across machines: its trainer never holds
    the whole stack, its checkpoint and config do."""
    changed = follow_sight(model, cfg)
    changed += follow_regions(model, cfg)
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
    widened, stores' capacity raised to ``cfg``'s, its scene grid ``cfg``'s. Returns what
    changed."""
    changed = follow_width(model, cfg, stores)
    changed += follow_dimensions(model, cfg)
    changed += follow_sight(model, cfg)
    changed += follow_regions(model, cfg)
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
