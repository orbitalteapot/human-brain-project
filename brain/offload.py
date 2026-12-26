"""The heavy layers computed on a card, the rest of the brain on the CPU: the offload path.

The owner's question: can part of the brain live in memory while the parts that need to be
fast live on the GPU? On a machine whose cards cannot hold or train the brain (a GTX 1080:
8 GB, no bf16, slow fp16) this is how. The brain is an ordinary CPU model: its weights, the
optimizer's fp32 master weights and moments, its memory and its stores all live in the
machine's RAM, and ``LifespanTrainer`` trains it as it trains any brain (plain AdamW on the
CPU, ZeRO-Offload style). What moves is the arithmetic of the layers that hold most of it:

* the **units** (``units_of``): every ``HybridBlock`` (the donor's layers in speech, reading
  and the workspace: two thirds of ``spark-donor``) and the language head (a 248,320-way
  projection over every token heard: the largest single matrix product of a moment);
* each unit's **forward** is wrapped (``Offload.attach``): its inputs go to the card, its
  weights are fetched there (``fetch``), it computes in fp32 there, and its outputs come
  back to the host, so everything outside the units is exactly the CPU path;
* **resident or streamed** (``Offload.attach``): units are made resident, the head first
  (it is used every moment), then in the order the brain calls them, until the card's
  budget is spent; the others are streamed for each call, from a host copy in
  ``stream_dtype`` (bf16 by default: half the bytes over PCIe, upcast to fp32 on the card;
  bf16 is the precision the project keeps the Spark's weights in anyway), the next unit's
  weights copied on a side stream while this one computes (``_prefetch``);
* **gradients** (``_Ship``, ``Offload.keep``): a weight fetched to the card is tied to its
  host master by a small autograd function; its gradient is summed on the card over the
  whole backward pass (every window of a step that called the layer) and sent home once,
  added to the master's ``.grad``, so the CPU optimizer steps as always and PCIe carries a
  step's gradients once, not once a window (where the card has no room for the sums, a
  gradient goes home at once). A resident copy is fetched again only when its master changed (its version
  counter moves when an optimizer steps it, a fused one included: ``_stepped``; its storage and
  shape when growth puts a new tensor in its place: ``_stamp``), so a day pays nothing for it;
* **two cards** (``Offload(["cuda:0", "cuda:1"])``): each card takes a contiguous run of the
  layers, resident first on the first card, then on the next, the rest streamed to the last;
  the activations hop between them by the host (a few MB a hop). The cards compute in turn,
  not at once: what two cards buy is room (fewer layers streamed), and a second card for the
  night's and the infancy's layers while the world's card is idle (``retarget``);
* **partial nights, growth, checkpoints** are untouched: a frozen layer's weights take no
  gradient; a layer grown on a trainer attached with ``attach_trainer`` goes to the card at
  once (``refresh``, called by growth), and one taken back leaves it; one grown on a model
  attached otherwise runs on the CPU, correctly, until ``attach`` is called again; nothing about
  the offload is saved.

On a CPU "device" (the tests, and this repository's machine, which has no GPU) the same
code runs with the CPU as both host and card: fetching is a copy, and the results are the
plain path's (bit-identical streaming in fp32, within bf16 rounding streaming in bf16). The
CUDA-only parts (``_cuda_side``: pinned copies, a copy stream, events) are small and
guarded. What was measured where: ``brain/growth/speed.py``, docs/first-deployment.md.
"""

from __future__ import annotations

import threading
import types
import weakref
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn as nn

#: Share of a card's free memory the offload plans to use: the rest is for the CUDA
#: context's growth and the allocator's slack.
CARD_SHARE = 0.85
#: Bytes kept free on the card for activations beyond the streaming buffers (a moment's,
#: or a night step's at one row; an estimate, rounded up).
WORKING_BYTES = 1.0e9
#: Bytes kept free beyond what another part of the life declares it needs of a card the brain
#: borrows by night (``Offload``'s ``reserve``): the brain's own CUDA context there and the
#: allocator's slack.
RESERVE_MARGIN = 1.0e9
#: Positions of speech the language loss computes the head over at once
#: (``LanguageProductionCortex.describe_terms``' ``chunk``): a night step's logits on the card.
LOGIT_CHUNK = 64


def head_training_bytes(head: nn.Linear, rows: int, dtype: torch.dtype = torch.float32) -> Dict[str, float]:
    """What training a language ``head`` on the card takes there beside its weights, a night step of
    ``rows`` rows (its batch is the rows): ``kept``, its weight's gradient summed over the step's
    chunks (``Offload.keep``); ``transient``, while one chunk's backward runs, that chunk's weight
    gradient and its logits' gradient (``rows`` x ``LOGIT_CHUNK`` x the vocabulary). In ``dtype``."""
    size = torch.tensor([], dtype=dtype).element_size()
    weight = float(head.weight.numel() * size)
    logits = float(max(int(rows), 1) * LOGIT_CHUNK * head.out_features * size)
    return {"kept": weight, "transient": weight + logits}


def units_of(model: nn.Module) -> List[nn.Module]:
    """The modules the offload moves to the card, in the order ``model`` holds them: each
    ``HybridBlock`` and the language head (``language_production.head``)."""
    from .nn import HybridBlock

    out: List[nn.Module] = []
    seen = set()
    for name, module in model.named_modules():
        is_head = name.endswith("language_production.head") and isinstance(module, nn.Linear)
        if (isinstance(module, HybridBlock) or is_head) and id(module) not in seen:
            seen.add(id(module))
            out.append(module)
    return out


def trainer_models(trainer) -> List[nn.Module]:
    """What of a trainer the offload computes, in the order it is placed: its brain, then its slow
    copy (``trainer.target``, the EMA target every step runs, forward only: resident where room is
    left after the brain, else streamed), where it has one."""
    out = [trainer.model]
    target = getattr(trainer, "target", None)
    if isinstance(target, nn.Module):
        out.append(target)
    return out


def unit_bytes(unit: nn.Module, dtype: torch.dtype = torch.float32) -> int:
    """What a unit's weights and buffers take on the card in ``dtype`` (fp32: they compute in it)."""
    size = torch.tensor([], dtype=dtype).element_size()
    tensors = {id(t): t for t in list(unit.parameters()) + list(unit.buffers())}
    return sum(t.numel() for t in tensors.values()) * size


def _stamp(master: torch.Tensor) -> tuple:
    """What a copy of ``master`` was made from, to tell when it is out of date: its version
    counter (every in-place change moves it: the optimizer's step, ``copy_``, a load), and the
    storage and shape it has (a tensor put in its place, ``param.data = ...`` as growth folds new
    units into a layer and takes them out again (``ops._widen_ffn``, ``_narrow_ffn``), moves
    neither its counter nor anything else a copy could be checked by)."""
    return master._version, master.data_ptr(), tuple(master.shape), master.dtype


def _into_grad(ctx) -> bool:
    """Whether the backward pass running ``ctx`` (a ``_Ship``'s node) adds its master's gradient to
    the master's ``.grad`` (``.backward()``, with or without ``inputs``): only then may the gradient
    wait on the card for the pass's end (``Offload.keep``). ``torch.autograd.grad`` asking for the
    master answers with the gradient this node returns and leaves ``.grad`` alone, as the night's
    steps on a growth's trial units and on its pathways rely on (``connectome_training``): a
    gradient kept back would be missing from the answer and land in ``.grad``."""
    node = ctx.next_functions[0][0]                    # the master's AccumulateGrad
    if node is None:
        return False
    try:
        return bool(torch._C._will_engine_execute_node(node))
    except RuntimeError:                               # autograd.grad() asking for this very master
        return False


class _Ship(torch.autograd.Function):
    """A host master's copy on the card, tied to it for gradients: forward hands back the
    copy already made; backward keeps the gradient on the card for the whole backward pass
    (``Offload.keep``: once a step, however many windows used the layer) or, where the card
    has no room for it, brings it home now in the master's device and dtype."""

    @staticmethod
    def forward(ctx, master: torch.Tensor, ready: torch.Tensor, sink) -> torch.Tensor:
        """``ready`` (the copy on the card) as a new tensor whose gradient goes to ``master``;
        ``sink``: the ``Offload`` that may keep it on the card (None: home at once)."""
        ctx.home = (master.device, master.dtype)
        ctx.sink = sink
        ctx.master = master
        return ready.detach().view_as(ready)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        """The gradient kept on the card until the backward pass ends (``Offload.keep``), when
        this pass adds it to the master's ``.grad`` (``_into_grad``), or moved to the master's
        device and dtype now; none for the copy or the sink."""
        sink, master = ctx.sink, ctx.master
        if sink is not None and _into_grad(ctx) and sink.keep(master, grad):
            return None, None, None
        device, dtype = ctx.home
        if sink is not None:
            sink.count_home(grad)
        return grad.to(device=device, dtype=dtype), None, None


def _move(value, device: torch.device, dtype: Optional[torch.dtype] = None):
    """``value`` with every tensor in it (nested in tuples, lists and dicts) moved to ``device``
    (floating ones to ``dtype`` when given); anything else as it is. Differentiable."""
    if torch.is_tensor(value):
        if dtype is not None and value.is_floating_point():
            return value.to(device=device, dtype=dtype)
        return value.to(device=device)
    if isinstance(value, tuple):
        return tuple(_move(v, device, dtype) for v in value)
    if isinstance(value, list):
        return [_move(v, device, dtype) for v in value]
    if isinstance(value, dict):
        return {k: _move(v, device, dtype) for k, v in value.items()}
    return value


@dataclass
class _Unit:
    """One unit's state: its own forward, whether it is resident, the card it computes on (its
    ``device`` and its place in the offload's list, ``card``), its host copies for
    streaming (``shadow``: by tensor name, with the master's ``_stamp`` they were made at), its
    copies kept on the card (``on_card``), a prefetched set, whether it is running, and the bytes
    it was counted at (``size``: resident on its card, or streamed)."""

    module: nn.Module
    forward: object
    resident: bool
    device: torch.device = torch.device("cpu")
    card: int = 0
    size: int = 0
    shadow: Dict[str, tuple] = field(default_factory=dict)
    on_card: Dict[str, tuple] = field(default_factory=dict)
    ready: Optional[dict] = None
    inside: bool = False


class Offload:
    """Moves the units' arithmetic of one or more models to ``device`` (a card, or a list of
    them: each takes a contiguous run of layers; the module docstring says how). ``budget``:
    bytes of a card resident units may take, one figure for all or one each (default: its free
    memory x ``CARD_SHARE`` less ``WORKING_BYTES`` and two buffers of the largest layer);
    ``stream_dtype``: the dtype streamed units cross in (None: their own), always computed in
    ``compute_dtype`` on the card; ``host``: where the masters live (the CPU); ``accumulate``:
    gradients summed on the card over a backward pass and sent home once (``keep``), within
    ``grad_budget`` bytes (None: what the card has free); ``rows``: the rows of the steps that
    train through it (a night's; None by day, when nothing trains): the card that computes the
    trained language head keeps room for its training (``head_training_bytes``); ``reserve``:
    bytes of a card (by its name, ``cuda:1``) another part of the life declares it needs there (the
    world on the card the brain borrows by night): the brain, its working memory and the
    gradients it keeps there never take more than the card's total less that and
    ``RESERVE_MARGIN``, whatever the card has free when it is measured."""

    def __init__(self, device, budget=None,
                 stream_dtype: Optional[torch.dtype] = torch.bfloat16,
                 compute_dtype: torch.dtype = torch.float32, host="cpu", accumulate: bool = True,
                 grad_budget: Optional[float] = None, rows: Optional[int] = None,
                 reserve: Optional[Dict[str, float]] = None):
        listed = device if isinstance(device, (list, tuple)) else [device]
        #: The cards, in order: each takes a contiguous run of the brain's layers (``attach``).
        self.devices = [torch.device(d) for d in listed]
        self.device = self.devices[0]
        self.host = torch.device(host)
        self.stream_dtype = stream_dtype
        self.compute_dtype = compute_dtype
        self.budget = budget
        self._budgets: Optional[List[float]] = None
        self.resident_on = [0.0] * len(self.devices)
        self.rows = None if rows is None else int(rows)
        self.reserve = {str(torch.device(k)): float(v) for k, v in (reserve or {}).items()}
        #: Each card's room kept for the trained head's summed gradient (``reserved_on``) and its
        #: working memory beyond ``WORKING_BYTES`` while it trains (``working_on``): ``_train_head``.
        self.reserved_on = [0.0] * len(self.devices)
        self.working_on = [0.0] * len(self.devices)
        self.head_card: Optional[int] = None
        self.units: Dict[int, _Unit] = {}
        self.order: List[int] = []
        #: The models attached, in the order they were (``refresh`` follows them as they grow).
        self.models: List[nn.Module] = []
        self.resident_bytes = 0
        self.streamed_bytes = 0
        #: Which unit was called after which (learned as the brain runs): what to prefetch.
        self._after: Dict[int, int] = {}
        self._last: Optional[int] = None
        self._pending: Optional[_Unit] = None
        #: Bytes that crossed to the card (resident uploads and streams), for measuring.
        self.fetched_bytes = 0
        #: Gradients kept on the card for a whole backward pass (``keep``) and sent home once
        #: (``_flush``), within ``grad_budget`` bytes (None: what the card has free); how many
        #: gradient tensors went home and their bytes, for measuring.
        self.accumulate = bool(accumulate)
        self.grad_budget = None if grad_budget is None else float(grad_budget)
        self.grads_home = 0
        self.grad_bytes_home = 0
        self._kept: Dict[int, list] = {}
        self._kept_bytes = 0
        self._kept_on: Dict[str, float] = {}
        self._flush_queued = False
        self._flush_ref = None
        self._lock = threading.RLock()
        self._sides = {str(d): _cuda_side(d) for d in self.devices}
        #: The hook that sees every optimizer step while units are attached (``_stepped``).
        self._step_hook = None

    # ---------------------------------------------------------------- attaching
    def free_bytes(self, device: Optional[torch.device] = None) -> float:
        """A card's free memory in bytes (the first card's by default; a CPU "device": unbounded)."""
        device = self.device if device is None else device
        if device.type == "cuda":
            return float(torch.cuda.mem_get_info(device)[0])
        return float("inf")

    def total_bytes(self, device: Optional[torch.device] = None) -> float:
        """A card's whole memory in bytes (the first card's by default; a CPU "device": unbounded)."""
        device = self.device if device is None else device
        if device.type == "cuda":
            return float(torch.cuda.get_device_properties(device).total_memory)
        return float("inf")

    def cap_bytes(self, card: int) -> float:
        """The most of card ``card`` (its place in ``devices``) the brain may ever take: its total
        less what another part declared it needs there (``reserve``) and ``RESERVE_MARGIN``;
        unbounded on a card nothing else declared."""
        held = self.reserve.get(str(self.devices[card]))
        if held is None:
            return float("inf")
        return max(self.total_bytes(self.devices[card]) - held - RESERVE_MARGIN, 0.0)

    def _rooms(self, largest: int) -> List[float]:
        """Bytes resident units may still take on each card: its budget (``budget``: one figure
        for every card, or one each), else, measured once when nothing of ours is on it, its free
        memory times ``CARD_SHARE`` less the working allowance and two buffers of the largest
        layer (what streams; the head is resident first); less what is resident there already."""
        if self._budgets is None:
            if isinstance(self.budget, (list, tuple)):
                given = [float(b) for b in self.budget]
            elif self.budget is not None:
                given = [float(self.budget)] * len(self.devices)
            else:
                given = [self.free_bytes(d) * CARD_SHARE - WORKING_BYTES - 2 * largest for d in self.devices]
            given = (given + given[-1:] * len(self.devices))[:len(self.devices)]   # one a card
            # Never past what another part of the life declared it needs of a card (``reserve``).
            self._budgets = [max(min(b, self.cap_bytes(i) - WORKING_BYTES - 2 * largest), 0.0)
                             for i, b in enumerate(given)]
        return [b - r - k for b, r, k in zip(self._budgets, self.resident_on, self.reserved_on)]

    def usable(self, largest: int) -> List[int]:
        """The cards (their places in ``devices``) the brain may compute on: each but one whose
        ``cap_bytes`` cannot even hold the working memory and two buffers of the ``largest`` layer
        (another part of the life needs the rest of it); the first card when none can."""
        cards = [i for i in range(len(self.devices)) if self.cap_bytes(i) >= WORKING_BYTES + 2 * largest]
        return cards or [0]

    def _train_head(self, unit: nn.Module, cards: List[int], at: int, rooms: List[float]) -> int:
        """The card the trained language head computes on (the first head attached while ``rows``
        is set: the trainer's, attached before the living brain's), its room for training kept
        there (``head_training_bytes``: its summed gradient reserved, its working memory counted
        in what ``keep`` leaves free) and taken from ``rooms``: the first of ``cards`` from place
        ``at`` on that holds the head with it, else the last. Returns its place in ``cards``."""
        need = head_training_bytes(unit, self.rows, self.compute_dtype)
        size = unit_bytes(unit, self.compute_dtype)
        extra = need["kept"] + need["transient"]
        while at < len(cards) - 1 and size + extra > rooms[cards[at]]:
            at += 1
        card = cards[at]
        rooms[card] -= extra
        self.reserved_on[card] += extra
        self.working_on[card] += need["transient"]
        self.head_card = card
        return at

    def attach(self, model: nn.Module) -> "Offload":
        """Wrap the forward of every unit of ``model`` not yet wrapped (``units_of``), the head
        first, then in the model's order: resident on the first card while its room lasts, then
        on the next (each card a contiguous run of layers: the activations hop between them, by
        the host), then streamed to the last card. Call again after the brain grew (a new layer
        runs on the CPU until then). Returns itself."""
        with self._lock:
            if not any(m is model for m in self.models):
                self.models.append(model)
            found = [u for u in units_of(model) if id(u) not in self.units]
            if not found:
                return self
            heads = [u for u in found if isinstance(u, nn.Linear)]
            ordered = heads + [u for u in found if not isinstance(u, nn.Linear)]
            layers = [unit_bytes(u, self.compute_dtype) for u in found if not isinstance(u, nn.Linear)]
            rooms = self._rooms(max(layers or [0]))
            cards = self.usable(max(layers or [0]))
            at = next((k for k, i in enumerate(cards) if rooms[i] > 0), len(cards) - 1)
            for unit in ordered:
                size = unit_bytes(unit, self.compute_dtype)
                if self.rows is not None and self.head_card is None and isinstance(unit, nn.Linear):
                    at = self._train_head(unit, cards, at, rooms)
                while at < len(cards) - 1 and size > rooms[cards[at]]:
                    at += 1                                # this card is full: the next takes the run
                card = cards[at]
                resident = size <= rooms[card]
                if resident:
                    rooms[card] -= size
                    self.resident_on[card] += size
                    self.resident_bytes += size
                else:
                    self.streamed_bytes += size
                self._wrap(unit, resident, card)
                self.units[id(unit)].size = size
            self.order.extend(id(u) for u in found)
            self._watch_steps()
            return self

    def attach_trainer(self, trainer) -> "Offload":
        """A night's (or an infancy's) trainer attached (``trainer_models``), and ``trainer.offload``
        set, so that growth on it (``brain/growth/ops.py``) brings what it adds to the card at
        once (``refresh``). Returns itself."""
        for model in trainer_models(trainer):
            self.attach(model)
        trainer.offload = self
        return self

    def refresh(self) -> "Offload":
        """The units of the models attached, as they are now: a layer growth added is attached
        (resident where its card has room, else streamed), one it took away let go (its room
        given back), and one whose size changed (a feed-forward widened) counted at its new
        size. Returns itself."""
        with self._lock:
            present = {id(u) for model in self.models for u in units_of(model)}
            for key in [k for k in self.units if k not in present]:
                self._release(self.units.pop(key))
                self.order.remove(key)
            for entry in self.units.values():
                size = unit_bytes(entry.module, self.compute_dtype)
                if size != entry.size:
                    self._count(entry, size - entry.size)
                    entry.size = size
            for model in list(self.models):
                self.attach(model)
        return self

    def _count(self, entry: _Unit, change: int) -> None:
        """``change`` bytes more (or fewer) for ``entry``, where it is counted: resident on its card,
        or streamed."""
        if entry.resident:
            self.resident_on[entry.card] += change
            self.resident_bytes += change
        else:
            self.streamed_bytes += change

    def _release(self, entry: _Unit) -> None:
        """One unit let go: its own forward back, its copies on the card and the host dropped, its
        bytes no longer counted."""
        entry.module.__dict__.pop("forward", None)
        entry.on_card.clear()
        entry.shadow.clear()
        entry.ready = None
        if self._pending is entry:
            self._pending = None
        self._count(entry, -entry.size)

    def _watch_steps(self) -> None:
        """See every optimizer step from now on (``torch.optim``'s global step hook, held by a
        weak reference: it never keeps this offload alive), so that ``_stepped`` marks the
        masters it moved."""
        if self._step_hook is not None:
            return
        from torch.optim.optimizer import register_optimizer_step_post_hook

        mine = weakref.ref(self)

        def stepped(optimizer, args, kwargs) -> None:
            offload = mine()
            if offload is not None:
                offload._stepped(optimizer)

        self._step_hook = register_optimizer_step_post_hook(stepped)

    def _stepped(self, optimizer) -> None:
        """After ``optimizer`` stepped: the version counter of each master of ours it holds moves
        (``torch.autograd.graph.increment_version``), so every copy of it is made again
        (``_stamp``). torch's own AdamW moves them itself; a fused one (``fused=True``: its
        kernel writes the weights in place without a word to autograd) does not, and the card
        would have gone on computing the weights as they were before the step."""
        with self._lock:
            ours = {id(t) for entry in self.units.values() for t in entry.module.parameters()}
        moved = [p for group in optimizer.param_groups for p in group["params"] if id(p) in ours]
        if moved:
            torch.autograd.graph.increment_version(moved)

    def retarget(self, devices, models: Sequence[nn.Module], rows: Optional[int] = None) -> "Offload":
        """Every unit let go, then ``models`` attached again on ``devices`` (the night's cards and
        the day's are not the same: the world's card is the brain's while every being sleeps),
        for steps of ``rows`` rows (``rows``: a night's; None by day). Returns itself."""
        self.detach()
        listed = devices if isinstance(devices, (list, tuple)) else [devices]
        self.devices = [torch.device(d) for d in listed]
        self.device = self.devices[0]
        self.rows = None if rows is None else int(rows)
        self.resident_on = [0.0] * len(self.devices)
        self.reserved_on = [0.0] * len(self.devices)
        self.working_on = [0.0] * len(self.devices)
        self._sides = {str(d): _cuda_side(d) for d in self.devices}
        for model in models:
            self.attach(model)
        return self

    def detach(self) -> None:
        """Every unit's own forward back, and the copies on the card and the host let go."""
        with self._lock:
            for entry in self.units.values():
                entry.module.__dict__.pop("forward", None)
                entry.on_card.clear()
                entry.shadow.clear()
                entry.ready = None
            self.units.clear()
            self.order.clear()
            self.models.clear()
            self._after.clear()
            self._last, self._pending = None, None
            self.resident_bytes = self.streamed_bytes = 0
            self.resident_on = [0.0] * len(self.devices)
            self.reserved_on = [0.0] * len(self.devices)
            self.working_on = [0.0] * len(self.devices)
            self.head_card = None
            self._budgets = None                       # measured again at the next attach
            if self._step_hook is not None:
                self._step_hook.remove()
                self._step_hook = None
        if any(d.type == "cuda" for d in self.devices):
            torch.cuda.empty_cache()

    def _wrap(self, unit: nn.Module, resident: bool, card: int = 0) -> None:
        """Install the wrapper on one unit, as an instance attribute (its class is untouched), to
        compute on card ``card`` of the list. The wrapper is a method bound to the unit, so a
        copy of it (``copy.deepcopy``: growth's new workspace layer is a copy of the last one,
        ``ops.identity_block``) gets one bound to the copy, which is not attached and computes
        itself as its class does, on the CPU, until ``attach`` takes it; a wrapper that knew only
        the unit it was made for would have the copy compute that unit, and send it the
        copy's gradients."""
        own = unit.forward
        if getattr(getattr(own, "__func__", None), "offload_wrapper", False):
            own = types.MethodType(type(unit).forward, unit)    # a copy carries a wrapper: its class's
        entry = _Unit(module=unit, forward=own, resident=resident, device=self.devices[card], card=card)
        self.units[id(unit)] = entry
        offload = self

        def forward(module, *args, **kwargs):
            """The unit, computed on the card (``Offload.run``); a copy of it, as its class computes it."""
            mine = offload.units.get(id(module))
            if mine is None or mine.module is not module:
                return type(module).forward(module, *args, **kwargs)
            return offload.run(mine, args, kwargs)

        forward.offload_wrapper = True
        unit.forward = types.MethodType(forward, unit)

    # ---------------------------------------------------------------- running
    @staticmethod
    def _tensors(unit: nn.Module) -> Dict[str, torch.Tensor]:
        """The unit's parameters and buffers by name, a shared one under each of its names."""
        out: Dict[str, torch.Tensor] = {}
        for name, tensor in list(unit.named_parameters(remove_duplicate=False)) + list(
                unit.named_buffers(remove_duplicate=False)):
            out[name] = tensor
        return out

    def _shadow(self, entry: _Unit, name: str, master: torch.Tensor) -> torch.Tensor:
        """The host copy a streamed tensor crosses from: in ``stream_dtype`` (pinned on a CUDA
        machine), made again when its master changed; the master itself where nothing needs
        converting or pinning."""
        dtype = self.stream_dtype if (self.stream_dtype is not None and master.is_floating_point()) else master.dtype
        side = self._sides.get(str(entry.device))
        if dtype == master.dtype and (side is None or master.is_pinned()):
            return master.detach()
        kept = entry.shadow.get(name)
        if kept is not None and kept[1] == _stamp(master):
            return kept[0]
        copy = master.detach().to(dtype)
        if side is not None:
            copy = copy.pin_memory()
        entry.shadow[name] = (copy, _stamp(master))
        return copy

    def _upload(self, entry: _Unit, name: str, master: torch.Tensor) -> torch.Tensor:
        """``master`` on the card in the compute dtype: a resident copy, kept while its master
        is unchanged; a streamed one copied now from its shadow."""
        floating = master.is_floating_point()
        if entry.resident:
            kept = entry.on_card.get(name)
            if kept is not None and kept[1] == _stamp(master):
                return kept[0]
            copy = master.detach().to(entry.device, self.compute_dtype if floating else master.dtype)
            if copy.numel() and copy.data_ptr() == master.data_ptr():
                copy = copy.clone()                  # a CPU "device": a copy all the same
            entry.on_card[name] = (copy, _stamp(master))
            self.fetched_bytes += copy.numel() * copy.element_size()
            return copy
        source = self._shadow(entry, name, master)
        copy = source.to(entry.device, non_blocking=True)
        self.fetched_bytes += copy.numel() * copy.element_size()
        return copy.to(self.compute_dtype) if floating else copy

    def fetch(self, entry: _Unit) -> Dict[str, torch.Tensor]:
        """The unit's tensors on the card, each tied to its master for gradients when one is
        wanted (a prefetched set is taken when it is still current)."""
        masters = self._tensors(entry.module)
        ready = self._take_prefetched(entry, masters)
        out = {}
        for name, master in masters.items():
            copy = ready.get(name)
            if copy is None:
                copy = self._upload(entry, name, master)
            if torch.is_grad_enabled() and isinstance(master, nn.Parameter) and master.requires_grad:
                copy = _Ship.apply(master, copy, self)
            out[name] = copy
        return out

    def run(self, entry: _Unit, args: Sequence, kwargs: dict):
        """One call of a unit: its weights fetched, the next unit's prefetched meanwhile, its
        inputs to the card, its own forward there (``torch.func.functional_call``), its
        outputs back to the host in the dtype its input came in."""
        if entry.inside:                                  # functional_call calling back in
            return entry.forward(*args, **kwargs)
        dtype = next((a.dtype for a in args if torch.is_tensor(a) and a.is_floating_point()), None)
        with self._lock:
            self._forget_failed()                        # their room on the card, before this call takes it
            if self._last is not None and self._last != id(entry.module):
                self._after[self._last] = id(entry.module)
            self._last = id(entry.module)
            weights = self.fetch(entry)
            self._prefetch(self._next(entry))
        moved_args = _move(tuple(args), entry.device, self.compute_dtype)
        moved_kwargs = _move(dict(kwargs), entry.device, self.compute_dtype)
        entry.inside = True
        try:
            out = torch.func.functional_call(entry.module, weights, moved_args, moved_kwargs)
        finally:
            entry.inside = False
        return _move(out, self.host, dtype)

    def _next(self, entry: _Unit) -> Optional[_Unit]:
        """The unit called after this one the last time it ran (learned as the brain runs);
        before that, the next in the model's order; None after the last."""
        key = id(entry.module)
        if key in self._after:
            return self.units.get(self._after[key])
        if key not in self.order:
            return None
        index = self.order.index(key)
        return self.units.get(self.order[index + 1]) if index + 1 < len(self.order) else None

    def _prefetch(self, entry: Optional[_Unit]) -> None:
        """Start copying a streamed unit's weights to the card on the side stream, so they
        cross while this unit computes (CUDA only: on a CPU nothing would overlap)."""
        side = self._sides.get(str(entry.device)) if entry is not None else None
        if side is None or entry is None or entry.resident or entry.ready is not None:
            return
        if self._pending is not None and self._pending is not entry:
            self._pending.ready = None               # one set in flight at most: the guess was wrong
        stream, event_type = side
        copies = {}
        with torch.cuda.stream(stream):
            for name, master in self._tensors(entry.module).items():
                copies[name] = (self._shadow(entry, name, master).to(entry.device, non_blocking=True),
                                _stamp(master))
            event = event_type()
            event.record(stream)
        entry.ready = {"copies": copies, "event": event}
        self._pending = entry

    def _take_prefetched(self, entry: _Unit, masters: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """The prefetched set for this unit, waited for and upcast, when none of its masters
        changed since; else empty (they are copied again)."""
        ready, entry.ready = entry.ready, None
        if self._pending is entry:
            self._pending = None
        if not ready:
            return {}
        current = torch.cuda.current_stream(entry.device)
        current.wait_event(ready["event"])
        out = {}
        for name, (copy, version) in ready["copies"].items():
            master = masters.get(name)
            if master is None or _stamp(master) != version:
                return {}
            copy.record_stream(current)
            self.fetched_bytes += copy.numel() * copy.element_size()
            out[name] = copy.to(self.compute_dtype) if copy.is_floating_point() else copy
        return out

    # ---------------------------------------------------------------- gradients
    def keep(self, master: torch.Tensor, grad: torch.Tensor) -> bool:
        """Add ``grad`` (a layer's gradient from one of its calls) to its master's sum on the card,
        sent home once when this backward pass ends (``_flush``, queued on autograd's engine): a
        step's windows each call a layer, and its gradient crosses once, not once a window.
        False where the card has no room for one more sum (``grad_budget``), or ``accumulate`` is
        off: it goes home now."""
        if not self.accumulate:
            return False
        with self._lock:
            self._forget_failed()
            kept = self._kept.get(id(master))
            if kept is None:
                size = grad.numel() * grad.element_size()
                if size > self._grad_room(grad.device):
                    return False
                self._kept[id(master)] = [master, grad.detach().clone()]
                self._kept_bytes += size
                self._kept_on[str(grad.device)] = self._kept_on.get(str(grad.device), 0.0) + size
            else:
                kept[1].add_(grad.detach())
            if not self._flush_queued:
                flush = _Flush(self)
                torch.autograd.Variable._execution_engine.queue_callback(flush)
                self._flush_ref = weakref.ref(flush)
                self._flush_queued = True
            return True

    def _forget_failed(self) -> None:
        """Let go of the sums kept for a backward pass that never reached its end (it raised: a
        card out of memory, an error a night's phase caught and went on from). Autograd's engine
        drops such a pass's callbacks uncalled, so they would never have gone home, and while its
        flush counted as queued no later pass would have queued its own: every layer on the card
        would have stopped learning. Seen by the flush being gone (``_Flush``); the plain path's
        partial gradients of such a pass are cleared by the next step's ``zero_grad`` as well."""
        if self._flush_queued and (self._flush_ref is None or self._flush_ref() is None):
            self._kept, self._kept_bytes, self._flush_queued, self._flush_ref = {}, 0, False, None
            self._kept_on = {}

    def _grad_room(self, device: Optional[torch.device] = None) -> float:
        """Bytes one more gradient kept on ``device`` (a card of ours) may take now: within
        ``grad_budget`` less what is kept already, else what that card has free less its working
        memory (``WORKING_BYTES``, and on the trained head's card that head's chunk gradients,
        ``working_on``: kept sums never take what a step's backward still needs there; a CPU
        "device": unbounded), and on a card another part declared it needs (``reserve``) never
        past what the brain may take of it (``cap_bytes``)."""
        if self.grad_budget is not None:
            return self.grad_budget - self._kept_bytes
        device = self.device if device is None else torch.device(device)
        card = next((i for i, d in enumerate(self.devices) if str(d) == str(device)), 0)
        room = self.free_bytes(device) - WORKING_BYTES - self.working_on[card]
        # On a card another part declared it needs (``reserve``): within what the brain may take.
        room = min(room, self.cap_bytes(card) - WORKING_BYTES - self.resident_on[card]
                   - self.reserved_on[card] - self._kept_on.get(str(device), 0.0))
        return max(room, 0.0)

    def _flush(self) -> None:
        """At the end of the backward pass: each gradient kept on the card goes home once, added to
        its master's ``.grad`` (where the host's own part of the graph, the tied lexicon's reading,
        already put its share)."""
        with self._lock:
            kept, self._kept, self._kept_bytes, self._flush_queued = self._kept, {}, 0, False
            self._kept_on = {}
        for master, grad in kept.values():
            self.count_home(grad)
            home = grad.to(device=master.device, dtype=master.dtype)
            if master.grad is None:
                master.grad = home
            else:
                master.grad.add_(home)

    def count_home(self, grad: torch.Tensor) -> None:
        """Count one gradient tensor sent home (``grads_home``, ``grad_bytes_home``)."""
        self.grads_home += 1
        self.grad_bytes_home += grad.numel() * grad.element_size()

    # ---------------------------------------------------------------- saying it
    def describe(self) -> str:
        """Where the units compute, in words: on each card how many are resident, how many are
        streamed, their GB."""
        crossing = {torch.bfloat16: "bf16", torch.float16: "fp16", None: "fp32"}.get(self.stream_dtype, "fp32")
        cards = []
        for index, device in enumerate(self.devices):
            mine = [e for e in self.units.values() if e.card == index]
            resident = sum(1 for e in mine if e.resident)
            cards.append(f"{device}: {resident} layers resident ({self.resident_on[index] / 1e9:.1f} GB)"
                         + (f", {len(mine) - resident} streamed" if len(mine) > resident else ""))
        training = ("" if self.head_card is None else
                    f"; {self.reserved_on[self.head_card] / 1e9:.1f} GB of {self.devices[self.head_card]} kept for "
                    f"training its language head at {self.rows} rows")
        return (f"offload to {'; '.join(cards)} ({self.streamed_bytes / 1e9:.1f} GB streamed in fp32, crossing in "
                f"{crossing}); computed in fp32 there, the rest of the brain on the CPU{training}")


class _Flush:
    """The end of one backward pass for an ``Offload`` (``keep``): autograd's engine calls it when
    the pass ends, and lets go of it uncalled when the pass raised (then ``_forget_failed`` finds
    it gone, by a weak reference)."""

    __slots__ = ("offload", "__weakref__")

    def __init__(self, offload: "Offload"):
        self.offload = offload

    def __call__(self) -> None:
        self.offload._flush()


def _cuda_side(device: torch.device):
    """``(copy stream, Event class)`` on a CUDA device, else None: the only CUDA-specific part."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return torch.cuda.Stream(device), torch.cuda.Event


def attach(models: Iterable[nn.Module], device, **options) -> Offload:
    """One ``Offload`` to ``device`` over ``models`` (the living brain, then the night
    trainer's), resident while its budget lasts."""
    offload = Offload(device, **options)
    for model in models:
        offload.attach(model)
    return offload
