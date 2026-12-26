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
  counter moves when the optimizer steps), so a day pays nothing for it;
* **partial nights, growth, checkpoints** are untouched: a frozen layer's weights take no
  gradient; a layer grown later runs on the CPU, correctly, until ``attach`` is called
  again; nothing about the offload is saved.

On a CPU "device" (the tests, and this repository's machine, which has no GPU) the same
code runs with the CPU as both host and card: fetching is a copy, and the results are the
plain path's (bit-identical streaming in fp32, within bf16 rounding streaming in bf16). The
CUDA-only parts (``_cuda_side``: pinned copies, a copy stream, events) are small and
guarded. What was measured where: ``brain/growth/speed.py``, docs/first-deployment.md.
"""

from __future__ import annotations

import threading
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


def unit_bytes(unit: nn.Module, dtype: torch.dtype = torch.float32) -> int:
    """What a unit's weights and buffers take on the card in ``dtype`` (fp32: they compute in it)."""
    size = torch.tensor([], dtype=dtype).element_size()
    tensors = {id(t): t for t in list(unit.parameters()) + list(unit.buffers())}
    return sum(t.numel() for t in tensors.values()) * size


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
        """The gradient kept on the card until the backward pass ends (``Offload.keep``), or
        moved to the master's device and dtype now; none for the copy or the sink."""
        sink, master = ctx.sink, ctx.master
        if sink is not None and sink.keep(master, grad):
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
    """One unit's state: its own forward, whether it is resident, its host copies for
    streaming (``shadow``: by tensor name, with the master's version they were made at), its
    copies kept on the card (``on_card``), a prefetched set, and whether it is running."""

    module: nn.Module
    forward: object
    resident: bool
    shadow: Dict[str, tuple] = field(default_factory=dict)
    on_card: Dict[str, tuple] = field(default_factory=dict)
    ready: Optional[dict] = None
    inside: bool = False


class Offload:
    """Moves the units' arithmetic of one or more models to ``device`` (the module docstring
    says how). ``budget``: bytes of the card resident units may take (default: its free memory
    x ``CARD_SHARE`` less ``WORKING_BYTES`` and two buffers of the largest layer);
    ``stream_dtype``: the dtype streamed units cross in (None: their own), always computed in
    ``compute_dtype`` on the card; ``host``: where the masters live (the CPU); ``accumulate``:
    gradients summed on the card over a backward pass and sent home once (``keep``), within
    ``grad_budget`` bytes (None: what the card has free)."""

    def __init__(self, device, budget: Optional[float] = None,
                 stream_dtype: Optional[torch.dtype] = torch.bfloat16,
                 compute_dtype: torch.dtype = torch.float32, host="cpu", accumulate: bool = True,
                 grad_budget: Optional[float] = None):
        self.device = torch.device(device)
        self.host = torch.device(host)
        self.stream_dtype = stream_dtype
        self.compute_dtype = compute_dtype
        self.budget = None if budget is None else float(budget)
        self.units: Dict[int, _Unit] = {}
        self.order: List[int] = []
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
        self._flush_queued = False
        self._lock = threading.RLock()
        self._side = _cuda_side(self.device)

    # ---------------------------------------------------------------- attaching
    def free_bytes(self) -> float:
        """The card's free memory in bytes (a CPU "device": unbounded)."""
        if self.device.type == "cuda":
            return float(torch.cuda.mem_get_info(self.device)[0])
        return float("inf")

    def _room(self, largest: int) -> float:
        """Bytes resident units may still take: the given budget, else the card's free memory
        times ``CARD_SHARE`` less the working allowance and two buffers of the largest layer
        (what streams: the head is resident first); less what is resident already."""
        if self.budget is not None:
            return self.budget - self.resident_bytes
        return max(self.free_bytes() * CARD_SHARE - WORKING_BYTES - 2 * largest, 0.0)

    def attach(self, model: nn.Module) -> "Offload":
        """Wrap the forward of every unit of ``model`` not yet wrapped (``units_of``): resident
        while the budget lasts, the head first, then in the model's order; streamed after.
        Call again after the brain grew (a new layer runs on the CPU until then). Returns
        itself."""
        with self._lock:
            found = [u for u in units_of(model) if id(u) not in self.units]
            if not found:
                return self
            heads = [u for u in found if isinstance(u, nn.Linear)]
            ordered = heads + [u for u in found if not isinstance(u, nn.Linear)]
            layers = [unit_bytes(u, self.compute_dtype) for u in found if not isinstance(u, nn.Linear)]
            room = self._room(max(layers or [0]))
            for unit in ordered:
                size = unit_bytes(unit, self.compute_dtype)
                resident = size <= room
                if resident:
                    room -= size
                    self.resident_bytes += size
                else:
                    self.streamed_bytes += size
                self._wrap(unit, resident)
            self.order.extend(id(u) for u in found)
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
            self._after.clear()
            self._last, self._pending = None, None
            self.resident_bytes = self.streamed_bytes = 0
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _wrap(self, unit: nn.Module, resident: bool) -> None:
        """Install the wrapper on one unit, as an instance attribute (its class is untouched)."""
        entry = _Unit(module=unit, forward=unit.forward, resident=resident)
        self.units[id(unit)] = entry
        offload = self

        def forward(*args, **kwargs):
            """The unit, computed on the card (``Offload.run``)."""
            return offload.run(entry, args, kwargs)

        unit.forward = forward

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
        if dtype == master.dtype and (self._side is None or master.is_pinned()):
            return master.detach()
        kept = entry.shadow.get(name)
        if kept is not None and kept[1] == master._version:
            return kept[0]
        copy = master.detach().to(dtype)
        if self._side is not None:
            copy = copy.pin_memory()
        entry.shadow[name] = (copy, master._version)
        return copy

    def _upload(self, entry: _Unit, name: str, master: torch.Tensor) -> torch.Tensor:
        """``master`` on the card in the compute dtype: a resident copy, kept while its master
        is unchanged; a streamed one copied now from its shadow."""
        floating = master.is_floating_point()
        if entry.resident:
            kept = entry.on_card.get(name)
            if kept is not None and kept[1] == master._version:
                return kept[0]
            copy = master.detach().to(self.device, self.compute_dtype if floating else master.dtype)
            if copy is master:                       # a CPU "device": a copy all the same
                copy = master.detach().clone()
            entry.on_card[name] = (copy, master._version)
            self.fetched_bytes += copy.numel() * copy.element_size()
            return copy
        source = self._shadow(entry, name, master)
        copy = source.to(self.device, non_blocking=True)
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
            if self._last is not None and self._last != id(entry.module):
                self._after[self._last] = id(entry.module)
            self._last = id(entry.module)
            weights = self.fetch(entry)
            self._prefetch(self._next(entry))
        moved_args = _move(tuple(args), self.device, self.compute_dtype)
        moved_kwargs = _move(dict(kwargs), self.device, self.compute_dtype)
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
        if self._side is None or entry is None or entry.resident or entry.ready is not None:
            return
        if self._pending is not None and self._pending is not entry:
            self._pending.ready = None               # one set in flight at most: the guess was wrong
        stream, event_type = self._side
        copies = {}
        with torch.cuda.stream(stream):
            for name, master in self._tensors(entry.module).items():
                copies[name] = (self._shadow(entry, name, master).to(self.device, non_blocking=True),
                                master._version)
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
        current = torch.cuda.current_stream(self.device)
        current.wait_event(ready["event"])
        out = {}
        for name, (copy, version) in ready["copies"].items():
            master = masters.get(name)
            if master is None or master._version != version:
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
            kept = self._kept.get(id(master))
            if kept is None:
                size = grad.numel() * grad.element_size()
                if self._kept_bytes + size > self._grad_room():
                    return False
                self._kept[id(master)] = [master, grad.detach().clone()]
                self._kept_bytes += size
            else:
                kept[1].add_(grad.detach())
            if not self._flush_queued:
                torch.autograd.Variable._execution_engine.queue_callback(self._flush)
                self._flush_queued = True
            return True

    def _grad_room(self) -> float:
        """Bytes the gradients kept on the card may take: ``grad_budget``, else what the card has
        free less ``WORKING_BYTES`` (a CPU "device": unbounded)."""
        if self.grad_budget is not None:
            return self.grad_budget
        return max(self.free_bytes() - WORKING_BYTES, 0.0) + self._kept_bytes

    def _flush(self) -> None:
        """At the end of the backward pass: each gradient kept on the card goes home once, added to
        its master's ``.grad`` (where the host's own part of the graph, the tied lexicon's reading,
        already put its share)."""
        with self._lock:
            kept, self._kept, self._kept_bytes, self._flush_queued = self._kept, {}, 0, False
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
        """Where the units compute, in words: how many are resident and streamed, their GB."""
        resident = sum(1 for e in self.units.values() if e.resident)
        streamed = len(self.units) - resident
        crossing = {torch.bfloat16: "bf16", torch.float16: "fp16", None: "fp32"}.get(self.stream_dtype, "fp32")
        return (f"offload to {self.device}: {resident} layers resident ({self.resident_bytes / 1e9:.1f} GB), "
                f"{streamed} streamed ({self.streamed_bytes / 1e9:.1f} GB in fp32, crossing in {crossing}); "
                f"computed in fp32 there, the rest of the brain on the CPU")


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
