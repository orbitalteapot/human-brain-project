"""One brain across a machine's cards, in one process: every part on its card, tensors moved at the
boundaries.

``brain/growth/stages.py`` decides where each part of the brain goes (``DeviceMap``: a module path's
card); this puts it there and keeps it there. Model parallel, not a pipeline: a moment passes the
cards in turn, and the brain computes exactly what it computes on one card.

**Placing** (``Placement.install``). Each module of the brain gets its card's label (the longest
path the map names that it is under; the life's card otherwise), its parameters and buffers are
moved there (``nn.Module._apply`` on that module alone: a parameter stays the same object, so an
optimizer keeps it), and the modules a call can reach from another card get a placed class: a
subclass of their own made once per class (``placed_class``) whose methods move what they are given
to the module's card, run the class's own method, and move what it returns back to the card of the
code that called it. A call inside a module on the same card moves nothing. A stack of layers whose
layers are on several cards is **spanning**: a layer's output stays on its card for the next layer
(one crossing at each card boundary, not two a layer), and the stack's output goes back to its
caller. Every move goes through ``Placement.move`` (counted, by card pair and bytes: ``crossings``;
a test's ``mover`` sees each one).

**It stays where the map put it.** ``model.to(device=..., dtype=...)`` (the trainer's, the slow
copy's) changes the dtype and keeps each placed module on its card (the placed class's ``_apply``):
the brain is never whole on the first card, even while a trainer is being made of it. A placed
module copied (the slow copy is a deep copy of the regions) is placed as its original is: its class,
its label and the placement come with it. ``adopt`` gives the placement the trainer's slow copy and
moves the optimizer's state to where each parameter is.

**After growth** (``refresh``, called by ``brain/growth/ops.py`` after each growth, its settling and
its undoing; ``recut`` with a new map): a grown layer or part takes its card from the map (a layer
appended to a stack is a copy of the last: its card, until it is cut again), everything is moved
where the map says with its slow copy and its optimizer moments, and nothing about what the brain
computes changes.

**Saved as one brain.** Parameters keep their names; a checkpoint is the one-card checkpoint, its
tensors wherever they were, and a trainer with a placement loads it mapped (``map_location="cpu"``,
``mmap``), so no card ever holds the whole of it.

The being cannot reach any of this (``brain/guard/selfchange.py`` protects ``brain/regionparallel/``).
"""

from __future__ import annotations

import threading
import types
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from ..growth.stages import DeviceMap

#: Methods a placed class leaves as its class has them (nn.Module's own protocol, and methods that
#: are handed whole state dicts or are called by torch itself).
SKIP = frozenset({"__init__", "__repr__", "__setstate__", "__getstate__", "__setattr__", "__getattr__",
                  "__delattr__", "__dir__", "__call__", "extra_repr", "state_dict", "load_state_dict",
                  "named_parameters", "parameters", "named_buffers", "buffers", "named_modules", "modules",
                  "children", "named_children", "train", "eval", "to", "cuda", "cpu", "type", "float", "half",
                  "double", "bfloat16", "zero_grad", "requires_grad_", "apply", "register_buffer",
                  "register_parameter", "add_module", "get_submodule", "get_parameter", "get_buffer",
                  "reset_parameters", "share_memory"})
#: Private methods that code outside a module calls (each moves as a public one does).
ALSO = frozenset({"forward"})
#: A method whose result is left where it was made in part: (class name, method) -> the positions of
#: its result that stay (a stack's caches stay on the cards of the layers that keep them).
KEEP_IN_PLACE = {("HybridStack", "run"): (1,)}


class Span:
    """The context inside a spanning stack: where the last layer left its output (``label``)."""

    __slots__ = ("label",)

    def __init__(self, label: str):
        self.label = label


_PLACED: Dict[type, type] = {}


def _wrapped(placed: type, name: str):
    """The method ``name`` of placed class ``placed``: the module's own, with its inputs moved to its
    card and its result to the caller's (``Placement.call``)."""

    def method(self, *args, **kwargs):
        place = self.__dict__.get("_hbp_place")
        own = getattr(super(placed, self), name)
        if place is None:
            return own(*args, **kwargs)
        return place.call(self, own, name, args, kwargs)

    method.__name__ = name
    method.__qualname__ = f"{placed.__qualname__}.{name}"
    return method


def _pinned_apply(placed: type):
    """``_apply`` for placed class ``placed``: what a conversion makes of each tensor (a dtype, a
    device) lands on the module's own card all the same."""

    def _apply(self, fn, recurse=True):
        place = self.__dict__.get("_hbp_place")
        if place is None:
            return super(placed, self)._apply(fn, recurse)
        device = place.device_of(self.__dict__.get("_hbp_label", place.home))
        inner = getattr(fn, "_hbp_inner", fn)

        def pinned(tensor):
            if device is None:
                # On a core shard: its tensors here are hollow (meta) and keep only their dtype.
                return tensor if tensor.device.type != "meta" else inner(tensor).to("meta")
            out = inner(tensor)
            return out.to(device) if torch.is_tensor(out) and out.device != device else out

        pinned._hbp_inner = inner
        return super(placed, self)._apply(pinned, recurse)

    return _apply


def placed_class(cls: type) -> type:
    """The placed subclass of ``cls`` (made once): every method its own classes define (not
    ``nn.Module``'s, not ``SKIP``, private ones only in ``ALSO``) moving as ``Placement.call`` says,
    and ``_apply`` pinned to the module's card. The same name, so it reads as its class does."""
    if getattr(cls, "_hbp_original", None) is not None:
        return cls
    if cls in _PLACED:
        return _PLACED[cls]
    placed = type(cls.__name__, (cls,), {"_hbp_original": cls, "__module__": cls.__module__,
                                         "__qualname__": cls.__qualname__})
    names = set()
    for klass in cls.__mro__:
        if klass is nn.Module or klass is object or not issubclass(klass, nn.Module):
            continue
        for name, value in vars(klass).items():
            if not isinstance(value, types.FunctionType) or name in SKIP:
                continue
            if name.startswith("_") and name not in ALSO:
                continue
            names.add(name)
    for name in names:
        setattr(placed, name, _wrapped(placed, name))
    placed._apply = _pinned_apply(placed)
    _PLACED[cls] = placed
    return placed


def original_class(module: nn.Module) -> type:
    """The class a module had before it was placed (its own class when it was not)."""
    return getattr(type(module), "_hbp_original", None) or type(module)


def _spanning(module: nn.Module) -> bool:
    """Whether ``module`` is a stack of layers (``CorticalEncoder``, ``HybridStack``)."""
    from ..nn import CorticalEncoder, HybridStack

    return isinstance(module, (CorticalEncoder, HybridStack))


def default_mover(tensor: torch.Tensor, device: torch.device, source: str, destination: str) -> torch.Tensor:
    """A tensor to ``device`` (nothing when it is there)."""
    return tensor if tensor.device == device else tensor.to(device)


class Placement:
    """A ``DeviceMap`` installed on a brain (and its slow copy): the moves at the boundaries, counted.

    ``mover(tensor, device, source, destination)``: how a tensor crosses (``default_mover``; a test
    counts with its own); ``devices``: each label's torch device (the map's own by default)."""

    def __init__(self, devmap: DeviceMap, mover: Optional[Callable] = None,
                 devices: Optional[Dict[str, torch.device]] = None, log: Callable[[str], None] = print):
        self.map = devmap
        self.mover = mover or default_mover
        self.log = log
        self._devices = {label: torch.device(d) for label, d in (devices or {}).items()}
        self._local = threading.local()
        self.roots: List[Tuple[nn.Module, Callable[[str], str]]] = []
        self.trainers: List[object] = []
        #: How the map is made again after growth (``ops.recut``): a function of the trainer giving a
        #: new ``DeviceMap``, set by whoever placed it (the night: from its budget); None keeps the map.
        self.replan: Optional[Callable[[object], DeviceMap]] = None
        #: The parts on core shards (``remote.RemoteParts``), when the map puts any on another machine.
        self.remote = None
        #: Crossings by (from label, to label): [tensors, bytes].
        self.crossings: Dict[Tuple[str, str], List[int]] = {}

    def __deepcopy__(self, memo):
        """A placed module copied keeps this placement: the copy is placed as its original is."""
        return self

    # -------------------------------------------------------------- where
    @property
    def home(self) -> str:
        """The life's card: where the brain's glue runs and every call starts."""
        return self.map.home

    def device_of(self, label: str) -> Optional[torch.device]:
        """The torch device of a label; None for a core shard's card (``rank:N``: ``remote.py`` holds what
        is there, and nothing of it is moved here)."""
        if label not in self._devices:
            device = str(self.map.devices.get(label, label))
            self._devices[label] = None if device.startswith("rank:") else torch.device(device)
        return self._devices[label]

    def _stack(self) -> list:
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = self._local.stack = []
        return stack

    # -------------------------------------------------------------- moving
    def move(self, value, destination: str, source: str, keep: Iterable[int] = ()):
        """``value`` (tensors in tuples, lists and dicts, as deep as they go) moved from card ``source``
        to ``destination``, each tensor counted when the cards differ; positions ``keep`` of a tuple
        result left where they are."""
        device = self.device_of(destination)
        kept = set(keep)

        if device is None:
            return value                                  # a core shard's: remote.py sends it

        def one(item, top: bool = False):
            if torch.is_tensor(item):
                if source != destination:
                    entry = self.crossings.setdefault((source, destination), [0, 0])
                    entry[0] += 1
                    entry[1] += item.numel() * item.element_size()
                    return self.mover(item, device, source, destination)
                return item if item.device == device else item.to(device)
            if isinstance(item, tuple):
                values = [v if top and i in kept else one(v) for i, v in enumerate(item)]
                return type(item)(*values) if hasattr(item, "_fields") else tuple(values)
            if isinstance(item, list):
                return [one(v) for v in item]
            if isinstance(item, dict):
                return type(item)((k, one(v)) for k, v in item.items()) if type(item) is not dict \
                    else {k: one(v) for k, v in item.items()}
            return item

        return one(value, top=True)

    def call(self, module: nn.Module, own, name: str, args, kwargs):
        """A placed module's method ``name`` (``own``, bound) called from the card the caller runs on:
        its inputs moved to the module's card (a spanning stack's are moved by its layers), the method
        run with the module's card as the caller's for what it calls, its result moved back."""
        stack = self._stack()
        caller = stack[-1] if stack else self.home
        label = module.__dict__.get("_hbp_label", self.home)
        span = bool(module.__dict__.get("_hbp_span", False))
        source = caller.label if isinstance(caller, Span) else caller
        if "_hbp_remote" in module.__dict__:
            # On a core shard: the call goes over the link, and what it returns comes back to the
            # caller's card (inside a stack, to the life's: the next layer moves it on).
            back = self.home if isinstance(caller, Span) else caller
            device = self.device_of(back) or self.device_of(self.home)
            entry = self.crossings.setdefault((source, label), [0, 0])
            entry[0] += 1
            out = self.remote.call(module, name, args, kwargs, device)
            if isinstance(caller, Span):
                caller.label = self.home
            return out
        if not span:
            args, kwargs = self.move((args, kwargs), label, source)
        entry = Span(source) if span else label
        stack.append(entry)
        try:
            out = own(*args, **kwargs)
        finally:
            stack.pop()
        made = entry.label if span else label
        if isinstance(caller, Span):
            caller.label = made          # the next layer takes it from here
            return out
        keep = KEEP_IN_PLACE.get((original_class(module).__name__, name), ())
        return self.move(out, caller, made, keep)

    # -------------------------------------------------------------- installing
    def _carry_layers(self, root: nn.Module, translate: Callable[[str], str]) -> None:
        """A stack's layer the map does not name (one a growth appended) is on the card of the layer
        before it, until the map is made again: the map is told so."""
        for path, module in root.named_modules():
            known = self.map.stacks.get(translate(path))
            if not _spanning(module) or known is None:
                continue
            last = None
            for index in range(len(module.layers)):
                name = f"{translate(path)}.layers.{index}"
                if name in self.map.assign:
                    last = self.map.assign[name]
                elif last is not None and index >= known:
                    self.map.assign[name] = last

    def _roots(self) -> List[Tuple[nn.Module, Callable[[str], str]]]:
        """Every module tree placed: those installed by hand, and each adopted trainer's brain and slow
        copy as they are now (a trainer may make a new slow copy when it loads an old checkpoint)."""
        out = list(self.roots)
        for trainer in self.trainers:
            for root, translate in ((getattr(trainer, "model", None), _same),
                                    (getattr(trainer, "target", None), _target_path)):
                if isinstance(root, nn.Module) and all(r is not root for r, _ in out):
                    out.append((root, translate))
        return out

    def install(self, root: nn.Module, translate: Optional[Callable[[str], str]] = None,
                keep: bool = True) -> nn.Module:
        """Place ``root`` and every module under it as the map says (``translate``: a module path of
        ``root`` to the brain's path the map names: the slow copy's ``modules_.<region>`` is the brain's
        ``<region>``; ``keep``: remember it, to place it again after growth). Returns ``root``."""
        translate = translate or _same
        if keep and all(r is not root for r, _ in self._roots()):
            self.roots.append((root, translate))
        self._carry_layers(root, translate)
        labels: Dict[int, str] = {}
        modules: Dict[int, nn.Module] = {}
        for path, module in root.named_modules():
            labels[id(module)] = self.map.label(translate(path)) if path else self.home
            modules[id(module)] = module
        needs: set = {id(root)}
        for parent in modules.values():
            spans = _spanning(parent) and any(labels[id(m)] != labels[id(parent)] for m in parent.modules())
            for child_name, child in parent.named_children():
                if child is None:
                    continue
                # Off the life's card, or called from a module on another card (a shared one: the
                # lexicon): its methods move. A module off the life's card may be called from there
                # directly (a region's own layer, by the brain's glue), so every one does.
                if labels[id(child)] != labels[id(parent)] or labels[id(child)] != self.home:
                    needs.add(id(child))
                if spans:
                    needs.add(id(child))
                    if child_name == "layers":
                        needs.update(id(layer) for layer in child.children())
            if spans:
                needs.add(id(parent))
                parent.__dict__["_hbp_span"] = True
            elif "_hbp_span" in parent.__dict__:
                del parent.__dict__["_hbp_span"]
        for key, module in modules.items():
            label = labels[key]
            module.__dict__["_hbp_label"] = label
            module.__dict__["_hbp_place"] = self
            if key in needs:
                if isinstance(module, (nn.ModuleList, nn.ModuleDict)) and module is not root:
                    pass                                     # containers are not called
                elif getattr(type(module), "_hbp_original", None) is None:
                    module.__class__ = placed_class(type(module))
            elif getattr(type(module), "_hbp_original", None) is not None:
                module.__class__ = type(module)._hbp_original
            device = self.device_of(label)
            if device is not None:
                nn.Module._apply(module, lambda t, d=device: t if t.device == d else t.to(d), recurse=False)
        return root

    def adopt(self, trainer) -> "Placement":
        """A trainer made of a placed brain: its slow copy placed with it, the optimizer's state moved
        to each parameter's card, and the trainer told (``trainer.device_map``: ``refresh`` after growth,
        mapped loading)."""
        if all(t is not trainer for t in self.trainers):
            self.trainers.append(trainer)
        self.roots = [(r, t) for r, t in self.roots if r is not trainer.model]
        for root, translate in self._roots():
            self.install(root, translate, keep=False)
        self._follow_moments(trainer)
        trainer.device_map = self
        return self

    def _follow_moments(self, trainer) -> None:
        """Each optimizer moment on its parameter's card."""
        optimizer = getattr(trainer, "optimizer", None)
        if optimizer is None:
            return
        for param, state in optimizer.state.items():
            for key, value in list(state.items()):
                if torch.is_tensor(value) and value.dim() and value.device != param.device:
                    state[key] = value.to(param.device)

    def refresh(self) -> "Placement":
        """After growth (or any change of what modules there are): every root placed again by the map,
        each module, its slow copy and its moments where the map says."""
        for root, translate in self._roots():
            self.install(root, translate, keep=False)
        for trainer in self.trainers:
            self._follow_moments(trainer)
        return self

    def recut(self, devmap: DeviceMap) -> "Placement":
        """A new map (after growth, or a card added or taken away): whole modules and layers move to
        their new cards with their slow copy and moments; nothing about what is computed changes."""
        self.map = devmap
        self._devices = {k: v for k, v in self._devices.items() if k in devmap.devices or k == devmap.home}
        return self.refresh()

    def remove(self, device=None) -> None:
        """Take the placement off every root: each module's own class back, and, with ``device``, every
        tensor there (the brain on one device again)."""
        for root, _ in self._roots():
            for module in root.modules():
                if getattr(type(module), "_hbp_original", None) is not None:
                    module.__class__ = type(module)._hbp_original
                for key in ("_hbp_label", "_hbp_place", "_hbp_span"):
                    module.__dict__.pop(key, None)
            if device is not None:
                root.to(device)
        for trainer in self.trainers:
            if device is not None:
                self._follow_moments(trainer)
            if getattr(trainer, "device_map", None) is self:
                trainer.device_map = None
        self.roots, self.trainers = [], []

    # -------------------------------------------------------------- saying
    def where(self, root: nn.Module) -> Dict[str, str]:
        """Each parameter's card label, by name (what the map put where)."""
        out = {}
        for path, module in root.named_modules():
            label = module.__dict__.get("_hbp_label", self.home)
            for name, _ in module.named_parameters(recurse=False):
                out[f"{path}.{name}" if path else name] = label
        return out

    def held(self, root: nn.Module) -> Dict[str, int]:
        """Bytes of parameters and buffers on each card label."""
        out: Dict[str, int] = {}
        seen: set = set()
        for module in root.modules():
            label = module.__dict__.get("_hbp_label", self.home)
            for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
                if id(tensor) in seen:
                    continue
                seen.add(id(tensor))
                out[label] = out.get(label, 0) + tensor.numel() * tensor.element_size()
        return out

    def crossed(self) -> Dict[str, object]:
        """The crossings so far: tensors and bytes, in all and by card pair."""
        return {"tensors": sum(v[0] for v in self.crossings.values()),
                "bytes": sum(v[1] for v in self.crossings.values()),
                "pairs": {f"{a}->{b}": list(v) for (a, b), v in sorted(self.crossings.items())}}

    def describe(self) -> str:
        """Which card holds how much of the brain, in a line."""
        roots = [r for r, _ in self._roots()[:1]]
        held = self.held(roots[0]) if roots else {}
        return "the brain across " + ", ".join(
            f"{label} ({held.get(label, 0) / 1e9:.1f} GB, {self.map.devices.get(label, label)})"
            for label in self.map.labels)


def _same(path: str) -> str:
    """A brain's module path, as the map names it."""
    return path


def _target_path(path: str) -> str:
    """A slow copy's module path (``modules_.<region>...``) as the map names the brain's (``<region>...``)."""
    return path[len("modules_."):] if path.startswith("modules_.") else path


def place(model: nn.Module, devmap: DeviceMap, mover: Optional[Callable] = None,
          devices: Optional[Dict[str, torch.device]] = None, log: Callable[[str], None] = print) -> Placement:
    """Place ``model`` (a ``Brain``) as ``devmap`` says, before a trainer is made of it: its parts go to
    their cards from wherever they are, one module at a time (never the whole brain on one card)."""
    placement = Placement(devmap, mover=mover, devices=devices, log=log)
    placement.install(model)
    return placement


def placement_of(trainer) -> Optional[Placement]:
    """The placement a trainer's brain is installed with, or None."""
    found = getattr(trainer, "device_map", None)
    return found if isinstance(found, Placement) else None


# ------------------------------------------------------------------ the living brain by day
def day_map(cfg, cards, units=None, log: Callable[[str], None] = print) -> Optional[DeviceMap]:
    """The day's map on this machine's ``cards`` (``brain/growth/cards.py`` ``Card``s, the life's card
    first): None when the living brain, in its weights' dtype, fits its first card whole beside a fork
    for the daily battery and a moment's working memory (as every day did), or when there are not two
    cards that hold it; else the map that places it card by card across them (``stages.day``)."""
    from .. import hardware
    from ..growth import stages

    usable = [c for c in cards if c.trains]
    if len(usable) < 2:
        return None
    units = list(units) if units is not None else stages.inventory_of(cfg)
    weights = 2.0 if getattr(cfg, "param_dtype", "bf16") == "bf16" else 4.0
    need = stages.parameters(units) * weights * 2 * 1.05
    working = float(hardware.INFERENCE_GB) * stages.GB
    if need + working <= usable[0].free:
        return None
    rooms = [stages.Room(label=f"cuda:{c.index}", capacity=c.free, speed=c.tflops, machine=c.machine,
                         link=c.link if i else "") for i, c in enumerate(usable)]
    plan = stages.day(units, rooms, working, weights)
    if not plan.fits:
        log(f"[cards] the living brain does not fit this machine's cards by day ({plan.why}): it stays whole")
        return None
    return stages.device_map(plan, [r.label for r in rooms])


def living(cfg, device, devmap: Optional[DeviceMap] = None, log: Callable[[str], None] = print,
           devices: Optional[Dict[str, torch.device]] = None, mover: Optional[Callable] = None):
    """The living brain made for the day: whole on ``device`` in its weights' dtype, or, with a day's map
    (``day_map``), placed across the cards it names, one part at a time, never whole on one card
    (``devices``, ``mover``: as ``Placement`` takes them). Returns ``(model, placement)``; the placement
    is None when it is whole."""
    from ..brain import Brain

    model = Brain(cfg)
    if devmap is None:
        return model.to(device=device, dtype=cfg.torch_dtype), None
    placement = place(model, devmap, mover=mover, devices=devices, log=log)
    model.to(dtype=cfg.torch_dtype)                 # its parts stay on their cards
    log(f"[cards] by day: {placement.describe()}")
    return model, placement


def day_map_for(args, cfg, device, log: Callable[[str], None] = print) -> Optional[DeviceMap]:
    """The day's map for a life on ``device`` (``day_map``), when it spans this machine's cards
    (``--brain-cards``, ``cards.wanted``) and its card is a GPU; None otherwise."""
    from . import cards

    here = torch.device(device)
    if here.type != "cuda" or not cards.wanted(args):
        return None
    from ..growth.cards import local_cards

    return day_map(cfg, local_cards(here.index or 0), log=log)
