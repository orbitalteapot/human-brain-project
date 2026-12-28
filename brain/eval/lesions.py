"""Lesions: silence one part of the brain, as neuropsychology does, and see which job is lost.

A region "has a job" when losing it costs that job and not the others. This file is the
harness and the arithmetic; the jobs are measured by the probes in ``lesion_probes.py``.

**Which parts.** The parts are the regions of the brain's map: the region table in
``scripts/brain_map.py`` (``CATALOGUE``, one entry per region, and the frozen encoders of
its ``NODES``), read from there and nowhere else, so a region added to the table is
lesioned without a change here. A region the brain has and the table does not is still a
part, under its attribute name (as the map does). ``"region.child"`` names one sub-part
(``anterior_cingulate.metacognition``) for a finer lesion. Which modules belong to which region is
the map's own rule (``brain_map.owner_map``): the shared lexicon is its own, so silencing
Broca's area does not take reading's words with it.

**What a lesion does.** A lesioned region gives nothing informative: every way into it —
each method the rest of the brain calls on it, and each of its modules called from outside
it — returns, in place of what it would have returned, the **mean of what it returned over
the intact brain's moments** (floats: the running mean per position; flags: the majority;
indices: the most common), the same for every moment. Its inputs are cut by that: what it
was given no longer reaches anything. Where a region has its own neutral value that is used
instead: the hippocampus recalls as from an empty store (zero tokens, its own value for
"nothing recalled") and only its recall is lesioned — its trace is the working memory every
choice reads, which is the workspace's, not episodic memory (``SPECIAL``); the connectome's
pathways are silenced (``Connectome.silenced``, as at birth, before they learned a use); a
frozen encoder (DINOv2, Whisper's encoder) gives its features' mean. Never NaN, never a
crash, never zero where zero is a value the region never gives (a zero slot is not "no
slots", it is a strange one).

A mean is a constant: it carries no information about the moment, which is the definition
of a lesion that matters here. Its means come from the moments being measured
(``Harness.recording``, run first, intact), so the constant is the region's own typical
output for them, not a value the rest of the brain never met.

**Exactly restored.** ``preserved`` keeps everything a lesion or a measure under it could
change — every parameter and buffer (bit for bit), which tensors are parameters, each
module's class, training flag, plain attributes (a monitor's running values) and hooks —
and puts it back on the way out. Every lesion is inside one; ``tests/test_lesions.py`` holds
that a brain after a lesion is bit-identical to the brain before it, and computes the same.

**The dissociation matrix** (``run_matrix``): every probe on the intact brain (recording
the means), then every part lesioned in turn and every probe again. Each cell is the drop
from intact, its 95% bootstrap interval over the probe's items (``_rigour.bootstrap``) and
a paired permutation p (each item's intact and lesioned values swapped at random), with
Benjamini-Hochberg over the matrix. ``deficit`` is the drop as a share of what the intact
brain did above chance: 1 is back to chance. ``analyse`` reads it (``docs/lesions.md``):

* a part **has its own job** when its lesion drops a probe beyond chance (q < 0.05, deficit
  at least ``MIN_DEFICIT``) and drops it by ``SPECIFIC`` more than its mean deficit on the
  other probes;
* a **double dissociation**: part A costs job J and not K, part B costs K and not J;
* a job is **smeared** when several parts each cost it, and **held redundantly** when only
  parts lesioned together (``"a+b"``) cost it;
* a part with **no deficit** on any probe is reported as such: dead, redundant, or doing
  something no probe sees;
* a probe the intact brain does at chance cannot show a deficit, and says so.

Beside the probes, ``choices``: for each lesion, the share of the probes' moments whose winning
choice it changes (the basal ganglia's action, the motor cortex's target, verb and whether it
speaks, each next word Broca would write) and how far the choices lean without changing (total
variation): a part can move how far a choice leans and never which one wins.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import importlib.util
import math
import re
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]

#: A part has its own job when its lesion costs that job at least this share of what the
#: intact brain did above chance ...
MIN_DEFICIT = 0.25
#: ... and at least this much more than it costs the other jobs, on average.
SPECIFIC = 0.25
#: Below this deficit a job is "spared" (the other half of a double dissociation).
SPARED = 0.10
#: False discovery rate over the matrix.
ALPHA = 0.05
#: Bootstrap draws and permutations per cell.
DRAWS = 1000
PERMUTATIONS = 1000

#: The region table's parts whose honest lesion is not the generic one, and why.
SPECIAL: Dict[str, Dict[str, Any]] = {
    "hippocampus": {
        # Recall and what is written for later recall; the GRU trace (``forward``) is the
        # moment-to-moment working memory every head reads, and stays.
        "only": ("recall", "summarize", "retrieval_query", "retrieval_project", "retrieval_norm",
                 "episode_encoder"),
        "zero": ("recall",),
        "why": "recall off: it recalls as from an empty store (zero tokens), and episodes are "
               "written as its mean; its trace, the working memory every choice reads, stays",
    },
    "connectome": {"why": "its pathways silenced, as before they formed (Connectome.silenced)"},
}


# ------------------------------------------------------------------ the region table
def _brain_map():
    """``scripts/brain_map.py`` as a module (imported once)."""
    module = sys.modules.get("brain_map")
    if module is not None and hasattr(module, "CATALOGUE"):
        return module
    spec = importlib.util.spec_from_file_location("brain_map", ROOT / "scripts" / "brain_map.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["brain_map"] = module
    spec.loader.exec_module(module)
    return module


def region_table() -> "OrderedDict[str, Dict[str, str]]":
    """The map's region table: ``key -> {title, area, band, does, kind}``, its regions
    (``CATALOGUE``, kind ``region``) then its frozen encoders (``NODES`` of kind ``frozen``)."""
    mapped = _brain_map()
    table: "OrderedDict[str, Dict[str, str]]" = OrderedDict()
    for key, entry in mapped.CATALOGUE.items():
        table[key] = {**entry, "kind": "region"}
    for key, entry in mapped.NODES.items():
        if entry.get("kind") == "frozen":
            table[key] = {"title": entry.get("title", key), "area": "", "band": "frozen",
                          "does": entry.get("does", ""), "kind": "frozen"}
    return table


def describes(entry: Dict[str, str], key: str, phrases: Sequence[str]) -> bool:
    """Whether the table's entry for ``key`` (its key, title, area and what it does) names
    any of ``phrases`` — each matched from the start of a word, case aside, and not as another
    part's possession: a part whose entry reads "the cerebellum's prediction" or "the basal
    ganglia's loop" names that part's work, not its own."""
    text = " ".join([key.replace("_", " "), entry.get("title", ""), entry.get("area", ""),
                     entry.get("does", "")]).lower()
    return any(re.search(r"\b" + re.escape(p.lower()) + r"\w*(?!\w)(?!['\u2019]s\b)", text) for p in phrases)


#: Which modality each frozen encoder of the table serves.
FROZEN_MODALITY = {"dinov2": "vision", "whisper": "hearing"}


@dataclass
class Part:
    """One part of one brain that can be lesioned: its key, what kind of lesion it takes
    (``region``, ``frozen``, ``connectome``, ``sub``), its module, and its table entry."""

    key: str
    kind: str
    module: Optional[nn.Module] = None
    entry: Dict[str, str] = field(default_factory=dict)
    catalogued: bool = True

    @property
    def title(self) -> str:
        """Its name on the map."""
        return self.entry.get("title") or self.key

    def how(self) -> str:
        """How it is silenced, in a line."""
        if self.kind == "frozen":
            return "its features replaced by their mean (the encoder gives nothing informative)"
        if self.kind == "together":
            return "each part lesioned as it is alone, at once"
        if self.key in SPECIAL:
            return SPECIAL[self.key]["why"]
        return "every way into it returns its mean output over the intact moments"


def parts_of(brain: nn.Module, narrative: Optional[nn.Module] = None) -> "OrderedDict[str, Part]":
    """Every part of ``brain`` (and the narrative cortex beside it) that can be lesioned, in
    the table's order, then any region the table does not list."""
    table = region_table()
    present = OrderedDict((name, module) for name, module in brain.named_children()
                          if module is not None)
    if narrative is not None:
        present["narrative"] = narrative
    out: "OrderedDict[str, Part]" = OrderedDict()
    for key, entry in table.items():
        if entry["kind"] == "frozen":
            modality = FROZEN_MODALITY.get(key)
            sense = {"vision": "visual_cortex", "hearing": "auditory_cortex"}.get(modality or "")
            if getattr(brain, "borrowed", False) and getattr(brain, sense or "", None) is not None:
                out[key] = Part(key, "frozen", None, entry)
            continue
        module = present.get(key)
        if module is None:
            continue
        kind = "connectome" if key == "connectome" else "region"
        out[key] = Part(key, kind, module, entry)
    for key, module in present.items():
        if key not in out:
            out[key] = Part(key, "region", module, {"title": key, "area": "", "band": "other", "does": ""},
                            catalogued=False)
    return out


def owners(brain: nn.Module, narrative: Optional[nn.Module] = None) -> Dict[int, str]:
    """``id(module) -> region`` by the map's own rule (``brain_map.owner_map``)."""
    _, owned = _brain_map().owner_map(brain, narrative if narrative is not None else nn.Module())
    return owned


# ------------------------------------------------------------------ neutral values
class _Stream:
    """What one output of one way into a region was, over the intact moments: a running mean
    per position (floats), the majority (flags) or the most common value (indices)."""

    KEEP = 256          # samples of an index output kept to find its most common value

    def __init__(self):
        self.kind: Optional[str] = None
        self.shape: Optional[Tuple[int, ...]] = None
        self.total: Optional[torch.Tensor] = None
        self.count = 0
        self.flat_total: Optional[torch.Tensor] = None
        self.flat_count = 0
        self.samples: List[torch.Tensor] = []

    def add(self, value) -> None:
        """Count one output (a tensor, or a Python number)."""
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            value = torch.tensor(float(value), dtype=torch.float64)
        x = value.detach()
        kind = "float" if (x.is_floating_point() or x.is_complex()) else ("bool" if x.dtype == torch.bool else "int")
        if x.is_complex():
            return
        self.kind = self.kind or kind
        if x.dim() == 0:
            x = x.reshape(1, 1)
            sample = ()
        else:
            sample = tuple(x.shape[1:])
        if kind == "int":
            if self.shape in (None, sample) and len(self.samples) < self.KEEP:
                self.shape = sample
                self.samples.extend(x.reshape(x.shape[0], -1).cpu().unbind(0))
            return
        values = x.to(torch.float64).cpu()
        if self.shape is None:
            self.shape = sample
        if sample == self.shape:
            total = values.reshape(values.shape[0], *sample).sum(0) if sample else values.sum()
            self.total = total if self.total is None else self.total + total
            self.count += int(values.shape[0])
        if values.dim() >= 1 and values.shape[-1] > 0:
            flat = values.reshape(-1, values.shape[-1])
            if self.flat_total is None or self.flat_total.shape == flat.shape[1:]:
                self.flat_total = flat.sum(0) if self.flat_total is None else self.flat_total + flat.sum(0)
                self.flat_count += int(flat.shape[0])

    def neutral(self, like):
        """The constant that stands in for ``like`` (an output of the same way in): its
        recorded mean (majority, most common value) in ``like``'s shape, dtype and device;
        ``None`` when nothing recorded fits."""
        if isinstance(like, bool):
            return None
        if isinstance(like, (int, float)):
            if self.total is None or self.count == 0 or self.total.numel() != 1:
                return None
            mean = float(self.total.reshape(-1)[0]) / self.count
            return type(like)(round(mean)) if isinstance(like, int) else mean
        x = like
        sample = tuple(x.shape[1:]) if x.dim() else ()
        if self.kind == "int" or (not x.is_floating_point() and x.dtype != torch.bool):
            if not self.samples or self.shape != sample:
                return None
            mode = torch.stack(self.samples).mode(dim=0).values.reshape(sample).to(x.device, x.dtype)
            return mode if x.dim() == 0 else mode.unsqueeze(0).expand_as(x).clone()
        mean = None
        if self.total is not None and self.count and self.shape == sample:
            mean = self.total / self.count
        elif self.flat_total is not None and self.flat_count and x.dim() >= 1 \
                and self.flat_total.shape[-1] == x.shape[-1]:
            mean = self.flat_total / self.flat_count
        if mean is None:
            return None
        if x.dtype == torch.bool:
            mean = mean > 0.5
        mean = mean.to(x.device, x.dtype)
        if x.dim() == 0:
            return mean.reshape(())
        return mean.expand_as(x).clone()


def _leaves(value, path: str = "") -> Iterator[Tuple[str, Any]]:
    """Every tensor and Python number in an output, with where it sits."""
    if torch.is_tensor(value):
        yield path, value
    elif isinstance(value, (float, int)) and not isinstance(value, bool):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _leaves(item, f"{path}[{index}]")
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for item in dataclasses.fields(value):
            yield from _leaves(getattr(value, item.name), f"{path}.{item.name}")


def _rebuilt(value, swap: Callable[[str, Any], Any], path: str = ""):
    """``value`` with every tensor and number passed through ``swap(path, leaf)``, its
    containers rebuilt (dicts, lists, tuples, named tuples, dataclasses)."""
    if torch.is_tensor(value) or (isinstance(value, (float, int)) and not isinstance(value, bool)):
        return swap(path, value)
    if isinstance(value, dict):
        out = type(value)() if type(value) is not dict else {}
        try:
            for key, item in value.items():
                out[key] = _rebuilt(item, swap, f"{path}.{key}")
            return out
        except TypeError:
            return {key: _rebuilt(item, swap, f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, tuple):
        items = [_rebuilt(item, swap, f"{path}[{i}]") for i, item in enumerate(value)]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [_rebuilt(item, swap, f"{path}[{i}]") for i, item in enumerate(value)]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        out = copy.copy(value)
        for item in dataclasses.fields(value):
            object.__setattr__(out, item.name, _rebuilt(getattr(value, item.name), swap,
                                                        f"{path}.{item.name}"))
        return out
    return value


# ------------------------------------------------------------------ keeping the brain
_INTERNAL = {"_parameters", "_buffers", "_modules", "training"}
_PLAIN = (str, bytes, int, float, bool, type(None), torch.dtype, torch.device)


@contextlib.contextmanager
def preserved(*roots: nn.Module) -> Iterator[None]:
    """Everything inside may change ``roots`` (a brain, its narrative cortex); on the way out
    every parameter and buffer is put back bit for bit (and whether it takes gradient), and
    each module's class, training flag, members, plain attributes and hooks are as they were."""
    modules: List[nn.Module] = []
    seen = set()
    for root in roots:
        if root is None:
            continue
        for module in root.modules():
            if id(module) not in seen:
                seen.add(id(module))
                modules.append(module)
    tensors: Dict[int, Tuple[torch.Tensor, torch.Tensor, bool]] = {}
    for module in modules:
        for item in list(module._parameters.values()) + list(module._buffers.values()):
            if item is not None and id(item) not in tensors:
                tensors[id(item)] = (item, item.detach().clone(), bool(item.requires_grad))
    memo: Dict[int, Any] = {id(m): m for m in modules}
    memo.update({key: item for key, (item, _, _) in tensors.items()})
    kept = []
    for module in modules:
        attributes = {}
        for name, value in module.__dict__.items():
            if name in _INTERNAL:
                continue
            if isinstance(value, _PLAIN) or isinstance(value, nn.Module):
                attributes[name] = (value, None)
                continue
            try:
                attributes[name] = (value, copy.deepcopy(value, memo))
            except Exception:  # noqa: BLE001 — what cannot be copied is kept as it is
                attributes[name] = (value, None)
        kept.append((module, module.__class__, module.training, dict(module._parameters),
                     dict(module._buffers), dict(module._modules), attributes))
    try:
        yield
    finally:
        for module, cls, training, parameters, buffers, children, attributes in kept:
            if module.__class__ is not cls:
                module.__class__ = cls
            module.training = training
            module._parameters.clear()
            module._parameters.update(parameters)
            module._buffers.clear()
            module._buffers.update(buffers)
            module._modules.clear()
            module._modules.update(children)
            for name in [n for n in module.__dict__ if n not in _INTERNAL and n not in attributes]:
                del module.__dict__[name]
            for name, (original, snapshot) in attributes.items():
                module.__dict__[name] = original if snapshot is None else _put_back(original, snapshot)
        with torch.no_grad():
            for item, saved, grad in tensors.values():
                if item.shape != saved.shape or item.dtype != saved.dtype:
                    item.data = saved.clone()
                elif not torch.equal(item, saved):
                    item.copy_(saved)
                if isinstance(item, nn.Parameter) and item.requires_grad != grad:
                    item.requires_grad_(grad)


def _put_back(original, snapshot):
    """``original`` (the same object, so whoever holds it still does) with the contents of
    ``snapshot``, its deep copy from before; ``snapshot`` itself where that cannot be done."""
    if original is snapshot:
        return original
    try:
        if isinstance(original, dict) and type(original) is type(snapshot):
            original.clear()
            original.update(snapshot)
            return original
        if isinstance(original, list) and type(original) is type(snapshot):
            original[:] = snapshot
            return original
        if isinstance(original, set) and type(original) is type(snapshot):
            original.clear()
            original.update(snapshot)
            return original
        if hasattr(original, "__dict__") and type(original) is type(snapshot) and not torch.is_tensor(original):
            vars(original).clear()
            vars(original).update(vars(snapshot))
            return original
    except Exception:  # noqa: BLE001 — an object that refuses is replaced by its copy
        pass
    return snapshot


# ------------------------------------------------------------------ the harness
def _static_methods(module: nn.Module) -> List[str]:
    """The public static methods a region's own classes define."""
    names = []
    for cls in type(module).__mro__:
        if cls in (nn.Module, object):
            break
        for name, value in vars(cls).items():
            if isinstance(value, staticmethod) and not name.startswith("_") and name not in names:
                names.append(name)
    return names


class Harness:
    """Lesions of one brain (and its narrative cortex): ``recording`` (intact, keeping each
    region's typical outputs), ``lesioned(key)`` (that part silenced), ``preserved``."""

    def __init__(self, brain: nn.Module, narrative: Optional[nn.Module] = None,
                 subparts: Sequence[str] = ()):
        self.brain, self.narrative = brain, narrative
        self.parts = parts_of(brain, narrative)
        self.owners = owners(brain, narrative)
        #: Sub-parts recorded beside the regions, so each can be lesioned alone.
        self.subparts = [self.part(key) for key in subparts]
        self.streams: Dict[Tuple[str, str, str], _Stream] = {}
        #: Ways into a region whose output had no recorded mean under a lesion (kept as computed).
        self.unrecorded: Dict[str, int] = {}
        self.calls: Dict[str, int] = {}
        self._active: List[str] = []
        self._entries: List[bool] = []

    # what can be lesioned
    def keys(self) -> List[str]:
        """Every part's key, in the table's order, then the sub-parts asked for."""
        return list(self.parts) + [part.key for part in self.subparts]

    def part(self, key: str) -> Part:
        """The part ``key`` names (``"region.child"`` for one sub-part, ``"a+b"`` for two lesioned
        together); ``KeyError`` otherwise."""
        if "+" in key:
            together = [self.part(k) for k in key.split("+")]
            return Part(key, "together", None, {"title": " + ".join(p.title for p in together),
                                                "area": "", "band": "together", "does": ""})
        if key in self.parts:
            return self.parts[key]
        region, _, child = key.partition(".")
        if child and region in self.parts and self.parts[region].module is not None:
            module = self.parts[region].module.get_submodule(child)
            return Part(key, "sub", module, {**self.parts[region].entry, "title": key})
        raise KeyError(f"no part {key!r} in this brain: {', '.join(self.parts)}")

    # the instruments
    def _ways_in(self, key: str, module: nn.Module, act: Callable[[str, str, Any], Any],
                 only: Optional[Sequence[str]] = None) -> List[Callable[[], None]]:
        """Wrap every way into the region ``key`` (its methods, and its modules called from
        outside it) so ``act(key, way, output)`` sees, and may replace, what each returns."""
        harness = self
        undo: List[Callable[[], None]] = []
        bm = _brain_map()
        methods = [m for m in bm._public_methods(module) if only is None or m in only]
        statics = [m for m in _static_methods(module) if only is None or m in only]
        if methods or statics:
            original = module.__class__
            namespace = {}
            for name in statics:
                # A static method the rest of the brain calls on the region (the parietal
                # cortex's comparator) is a way into it too.
                def make_static(name=name):
                    function = getattr(original, name)

                    def wrapped(*args, **kwargs):
                        outer = key not in harness._active
                        harness._active.append(key)
                        try:
                            result = function(*args, **kwargs)
                        finally:
                            harness._active.pop()
                        return act(key, name, result) if outer else result
                    wrapped.__name__ = name
                    wrapped.__doc__ = function.__doc__
                    return staticmethod(wrapped)
                namespace[name] = make_static()
            for name in methods:
                def make(name=name):
                    def wrapped(this, *args, **kwargs):
                        outer = key not in harness._active
                        harness._active.append(key)
                        try:
                            result = getattr(super(lesioned_class, this), name)(*args, **kwargs)
                        finally:
                            harness._active.pop()
                        return act(key, name, result) if outer else result
                    wrapped.__name__ = name
                    wrapped.__doc__ = getattr(getattr(original, name, None), "__doc__", None)
                    return wrapped
                namespace[name] = make()
            lesioned_class = type(f"Lesioned{original.__name__}", (original,), namespace)
            module.__class__ = lesioned_class

            def restore(module=module, original=original):
                module.__class__ = original
            undo.append(restore)
        owner = key.split(".")[0]
        for path, sub in module.named_modules():
            if sub is module:
                continue
            if self.owners.get(id(sub), owner) != owner:
                continue
            if only is not None and path.split(".")[0] not in only:
                continue

            def pre(mod, args, path=path):
                harness._entries.append(key not in harness._active)
                harness._active.append(key)

            def post(mod, args, result, path=path):
                harness._active.pop()
                if harness._entries.pop():
                    return act(key, path, result)
                return None

            undo.append(sub.register_forward_pre_hook(pre).remove)
            undo.append(sub.register_forward_hook(post, always_call=True).remove)
        return undo

    def _record(self, key: str, way: str, result):
        self.calls[key] = self.calls.get(key, 0) + 1
        for path, leaf in _leaves(result):
            self.streams.setdefault((key, way, path), _Stream()).add(leaf)
        return result

    def _silence(self, zero: Sequence[str] = ()):
        """What a lesioned way in returns: each output its recorded neutral value (zeros for the
        ways in ``zero``); an output with nothing recorded is kept, and counted (``unrecorded``)."""
        def act(key: str, way: str, result):
            def swap(path, leaf):
                if way in zero and torch.is_tensor(leaf) and leaf.is_floating_point():
                    return torch.zeros_like(leaf)
                stream = self.streams.get((key, way, path))
                neutral = stream.neutral(leaf) if stream is not None else None
                if neutral is None:
                    self.unrecorded[f"{key}:{way}{path}"] = self.unrecorded.get(f"{key}:{way}{path}", 0) + 1
                    return leaf
                return neutral
            return _rebuilt(result, swap)
        return act

    # frozen encoders: their features, wherever the brain takes them from
    def _features(self, modality: str, key: str, replace: bool) -> List[Callable[[], None]]:
        """A frozen encoder's features, wherever the brain takes them (given with the moment, or
        fetched from its feature source): recorded, or (``replace``) replaced by their mean."""
        brain = self.brain
        harness = self

        def treat(features):
            if features is None:
                return None
            if replace:
                def swap(path, leaf):
                    stream = harness.streams.get((key, "features", path))
                    neutral = stream.neutral(leaf) if stream is not None else None
                    return leaf if neutral is None else neutral
                return _rebuilt(features, swap)
            return harness._record(key, "features", features)

        borrowed = brain._borrowed_senses
        fetch = brain._fetch

        def senses(video, audio, features, *args, **kwargs):
            features = dict(features or {})
            if features.get(modality) is not None:
                features[modality] = treat(features[modality])
            return borrowed(video, audio, features, *args, **kwargs)

        def fetched(which, raw, long=False):
            out = fetch(which, raw, long=long)
            return treat(out) if which == modality else out

        brain._borrowed_senses = senses
        brain._fetch = fetched

        def undo():
            brain.__dict__.pop("_borrowed_senses", None)
            brain.__dict__.pop("_fetch", None)
        return [undo]

    @contextlib.contextmanager
    def recording(self) -> Iterator["Harness"]:
        """The intact brain, every region's outputs counted for the means its lesion gives."""
        undo: List[Callable[[], None]] = []
        with preserved(self.brain, self.narrative):
            try:
                for key, part in self.parts.items():
                    if part.kind == "frozen":
                        undo += self._features(FROZEN_MODALITY[key], key, replace=False)
                    elif part.kind == "region" and part.module is not None:
                        undo += self._ways_in(key, part.module, self._record)
                for part in self.subparts:
                    undo += self._ways_in(part.key, part.module, self._record)
                yield self
            finally:
                for step in reversed(undo):
                    step()

    @contextlib.contextmanager
    def lesioned(self, *keys: str) -> Iterator["Harness"]:
        """The brain with ``keys`` silenced (none: intact), restored exactly afterwards."""
        undo: List[Callable[[], None]] = []
        with preserved(self.brain, self.narrative), contextlib.ExitStack() as stack:
            try:
                for key in [k for joined in keys for k in joined.split("+")]:
                    part = self.part(key)
                    if part.kind == "frozen":
                        undo += self._features(FROZEN_MODALITY[key], key, replace=True)
                    elif part.kind == "connectome":
                        stack.enter_context(part.module.silenced(list(part.module.pathways)))
                    else:
                        special = SPECIAL.get(key, {})
                        undo += self._ways_in(key, part.module, self._silence(special.get("zero", ())),
                                              only=special.get("only"))
                yield self
            finally:
                for step in reversed(undo):
                    step()


# ------------------------------------------------------------------ the statistics
def statistic(values: np.ndarray, labels: Optional[np.ndarray], kind: str) -> float:
    """A probe's score from its items: their ``mean``, or ``concordance`` (the share of
    item pairs whose values are ordered as their labels are, ties half: chance 0.5)."""
    values = np.asarray(values, dtype=np.float64)
    if kind == "mean":
        return float(values.mean()) if values.size else float("nan")
    if kind == "concordance":
        labels = np.asarray(labels, dtype=np.float64)
        dv = np.sign(values[:, None] - values[None, :])
        dl = np.sign(labels[:, None] - labels[None, :])
        comparable = dl != 0
        if not comparable.any():
            return 0.5
        agree = (dv * dl)[comparable]
        return float(((agree > 0) + 0.5 * (agree == 0)).mean())
    raise ValueError(f"no statistic {kind!r}")


def paired(intact: Dict[str, Any], lesioned: Dict[str, Any], draws: int = DRAWS,
           permutations: int = PERMUTATIONS, seed: int = 0) -> Dict[str, Any]:
    """The drop from ``intact`` to ``lesioned`` (two scores of one probe on the same items):
    its value, a percentile bootstrap interval over items, and a paired permutation p (each
    item's two values swapped at random; two-sided)."""
    from ..research._rigour import bootstrap

    kind = intact["statistic"]
    a, b = np.asarray(intact["values"], float), np.asarray(lesioned["values"], float)
    la = None if intact.get("labels") is None else np.asarray(intact["labels"], float)
    lb = None if lesioned.get("labels") is None else np.asarray(lesioned["labels"], float)
    n = len(a)
    if n != len(b) or n == 0:
        return {"drop": float("nan"), "low": float("nan"), "high": float("nan"), "p": 1.0, "n": n}

    def drop(index: np.ndarray) -> float:
        return statistic(a[index], None if la is None else la[index], kind) - \
            statistic(b[index], None if lb is None else lb[index], kind)

    everything = np.arange(n)
    observed = drop(everything)
    low, high, _ = bootstrap(drop, n, draws=draws, seed=seed)
    rng = np.random.default_rng(seed + 1)
    extreme = 0
    if kind == "mean":
        d = a - b
        signs = rng.choice((-1.0, 1.0), size=(permutations, n))
        null = (signs * d).mean(1)
        extreme = int(np.sum(np.abs(null) >= abs(observed) - 1e-12))
    else:
        for _ in range(permutations):
            flip = rng.random(n) < 0.5
            a2, b2 = np.where(flip, b, a), np.where(flip, a, b)
            l2 = l3 = None
            if la is not None:
                l2, l3 = np.where(flip, lb, la), np.where(flip, la, lb)
            value = statistic(a2, l2, kind) - statistic(b2, l3, kind)
            extreme += int(abs(value) >= abs(observed) - 1e-12)
    p = (extreme + 1) / (permutations + 1)
    return {"drop": observed, "low": low, "high": high, "p": p, "n": n}


def interval(score: Dict[str, Any], draws: int = DRAWS, seed: int = 0) -> Tuple[float, float]:
    """A percentile bootstrap interval of one score over its items."""
    from ..research._rigour import bootstrap

    values = np.asarray(score["values"], float)
    labels = None if score.get("labels") is None else np.asarray(score["labels"], float)
    low, high, _ = bootstrap(lambda i: statistic(values[i], None if labels is None else labels[i],
                                                 score["statistic"]), len(values), draws=draws, seed=seed)
    return low, high


def benjamini_hochberg(pvalues: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg q-values, in the order given."""
    p = np.asarray(list(pvalues), dtype=np.float64)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return [float(v) for v in out]


# ------------------------------------------------------------------ the matrix
def run_matrix(harness: Harness, bench, probes: Optional[Sequence] = None,
               parts: Optional[Sequence[str]] = None, draws: int = DRAWS,
               permutations: int = PERMUTATIONS, seed: int = 0,
               log: Callable[[str], None] = lambda line: None) -> Dict[str, Any]:
    """Every probe intact (recording the means), then each part lesioned and every probe
    again: the dissociation matrix, with each probe's home and the probes that wait for one."""
    from .lesion_probes import PROBES, homes_of

    probes = list(probes if probes is not None else PROBES)
    keys = list(parts if parts is not None else harness.keys())
    table = {key: part.entry for key, part in harness.parts.items()}
    runnable, waiting = [], {}
    for probe in probes:
        homes = homes_of(probe, table)
        if not homes:
            waiting[probe.name] = {"job": probe.job, "waits_for": list(probe.homes)}
        else:
            runnable.append((probe, homes))
    began = time.perf_counter()
    intact: Dict[str, Dict[str, Any]] = {}
    bench.forget()                     # every intact output computed again, so it is recorded
    deciding = getattr(bench, "body", False)
    with harness.recording():
        bench.condition = "intact"
        for probe, _ in runnable:
            intact[probe.name] = bench.score(probe)
        decided = _decided(bench) if deciding else None
    log(f"intact: {len(runnable)} probes in {time.perf_counter() - began:.1f}s")
    cells: Dict[str, Dict[str, Any]] = {}
    changed: Dict[str, Dict[str, Dict[str, float]]] = OrderedDict()
    for key in keys:
        started = time.perf_counter()
        row = {}
        with harness.lesioned(key):
            bench.condition = key
            for probe, _ in runnable:
                if intact[probe.name].get("missing"):
                    continue
                row[probe.name] = bench.score(probe)
            if decided is not None:
                from .lesion_probes import choices

                changed[key] = choices(decided, _decided(bench))
        bench.condition = "intact"
        cells[key] = row
        log(f"{key}: {time.perf_counter() - started:.1f}s")
    out = _assemble(harness, intact, cells, runnable, waiting, keys, draws, permutations, seed)
    if changed:
        out["choices"] = changed
    out["seconds"] = round(time.perf_counter() - began, 1)
    out["unrecorded"] = dict(harness.unrecorded)
    return out


def _decided(bench) -> Dict[str, Any]:
    """The bench's decisions under the brain as it is now (``lesion_probes.decisions``), the brain
    left as it was."""
    from .lesion_probes import decisions

    with preserved(bench.brain, bench.narrative), torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(bench.seed)
        bench.brain.eval()
        return decisions(bench)


def _entry(probe, homes: List[str], score: Dict[str, Any], draws: int, seed: int) -> Dict[str, Any]:
    """One probe's column head: its job, homes, chance and items, and its intact score with its
    interval and whether that clears chance (or why it is missing)."""
    entry = {"job": probe.job, "homes": homes, "chance": score.get("chance"),
             "statistic": score.get("statistic"), "n": len(score.get("values") or []),
             "unit": score.get("unit", ""), "note": score.get("note", "")}
    if score.get("missing"):
        entry["missing"] = score["missing"]
    else:
        value = statistic(score["values"], score.get("labels"), score["statistic"])
        low, high = interval(score, draws=draws, seed=seed)
        entry.update(intact=value, low=low, high=high, above_chance=bool(low > score["chance"]))
    return entry


def _cell(intact: Dict[str, Any], lesioned: Dict[str, Any], entry: Dict[str, Any], draws: int,
          permutations: int, seed: int) -> Dict[str, Any]:
    """One cell: the drop from ``intact`` to ``lesioned`` (``paired``), the lesioned score, and the
    deficit as a share of what the intact brain did above chance (``entry``, the probe's head)."""
    cell = paired(intact, lesioned, draws=draws, permutations=permutations, seed=seed)
    cell["lesioned"] = statistic(lesioned["values"], lesioned.get("labels"), lesioned["statistic"])
    # A deficit is a share of what the intact brain did above chance: none where it did nothing
    # above chance (its interval reaches chance), whatever the drop.
    above = entry.get("intact", float("nan")) - entry["chance"]
    measurable = entry.get("above_chance") and above > 1e-9
    cell["deficit"] = (cell["drop"] / above) if measurable else None
    return cell


def _qs(matrix: Dict[str, Dict[str, Any]]) -> None:
    """Each cell's Benjamini-Hochberg q over the whole matrix, in place."""
    tests = [(key, name, cell["p"]) for key, row in matrix.items() for name, cell in row.items()]
    for (key, name, _), q in zip(tests, benjamini_hochberg([t[2] for t in tests])):
        matrix[key][name]["q"] = q


def _assemble(harness, intact, cells, runnable, waiting, keys, draws, permutations, seed) -> Dict[str, Any]:
    """The matrix's numbers: each probe intact with its interval, each cell's drop, interval,
    p, q and deficit; and each changed probe's other readings (``_readings``)."""
    probes_out = OrderedDict()
    for probe, homes in runnable:
        probes_out[probe.name] = _entry(probe, homes, intact[probe.name], draws, seed)
    matrix: Dict[str, Dict[str, Any]] = OrderedDict()
    for key in keys:
        row = OrderedDict()
        for probe, _ in runnable:
            name = probe.name
            if name not in cells.get(key, {}):
                continue
            row[name] = _cell(intact[name], cells[key][name], probes_out[name], draws, permutations, seed)
        matrix[key] = row
    _qs(matrix)
    parts = OrderedDict()
    for key in keys:
        part = harness.part(key)
        parts[key] = {"title": part.title, "area": part.entry.get("area", ""),
                      "band": part.entry.get("band", ""), "how": part.how(),
                      "catalogued": part.catalogued, "kind": part.kind}
        if part.kind == "connectome":
            parts[key]["pathways"] = len(part.module.pathways)
    result = {"parts": parts, "probes": probes_out, "waiting": waiting, "matrix": matrix,
              "thresholds": {"alpha": ALPHA, "min_deficit": MIN_DEFICIT, "specific": SPECIFIC,
                             "spared": SPARED, "draws": draws, "permutations": permutations}}
    result["findings"] = analyse(result)
    readings = _readings(result, intact, cells, runnable, draws, permutations, seed)
    if readings:
        result["readings"] = readings
    return result


def _readings(result: Dict[str, Any], intact, cells, runnable, draws: int, permutations: int,
              seed: int) -> Dict[str, Any]:
    """A changed probe's other readings, each as the matrix would give it in the probe's place
    (docs/lesions.md, "Reading the matrix"): a probe's score may carry ``readings`` (``"v1"``: the
    probe as it was), made from the same brain on the same bench. Per reading: the probes that have
    it, their heads and cells, each cell's q from the matrix's Benjamini-Hochberg with the reading's
    p in place of the probe's, and the findings of that matrix."""
    versions: List[str] = []
    for probe, _ in runnable:
        for version in intact[probe.name].get("readings") or {}:
            if version not in versions:
                versions.append(version)
    out: Dict[str, Any] = OrderedDict()
    for version in versions:
        probes = OrderedDict((name, dict(entry)) for name, entry in result["probes"].items())
        matrix = OrderedDict((key, OrderedDict((name, dict(cell)) for name, cell in row.items()))
                             for key, row in result["matrix"].items())
        changed = []
        for probe, homes in runnable:
            reading = (intact[probe.name].get("readings") or {}).get(version)
            if reading is None:
                continue
            changed.append(probe.name)
            probes[probe.name] = _entry(probe, homes, reading, draws, seed)
            for key, row in matrix.items():
                lesioned = (cells.get(key, {}).get(probe.name, {}).get("readings") or {}).get(version)
                if probe.name in row and lesioned is not None:
                    row[probe.name] = _cell(reading, lesioned, probes[probe.name], draws, permutations, seed)
        _qs(matrix)
        out[version] = {"changed": changed, "probes": {name: probes[name] for name in changed},
                        "matrix": {key: {name: row[name] for name in changed if name in row}
                                   for key, row in matrix.items()},
                        "findings": analyse({"probes": probes, "matrix": matrix})}
    return out


def _hit(cell: Optional[Dict[str, Any]]) -> bool:
    return bool(cell) and cell.get("deficit") is not None and cell["q"] < ALPHA \
        and cell["deficit"] >= MIN_DEFICIT


def _spared(cell: Optional[Dict[str, Any]]) -> bool:
    return bool(cell) and (cell.get("deficit") is None or cell["deficit"] < SPARED or cell["q"] >= ALPHA)


def analyse(result: Dict[str, Any]) -> Dict[str, Any]:
    """What the matrix says, by the thresholds above: each part's own jobs, jobs it does that
    the table puts elsewhere, global deficits, parts with none; smeared jobs; double
    dissociations; probes that cannot show a deficit (the intact brain at chance)."""
    probes, matrix = result["probes"], result["matrix"]
    measurable = [n for n, p in probes.items() if p.get("above_chance")]
    out: Dict[str, Any] = {"measurable": measurable,
                           "at_chance": [n for n, p in probes.items()
                                         if not p.get("missing") and not p.get("above_chance")],
                           "missing": {n: p["missing"] for n, p in probes.items() if p.get("missing")},
                           "parts": OrderedDict(), "smeared": {}, "double_dissociations": []}
    out["redundant"] = []
    for key, row in matrix.items():
        if "+" in key:
            # Parts lesioned together: a job lost only when all of them go is held redundantly.
            alone = key.split("+")
            hits = [n for n in measurable if _hit(row.get(n))]
            redundant = [n for n in hits if not any(_hit(matrix.get(k, {}).get(n)) for k in alone)]
            out["parts"][key] = {"verdict": "together: " + ("deficit" if hits else "no deficit"),
                                 "own": [], "elsewhere": [], "hits": hits, "homes_of": []}
            if redundant:
                out["redundant"].append({"parts": alone, "jobs": redundant})
            continue
        deficits = {n: row[n]["deficit"] for n in measurable if n in row and row[n].get("deficit") is not None}
        hits = [n for n in measurable if _hit(row.get(n))]
        specific = []
        for name in hits:
            others = [d for n, d in deficits.items() if n != name]
            mean_other = float(np.mean(others)) if others else 0.0
            if deficits[name] - mean_other >= SPECIFIC:
                specific.append(name)
        own = [n for n in specific if key in probes[n]["homes"]]
        elsewhere = [n for n in specific if key not in probes[n]["homes"]]
        verdict = ("global deficit" if len(hits) >= max(3, (len(measurable) + 1) // 2)
                   else "own job" if own else "a job the table puts elsewhere" if elsewhere
                   else "unspecific deficit" if hits else "no deficit")
        out["parts"][key] = {"verdict": verdict, "own": own, "elsewhere": elsewhere, "hits": hits,
                             "homes_of": [n for n, p in probes.items() if key in p["homes"]]}
    for name in measurable:
        costing = [k for k, row in matrix.items() if "+" not in k and _hit(row.get(name))]
        if len(costing) >= 2:
            out["smeared"][name] = costing
    # Double dissociations between parts that each have a specific deficit: A costs J and spares
    # K, B costs K and spares J (a part whose deficit is global is no half of one).
    specific = {k: v["own"] + v["elsewhere"] for k, v in out["parts"].items()
                if v["verdict"] in ("own job", "a job the table puts elsewhere")}
    keys = list(specific)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            for j in specific[a]:
                for k in specific[b]:
                    if j != k and _spared(matrix[a].get(k)) and _spared(matrix[b].get(j)):
                        out["double_dissociations"].append({"parts": [a, b], "jobs": [j, k]})
    return out


def lines(result: Dict[str, Any]) -> List[str]:
    """The matrix and its findings, as text: deficits (1 = back to chance; * where q < 0.05)."""
    probes = [n for n, p in result["probes"].items() if not p.get("missing")]
    out = ["Probes (intact score [95% interval], chance):"]
    for name in probes:
        p = result["probes"][name]
        out.append(f"  {name:11s} {p['intact']:7.3f} [{p['low']:.3f}, {p['high']:.3f}]  chance {p['chance']:.3f}"
                   f"  {'above chance' if p['above_chance'] else 'AT CHANCE'}  home: {', '.join(p['homes'])}")
    for name, p in result["probes"].items():
        if p.get("missing"):
            out.append(f"  {name:11s} not measured: {p['missing']}")
    for name, w in result.get("waiting", {}).items():
        out.append(f"  {name:11s} waiting for a part the table calls {' / '.join(w['waits_for'])}")
    out.append("")
    out.append("Deficit when lesioned (share of the above-chance score lost; * q < 0.05):")
    out.append(" " * 22 + "".join(f"{n[:9]:>10s}" for n in probes))
    for key, row in result["matrix"].items():
        cells = []
        for name in probes:
            cell = row.get(name)
            if not cell or cell.get("deficit") is None:
                cells.append(f"{'—':>10s}")
            else:
                cells.append(f"{cell['deficit']:9.2f}{'*' if cell['q'] < ALPHA else ' '}")
        out.append(f"{key[:21]:21s} " + "".join(cells))
    findings = result["findings"]
    out.append("")
    for key, verdict in findings["parts"].items():
        extra = ""
        if verdict["own"]:
            extra = f": {', '.join(verdict['own'])}"
        elif verdict["elsewhere"]:
            extra = f": {', '.join(verdict['elsewhere'])}"
        elif verdict["hits"]:
            extra = f": {', '.join(verdict['hits'])}"
        out.append(f"{key:21s} {verdict['verdict']}{extra}")
    for name, costing in findings["smeared"].items():
        out.append(f"smeared: {name} is cost by {', '.join(costing)}")
    for item in findings.get("redundant", []):
        out.append(f"redundant: {', '.join(item['jobs'])} lost only when {' and '.join(item['parts'])} both go")
    for dd in findings["double_dissociations"]:
        out.append(f"double dissociation: {dd['parts'][0]} / {dd['parts'][1]} on {dd['jobs'][0]} / {dd['jobs'][1]}")
    out.extend(_reading_lines(result))
    return out


def _reading_lines(result: Dict[str, Any]) -> List[str]:
    """The changed probes' other readings, as text: each intact with its interval, its cells where a
    lesion costs it (q < 0.05) or at its homes, and each part whose verdict differs from the
    matrix's."""
    out: List[str] = []
    for version, reading in (result.get("readings") or {}).items():
        out.append("")
        out.append(f"Reading {version} of {', '.join(reading['changed'])} (in their place; * q < 0.05):")
        for name in reading["changed"]:
            p = reading["probes"][name]
            if p.get("missing"):
                out.append(f"  {name:11s} not measured: {p['missing']}")
                continue
            out.append(f"  {name:11s} {p['intact']:7.3f} [{p['low']:.3f}, {p['high']:.3f}]  chance {p['chance']:.3f}"
                       f"  {'above chance' if p['above_chance'] else 'AT CHANCE'}  n {p['n']}")
            for key, row in reading["matrix"].items():
                cell = row.get(name)
                if not cell or not (cell["q"] < ALPHA or key in p["homes"]):
                    continue
                deficit = "—" if cell.get("deficit") is None else f"{cell['deficit']:.2f}"
                out.append(f"    {key:21s} {cell['lesioned']:7.3f}  drop {cell['drop']:.3f}  deficit {deficit}"
                           f"  q {cell['q']:.3f}{' *' if cell['q'] < ALPHA else ''}")
        for key, verdict in reading["findings"]["parts"].items():
            main = result["findings"]["parts"].get(key, {})
            if (verdict["verdict"], verdict["own"], verdict["elsewhere"]) != \
                    (main.get("verdict"), main.get("own"), main.get("elsewhere")):
                out.append(f"  {key:21s} {verdict['verdict']}: {', '.join(verdict['own'] + verdict['elsewhere'])}"
                           f" (with the new: {main.get('verdict')}: {', '.join(main.get('own', []) + main.get('elsewhere', []))})")
    return out


def jsonable(value):
    """A result as JSON-able data (NaN and infinities as None, numbers rounded to 6 places)."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return None if (math.isnan(value) or math.isinf(value)) else round(value, 6)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    return value
