"""The last two dimensions grown: the memory's width and the DeltaNet layers' value heads.

``./hbp grow --to spark-max`` reaches every dimension of the larger presets: besides the residual
width (``width.py``), depth, feed-forward and memory, these two:

* **the memory's width** (``memory_dim``: the hippocampus's recurrent state, and what reads and
  writes it: the cerebellum, the basal ganglia, the hypothalamus, the self's regions). The same
  operation as the width's (``width.grow_tree``, a reference brain at the wider memory on the meta
  device giving every grown tensor's shape): new channels start at zero (the GRU's new units: zero
  rows in every gate, so they stay zero; every map that writes memory: zero rows), every map that
  reads it gets new columns of small random weights, a hidden width that follows the memory's (a
  head's ``memory_dim // 4`` units) gains units that start silent, and a LayerNorm over it keeps its
  born statistics. Where memory is concatenated with something else it is laid out by its own
  segments (``MEMORY_LAYOUTS``: introspection reads [memory, workspace]; affect [memory, appraisal];
  metacognition [memory, evidence, extra]). The life's carried memory state is zero-padded where it
  is read (``pad_memory``).
* **the DeltaNet layers' value heads** (the donor's ``linear_v_heads``: spark-max's 4B has 32 where
  the 0.8B and the 2B have 16). Each value head reads the key head ``i // (values / keys)``
  (``nn.chunk_gated_delta_rule``: ``repeat_interleave``), so a value head added after each old one
  keeps every old head on the key head it read: old head ``j`` goes to ``j * r`` (``r`` the growth's
  ratio), the new heads between. A new head's value and gate rows are random (it can learn), its
  convolution channels, ``beta`` and decay those of the head before it, and its output columns zero:
  it adds nothing until training opens it. The fast-weight state is per head and starts empty each
  sequence. The config's donor record says the new count, so a brain made again from it is the same.

Each operation checks itself through ``Brain.moment`` on probe moments before it is kept, as the
width's does (``width.compare``, to the brain's own rounding), and is undone and refused otherwise;
the slow target grows identically, the optimizer's moments are laid out as the tensors are
(``width._moments``), and ``Growth.take_back`` undoes it. The continuity battery judges each as
any growth step (``brain/growth/owner.py``).
"""

from __future__ import annotations

import copy
import dataclasses
import json
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from . import width as W

#: Where the memory is concatenated with something else: by the end of a tensor's name, the
#: segments of the dimension that grows ("D" the memory, "rest" the other part).
MEMORY_LAYOUTS: Dict[str, Dict[int, Tuple]] = {
    "introspection.head.0.weight": {1: ("D", "rest")},          # [memory, workspace], standardised
    "introspection.standardise.mean": {0: ("D", "rest")},
    "introspection.standardise.square": {0: ("D", "rest")},
    "affect.trunk.0.weight": {1: ("D", "rest")},                 # [memory, appraisal]
    "metacognition.head.0.weight": {1: ("D", "rest")},           # [memory, evidence, extra]
    "metacognition.error_head.0.weight": {1: ("D", "rest")},
}
MEMORY_FIELDS = ("memory_dim", "width_norms")
HEAD_FIELDS = ("donor_shape",)


class Refused(RuntimeError):
    """The dimension cannot be grown so (not larger, heads that do not divide, outputs that moved)."""


# ------------------------------------------------------------------ the memory's width
def memory_config(cfg, size: int):
    """``cfg`` with a memory ``size`` wide."""
    size = int(size)
    if size <= int(cfg.memory_dim):
        raise Refused(f"its memory is {cfg.memory_dim} wide; {size} is not wider")
    return dataclasses.replace(cfg, memory_dim=size)


def grow_memory(model: nn.Module, cfg, size: int, seed: int = 0, check: bool = True,
                also: Sequence[object] = ()) -> Tuple[object, List[W.Changed], Callable[[], None]]:
    """``model`` (a ``Brain`` of ``cfg``) with its memory grown in place to ``size``, every config its
    modules hold (and ``also``'s) changed in place. Returns the new config, what changed and an undo;
    with ``check``, ``Brain.moment`` before and after must agree, or it is undone and refused."""
    old_size = int(cfg.memory_dim)
    big = memory_config(cfg, size)
    old = copy.copy(cfg)
    configs = W.configs_of(model, cfg) + [c for c in also if c is not None]
    device = next(model.parameters()).device
    probe = W.probe_inputs(cfg, device=device)
    before = W.outputs_of(model, probe) if check else None
    floor = W.rounding_floor(model, probe, before) if check else None
    norms = W.norms_of(model)
    W.NORMS.clear()
    changed = W.grow_tree(model, W.reference_brain(big), old_size, int(size), seed, layouts=MEMORY_LAYOUTS)
    big.width_norms = W.merged_norms(cfg, W.NORMS)
    W.set_fields(configs, big, MEMORY_FIELDS)
    changed += W.redraw_connectome(model, big)

    def undo() -> None:
        W.take_back(changed, norms)
        W.set_fields(configs, old, MEMORY_FIELDS)
    if check:
        after = W.outputs_of(model, probe)
        problems = W.compare(before, after, old_size, int(size), floor=floor)
        if problems:
            undo()
            raise Refused("the brain with a wider memory did not compute what it did: " + "; ".join(problems[:6]))
    return big, changed, undo


def pad_memory(memory: Optional[torch.Tensor], size: int) -> Optional[torch.Tensor]:
    """A carried memory state narrower than ``size`` (made before its memory grew), zero-padded: the
    new channels a grown memory's GRU holds at zero (the session's own, ``interface.session``)."""
    from ..interface.session import pad_memory as padded

    return padded(memory, size)


# ------------------------------------------------------------------ the value heads
def _record(cfg) -> dict:
    shape = (getattr(cfg, "donor_shape", "") or "").strip()
    if not shape:
        raise Refused("it has no donor's hybrid layers, so no DeltaNet value heads to grow")
    return json.loads(shape)


def value_heads(cfg) -> Tuple[int, int]:
    """Its DeltaNet layers' key heads and value heads (the donor record's)."""
    shape = _record(cfg).get("shape") or {}
    return int(shape.get("linear_k_heads") or 0), int(shape.get("linear_v_heads") or 0)


def heads_config(cfg, heads: int):
    """``cfg`` with ``heads`` DeltaNet value heads: a whole multiple of the heads it has (so every old
    head keeps its key head), and of its key heads."""
    keys, values = value_heads(cfg)
    heads = int(heads)
    if heads <= values or heads % values or (keys and heads % keys):
        raise Refused(f"its DeltaNet layers have {values} value heads over {keys} key heads; {heads} is not "
                      f"a larger whole multiple of both")
    record = _record(cfg)
    record.setdefault("shape", {})["linear_v_heads"] = heads
    return dataclasses.replace(cfg, donor_shape=json.dumps(record, sort_keys=True))


def _head_runs(heads: int, size: int, ratio: int, offset: int = 0) -> List[Tuple[int, int, int]]:
    """``(old_start, new_start, length)`` runs of ``heads`` heads of ``size`` channels, old head
    ``j`` at ``j * ratio`` (after ``offset`` channels kept where they are)."""
    runs = [(0, 0, offset)] if offset else []
    return runs + [(offset + j * size, offset + j * ratio * size, size) for j in range(heads)]


def _placed(module: nn.Module, name: str, axis: int, runs, shape, fill, kind: str = "parameter",
            new: Optional[Callable[[torch.Tensor, torch.Tensor], None]] = None) -> W.Changed:
    """``module``'s tensor ``name`` laid out in ``shape`` with its old entries along ``axis`` at
    ``runs`` (every other axis as it is), ``fill`` elsewhere; ``new(grown, mask)`` fills the new
    entries otherwise. Returns what changed."""
    tensor = getattr(module, name)
    data = tensor.detach()
    every = [[(0, 0, size)] for size in data.shape]
    every[axis] = runs
    grown = torch.full(tuple(shape), fill, dtype=data.dtype, device=data.device)
    olds, news = W._indices(every, data.device)
    grown[torch.meshgrid(*news, indexing="ij")] = data[torch.meshgrid(*olds, indexing="ij")]
    if new is not None:
        mask = W.new_mask(shape, every, data.device)[axis]
        new(grown, mask)
    if kind == "parameter":
        tensor.grad = None
        tensor.data = grown.contiguous()
    else:
        module._buffers[name] = grown.contiguous()
    return W.Changed(module, name, every, kind)


def grow_deltanet(layer: nn.Module, heads: int, seed: int = 0, path: str = "") -> List[W.Changed]:
    """One ``nn.GatedDeltaNet`` grown to ``heads`` value heads (the module docstring says how)."""
    old, size, keys = int(layer.v_heads), int(layer.v_dim), int(layer.key_size)
    ratio = int(heads) // old
    if ratio < 2 or int(heads) % old:
        raise Refused(f"{heads} value heads are not a whole multiple of its {old}")
    generator = W._generator(path or "deltanet", seed)
    value_rows = _head_runs(old, size, ratio, offset=2 * keys)
    pairs = [j // ratio for j in range(int(heads))]                 # each new head's old neighbour

    def random_rows(spread_of: torch.Tensor):
        spread = float(spread_of.float().std()) if spread_of.numel() > 1 else 0.02

        def fill(grown: torch.Tensor, mask: torch.Tensor) -> None:
            rows = mask.nonzero().flatten()
            grown[rows] = (torch.randn(grown[rows].shape, generator=generator) * spread).to(grown)
        return fill

    def copied(channels: int, offset: int = 0):
        def fill(grown: torch.Tensor, mask: torch.Tensor) -> None:
            for head in range(int(heads)):
                if head % ratio:
                    source = pairs[head] * ratio
                    at, where = offset + head * channels, offset + source * channels
                    grown[at:at + channels] = grown[where:where + channels]
        return fill
    changed = []
    channels = 2 * keys + int(heads) * size
    qkv = layer.in_proj_qkv.weight
    changed.append(_placed(layer.in_proj_qkv, "weight", 0, value_rows, (channels, qkv.shape[1]), 0.0,
                           new=random_rows(qkv.detach()[2 * keys:])))
    z = layer.in_proj_z.weight
    changed.append(_placed(layer.in_proj_z, "weight", 0, _head_runs(old, size, ratio), (int(heads) * size, z.shape[1]),
                           0.0, new=random_rows(z.detach())))
    for name in ("in_proj_b", "in_proj_a"):
        weight = getattr(layer, name).weight
        changed.append(_placed(getattr(layer, name), "weight", 0, _head_runs(old, 1, ratio),
                               (int(heads), weight.shape[1]), 0.0, new=copied(1)))
    conv = layer.conv1d.weight
    changed.append(_placed(layer.conv1d, "weight", 0, value_rows, (channels, *conv.shape[1:]), 0.0,
                           new=copied(size, offset=2 * keys)))
    for name in ("dt_bias", "A_log"):
        changed.append(_placed(layer, name, 0, _head_runs(old, 1, ratio), (int(heads),), 0.0, new=copied(1)))
    out = layer.o_proj.weight
    changed.append(_placed(layer.o_proj, "weight", 1, _head_runs(old, size, ratio), (out.shape[0], int(heads) * size),
                           0.0))                                    # a new head's output: zero
    layer.v_heads, layer.value_size = int(heads), int(heads) * size
    layer.conv1d.in_channels = layer.conv1d.out_channels = layer.conv1d.groups = channels
    layer.in_proj_qkv.out_features = channels
    layer.in_proj_z.out_features = int(heads) * size
    layer.in_proj_b.out_features = layer.in_proj_a.out_features = int(heads)
    layer.o_proj.in_features = int(heads) * size
    return changed


def _deltanets(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    from ..nn import GatedDeltaNet

    return [(path, m) for path, m in model.named_modules() if isinstance(m, GatedDeltaNet)]


def _shapes(model: nn.Module, heads: int) -> None:
    """Every hybrid stack's recorded shape at ``heads`` value heads (a block made again reads it)."""
    from ..nn import HybridShape

    for module in model.modules():
        shape = getattr(module, "shape", None)
        if isinstance(shape, HybridShape):
            module.shape = dataclasses.replace(shape, linear_v_heads=int(heads))


def grow_heads(model: nn.Module, cfg, heads: int, seed: int = 0, check: bool = True,
               also: Sequence[object] = ()) -> Tuple[object, List[W.Changed], Callable[[], None]]:
    """``model``'s DeltaNet layers grown in place to ``heads`` value heads, every config its modules
    hold (and ``also``'s) changed in place. Returns the new config, what changed and an undo; with
    ``check``, ``Brain.moment`` before and after must agree, or it is undone and refused."""
    keys, values = value_heads(cfg)
    more = heads_config(cfg, heads)
    old = copy.copy(cfg)
    configs = W.configs_of(model, cfg) + [c for c in also if c is not None]
    device = next(model.parameters()).device
    probe = W.probe_inputs(cfg, device=device)
    before = W.outputs_of(model, probe) if check else None
    floor = W.rounding_floor(model, probe, before) if check else None
    changed: List[W.Changed] = []
    for path, layer in _deltanets(model):
        changed += grow_deltanet(layer, heads, seed, path)
    _shapes(model, heads)
    W.set_fields(configs, more, HEAD_FIELDS)

    def undo() -> None:
        take_back_heads(model, changed, values)
        W.set_fields(configs, old, HEAD_FIELDS)
    if check:
        after = W.outputs_of(model, probe)
        problems = W.compare(before, after, values, int(heads), floor=floor)
        if problems:
            undo()
            raise Refused("the brain with more value heads did not compute what it did: " + "; ".join(problems[:6]))
    return more, changed, undo


def take_back_heads(model: nn.Module, changed: Sequence[W.Changed], heads: int) -> None:
    """Every grown tensor narrowed to its old heads, and every layer's sizes as they were."""
    W.take_back(changed, [])
    for _, layer in _deltanets(model):
        size, keys = int(layer.v_dim), int(layer.key_size)
        channels = 2 * keys + int(heads) * size
        layer.v_heads, layer.value_size = int(heads), int(heads) * size
        layer.conv1d.in_channels = layer.conv1d.out_channels = layer.conv1d.groups = channels
        layer.in_proj_qkv.out_features = channels
        layer.in_proj_z.out_features = int(heads) * size
        layer.in_proj_b.out_features = layer.in_proj_a.out_features = int(heads)
        layer.o_proj.in_features = int(heads) * size
    _shapes(model, heads)


# ------------------------------------------------------------------ the trainer
def _grow_trainer(trainer, kind: str, size: int, budget, seed: int):
    """Either dimension grown on a trainer: model, slow target, narrative (the memory's), optimizer
    moments, config; checked through ``Brain.moment``; a ``Growth`` that ``take_back`` undoes."""
    from .ops import Growth, Refused as OpsRefused, _remember, check as budget_check

    cfg = W.own_config(trainer)
    try:
        if kind == "memory_width":
            grown_cfg, old_value = memory_config(cfg, size), int(cfg.memory_dim)
        else:
            grown_cfg, old_value = heads_config(cfg, size), value_heads(cfg)[1]
    except Refused as refused:
        raise OpsRefused(str(refused)) from None
    reference = W.reference_brain(grown_cfg)
    before_count = sum(p.numel() for p in trainer.model.parameters())
    after_count = sum(p.numel() for p in reference.parameters())
    what = (f"its memory from {old_value} to {size} wide" if kind == "memory_width"
            else f"its DeltaNet layers' value heads from {old_value} to {size}")
    budget_check(trainer, after_count - before_count, budget=budget, what=what)
    grow = grow_memory if kind == "memory_width" else grow_heads
    target = getattr(trainer, "target", None)
    narrative = getattr(trainer, "narrative", None)
    side_norms = (W.norms_of(target) if target is not None else []) + (
        W.norms_of(narrative) if narrative is not None else [])
    norms_now = cfg.width_norms
    try:
        grown_cfg, changed, undo_model = grow(trainer.model, cfg, size, seed)
    except Refused as refused:
        raise OpsRefused(str(refused)) from None
    side: List[W.Changed] = []
    if target is not None:
        # The slow copy grown identically, its modules by the brain's names.
        for name in getattr(target, "module_names", ()):
            module = target.modules_[name] if name in target.modules_ else None
            if module is None or getattr(reference, name, None) is None:
                continue
            if kind == "memory_width":
                side += W.grow_tree(module, getattr(reference, name), old_value, int(size), seed, prefix=name,
                                    layouts=MEMORY_LAYOUTS)
            else:
                for path, layer in _deltanets(module):
                    side += grow_deltanet(layer, size, seed, f"{name}.{path}")
                _shapes(module, size)
    if kind == "memory_width":
        cfg.width_norms = norms_now      # the slow copy's norms are the brain's, by its own paths
    if narrative is not None and kind == "memory_width":
        from ..memory import NarrativeCortex

        with torch.random.fork_rng(devices=[]), torch.device("meta"):
            narrative_reference = NarrativeCortex(grown_cfg)
        W.NORMS.clear()
        side += W.grow_tree(narrative, narrative_reference, old_value, int(size), seed, prefix="narrative",
                            layouts=MEMORY_LAYOUTS)
        cfg.width_norms = W.merged_norms(cfg, W.NORMS)
        W.NORMS.clear()
    # The narrative's moments too (it is trained beside the brain); the slow copy has none.
    kept: dict = {}                               # 8-bit states the growth restarted, for the undo
    restarted = W._moments(getattr(trainer, "optimizer", None), changed + side, kept)

    def undo() -> None:
        W.narrow_moments(getattr(trainer, "optimizer", None), changed + side, kept)
        undo_model()
        if kind == "memory_width":
            W.take_back(side, side_norms)
        elif target is not None:
            W.take_back(side, [])
            for name in getattr(target, "module_names", ()):
                module = target.modules_[name] if name in target.modules_ else None
                if module is not None:
                    take_back_heads(module, [], old_value)
    growth = Growth(kind, f"{what}, every region that reads it", parameters=int(after_count - before_count),
                    before={"memory_dim" if kind == "memory_width" else "value_heads": old_value},
                    after={"memory_dim" if kind == "memory_width" else "value_heads": int(size)},
                    restarted=restarted, undo=undo)
    if restarted:
        growth.detail += f"; {restarted} tensors' 8-bit moments restarted"
    return _remember(trainer, growth)


def widen_memory(trainer, size: int, budget=None, seed: int = 0):
    """The trainer's brain with its memory ``size`` wide (``grow_memory``), checked before it is kept."""
    return _grow_trainer(trainer, "memory_width", int(size), budget, seed)


def more_value_heads(trainer, heads: int, budget=None, seed: int = 0):
    """The trainer's brain with ``heads`` DeltaNet value heads (``grow_heads``), checked before it is kept."""
    return _grow_trainer(trainer, "value_heads", int(heads), budget, seed)
