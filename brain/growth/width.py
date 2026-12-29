"""The residual width grown: every region at a wider ``model_dim``, computing what it did.

``./hbp grow --width N`` (and a step of ``./hbp grow --to PRESET``): the width every region's
tokens have — the residual streams of the workspace, the self cortex, reading and speech, every
self region, memory's vectors — grown from ``D`` to ``W``, so a life born as ``small-donor``
(1,024) can grow to ``spark-donor``'s width (2,048) and ``spark-max``'s (2,560).

**What makes it exact.** New channels start at zero, and stay zero until training moves them:

* every map that *writes* the width (a linear layer's output rows, an embedding's columns, a
  learned token, a bias, a GRU's gate rows) gets zero there;
* every map that *reads* it gets new input columns of small random weights (a tenth of its own
  weights' spread): they multiply zeros at the moment of growth and change nothing, and they are
  what lets the new channels begin to matter (zero rows and zero columns together would leave
  them dead for ever);
* a width laid out as ``k`` blocks of ``D`` (attention's stacked q/k/v, a GRU's three gates, a
  map to ``2D`` that is split in two) grows each block at its end;
* attention keeps its head size and gains heads (``transformer_heads`` grows with the width,
  key/value heads in proportion), the new heads' values starting at zero, so their outputs are
  zero whatever the projection after them reads; rotary frequencies, which follow the head size,
  do not move; the donor's hybrid layers keep their heads (their head size is the donor's);
* a gated feed-forward's hidden units (not the width) grow as ``ops.widen`` grows them: copies of
  existing units' inputs with a little noise, their outputs at zero;
* **RMSNorm** over the wider vector divides by sqrt(D/W) of the old RMS: its gain times
  sqrt(D/W) and its epsilon times D/W (both kept, the epsilon through the config:
  ``model_dim_born``, ``nn.born_norms``) compute exactly what it did;
* **LayerNorm** cannot be compensated by its gain (its mean moves with the input), so it keeps
  its statistics on the channels it was born with (``nn.GrownLayerNorm``);
* what was computed from the width keeps the width it was born at (``config.born_width``):
  attention scales, the scene grid's positions (the born table, zero-padded), the cerebellum's
  mean squared surprise;
* a concatenation of the width with something else is laid out by its own segments (``LAYOUTS``).

The operation checks itself before it is kept: ``Brain.moment`` on fixed probe moments before and
after, every output equal to the old one on its old channels (to ``TOLERANCE``) and zero on the new;
otherwise it is undone, and refused with what differed.

**What else grows**: the slow target (EMA copy) identically, the optimizer's moments (kept in
place; new entries: a first moment of zero, a second moment of the tensor's mean), the trainer's
narrative cortex, the episodic stores' vectors (zero-padded: cosine recall finds what it found),
the people memory's tokens, the config (``model_dim``, ``transformer_heads``, ``kv_heads``, the
donor's recorded hidden size, ``model_dim_born``). Offload units follow (``ops._remember``).
``Growth.take_back`` narrows every tensor back to its old place and restores what was compensated.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

#: Outputs of a probe moment may differ from the old ones by at most this (relative to their scale),
#: or by ``ROUNDING`` times what one ulp of the norms moves them (``rounding_floor``), the larger.
TOLERANCE = 1e-5
#: New input columns' spread, as a share of the map's own weights' spread.
NOISE = 0.1
#: A concatenation of the width with something else: for a tensor (by the end of its name), the
#: segments of the dimension that grows, in order: "D" for the width, a number for a fixed part.
LAYOUTS: Dict[str, Dict[int, Tuple]] = {
    # The cingulate's control reads what is felt (the width), the monitored channels and conflict.
    "anterior_cingulate.control.0.weight": {1: ("D", "rest")},
    # Introspection reads memory (memory_dim) and the workspace (the width), standardised.
    "anterior_cingulate.introspection.head.0.weight": {1: ("rest", "D")},
    "anterior_cingulate.introspection.standardise.mean": {0: ("rest", "D")},
    "anterior_cingulate.introspection.standardise.square": {0: ("rest", "D")},
    # Reading how someone feels: their tokens and their words (each the width), and the cues.
    "temporoparietal.feeling.0.weight": {1: ("D", "D", "rest")},
    # The cerebellum's forward model of its own voice (round eight): what it said (the width), then when.
    "cerebellum.speech.predict.weight": {1: ("D", "rest")},
}
#: Maps whose new input columns get small random weights (they read the width).
READERS = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.GRUCell, nn.MultiheadAttention)


#: The norms grown in the current widening, by path (``nn.born_norms``'s record), filled by
#: ``grow_module`` and written into the config by ``widen_brain``.
NORMS: Dict[str, Dict[str, object]] = {}


class Refused(RuntimeError):
    """The width cannot be grown so (not wider, heads that do not divide, outputs that moved)."""


# ------------------------------------------------------------------ the configuration
def head_size(cfg) -> int:
    """The grown attention's head size: the width over its heads."""
    return int(cfg.model_dim) // int(cfg.transformer_heads)


def wider_config(cfg, width: int):
    """``cfg`` at residual width ``width``: heads grown to keep their size, key/value heads in
    proportion, the donor's recorded hidden size, the width it was born at kept."""
    width = int(width)
    dim = int(cfg.model_dim)
    if width <= dim:
        raise Refused(f"its width is {dim}; {width} is not wider")
    size = head_size(cfg)
    if width % size:
        raise Refused(f"{width} is not a whole number of its {size}-wide heads")
    heads = width // size
    changes = {"model_dim": width, "transformer_heads": heads,
               "model_dim_born": int(getattr(cfg, "model_dim_born", 0) or dim)}
    kv = getattr(cfg, "kv_heads", None)
    old_heads = int(cfg.transformer_heads)
    old_kv = int(kv) if kv else max(old_heads // 4, 1)
    new_kv = (old_kv * heads // old_heads if old_kv * heads % old_heads == 0 else 0) if kv else max(heads // 4, 1)
    # Each old query head must read the key/value head it read (``nn.GroupedQueryAttention``).
    if not new_kv or heads % new_kv or any(h // (old_heads // old_kv) != h // (heads // new_kv)
                                            for h in range(old_heads)):
        raise Refused(f"{heads} heads cannot keep each of its {old_heads} query heads on the key/value "
                      f"head it reads (set kv_heads, or grow to a width of more heads)")
    if kv:
        changes["kv_heads"] = int(new_kv)
    shape = getattr(cfg, "donor_shape", "") or ""
    if shape:
        record = json.loads(shape)
        record.setdefault("shape", {})["hidden"] = width
        changes["donor_shape"] = json.dumps(record, sort_keys=True)
    return dataclasses.replace(cfg, **changes)


# ------------------------------------------------------------------ placing old values
def _segments(old: int, new: int, dim: int, width: int, layout: Optional[Tuple]) -> List[Tuple[int, int, int]]:
    """``(old_start, new_start, length)`` runs of a dimension's old entries in its grown form."""
    if layout:
        rest = old - dim * sum(1 for s in layout if s == "D")
        runs, at_old, at_new = [], 0, 0
        for part in layout:
            length = dim if part == "D" else rest
            runs.append((at_old, at_new, length))
            at_old += length
            at_new += width if part == "D" else rest
        return runs
    if old % dim == 0 and new == old // dim * width and old // dim > 1:
        return [(k * dim, k * width, dim) for k in range(old // dim)]
    return [(0, 0, old)]


def place(old: torch.Tensor, shape: Sequence[int], dim: int, width: int, fill: float = 0.0,
          layouts: Optional[Dict[int, Tuple]] = None) -> Tuple[torch.Tensor, List[List[Tuple[int, int, int]]]]:
    """``old`` placed in a tensor of ``shape`` (``fill`` elsewhere), dimension by dimension, and the
    runs each dimension's old entries went to (``narrow`` takes them back)."""
    runs = []
    for axis, (o, n) in enumerate(zip(old.shape, shape)):
        runs.append([(0, 0, o)] if o == n else
                    _segments(o, n, dim, width, (layouts or {}).get(axis)))
    out = torch.full(tuple(shape), fill, dtype=old.dtype, device=old.device)
    index_old, index_new = _indices(runs, old.device)
    out[torch.meshgrid(*index_new, indexing="ij")] = old[torch.meshgrid(*index_old, indexing="ij")]
    return out, runs


def _indices(runs, device):
    olds = [torch.cat([torch.arange(a, a + n) for a, _, n in axis]).to(device) for axis in runs]
    news = [torch.cat([torch.arange(b, b + n) for _, b, n in axis]).to(device) for axis in runs]
    return olds, news


def narrow(grown: torch.Tensor, runs) -> torch.Tensor:
    """The old entries of a placed tensor (``place``'s runs), as they were."""
    olds, news = _indices(runs, grown.device)
    return grown[torch.meshgrid(*news, indexing="ij")].clone()


def new_mask(shape, runs, device) -> List[torch.Tensor]:
    """Per dimension, which indices of the grown tensor are new (True) and which held old entries."""
    masks = []
    for axis, size in enumerate(shape):
        mask = torch.ones(size, dtype=torch.bool, device=device)
        for _, b, n in runs[axis]:
            mask[b:b + n] = False
        masks.append(mask)
    return masks


# ------------------------------------------------------------------ growing one module
@dataclasses.dataclass
class Changed:
    """One tensor grown, or one size attribute changed: where it lives, its runs, and what to restore
    it to."""

    module: nn.Module
    name: str
    runs: list
    kind: str                      # parameter | buffer | attribute
    restore: Optional[object] = None     # a compensated tensor's old value (norms); an attribute's


def _generator(name: str, seed: int) -> torch.Generator:
    import zlib

    return torch.Generator().manual_seed(zlib.crc32(name.encode("utf-8")) ^ int(seed))


def _swiglu(module) -> bool:
    from ..nn import SwiGLU

    return isinstance(module, SwiGLU)


def roles(model: nn.Module) -> Dict[str, str]:
    """Attention's maps by their part in it: ``heads`` (their output rows are heads: new heads get
    random rows, so they can learn) and ``out`` (it reads the heads: new heads' columns start at
    zero, so a new head adds nothing until training opens it), by path."""
    from ..nn import GroupedQueryAttention

    found: Dict[str, str] = {}
    for path, module in model.named_modules():
        where = f"{path}." if path else ""
        if isinstance(module, GroupedQueryAttention):
            for name in ("q_proj", "k_proj", "v_proj"):
                found[where + name] = "heads"
            found[where + "o_proj"] = "out"
        elif isinstance(module, nn.MultiheadAttention):
            found[path] = "heads"
            found[where + "out_proj"] = "out"
    return found


def grow_module(module: nn.Module, reference: nn.Module, path: str, dim: int, width: int, seed: int,
                ratio: float, role: str = "", layouts: Optional[Dict[str, Dict[int, Tuple]]] = None) -> List[Changed]:
    """Grow ``module``'s own tensors to ``reference``'s shapes (the module the wider config makes,
    on the meta device), and its size attributes to ``reference``'s; returns what changed.
    ``layouts``: the concatenations of the dimension that grows (``LAYOUTS`` for the width)."""
    from ..nn import GrownLayerNorm, RMSNorm, ZeroCenteredRMSNorm

    changed: List[Changed] = []
    targets = dict(reference.named_parameters(recurse=False))
    targets.update(dict(reference.named_buffers(recurse=False)))
    for kind, table in (("parameter", module._parameters), ("buffer", module._buffers)):
        for name, tensor in list(table.items()):
            if tensor is None or name not in targets:
                continue
            shape = tuple(targets[name].shape)
            if tuple(tensor.shape) == shape:
                continue
            full = f"{path}.{name}" if path else name
            layouts_here = next((v for k, v in (LAYOUTS if layouts is None else layouts).items()
                                 if full.endswith(k)), None)
            data = tensor.detach()
            restore = None
            fill = 0.0
            factor = shape[-1] and tensor.shape[-1] / shape[-1]
            if isinstance(module, (RMSNorm,)) and name == "weight":
                restore = data.clone()
                data = data * factor ** 0.5
                fill = factor ** 0.5
                NORMS.setdefault("rms", {})[full.rsplit(".", 1)[0]] = factor
            elif isinstance(module, ZeroCenteredRMSNorm) and name == "weight":
                restore = data.clone()
                data = (1.0 + data.float()) * factor ** 0.5 - 1.0
                data = data.to(tensor.dtype)
                fill = factor ** 0.5 - 1.0
                NORMS.setdefault("rms", {})[full.rsplit(".", 1)[0]] = factor
            elif isinstance(module, nn.LayerNorm) and name == "weight":
                NORMS.setdefault("layer", {})[full.rsplit(".", 1)[0]] = int(getattr(module, "born", tensor.shape[-1]))
            elif name == "slot_log_sigma":
                fill = -30.0                   # no noise in channels that must stay zero
            grown, runs = place(data, shape, dim, width, fill, layouts_here)
            masks = new_mask(shape, runs, grown.device)
            generator = _generator(full, seed)
            heads = role == "heads" and name in ("weight", "in_proj_weight")
            if heads and grown.dim() == 2:
                # New heads' rows: random, of the map's own spread (their outputs are read by
                # columns that start at zero, ``out``).
                spread = float(data.float().std()) if data.numel() > 1 else 0.02
                rows = masks[0].nonzero().flatten()
                grown[rows] = (torch.randn(grown[rows].shape, generator=generator) * spread).to(grown)
            if isinstance(module, READERS) and grown.dim() >= 2 and name.endswith("weight") \
                    and not _swiglu_down(module, path) and role != "out":
                # New input columns (every axis but the first) of a map that reads the width.
                spread = float(data.float().std()) if data.numel() > 1 else 0.02
                noise = torch.randn(grown.shape, generator=generator) * (spread * NOISE)
                kept_rows = ~masks[0].cpu().view(-1, *[1] * (grown.dim() - 1))
                anywhere = torch.zeros(grown.shape, dtype=torch.bool)
                for axis in range(1, grown.dim()):
                    view = [1] * grown.dim()
                    view[axis] = -1
                    anywhere = anywhere | masks[axis].cpu().view(view)
                where = kept_rows & anywhere
                grown[where.to(grown.device)] = noise.to(grown)[where]
            if _swiglu_hidden(module, path, name):
                # A gated feed-forward's new hidden units: copies of existing units' inputs.
                rows = masks[0].nonzero().flatten()
                if len(rows):
                    old_rows = [r for r in range(grown.shape[0]) if not bool(masks[0][r])]
                    pick = torch.tensor(old_rows)[torch.randint(0, len(old_rows), (len(rows),), generator=generator)]
                    spread = float(data.float().std()) * 1e-2
                    grown[rows] = grown[pick.to(grown.device)] + (
                        torch.randn(grown[rows].shape, generator=generator) * spread).to(grown)
            if kind == "parameter":
                tensor.grad = None
                tensor.data = grown.contiguous()
            else:
                module._buffers[name] = grown.contiguous()
            changed.append(Changed(module, name, runs, kind, restore))
    grew = any(c.name == "weight" for c in changed)
    if isinstance(module, nn.LayerNorm) and grew:
        born = int(getattr(module, "born", 0) or module.normalized_shape[-1])
        module.__class__ = GrownLayerNorm
        module.born = born
    if isinstance(module, (RMSNorm, ZeroCenteredRMSNorm)) and grew:
        factor = int(changed[0].runs[-1][-1][2]) / int(module.weight.shape[-1])
        module.eps = module.eps * factor
        module._born_eps = True
    for key, value in vars(reference).items():
        if key.startswith("_") or key in ("training", "eps", "born") \
                or not isinstance(value, (int, float, tuple, bool)):
            continue
        if getattr(module, key, None) != value and hasattr(module, key):
            # Its heads, sizes and the like, as the wider module has them (taken back with its tensors).
            changed.append(Changed(module, key, [], "attribute", getattr(module, key)))
            setattr(module, key, value)
    return changed


def _swiglu_hidden(module, path, name) -> bool:
    """A gated feed-forward's gate or up projection (rows are its hidden units)."""
    return isinstance(module, nn.Linear) and path.rsplit(".", 1)[-1] in ("gate_proj", "up_proj") \
        and name == "weight" and ".ffn" in "." + path


def _swiglu_down(module, path) -> bool:
    """A gated feed-forward's down projection: its new inputs are new hidden units (outputs zero)."""
    return isinstance(module, nn.Linear) and path.endswith("down_proj") and ".ffn" in "." + path


#: Heads made again as a pair in the current widening (``factor_heads``): ``(parent, name, old, new)``,
#: filled by ``grow_tree`` and taken back by ``unfactor_heads``.
SWAPPED: List[Tuple[nn.Module, str, nn.Module, nn.Module]] = []


def factor_heads(model: nn.Module, reference: nn.Module, seed: int = 0) -> List[Tuple[nn.Module, str, nn.Module, nn.Module]]:
    """Where the wider brain's training head is a rank-wide pair (``nn.projection_head`` in a brain wider
    than its rank) and ``model``'s a full ``Linear`` (a brain no wider than the rank, grown past it):
    the ``Linear`` made, in place, the pair at its own width that computes exactly what it did — the
    first map the identity onto its first rows (its other rows small and random, so they can learn),
    the second its weight and bias in its first columns (the rest zero). The pair then grows as any
    map. Returns what was swapped, to take back (``unfactor_heads``)."""
    swapped = []
    references = dict(reference.named_modules())
    for path, module in list(model.named_modules()):
        other = references.get(path)
        if not (isinstance(module, nn.Linear) and isinstance(other, nn.Sequential) and len(other) == 2
                and all(isinstance(m, nn.Linear) for m in other)):
            continue
        rank, wide_in = int(other[0].out_features), int(module.in_features)
        if rank < wide_in:
            raise Refused(f"{path}: a head {wide_in} wide cannot become one of rank {rank} as it was")
        weight = module.weight.detach()
        first = nn.Linear(wide_in, rank, bias=False).to(device=weight.device, dtype=weight.dtype)
        second = nn.Linear(rank, int(module.out_features), bias=module.bias is not None).to(
            device=weight.device, dtype=weight.dtype)
        generator = _generator(path + ".factor", seed)
        spread = float(weight.float().std()) * NOISE if weight.numel() > 1 else 0.0
        with torch.no_grad():
            first.weight.zero_()
            first.weight[:wide_in, :wide_in] = torch.eye(wide_in, dtype=weight.dtype, device=weight.device)
            if rank > wide_in:
                first.weight[wide_in:] = (torch.randn((rank - wide_in, wide_in), generator=generator)
                                          * spread).to(first.weight)
            second.weight.zero_()
            second.weight[:, :wide_in] = weight
            if module.bias is not None:
                second.bias.copy_(module.bias.detach())
        first.weight.requires_grad_(module.weight.requires_grad)
        second.requires_grad_(module.weight.requires_grad)
        pair = nn.Sequential(first, second)
        parent_path, _, name = path.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, name, pair)
        swapped.append((parent, name, module, pair))
    return swapped


def unfactor_heads(swapped: Sequence[Tuple[nn.Module, str, nn.Module, nn.Module]]) -> None:
    """The full heads ``factor_heads`` replaced, back in their places."""
    for parent, name, old, _ in reversed(list(swapped)):
        setattr(parent, name, old)


def grow_tree(model: nn.Module, reference: nn.Module, dim: int, width: int, seed: int = 0,
              prefix: str = "", layouts: Optional[Dict[str, Dict[int, Tuple]]] = None) -> List[Changed]:
    """Every module of ``model`` grown to its counterpart in ``reference`` (by name), the dimension
    ``dim`` -> ``width`` laid out by ``layouts`` where it is concatenated (``LAYOUTS``: the width's);
    a full training head whose counterpart is a rank-wide pair made one first (``factor_heads``,
    recorded in ``SWAPPED``)."""
    SWAPPED.extend(factor_heads(model, reference, seed))
    ratio = dim / width
    references = dict(reference.named_modules())
    parts = roles(model)
    changed: List[Changed] = []
    for path, module in list(model.named_modules()):
        other = references.get(path)
        if other is None:
            continue
        full = ".".join(p for p in (prefix.rstrip("."), path) if p)
        changed += grow_module(module, other, full, dim, width, seed, ratio, parts.get(path, ""), layouts)
    return changed


def take_back(changed: Sequence[Changed], born_norms: Sequence[Tuple[nn.Module, float, type, int]]) -> None:
    """Every grown tensor narrowed to its old place (and a compensated one to its old value), and every
    size attribute changed with them as it was."""
    for item in reversed(list(changed)):
        if item.kind == "attribute":
            setattr(item.module, item.name, item.restore)
            continue
        table = item.module._parameters if item.kind == "parameter" else item.module._buffers
        tensor = table[item.name]
        old = item.restore if item.restore is not None else narrow(tensor.detach(), item.runs)
        if item.kind == "parameter":
            tensor.grad = None
            tensor.data = old.contiguous()
        else:
            item.module._buffers[item.name] = old.contiguous()
    for module, eps, cls, born in born_norms:
        module.eps = eps
        module.__class__ = cls
        if hasattr(module, "_born_eps") and born == 0:
            del module._born_eps


# ------------------------------------------------------------------ the probe
def probe_inputs(cfg, batch: int = 2, seed: int = 0, device=None) -> Dict[str, torch.Tensor]:
    """Fixed moments for the self-check: words, telemetry, drives and its own state (no senses:
    borrowed ones see blank tokens, as a conversation with the camera off)."""
    from ..selfhood.interoception import CHANNELS

    generator = torch.Generator().manual_seed(seed)
    out = {"text": torch.randint(1, 50, (batch, int(cfg.text_tokens)), generator=generator),
           "sensors": torch.zeros(batch, int(cfg.sensor_dim)),
           "telemetry": torch.rand(batch, int(cfg.telemetry_dim), generator=generator),
           "drives": torch.rand(batch, int(cfg.drive_dim), generator=generator),
           "age_fraction": torch.full((batch, 1), 0.3), "language_gate": torch.ones(batch, 1),
           "interoception": torch.rand(batch, len(CHANNELS), generator=generator)}
    from .. import modalities

    grown = getattr(cfg, "senses", "grown") != "pretrained"
    if grown and modalities.sees(cfg):          # a grown eye needs frames: a still grey window
        out["video"] = torch.full((batch, int(cfg.video_frames), 3, int(cfg.image_size), int(cfg.image_size)), 0.5)
    if grown and modalities.hears(cfg):         # and a grown ear sound: a quiet one
        out["audio"] = torch.randn(batch, int(cfg.audio_samples), generator=generator) * 0.01
    out = {k: v.to(device) if device is not None else v for k, v in out.items()}
    return {"video": None, "audio": None, **out}


@torch.no_grad()
def outputs_of(model: nn.Module, inputs: Dict[str, object]) -> Dict[str, torch.Tensor]:
    """``Brain.moment``'s tensor outputs on ``inputs``, the brain left as it was (evaluation mode,
    its buffers and self-monitor put back, the random stream kept: ``continuity_of_self.quiet``)."""
    from ..eval.continuity_of_self import quiet

    with quiet(model):
        torch.manual_seed(0)
        out = model.moment(text_target=inputs.get("text"), **inputs)
    return {k: v.detach().float().cpu() for k, v in flatten(out).items()}


def flatten(value, prefix: str = "") -> Dict[str, torch.Tensor]:
    """Every tensor in a nest of dicts, lists and tuples, by its path."""
    out: Dict[str, torch.Tensor] = {}
    if torch.is_tensor(value):
        out[prefix] = value
    elif isinstance(value, dict):
        for key, item in value.items():
            out.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            out.update(flatten(item, f"{prefix}.{index}"))
    return out


@torch.no_grad()
def rounding_floor(model: nn.Module, inputs: Dict[str, object],
                   before: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """How far each output moves when every norm's gain moves by one unit in the last place of its
    dtype: what rounding alone does to this brain's outputs (a deep stack amplifies it; on the test
    suite's tiny brain one ulp moves its logits by ~4e-4). A widened brain is "the same to
    rounding" when it is within ``ROUNDING`` times this."""
    from ..nn import RMSNorm, ZeroCenteredRMSNorm

    held = []
    for module in model.modules():
        if isinstance(module, (RMSNorm, ZeroCenteredRMSNorm, nn.LayerNorm)) and getattr(module, "weight", None) is not None:
            weight = module.weight
            held.append((weight, weight.detach().clone()))
            ulp = torch.finfo(weight.dtype).eps
            scale = (1.0 + weight) if isinstance(module, ZeroCenteredRMSNorm) else weight
            weight.add_(scale * ulp)
    try:
        nudged = outputs_of(model, inputs)
    finally:
        for weight, value in held:
            weight.copy_(value)
    return {k: float((v - nudged[k]).abs().max()) if k in nudged and nudged[k].shape == v.shape and v.numel()
            else 0.0 for k, v in before.items()}


#: A widened brain's outputs may move by this many times what one ulp of its norms moves them.
ROUNDING = 10.0


#: Outputs as wide as a head is (``nn.HEAD_RANK`` at most), not as the brain: which words the
#: striatum heard (``Brain.encode``'s ``heard_words``, ``basal_ganglia.WordAttention``). They grow
#: with the brain up to the rank and no further.
RANK_WIDE = ("heard_words",)


def compare(before: Dict[str, torch.Tensor], after: Dict[str, torch.Tensor], dim: int, width: int,
            tolerance: float = TOLERANCE, floor: Optional[Dict[str, float]] = None) -> List[str]:
    """What differs: each output's old channels against the old output, its new channels against
    zero (an output of the width's size, or of a head's: ``RANK_WIDE``); empty when the wider brain
    computes what it did, to ``tolerance`` of the output's scale or ``ROUNDING`` times its rounding
    ``floor``."""
    from ..nn import HEAD_RANK

    problems = []
    for key, old in before.items():
        new = after.get(key)
        if new is None:
            problems.append(f"{key}: missing")
            continue
        if new.shape != old.shape:
            capped = key in RANK_WIDE and old.shape[-1] == min(dim, HEAD_RANK) \
                and new.shape[-1] == min(width, HEAD_RANK)
            if new.dim() == old.dim() and new.shape[:-1] == old.shape[:-1] \
                    and (new.shape[-1] * dim == old.shape[-1] * width or capped):
                kept = old.shape[-1]          # the width, or a width that grows with it
                extra = float(new[..., kept:].abs().max()) if new[..., kept:].numel() else 0.0
                new = new[..., :kept]
                if extra > max(tolerance * max(1.0, float(old.abs().max())),
                               ROUNDING * float((floor or {}).get(key, 0.0))):
                    problems.append(f"{key}: its new channels are {extra:.2e}, not zero")
            else:
                problems.append(f"{key}: {tuple(old.shape)} -> {tuple(new.shape)}")
                continue
        scale = max(1.0, float(old.abs().max())) if old.numel() else 1.0
        worst = float((new - old).abs().max()) if old.numel() else 0.0
        allowed = max(tolerance * scale, ROUNDING * float((floor or {}).get(key, 0.0)))
        if worst > allowed:
            problems.append(f"{key}: differs by {worst:.2e} (allowed {allowed:.2e})")
    return problems


# ------------------------------------------------------------------ the brain, the trainer
def reference_brain(cfg):
    """The brain the wider config makes, on the meta device (its shapes and size attributes)."""
    from ..brain import Brain

    with torch.random.fork_rng(devices=[]), torch.device("meta"):
        return Brain(cfg)


def norms_of(model: nn.Module) -> List[Tuple[nn.Module, float, type, int]]:
    """Every norm's epsilon, class and mark, to put back (``take_back``)."""
    from ..nn import RMSNorm, ZeroCenteredRMSNorm

    return [(m, m.eps, type(m), int(getattr(m, "_born_eps", 0))) for m in model.modules()
            if isinstance(m, (RMSNorm, ZeroCenteredRMSNorm, nn.LayerNorm))]


#: The config's fields the width changes.
FIELDS = ("model_dim", "transformer_heads", "kv_heads", "donor_shape", "model_dim_born", "width_norms")


def merged_norms(cfg, grown: Dict[str, Dict[str, object]]) -> str:
    """``cfg.width_norms`` with this widening's norms added: a LayerNorm keeps the width it was
    first born over, an RMSNorm's epsilon factors multiply."""
    record = json.loads(getattr(cfg, "width_norms", "") or "{}")
    layers, rms = record.setdefault("layer", {}), record.setdefault("rms", {})
    for path, born in grown.get("layer", {}).items():
        layers.setdefault(path, int(born))
    for path, factor in grown.get("rms", {}).items():
        rms[path] = float(rms.get(path, 1.0)) * float(factor)
    return json.dumps(record, sort_keys=True)


def configs_of(model: nn.Module, cfg) -> List[object]:
    """Every config object ``model``'s modules hold (they keep a reference), ``cfg`` first."""
    found = [cfg]
    for module in model.modules():
        held = getattr(module, "cfg", None)
        if held is not None and dataclasses.is_dataclass(held) and all(held is not f for f in found):
            found.append(held)
    return found


def set_fields(configs: Sequence[object], source, fields: Sequence[str] = FIELDS) -> None:
    """``fields`` (the width's ``FIELDS``) of each config set to ``source``'s, in place (the modules
    see them at once)."""
    for held in configs:
        for field in fields:
            setattr(held, field, getattr(source, field))


def redraw_connectome(model: nn.Module, cfg) -> List[Changed]:
    """The connectome's fixed random sketches drawn as a brain made at ``cfg`` draws them (they are
    not saved: a widened brain made again must sketch the same), and its running evidence, gathered
    through the old sketches, started over. Its pathways (its weights) are kept as widened."""
    from ..regions.connectome import for_brain

    connectome = getattr(model, "connectome", None)
    if connectome is None:
        return []
    with torch.random.fork_rng(devices=[]):
        fresh = for_brain(cfg)
    changed = []
    for name, value in fresh.named_buffers(recurse=False):
        old = connectome._buffers.get(name)
        if old is None:
            continue
        drawn = name.startswith("sketch_")
        if drawn or old.shape == value.shape:
            changed.append(Changed(connectome, name, [], "buffer", restore=old.detach().clone()))
            connectome._buffers[name] = (value if drawn else torch.zeros_like(old)).to(old.device, old.dtype)
    return changed


def widen_brain(model: nn.Module, cfg, width: int, seed: int = 0, check: bool = True,
                also: Sequence[object] = ()) -> Tuple[object, List[Changed], Callable[[], None]]:
    """``model`` (a ``Brain`` of ``cfg``) grown in place to residual width ``width``, its config
    (every config object its modules hold, and ``also``'s) changed in place. Returns a copy of the
    wider config, what changed and an undo. With ``check``, ``Brain.moment`` on probe moments before
    and after must agree (``compare``), or it is undone and refused."""
    dim = int(cfg.model_dim)
    wide = wider_config(cfg, width)
    old = copy.copy(cfg)
    configs = configs_of(model, cfg) + [c for c in also if c is not None]
    device = next(model.parameters()).device
    probe = probe_inputs(cfg, device=device)
    before = outputs_of(model, probe) if check else None
    floor = rounding_floor(model, probe, before) if check else None
    norms = norms_of(model)
    NORMS.clear()
    SWAPPED.clear()
    changed = grow_tree(model, reference_brain(wide), dim, int(width), seed)
    swapped = list(SWAPPED)
    wide.width_norms = merged_norms(cfg, NORMS)
    set_fields(configs, wide)
    changed += redraw_connectome(model, wide)

    def undo() -> None:
        take_back(changed, norms)
        unfactor_heads(swapped)
        set_fields(configs, old)
    if check:
        after = outputs_of(model, probe)
        problems = compare(before, after, dim, int(width), floor=floor)
        if problems:
            undo()
            raise Refused("the wider brain did not compute what it did: " + "; ".join(problems[:6]))
    undo.swapped = swapped  # type: ignore[attr-defined]
    return wide, changed, undo


def held_modules(trainer) -> List[Tuple[str, nn.Module]]:
    """The modules a trainer holds besides its brain, slow copy, narrative and teacher (its negative
    banks for contrast, a readout's, a world model's, and whatever comes next), found by looking at
    what it holds rather than listed: every ``nn.Module`` among its attributes, or in a dict, list
    or tuple of them, with no parameter of the brain's."""
    owned = {id(t) for part in ("model", "target", "narrative") if isinstance(getattr(trainer, part, None), nn.Module)
             for t in [*getattr(trainer, part).parameters(), *getattr(trainer, part).buffers()]}
    out: List[Tuple[str, nn.Module]] = []
    for key, value in vars(trainer).items():
        if key in ("model", "target", "narrative", "teacher") or key.startswith("__"):
            continue
        items = (list(value.items()) if isinstance(value, dict) else
                 list(enumerate(value)) if isinstance(value, (list, tuple)) else [(None, value)])
        for sub, item in items:
            if isinstance(item, nn.Module) and not any(id(t) in owned for t in [*item.parameters(), *item.buffers()]):
                out.append((key if sub is None else f"{key}.{sub}", item))
    return out


def grow_held(trainer, dim: int, width: int) -> List[Changed]:
    """Every tensor of the trainer's own modules (``held_modules``) whose last axis is the width
    (a bank of past states or projections, ``(entries, dim)``): grown to ``width``, the new channels
    zero (the brain's are zero at the moment of growth, so every stored entry is still what the
    brain would give). A bank whose last axis only happens to equal the width would grow too; the
    trainer holds none (``tests/test_growing_up_wider.py`` checks against a trainer made wide)."""
    changed: List[Changed] = []
    for _, holder in held_modules(trainer):
        for module in holder.modules():
            for kind, table in (("parameter", module._parameters), ("buffer", module._buffers)):
                for name, tensor in list(table.items()):
                    if tensor is None or tensor.dim() < 1 or tensor.shape[-1] != int(dim):
                        continue
                    shape = tuple(tensor.shape[:-1]) + (int(width),)
                    runs = [[(0, 0, n)] for n in tensor.shape[:-1]] + [[(0, 0, int(dim))]]
                    grown = torch.zeros(shape, dtype=tensor.dtype, device=tensor.device)
                    grown[..., :int(dim)] = tensor.detach()
                    if kind == "parameter":
                        tensor.data = grown
                    else:
                        module._buffers[name] = grown
                    changed.append(Changed(module, name, runs, kind))
    return changed


def train_pairs(trainer, swapped: Sequence[Tuple[nn.Module, str, nn.Module, nn.Module]]) -> Callable[[], None]:
    """The optimizer and the trainer's clipping list training each factored head's pair where its full
    head was trained (its weight's place taken by both maps' weights, its bias's by the second's; the
    pair's moments start at none); returns how to put the full heads back in their places, with the
    moments they had. The group names (a checkpoint's layout) follow both ways."""
    optimizer = getattr(trainer, "optimizer", None)
    if optimizer is None or not swapped:
        return lambda: None
    instead: Dict[int, List[nn.Parameter]] = {}
    back: Dict[int, List[nn.Parameter]] = {}
    kept: Dict[nn.Parameter, dict] = {}
    for _, _, old, pair in swapped:
        first, second = pair[0], pair[1]
        instead[id(old.weight)] = [first.weight, second.weight]
        back[id(first.weight)], back[id(second.weight)] = [old.weight], []
        if old.bias is not None:
            instead[id(old.bias)] = [second.bias]
            back[id(second.bias)] = [old.bias]
        kept.update({p: optimizer.state.pop(p) for p in old.parameters() if p in optimizer.state})

    def replace(mapping: Dict[int, List[nn.Parameter]]) -> None:
        for group in optimizer.param_groups:
            group["params"] = [q for p in group["params"] for q in mapping.get(id(p), [p])]
        if hasattr(trainer, "_trainable"):
            trainer._trainable = [q for p in trainer._trainable for q in mapping.get(id(p), [p])]
        if hasattr(trainer, "_name_groups"):
            trainer._group_names = trainer._name_groups(optimizer.param_groups)

    replace(instead)

    def undo() -> None:
        for _, _, _, pair in swapped:
            for p in pair.parameters():
                optimizer.state.pop(p, None)
        replace(back)
        optimizer.state.update(kept)
    return undo


def _plain(state: dict, shape: Sequence[int]) -> bool:
    """A parameter's optimizer state is plain moments of ``shape``: every tensor in it (but a step
    count) of that shape, in floats — plain AdamW's, and bitsandbytes' for a parameter too small to
    quantize. An 8-bit state is not (bitsandbytes' codes, block scales and code maps; torchao's
    quantized tensors): it cannot be laid out or narrowed entry by entry."""
    return all(not torch.is_tensor(v) or v.numel() <= 1 or
               (type(v) is torch.Tensor and tuple(v.shape) == tuple(shape) and v.is_floating_point())
               for v in state.values())


def _moments(optimizer, changed: Sequence[Changed], kept: Optional[dict] = None) -> int:
    """The optimizer's moments of every grown parameter laid out as it was grown (new entries: a
    first moment of zero, a second of the tensor's mean); a state that is not plain (``_plain``)
    restarts, kept in ``kept`` (by parameter) for the undo to give back (``narrow_moments``).
    Returns how many restarted."""
    from .ops import SECOND_MOMENTS

    restarted = 0
    if optimizer is None:
        return 0
    for item in changed:
        if item.kind != "parameter":
            continue
        param = item.module._parameters[item.name]
        state = optimizer.state.get(param)
        if not state:
            continue
        old = tuple(sum(n for _, _, n in axis) for axis in item.runs)
        if not _plain(state, old):
            popped = optimizer.state.pop(param, None)
            if kept is not None and popped is not None:
                kept[param] = popped
            restarted += 1
            continue
        for key, value in list(state.items()):
            if not torch.is_tensor(value) or value.numel() <= 1:
                continue
            shape = tuple(param.shape)
            if tuple(value.shape) == shape:
                continue
            fill = float(value.float().mean()) if key in SECOND_MOMENTS else 0.0
            out = torch.full(shape, fill, dtype=value.dtype, device=value.device)
            olds, news = _indices(item.runs, value.device)
            out[torch.meshgrid(*news, indexing="ij")] = value[torch.meshgrid(*olds, indexing="ij")]
            state[key] = out
    return restarted


def narrow_moments(optimizer, changed: Sequence[Changed], kept: Optional[dict] = None) -> None:
    """``_moments`` undone, before the parameters are narrowed (``take_back``): every grown parameter's
    plain moments narrowed to its old entries, so the optimizer steps it at its old shape (before any
    step, exactly the moments it had). A state that is not plain (an 8-bit one, made at the wider
    shape by a step since) cannot be narrowed: it goes, and the state the growth restarted (``kept``)
    comes back as it was, or the optimizer starts it again at the old shape."""
    if optimizer is None:
        return
    for item in changed:
        if item.kind != "parameter":
            continue
        param = item.module._parameters[item.name]
        state = optimizer.state.get(param)
        if state:
            if _plain(state, tuple(param.shape)):
                for key, value in list(state.items()):
                    if torch.is_tensor(value) and value.numel() > 1:
                        state[key] = narrow(value, item.runs)
            else:
                optimizer.state.pop(param, None)
        if kept and param in kept:
            optimizer.state[param] = kept.pop(param)


def pad_store(store, width: int) -> int:
    """An episodic store's vectors zero-padded to ``width`` (cosine recall finds what it found);
    returns the old width. Its archive's narrower vectors are padded as they are read."""
    old = int(store.dim)
    if width <= old:
        return old
    store.vectors = torch.nn.functional.pad(store.vectors, (0, width - old))
    store.dim = int(width)
    return old


def narrow_store(store, width: int) -> None:
    """``pad_store`` taken back."""
    store.vectors = store.vectors[:, :width].contiguous()
    store.dim = int(width)


def own_config(trainer):
    """The trainer's config, made its own first: a night's trainer may share its config object with
    the living brain (``live_in_world.py``), which must not grow wider until the morning
    (``ops.follow``). Every module of the trainer's brain, slow copy and narrative that held the
    shared one holds the copy; returns it."""
    shared = trainer.cfg
    own = copy.copy(shared)
    parts = [trainer.model, getattr(trainer, "narrative", None), getattr(trainer, "target", None)]
    for part in parts:
        if part is None:
            continue
        for module in part.modules():
            if getattr(module, "cfg", None) is shared:
                module.cfg = own
    trainer.cfg = own
    return own


def widen(trainer, width: int, budget=None, stores: Sequence = (), people: Sequence = (), seed: int = 0):
    """The trainer's brain grown to residual width ``width`` — model, slow target, narrative,
    optimizer moments, stores, the people memory's tokens and the config — checked by
    ``Brain.moment`` before it is kept; a ``Growth`` that ``take_back`` undoes."""
    from .ops import Growth, Refused as OpsRefused, _remember, check as budget_check

    cfg = own_config(trainer)
    dim = int(cfg.model_dim)
    try:
        wide = wider_config(cfg, width)
    except Refused as refused:
        raise OpsRefused(str(refused)) from None
    before_count = sum(p.numel() for p in trainer.model.parameters())
    reference = reference_brain(wide)
    after_count = sum(p.numel() for p in reference.parameters())
    budget_check(trainer, after_count - before_count, budget=budget,
                 what=f"its width from {dim} to {width}")
    try:
        wide, changed, undo_model = widen_brain(trainer.model, cfg, width, seed)
    except Refused as refused:
        raise OpsRefused(str(refused)) from None
    # Heads made pairs as they crossed their rank (``factor_heads``): trained in their full heads' place.
    rejoin = train_pairs(trainer, getattr(undo_model, "swapped", ()))
    SWAPPED.clear()
    target = getattr(trainer, "target", None)
    norms_now = cfg.width_norms
    target_changed: List[Changed] = []
    side_norms = (norms_of(target) if target is not None else []) + (
        norms_of(trainer.narrative) if getattr(trainer, "narrative", None) is not None else [])
    if target is not None:
        # The slow copy grown identically: its modules are the brain's, by the same names (the same
        # draws, so it computes what the brain does at the moment of growth).
        for name in getattr(target, "module_names", ()):
            module = target.modules_[name] if name in target.modules_ else None
            if module is not None and getattr(reference, name, None) is not None:
                target_changed += grow_tree(module, getattr(reference, name), dim, int(width), seed, prefix=name)
    cfg.width_norms = norms_now          # the slow copy's norms are the brain's, by its own paths
    narrative = getattr(trainer, "narrative", None)
    narrative_changed: List[Changed] = []
    if narrative is not None:
        from ..memory import NarrativeCortex

        with torch.random.fork_rng(devices=[]), torch.device("meta"):
            narrative_reference = NarrativeCortex(wide)
        NORMS.clear()
        narrative_changed = grow_tree(narrative, narrative_reference, dim, int(width), seed, prefix="narrative")
        cfg.width_norms = merged_norms(cfg, NORMS)
    NORMS.clear()
    side_swapped = list(SWAPPED)                  # the slow copy's heads, made pairs as the brain's were
    SWAPPED.clear()
    # The trainer's own banks of past states (its negatives for contrast), found, not listed.
    held_changed = grow_held(trainer, dim, int(width))
    kept: dict = {}                               # 8-bit states the growth restarted, for the undo
    restarted = _moments(getattr(trainer, "optimizer", None), changed + narrative_changed, kept)
    held = [s for s in dict.fromkeys([getattr(trainer, "episodic", None), *stores]) if s is not None]
    padded = [(store, pad_store(store, int(width))) for store in held]
    saved = [(memory, dict(memory.vectors)) for memory in people]
    for memory, _ in saved:
        memory.vectors = {pid: np.pad(v, (0, int(width) - v.size)) if v.size == dim else v
                          for pid, v in memory.vectors.items()}

    def undo() -> None:
        narrow_moments(getattr(trainer, "optimizer", None), changed + narrative_changed, kept)
        undo_model()
        rejoin()
        take_back(target_changed + narrative_changed + held_changed, side_norms)
        unfactor_heads(side_swapped)
        for store, old_width in padded:
            narrow_store(store, old_width)
        for memory, vectors in saved:
            memory.vectors = vectors
    added = after_count - before_count
    growth = Growth("width", f"its width grew from {dim} to {width} channels, every region",
                    parameters=int(added), before={"model_dim": dim}, after={"model_dim": int(width)},
                    restarted=restarted, undo=undo)
    if restarted:
        growth.detail += f"; {restarted} tensors' 8-bit moments restarted"
    return _remember(trainer, growth)


@contextlib.contextmanager
def untouched_rng():
    """The global random stream as it was, after."""
    with torch.random.fork_rng(devices=[]):
        yield


def copy_brain(model: nn.Module) -> nn.Module:
    """A deep copy (tests and measurements)."""
    return copy.deepcopy(model)
