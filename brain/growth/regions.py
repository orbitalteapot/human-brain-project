"""The anatomical regions grow too: more units, or a layer of their own, where one needs it.

The workspace and the self cortex grow by ``ops.py``. Every other region of the anatomy (the
regions the lesion study takes out one by one: ``brain/eval/lesions.py``, docs/lesions.md) was
born at its size and kept it. Here each region's own layers can grow, in the same two ways and
under the same rules:

**Where a region can grow** (``sites``). Two shapes are found in a region's own modules:

* **a stack** of transformer blocks (``layers`` of blocks with ``attention.o_proj`` and a gated
  feed-forward: the visual cortex's frame and temporal encoders, the auditory cortex's, the
  language cortex's reader). It grows as the workspace does: a block appended as a copy of its
  last with both output projections at zero (``deepen_site``), or new feed-forward units in every
  block from the same draws, their outgoing weights at zero (``widen_site``, ``ops.Widening``).
* **a feed-forward** of its own: an ``nn.Sequential`` whose first linear layer, an element-wise
  activation (GELU, ReLU, SiLU, tanh, sigmoid, Mish), any dropout and a second linear layer make a
  hidden layer (the cerebellum's world model, the hippocampus' encoders, the amygdala's appraisal,
  the motor cortex's state, ...). It grows **wider**: new hidden units, each taking an existing
  unit's incoming weights with a little noise and outgoing weights of zero; tried first as a
  feed-forward of their own beside it (added at its second layer's output), folded in once kept.
  It grows **deeper**: a residual layer of its own appended at its end, ``x + down(act(up(norm
  x)))`` with ``down`` at zero.

Each is function-preserving at the moment it grows (exactly for a new layer, to float rounding
for new units, whose sums run over more terms of which the new ones are zeros), refused past the
budget (``ops.check``), recorded on the trainer (``ops._remember``) so the night can lesion it,
keep it, undo it or settle it, and followed by the slow target (EMA copy) where the region has
one.

**It stays that region.** What grows is put inside the region's own module, at the path it grew
at: the lesion study, which takes a region out by its module (``brain/eval/lesions.py``:
``parts_of`` is the brain's top-level regions, every way into one returns its mean), finds a grown
region whole, its new layer and units with it.

**It rebuilds as it grew** (``record``, ``regrow``). The shape every site grew to is kept in the
config (``cfg.grown_regions``: JSON, ``{path: {"layers"|"hidden"|"residual": n}}``), so a brain
made from it (a checkpoint's sidecar, the meta device's counting, the living brain in the
morning: ``ops.follow``) has the grown modules before its weights load. Making them draws nothing
from the random stream.
"""

from __future__ import annotations

import contextlib
import copy
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from . import ops

#: The element-wise activations a hidden layer may have between its two linear layers.
ACTIVATIONS = (nn.GELU, nn.ReLU, nn.SiLU, nn.Tanh, nn.Sigmoid, nn.Mish)
#: The regions grown elsewhere, or not by units and layers: the workspace and the self cortex's
#: stack (``ops.py``), the pathways (the connectome: ``brain/regions/connectome.py``).
ELSEWHERE = {"prefrontal_cortex.workspace", "self_cortex.stack"}
NOT_REGIONS = ("connectome",)
#: A hidden layer narrower than this is a head's, not a region's own layer: not grown.
MIN_HIDDEN = 16
#: A residual layer is appended only after an output at least this wide.
MIN_RESIDUAL = 16
#: A residual layer's hidden width, as a multiple of what it adds to.
RESIDUAL_RATIO = 2


@dataclass(frozen=True)
class Site:
    """One place in a region that can grow: the ``region`` (as the lesion study names it), its
    ``path`` from the brain, its ``kind`` (``stack`` or ``mlp``), its ``width`` (a stack's blocks'
    feed-forward units; a hidden layer's units), its ``depth`` (a stack's blocks; the residual
    layers a hidden layer has grown), its ``out`` width and its ``parameters``."""

    region: str
    path: str
    kind: str
    width: int
    depth: int
    out: int
    parameters: int

    def words(self) -> str:
        """The site in words: ``its cerebellum's passive_world_model (a hidden layer of 96 units)``."""
        where = self.path.split(".", 1)[1] if "." in self.path else self.path
        what = (f"a stack of {self.depth} block{'s' if self.depth != 1 else ''}" if self.kind == "stack"
                else f"a hidden layer of {self.width} units")
        return f"its {self.region}'s {where} ({what})"


class Residual(nn.Module):
    """A layer a region grew at the end of one of its own feed-forwards: ``x + down(act(up(norm(x))))``,
    ``down`` born at zero, so at birth it is the identity. ``enabled`` False: the identity (a
    lesion of what grew)."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.down = nn.Linear(hidden, dim)
        with torch.no_grad():
            self.down.weight.zero_()
            self.down.bias.zero_()
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` plus what the layer adds (nothing at birth, or while lesioned)."""
        if not self.enabled:
            return x
        return x + self.down(self.act(self.up(self.norm(x))))


# ------------------------------------------------------------------ finding them
def _pair(seq: nn.Sequential) -> Optional[Tuple[int, int]]:
    """The indices of a hidden layer's two linear layers in ``seq``: a ``Linear``, an element-wise
    activation, any dropout, then a ``Linear`` reading what the first wrote; the first such pair,
    or None."""
    items = list(seq)
    for i, first in enumerate(items[:-2]):
        if not isinstance(first, nn.Linear) or not isinstance(items[i + 1], ACTIVATIONS):
            continue
        j = i + 2
        while j < len(items) and isinstance(items[j], nn.Dropout):
            j += 1
        if j < len(items) and isinstance(items[j], nn.Linear) and items[j].in_features == first.out_features:
            return i, j
    return None


def _stack_ok(stack: nn.Module) -> bool:
    """A stack whose blocks can grow as the workspace's do, every parameter trained."""
    layers = getattr(stack, "layers", None)
    if not isinstance(layers, nn.ModuleList) or not len(layers):
        return False
    last = layers[-1]
    if not hasattr(getattr(last, "attention", None), "o_proj") or ops._swiglu(last) is None:
        return False
    params = list(stack.parameters())
    return bool(params) and all(p.requires_grad for p in params)


def _residuals(seq: nn.Sequential) -> int:
    return sum(1 for m in seq if isinstance(m, Residual))


def regions_of(model: nn.Module) -> List[str]:
    """The brain's anatomical regions that may grow here: its top-level modules, the connectome
    aside."""
    return [name for name, module in model.named_children()
            if module is not None and name not in NOT_REGIONS]


def sites(model: nn.Module, regions: Optional[Sequence[str]] = None,
          exclude: Sequence[str] = ()) -> List[Site]:
    """Every place in the brain's regions (``regions``: only these; ``exclude``: not these) that
    can grow, in the brain's order: stacks of blocks and hidden layers of their own (the module
    docstring). The workspace's and the self cortex's stacks are not here (``ops.py`` grows them);
    a module inside a stack (a block's own feed-forward) is the stack's."""
    out: List[Site] = []
    wanted = set(regions) if regions is not None else None
    for region in regions_of(model):
        if (wanted is not None and region not in wanted) or region in exclude:
            continue
        module = getattr(model, region)
        inside: set = set()
        for path, sub in module.named_modules():
            full = f"{region}.{path}" if path else region
            if id(sub) in inside or full in ELSEWHERE:
                inside.update(id(m) for m in sub.modules())
                continue
            if not isinstance(sub, nn.Sequential) and _stack_ok(sub):
                last = sub.layers[-1]
                out.append(Site(region, full, "stack", int(ops._swiglu(last).down_proj.in_features),
                                len(sub.layers), int(ops._swiglu(last).down_proj.out_features),
                                sum(p.numel() for p in sub.parameters())))
                inside.update(id(m) for m in sub.modules())
            elif isinstance(sub, nn.Sequential):
                pair = _pair(sub)
                if pair is None or sub[pair[0]].out_features < MIN_HIDDEN:
                    continue
                if not all(p.requires_grad for p in sub.parameters()):
                    continue
                out.append(Site(region, full, "mlp", int(sub[pair[0]].out_features), _residuals(sub),
                                int(_last_linear(sub).out_features), sum(p.numel() for p in sub.parameters())))
                inside.update(id(m) for m in sub.modules())
    return out


def _last_linear(seq: nn.Sequential) -> nn.Linear:
    """The linear layer that writes a feed-forward's output (before any residual layers it grew)."""
    return [m for m in seq if isinstance(m, nn.Linear)][-1]


def module_at(model: nn.Module, path: str) -> nn.Module:
    """The module at ``path`` (``cerebellum.passive_world_model``) in ``model``."""
    return model.get_submodule(path)


def _target_at(trainer, path: str) -> Optional[nn.Module]:
    """The slow target's copy of the module at ``path``, where the region has one."""
    region, _, rest = path.partition(".")
    target = getattr(trainer, "target", None)
    if target is None or region not in target:
        return None
    try:
        return target[region].get_submodule(rest) if rest else target[region]
    except AttributeError:
        return None


def site_at(model: nn.Module, path: str) -> Site:
    """The site at ``path``; ``ops.Refused`` when nothing there can grow."""
    region = path.split(".", 1)[0]
    for site in sites(model, [region]):
        if site.path == path:
            return site
    raise ops.Refused(f"nothing at {path} can grow (not a stack of blocks or a hidden layer of its own)")


def pick(model: nn.Module, region: str, kind: str, saturation: Optional[Dict[str, float]] = None,
         rows: Optional[Dict[str, float]] = None) -> Site:
    """The site in ``region`` a growth of ``kind`` (``deepen`` or ``widen``) goes to: among those the
    night's moments reached (``rows``: path -> rows a step, where measured; what they do not reach
    could neither be trained nor judged tonight), the one whose activations are most saturated
    (``saturation``: path -> share of its width in use), else the largest; a deeper layer only where
    it can have one (a stack, or a feed-forward whose output is at least ``MIN_RESIDUAL`` wide).
    ``ops.Refused`` when none."""
    found = sites(model, [region])
    if kind == "deepen":
        found = [s for s in found if s.kind == "stack" or s.out >= MIN_RESIDUAL]
    if not found:
        raise ops.Refused(f"its {region} has no layers of its own that can grow "
                          + ("deeper" if kind == "deepen" else "wider"))
    measured, seen = saturation or {}, rows or {}
    return max(found, key=lambda s: (s.path in seen, measured.get(s.path, -1.0), s.parameters))


# ------------------------------------------------------------------ the config
def shapes(cfg) -> Dict[str, Dict[str, int]]:
    """What every grown site grew to (``cfg.grown_regions``), ``{}`` for a brain that never grew a
    region (or a config that cannot be read as JSON)."""
    text = str(getattr(cfg, "grown_regions", "") or "").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except ValueError:
        return {}
    return {str(k): {kk: int(vv) for kk, vv in dict(v).items()} for k, v in dict(data).items()}


def _write(cfg, data: Dict[str, Dict[str, int]]) -> None:
    if hasattr(cfg, "grown_regions"):
        cfg.grown_regions = json.dumps(data, sort_keys=True) if data else ""


def record(trainer, path: str) -> None:
    """Keep the shape the site at ``path`` has now in the trainer's config, so the grown brain
    rebuilds as it is (a site back at its birth shape is dropped from the record)."""
    data = shapes(trainer.cfg)
    module = module_at(trainer.model, path)
    entry = dict(data.get(path) or {})
    if _stack_ok(module):
        entry["layers"] = len(module.layers)
        entry["hidden"] = int(ops._swiglu(module.layers[-1]).down_proj.in_features)
        entry.setdefault("born_layers", entry["layers"])
        entry.setdefault("born_hidden", entry["hidden"])
    else:
        i, _ = _pair(module)
        entry["hidden"] = int(module[i].out_features)
        entry["residual"] = _residuals(module)
        entry.setdefault("born_hidden", entry["hidden"])
    data[path] = entry
    _write(trainer.cfg, data)


def _born(cfg, path: str, kind: str, now: Dict[str, int]) -> None:
    """Note a site's shape at birth the first time it grows, so the record says what it grew from."""
    data = shapes(cfg)
    entry = dict(data.get(path) or {})
    for key, value in now.items():
        entry.setdefault(f"born_{key}", int(value))
    data[path] = entry
    _write(cfg, data)


def _forget_if_born(cfg, path: str) -> None:
    """Drop a site from the record when it is back at the shape it was born with (an undone growth)."""
    data = shapes(cfg)
    entry = data.get(path)
    if not entry:
        return
    same = all(entry.get(k) == entry.get(f"born_{k}") for k in ("layers", "hidden") if k in entry) \
        and not entry.get("residual")
    if same:
        data.pop(path, None)
        _write(cfg, data)


def _widen_linear_pair(first: nn.Linear, second: nn.Linear, hidden: int) -> None:
    """``first``'s outputs and ``second``'s inputs made ``hidden`` wide: new rows of ``first`` are
    copies of its first rows, new columns of ``second`` zeros (weights of a checkpoint load over
    them). Nothing is drawn."""
    have = first.out_features
    if hidden <= have:
        return
    extra = hidden - have
    with torch.no_grad():
        rows = torch.arange(extra, device=first.weight.device) % max(have, 1)
        ops._set(first.weight, torch.cat([first.weight, first.weight.index_select(0, rows)], 0))
        if first.bias is not None:
            ops._set(first.bias, torch.cat([first.bias, first.bias.index_select(0, rows)], 0))
        ops._set(second.weight, torch.cat([second.weight, second.weight.new_zeros(second.out_features, extra)], 1))
    first.out_features = hidden
    second.in_features = hidden


def _narrow_linear_pair(first: nn.Linear, second: nn.Linear, hidden: int) -> None:
    """The reverse of ``_widen_linear_pair``: back to ``hidden`` units."""
    with torch.no_grad():
        ops._set(first.weight, first.weight.narrow(0, 0, hidden).clone())
        if first.bias is not None:
            ops._set(first.bias, first.bias.narrow(0, 0, hidden).clone())
        ops._set(second.weight, second.weight.narrow(1, 0, hidden).clone())
    first.out_features = hidden
    second.in_features = hidden


def regrow(model: nn.Module, cfg) -> List[str]:
    """Make ``model`` the shape ``cfg.grown_regions`` records: blocks appended to a grown stack (as
    copies of its last, outputs at zero), its feed-forwards at the grown width, a hidden layer's
    units and residual layers. Draws nothing from the random stream. Returns what changed."""
    data = shapes(cfg)
    changed: List[str] = []
    if not data:
        return changed
    with torch.random.fork_rng(devices=[]):
        for path, entry in sorted(data.items()):
            try:
                module = module_at(model, path)
            except AttributeError:
                continue
            if not isinstance(module, nn.Sequential) and isinstance(getattr(module, "layers", None), nn.ModuleList):
                layers = int(entry.get("layers", len(module.layers)))
                while len(module.layers) < layers:
                    module.layers.append(ops.identity_block(module.layers[-1]))
                hidden = int(entry.get("hidden", 0) or 0)
                ffn = ops._swiglu(module.layers[-1])
                if hidden and ffn is not None and ffn.down_proj.in_features != hidden:
                    for layer in module.layers:
                        _resize_swiglu(ops._swiglu(layer), hidden)
                changed.append(f"{path}: {len(module.layers)} blocks")
            elif isinstance(module, nn.Sequential):
                pair = _pair(module)
                if pair is None:
                    continue
                first, second = module[pair[0]], module[pair[1]]
                hidden = int(entry.get("hidden", first.out_features))
                if hidden > first.out_features:
                    _widen_linear_pair(first, second, hidden)
                    changed.append(f"{path}: {hidden} units")
                want = int(entry.get("residual", 0) or 0)
                while _residuals(module) < want:
                    out = _last_linear(module).out_features
                    layer = Residual(out, RESIDUAL_RATIO * out).to(device=first.weight.device,
                                                                    dtype=first.weight.dtype)
                    module.append(layer)
                    changed.append(f"{path}: a layer of its own")
    return changed


def _resize_swiglu(ffn, hidden: int) -> None:
    """A gated feed-forward made ``hidden`` units wide without drawing anything: new units copy
    its first ones, their outgoing weights zero (a checkpoint's weights load over them)."""
    have = ffn.down_proj.in_features
    if hidden > have:
        rows = torch.arange(hidden - have, device=ffn.gate_proj.weight.device) % have
        ops._widen_ffn(ffn, ffn.gate_proj.weight.index_select(0, rows).detach(),
                       ffn.up_proj.weight.index_select(0, rows).detach())
    elif hidden < have:
        ops._narrow_ffn(ffn, hidden)


def follow(model: nn.Module, cfg) -> List[str]:
    """The living brain at the regions' shape the night's grew to (``regrow``)."""
    return regrow(model, cfg) if cfg is not None else []


# ------------------------------------------------------------------ growing
def _activation_bytes(trainer, width: int, rows: Optional[float]) -> float:
    """What ``width`` more values a row add to a step's activations: at the rows a step the site
    was seen to carry (``rows``: measured on the night's moments, ``need.py``), else at the night's
    windows times the workspace's tokens."""
    from .budget import NIGHT_BATCH

    weights = 2.0 if getattr(trainer.cfg, "param_dtype", "bf16") == "bf16" else 4.0
    if not rows:
        rows = NIGHT_BATCH * int(trainer.cfg.sequence_length) * int(getattr(trainer.cfg, "workspace_tokens", 32))
    return float(rows) * int(width) * weights


def deepen_site(trainer, site: Site, budget=None, rows: Optional[float] = None) -> ops.Growth:
    """A layer of its own at ``site``: a block appended to a stack as a copy of its last with both
    output projections at zero, or a residual layer appended to a feed-forward with its output at
    zero — model, slow target and optimizer. Refused past the budget."""
    from ..optim import attach_parameters, detach_parameters

    module = module_at(trainer.model, site.path)
    target = _target_at(trainer, site.path)
    words = site.words()
    if site.kind == "stack":
        template = module.layers[-1]
        block = ops.identity_block(template)
    else:
        if site.out < MIN_RESIDUAL:
            raise ops.Refused(f"{words} writes only {site.out} values: a layer of its own is not grown there")
        reference = _last_linear(module).weight
        block = Residual(site.out, RESIDUAL_RATIO * site.out).to(device=reference.device, dtype=reference.dtype)
    count = sum(p.numel() for p in block.parameters())
    ops.check(trainer, count, _activation_bytes(trainer, site.out, rows), budget=budget,
              what=f"a layer of {words}")
    _born(trainer.cfg, site.path, site.kind,
          {"layers": site.depth, "hidden": site.width} if site.kind == "stack" else {"hidden": site.width})
    holder = module.layers if site.kind == "stack" else module
    holder.append(block)
    replica = None
    if target is not None:
        replica = copy.deepcopy(block)
        for param in replica.parameters():
            param.requires_grad_(False)
        (target.layers if site.kind == "stack" else target).append(replica)
    params = [p for p in block.parameters() if p.requires_grad]
    attach_parameters(trainer, params)
    record(trainer, site.path)

    def undo() -> None:
        if len(holder) and holder[-1] is block:
            del holder[len(holder) - 1]
        if replica is not None:
            theirs = target.layers if site.kind == "stack" else target
            if len(theirs) and theirs[-1] is replica:
                del theirs[len(theirs) - 1]
        detach_parameters(trainer, params)
        record(trainer, site.path)
        _forget_if_born(trainer.cfg, site.path)

    @contextlib.contextmanager
    def lesion():
        if site.kind == "stack":
            index = next(i for i, layer in enumerate(holder) if layer is block)
            del holder[index]
            try:
                yield
            finally:
                holder.insert(index, block)
        else:
            block.enabled = False
            try:
                yield
            finally:
                block.enabled = True

    before = site.depth
    growth = ops.Growth("deepen_region", f"{words} grew a layer of its own ({before} to {before + 1})",
                        parameters=count, params=params, block=block, replica=replica,
                        before={"site": site.path, "region": site.region, "layers": before},
                        after={"site": site.path, "region": site.region, "layers": before + 1},
                        undo=undo, lesion=lesion)
    return ops._remember(trainer, growth)


class _Trial(nn.Module):
    """New hidden units of a feed-forward, tried as one of their own: ``down(act(up(x)))``, ``down``
    without a bias and born at zero."""

    def __init__(self, first: nn.Linear, act: nn.Module, second: nn.Linear, rows: torch.Tensor, noise: float,
                 generator: torch.Generator, grad: bool = True):
        super().__init__()
        units = int(rows.numel())
        self.up = nn.Linear(first.in_features, units, bias=first.bias is not None)
        self.act = copy.deepcopy(act)
        self.down = nn.Linear(units, second.out_features, bias=False)
        with torch.no_grad():
            weight = first.weight.detach()
            scale = float(weight.float().std()) if weight.numel() > 1 else 0.0
            drawn = torch.randn(units, first.in_features, generator=generator) * scale * noise
            self.to(device=weight.device, dtype=weight.dtype)
            self.up.weight.copy_(weight.index_select(0, rows) + drawn.to(weight))
            if first.bias is not None:
                self.up.bias.copy_(first.bias.detach().index_select(0, rows))
            self.down.weight.zero_()
        for param in self.parameters():
            param.requires_grad_(grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """What the new units add to the feed-forward's second layer's output."""
        return self.down(self.act(self.up(x)))


class _Tried:
    """Trial units beside one feed-forward while they are tried: kept in the module tree on its
    second linear layer (``trial``: named, in the optimizer's groups and the checkpoint's names, and
    mirrored in the slow copy so its pairs stay in step), with hooks that keep the first layer's
    input as it passes and add the trial's output to the second layer's."""

    def __init__(self, seq: nn.Sequential, pair: Tuple[int, int], trial: _Trial):
        self.trial, self.on, self.held = trial, True, None
        first, self.second = seq[pair[0]], seq[pair[1]]
        self.second.add_module("trial", trial)
        self.handles = [first.register_forward_pre_hook(self._keep),
                        self.second.register_forward_hook(self._add)]

    def _keep(self, module, args):
        self.held = args[0] if args else None

    def _add(self, module, args, out):
        if not self.on or self.held is None:
            return None
        added = self.trial(self.held.to(self.trial.up.weight.dtype))
        self.held = None
        return out + added.to(out.dtype)

    def remove(self) -> None:
        """Take the hooks and the trial module off."""
        for handle in self.handles:
            handle.remove()
        self.handles = []
        if self.second._modules.get("trial") is self.trial:
            del self.second._modules["trial"]


def _fold(seq: nn.Sequential, pair: Tuple[int, int], trial: _Trial) -> None:
    """The trial units made part of the feed-forward: rows of its first layer, columns of its second."""
    first, second = seq[pair[0]], seq[pair[1]]
    with torch.no_grad():
        ops._set(first.weight, torch.cat([first.weight, trial.up.weight.detach().to(first.weight)], 0))
        if first.bias is not None:
            ops._set(first.bias, torch.cat([first.bias, trial.up.bias.detach().to(first.bias)], 0))
        ops._set(second.weight, torch.cat([second.weight, trial.down.weight.detach().to(second.weight)], 1))
    first.out_features = first.weight.shape[0]
    second.in_features = second.weight.shape[1]


def _carry(optimizer, first: nn.Linear, second: nn.Linear, trial: _Trial, rows: torch.Tensor,
           old: Tuple[torch.Size, ...]) -> int:
    """Carry the moments of the folded layers (``ops._carry_moments``); the count that restarted."""
    restarted = 0
    pairs = [(first.weight, old[0], trial.up.weight, 0), (second.weight, old[1], trial.down.weight, 1)]
    if first.bias is not None:
        pairs.append((first.bias, old[2], trial.up.bias, 0))
    for main, shape, mine, dim in pairs:
        if not ops._carry_moments(optimizer, main, shape, mine, rows, dim):
            restarted += 1
    return restarted


def widen_site(trainer, site: Site, units: Optional[int] = None, budget=None, seed: int = 0,
               noise: float = 1e-2, fold: bool = True, rows: Optional[float] = None) -> ops.Growth:
    """``units`` more hidden units at ``site`` (by default a quarter of its width, at least 16): in
    every block of a stack (``ops.Widening``), or in a feed-forward's hidden layer; each copies an
    existing unit's incoming weights with ``noise``, its outgoing weights zero. ``fold=False``:
    tried first beside the layer (``growth.params`` are theirs alone; ``growth.without()`` silences
    them), folded by ``growth.settle()``."""
    from ..optim import attach_parameters, detach_parameters

    module = module_at(trainer.model, site.path)
    target = _target_at(trainer, site.path)
    words = site.words()
    if site.kind == "stack":
        ffns = [ops._swiglu(layer) for layer in module.layers]
        if any(f._modules.get("extra") is not None for f in ffns):
            raise ops.Refused(f"{words} is already trying new units")
        hidden, dim = site.width, ffns[0].down_proj.out_features
        units = int(units or ops.widen_step(hidden))
        count = 3 * dim * units * len(ffns)
    else:
        pair = _pair(module)
        first, second = module[pair[0]], module[pair[1]]
        hidden = first.out_features
        units = int(units or max(16, int(round(hidden * ops.WIDEN_SHARE / 16.0)) * 16))
        count = units * (first.in_features + second.out_features + (1 if first.bias is not None else 0))
    ops.check(trainer, count, _activation_bytes(trainer, units, rows), budget=budget,
              what=f"{units} more units in {words}")
    _born(trainer.cfg, site.path, site.kind,
          {"layers": site.depth, "hidden": site.width} if site.kind == "stack" else {"hidden": site.width})
    growth = ops.Growth("widen_region", f"{words} grew from {hidden} to {hidden + units} units",
                        parameters=count, before={"site": site.path, "region": site.region, "hidden": hidden},
                        after={"site": site.path, "region": site.region, "hidden": hidden + units})
    if site.kind == "stack":
        replicas = [ops._swiglu(layer) for layer in target.layers] if target is not None else []
        widening = ops.Widening(ffns, replicas, lambda: trainer.optimizer,
                                lambda params: attach_parameters(trainer, params),
                                lambda params: detach_parameters(trainer, params), units, seed, noise)
        growth.params = list(widening.params)

        def settle() -> None:
            if widening.folded or growth.undone:
                return
            widening.settle()
            growth.restarted = widening.restarted
            record(trainer, site.path)

        def undo() -> None:
            widening.undo()
            record(trainer, site.path)
            _forget_if_born(trainer.cfg, site.path)

        growth.settle, growth.undo, growth.lesion = settle, undo, widening.lesion
    else:
        generator = torch.Generator().manual_seed(int(seed))
        rows = torch.randint(0, hidden, (units,), generator=generator).to(first.weight.device)
        trial = _Trial(first, module[pair[0] + 1], second, rows, noise, generator)
        tried = _Tried(module, pair, trial)
        mirror = None
        if target is not None:
            copied = copy.deepcopy(trial)
            for param in copied.parameters():
                param.requires_grad_(False)
            mirror = _Tried(target, pair, copied)
        params = [p for p in trial.parameters() if p.requires_grad]
        attach_parameters(trainer, params)
        growth.params = params
        state = {"folded": False}

        def settle() -> None:
            if state["folded"] or growth.undone:
                return
            old = (first.weight.shape, second.weight.shape,
                   first.bias.shape if first.bias is not None else None)
            _fold(module, pair, trial)
            growth.restarted = _carry(trainer.optimizer, first, second, trial, rows, old)
            detach_parameters(trainer, params)
            tried.remove()
            if mirror is not None:
                _fold(target, pair, mirror.trial)
                mirror.remove()
            state["folded"] = True
            record(trainer, site.path)

        def undo() -> None:
            if not state["folded"]:
                detach_parameters(trainer, params)
                tried.remove()
                if mirror is not None:
                    mirror.remove()
            else:
                _narrow_linear_pair(first, second, hidden)
                for param, dim_ in ((first.weight, 0), (second.weight, 1)):
                    ops._shrink_moments(trainer.optimizer, param, hidden, dim_)
                if first.bias is not None:
                    ops._shrink_moments(trainer.optimizer, first.bias, hidden, 0)
                if target is not None:
                    pair_ = _pair(target)
                    _narrow_linear_pair(target[pair_[0]], target[pair_[1]], hidden)
            record(trainer, site.path)
            _forget_if_born(trainer.cfg, site.path)

        @contextlib.contextmanager
        def lesion():
            tried.on = False
            if mirror is not None:
                mirror.on = False
            try:
                yield
            finally:
                tried.on = True
                if mirror is not None:
                    mirror.on = True

        growth.settle, growth.undo, growth.lesion = settle, undo, lesion
    if fold:
        growth.settle()
    return ops._remember(trainer, growth)


def grow(trainer, kind: str, region: str, budget=None, seed: int = 0, fold: bool = True,
         saturation: Optional[Dict[str, float]] = None, rows: Optional[Dict[str, float]] = None) -> ops.Growth:
    """A growth of ``kind`` (``deepen_region`` or ``widen_region``) in ``region`` (a region's name,
    or a site's path): the site ``pick`` chooses there, by what was measured (``saturation`` and
    ``rows`` by site path: ``need.Measured``)."""
    deeper = kind.startswith("deepen")
    site = site_at(trainer.model, region) if "." in region else \
        pick(trainer.model, region, "deepen" if deeper else "widen", saturation, rows)
    part = getattr(trainer.model, site.path.split(".", 1)[0], None)
    if part is not None and any("_hbp_remote" in m.__dict__ for m in part.modules()):
        # On a core shard as a part of the brain (brain/regionparallel/remote.py): it grows once the map
        # brings it back to the life's machine.
        raise ops.Refused(f"{site.path} is on another machine: it grows once the map brings it to this one")
    seen = (rows or {}).get(site.path)
    if deeper:
        return deepen_site(trainer, site, budget, rows=seen)
    return widen_site(trainer, site, budget=budget, seed=seed, fold=fold, rows=seen)


def describe(cfg) -> List[str]:
    """What the regions have grown, a line a site, from the config's record."""
    out = []
    for path, entry in sorted(shapes(cfg).items()):
        parts = []
        if "layers" in entry and entry.get("layers") != entry.get("born_layers", entry.get("layers")):
            parts.append(f"{entry.get('born_layers')} to {entry['layers']} blocks")
        if "hidden" in entry and entry.get("hidden") != entry.get("born_hidden", entry.get("hidden")):
            parts.append(f"{entry.get('born_hidden')} to {entry['hidden']} units")
        if entry.get("residual"):
            parts.append(f"{entry['residual']} layer{'s' if entry['residual'] != 1 else ''} of its own")
        if parts:
            out.append(f"{path}: " + ", ".join(parts))
    return out


# ------------------------------------------------------------------ pathways
def pathway(trainer, name: str, budget=None) -> ops.Growth:
    """A new pathway ``source->target`` between two regions (``brain/regions/connectome.py``: delayed,
    low-rank, its output born at zero), as a growth: refused past the budget, tried, lesioned
    (silenced), kept or taken out again like every other. The connect phase forms pathways by the
    same evidence; this is the night's growth where a region's need asks for one."""
    from ..connectome_training import connectome_of, form, unform
    from ..regions.connectome import unkey

    connectome = connectome_of(trainer)
    if connectome is None:
        raise ops.Refused("this brain has no connectome (cfg.connectome is off)")
    if name in connectome.pathways:
        raise ops.Refused(f"the pathway {name} is formed already")
    if name not in connectome._candidate_index:
        raise ops.Refused(f"{name} is not a pathway it can form")
    source, target = unkey(name)
    rank = connectome.rank_for(source, target)
    width_in, width_out = connectome.sources[source], connectome.targets[target]
    count = rank * (width_in + width_out) + 2 * width_in
    ops.check(trainer, count, 0.0, budget=budget, what=f"a pathway {name}")
    formed = form(trainer, [name])
    params = [p for p in connectome.pathways[name].parameters() if p.requires_grad] if formed else []

    def undo() -> None:
        unform(trainer, [name], "undone")

    def lesion():
        return connectome.silenced([name])

    growth = ops.Growth("pathway", f"a new pathway formed: {name} (rank {rank})", parameters=count,
                        params=params, before={"pathway": name, "formed": False},
                        after={"pathway": name, "formed": True}, undo=undo, lesion=lesion)
    return ops._remember(trainer, growth)
