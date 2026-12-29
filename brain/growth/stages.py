"""The whole brain cut across every card it has: one device map, every large stack in stages.

The workspace was the only stack the stages cut (``cards.py``, ``pipeline.py``): the rest of the
brain — the donor's language layers (reading's and speech's), every region, the senses' trainable
parts, memory, and the living copy — stayed whole on the first card, and that card capped the
brain. Here every part of the brain is placed, and nothing has to fit one card but itself.

**What is placed** (``inventory``). The brain as **units**, in the order they are placed:

* **parts**: every region (a child of ``Brain``) without its stacks of layers, placed whole: a
  region is never split. Regions that share a parameter are one part (reading's lexicon is
  speech's: ``language_cortex`` and ``language_production`` go together), and the trainer's own
  modules (the narrative cortex) are a part kept on the life's card;
* **layers**: each layer of every large stack (a ``CorticalEncoder`` or a ``HybridStack`` inside a
  region): the senses' encoders where they train, reading's, speech's (the donor's decoder), the
  self cortex's and the workspace's. A stack's entry norm stays with its region.

**The cut** (``place``), ``balanced_bounds``' rules generalised:

* the cards in cut order (``cards.order``): the life's machine's own cards first, then each other
  machine's together, so a cut crosses PCIe before it crosses a network;
* the parts on the life's card first (glue runs there, and every part is called every moment: a
  part off it costs two crossings a call), each part that does not fit there on the first card
  after it with room for the whole of it — **of the life's machine** for a region the life reaches
  directly (``HOME_ONLY``: what the day learns, what an abandoned step puts back, the pathways a night
  forms) or one that holds a stack (the glue between its layers); any other on another machine's card
  too (``brain/regionparallel/remote.py``);
* the layers in one contiguous run over the cards (each stack's layers stay together; the stacks
  that grow — the workspace and the self cortex — first, nearest the life's card, and on the life's
  machine when there are others; reading's, speech's and the senses' after them), each card's share
  by its speed within its memory: the least time for the slowest card (its parts and its layers over
  its speed) that still holds every layer, found by bisection over a greedy fill;
* by day (``day``) the living copy the same way at its own bytes, filled card by card (a moment
  passes the cards in turn: fewer cards are fewer crossings).

What remains bounded is the sum of the cards, and each part against the largest card's room (a
region is never split; the life's machine's for the regions that stay there): ``Plan.why`` says which,
when one does not fit.

**Its budget** (``BrainBudget``): a ``budget.CoreBudget`` whose ``fits`` places the whole brain at a
shape, so ``partial.plan_night``, the tuner's ``check``, ``owner.largest`` and ``./hbp fit`` read it as
they read the workspace's stages. **Its map** (``DeviceMap``): which card each part and layer is on,
what ``brain/regionparallel/devicemap.py`` places in one process and ``remote.py`` across machines.

Torch is imported only to count a brain (``inventory``); the planning is arithmetic.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .budget import CoreBudget, StageRoom, bytes_per_parameter

GB = 1e9
#: The stacks a brain may have, by where they are (a region's attribute), in the order their layers
#: are placed (the ones that grow first, nearest the life's card; the senses' encoders last), with the
#: tokens a window gives each (a config field, or a number): their activations and their work are
#: counted from them.
STACK_ORDER = ("prefrontal_cortex", "self_cortex", "language_cortex", "language_production", "visual_cortex",
               "auditory_cortex")
#: The stacks a night grows (``ops.deepen``, ``ops.widen``): across machines their layers stay on the life's
#: machine (a layer on a core shard as a part does not grow there; the workspace's own pipeline does).
GROWING = ("prefrontal_cortex", "self_cortex")
STACK_WORDS = {"visual_cortex": "vision", "auditory_cortex": "hearing", "language_cortex": "reading",
               "language_production": "speech", "self_cortex": "the self cortex", "prefrontal_cortex": "the workspace"}
STACK_TOKENS = {"visual_cortex": "num_object_slots", "auditory_cortex": "workspace_audio_tokens",
                "language_cortex": "text_tokens", "language_production": "text_tokens",
                "self_cortex": "workspace_tokens", "prefrontal_cortex": "workspace_tokens"}
#: The trainer's own modules beside the brain, placed with the life's card (they are its glue).
TRAINER_PARTS = ("narrative",)
#: Regions whose weights or buffers the life reaches directly, not through a call: they stay on the
#: life's machine (any of its cards). The cerebellum's predictor and the striatum's critic learn by day
#: (``brain/day_learning.py``: ``functional_call`` with the day's weights) and the cerebellum's correction
#: shrinks after each step; the self-system's parts and the default mode keep running statistics an
#: abandoned step puts back (``LifespanTrainer._restore_life``); the connectome forms pathways at night.
#: A region that holds a stack is the glue between its layers: it stays too (its layers go anywhere).
HOME_ONLY = ("cerebellum", "basal_ganglia", "connectome", "insula", "amygdala", "anterior_cingulate", "parietal",
             "vta", "locus_coeruleus", "default_mode", "social")
#: The least share of the whole brain's activations that stays with the parts on the life's card
#: whatever moves away (a step's glue, its losses, its targets).
HUB_ACTIVATION_SHARE = 0.25


# ------------------------------------------------------------------ units
@dataclass
class Unit:
    """One thing the map places: a ``part`` (a region whole, or several that share a parameter) or a
    ``layer`` of a stack. ``paths``: the module paths it puts on its card; ``params``: its trainable
    parameters (a shared one counted once); ``mirrored``: those the slow copy mirrors; ``tokens``: what
    a window gives it to compute on (its activations and work scale with them); ``pinned``: kept on the
    life's card (the trainer's own modules); ``home``: kept on the life's machine (``HOME_ONLY``, or a
    region that holds a stack)."""

    name: str
    kind: str
    paths: List[str]
    params: int
    mirrored: int = 0
    stack: str = ""
    index: int = -1
    tokens: int = 0
    pinned: bool = False
    home: bool = False

    @property
    def words(self) -> str:
        """``speech's layer 5``, ``the hippocampus``."""
        if self.kind == "layer":
            return f"{STACK_WORDS.get(self.stack, self.stack)}'s layer {self.index}"
        return " and ".join(p.replace("_", " ") for p in self.paths)


def _tokens(cfg, region: str) -> int:
    """Tokens a window gives ``region``'s stack (``STACK_TOKENS``), at least one."""
    found = STACK_TOKENS.get(region, "workspace_tokens")
    return max(int(getattr(cfg, found, 0) or 0), 1)


def stacks_of(model) -> List[Tuple[str, str, object]]:
    """The brain's large stacks: ``(region, path, stack)`` for every ``CorticalEncoder`` or
    ``HybridStack`` with layers inside a region, in ``STACK_ORDER`` (any other region after), a stack
    inside another counted once."""
    from ..nn import CorticalEncoder, HybridStack

    found: List[Tuple[str, str, object]] = []
    seen: set = set()
    regions = [name for name, module in model.named_children() if module is not None]
    regions.sort(key=lambda name: STACK_ORDER.index(name) if name in STACK_ORDER else -1)
    for region in regions:
        part = getattr(model, region)
        for path, module in part.named_modules():
            if id(module) in seen or not isinstance(module, (CorticalEncoder, HybridStack)):
                continue
            layers = getattr(module, "layers", None)
            if layers is None or not len(layers):
                continue
            found.append((region, f"{region}.{path}" if path else region, module))
            seen.update(id(m) for m in module.modules())
    return found


def inventory(model, cfg, trainer_parts: Optional[Dict[str, object]] = None) -> List[Unit]:
    """The units of ``model`` (a ``Brain``, on any device: the meta device counts it), in the order
    ``place`` takes them: the parts (the regions without their stacks, those sharing a parameter as
    one, then ``trainer_parts``, pinned), then every stack's layers (``stacks_of``)."""
    from ..brain import TARGET_MODULES

    stacks = stacks_of(model)
    in_layers: Dict[int, Tuple[str, int, str]] = {}
    for region, path, stack in stacks:
        for index, layer in enumerate(stack.layers):
            for param in layer.parameters():
                in_layers[id(param)] = (path, index, region)
    owner: Dict[int, str] = {}
    params: Dict[str, List[object]] = {}
    regions = [name for name, module in model.named_children() if module is not None]
    for region in regions:
        for param in getattr(model, region).parameters():
            if id(param) in in_layers:
                continue
            params.setdefault(region, []).append(param)
    # Regions that share a parameter are one part: a parameter lives on one card.
    groups: Dict[str, List[str]] = {}
    joined: Dict[str, str] = {}
    for region in regions:
        joined[region] = region
        groups[region] = [region]
    for region in regions:
        for param in params.get(region, []):
            first = owner.setdefault(id(param), region)
            a, b = joined[first], joined[region]
            if a != b:
                groups[a] += groups.pop(b)
                for name in groups[a]:
                    joined[name] = a
    units: List[Unit] = []
    for members in groups.values():
        seen: set = set()
        count = mirrored = 0
        for region in members:
            for param in params.get(region, []):
                if id(param) in seen or not param.requires_grad:
                    continue
                seen.add(id(param))
                count += param.numel()
                if region in TARGET_MODULES:
                    mirrored += param.numel()
        holds = {path.split(".", 1)[0] for _, path, _ in stacks}
        units.append(Unit("+".join(members), "part", list(members), int(count), int(mirrored),
                          tokens=_tokens(cfg, "prefrontal_cortex"),
                          home=any(m in HOME_ONLY or m in holds for m in members)))
    for name, module in (trainer_parts or {}).items():
        count = sum(p.numel() for p in module.parameters() if p.requires_grad)
        units.append(Unit(name, "part", [name], int(count), 0, tokens=_tokens(cfg, "prefrontal_cortex"),
                          pinned=True, home=True))
    for region, path, stack in stacks:
        tokens = _tokens(cfg, region)
        for index, layer in enumerate(stack.layers):
            count = sum(p.numel() for p in layer.parameters() if p.requires_grad)
            units.append(Unit(f"{path}.layers.{index}", "layer", [f"{path}.layers.{index}"], int(count),
                              int(count) if region in TARGET_MODULES else 0, stack=region, index=index,
                              tokens=tokens))
    return units


_COUNTED: Dict[str, List[Unit]] = {}


def inventory_of(cfg) -> List[Unit]:
    """The units of a brain made from ``cfg``, counted on the meta device (``hardware.sized``: its
    donor and its tokenizer need not be here), with the trainer's narrative cortex; kept per config."""
    import json

    import torch

    from ..brain import Brain
    from ..hardware import sized
    from ..memory import NarrativeCortex

    key = json.dumps(asdict(cfg), sort_keys=True, default=str)
    if key not in _COUNTED:
        with sized(cfg) as (counted, _):
            with torch.device("meta"), torch.random.fork_rng(devices=[]):
                brain = Brain(counted)
                narrative = NarrativeCortex(counted)
            _COUNTED[key] = inventory(brain, counted, {"narrative": narrative})
    return [Unit(**asdict(u)) for u in _COUNTED[key]]


def at_shape(units: Sequence[Unit], layers: int, per_layer: int, stack: str = "prefrontal_cortex") -> List[Unit]:
    """``units`` with ``stack``'s layers made ``layers`` of ``per_layer`` parameters each (a grown
    workspace: deeper, wider), the others as they are."""
    template = next((u for u in units if u.kind == "layer" and u.stack == stack), None)
    if template is None:
        return [Unit(**asdict(u)) for u in units]
    path = template.name.rsplit(".layers.", 1)[0]
    mirrored = per_layer if template.mirrored else 0
    grown = [Unit(f"{path}.layers.{index}", "layer", [f"{path}.layers.{index}"], int(per_layer), int(mirrored),
                  stack=stack, index=index, tokens=template.tokens) for index in range(int(layers))]
    out: List[Unit] = []
    for unit in units:
        if unit.kind == "layer" and unit.stack == stack:
            out.extend(grown)               # where the stack's layers were, in placing order
            grown = []
        else:
            out.append(Unit(**asdict(unit)))
    return out


def parameters(units: Sequence[Unit]) -> int:
    """Trainable parameters of all ``units``."""
    return int(sum(u.params for u in units))


# ------------------------------------------------------------------ rooms
@dataclass
class Room:
    """One card's room for units: what it may hold (``capacity`` bytes), its allocator ``slack``, its
    training rate (``speed``, TFLOPS; 0 unknown), where it is (``machine``, ``label``) and the link
    from the card before it in cut order (``link``: ``cards.LINKS``)."""

    label: str
    capacity: float
    speed: float = 0.0
    slack: float = 0.0
    machine: str = ""
    link: str = ""


@dataclass
class Plan:
    """Where every unit goes: ``where`` (unit name to card position in ``rooms``), each card's bytes
    ``held`` and its ``times`` (its work over its speed), whether all of it is placed (``fits``) and
    why not, and ``rooms`` as placed on."""

    rooms: List[Room]
    where: Dict[str, int] = field(default_factory=dict)
    held: List[float] = field(default_factory=list)
    times: List[float] = field(default_factory=list)
    fits: bool = False
    why: str = ""
    units: List[Unit] = field(default_factory=list)

    @property
    def used(self) -> List[int]:
        """The positions of the cards that hold something, in cut order."""
        return sorted(set(self.where.values()))

    def on(self, position: int) -> List[Unit]:
        """The units card ``position`` holds, in placing order."""
        return [u for u in self.units if self.where.get(u.name) == position]

    def layers_on(self, position: int, stack: str = "") -> int:
        """How many layers (of ``stack``, or of any) card ``position`` holds."""
        return sum(1 for u in self.on(position) if u.kind == "layer" and (not stack or u.stack == stack))

    def crossings(self) -> List[str]:
        """The links a moment crosses through this map, each crossing once (a part off the life's card
        is called and answers: two; a stack enters its first card from the life's, passes each card
        boundary inside it, and comes back; a layer on another machine's card is a call of its own
        there and back, as ``remote.py`` makes it), named by the link into the further card of each."""
        out: List[str] = []
        home = 0

        def between(a: int, b: int) -> Optional[str]:
            if a == b:
                return None
            far = max(a, b)
            # The costliest link on the way between them in cut order.
            kinds = [self.rooms[i].link or "pcie" for i in range(min(a, b) + 1, far + 1)]
            from .cards import link_seconds

            return max(kinds, key=lambda k: link_seconds(k, 4e5)) if kinds else "pcie"

        for unit in self.units:
            if unit.kind == "part" and self.where.get(unit.name, home) != home:
                link = between(home, self.where[unit.name])
                out += [link, link]
        stacks: Dict[str, List[int]] = {}
        for unit in self.units:
            if unit.kind == "layer":
                stacks.setdefault(unit.stack, []).append(self.where.get(unit.name, home))
        machine = self.rooms[0].machine
        for cards in stacks.values():
            path = [home]
            for card in cards:
                if self.rooms[card].machine != machine:
                    path += [card, home]                  # on a shard: a round trip a layer
                else:
                    path.append(card)
            path.append(home)
            for a, b in zip(path, path[1:]):
                link = between(a, b)
                if link:
                    out.append(link)
        return out

    def describe(self) -> str:
        """Which card holds what, in a line: ``card 0: 30 parts, speech 0-11; card 1: ...``."""
        parts = []
        for position in self.used:
            here = self.on(position)
            stacks: Dict[str, List[int]] = {}
            for unit in here:
                if unit.kind == "layer":
                    stacks.setdefault(unit.stack, []).append(unit.index)
            count = sum(1 for u in here if u.kind == "part")
            words = ([f"{count} part{'s' if count != 1 else ''}"] if count else []) + [
                f"{STACK_WORDS.get(s, s)} {min(i)}-{max(i)}" if len(i) > 1 else f"{STACK_WORDS.get(s, s)} {i[0]}"
                for s, i in stacks.items()]
            parts.append(f"{self.rooms[position].label}: {', '.join(words)}")
        return "; ".join(parts)

    def as_dict(self) -> Dict[str, object]:
        """JSON-ready: the cards, what each holds, and the bytes."""
        return {"fits": self.fits, "why": self.why, "cards": [
            {"label": r.label, "machine": r.machine, "link": r.link, "capacity_gb": round(r.capacity / GB, 2),
             "held_gb": round(self.held[i] / GB, 2) if i < len(self.held) else 0.0,
             "parts": [u.name for u in self.on(i) if u.kind == "part"],
             "layers": {s: [u.index for u in self.on(i) if u.kind == "layer" and u.stack == s]
                        for s in sorted({u.stack for u in self.on(i) if u.kind == "layer"})}}
            for i, r in enumerate(self.rooms)], "crossings": len(self.crossings())}


def _rate(speeds: Sequence[float]) -> List[float]:
    """Speeds with the unknown ones (0) at the known ones' mean, or 1."""
    known = [s for s in speeds if s and s > 0]
    fill = sum(known) / len(known) if known else 1.0
    return [float(s) if s and s > 0 else fill for s in speeds]


def place(units: Sequence[Unit], rooms: Sequence[Room], cost: Callable[[Unit, int], float],
          work: Callable[[Unit], float] = lambda u: float(u.params * max(u.tokens, 1)),
          balanced: bool = True, growing_near: bool = True) -> Plan:
    """Place ``units`` on ``rooms`` (cut order; the first is the life's card): the parts on the life's
    card while they fit, each other part whole on the first card after it with room for it; then the
    layers in one contiguous run, each card's share by its speed within what is left of its memory
    (``balanced``: the least time for the slowest card; otherwise filled card by card). ``cost(unit,
    position)``: its bytes on that card. ``growing_near``: the stacks that grow only on the life's
    machine (a shape it grows to: a layer on another machine does not grow); otherwise they may go
    further when it is full. A ``Plan``; ``fits`` False with the reason when the cards do not hold it all."""
    rooms = list(rooms)
    plan = Plan(rooms=rooms, units=list(units))
    count = len(rooms)
    if not count:
        plan.why = "no card to place it on"
        return plan
    rates = _rate([r.speed for r in rooms])
    held = [0.0] * count
    busy = [0.0] * count
    where: Dict[str, int] = {}
    # The trainer's own parts first, then those that stay on the life's machine, then the smallest: the
    # more parts on the life's card, the fewer crossings a moment makes; the largest go elsewhere first.
    parts = sorted((u for u in units if u.kind == "part"), key=lambda u: (not u.pinned, not u.home, cost(u, 0)))
    # A region the life reaches directly, or one that holds a stack, stays on the life's machine (any of its
    # cards: ``HOME_ONLY``); the others may go to another machine's card when the life's are full.
    near = [i for i in range(count) if rooms[i].machine == rooms[0].machine]
    # Where there are other machines, the stacks that grow need room on the life's machine too: a region
    # that may go further does not take the last of it from them.
    growing = sum(cost(u, 0) for u in units if u.kind == "layer" and u.stack in GROWING) \
        if growing_near and len(near) < count else 0.0

    def near_left() -> float:
        return sum(max(rooms[i].capacity - held[i], 0.0) for i in near)

    for unit in parts:
        need = cost(unit, 0)
        spare = unit.home or near_left() - need >= growing
        if unit.pinned or (held[0] + need <= rooms[0].capacity and spare):
            spot = 0
        else:
            allowed = near if unit.home else [i for i in range(count) if i not in near or spare]
            spot = next((i for i in range(1, count) if i in allowed and held[i] + cost(unit, i) <= rooms[i].capacity),
                        None)
            if spot is None and not allowed:
                allowed = list(range(count))
            if spot is None:
                largest = max(allowed, key=lambda i: rooms[i].capacity - held[i])
                kind = "a card of the life's machine" if unit.home else "a card"
                plan.why = (f"{unit.words} ({need / GB:.1f} GB with its training state) is placed whole on {kind} "
                            f"and none has room for it (the most one has left is "
                            f"{(rooms[largest].capacity - held[largest]) / GB:.1f} GB, on {rooms[largest].label})")
                plan.where, plan.held = where, held
                return plan
        where[unit.name] = spot
        held[spot] += cost(unit, spot)
        busy[spot] += work(unit) / rates[spot]
    if held[0] > rooms[0].capacity:
        plan.why = (f"what stays on the life's card ({held[0] / GB:.1f} GB: the trainer's own parts) does not fit "
                    f"it ({rooms[0].capacity / GB:.1f} GB)")
        plan.where, plan.held = where, held
        return plan
    layers = [u for u in units if u.kind == "layer"]

    def fill(limit: float) -> Optional[Tuple[Dict[str, int], List[float], List[float]]]:
        """The layers placed in order under a time ``limit`` a card, or None when they do not fit."""
        spots, used, times = dict(where), list(held), list(busy)
        card = 0
        for unit in layers:
            while card < count:
                need = cost(unit, card)
                took = work(unit) / rates[card]
                if used[card] + need <= rooms[card].capacity and times[card] + took <= limit \
                        and (not growing_near or unit.stack not in GROWING or card in near):
                    break
                card += 1
            if card >= count:
                return None
            spots[unit.name] = card
            used[card] += cost(unit, card)
            times[card] += work(unit) / rates[card]
        return spots, used, times

    loose = fill(math.inf)
    if loose is None:
        total = sum(cost(u, 0) for u in layers)
        free = sum(max(r.capacity - h, 0.0) for r, h in zip(rooms, held))
        placed = 0
        used, card = list(held), 0
        for unit in layers:
            while card < count and (used[card] + cost(unit, card) > rooms[card].capacity
                                    or (growing_near and unit.stack in GROWING and card not in near)):
                card += 1
            if card >= count:
                break
            used[card] += cost(unit, card)
            placed += 1
        plan.why = (f"the cards hold {placed} of its {len(layers)} layers ({total / GB:.1f} GB of them with their "
                    f"training state; {free / GB:.1f} GB left beside its parts)")
        plan.where, plan.held = where, held
        return plan
    best = loose
    if balanced and layers:
        low = max(busy)
        high = max(loose[2])
        for _ in range(48):
            if high - low <= 1e-9 * max(high, 1e-12):
                break
            middle = (low + high) / 2.0
            tried = fill(middle)
            if tried is None:
                low = middle
            else:
                high, best = middle, tried
    plan.where, plan.held, plan.times = best
    plan.fits = True
    return plan


# ------------------------------------------------------------------ bytes
def night_cost(budget, units: Sequence[Unit], rooms: Sequence[Room], windows: int, cfg=None) -> Callable[[Unit, int], float]:
    """A unit's bytes on a card at night: its trainable parameters at the optimizer's bytes (the slow copy
    over what it mirrors), the living copy of them while the night trains one, the card's slack, and
    for a layer its activations (with recompute, its input: ``windows`` x its tokens x the width)."""
    spark = getattr(budget, "spark", budget)
    weights = float(getattr(spark, "weight_bytes", 2.0) or 2.0)
    copy = float(getattr(spark, "copy_bytes_per_parameter", 0.0) or 0.0)
    optimizer = str(getattr(spark, "optimizer", "AdamW (fp32 state)"))
    dtype = "bf16" if weights <= 2.0 else "fp32"
    dim = int(getattr(cfg, "model_dim", 0) or getattr(budget, "dim", 0) or 0)
    cache: Dict[Tuple[float, int], float] = {}

    def per(unit: Unit) -> float:
        share = round(unit.mirrored / unit.params, 3) if unit.params else 0.0
        key = (share, 0)
        if key not in cache:
            cache[key] = bytes_per_parameter(optimizer, dtype, share) + copy
        return cache[key]

    def cost(unit: Unit, position: int) -> float:
        slack = rooms[position].slack if position < len(rooms) else 0.0
        activation = float(windows) * unit.tokens * dim * weights if unit.kind == "layer" else 0.0
        return (unit.params * per(unit) + activation) * (1.0 + slack)

    return cost


def day_cost(rooms: Sequence[Room], weights: float = 2.0, copies: int = 2) -> Callable[[Unit, int], float]:
    """A unit's bytes on a card by day: its weights (``weights`` bytes each: 2 in bf16) for the living
    brain and the daily battery's fork (``copies``), and the allocator's 5%."""
    def cost(unit: Unit, position: int) -> float:
        return unit.params * weights * copies * 1.05
    return cost


# ------------------------------------------------------------------ the map
@dataclass
class DeviceMap:
    """One device map for the whole brain: each module path's card (``assign``, a label; a path not named
    is on the card of the longest named path it is under, else on ``home``), what each label is
    (``devices``: a torch device on this machine, or ``rank:N`` for a core shard), and where each card
    is (``machines``). What ``brain/regionparallel/devicemap.py`` installs."""

    home: str
    devices: Dict[str, str]
    assign: Dict[str, str] = field(default_factory=dict)
    machines: Dict[str, str] = field(default_factory=dict)
    #: Each stack's layers when the map was made (its path: how many): a layer past them is one a growth
    #: appended, on the card of the layer before it until the map is made again.
    stacks: Dict[str, int] = field(default_factory=dict)

    def label(self, path: str) -> str:
        """The card of module ``path``: the longest assigned path it is, or is under; else home."""
        probe = path
        while True:
            if probe in self.assign:
                return self.assign[probe]
            if "." not in probe:
                return self.assign.get("", self.home)
            probe = probe.rsplit(".", 1)[0]

    def remote(self, label: str) -> Optional[int]:
        """The core shard's rank a label is on (``rank:N``), or None for a card of this machine."""
        device = str(self.devices.get(label, label))
        return int(device.split(":", 1)[1]) if device.startswith("rank:") else None

    @property
    def labels(self) -> List[str]:
        """Every label the map places something on, home first."""
        seen = [self.home] + [v for v in self.assign.values()]
        return list(dict.fromkeys(seen))

    def describe(self) -> str:
        """In words: how many parts and layers each card holds."""
        counts: Dict[str, int] = {}
        for label in self.assign.values():
            counts[label] = counts.get(label, 0) + 1
        return "; ".join(f"{label}: {counts.get(label, 0)} placed" for label in self.labels)

    def as_dict(self) -> Dict[str, object]:
        """JSON-ready."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "DeviceMap":
        """From ``as_dict``."""
        return cls(home=str(data["home"]), devices=dict(data.get("devices") or {}),
                   assign=dict(data.get("assign") or {}), machines=dict(data.get("machines") or {}),
                   stacks={k: int(v) for k, v in dict(data.get("stacks") or {}).items()})


def device_map(plan: Plan, devices: Optional[Sequence[str]] = None,
               labels: Optional[Sequence[str]] = None) -> DeviceMap:
    """The ``DeviceMap`` of a placed ``plan``: each unit's paths on its card's label (``devices``: the
    torch device or ``rank:N`` each card is, by position, the rooms' labels by default; ``labels``: what
    each card is called in the map, the devices by default). Every card is in it, used or not, so
    growth may land on one that holds nothing yet."""
    devices = [str(d) for d in devices] if devices is not None else [r.label for r in plan.rooms]
    names = [str(n) for n in labels] if labels is not None else list(devices)
    home = names[0]
    out = DeviceMap(home=home, devices={names[i]: devices[i] for i in range(len(plan.rooms))},
                    machines={names[i]: r.machine for i, r in enumerate(plan.rooms)})
    for unit in plan.units:
        position = plan.where.get(unit.name)
        if position is None:
            continue
        label = names[position]
        for path in unit.paths:
            if label != home or "." in path:
                out.assign[path] = label
        if unit.kind == "layer":
            stack = unit.name.rsplit(".layers.", 1)[0]
            out.stacks[stack] = max(out.stacks.get(stack, 0), unit.index + 1)
    return out


# ------------------------------------------------------------------ the budget
@dataclass
class BrainBudget(CoreBudget):
    """The machines' budget with the whole brain cut across their cards (``place``): the life's card and
    every other card (``shards``, each a ``budget.StageRoom`` with its speed and link) hold units, the
    living copy, the slow copy and the optimizer state of what they hold, and nothing caps the brain but
    their sum and each part against the largest card. It answers as a ``CoreBudget`` does, so a night's
    plan, the tuner and ``owner.largest`` read it the same way."""

    units: List[Unit] = field(default_factory=list)
    windows: int = 0
    cfg: object = None
    #: The life's machine: a stage on it (its name, or none given) may hold a region; one on another
    #: machine holds stack layers only.
    home_machine: str = ""
    #: A part's or layer's plan at the shape last asked (kept: ``fits`` is asked many times).
    _plans: Dict[Tuple[int, int, float, float], Plan] = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------- rooms
    def _head_capacity(self, spend: float = 1.0, resident: float = 0.0) -> float:
        """What the life's card may hold of units: its room for the training state with the whole
        brain's living copy and its layers' activations given back (they go with what holds them),
        less the share of the activations the parts keep there."""
        spark = self.spark
        copy = activations = 0.0
        for key, value in spark.resident.items():
            if key.startswith("the life's own copy"):
                copy += value
            elif key.startswith("activations at"):
                activations += value
        layers = sum(u.tokens for u in self.units if u.kind == "layer")
        dim = int(self.dim or getattr(self.cfg, "model_dim", 0) or 0)
        given = float(self.windows) * layers * dim * float(spark.weight_bytes)
        hub = max(activations - given, HUB_ACTIVATION_SHARE * activations)
        limit = spark.total - spark.headroom - sum(spark.neighbours.values()) - sum(spark.resident.values())
        room = limit + copy + activations - hub - resident * (1.0 + spark.slack)
        return max(room * spend, 0.0)

    def rooms(self, spend: float = 1.0, resident: float = 0.0) -> List[Room]:
        """The cards in cut order as ``place`` reads them: the life's card first, then each online
        stage at ``spend`` of its capacity."""
        head = Room(label=self.spark.device, capacity=self._head_capacity(spend, resident),
                    speed=float(self.head_speed or 0.0), slack=float(self.spark.slack), machine=self.home_machine)
        out = [head]
        for shard in self.online:
            out.append(Room(label=shard.name, capacity=shard.capacity * spend, speed=float(shard.speed or 0.0),
                            slack=float(shard.slack), machine=shard.machine or self.home_machine,
                            link=shard.link or ""))
        return out

    def shape_units(self, layers: int, hidden: int) -> List[Unit]:
        """The units with the workspace at ``layers`` layers of width ``hidden``."""
        return at_shape(self.units, layers, self.per_layer_at(hidden))

    def plan_at(self, layers: Optional[int] = None, hidden: Optional[int] = None, spend: float = 1.0,
                resident: float = 0.0) -> Plan:
        """The whole brain placed at this shape (``place``), balanced by the cards' speeds."""
        layers = self.layers if layers is None else int(layers)
        hidden = self.hidden if hidden is None else int(hidden)
        key = (layers, hidden, round(float(spend), 6), round(float(resident), 0))
        if key not in self._plans:
            rooms = self.rooms(spend, resident)
            units = self.shape_units(layers, hidden)
            # The brain as it is may have its growing stacks on another machine when the life's is full;
            # a shape it grows to keeps them on the life's machine, where they grow.
            grows = (layers, hidden) != (int(self.layers), int(self.hidden))
            self._plans[key] = place(units, rooms, night_cost(self, units, rooms, self.windows, self.cfg),
                                     growing_near=grows)
        return self._plans[key]

    # ---------------------------------------------------------------- as a CoreBudget
    def counts(self, layers: int, hidden: int, spend: float = 1.0, resident: float = 0.0) -> List[int]:
        """How many workspace layers each card holds at that shape, and as many more as its room left
        would take (a layer of that width at its cost there)."""
        plan = self.plan_at(layers, hidden, spend, resident)
        rooms = plan.rooms
        units = self.shape_units(layers, hidden)
        layer = next((u for u in units if u.kind == "layer" and u.stack == "prefrontal_cortex"), None)
        out = []
        cost = night_cost(self, units, rooms, self.windows, self.cfg)
        for position, room in enumerate(rooms):
            have = plan.layers_on(position, "prefrontal_cortex") if plan.fits else 0
            used = plan.held[position] if position < len(plan.held) else 0.0
            each = cost(layer, position) if layer is not None else 0.0
            more = int(max(room.capacity - used, 0.0) // each) if each > 0 else 0
            out.append(have + more)
        return out

    def fits(self, layers: int, hidden: int, spend: float = 1.0, resident: float = 0.0) -> Tuple[bool, str]:
        """Whether the whole brain with ``layers`` workspace layers of width ``hidden`` is placed on these
        cards, every part whole, and the owner's limit holds; why not, when it is not."""
        plan = self.plan_at(layers, hidden, spend, resident)
        if not plan.fits:
            return False, plan.why
        if self.cap is not None and self.training_state(layers, hidden) > self.cap:
            return False, (f"its training state would be {self.training_state(layers, hidden) / GB:.1f} GB, "
                           f"over your limit of {self.cap / GB:.1f} GB")
        return True, (f"the whole brain at {layers} layers x {hidden} units is placed on "
                      f"{len(plan.used)} card{'s' if len(plan.used) != 1 else ''}")

    def training_state(self, layers: int, hidden: int) -> float:
        """Bytes of the whole brain's units at that shape across the cards (their training state, the
        living copy, the layers' activations)."""
        plan = self.plan_at(layers, hidden)
        if plan.fits:
            return float(sum(plan.held))
        units = self.shape_units(layers, hidden)
        rooms = self.rooms()
        cost = night_cost(self, units, rooms, self.windows, self.cfg)
        return float(sum(cost(u, 0) for u in units))

    def bounds(self, layers: Optional[int] = None, hidden: Optional[int] = None) -> List[int]:
        """The workspace's layers cut by card, the cards that hold any in cut order: ``[0, k1, ...]``."""
        plan = self.plan_at(layers, hidden)
        out = [0]
        for position in range(len(plan.rooms)):
            count = plan.layers_on(position, "prefrontal_cortex")
            if count or position == 0:
                out.append(out[-1] + count)
        return out

    def stages_used(self, layers: Optional[int] = None, hidden: Optional[int] = None) -> List[StageRoom]:
        """The online cards after the life's that hold any unit at that shape."""
        plan = self.plan_at(layers, hidden)
        if not plan.fits:
            return []
        return [self.online[i - 1] for i in plan.used if i > 0]

    def describe_cut(self, layers: Optional[int] = None, hidden: Optional[int] = None) -> str:
        """Which card holds what."""
        plan = self.plan_at(layers, hidden)
        return plan.describe() if plan.fits else plan.why

    @property
    def room(self) -> float:
        """Bytes the cards have left at this shape, beside the whole brain placed on them."""
        plan = self.plan_at()
        if not plan.fits:
            return 0.0
        spare = sum(max(r.capacity - h, 0.0) for r, h in zip(plan.rooms, plan.held))
        if self.cap is not None:
            spare = min(spare, max(self.cap - self.state, 0.0))
        return float(spare)

    def episodes_left(self) -> int:
        """Stored episodes the life's card's room left would hold."""
        plan = self.plan_at()
        spare = max(plan.rooms[0].capacity - (plan.held[0] if plan.held else 0.0), 0.0) if plan.fits else 0.0
        return int(spare // self.episode_bytes) if self.episode_bytes > 0 else 0

    def describe(self) -> str:
        """The one-line summary."""
        left = self.layers_left
        return (f"room to grow: {self.room / GB:.1f} GB across {len(self.online) + 1} cards (the whole brain cut "
                f"across them), about {left} more workspace layer{'s' if left != 1 else ''}")

    def lines(self) -> List[str]:
        """The budget, one line a card, then the cut."""
        plan = self.plan_at()
        out = []
        for position, room in enumerate(plan.rooms):
            held = plan.held[position] if position < len(plan.held) else 0.0
            out.append(f"{room.label}: holds {room.capacity / GB:.1f} GB of the brain, {held / GB:.1f} GB placed")
        out.append(f"now: {self.layers} workspace layers x {self.hidden} units, {self.trainable / 1e6:.1f}M trainable; "
                   f"the cut: {self.describe_cut()}")
        if self.cap is not None:
            out.append(f"your limit on the training state: {self.cap / GB:.1f} GB")
        out.append(self.describe())
        out.extend(f"note: {n}" for n in self.notes)
        return out

    def as_dict(self) -> Dict[str, object]:
        """The figures and the map, JSON-ready."""
        out = super().as_dict()
        out["map"] = self.plan_at().as_dict()
        return out

    def now(self, trainer) -> "BrainBudget":
        """This budget at the trainer's shape now (after a growth measured before)."""
        grown = super().now(trainer)
        grown._plans = {}
        return grown


def brain_budget(spark, stages: Sequence[StageRoom], units: Sequence[Unit], cfg, *, layers: int, hidden: int,
                 dim: int, windows: int, head_speed: float = 0.0, cap_gb: Optional[float] = None,
                 notes: Sequence[str] = (), home_machine: str = "") -> BrainBudget:
    """A ``BrainBudget`` from the life's card measured as if the whole brain were on it (``spark``: a
    ``budget.Budget``), the other cards' rooms (``stages``: each with its ``machine``, the life's
    ``home_machine`` or another), and the brain's ``units``."""
    budget = BrainBudget(spark=spark, shards=list(stages), layers=int(layers), hidden=int(hidden), dim=int(dim),
                         notes=list(notes) + list(spark.notes), units=list(units), windows=int(windows), cfg=cfg,
                         home_machine=str(home_machine or ""))
    budget.head_speed = float(head_speed or 0.0)
    return budget.with_cap(cap_gb)


def largest_part(units: Sequence[Unit], cost: Callable[[Unit, int], float]) -> Tuple[Optional[Unit], float]:
    """The unit placed whole that needs the most (a region is never split: its bound against the
    largest card), and its bytes."""
    parts = [u for u in units if u.kind == "part" and not u.pinned]
    if not parts:
        return None, 0.0
    unit = max(parts, key=lambda u: cost(u, 0))
    return unit, cost(unit, 0)


def day(units: Sequence[Unit], rooms: Sequence[Room], home_need: float, weights: float = 2.0) -> Plan:
    """The living brain by day across ``rooms`` (each at what it has free by day): its working memory
    (``home_need``) on the life's card, then its weights for the brain and the daily battery's fork,
    the parts first, filled card by card (a moment passes the cards in turn)."""
    rooms = [Room(**asdict(r)) for r in rooms]
    if rooms:
        rooms[0].capacity = max(rooms[0].capacity - home_need, 0.0)
    return place(units, rooms, day_cost(rooms, weights), balanced=False)


# ------------------------------------------------------------------ measured on a placed trainer
def _held_on(trainer, device) -> float:
    """Bytes the trainer's own tensors hold on ``device`` (its brain, slow copy, narrative cortex,
    gradients and optimizer moments): given back when the card's room is measured with them on it."""
    import torch

    seen: set = set()
    total = 0.0
    modules = [getattr(trainer, name, None) for name in ("model", "target", "narrative")]
    for module in modules:
        if module is None:
            continue
        for tensor in list(module.parameters()) + list(module.buffers()):
            if id(tensor) in seen or tensor.device != device:
                continue
            seen.add(id(tensor))
            total += tensor.numel() * tensor.element_size()
            if getattr(tensor, "grad", None) is not None:
                total += tensor.grad.numel() * tensor.grad.element_size()
    optimizer = getattr(trainer, "optimizer", None)
    for state in (getattr(optimizer, "state", None) or {}).values():
        for value in state.values():
            if torch.is_tensor(value) and value.device == device:
                total += value.numel() * value.element_size()
    return total


def measure_map(trainer, *, batch: Optional[int] = None, stores: int = 2, life_copy: bool = False,
                cap_gb: Optional[float] = None) -> BrainBudget:
    """``budget.measure`` for a trainer whose brain is placed across this machine's cards
    (``trainer.device_map``): the life's card measured with the whole brain's figures, every other card
    of the map at its memory with what the brain holds there given back, each card's speed, and the
    brain's units as they are now (``inventory``)."""
    import torch

    from .budget import NIGHT_BATCH, _build, _teacher_bytes, device_memory, workspace_shape
    from .cards import card_rate

    placement = trainer.device_map
    cfg = trainer.cfg
    home = placement.device_of(placement.home)
    memory = device_memory(home)
    trainable = sum(p.numel() for p in getattr(trainer, "_trainable", None) or
                    [p for p in trainer.model.parameters() if p.requires_grad])
    optimizer = getattr(trainer, "optimizer_name", "") or "AdamW (fp32 state)"
    shape = workspace_shape(trainer.model)
    windows = int(batch or NIGHT_BATCH) * int(cfg.sequence_length)
    spark = _build(cfg, memory, trainable=int(trainable), optimizer=optimizer, shape=shape, windows=windows,
                   stores=stores, life_copy=life_copy, extra={"a teacher loaded here": _teacher_bytes(trainer)},
                   cap_gb=None, notes=["the whole brain is placed across this machine's cards "
                                       "(brain/regionparallel/devicemap.py): this budget counts every one"])

    def speed(device) -> float:
        if device.type != "cuda" or not torch.cuda.is_available():
            return 0.0
        props = torch.cuda.get_device_properties(device)
        return card_rate(props.name, (int(props.major), int(props.minor)))[0]

    rooms = []
    for label in placement.map.devices:
        if label == placement.home or placement.map.remote(label) is not None:
            continue
        device = placement.device_of(label)
        found = dict(device_memory(device))
        if found.get("free") is not None:
            found["free"] = float(found["free"]) + _held_on(trainer, device)
        room = StageRoom.of(label, found, optimizer, cfg.param_dtype)
        room.speed, room.link, room.machine = speed(device), "pcie", ""
        rooms.append(room)
    units = inventory(trainer.model, cfg, {"narrative": trainer.narrative} if hasattr(trainer, "narrative") else None)
    return brain_budget(spark, rooms, units, cfg, layers=int(shape["layers"]), hidden=int(shape["hidden"]),
                        dim=int(shape["dim"] or cfg.model_dim), windows=windows, head_speed=speed(home), cap_gb=cap_gb)


# ------------------------------------------------------------------ what ./hbp fit says
def _work(unit: Unit) -> float:
    """A unit's share of a window's work: its parameters times the tokens it computes on."""
    return float(unit.params * max(unit.tokens, 1))


def night_across(plan: Plan, window_seconds: Optional[float], cfg, rows: int = 4,
                 hours: float = 4.0) -> Optional[Dict[str, object]]:
    """A night window across ``plan``'s cards, from ``window_seconds`` on the life's card alone (were it
    large enough): the parts' work on their cards in turn; each stack's layers pipelined over the cards
    it spans, ``rows`` in flight (GPipe's schedule: the slowest card's share of it times ``(rows + k - 1)
    / rows``); each card at its speed relative to the life's; and every crossing a window
    (``cards.window_bytes`` over its link). Seconds a window, windows a night, the speed-up over the
    life's card alone; None without a window's seconds."""
    from .cards import LINKS, link_seconds, window_bytes

    if window_seconds is None or not plan.fits:
        return None
    rates = _rate([r.speed for r in plan.rooms])
    head = rates[0]
    total = sum(_work(u) for u in plan.units) or 1.0
    serial = sum(_work(u) * head / rates[plan.where[u.name]] for u in plan.units if u.kind == "part") / total
    stacks: Dict[str, Dict[int, float]] = {}
    for unit in plan.units:
        if unit.kind == "layer":
            share = stacks.setdefault(unit.stack, {})
            card = plan.where[unit.name]
            share[card] = share.get(card, 0.0) + _work(unit) * head / rates[card] / total
    piped, widest = 0.0, 1
    for share in stacks.values():
        spread = len(share)
        widest = max(widest, spread)
        bubble = (rows + spread - 1) / float(max(rows, 1))
        piped += max(share.values()) * bubble if spread > 1 else sum(share.values())
    links = plan.crossings()
    cross = sum(link_seconds(k, window_bytes(cfg)) for k in links)
    seconds = window_seconds * (serial + piped) + cross
    cut = sum(sum(s.values()) for s in stacks.values())
    return {"window_s": round(seconds, 3), "windows": int(hours * 3600 / seconds) if seconds > 0 else 0,
            "speedup": round(window_seconds / seconds, 2) if seconds > 0 else 0.0, "stages": len(plan.used),
            "bubble": round((rows + widest - 1) / float(max(rows, 1)), 2), "crossing_s": round(cross, 4),
            "cut_share": round(cut, 3), "crossings": len(links),
            "links": sorted({LINKS.get(k, LINKS["1gbe"])[2] for k in links})}


def units_weights(units: Sequence[Unit], weights: float = 2.0) -> float:
    """Bytes of the living brain by day and the daily battery's fork: its weights twice, with 5%."""
    return parameters(units) * weights * 2 * 1.05


#: A moment's working memory by day (``hardware.INFERENCE_GB``), bytes.
INFERENCE_BYTES = 2.0 * GB


def day_across(units: Sequence[Unit], rooms: Sequence[Room], cfg, *, weights: float = 2.0,
               moment_seconds: Optional[float] = None) -> Dict[str, object]:
    """How the living brain lives by day on ``rooms`` (each at what it has free by day, the life's card
    first): ``whole`` when its weights and a fork for the daily battery fit the life's card beside a
    moment's working memory; else ``across`` the cards the day's map needs (``day``; the life places it
    so, ``devicemap.living``: 8-bit weights by day are counted elsewhere, not built), each crossing of a
    moment counted — refused over Wi-Fi or the internet, past the live senses' deadline, or where the
    cards do not hold it."""
    from .cards import LINKS, REFUSED_LINKS, SENSES_DEADLINE_MS, TICK_SECONDS, link_seconds, moment_bytes

    working = INFERENCE_BYTES
    need = units_weights(units, weights)
    precision = "bf16" if weights <= 2.0 else "fp32"
    if rooms and need + working <= rooms[0].capacity:
        return {"how": "whole", "cards": 1, "added_ms": 0.0, "words": f"whole on its first card, in {precision}"}
    plan = day(units, rooms, working, weights)
    if not plan.fits:
        return {"how": "refused", "cards": len(rooms), "added_ms": None,
                "words": f"its weights ({need / GB:.0f} GB in {precision}) do not fit these cards by day ({plan.why})"}
    links = plan.crossings()
    added = sum(link_seconds(k, moment_bytes(cfg)) for k in links) * 1000.0
    used = len(plan.used)
    out = {"how": "across", "cards": used, "added_ms": round(added, 2), "crossings": len(links),
           "links": sorted({LINKS.get(k, LINKS["1gbe"])[2] for k in links}), "map": plan.describe(),
           "words": f"across {used} cards, one moment at a time: +{added:.2f} ms a moment ({len(links)} crossings; "
                    f"{plan.describe()})"}
    bad = [k for k in links if k in REFUSED_LINKS]
    if bad:
        out.update(how="refused", words=f"refused: a moment would cross {LINKS[bad[0]][2]}, which no tick waits for")
    elif added > SENSES_DEADLINE_MS:
        out.update(how="refused", words=f"refused: +{added:.0f} ms a moment passes the live senses' "
                                         f"{SENSES_DEADLINE_MS:.0f} ms deadline")
    elif moment_seconds is not None and moment_seconds + added / 1000.0 > TICK_SECONDS:
        out["words"] += (f"; with its {moment_seconds:.2f} s moment that is past the {TICK_SECONDS} s tick: "
                         f"the world waits for it (lockstep)")
    return out


def day_rooms(cards, labels: Optional[Sequence[str]] = None) -> List[Room]:
    """The cards (``cards.Card``s, the life's first) as the day's rooms: each at its free memory (its
    headroom and its helpers left out), with its speed, its machine and its link."""
    return [Room(label=(labels[i] if labels else c.label), capacity=c.free, speed=c.tflops, machine=c.machine,
                 link=c.link if i else "") for i, c in enumerate(cards)]


def span_whole(cfg, cards, budget: BrainBudget, *, preset: str = "",
               seconds: Optional[Tuple[float, float]] = None, stages_budget=None) -> Dict[str, object]:
    """One brain across ``cards`` (the life's first, in cut order: ``cards.Card``s), counted with the whole
    brain's budget (``BrainBudget``): whether it trains whole, the map (which card holds which parts and
    layers), how far it grows on them (``owner.largest``), its day (``day_across``) and its night
    (``night_across``, from ``speed.gpu_estimate`` on the life's kind of card, or ``seconds``: a moment's
    and a night window's there). What still bounds it: the sum of the cards, and the largest part
    against the largest card of the life's machine. ``stages_budget``: across machines, the workspace's
    own stages (``budget.CoreBudget``), which grow where their layers are: where they hold the brain and
    grow it further, that is what it grows to (the life's night takes them first). Estimates. The keys
    ``cards.span`` gave, and more."""
    from . import owner
    from . import speed as speeds
    from .cards import LINKS, REFUSED_LINKS

    head = cards[0]
    plan = budget.plan_at()
    able, why = budget.fits(budget.layers, budget.hidden)
    trainable = parameters(budget.units)
    out: Dict[str, object] = {
        "preset": preset, "fits": bool(able), "whole_brain": True, "cards": len(cards),
        "needed": len(plan.used) if able else None, "trainable_b": round(trainable / 1e9, 2), "grown": None,
        "layers": budget.layers, "stages": [plan.rooms[i].label for i in plan.used] if able else [],
        "bounds": budget.bounds() if able else None, "map": plan.describe() if able else "",
        "precision": sorted({c.precision for c in cards}),
        "unsupported": sorted({c.why for c in cards if not c.trains and c.why}),
        "links": sorted({LINKS.get(c.link, LINKS["1gbe"])[2] for c in cards[1:]}),
        "refused_links": sorted({LINKS[c.link][2] for c in cards[1:] if c.link in REFUSED_LINKS}),
    }
    rooms = budget.rooms()
    cost = night_cost(budget, budget.units, rooms, budget.windows, cfg)
    part, need = largest_part(budget.units, cost)
    near = [r for r in rooms if r.machine == rooms[0].machine]
    out["bound"] = {"part": part.words if part else "", "part_gb": round(need / GB, 2),
                    "card_gb": round(max((r.capacity for r in near), default=0.0) / GB, 2),
                    "total_gb": round(sum(r.capacity for r in rooms) / GB, 1)}
    if able:
        target = owner.largest(cfg, budget, memory_filling=False)
        out["grown"] = {"b": round(target.parameters / 1e9, 2), "layers": target.layers, "hidden": target.hidden}
    else:
        out["why"] = why
    if stages_budget is not None and stages_budget.fits(budget.layers, budget.hidden)[0]:
        target = owner.largest(cfg, stages_budget, memory_filling=False)
        if out["grown"] is None or target.parameters > out["grown"]["b"] * 1e9:
            out["grown"] = {"b": round(target.parameters / 1e9, 2), "layers": target.layers, "hidden": target.hidden,
                            "how": "the workspace's own stages across the machines, the rest of the brain on the first"}
            out["fits"] = True
            out.pop("why", None)
    known = speeds.gpu_estimate(preset, cfg, trainable, head.tflops, "card") if head.tflops else None
    if seconds is not None and all(seconds):
        known = speeds.Speed("card", float(seconds[0]), float(seconds[1]), "estimated", "as fit counts it")
    moment = known.moment if known is not None else None
    out["moment_s"] = round(moment, 3) if moment is not None else None
    weights = 2.0 if head.precision == "bf16" else 4.0
    near = [c for c in cards if c.trains and c.machine == head.machine] or cards[:1]
    out["day"] = day_across(budget.units, day_rooms(near), cfg, weights=weights, moment_seconds=moment)
    if able and known is not None:
        out["night"] = night_across(plan, known.night_window, cfg)
        out["night_alone"] = int(4.0 * 3600 / known.night_window) if known.night_window else None
    return out
