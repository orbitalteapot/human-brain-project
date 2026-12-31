"""How much room the core has to grow, measured on the device it trains on.

The night may grow the brain (``brain/agency/tuning.py``'s growth plans) and the owner
may ask it to (``./hbp grow``). Either way the one question is whether the machine holds
the result, and before this module nobody asked it: every tuner was built without a
budget, so growth was bounded only by a count of layers, and on the Spark a brain could
have grown itself past its memory and failed in the middle of a night.

**The budget is what the training state may reach**::

    total memory of the core's device                         (measured)
  - headroom: on the Spark the life's plan's (the system, the other containers, the
    runtime, the page cache); elsewhere the machine's reserve
  - what stays resident here beside the training state:
        activations at the training batch (or the self-change gate, if larger), the
        episodic stores at full capacity, a local teacher, the life's own copy of the
        weights while the night trains one, undo snapshots kept in memory
  = what weights, gradients, optimizer moments and the slow target may take

and the **room to grow** is that budget less what the training state takes now. Growth
of every kind costs its new parameters at the bytes per parameter of the optimizer
*actually in use* (the 8-bit path or plain AdamW's fp32 moments, which is almost twice
as much: ``brain.hardware.optimizer_state_bytes``), plus the activations it adds, and is
refused when the room does not hold it, or when the device does not have that much free
right now.

**Measured, not configured.** Each start and each night measure it again from the
device itself (``torch.cuda`` for a GPU, ``/proc/meminfo`` for a CPU), so a machine
with more memory raises it by itself. The owner may only lower it (``--memory-budget-gb``).

**Built on the life's plan** (``brain/machines.py``, ``brain.hardware.life_plan``): on the
Spark — a unified pool, or this process among the Spark's containers — what is not the
brain is the plan's: the operating system, the other containers, the life's runtime and
the page cache kept free (``machines.SPARK_HEADROOM``), the self-change gate at its limit
(``GATE_GB``) or a step's activations, whichever is larger (the gate runs a change's tests
while the trainer rests, as the plan's night phases count it), and the allocator's slack
(``FRAGMENTATION`` of the tensors). Activations are the plan's measured fits
(``hardware.activation_bytes``), a stored episode costs what the plan counts (its vectors
and Python's own memory), and undo snapshots are counted where they stay in memory. On
any other machine the headroom is ``hardware.Machine``'s reserve. Every part is listed in
``lines``; the plan's figures are estimates, not measurements on a Spark.

The donor's layers (``brain/regions/donor.py``) are not resident apart from the brain:
they *are* its reading, speech and workspace, counted with the training state.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

GB = 1e9

#: Never take the last of what the device reports free: the allocator's own slack, a
#: checkpoint being written, a page rendering.
FREE_MARGIN = 2e9

GATE = "self-change gate"


def spark_neighbours() -> Dict[str, float]:
    """What the Spark keeps for everything that is not the life's tensors, by the life's
    plan (``brain/machines.py``: estimates). The self-change gate is not here: it runs a
    change's tests at night while the trainer rests, so the larger of it and a step's
    activations is counted (``_build``), as the plan's night phases do."""
    from .. import machines

    return {f"{name}: {why}": gb * GB for name, (gb, why) in machines.SPARK_HEADROOM.items()}
#: The life's settings, mounted into its container (``deploy/compose.yaml``): the sign
#: that this process runs among the Spark's containers.
CONTAINER_SIGN = Path("/etc/hbp/life.env")

#: Episodic stores held at once at night: the life's (or the conversation's) and the
#: night trainer's (``docs/soak.md``, finding F).
NIGHT_STORES = 2
#: Rows a night trains on (``night.py``'s ``--batch-size``; the life's nights use 4).
NIGHT_BATCH = 4


# ------------------------------------------------------------------ bytes
def bytes_per_parameter(optimizer: str, param_dtype: str = "bf16", ema_fraction: Optional[float] = None
                        ) -> float:
    """Training-state bytes per parameter for the optimizer actually built: its name as
    ``brain.optim.build_optimizer`` returns it ("AdamW8bit (bitsandbytes)", "AdamW (fp32
    state)") — 8-bit moments or fp32 ones — and the weights' dtype."""
    from ..hardware import EMA_FRACTION, optimizer_state_bytes

    eight_bit = "8bit" in str(optimizer).lower()
    return optimizer_state_bytes(eight_bit, param_dtype,
                                 EMA_FRACTION if ema_fraction is None else ema_fraction)


def grown_bytes_per_parameter(optimizer: str, param_dtype: str = "bf16") -> float:
    """The same for a parameter of the workspace: the slow target mirrors all of it."""
    return bytes_per_parameter(optimizer, param_dtype, ema_fraction=1.0)


def predicted_optimizer(cfg) -> str:
    """The optimizer a trainer would build here, by the backends that load."""
    if not getattr(cfg, "use_8bit_optimizer", True):
        return "AdamW (fp32 state)"
    from ..hardware import eight_bit_available

    ok, which = eight_bit_available()
    return f"AdamW8bit ({which})" if ok else "AdamW (fp32 state)"


# ------------------------------------------------------------------ the device
def _meminfo() -> Tuple[Optional[float], Optional[float]]:
    """Total and available memory in bytes from ``/proc/meminfo``; without it, the total from
    ``sysconf`` and None for available, or ``(None, None)``."""
    try:
        fields = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, _, rest = line.partition(":")
            fields[name] = float(rest.split()[0]) * 1024
        return fields.get("MemTotal"), fields.get("MemAvailable")
    except (OSError, ValueError, IndexError):
        pass
    try:
        return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")), None
    except (ValueError, OSError, AttributeError):
        return None, None


def device_memory(device) -> Dict[str, object]:
    """``{"name", "total", "free", "unified", "gpu"}`` of the device the core trains on,
    in bytes, from the device itself."""
    import torch

    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_available():
        index = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        try:
            free = float(torch.cuda.mem_get_info(index)[0])
        except Exception:  # noqa: BLE001 — a driver that will not say: the static budget only
            free = None
        return {"name": props.name, "total": float(props.total_memory), "free": free,
                "unified": bool(getattr(props, "is_integrated", False)), "gpu": True}
    total, free = _meminfo()
    return {"name": f"CPU ({os.cpu_count() or 0} cores)", "total": float(total or 0.0),
            "free": free, "unified": True, "gpu": False}


def planned_memory(name: str, total: float, *, gpu: bool, unified: bool,
                   neighbours: Optional[Dict[str, float]] = None) -> Dict[str, object]:
    """A machine as the owner describes it rather than as this process finds it, in
    ``device_memory``'s form: ``name``, ``total`` bytes, a GPU or not, its memory unified with
    the CPU's or not, and ``neighbours``: what other processes take there beside the life
    (bytes by what they are: the world, the senses' hosts on the same card). ``./hbp fit``
    plans each machine set with these (``brain/growth/fit.py``); nothing about the machine
    this runs on is read for it (``on_the_spark``, ``neighbours``)."""
    return {"name": str(name), "total": float(total), "free": None, "gpu": bool(gpu),
            "unified": bool(unified), "planned": True,
            "neighbours": {str(k): float(v) for k, v in (neighbours or {}).items()}}


def on_the_spark(memory: Dict[str, object], sign: Optional[Path] = None) -> bool:
    """A unified GPU pool (the Spark's GB10), or this process among the Spark's containers
    (``sign``: the life's settings mounted there), unless those settings put the brain in this
    machine's RAM (``_brain_in_ram``: the owner's PC runs the same containers). A planned
    machine (``planned_memory``) is judged by what it is said to be alone: the process planning
    it may well run among the Spark's containers."""
    if memory.get("planned"):
        return bool(memory.get("gpu") and memory.get("unified"))
    sign = CONTAINER_SIGN if sign is None else sign
    if memory.get("gpu") and not memory.get("unified"):
        return False                          # a card with memory of its own: a PC, whatever is mounted here
    return bool(memory.get("gpu") and memory.get("unified")) or (sign.exists() and not _brain_in_ram(sign))


def _brain_in_ram(settings: Path) -> bool:
    """Whether the life's settings (its ``life.env``, which every life's container mounts, the
    owner's PC's too) put its brain in this machine's RAM (``--compute cpu`` or ``offload``,
    ``brain/compute.py``): a PC, budgeted by its own reserve, never by the Spark's plan. A file
    that cannot be read says nothing (the Spark's, as before)."""
    try:
        text = settings.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in text.splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "LIFE_ARGS":
            words = value.strip().strip("'\"").split()
            return any(word == "--compute" and following.split(":")[0] in ("cpu", "offload")
                       for word, following in zip(words, words[1:]))
    return False


def headroom(memory: Dict[str, object]) -> float:
    """What is left alone on a machine that is not the Spark (whose headroom is the
    plan's, itemised in ``neighbours``): ``brain.hardware.Machine.reserve_gb`` for a GPU (a
    gigabyte of a card), and a tenth of a CPU's memory (at least 2 GB) for the system."""
    from ..hardware import Machine

    if on_the_spark(memory):
        return 0.0
    total = float(memory["total"])
    if memory.get("gpu"):
        return Machine(total_gb=total / 2**30, unified=bool(memory.get("unified"))).reserve_gb * 2**30
    return max(0.10 * total, 2 * GB)


def neighbours(memory: Optional[Dict[str, object]] = None, environ=None,
               sign: Optional[Path] = None) -> Dict[str, float]:
    """On the Spark: everything that is not the life's tensors, by the life's plan.
    ``HBP_NEIGHBOURS_GB`` (anywhere): what the other processes and containers beside the
    life take, instead of the plan's containers and gate. A planned machine
    (``planned_memory``): the Spark's plan where it is a Spark, and the neighbours it was
    described with; this process's environment says nothing about it."""
    if (memory or {}).get("planned"):
        out = spark_neighbours() if on_the_spark(memory) else {}
        out.update({str(k): float(v) for k, v in (memory.get("neighbours") or {}).items()})
        return out
    environ = os.environ if environ is None else environ
    out = spark_neighbours() if on_the_spark(memory or {}, sign) else {}
    given = environ.get("HBP_NEIGHBOURS_GB")
    if given:
        try:
            share = max(float(given), 0.0) * GB
        except ValueError:
            return out
        out = {k: v for k, v in out.items() if not k.startswith("containers")}
        if YIELDED:
            # The advisor yields its memory tonight (brain/night_teacher.py): its share is free.
            out["other processes and containers, the advisor yielding (HBP_NEIGHBOURS_GB)"] = \
                max(share - YIELDED, 0.0)
        else:
            out["other processes and containers (HBP_NEIGHBOURS_GB)"] = share
    return out


#: Bytes of the neighbours the advisor gives back while it yields (``yielding``).
YIELDED = 0.0


class yielding:
    """While inside, the budget counts the neighbours less ``gb`` (the advisor's share, yielded for
    a night: ``frozen.plan_tonight``)."""

    def __init__(self, gb: float):
        self.gb = max(float(gb), 0.0) * GB

    def __enter__(self):
        global YIELDED
        self.before, YIELDED = YIELDED, self.gb
        return self

    def __exit__(self, *_):
        global YIELDED
        YIELDED = self.before


# ------------------------------------------------------------------ the brain
def workspace_of(model):
    """The brain's workspace stack (``prefrontal_cortex.workspace``), or None when it has
    none with layers."""
    workspace = getattr(getattr(model, "prefrontal_cortex", None), "workspace", None)
    return workspace if workspace is not None and hasattr(workspace, "layers") else None


def ffn_hidden(layer) -> Optional[int]:
    """A workspace layer's feed-forward width (its ``down_proj``'s input features), or None
    when the layer has no such feed-forward."""
    ffn = getattr(layer, "ffn", None)
    down = getattr(ffn, "down_proj", None)
    return int(down.weight.shape[1]) if down is not None else None


def self_cortex_layers(model) -> list:
    """The self cortex's layers (``brain/regions/self_cortex.py``), or none."""
    stack = getattr(getattr(model, "self_cortex", None), "stack", None)
    return list(getattr(stack, "layers", None) or [])


#: The regions whose stacks of layers a partial night may let take turns besides the workspace's
#: (``language_layers``): speech's decoder and reading's encoder, in that order.
LANGUAGE_REGIONS = ("language_production", "language_cortex")


def language_stacks(model) -> List[Tuple[str, list]]:
    """The language's stacks of layers (``LANGUAGE_REGIONS``): each region's lists of two or more
    layers with trainable parameters (speech's decoder blocks, reading's encoder), by region, a
    list found inside another not counted again."""
    import torch.nn as nn

    out: List[Tuple[str, list]] = []
    for region in LANGUAGE_REGIONS:
        part = getattr(model, region, None)
        if part is None:
            continue
        taken: set = set()
        for _, sub in part.named_modules():
            if id(sub) in taken:
                continue
            layers = getattr(sub, "layers", None)
            if isinstance(layers, nn.ModuleList) and len(layers) > 1 \
                    and any(p.requires_grad for p in layers.parameters()):
                out.append((region, list(layers)))
                taken.update(id(m) for m in layers.modules())
    return out


def language_layers(model) -> list:
    """Every layer of the language's stacks (``language_stacks``), in one ring: what a partial night
    lets take turns too when not one workspace layer can train beside the whole language."""
    return [layer for _, layers in language_stacks(model) for layer in layers]


def workspace_shape(model) -> Dict[str, int]:
    """Layers, parameters per layer, feed-forward width and model width of the workspace;
    ``paired``: the self cortex's layer parameters per workspace layer, which a partial night
    trains and freezes with the workspace layer each is paired with (``partial.paired``); and the
    language's stacks (``language_layers``): how many layers, and their trainable parameters in
    regions the slow copy mirrors (``language_mirrored``) and in the others (``language_plain``); and
    ``day``: the parameters the day learns (``day_learning.parameters``)."""
    from ..brain import TARGET_MODULES
    from ..day_learning import parameters

    groups = getattr(model, "day_learning_groups", None)
    day = parameters(model) if callable(groups) else 0
    workspace = workspace_of(model)
    if workspace is None or not len(workspace.layers):
        return {"layers": 0, "per_layer": 0, "hidden": 0, "dim": 0, "paired": 0,
                "language": 0, "language_mirrored": 0, "language_plain": 0, "day": day}
    last = workspace.layers[-1]
    per_layer = sum(p.numel() for p in last.parameters())
    hidden = ffn_hidden(last) or 0
    norm = getattr(last, "ffn_norm", None)
    dim = int(norm.weight.shape[0]) if norm is not None else 0
    selfs = sum(p.numel() for layer in self_cortex_layers(model) for p in layer.parameters() if p.requires_grad)
    stacks = language_stacks(model)
    counted = {"mirrored": 0, "plain": 0}
    for region, layers in stacks:
        kind = "mirrored" if region in TARGET_MODULES else "plain"
        counted[kind] += sum(p.numel() for layer in layers for p in layer.parameters() if p.requires_grad)
    return {"layers": len(workspace.layers), "per_layer": int(per_layer), "hidden": hidden, "dim": dim,
            "paired": int(round(selfs / len(workspace.layers))),
            "language": sum(len(layers) for _, layers in stacks),
            "language_mirrored": int(counted["mirrored"]), "language_plain": int(counted["plain"]), "day": day}


def _activation_bytes(cfg) -> float:
    return 2.0 if getattr(cfg, "param_dtype", "bf16") == "bf16" else 4.0


def activations(cfg, windows: int) -> float:
    """The whole brain's activations at ``windows`` per step: the life's plan's measured
    fits (``brain.hardware.activation_bytes``), or for a brain they do not cover the
    measured per-window figure at width 1152 scaled as width**0.6."""
    from .. import hardware

    try:
        return float(hardware.activation_bytes(cfg, windows))
    except Exception:  # noqa: BLE001 — the fits need its tokenizer; the scaled figure bounds it
        return hardware.ACTIVATION_PER_WINDOW * (cfg.model_dim / 1152) ** 0.6 * windows


def layer_activation(cfg, windows: int, hidden: int, dim: Optional[int] = None,
                     checkpointing: Optional[bool] = None) -> float:
    """What one more workspace layer adds to a step's activations: with recompute
    (the default) its input, kept for the backward pass; without, everything it
    computes on the way (attention's projections, the gated feed-forward's)."""
    dim = int(dim or cfg.model_dim)
    tokens = int(getattr(cfg, "workspace_tokens", 32))
    checkpointing = (getattr(cfg, "gradient_checkpointing", True) if checkpointing is None
                     else checkpointing)
    per_token = dim if checkpointing else 6 * dim + 4 * int(hidden or 0)
    return float(windows * tokens * per_token * _activation_bytes(cfg))


def unit_activation(cfg, windows: int, layers: int, checkpointing: Optional[bool] = None) -> float:
    """What one more feed-forward unit in every workspace layer adds (nothing kept with
    recompute but the one layer being recomputed)."""
    tokens = int(getattr(cfg, "workspace_tokens", 32))
    checkpointing = (getattr(cfg, "gradient_checkpointing", True) if checkpointing is None
                     else checkpointing)
    count = 1 if checkpointing else max(int(layers), 1)
    return float(windows * tokens * 4 * count * _activation_bytes(cfg))


def episode_bytes(cfg) -> float:
    """One stored episode, as the life's plan counts it: fp16 vector and identity, its flag,
    and Python's own memory for its text (``hardware.EPISODE_PYTHON_BYTES``)."""
    from ..hardware import EPISODE_PYTHON_BYTES

    return (cfg.model_dim + getattr(cfg, "identity_dim", 128)) * 2.0 + 1 + EPISODE_PYTHON_BYTES


def episodic_bytes(cfg, stores: int = NIGHT_STORES, capacity: Optional[int] = None) -> float:
    """``stores`` episodic stores at full capacity."""
    capacity = int(cfg.episodic_capacity if capacity is None else capacity)
    return float(stores) * capacity * episode_bytes(cfg)


# ------------------------------------------------------------------ the budget
@dataclass
class Budget:
    """The room the core has, on one device, at one moment."""

    device: str
    total: float
    headroom: float
    neighbours: Dict[str, float]
    resident: Dict[str, float]
    optimizer: str
    bytes_per_parameter: float          # the training state's average
    grown_bytes_per_parameter: float    # a workspace parameter's (its slow copy is whole)
    copy_bytes_per_parameter: float     # the life's own copy, while the night trains one
    trainable: int
    per_layer: int                      # parameters of one workspace layer
    layer_activation: float             # bytes one more layer adds to a step
    unit_parameters: int                # parameters one more feed-forward unit adds (all layers)
    unit_activation: float
    episode_bytes: float                # bytes of one more episode across the stores
    slack: float = 0.0                  # the allocator's, as a share of the tensors (the Spark's plan)
    free: Optional[float] = None
    cap: Optional[float] = None         # the owner's limit on the training state
    measured_at: float = field(default_factory=time.time)
    notes: List[str] = field(default_factory=list)
    hidden: int = 0                     # the workspace feed-forward's units, as measured (0: unknown)
    layers: int = 0                     # the workspace's layers, as measured (0: unknown)
    weight_bytes: float = 2.0           # one weight in the weights' dtype (bf16: 2; fp32: 4)
    paired_per_layer: int = 0           # the self cortex's layer parameters per workspace layer
    language_layers: int = 0            # the language's stacks' layers (``language_layers``)
    language_mirrored: int = 0          # their parameters the slow copy mirrors (reading's)
    language_plain: int = 0             # and those it does not (speech's)
    day_parameters: int = 0             # the parameters the living brain learns by day (day_learning.py)

    # ---------------------------------------------------------------- figures
    @property
    def state(self) -> float:
        """Bytes the training state takes now: every trainable parameter at the average bytes
        per parameter, plus the allocator's slack."""
        return self.trainable * self.bytes_per_parameter * (1.0 + self.slack)

    @property
    def for_state(self) -> float:
        """What the training state may reach."""
        limit = self.total - self.headroom - sum(self.neighbours.values()) - sum(self.resident.values())
        if self.cap is not None:
            limit = min(limit, self.cap)
        return max(limit, 0.0)

    @property
    def room(self) -> float:
        """Bytes of training state it may still add: ``for_state`` less ``state``,
        never negative."""
        return max(self.for_state - self.state, 0.0)

    def parameter_cost(self, parameters: int) -> float:
        """What ``parameters`` new workspace parameters cost: their training state (the
        slow copy whole), the life's copy of them while the night trains one, and the
        allocator's slack."""
        return parameters * (self.grown_bytes_per_parameter + self.copy_bytes_per_parameter) \
            * (1.0 + self.slack)

    def cost(self, parameters: int = 0, activation: float = 0.0, resident: float = 0.0) -> float:
        """What a growth costs in all: its parameters (``parameter_cost``), the activations
        it adds and anything else it keeps resident, with the allocator's slack."""
        return self.parameter_cost(parameters) + (activation + resident) * (1.0 + self.slack)

    @property
    def layer_cost(self) -> float:
        """What one more workspace layer costs, its activations included."""
        return self.cost(self.per_layer, self.layer_activation)

    @property
    def layers_left(self) -> int:
        """How many more workspace layers the room holds."""
        return int(self.room // self.layer_cost) if self.layer_cost > 0 else 0

    def units_left(self) -> int:
        """How many more feed-forward units (in every workspace layer at once) the
        room holds."""
        cost = self.cost(self.unit_parameters, self.unit_activation)
        return int(self.room // cost) if cost > 0 else 0

    def episodes_left(self) -> int:
        """How many more stored episodes (across the stores) the room holds."""
        return int(self.room // self.episode_bytes) if self.episode_bytes > 0 else 0

    # ---------------------------------------------------------------- deciding
    def allows(self, parameters: int = 0, activation: float = 0.0, resident: float = 0.0
               ) -> Tuple[bool, str]:
        """Whether growth costing this fits: in the room, and in what is free now."""
        need = self.cost(parameters, activation, resident)
        if need > self.room:
            return False, (f"it would need {need / GB:.2f} GB and the room to grow on {self.device} "
                           f"is {self.room / GB:.2f} GB")
        if self.free is not None and need > self.free - FREE_MARGIN:
            return False, (f"it would need {need / GB:.2f} GB and only {self.free / GB:.1f} GB is free "
                           f"on {self.device} now")
        return True, f"{need / GB:.3f} GB of {self.room / GB:.2f} GB room"

    def tighter(self, other: Optional["Budget"]) -> "Budget":
        """The tighter of two measurements (a cap the caller gave can only lower it)."""
        if other is None:
            return self
        return self if self.room <= other.room else other

    def with_cap(self, cap_gb: Optional[float]) -> "Budget":
        """Lower the owner's limit on the training state to ``cap_gb`` (a limit can only be
        lowered); returns itself. None or 0 changes nothing."""
        if cap_gb:
            cap = float(cap_gb) * GB
            self.cap = cap if self.cap is None else min(self.cap, cap)
        return self

    # ---------------------------------------------------------------- saying
    def describe(self) -> str:
        """The one-line summary: the room in GB and about how many more workspace layers."""
        return (f"room to grow: {self.room / GB:.1f} GB, about {self.layers_left} more "
                f"workspace layer{'s' if self.layers_left != 1 else ''}")

    def lines(self) -> List[str]:
        """The whole budget, one line per part: the device, what is subtracted from it and
        why, what the training state may reach, what it takes now, and the room."""
        out = [f"{self.device}: {self.total / GB:.1f} GB"
               + (f", {self.free / GB:.1f} GB free now" if self.free is not None else ""),
               f"  - headroom {self.headroom / GB:.1f} GB"]
        for name, value in self.neighbours.items():
            out.append(f"  - {name} {value / GB:.1f} GB")
        for name, value in self.resident.items():
            out.append(f"  - {name} {value / GB:.1f} GB")
        cap = f" (your limit {self.cap / GB:.1f} GB)" if self.cap is not None else ""
        out.append(f"  = the training state may reach {self.for_state / GB:.1f} GB{cap}")
        out.append(f"training state now: {self.trainable / 1e6:.1f}M parameters x "
                   f"{self.bytes_per_parameter:.2f} B ({self.optimizer})"
                   + (f" + {self.slack:.0%} allocator slack" if self.slack else "")
                   + f" = {self.state / GB:.2f} GB")
        out.append(f"{self.describe()} (a layer costs {self.layer_cost / GB:.3f} GB)")
        out.extend(f"note: {n}" for n in self.notes)
        return out

    def as_dict(self) -> Dict[str, object]:
        """Every field and the derived figures (``for_state``, ``room``, ``layers_left``,
        ``state_bytes``), JSON-ready."""
        out = asdict(self)
        out.update(for_state=self.for_state, room=self.room, layers_left=self.layers_left,
                   state_bytes=self.state)
        return out


# ------------------------------------------------------------------ measuring
def _teacher_bytes(trainer) -> float:
    """What the trainer's teacher holds on the trainer's own device, bytes: none of a teacher on a
    card of its own (a trip's on a machine of several cards: ``brain/trip.py`` ``trip_teacher``)."""
    import torch
    import torch.nn as nn

    core = getattr(getattr(trainer, "teacher", None), "core", None)
    if not isinstance(core, nn.Module):
        return 0.0
    device = torch.device(getattr(trainer, "device", None) or "cpu")
    index = device.index
    if device.type == "cuda" and index is None and torch.cuda.is_available():
        index = torch.cuda.current_device()

    def here(tensor) -> bool:
        if tensor.device.type != device.type:
            return False
        return device.type != "cuda" or (tensor.device.index or 0) == (index or 0)

    return float(sum(p.numel() * p.element_size() for p in core.parameters() if here(p))
                 + sum(b.numel() * b.element_size() for b in core.buffers() if here(b)))


def _build(cfg, memory: Dict[str, object], *, trainable: int, optimizer: str, shape: Dict[str, int],
           windows: int, stores: int, life_copy: bool, extra: Dict[str, float],
           cap_gb: Optional[float], notes: List[str], mirrored: Optional[int] = None) -> Budget:
    """Assemble a ``Budget`` from a measured device and the brain's figures. What stays
    resident is itemised: a step's activations at ``windows`` (on the Spark, the self-change
    gate's limit instead when that is larger: the two never run at once), the episodic
    stores, the life's copy of the weights when the night trains one, and ``extra`` (a
    teacher). On the Spark the allocator's slack is added to each.

    On a card of its own (a discrete GPU) the episodic stores and the undo snapshots are in
    the host's memory, not the card's, and cost the card nothing: the stores are made and
    loaded on the CPU (``EpisodicStore``'s device), and a snapshot is copied off the card
    (``brain/agency/sleep.py``, ``snapshot_folder``). They are said in the notes. Where the
    memory is one pool (the Spark, a CPU) the stores are counted in it.

    ``mirrored``: the parameters the slow (EMA) target copies, counted on the brain itself
    (``brain.brain.TARGET_MODULES``): a brain whose language is a donor's mirrors under half
    of itself, a grown one about 71% (``hardware.EMA_FRACTION``, the figure used when it is
    not counted)."""
    from .. import hardware, machines

    weights = _activation_bytes(cfg)
    spark = on_the_spark(memory)
    card = bool(memory.get("gpu")) and not memory.get("unified")
    notes = list(notes)
    stepping = activations(cfg, windows)
    if spark and machines.GATE_GB * GB > stepping:
        # The gate runs while the trainer rests: the larger of the two at any moment.
        resident = {f"{GATE} at its limit (while the trainer rests: more than a step's "
                    f"{stepping / GB:.1f} GB of activations)": machines.GATE_GB * GB}
    else:
        resident = {f"activations at {windows} windows a step"
                    + (" (more than the self-change gate's limit, which runs while the "
                       "trainer rests)" if spark else ""): stepping}
    stored = (f"{stores} episodic store{'s' if stores != 1 else ''} at "
              f"{cfg.episodic_capacity:,} episodes")
    if stores and not card:
        resident[stored] = episodic_bytes(cfg, stores)
    if life_copy:
        resident["the life's own copy of the weights, while the night trains one"] = trainable * weights
        from ..day_learning import night_bytes

        if shape.get("day"):
            # Its day learner rests by night (brain/day_learning.py, ``DayLearner.rest``): at most
            # the change it kept, until the night's checkpoint holds it.
            resident["the life's day learner, resting (what it kept, until the night's checkpoint holds it)"] = \
                night_bytes(int(shape["day"]))
    if card:
        held = hardware.NESTED_SNAPSHOTS * trainable * weights
        notes.append(("" if not stores else f"{stored} ({episodic_bytes(cfg, stores) / GB:.1f} GB) and ")
                     + f"undo snapshots ({hardware.NESTED_SNAPSHOTS} nested, {held / GB:.1f} GB) are in "
                       f"the host's memory, not the card's")
    resident.update({k: v for k, v in extra.items() if v})
    slack = machines.FRAGMENTATION if spark else 0.0
    if slack:
        resident = {k: v * (1.0 + slack) for k, v in resident.items()}
    hidden = shape["hidden"] or int(getattr(cfg, "workspace_ffn_hidden", 0) or 0)
    dim = shape["dim"] or cfg.model_dim
    budget = Budget(
        device=str(memory["name"]), total=float(memory["total"]), headroom=headroom(memory),
        neighbours=neighbours(memory), resident=resident, optimizer=optimizer, slack=slack,
        bytes_per_parameter=bytes_per_parameter(optimizer, cfg.param_dtype,
                                                (min(mirrored / trainable, 1.0) if mirrored and trainable else None)),
        grown_bytes_per_parameter=grown_bytes_per_parameter(optimizer, cfg.param_dtype),
        copy_bytes_per_parameter=weights if life_copy else 0.0,
        trainable=int(trainable), per_layer=int(shape["per_layer"]),
        layer_activation=layer_activation(cfg, windows, hidden, dim),
        unit_parameters=3 * dim * max(shape["layers"], 1),
        unit_activation=unit_activation(cfg, windows, shape["layers"]),
        episode_bytes=float(stores or 1) * episode_bytes(cfg),
        free=None if memory.get("free") is None else float(memory["free"]),
        notes=notes, hidden=int(hidden or 0), layers=int(shape["layers"]), weight_bytes=weights,
        paired_per_layer=int(shape.get("paired", 0) or 0),
        language_layers=int(shape.get("language", 0) or 0),
        language_mirrored=int(shape.get("language_mirrored", 0) or 0),
        language_plain=int(shape.get("language_plain", 0) or 0),
        day_parameters=int(shape.get("day", 0) or 0))
    return budget.with_cap(cap_gb)


def measure(trainer, *, batch: Optional[int] = None, stores: int = NIGHT_STORES, life_copy: bool = False,
            cap_gb: Optional[float] = None) -> Budget:
    """The budget of ``trainer``'s core on its device, now.

    ``batch``: rows a training step takes (the night's 4 by default; a life's day may
    take more); ``stores``: episodic stores resident at once; ``life_copy``: the life's
    own weights stay resident while this trainer trains a copy (``live_in_world.py``);
    ``cap_gb``: the owner's limit on the training state, which can only lower it."""
    if getattr(getattr(trainer, "core_pipeline", None), "installed", False):
        # The workspace's later layers on core shards: the machines' budget.
        return measure_core(trainer, batch=batch, stores=stores, life_copy=life_copy, cap_gb=cap_gb)
    if getattr(trainer, "device_map", None) is not None:
        # The whole brain across this machine's cards (brain/growth/stages.py): every card's room.
        from .stages import measure_map

        return measure_map(trainer, batch=batch, stores=stores, life_copy=life_copy, cap_gb=cap_gb)
    cfg = trainer.cfg
    memory = device_memory(trainer.device)
    trainable = sum(p.numel() for p in getattr(trainer, "_trainable", None) or
                    [p for p in trainer.model.parameters() if p.requires_grad])
    optimizer = getattr(trainer, "optimizer_name", "") or (
        "AdamW8bit" if type(trainer.optimizer).__name__.lower().endswith("8bit") else "AdamW (fp32 state)")
    windows = int(batch or NIGHT_BATCH) * int(cfg.sequence_length)
    extra = {"a teacher loaded here": _teacher_bytes(trainer)}
    notes = []
    if getattr(trainer, "core_pipeline", None) is not None:
        notes.append("part of the workspace trains on another machine: this budget is this "
                     "device's alone (./hbp status lists the others)")
    frozen = getattr(trainer, "frozen", None)
    if frozen is not None:
        # Tonight trains only some workspace layers (``brain/growth/frozen.py``). The budget
        # is the whole brain's all the same: the room it leaves is what growth would need,
        # and a brain that does not fit has none.
        trainable += int(frozen.parameters)
        notes.append(f"tonight {frozen.plan.trains_words()}: the budget counts the whole brain")
    return _build(cfg, memory, trainable=trainable, optimizer=optimizer,
                  shape=workspace_shape(trainer.model), windows=windows, stores=stores,
                  life_copy=life_copy, extra=extra, cap_gb=cap_gb, notes=notes, mirrored=_mirrored(trainer))


def _mirrored(trainer) -> Optional[int]:
    """The parameters the trainer's slow (EMA) target copies, or None when it has none to count."""
    import torch.nn as nn

    target = getattr(trainer, "target", None)
    if not isinstance(target, nn.Module):
        return None
    return int(sum(p.numel() for p in target.parameters())) or None


#: The meta brain's counts by config (``measure_config``): trainable parameters, those the slow target copies,
#: the workspace's shape.
_META_COUNTS: Dict[str, Tuple[int, int, dict]] = {}


def measure_config(cfg, device="auto", *, batch: Optional[int] = None, stores: int = NIGHT_STORES,
                   life_copy: bool = False, cap_gb: Optional[float] = None,
                   optimizer: Optional[str] = None, teacher_gb: float = 0.0,
                   shape: Optional[dict] = None, memory: Optional[Dict[str, object]] = None) -> Budget:
    """The budget of a brain made from ``cfg`` (a checkpoint's config sidecar) on this
    machine, without loading it: parameters counted on the meta device. What ``./hbp
    check`` and ``./hbp grow --plan`` read. ``memory``: another machine's, as the owner
    describes it (``planned_memory``: what ``./hbp fit`` asks), instead of this one's."""
    import torch

    from ..brain import TARGET_MODULES, Brain
    from ..hardware import sized
    from ..memory import NarrativeCortex

    if memory is None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        memory = device_memory(device)
    optimizer = optimizer or predicted_optimizer(cfg)
    # Countable where its donor and tokenizer are not (the life's plan's ``sized``).
    with sized(cfg) as (counted, notes):
        # The meta brain's counts depend on its config alone: built once a config (``./hbp fit`` counts each
        # preset many times, with what is moved beside it: docs/local-test-report.md, issue 10).
        key = repr(sorted(asdict(counted).items()))
        if key not in _META_COUNTS:
            with torch.device("meta"), torch.random.fork_rng(devices=[]):
                brain = Brain(counted)
                narrative = NarrativeCortex(counted)
            unique = {id(p): p for p in list(brain.parameters()) + list(narrative.parameters())}
            # What the slow target copies (``hardware.meta_counts``' ``mirrored``).
            _META_COUNTS[key] = (sum(p.numel() for p in unique.values() if p.requires_grad),
                                 sum(p.numel() for name in TARGET_MODULES if getattr(brain, name, None) is not None
                                     for p in {id(q): q for q in getattr(brain, name).parameters()}.values()),
                                 workspace_shape(brain))
            while len(_META_COUNTS) > 64:
                _META_COUNTS.pop(next(iter(_META_COUNTS)))
        trainable, mirrored, found = _META_COUNTS[key]
        found = dict(found)
        if shape is not None:
            shape.update(found)               # for the caller: the workspace it counted
        windows = int(batch or NIGHT_BATCH) * int(counted.sequence_length)
        return _build(counted, memory, trainable=trainable, optimizer=optimizer, shape=found,
                      windows=windows, stores=stores, life_copy=life_copy,
                      extra={"a teacher loaded here": float(teacher_gb) * GB}, cap_gb=cap_gb,
                      notes=list(notes), mirrored=mirrored)


def report_line(budget: Optional[Budget]) -> str:
    """One line for a night's report or ``./hbp check``."""
    if budget is None:
        return "room to grow: not measured (growth waits for a measured budget)"
    return budget.describe() + f" on {budget.device}"


def gib(value: float) -> str:
    """Bytes as ``"12.3 GB"``; ``"?"`` for infinity or NaN."""
    return f"{value / GB:.1f} GB" if math.isfinite(value) else "?"


# ------------------------------------------------------------------ across machines
#: What a core shard that is a second Spark keeps for itself (its own system, the shard's
#: runtime, a page cache kept free): the life's plan's figures for those, without the
#: life's other containers, which do not run there.
SHARD_SPARK_HEADROOM = ("os", "runtime", "page cache")


def shard_headroom(memory: Dict[str, object]) -> float:
    """What a core shard's machine keeps out of the stage it holds: a second Spark (a GPU
    whose memory is the machine's) its system, runtime and page cache as the life's plan
    counts them; a GPU card the CUDA context and allocator slack
    (``hardware.Machine.reserve_gb``); a CPU a tenth of its memory, at least 2 GB."""
    from .. import machines
    from ..hardware import Machine

    total = float(memory.get("total") or 0.0)
    if memory.get("gpu") and memory.get("unified"):
        return sum(machines.SPARK_HEADROOM[k][0] for k in SHARD_SPARK_HEADROOM) * GB
    if memory.get("gpu"):
        return Machine(total_gb=total / 2**30, unified=False).reserve_gb * 2**30
    return max(0.10 * total, 2 * GB)


@dataclass
class StageRoom:
    """One core shard's room for the workspace's layers (``brain/regionparallel``)."""

    name: str
    total: float                        # bytes its device holds
    headroom: float                     # what its machine keeps for itself
    bytes_per_parameter: float          # a workspace parameter's training state there
    slack: float = 0.0
    free: Optional[float] = None
    gpu: bool = False
    unified: bool = False
    online: bool = True
    why: str = ""                       # why it is not counted, when it is not
    speed: float = 0.0                  # its training rate (TFLOPS; 0: not known, the cut by memory alone)
    link: str = ""                      # the link from the stage before it (``cards.LINKS``; "" not known)
    machine: str = ""                   # the machine it is on: a card of the head's own, or another's

    @classmethod
    def of(cls, name: str, memory: Dict[str, object], optimizer: str, param_dtype: str = "bf16",
           online: bool = True, why: str = "") -> "StageRoom":
        """A shard's room from the memory it reports: its headroom by ``shard_headroom``, a
        workspace parameter's training state for ``optimizer`` (the slow copy whole), and the
        Spark's allocator slack for a unified-memory machine."""
        from .. import machines

        spark_like = bool(memory.get("gpu") and memory.get("unified"))
        return cls(name=name, total=float(memory.get("total") or 0.0), headroom=shard_headroom(memory),
                   bytes_per_parameter=grown_bytes_per_parameter(optimizer, param_dtype),
                   slack=machines.FRAGMENTATION if spark_like else 0.0,
                   free=None if memory.get("free") is None else float(memory["free"]),
                   gpu=bool(memory.get("gpu")), unified=bool(memory.get("unified")),
                   online=online, why=why)

    @property
    def capacity(self) -> float:
        """What its stage may take: its device less what its machine keeps; on a card (not a
        pool the machine shares) no more than it had free when it came, less a margin — a
        card that also serves the teacher holds the stage beside it, not instead of it."""
        out = max(self.total - self.headroom, 0.0)
        if self.gpu and not self.unified and self.free is not None:
            out = min(out, max(self.free - FREE_MARGIN, 0.0))
        return out

    def layer_cost(self, parameters: int, activation: float) -> float:
        """Bytes one workspace layer of ``parameters`` with ``activation`` takes on this
        shard, with its slack."""
        return (parameters * self.bytes_per_parameter + activation) * (1.0 + self.slack)

    def kind(self) -> str:
        """What kind of machine it is, in words for the owner."""
        return ("a second Spark (unified memory)" if self.gpu and self.unified else
                "a GPU" if self.gpu else "a CPU")


@dataclass
class CoreBudget:
    """The room the core has across the Spark and its core shards, at one moment.

    The Spark holds everything that is not the workspace's later layers — the rest of the
    brain's training state, the living brain's whole copy (it lives by day on the Spark
    alone: a tick never waits on the network), activations, the stores — and the first
    stage; each shard a stage of whole layers, its weights, gradients, moments and slow
    copy. A shape fits when its layers can be cut so every stage holds its own
    (``counts``, ``bounds``), the Spark keeping at least one; when the living brain's
    weights still fit the Spark's day (the life's plan: the living brain, a fork for the
    daily battery and the checkpoint that fork loads — when they would not, inference
    across machines by day is the next step, not built); and when the training state is
    within the owner's limit. Offline shards are listed and not counted.

    It answers what a one-machine ``Budget`` answers (``allows``, ``room``,
    ``layers_left``, ``lines``...) so the tuner, the owner's plan and the growth
    operations read it the same way, and ``allows_shape`` for where a growth goes."""

    spark: Budget                       # the Spark, measured as if the whole brain were on it
    shards: List[StageRoom]
    layers: int
    hidden: int
    dim: int
    day_room: Optional[float] = None    # what the Spark's day has left for more weights
    day_bytes_per_parameter: float = 0.0
    cap: Optional[float] = None
    #: The head's training rate (TFLOPS; 0: not known): with the stages' own (``StageRoom.speed``),
    #: the cut gives each card layers by its speed, within what its memory holds (``cards.py``).
    head_speed: float = 0.0
    notes: List[str] = field(default_factory=list)
    measured_at: float = field(default_factory=time.time)

    # ---------------------------------------------------------------- shape
    @property
    def online(self) -> List[StageRoom]:
        """The shards that reported tonight; offline ones are listed but not counted."""
        return [s for s in self.shards if s.online]

    def per_layer_at(self, hidden: int) -> int:
        """Parameters of one workspace layer at feed-forward width ``hidden`` (a unit is
        three ``dim``-wide vectors: gate, up and down)."""
        return int(self.spark.per_layer + 3 * self.dim * (int(hidden) - self.hidden))

    @property
    def workspace_parameters(self) -> int:
        """Parameters in the workspace's layers now."""
        return int(self.layers * self.spark.per_layer)

    @property
    def rest(self) -> int:
        """Trainable parameters outside the workspace (all on the Spark)."""
        return max(int(self.spark.trainable) - self.workspace_parameters, 0)

    def parameters_at(self, layers: int, hidden: int) -> int:
        """Trainable parameters of a brain with ``layers`` workspace layers of
        width ``hidden``."""
        return self.rest + int(layers) * self.per_layer_at(hidden)

    def _rest_state(self) -> float:
        """The training state of everything but the workspace: the Spark's whole-brain
        figure less the workspace's layers at their own cost (their slow copy is whole)."""
        workspace = self.workspace_parameters * self.spark.grown_bytes_per_parameter * (1.0 + self.spark.slack)
        return max(self.spark.state - workspace, 0.0)

    def spark_layer_cost(self, hidden: int) -> float:
        """What one workspace layer of width ``hidden`` costs on the Spark,
        activations included."""
        return (self.per_layer_at(hidden) * self.spark.grown_bytes_per_parameter
                + self.spark.layer_activation) * (1.0 + self.spark.slack)

    def counts(self, layers: int, hidden: int, spend: float = 1.0, resident: float = 0.0) -> List[int]:
        """How many layers of width ``hidden`` each stage could hold, the Spark first, at a
        brain of ``layers`` layers (the living copy of every parameter added is the Spark's)."""
        grown = max(self.parameters_at(layers, hidden) - int(self.spark.trainable), 0)
        copy = grown * self.spark.copy_bytes_per_parameter * (1.0 + self.spark.slack)
        # The activations of the layers it has now are in what stays resident already; a
        # layer's own cost counts them again, so they are given back here once.
        # ``spend`` keeps the one-machine plan's margin on the Spark (a share of its room
        # now, for the estimates' error) and that share of each shard's.
        spark = (self.spark.for_state - (1.0 - spend) * self.spark.room - self._rest_state() - copy
                 + self.layers * self.spark.layer_activation * (1.0 + self.spark.slack)
                 - resident * (1.0 + self.spark.slack))
        per_layer = self.per_layer_at(hidden)
        out = [max(int(spark // self.spark_layer_cost(hidden)), 0)]
        for shard in self.online:
            cost = shard.layer_cost(per_layer, self.spark.layer_activation)
            out.append(max(int(shard.capacity * spend // cost), 0) if cost > 0 else 0)
        return out

    def training_state(self, layers: int, hidden: int) -> float:
        """Bytes of training state across the machines at that shape (the Spark's rest,
        every layer at the Spark's cost per layer: an upper bound across them)."""
        return self._rest_state() + int(layers) * self.spark_layer_cost(hidden)

    def fits(self, layers: int, hidden: int, spend: float = 1.0, resident: float = 0.0) -> Tuple[bool, str]:
        """Whether a workspace of ``layers`` layers of width ``hidden`` fits, and why or why
        not. It fits when the Spark keeps at least one layer, the machines together hold them
        all, the living brain's extra weights fit the Spark's day, and the training state is
        within the owner's limit. ``spend`` and ``resident`` are as in ``counts``."""
        counts = self.counts(layers, hidden, spend, resident)
        per_layer = self.per_layer_at(hidden)
        if counts[0] < 1:
            return False, ("this Spark has no room left for a workspace layer beside the rest of the "
                           "brain, its living copy and what stays resident")
        if sum(counts) < layers:
            return False, (f"{layers} workspace layers of {per_layer / 1e6:.0f}M parameters do not fit: "
                           f"the machines here hold {sum(counts)} (this Spark {counts[0]}"
                           + "".join(f", {s.name} {n}" for s, n in zip(self.online, counts[1:])) + ")")
        if self.day_room is not None:
            more = (self.parameters_at(layers, hidden) - int(self.spark.trainable)) * self.day_bytes_per_parameter
            if more > self.day_room * spend:
                return False, (f"by day its living brain's weights would need {more / GB:.1f} GB more on this "
                               f"Spark and its day has {self.day_room * spend / GB:.1f} GB (the living "
                               f"brain, a fork for the daily battery, the checkpoint the fork loads); "
                               f"running it across machines by day is the next step, not built")
        if self.cap is not None and self.training_state(layers, hidden) > self.cap:
            return False, (f"its training state would be {self.training_state(layers, hidden) / GB:.1f} GB, "
                           f"over your limit of {self.cap / GB:.1f} GB")
        return True, (f"{layers} layers x {hidden} units fit: the machines hold {sum(counts)} such layers")

    def bounds(self, layers: Optional[int] = None, hidden: Optional[int] = None) -> List[int]:
        """Where the stages cut ``layers`` (now: the brain's), each machine's share in
        proportion to what it can hold, never more; the Spark keeps one at least; a shard
        that cannot hold one is not used (its stage is left out)."""
        layers = self.layers if layers is None else int(layers)
        hidden = self.hidden if hidden is None else int(hidden)
        counts = self.counts(layers, hidden)
        used = self._used(counts, layers)
        caps = [max(counts[i], 1 if i == 0 else 0) for i in used]
        speeds = [self.head_speed] + [self.online[i - 1].speed for i in used[1:]]
        if any(s > 0 for s in speeds):
            # Balanced by each card's speed, within what its memory holds (``cards.balanced_bounds``):
            # no stage waits on a much slower card holding as many layers.
            from .cards import balanced_bounds

            cut = balanced_bounds(layers, caps, speeds)
            if cut is not None:
                return cut
        total = float(sum(caps)) or 1.0
        alloc = [min(c, int(layers * c / total)) for c in caps]
        alloc = [max(a, 1) for a in alloc]
        while sum(alloc) > layers:
            index = max(range(len(alloc)), key=lambda i: alloc[i])
            alloc[index] -= 1
        order = sorted(range(len(caps)), key=lambda i: -(layers * caps[i] / total - int(layers * caps[i] / total)))
        while sum(alloc) < layers:
            spare = [i for i in order if alloc[i] < caps[i]] or order
            alloc[spare[0]] += 1
            order = order[1:] + order[:1]
        out = [0]
        for a in alloc:
            out.append(out[-1] + a)
        return out

    @staticmethod
    def _used(counts: Sequence[int], layers: int) -> List[int]:
        """The stages a cut uses: the Spark, and each shard that can hold a layer (no more
        of them than there are layers to give, the Spark keeping one)."""
        shards = [i for i, n in enumerate(counts[1:], start=1) if n >= 1]
        return [0] + shards[:max(int(layers) - 1, 0)]

    def stages_used(self, layers: Optional[int] = None, hidden: Optional[int] = None) -> List[StageRoom]:
        """The online shards a cut of ``layers`` uses, in stage order."""
        layers = self.layers if layers is None else int(layers)
        hidden = self.hidden if hidden is None else int(hidden)
        counts = self.counts(layers, hidden)
        return [self.online[i - 1] for i in self._used(counts, layers)[1:]]

    def describe_cut(self, layers: Optional[int] = None, hidden: Optional[int] = None) -> str:
        """The cut in words: which layers each machine holds."""
        bounds = self.bounds(layers, hidden)
        names = ["this Spark"] + [s.name for s in self.stages_used(layers, hidden)]
        return "; ".join(f"layers {a}-{b - 1} on {n}" for n, a, b in zip(names, bounds, bounds[1:]) if b > a)

    # The figures below answer as ``Budget``'s fields do, so a caller reads either the same
    # way.
    # ---------------------------------------------------------------- as a Budget
    @property
    def device(self) -> str:
        """The Spark's device, and how many core shards are counted beside it."""
        online = self.online
        return (f"{self.spark.device} + {len(online)} core shard{'s' if len(online) != 1 else ''}"
                if online else self.spark.device)

    @property
    def optimizer(self) -> str:
        """The Spark's optimizer, whose bytes per parameter every stage is counted at."""
        return self.spark.optimizer

    @property
    def bytes_per_parameter(self) -> float:
        """The training state's average bytes per parameter, as the Spark measured it."""
        return self.spark.bytes_per_parameter

    @property
    def grown_bytes_per_parameter(self) -> float:
        """A workspace parameter's training-state bytes (its slow copy is whole)."""
        return self.spark.grown_bytes_per_parameter

    @property
    def copy_bytes_per_parameter(self) -> float:
        """Bytes per parameter of the life's copy while the night trains one
        (the Spark's)."""
        return self.spark.copy_bytes_per_parameter

    @property
    def trainable(self) -> int:
        """Trainable parameters across the machines."""
        return int(self.spark.trainable)

    @property
    def per_layer(self) -> int:
        """Parameters of one workspace layer now."""
        return int(self.spark.per_layer)

    @property
    def layer_activation(self) -> float:
        """Bytes one more workspace layer adds to a step's activations."""
        return self.spark.layer_activation

    @property
    def unit_parameters(self) -> int:
        """Parameters one more feed-forward unit adds across every workspace layer."""
        return 3 * self.dim * max(self.layers, 1)

    @property
    def unit_activation(self) -> float:
        """Bytes one more feed-forward unit adds to a step's activations."""
        return self.spark.unit_activation

    @property
    def episode_bytes(self) -> float:
        """Bytes one more stored episode takes on the Spark."""
        return self.spark.episode_bytes

    @property
    def slack(self) -> float:
        """The Spark's allocator slack, as a share of the tensors."""
        return self.spark.slack

    @property
    def free(self) -> Optional[float]:
        """What the Spark has free now, or None when the device would not say."""
        return self.spark.free

    @property
    def total(self) -> float:
        """Memory of the Spark and of every online shard together."""
        return self.spark.total + sum(s.total for s in self.online)

    @property
    def for_state(self) -> float:
        """What the training state may reach across the machines here."""
        out = self.spark.for_state + sum(s.capacity for s in self.online)
        return min(out, self.cap) if self.cap is not None else out

    @property
    def state(self) -> float:
        """Bytes of training state across the machines at the current shape (an upper bound:
        see ``training_state``)."""
        return self.training_state(self.layers, self.hidden)

    @property
    def room(self) -> float:
        """Bytes of training state the machines have left at this shape (each stage's
        room at the cut, the living copy's share counted on the Spark)."""
        counts = self.counts(self.layers, self.hidden)
        cut = self.bounds()
        held = [b - a for a, b in zip(cut, cut[1:])]
        spare = (counts[0] - held[0]) * self.spark_layer_cost(self.hidden)
        for i, h in zip(self._used(counts, self.layers)[1:], held[1:]):
            spare += (counts[i] - h) * self.online[i - 1].layer_cost(self.per_layer, self.layer_activation)
        if self.cap is not None:
            spare = min(spare, self.cap - self.state)
        return max(spare, 0.0)

    def parameter_cost(self, parameters: int) -> float:
        """As ``Budget.parameter_cost``, at the Spark's figures."""
        return self.spark.parameter_cost(parameters)

    def cost(self, parameters: int = 0, activation: float = 0.0, resident: float = 0.0) -> float:
        """As ``Budget.cost``, at the Spark's figures (the strictest reading: everything on
        the Spark)."""
        return self.spark.cost(parameters, activation, resident)

    @property
    def layer_cost(self) -> float:
        """What one more workspace layer costs at the Spark's figures."""
        return self.cost(self.per_layer, self.layer_activation)

    @property
    def layers_left(self) -> int:
        """How many more workspace layers fit across the machines (``fits``: the most found by
        doubling, then halving; no count of layers limits it)."""
        if not self.fits(self.layers + 1, self.hidden)[0]:
            return 0
        low, high = 1, 2
        while self.fits(self.layers + high, self.hidden)[0] and high < 1 << 24:
            low, high = high, high * 2
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if self.fits(self.layers + middle, self.hidden)[0] else (low, middle)
        return low

    def units_left(self) -> int:
        """How many more feed-forward units per layer fit across the machines, widening step
        by step as ``ops.widen_step`` would (no widest width limits it: the room does)."""
        from .ops import widen_step

        hidden = self.hidden
        for _ in range(10_000):                 # each step adds a quarter: the room ends it long before
            if not self.fits(self.layers, hidden + widen_step(hidden))[0]:
                break
            hidden += widen_step(hidden)
        return hidden - self.hidden

    def episodes_left(self) -> int:
        """How many more stored episodes the Spark's spare layers' worth of room
        would hold."""
        counts = self.counts(self.layers, self.hidden)
        held = self.bounds()[1]
        spare = (counts[0] - held) * self.spark_layer_cost(self.hidden)
        return int(max(spare, 0.0) // self.episode_bytes) if self.episode_bytes > 0 else 0

    def allows_shape(self, shape: tuple, resident: float = 0.0) -> Tuple[bool, str]:
        """Whether a growth of this shape fits across the machines: ``("deepen",)`` one more
        layer, ``("widen", units)`` that many more units in every layer, anything else the
        same shape with ``resident`` bytes more kept on the Spark."""
        kind = shape[0]
        if kind == "deepen":
            able, why = self.fits(self.layers + 1, self.hidden, resident=resident)
        elif kind == "widen":
            able, why = self.fits(self.layers, self.hidden + int(shape[1]), resident=resident)
        else:
            able, why = self.fits(self.layers, self.hidden, resident=resident)
        if not able:
            return False, why
        return True, f"across {self.device}: {why}"

    def allows(self, parameters: int = 0, activation: float = 0.0, resident: float = 0.0
               ) -> Tuple[bool, str]:
        """Whether growth costing this fits: a layer's parameters are read as a layer, a
        multiple of a unit in every layer as a widening, anything else as parameters that
        would stay on the Spark (the strictest reading)."""
        if parameters and parameters == self.per_layer:
            return self.allows_shape(("deepen",), resident)
        unit = 3 * self.dim * max(self.layers, 1)
        if parameters and parameters % unit == 0:
            return self.allows_shape(("widen", parameters // unit), resident)
        if not parameters:
            return self.allows_shape(("same",), resident)
        able, why = self.allows_shape(("same",), resident + parameters * self.spark.grown_bytes_per_parameter
                                      + activation)
        return able, why

    def holds(self, trainer) -> bool:
        """Whether the brain as it is now (the trainer's shape) fits these machines."""
        from .ops import _swiglu, layer_count, workspace

        try:
            ffn = _swiglu(workspace(trainer.model).layers[-1])
        except Exception:  # noqa: BLE001
            return True
        hidden = ffn.down_proj.in_features if ffn is not None else self.hidden
        return self.fits(layer_count(trainer.model), hidden)[0]

    def now(self, trainer) -> "CoreBudget":
        """This budget at the trainer's shape now (after a growth it measured before)."""
        from dataclasses import replace

        from .ops import _swiglu, layer_count, workspace

        ffn = _swiglu(workspace(trainer.model).layers[-1])
        layers = layer_count(trainer.model)
        hidden = ffn.down_proj.in_features if ffn is not None else self.hidden
        trial = ffn._modules.get("extra") if ffn is not None else None
        hidden += trial.down_proj.in_features if trial is not None else 0
        spark = replace(self.spark, trainable=self.parameters_at(layers, hidden),
                        per_layer=self.per_layer_at(hidden))
        return replace(self, spark=spark, layers=layers, hidden=hidden)

    def tighter(self, other) -> "CoreBudget":
        """The tighter of two measurements (the one with less room)."""
        if other is None:
            return self
        return self if self.room <= other.room else other

    def with_cap(self, cap_gb: Optional[float]) -> "CoreBudget":
        """Lower the owner's limit on the training state to ``cap_gb``; returns itself."""
        if cap_gb:
            cap = float(cap_gb) * GB
            self.cap = cap if self.cap is None else min(self.cap, cap)
        return self

    # ---------------------------------------------------------------- saying
    def describe(self) -> str:
        """The one-line summary: the room across the machines, and about how many more
        workspace layers."""
        left = self.layers_left
        return (f"room to grow: {self.room / GB:.1f} GB across this Spark and {len(self.online)} core "
                f"shard{'s' if len(self.online) != 1 else ''}, about {left} more workspace "
                f"layer{'s' if left != 1 else ''}")

    def lines(self) -> List[str]:
        """The whole budget across the machines, one line per part: the Spark, each shard (or
        why it is not counted), what a layer costs and where each could go, the cut, the
        day's room and the owner's limit."""
        out = [f"this Spark ({self.spark.device}): {self.spark.total / GB:.1f} GB; the training state "
               f"may reach {self.spark.for_state / GB:.1f} GB there, of which the rest of the brain "
               f"takes {self._rest_state() / GB:.1f} GB"]
        for shard in self.shards:
            if shard.online:
                out.append(f"core shard {shard.name} ({shard.kind()}): {shard.total / GB:.1f} GB, "
                           f"keeps {shard.headroom / GB:.1f} GB, holds {shard.capacity / GB:.1f} GB of layers")
            else:
                out.append(f"core shard {shard.name}: not counted ({shard.why or 'offline'})")
        counts = self.counts(self.layers, self.hidden)
        out.append(f"a workspace layer: {self.per_layer / 1e6:.1f}M parameters; layers each could hold: "
                   f"this Spark {counts[0]}" + "".join(f", {s.name} {n}" for s, n in zip(self.online, counts[1:])))
        out.append(f"now: {self.layers} layers x {self.hidden} units, {self.trainable / 1e6:.1f}M "
                   f"trainable; cut: {self.describe_cut()}")
        if self.day_room is not None:
            out.append(f"by day (the living brain, a fork, the checkpoint it loads): "
                       f"{self.day_room / GB:.1f} GB left on this Spark for more weights")
        else:
            out.append("by day: the life's plan for the Spark's day is not this machine's (not counted here)")
        if self.cap is not None:
            out.append(f"your limit on the training state: {self.cap / GB:.1f} GB")
        out.append(self.describe())
        out.extend(f"note: {n}" for n in self.notes)
        return out

    def as_dict(self) -> Dict[str, object]:
        """The figures and the cut, JSON-ready."""
        return {"device": self.device, "for_state": self.for_state, "room": self.room,
                "layers_left": self.layers_left, "state_bytes": self.state, "layers": self.layers,
                "hidden": self.hidden, "bounds": self.bounds(), "spark": self.spark.as_dict(),
                "shards": [asdict(s) for s in self.shards], "day_room": self.day_room,
                "cap": self.cap, "notes": list(self.notes), "measured_at": self.measured_at}


def day_room(cfg, memory: Dict[str, object]) -> Tuple[Optional[float], float]:
    """What the Spark's day has left for more weights, and what a parameter costs it there
    (the living brain, a fork for the battery, the checkpoint the fork loads: three copies of
    its weights): the life's plan's day (``hardware.life_plan``). None off the Spark."""
    from .. import hardware, machines

    weights = _activation_bytes(cfg)
    per = 3.0 * weights * (1.0 + machines.FRAGMENTATION)
    if not on_the_spark(memory):
        return None, per
    try:
        plan = hardware.life_plan(cfg, machine_gb=float(memory["total"]) / 1e9)
        day = float(plan["phases"]["day"]["total"]) * 1e9
    except Exception:  # noqa: BLE001 — no plan: the day is not counted, and it says so
        return None, per
    return max(float(memory["total"]) - day, 0.0), per


def core_budget(spark: Budget, shards: Sequence[StageRoom], layers: int, hidden: int, dim: int,
                cfg=None, memory: Optional[Dict[str, object]] = None,
                cap_gb: Optional[float] = None, notes: Sequence[str] = ()) -> CoreBudget:
    """A ``CoreBudget`` from a measured Spark and its shards' rooms; with ``cfg`` and
    ``memory``, the Spark's day is counted as well (``day_room``)."""
    room, per = day_room(cfg, memory) if cfg is not None and memory is not None else (None, 0.0)
    budget = CoreBudget(spark=spark, shards=list(shards), layers=int(layers), hidden=int(hidden),
                        dim=int(dim), day_room=room, day_bytes_per_parameter=per,
                        notes=list(notes) + list(spark.notes))
    return budget.with_cap(cap_gb)


def measure_core(trainer, *, batch: Optional[int] = None, stores: int = NIGHT_STORES,
                 life_copy: bool = False, cap_gb: Optional[float] = None) -> CoreBudget:
    """``measure`` for a trainer whose workspace is pipelined: this Spark measured now with
    the whole brain's parameters (its living copy is of all of them), and each shard as it
    reports its device now (``CorePipeline.measure``); shards named for tonight that did
    not come are listed, not counted (``trainer.core_missing``)."""
    from .ops import _swiglu, layer_count, workspace

    pipe = trainer.core_pipeline
    cfg = trainer.cfg
    memory = device_memory(trainer.device)
    reports = pipe.measure()
    here = sum(p.numel() for p in getattr(trainer, "_trainable", None) or
               [p for p in trainer.model.parameters() if p.requires_grad])
    trainable = int(here + sum(r["parameters"] for r in reports))
    optimizer = getattr(trainer, "optimizer_name", "") or "AdamW (fp32 state)"
    stack = workspace(trainer.model)
    last = stack.layers[-1]
    ffn = _swiglu(last)
    trial = ffn._modules.get("extra") if ffn is not None else None
    hidden = (ffn.down_proj.in_features if ffn is not None else 0) + (
        trial.down_proj.in_features if trial is not None else 0)
    norm = getattr(last, "ffn_norm", None)
    dim = int(norm.weight.shape[0]) if norm is not None else cfg.model_dim
    shape = {"layers": layer_count(trainer.model), "per_layer": int(sum(p.numel() for p in last.parameters())),
             "hidden": hidden, "dim": dim}
    windows = int(batch or NIGHT_BATCH) * int(cfg.sequence_length)
    spark = _build(cfg, memory, trainable=trainable, optimizer=optimizer, shape=shape, windows=windows,
                   stores=stores, life_copy=life_copy, extra={"a teacher loaded here": _teacher_bytes(trainer)},
                   cap_gb=None, notes=[])
    rooms = [StageRoom.of(r["name"], {"total": r["total"], "free": r["free"], "gpu": r["gpu"],
                                      "unified": r["unified"]}, optimizer, cfg.param_dtype)
             for r in reports]
    rooms += [StageRoom.of(name, {"total": 0.0}, optimizer, cfg.param_dtype, online=False,
                           why="named for tonight, did not come")
              for name in getattr(trainer, "core_missing", ()) or ()]
    cached = getattr(pipe, "day", None)
    if cached is None:
        cached = pipe.day = day_room(cfg, memory)
    budget = CoreBudget(spark=spark, shards=rooms, layers=shape["layers"], hidden=hidden, dim=dim,
                        day_room=cached[0], day_bytes_per_parameter=cached[1],
                        notes=["the workspace's later layers train on core shards; each reports its "
                               "device's memory every night"])
    return budget.with_cap(cap_gb)
