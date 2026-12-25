"""How much room the core has to grow, measured on the device it trains on.

The night may grow the brain (``brain/agency/tuning.py``'s growth plans) and the owner
may ask it to (``./hbp grow``). Either way the one question is whether the machine holds
the result, and before this module nobody asked it: every tuner was built without a
budget, so growth was bounded only by a count of layers, and on the Spark a brain could
have grown itself past its memory and failed in the middle of a night.

**The budget is what the training state may reach**::

    total memory of the core's device                         (measured)
  - headroom                                                  (the machine's reserve)
  - neighbours: the Spark's other containers on the same pool (their share)
  - what stays resident here beside the training state:
        activations at the training batch, the episodic stores at full capacity,
        a local teacher, the life's own copy of the weights while the night trains one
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
The resident parts are estimates where nothing can measure them in advance (activations
are ``brain.hardware``'s measured per-window figure scaled to the width; the Spark's
other containers are the shares below); every one is listed in ``describe``.

The donor's layers (``brain/regions/donor.py``) are not resident apart from the brain:
they *are* its reading, speech and workspace, counted with the training state.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

GB = 1e9

#: Never take the last of what the device reports free: the allocator's own slack, a
#: checkpoint being written, a page rendering.
FREE_MARGIN = 2e9

#: The Spark's other containers (``deploy/compose.yaml``) share its one memory pool with
#: the life, so their memory is the brain's to leave alone. Estimates, not measurements —
#: nothing here can see the other containers from inside the life's — except the gate,
#: which is its memory limit (``HBP_GATE_MEMORY``, 16 GB), counted whole because it runs
#: at night, while the brain grows. ``HBP_NEIGHBOURS_GB`` replaces the sum.
NEIGHBOURS_GB = {
    "page": 1.0,
    "record writer": 1.0,
    "device coordinator": 0.5,
    "record jobs": 0.5,
    "door": 0.2,
    "web (gateway, search, names) where it still runs here": 2.0,
    "self-change gate (its memory limit)": 16.0,
}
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


def headroom(memory: Dict[str, object]) -> float:
    """What is left alone on the device: ``brain.hardware.Machine.reserve_gb`` for a GPU
    (a fifth of a unified pool, at least 16 GB; a gigabyte of a card), and a tenth of a
    CPU's memory (at least 2 GB) for the operating system."""
    from ..hardware import Machine

    total = float(memory["total"])
    if memory.get("gpu"):
        return Machine(total_gb=total / 2**30, unified=bool(memory.get("unified"))).reserve_gb * 2**30
    return max(0.10 * total, 2 * GB)


def neighbours(environ=None, sign: Optional[Path] = None) -> Dict[str, float]:
    """The Spark's other containers' share of its pool, when this runs among them."""
    environ = os.environ if environ is None else environ
    sign = CONTAINER_SIGN if sign is None else sign
    given = environ.get("HBP_NEIGHBOURS_GB")
    if given:
        try:
            return {"other containers (HBP_NEIGHBOURS_GB)": max(float(given), 0.0) * GB}
        except ValueError:
            pass
    if not sign.exists():
        return {}
    return {name: share * GB for name, share in NEIGHBOURS_GB.items()}


# ------------------------------------------------------------------ the brain
def workspace_of(model):
    workspace = getattr(getattr(model, "prefrontal_cortex", None), "workspace", None)
    return workspace if workspace is not None and hasattr(workspace, "layers") else None


def ffn_hidden(layer) -> Optional[int]:
    ffn = getattr(layer, "ffn", None)
    down = getattr(ffn, "down_proj", None)
    return int(down.weight.shape[1]) if down is not None else None


def workspace_shape(model) -> Dict[str, int]:
    """Layers, parameters per layer, feed-forward width and model width of the workspace."""
    workspace = workspace_of(model)
    if workspace is None or not len(workspace.layers):
        return {"layers": 0, "per_layer": 0, "hidden": 0, "dim": 0}
    last = workspace.layers[-1]
    per_layer = sum(p.numel() for p in last.parameters())
    hidden = ffn_hidden(last) or 0
    norm = getattr(last, "ffn_norm", None)
    dim = int(norm.weight.shape[0]) if norm is not None else 0
    return {"layers": len(workspace.layers), "per_layer": int(per_layer), "hidden": hidden, "dim": dim}


def _activation_bytes(cfg) -> float:
    return 2.0 if getattr(cfg, "param_dtype", "bf16") == "bf16" else 4.0


def activations(cfg, windows: int) -> float:
    """The whole brain's activations at ``windows`` per step (``brain.hardware``'s
    measured per-window figure at width 1152, scaled as width**0.6 and by the compute
    share of the senses it has)."""
    from ..hardware import ACTIVATION_PER_WINDOW

    try:
        from ..modalities import compute_share

        share = float(compute_share(cfg))
    except Exception:  # noqa: BLE001 — the share is a refinement; all senses is the upper bound
        share = 1.0
    return ACTIVATION_PER_WINDOW * (cfg.model_dim / 1152) ** 0.6 * windows * share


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


def episodic_bytes(cfg, stores: int = NIGHT_STORES, capacity: Optional[int] = None) -> float:
    """``stores`` episodic stores at full capacity (fp16 vectors and identities)."""
    capacity = int(cfg.episodic_capacity if capacity is None else capacity)
    return float(stores) * capacity * (cfg.model_dim + getattr(cfg, "identity_dim", 128)) * 2.0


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
    free: Optional[float] = None
    cap: Optional[float] = None         # the owner's limit on the training state
    measured_at: float = field(default_factory=time.time)
    notes: List[str] = field(default_factory=list)

    # ---------------------------------------------------------------- figures
    @property
    def state(self) -> float:
        return self.trainable * self.bytes_per_parameter

    @property
    def for_state(self) -> float:
        """What the training state may reach."""
        limit = self.total - self.headroom - sum(self.neighbours.values()) - sum(self.resident.values())
        if self.cap is not None:
            limit = min(limit, self.cap)
        return max(limit, 0.0)

    @property
    def room(self) -> float:
        return max(self.for_state - self.state, 0.0)

    def parameter_cost(self, parameters: int) -> float:
        return parameters * (self.grown_bytes_per_parameter + self.copy_bytes_per_parameter)

    def cost(self, parameters: int = 0, activation: float = 0.0, resident: float = 0.0) -> float:
        return self.parameter_cost(parameters) + activation + resident

    @property
    def layer_cost(self) -> float:
        return self.cost(self.per_layer, self.layer_activation)

    @property
    def layers_left(self) -> int:
        return int(self.room // self.layer_cost) if self.layer_cost > 0 else 0

    def units_left(self) -> int:
        cost = self.cost(self.unit_parameters, self.unit_activation)
        return int(self.room // cost) if cost > 0 else 0

    def episodes_left(self) -> int:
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
        if cap_gb:
            cap = float(cap_gb) * GB
            self.cap = cap if self.cap is None else min(self.cap, cap)
        return self

    # ---------------------------------------------------------------- saying
    def describe(self) -> str:
        return (f"room to grow: {self.room / GB:.1f} GB, about {self.layers_left} more "
                f"workspace layer{'s' if self.layers_left != 1 else ''}")

    def lines(self) -> List[str]:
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
                   f"{self.bytes_per_parameter:.1f} B ({self.optimizer}) = {self.state / GB:.2f} GB")
        out.append(f"{self.describe()} (a layer costs {self.layer_cost / GB:.3f} GB)")
        out.extend(f"note: {n}" for n in self.notes)
        return out

    def as_dict(self) -> Dict[str, object]:
        out = asdict(self)
        out.update(for_state=self.for_state, room=self.room, layers_left=self.layers_left,
                   state_bytes=self.state)
        return out


# ------------------------------------------------------------------ measuring
def _teacher_bytes(trainer) -> float:
    import torch.nn as nn

    core = getattr(getattr(trainer, "teacher", None), "core", None)
    if not isinstance(core, nn.Module):
        return 0.0
    return float(sum(p.numel() * p.element_size() for p in core.parameters())
                 + sum(b.numel() * b.element_size() for b in core.buffers()))


def _build(cfg, memory: Dict[str, object], *, trainable: int, optimizer: str, shape: Dict[str, int],
           windows: int, stores: int, life_copy: bool, extra: Dict[str, float],
           cap_gb: Optional[float], notes: List[str]) -> Budget:
    weights = _activation_bytes(cfg)
    resident = {f"activations at {windows} windows a step": activations(cfg, windows)}
    if stores:
        resident[f"{stores} episodic store{'s' if stores != 1 else ''} at "
                 f"{cfg.episodic_capacity:,} episodes"] = episodic_bytes(cfg, stores)
    if life_copy:
        resident["the life's own copy of the weights, while the night trains one"] = trainable * weights
    resident.update({k: v for k, v in extra.items() if v})
    hidden = shape["hidden"] or int(getattr(cfg, "workspace_ffn_hidden", 0) or 0)
    dim = shape["dim"] or cfg.model_dim
    budget = Budget(
        device=str(memory["name"]), total=float(memory["total"]), headroom=headroom(memory),
        neighbours=neighbours(), resident=resident, optimizer=optimizer,
        bytes_per_parameter=bytes_per_parameter(optimizer, cfg.param_dtype),
        grown_bytes_per_parameter=grown_bytes_per_parameter(optimizer, cfg.param_dtype),
        copy_bytes_per_parameter=weights if life_copy else 0.0,
        trainable=int(trainable), per_layer=int(shape["per_layer"]),
        layer_activation=layer_activation(cfg, windows, hidden, dim),
        unit_parameters=3 * dim * max(shape["layers"], 1),
        unit_activation=unit_activation(cfg, windows, shape["layers"]),
        episode_bytes=float(stores or 1) * (cfg.model_dim + getattr(cfg, "identity_dim", 128)) * 2.0,
        free=None if memory.get("free") is None else float(memory["free"]),
        notes=notes)
    return budget.with_cap(cap_gb)


def measure(trainer, *, batch: Optional[int] = None, stores: int = NIGHT_STORES, life_copy: bool = False,
            cap_gb: Optional[float] = None) -> Budget:
    """The budget of ``trainer``'s core on its device, now.

    ``batch``: rows a training step takes (the night's 4 by default; a life's day may
    take more); ``stores``: episodic stores resident at once; ``life_copy``: the life's
    own weights stay resident while this trainer trains a copy (``live_in_world.py``);
    ``cap_gb``: the owner's limit on the training state, which can only lower it."""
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
    return _build(cfg, memory, trainable=trainable, optimizer=optimizer,
                  shape=workspace_shape(trainer.model), windows=windows, stores=stores,
                  life_copy=life_copy, extra=extra, cap_gb=cap_gb, notes=notes)


def measure_config(cfg, device="auto", *, batch: Optional[int] = None, stores: int = NIGHT_STORES,
                   life_copy: bool = False, cap_gb: Optional[float] = None,
                   optimizer: Optional[str] = None, teacher_gb: float = 0.0) -> Budget:
    """The budget of a brain made from ``cfg`` (a checkpoint's config sidecar) on this
    machine, without loading it: parameters counted on the meta device. What ``./hbp
    check`` and ``./hbp grow --plan`` read."""
    import torch

    from ..brain import Brain
    from ..memory import NarrativeCortex

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.device("meta"), torch.random.fork_rng(devices=[]):
        brain = Brain(cfg)
        narrative = NarrativeCortex(cfg)
    unique = {id(p): p for p in list(brain.parameters()) + list(narrative.parameters())}
    trainable = sum(p.numel() for p in unique.values() if p.requires_grad)
    shape = workspace_shape(brain)
    memory = device_memory(device)
    optimizer = optimizer or predicted_optimizer(cfg)
    windows = int(batch or NIGHT_BATCH) * int(cfg.sequence_length)
    return _build(cfg, memory, trainable=trainable, optimizer=optimizer, shape=shape,
                  windows=windows, stores=stores, life_copy=life_copy,
                  extra={"a teacher loaded here": float(teacher_gb) * GB}, cap_gb=cap_gb,
                  notes=[])


def report_line(budget: Optional[Budget]) -> str:
    """One line for a night's report or ``./hbp check``."""
    if budget is None:
        return "room to grow: not measured (growth waits for a measured budget)"
    return budget.describe() + f" on {budget.device}"


def gib(value: float) -> str:
    return f"{value / GB:.1f} GB" if math.isfinite(value) else "?"
