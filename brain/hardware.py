"""What this machine actually is, measured rather than assumed.

The presets in ``config.py`` are arithmetic, and arithmetic needs a machine to be
about. This module asks CUDA what it is running on, and in particular answers the two
questions that change how the brain should be configured:

**Is the memory unified?** A discrete card has its own VRAM and the data loader stages
batches through pinned host memory for DMA. A Grace Blackwell desktop — DGX Spark and
its relatives — has one coherent LPDDR5X pool shared by the CPU and GPU, so there is
no transfer to overlap and ``pin_memory`` buys a redundant copy. It also means the
training process is competing with the operating system, the page cache and twenty
cores of video decoding for the same bytes, so "90% of total memory" is a far more
dangerous target than it is on a card.

**What is the bandwidth?** This is the number that decides how a big-memory machine
should be used, and it is the one people skip. Bandwidth is computed here from the bus
width and memory clock the driver reports, rather than hardcoded from a spec sheet,
because a spec sheet is for one product and this runs wherever it is put.

Why bandwidth rather than capacity. Every optimizer step streams the entire training
state — read, then write. At 273 GB/s, which is roughly what a GB10 reports, a 2.7B
brain with 8-bit moments costs about 0.15 s in optimizer traffic alone before any
arithmetic happens. A discrete card with a quarter of the memory and four times the
bandwidth does that part four times faster. So a big-memory machine is not simply a
bigger card: it is a machine that should hold a *larger* model and take *fewer, larger*
steps, and whose worst configuration is one that streams weights repeatedly.

That last point is why gradient checkpointing stays on here even though there is memory
to spare. Recompute costs about 30% more arithmetic, which is the cheaper resource; the
memory it frees buys a brain roughly twice as large at twice the experience per step.
Turning it off to "use the memory" is the trade run backwards.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class Machine:
    """What we are running on."""

    name: str = "cpu"
    total_gb: float = 0.0
    unified: bool = False
    bandwidth_gb_s: Optional[float] = None
    capability: str = ""
    architecture: str = platform.machine()
    cores: int = 0

    @property
    def is_gpu(self) -> bool:
        return self.total_gb > 0.0

    @property
    def reserve_gb(self) -> float:
        """How much to leave alone.

        On a discrete card this is the CUDA context and allocator slack — about a
        gigabyte. On unified memory the same pool holds the operating system, the page
        cache and every data-loader worker's decoded video, so the reserve is a real
        fraction of the machine rather than a rounding error. Twenty-odd gigabytes
        looks wasteful and is the difference between a run that survives a fortnight
        and one that is killed by the OOM reaper on day nine.
        """
        if not self.is_gpu:
            return 0.0
        return max(self.total_gb * 0.20, 16.0) if self.unified else 1.0

    @property
    def budget_gb(self) -> float:
        """What the training process may use."""
        return max(self.total_gb - self.reserve_gb, 0.0)

    def describe(self) -> str:
        if not self.is_gpu:
            return f"CPU only ({self.architecture}, {self.cores} cores)"
        parts = [f"{self.name}", f"{self.total_gb:.0f} GB"]
        if self.unified:
            parts.append("unified")
        if self.bandwidth_gb_s:
            parts.append(f"{self.bandwidth_gb_s:.0f} GB/s")
        if self.capability:
            parts.append(f"sm_{self.capability}")
        parts.append(self.architecture)
        return " · ".join(parts)


def probe(index: int = 0) -> Machine:
    """Ask the driver what this is."""
    cores = _core_count()
    if not torch.cuda.is_available():
        return Machine(cores=cores)

    try:
        properties = torch.cuda.get_device_properties(index)
    except Exception:
        return Machine(cores=cores)

    bandwidth = None
    clock = getattr(properties, "memory_clock_rate", 0) or 0      # kHz
    width = getattr(properties, "memory_bus_width", 0) or 0       # bits
    if clock and width:
        # DDR transfers on both edges, hence the factor of two. kHz * bits -> GB/s.
        bandwidth = (clock * 1_000 * 2 * width / 8) / 1e9

    return Machine(
        name=properties.name,
        total_gb=properties.total_memory / 2**30,
        # Integrated means the GPU has no memory of its own. On Grace Blackwell that
        # is the whole architecture rather than a weak laptop part, so it is read as
        # "coherent shared pool", not as "slow".
        unified=bool(getattr(properties, "is_integrated", False)),
        bandwidth_gb_s=bandwidth,
        capability=f"{properties.major}{properties.minor}",
        cores=cores,
    )


def _core_count() -> int:
    try:
        import os

        return len(os.sched_getaffinity(0))
    except Exception:
        import os

        return os.cpu_count() or 0


# What fraction of the brain the EMA target encoder mirrors. It copies only the
# modules on the path to a workspace state (``brain.brain.TARGET_MODULES``), measured
# at 71% of the parameters, not all of them.
EMA_FRACTION = 0.71


def optimizer_state_bytes(
    use_8bit: bool, param_dtype: str = "bf16", ema_fraction: float = EMA_FRACTION
) -> float:
    """Training-state cost per parameter, in bytes.

    Worth being exact about, because the fallback is silent. ``build_optimizer`` tries
    bitsandbytes, then torchao, then plain AdamW — and plain AdamW keeps fp32 moments,
    which is four more bytes per parameter than the 8-bit path the presets were sized
    against. On aarch64, where a bitsandbytes wheel may simply not exist, a preset that
    fits in theory can overflow in practice by half again its state.
    """
    weights = 2.0 if param_dtype == "bf16" else 4.0
    gradients = weights
    moments = 2.0 if use_8bit else 8.0        # two moments: 1 byte each, or fp32 each
    ema_target = 2.0 * ema_fraction           # bf16, over the mirrored modules only
    return weights + gradients + moments + ema_target


def eight_bit_available() -> tuple:
    """Whether an 8-bit optimizer backend will actually load. ``(ok, which)``."""
    try:
        import bitsandbytes  # noqa: F401

        return True, "bitsandbytes"
    except Exception:
        pass
    try:
        from torchao.optim import AdamW8bit  # noqa: F401

        return True, "torchao"
    except Exception:
        pass
    return False, ""


def suggest_preset(machine: Optional[Machine] = None) -> Optional[str]:
    """The preset that fits this machine, by its usable budget rather than its label."""
    machine = machine or probe()
    if not machine.is_gpu:
        return "cpu"
    budget = machine.budget_gb
    for name, needed in (
        ("spark", 90.0), ("32gb", 28.0), ("24gb", 21.0),
        ("16gb", 14.0), ("12gb", 11.0), ("8gb", 7.0), ("6gb", 5.0),
    ):
        if budget >= needed:
            return name
    return None


def loader_settings(machine: Optional[Machine] = None) -> dict:
    """DataLoader arguments appropriate to this machine.

    ``pin_memory`` stages batches in page-locked host memory so the copy to the device
    can overlap compute. With a unified pool there is no copy to overlap, so pinning
    is a wasted memcpy into the very pool the model is competing for.
    """
    machine = machine or probe()
    return {
        "pin_memory": machine.is_gpu and not machine.unified,
        "persistent_workers": True,
    }
