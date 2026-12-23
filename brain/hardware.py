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
import re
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


# ------------------------------------------------------------------ teacher
# A frozen teacher (brain/teacher.py) sits beside the brain for the whole run, and it is
# not small: 5 GB for a 7B model at 4-bit, 60 GB and more for a large one in bf16. These
# helpers answer the questions that can be asked before it is loaded. They live here
# rather than in a script so that preflight and the memory probe give the same answer.

# Rough resident bytes per parameter of an open-weights teacher, by how it is loaded.
# NOT measured here — scripts/vram_probe.py loads the teacher and measures it. bf16 is two
# bytes exactly. NF4 with double quantization is about half a byte, but bitsandbytes
# leaves the input embedding and the output layer in bf16, and over a 150k-token
# vocabulary those are a large share of a small model: about 0.7 bytes/param on average
# for a 7B (arithmetic on Qwen2.5-7B's shapes gives ~5.5 GB), nearer 0.55 for a 70B. int8
# likewise lands a little over one. The figures are the small-model end, so they lean high.
TEACHER_BYTES_PER_PARAM = {"none": 2.0, "8bit": 1.2, "4bit": 0.7}


def teacher_parameters_from_name(name: str) -> Optional[float]:
    """The parameter count a model's name advertises, or None if it does not say.

    ``Qwen/Qwen2.5-7B-Instruct`` -> 7e9, ``Qwen2.5-0.5B`` -> 5e8, ``Qwen3-30B-A3B`` -> 3e10.
    A name is a claim, not a measurement; it is used only to put a rough size on a
    warning before anything is downloaded. For a mixture of experts the advertised
    figure is the total, which is the one that occupies memory, and the ``A3B`` active
    count is skipped because it follows a letter.
    """
    stem = name.rstrip("/").split("/")[-1]
    match = re.search(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)([BbMm])(?![A-Za-z])", stem)
    if match is None:
        return None
    scale = 1e9 if match.group(2) in "Bb" else 1e6
    return float(match.group(1)) * scale


def teacher_budget_note(name: str, quantize: str) -> str:
    """One line on what a teacher will hold resident, labelled as the estimate it is."""
    # Anything but 4bit/8bit loads unquantized (brain/core/backend.py: OpenCore.load).
    quantize = quantize if quantize in TEACHER_BYTES_PER_PARAM else "none"
    per = TEACHER_BYTES_PER_PARAM[quantize]
    label = {"none": "bf16", "8bit": "8-bit", "4bit": "4-bit"}[quantize]
    params = teacher_parameters_from_name(name)
    if params is None:
        return f"~{per:g} bytes/param in {label}; its size is not in its name"
    gib = params * per / 2**30
    return (
        f"~{gib:.1f} GiB" if gib < 10 else f"~{gib:.0f} GiB"
    ) + f" in {label} for {params / 1e9:g}B parameters (estimated from its name)"


def teacher_tokenizer_problem(teacher: str, tokenizer: str) -> Optional[str]:
    """Why distillation would be off with this pairing, or None if it is defined.

    Distillation is a KL divergence between the brain's next-token distribution and the
    teacher's, which is undefined unless both are over the same vocabulary. The trainer
    checks this and, on a mismatch, prints one line and carries on WITHOUT distilling —
    the right bargain mid-fortnight, and a silent waste of a resident 5-60 GB model if
    it is the state the run starts in. The only spelling that guarantees a shared token
    space is the teacher's own tokenizer, so that is what is required.
    """
    from .teachers import model_id

    teacher = model_id(teacher)      # a remote teacher speaks its model's vocabulary
    if not teacher:
        return None
    tokenizer = (tokenizer or "byte").strip()
    if tokenizer == f"hf:{teacher}":
        return None
    if tokenizer.startswith("sub:"):
        # A vocabulary cut from the teacher's (scripts/build_vocabulary.py) shares its
        # token space by a recorded map. It must have been cut from *this* teacher.
        import json
        from pathlib import Path

        path = tokenizer[4:]
        try:
            recorded = json.loads(Path(path).read_text()).get("teacher", "")
        except (OSError, ValueError) as error:
            return f"the vocabulary {path} cannot be read ({error})"
        if recorded == f"hf:{teacher}":
            return None
        return (
            f"the vocabulary {path} was cut from {recorded!r}, not hf:{teacher}; "
            f"rebuild it from the teacher with scripts/build_vocabulary.py"
        )
    return (
        f"tokenizer is {tokenizer!r} but the teacher is {teacher!r}; only hf:{teacher} "
        f"guarantees the shared vocabulary distillation needs, and without one the "
        f"trainer turns distillation off and the resident teacher teaches nothing"
    )


# ------------------------------------------------------- a run's memory, estimated
#: Measured per-window activation memory at width 1152 in bf16 with gradient
#: checkpointing, scaling as width**0.6 (the presets in ``brain/config.py``). Measured
#: on grown senses, so for borrowed ones — no frame encoder over 196 patches a frame —
#: it is an upper bound; ``scripts/vram_probe.py`` measures the real figure.
ACTIVATION_PER_WINDOW = 161e6


def training_memory(cfg, batch: int, eight_bit: bool = True, encoders_here: bool = False,
                    teacher_gb: float = 0.0, feature_depth: int = 4) -> dict:
    """What one training run holds on the coordinator, in GB, by part.

    Parameters are counted on the meta device (no memory). ``encoders_here``: the owner
    let this machine run the frozen encoders (``--encode-on-coordinator``); otherwise
    they are on the feature hosts and cost nothing here but the features in flight.
    """
    import torch

    from .brain import TARGET_MODULES, Brain
    from .memory import NarrativeCortex

    with torch.device("meta"), torch.random.fork_rng(devices=[]):
        brain = Brain(cfg)
        narrative = NarrativeCortex(cfg)
    unique = {id(p): p for p in list(brain.parameters()) + list(narrative.parameters())}
    trainable = sum(p.numel() for p in unique.values() if p.requires_grad)
    mirrored = sum(p.numel() for name in TARGET_MODULES if getattr(brain, name, None) is not None
                   for p in {id(q): q for q in getattr(brain, name).parameters()}.values())
    weights = 2.0 if cfg.param_dtype == "bf16" else 4.0
    state = trainable * (2 * weights + (2.0 if eight_bit else 8.0)) + mirrored * 2.0
    windows = batch * cfg.sequence_length
    # The per-window figure was measured on a brain with every sense; one made without
    # some (``cfg.modalities``) holds activations in proportion to the forward compute
    # it still does, measured (``brain.modalities.compute_share``; 1.0 for all three).
    from .modalities import compute_share

    share = compute_share(cfg)
    activations = ACTIVATION_PER_WINDOW * (cfg.model_dim / 1152) ** 0.6 * windows * share
    episodic = cfg.episodic_capacity * (cfg.model_dim + cfg.identity_dim) * 2.0
    out = {"trainable": trainable, "state_gb": state / 1e9,
           "activations_gb": activations / 1e9, "episodic_gb": episodic / 1e9,
           "compute_share": share}
    if getattr(cfg, "senses", "grown") == "pretrained":
        from .regions.frozen import feature_bytes, spec_parameters, specs_for

        specs = specs_for(cfg)
        per_window = sum(feature_bytes(spec, cfg) for spec in specs.values())
        out["features_gb"] = per_window * windows * (feature_depth + 1) / 1e9
        out["frozen_parameters"] = sum(spec_parameters(s) or 0 for s in specs.values())
        out["encoders"] = sorted(specs)        # the hosts needed: one per sense it has
        out["encoders_gb"] = (out["frozen_parameters"] * 2.0 / 1e9) if encoders_here else 0.0
    out["teacher_gb"] = float(teacher_gb)
    out["total_gb"] = sum(v for k, v in out.items() if k.endswith("_gb"))
    return out

