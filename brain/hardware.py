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
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List, Optional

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
        """Whether there is an accelerator to train on (it has memory of its own to report)."""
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
        """The machine in one line: its name, memory, bandwidth, CUDA capability and CPU architecture."""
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


#: Bytes per parameter of the two Adam moments on the 8-bit path, MEASURED here: torchao's
#: ``AdamW8bit`` on bf16 weights held 2.03 (two uint8 moments and an fp32 scale per
#: 256-value block of each); bitsandbytes' blockwise 8-bit Adam has the same layout.
EIGHT_BIT_MOMENTS = 2.0 + 2 * 4.0 / 256


def optimizer_state_bytes(
    use_8bit: bool, param_dtype: str = "bf16", ema_fraction: float = EMA_FRACTION
) -> float:
    """Training-state cost per parameter, in bytes: weights, gradients, the two Adam
    moments, and the EMA target over the share of the brain it mirrors.

    Worth being exact about, because the fallback is silent. ``build_optimizer`` tries
    bitsandbytes, then torchao, then plain AdamW. Plain AdamW keeps its moments in the
    *parameter's* dtype (measured: ``exp_avg`` and ``exp_avg_sq`` of a bf16 weight are
    bf16), so on the presets' bf16 weights the fallback costs 4 bytes of moments, not
    the 8 of fp32 an earlier revision assumed: 9.4 bytes a parameter against 7.5, about a
    quarter more. On fp32 weights (the ``cpu`` preset) the moments are fp32.
    """
    weights = 2.0 if param_dtype == "bf16" else 4.0
    gradients = weights
    moments = EIGHT_BIT_MOMENTS if use_8bit else 2.0 * weights
    ema_target = weights * ema_fraction       # in the weights' dtype, mirrored modules only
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
    with sized(cfg) as (cfg, _):
        counts = meta_counts(cfg)
        trainable, mirrored = counts["trainable"], counts["mirrored"]
        weights = 2.0 if cfg.param_dtype == "bf16" else 4.0
        moments = EIGHT_BIT_MOMENTS if eight_bit else 2.0 * weights
        state = trainable * (2 * weights + moments) + mirrored * weights
        windows = batch * cfg.sequence_length
        # Measured per window (``activation_bytes``); a brain made without some senses
        # (``cfg.modalities``) holds activations in proportion to the forward compute it
        # still does (``brain.modalities.compute_share``; 1.0 for all three).
        share = _compute_share(cfg)
        activations = activation_bytes(cfg, windows)
    episodic = cfg.episodic_capacity * (cfg.model_dim + cfg.identity_dim) * 2.0
    out = {"trainable": trainable, "mirrored": mirrored, "state_gb": state / 1e9,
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


# ------------------------------------------------------------------ sizing without files
#: The donors' shapes, for sizing a brain whose donor is not on this machine. The run
#: itself reads the donor's real ``config.json`` (``brain/regions/donor.py``) and the
#: width follows it; these are only for counting before anything is fetched. Each was
#: checked field by field against the model's published ``config.json`` on Hugging Face
#: (Qwen/Qwen3.5-0.8B-Base, -2B-Base, -4B-Base and -9B, December 2026): width, feed-forward,
#: layers, attention and key/value heads, linear-attention heads, tied embeddings. The 2B's
#: reproduces the project's count for ``spark-donor`` (4.08B with the body a life gives it,
#: 3.99B without, before the self had a cortex of its own; 5.07B with it).
#: ``brain.hardware.sized`` prefers a cached config to this table whenever there is one.
DONOR_SHAPES = {
    # The family's smallest (``small-donor``; also the small cards' teacher in
    # brain/teachers.py).
    "0.8B": {"hidden": 1024, "intermediate": 3584, "layers": 24, "heads": 8, "kv_heads": 2,
             "linear_k_heads": 16, "linear_v_heads": 16, "tie": True},
    "2B": {"hidden": 2048, "intermediate": 6144, "layers": 24, "heads": 8, "kv_heads": 2,
           "linear_k_heads": 16, "linear_v_heads": 16, "tie": True},
    "4B": {"hidden": 2560, "intermediate": 9216, "layers": 32, "heads": 16, "kv_heads": 4,
           "linear_k_heads": 16, "linear_v_heads": 32, "tie": True},
    "9B": {"hidden": 4096, "intermediate": 12288, "layers": 32, "heads": 16, "kv_heads": 4,
           "linear_k_heads": 16, "linear_v_heads": 32, "tie": False},
}
#: The vocabulary of the Qwen3.5 family (teachers and donors alike).
FAMILY_VOCAB = 248_320


def donor_architecture(name: str) -> Optional[dict]:
    """``brain.regions.donor.architecture``'s record for a donor named like a Qwen3.5 size
    (``...-2B-Base``, ``...-4B``), from ``DONOR_SHAPES``; None for any other name."""
    match = re.search(r"Qwen3[._]5-(\d+(?:\.\d+)?B)", name or "")
    shape = DONOR_SHAPES.get(match.group(1)) if match else None
    if shape is None:
        return None
    layers = int(shape["layers"])
    return {"shape": {"hidden": shape["hidden"], "intermediate": shape["intermediate"],
                      "heads": shape["heads"], "kv_heads": shape["kv_heads"], "head_dim": 256,
                      "rotary_dim": 64, "rope_theta": 10_000_000.0, "eps": 1e-6,
                      "attention_bias": False, "linear_k_heads": shape["linear_k_heads"],
                      "linear_v_heads": shape["linear_v_heads"], "linear_k_dim": 128,
                      "linear_v_dim": 128, "conv_kernel": 4},
            "layer_types": ["linear_attention" if (i + 1) % 4 else "full_attention"
                            for i in range(layers)],
            "vocab_size": FAMILY_VOCAB, "tie": bool(shape["tie"]), "model_type": "qwen3_5_text"}


class _SizeOnly:
    """A tokenizer that knows only its size: what building a brain on the meta device
    reads of one (``vocab_size``, ``pad_id``). Never encodes anything."""

    def __init__(self, vocab_size: int, pad_id: int = 0, max_tokens: int = 256):
        self.vocab_size = self.VOCAB_SIZE = int(vocab_size)
        self.pad_id = self.PAD = int(pad_id)
        self.max_tokens = max_tokens

    def encode(self, *args, **kwargs):          # pragma: no cover - never called in sizing
        """Never called: sizing a brain reads only the tokenizer's size."""
        raise RuntimeError("a size-only tokenizer encodes nothing")

    def decode(self, *args, **kwargs) -> str:   # what a measured step may write down
        """The empty string, for a measured step that writes something down."""
        return ""


def _vocabulary_size(spec: str) -> Optional[int]:
    """The size of a tokenizer this machine cannot build, from what it can read: a cut
    (``sub:``) records how many tokens it kept; a teacher of the Qwen3.5 family has
    248,320. None when neither says."""
    kind, _, rest = (spec or "").partition(":")
    if kind == "sub":
        import json
        from pathlib import Path

        try:
            data = json.loads(Path(rest).read_text())
        except (OSError, ValueError):
            return None
        kept = data.get("kept") or data.get("ids") or []
        return len(kept) + int(data.get("added", 0) or 0) if kept else None
    if kind == "hf" and re.search(r"Qwen3[._]5|Qwen3[._][68]|Qwen4", rest):
        return FAMILY_VOCAB
    return None


@contextmanager
def sized(cfg):
    """``cfg`` made countable on a machine that has neither its donor nor its tokenizer:
    a copy whose donor shape is recorded (from the cached ``config.json``, else
    ``DONOR_SHAPES``) and whose tokenizer, if it cannot be built here, is stood in for by
    one of its size. Yields ``(cfg, notes)``; nothing is downloaded."""
    import dataclasses as _dc

    from .data import tokenizer as tokenizers

    notes: List[str] = []
    cfg = _dc.replace(cfg)
    added = None
    key = ((cfg.tokenizer or "byte").strip(), cfg.text_tokens)
    try:
        tokenizers.build_tokenizer(*key)
    except Exception:          # noqa: BLE001 - not cached, not readable: count by size
        size = _vocabulary_size(key[0])
        if size is None:
            raise
        tokenizers._CACHE[key] = added = _SizeOnly(size, max_tokens=cfg.text_tokens)
        notes.append(f"vocabulary {key[0]} counted at {size:,} tokens (its files are not here)")
    try:
        language = (getattr(cfg, "language_init", "") or "").strip()
        if language.startswith("donor:") and not (cfg.donor_shape or "").strip():
            from .regions import donor

            name = language[len("donor:"):]
            try:
                arch = donor.architecture(donor.read_config(name))
            except Exception:  # noqa: BLE001 - not fetched here: its recalled shape
                arch = donor_architecture(name)
                if arch is None:
                    raise
                notes.append(f"donor {name}: its published shape (DONOR_SHAPES; the run reads "
                             f"its config.json)")
            hidden = int(arch["shape"]["hidden"])
            heads = max(int(cfg.transformer_heads), 1)
            while hidden % heads:
                heads -= 1
            cfg = _dc.replace(cfg, model_dim=hidden, transformer_heads=heads, donor_shape="")
            cfg.donor_shape = donor.record(cfg, arch)
        yield cfg, notes
    finally:
        if added is not None and tokenizers._CACHE.get(key) is added:
            del tokenizers._CACHE[key]


def meta_counts(cfg) -> dict:
    """Parameters of the brain ``cfg`` builds (and its narrative cortex), counted on the
    meta device: trainable, the share the EMA target mirrors, and per region."""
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
    regions = {name: sum(p.numel() for p in {id(q): q for q in module.parameters()}.values())
               for name, module in brain.named_children()}
    regions["narrative"] = sum(p.numel() for p in narrative.parameters())
    from .day_learning import parameters

    return {"trainable": trainable, "mirrored": mirrored, "regions": regions, "day": parameters(brain)}


# ------------------------------------------------------- activations, measured
#: Activation memory of one training step with gradient checkpointing, MEASURED on this
#: repository's CPU by ``scripts/vram_probe.py --activations``: the preset's brain with
#: every depth, token count, head count and head size real and only its residual,
#: feed-forward and memory widths scaled down; the peak of tensor bytes alive during a
#: media step after a warm-up step, less the step's own gradients and the optimizer's
#: update; fitted as linear in each,
#:
#:     bytes = a0 + a1*D + V*(c0 + c1*D) + w*(b0 + b1*D + e0*V)
#:
#: (D the core's width, w the windows of the step, V the vocabulary). The per-window part
#: and the fixed part come from widths 32 and 64 at two and four windows with an 8,192-token
#: vocabulary, the vocabulary's term (its logits and its rows' gradients: ~6 bytes a token
#: per unit of width) from widths 128 and 256 with the full 248,320 tokens. Held out, the
#: point at width 128, four windows and the full vocabulary was predicted to 0.01% (516.73
#: MB against 516.66 measured). Keyed by the depth of the donor's stack the brain inherits
#: (24: Qwen3.5-2B's; 32: 4B's, whose vocabulary term is the 2B's: the same lexicon and
#: head). The media step is the life's heaviest (the night relives the day as media
#: windows, 4 rows of ``sequence_length``); measured with sight, hearing and text, an upper
#: bound for a life made without sight. Extrapolated 10-40x in width: on a GPU, attention
#: through flash kernels holds less than the CPU's, so these lean high, and
#: ``scripts/vram_probe.py`` on the Spark (at full width, on the GPU) is the authority.
ACTIVATION_FITS: Dict[int, Dict[str, float]] = {
    24: {"a0": 74.81e6, "a1": 1.35469e6, "b0": 7.5e6, "b1": 64062.5, "c0": 71.59,
         "c1": 5.9128, "e0": 0.0},
    32: {"a0": 147.54e6, "a1": 2.49765e6, "b0": 9.2195e6, "b1": 69468.5, "c0": 71.59,
         "c1": 5.9128, "e0": 0.0},
}


#: What a window holds beyond the 8x8 scene grid when borrowed vision's grid is 16x16 (a
#: brain that grew it: ``brain/growth/ops.py``, ``sharpen``): MEASURED like the fits above
#: (``scripts/vram_probe.py --activations --point 8192,D,w`` with ``--set vision_grid=16
#: --set vision_grid_from=8`` against the same points at 8: spark-donor's structure, W 768,
#: at widths 32 and 64 and two and four windows; spark-max's, W 1024, at 32 and 64), per
#: window, linear in the core's width D and the encoder's feature width W: ``g0 + g1*D +
#: g2*W`` bytes. Fitted to the forward pass's peak, where all of vision's activations are
#: alive at once (the step's own peak moved elsewhere at these widths and grew less: this
#: is the upper bound). The slot decoder rebuilds every patch of two frames for every slot,
#: so four times the patches is most of it (2D wide, three times, per row); the slots'
#: grouping over eight frames is the rest. At spark-max's width ~208 MB a window, at
#: spark-donor's ~166. Held out, spark-max's structure at width 32 and four windows was
#: predicted to 1.7% (99.7 MB against 98.1 measured).
GRID_16_FIT = {"g0": 2.80e6, "g1": 72.4e3, "g2": 20.5e3}


def scene_grid(cfg) -> int:
    """Scene tokens a side borrowed vision hands the slots (0 without borrowed sight)."""
    if getattr(cfg, "senses", "grown") != "pretrained" or "vision" not in (getattr(cfg, "modalities", None) or ()):
        return 0
    from .regions.frozen import VISION, grid_side, specs_for

    spec = specs_for(cfg).get(VISION)
    return grid_side(spec) if spec else 0


def grid_activation_bytes(cfg, windows: int) -> float:
    """Activation bytes a step over ``windows`` windows holds beyond the 8x8 scene grid's
    (which the fits were measured at): a 16x16 grid's (``GRID_16_FIT``); none at 8x8."""
    if scene_grid(cfg) <= 8:
        return 0.0
    from .regions.frozen import VISION, feature_width, specs_for

    width = feature_width(specs_for(cfg)[VISION])
    fit = GRID_16_FIT
    return windows * max(fit["g0"] + fit["g1"] * float(cfg.model_dim) + fit["g2"] * width, 0.0)


#: Tokens the self cortex reads a moment beside the workspace's pooled ones
#: (``brain/regions/self_cortex.py``): memory, the narrative, five regions' tokens, its five
#: queries.
SELF_CORTEX_TOKENS = 12


def self_cortex_activation_bytes(cfg, windows: int) -> float:
    """What the self cortex adds to a step's activations over ``windows`` windows, which the
    measured fits (taken before it existed) do not hold: with recompute, each layer's input
    kept for the backward pass, and one layer's internals (about ten times its input) while it
    is recomputed. Its sequence is short (the workspace pooled to ``self_cortex_pool``, and
    ``SELF_CORTEX_TOKENS``), so this is a few hundredths of the whole."""
    layers = int(getattr(cfg, "self_cortex_layers", -1))
    layers = int(cfg.transformer_layers) if layers < 0 else layers
    tokens = int(getattr(cfg, "self_cortex_pool", 16)) + SELF_CORTEX_TOKENS
    width = 2.0 if getattr(cfg, "param_dtype", "bf16") == "bf16" else 4.0
    return float(windows * tokens * int(cfg.model_dim) * width * (layers + 10)) if layers else 0.0


def activation_bytes(cfg, windows: int) -> float:
    """Activation bytes of a media (or world) step over ``windows`` windows (the self cortex's
    counted on top of the fits: ``self_cortex_activation_bytes``)."""
    depth = _donor_depth(cfg)
    fit = ACTIVATION_FITS.get(depth) if depth else None
    grid = grid_activation_bytes(cfg, windows) + self_cortex_activation_bytes(cfg, windows)
    if fit is None:
        return ACTIVATION_PER_WINDOW * (cfg.model_dim / 1152) ** 0.6 * windows * _compute_share(cfg) + grid
    from .data.tokenizer import tokenizer_for

    D, V = float(cfg.model_dim), float(tokenizer_for(cfg).vocab_size)
    return (fit["a0"] + fit["a1"] * D + V * (fit["c0"] + fit["c1"] * D)
            + windows * (fit["b0"] + fit["b1"] * D + fit["e0"] * V)) + grid


def text_activation_bytes(cfg, tokens: int) -> float:
    """Activation bytes of a text step over ``tokens`` tokens in all, held as the media
    step over as many windows: measured here at 512 to 16,384 tokens, a text step holds
    about a gigabyte of the vocabulary's logits (chunked) and little per token, less
    than a media step over the same windows."""
    return activation_bytes(cfg, max(1, -(-tokens // max(cfg.text_tokens, 1))))


def _compute_share(cfg) -> float:
    """``brain.modalities.compute_share``, or 1.0 (all three senses, the upper bound) for a
    brain it cannot rescale: one whose width follows its donor."""
    if _donor_depth(cfg):
        return 1.0
    from .modalities import compute_share

    return compute_share(cfg)


def _donor_depth(cfg) -> Optional[int]:
    import json

    try:
        return len(json.loads(cfg.donor_shape)["layer_types"]) if (cfg.donor_shape or "").strip() \
            else None
    except (ValueError, KeyError, TypeError):
        return None


# ------------------------------------------------------------------ a life's memory
#: Python's own memory per stored episode beside its vectors: the text, its source and
#: metadata. MEASURED (``tracemalloc``) at ~0.6 KB for 10-40 words; a reading episode
#: keeps up to 256 tokens of text, so 1 KB is counted.
EPISODE_PYTHON_BYTES = 1024
#: The life's working memory for one moment by day (no gradient): perceiving a window and
#: speaking (a token's logits over the vocabulary, the speech cache). Estimate.
INFERENCE_GB = 2.0
#: Nested snapshots at most during a night (improve's trial around practice's, or
#: practice's around its sleep: brain/agency/improve.py, practice.py, sleep.py).
NESTED_SNAPSHOTS = 2
#: Rows a night relives at once and beings growing up at once (relive_phase, --beings).
LIFE_ROWS = 4
#: The night's text batches: sleep, practice, tune and connect read 4 rows of one window.
NIGHT_TEXT_TOKENS = 4 * 256
#: Ticks of a day the life keeps for its night (``brain.embodiment.life.Recorder``'s limit),
#: each with its newest frame as bytes (image_size x image_size x 3): 3.0 GB at 224 px, 12.0
#: at 448 — on disk (``Recorder(spill=...)``, ~1.4 times that with each stretch's leading
#: frames: 17 GB a day at 448), not in the Spark's memory. Only the stretch being lived
#: is held, and the one the night is reliving.
DAY_TICKS_KEPT = 20_000


def day_frames_gb(cfg, on_disk: bool = True) -> float:
    """The day's frames the life holds in memory for its night, in GB: with them on disk
    (the life's way), a stretch's (a few MB); in memory, all of them. None without sight."""
    if "vision" not in (getattr(cfg, "modalities", None) or ()):
        return 0.0
    ticks = 2 * (int(cfg.sequence_length) + int(cfg.video_frames)) if on_disk else DAY_TICKS_KEPT
    return ticks * int(cfg.image_size) ** 2 * 3 / 1e9


def unified_snapshots() -> str:
    """Where a night's undo snapshots go on this machine: ``disk`` where the GPU shares
    the CPU's memory (brain/agency/sleep.py), ``memory`` elsewhere."""
    machine = probe()
    return "disk" if machine.unified else "memory"


def life_plan(cfg, *, eight_bit: bool = True, snapshots: str = "disk", forks: int = 1,
              gate_gb: Optional[float] = None, pipeline_batch: Optional[int] = None,
              rows: int = LIFE_ROWS, machine_gb: Optional[float] = None) -> dict:
    """What the life holds on the Spark in each phase of its day and night, in GB.

    Counted, not measured on the Spark: parameters on the meta device (``meta_counts``),
    training state from the optimizer the code builds (``optimizer_state_bytes``),
    activations from the CPU measurements (``ACTIVATION_FITS``), the episodic stores at
    the preset's capacity, and the headroom ``brain.machines`` keeps. Phases:

    * ``day``: the living brain (bf16, no gradient), its day learner (``day_learning.planned_bytes``:
      the state and buffers of what learns by day; at night it rests, holding at most what it kept,
      ``night_bytes``, and in the accelerated days it learns as by day), its working memory, the
      session's
      episodic store, the day's frames kept for its night (``DAY_TICKS_KEPT``), a fork for
      the daily battery or a protocol (its weights, its copy of the store, and the
      checkpoint it is loading), the gate container at its limit;
    * ``infancy``: the accelerated days, a trainer stepping ``rows`` beings x
      ``sequence_length`` and its compressed nights (no living copy beside it);
    * ``night``: the living brain kept for the page, the night's trainer (weights,
      gradients, moments, EMA target), a relived step's activations, both stores, the
      day's frames it relives, and the undo snapshots (none in memory where they go to
      ``disk``);
    * ``night, self-change``: the same at rest, with the gate container running a change's
      test suite at its limit;
    * ``night, start``: the trainer loading the checkpoint beside the living brain;
    * ``pipeline``: ``run_pipeline.py`` training on recordings (the life stopped) at
      ``pipeline_batch`` x ``sequence_length`` windows.
    """
    from . import machines

    with sized(cfg) as (cfg, notes):
        counts = meta_counts(cfg)
        P, M = float(counts["trainable"]), float(counts["mirrored"])
        w = 2.0 if cfg.param_dtype == "bf16" else 4.0
        moments = EIGHT_BIT_MOMENTS if eight_bit else 2.0 * w
        windows = rows * cfg.sequence_length
        act_life = activation_bytes(cfg, windows)
        act_text = text_activation_bytes(cfg, NIGHT_TEXT_TOKENS)
        batch = pipeline_batch
        if batch is None:
            from .config import PRESETS

            batch = int(PRESETS.get(_preset_of(cfg), {}).get("batch_size", 4))
        act_pipe = activation_bytes(cfg, batch * cfg.sequence_length)
        features = 0.0
        if getattr(cfg, "senses", "grown") == "pretrained":
            from .regions.frozen import feature_bytes, specs_for

            features = sum(feature_bytes(s, cfg) for s in specs_for(cfg).values()) * 5
    gb = 1e9
    store = cfg.episodic_capacity * ((cfg.model_dim + cfg.identity_dim) * 2.0 + 1
                                     + EPISODE_PYTHON_BYTES) / gb
    weights = P * w / gb
    from .day_learning import night_bytes, planned_bytes

    # The living brain's day learner (brain/day_learning.py): its state and buffers by day and in
    # the accelerated days; by night it rests, holding at most the change it kept until the night's
    # checkpoint holds it.
    day = planned_bytes(cfg, int(counts.get("day", 0))) / gb
    resting = night_bytes(int(counts.get("day", 0))) / gb
    state = (P * (2 * w + moments) + M * w) / gb
    snapshot = (P + M) * w / gb
    held = NESTED_SNAPSHOTS * snapshot if snapshots == "memory" else 0.0
    gate = machines.GATE_GB if gate_gb is None else float(gate_gb)

    def phase(parts: Dict[str, float], gate_here: bool) -> dict:
        tensors = sum(parts.values())
        out = dict(parts)
        out["allocator slack"] = machines.FRAGMENTATION * tensors
        if gate_here and gate:
            out["gate container (limit)"] = gate
        for name, (value, _) in machines.SPARK_HEADROOM.items():
            out[name] = value
        return {"parts": out, "total": sum(out.values())}

    kept = day_frames_gb(cfg)
    phases = {
        "day": phase({"living brain": weights, "its day learner": day, "its working memory": INFERENCE_GB,
                      "episodic store": store, "the day's frames": kept,
                      "a fork (battery or protocol)": forks * (weights + store),
                      "the fork's checkpoint, loading": forks * weights}, True),
        "infancy": phase({"training state": state, "its day learner": day,
                          f"activations ({rows} x {cfg.sequence_length})": act_life / gb,
                          "undo snapshots": held, "episodic store": store,
                          "features in flight": features * windows / gb}, True),
        "night": phase({"living brain": weights, "its day learner (resting)": resting, "training state": state,
                        f"activations ({rows} x {cfg.sequence_length})":
                            max(act_life, act_text) / gb,
                        "undo snapshots": held, "episodic stores (2)": 2 * store,
                        "the day's frames": kept,
                        "features in flight": features * windows / gb}, False),
        "night, self-change": phase({"living brain": weights, "its day learner (resting)": resting,
                                     "training state": state,
                                     "episodic stores (2)": 2 * store,
                                     "the day's frames": kept}, True),
        "night, start": phase({"living brain": weights, "its day learner": day,     # before it rests
                               "trainer (weights, EMA)": (P + M) * w / gb,
                               "checkpoint loading": (P * (w + moments) + M * w) / gb,
                               "episodic stores (2)": 2 * store,
                               "the day's frames": kept}, False),
    }
    pipeline = phase({"training state": state,
                      f"activations ({batch} x {cfg.sequence_length})": act_pipe / gb,
                      "episodic store": store,
                      "features in flight": features * batch * cfg.sequence_length / gb}, False)
    peak_name = max(phases, key=lambda name: phases[name]["total"])
    target = machines.SPARK_GB if machine_gb is None else float(machine_gb)
    return {
        "trainable": int(P), "mirrored": int(M), "regions": counts["regions"],
        "model_dim": cfg.model_dim, "notes": notes, "eight_bit": eight_bit,
        "snapshots": snapshots, "bytes_per_param": state * gb / P, "day_gb": day, "day_parameters": int(counts.get("day", 0)),
        "snapshot_gb": snapshot, "store_gb": store, "phases": phases, "pipeline": pipeline,
        "pipeline_batch": batch, "peak": (peak_name, phases[peak_name]["total"]),
        "machine_gb": target, "margin_gb": target - phases[peak_name]["total"],
        "fits": phases[peak_name]["total"] <= target,
        "pipeline_fits": pipeline["total"] <= target,
    }


def _preset_of(cfg) -> Optional[str]:
    """The preset whose shape ``cfg`` has, if any (the pipeline's batch follows it)."""
    from .config import PRESETS

    for name, preset in PRESETS.items():
        shape = preset["config"]
        if all(getattr(cfg, key, None) == value for key, value in shape.items()
               if key not in ("model_dim", "language_init")) \
                and shape.get("language_init", "") == (cfg.language_init or ""):
            return name
    return None


def describe_plan(plan: dict) -> List[str]:
    """The plan as lines: each phase's total and its largest parts."""
    lines = [f"{plan['trainable'] / 1e9:.2f}B trainable at width {plan['model_dim']}; "
             f"training state {plan['bytes_per_param']:.2f} bytes/param "
             f"({'8-bit moments' if plan['eight_bit'] else 'no 8-bit backend: bf16 moments'}); "
             f"undo snapshots {'on disk' if plan['snapshots'] == 'disk' else 'in memory'}"]
    for name, phase in list(plan["phases"].items()) + [("pipeline", plan["pipeline"])]:
        biggest = sorted(((v, k) for k, v in phase["parts"].items() if v >= 0.5), reverse=True)[:4]
        lines.append(f"{name:<19} {phase['total']:6.1f} GB of {plan['machine_gb']:.0f}  ("
                     + ", ".join(f"{k} {v:.1f}" for v, k in biggest) + ")")
    lines += [f"note: {note}" for note in plan["notes"]]
    return lines


# ------------------------------------------------------------------ measuring on the CPU
class TensorPeak:
    """Peak bytes of tensor storage alive at once, on any device, the CPU included (it has
    no allocator statistics): every operator's outputs are counted while they live
    (``TorchDispatchMode``; a storage is let go once nothing refers to it). Tensors made
    before it started (weights, the optimizer's moments) are not counted. ``paused`` lets
    a caller leave out a part (the optimizer's update, fused on a GPU). ``forward`` is the
    peak outside the backward pass, when no gradient of this step exists yet."""

    def __init__(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        meter = self

        class _Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                if not meter.paused:
                    meter._count(out)
                return out

        self._mode = _Mode()
        self.live: Dict[object, int] = {}
        self.now = self.peak = self.forward = 0
        self.paused = False
        self._ops = 0

    def _count(self, out) -> None:
        """Count the storages of one operator's outputs that are new, and raise the peak (and the
        forward peak, outside the backward pass) when what is alive now exceeds it. Storages nothing
        refers to any more are swept out every 16 operators, and before a new peak is believed."""
        from torch.multiprocessing.reductions import StorageWeakRef
        from torch.utils._pytree import tree_leaves

        self._ops += 1
        # Sweeping walks every live storage, so it runs every 16 operators rather than every
        # one; a new peak is believed only after a sweep has removed the dead.
        if self._ops % 16 == 0:
            self._sweep()
        for tensor in tree_leaves(out):
            if isinstance(tensor, torch.Tensor) and tensor.device.type != "meta":
                try:
                    storage = tensor.untyped_storage()
                except Exception:  # noqa: BLE001 - a tensor without storage of its own
                    continue
                ref = StorageWeakRef(storage)
                if ref not in self.live:
                    self.live[ref] = storage.nbytes()
                    self.now += self.live[ref]
        if self.now > self.peak:
            self._sweep()
            if self.now > self.peak:
                self.peak = self.now
            if torch._C._current_autograd_node() is None and self.now > self.forward:
                self.forward = self.now

    def _sweep(self) -> None:
        for ref in [ref for ref in self.live if ref.expired()]:
            self.now -= self.live.pop(ref)

    def __enter__(self) -> "TensorPeak":
        self._mode.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self._mode.__exit__(*exc)
        self._sweep()
