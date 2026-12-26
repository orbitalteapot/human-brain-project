"""Which open model teaches a new brain, chosen per machine.

The brain learns language from a frozen teacher from its first step, and adopts the
teacher's vocabulary for life — so the choice that matters most is not the teacher but
its *tokenizer family*. The Qwen3.5 / 3.6 / 3.8 / Qwen4 releases share one
248,320-entry vocabulary, which is why every recommendation below is from that family:
a run started with the 2B on a small card can be taught by a 9B or a later release
when better hardware arrives, and distillation stays defined, because the brain's token
space never changes.

Sources and confidence. The repo ids come from the official Qwen release notes
(github.com/QwenLM). Sizes, vocabulary and licence (Apache-2.0) were read partly from
search snippets because huggingface.co was unreachable where this was written —
**confirm the model on first download**. bitsandbytes >= 0.49 ships aarch64 CUDA wheels
with GB10 (sm_121) code, so 4-bit works on a DGX Spark; it leaves fused MoE expert
weights unquantized, so MoE teachers do not shrink under 4-bit and are not recommended
here. Resident sizes are estimates; ``LanguageTeacher`` measures and prints the real one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


def model_id(name: str) -> str:
    """The model a teacher name refers to: ``remote:<device>:<model>`` → ``<model>``.

    Where the teacher runs does not change its vocabulary, so every check of the
    brain's tokenizer against the teacher is made against this.
    """
    name = (name or "").strip()
    if name.startswith("remote:") and name.count(":") >= 2:
        return name.split(":", 2)[2]
    return name


@dataclass(frozen=True)
class TeacherChoice:
    """A teacher recommended for a machine: the model, the quantization to load it at, roughly how many
    GB it occupies once loaded, and why it was chosen."""

    name: str
    quantize: str          # none | 4bit | 8bit
    resident_gb: float     # estimate; the loader measures the real figure
    note: str

    def tokenizer(self, vocabulary: Optional[str] = None) -> str:
        """The brain's tokenizer spec: the trimmed vocabulary if one was built."""
        if vocabulary:
            return f"sub:{vocabulary}"
        # A teacher on another machine (remote:<device>:<model>) speaks its model's
        # vocabulary like a local one.
        return f"hf:{model_id(self.name)}"


# Beside a brain that fills most of the machine, the teacher gets what is left. On the
# Spark nothing external runs at all (the owner's rule: only what is trained lives
# there), so its teacher is served by whichever enrolled machine hosts the model, and
# the Spark receives top-k targets. With no such machine connected, training continues
# without distillation and picks it up again when one connects. ``--teacher
# Qwen/Qwen3.5-9B`` brings it back onto the Spark explicitly.
RECOMMENDED: Dict[str, Optional[TeacherChoice]] = {
    "spark": TeacherChoice("remote:auto:Qwen/Qwen3.5-9B", "4bit", 0.0,
                           "on an enrolled machine with a GPU (~5.5 GB in 4-bit); "
                           "the Spark holds none of it"),
    # >>> donor: the Spark with inherited language is the Spark: its teacher is remote.
    "spark-donor": TeacherChoice("remote:auto:Qwen/Qwen3.5-9B", "4bit", 0.0,
                                 "on an enrolled machine with a GPU (~5.5 GB in 4-bit); "
                                 "the Spark holds none of it"),
    "spark-donor-chat": TeacherChoice("remote:auto:Qwen/Qwen3.5-9B", "4bit", 0.0,
                                      "on an enrolled machine with a GPU (~5.5 GB in 4-bit); "
                                      "the Spark holds none of it"),
    "small-donor": TeacherChoice("remote:auto:Qwen/Qwen3.5-9B", "4bit", 0.0,
                                 "on an enrolled machine with a GPU of Turing or newer (~5.5 GB in 4-bit), "
                                 "or a rented one on a trip; the life's own machine holds none of it"),
    "small-donor-chat": TeacherChoice("remote:auto:Qwen/Qwen3.5-9B", "4bit", 0.0,
                                      "on an enrolled machine with a GPU of Turing or newer (~5.5 GB in 4-bit), "
                                      "or a rented one on a trip; the life's own machine holds none of it"),
    # <<< donor
    # The largest that fits: the 32 GB GPU PC serves the family's 27B dense model in 4-bit
    # (~19 GB, brain/machines.py) beside the senses. Named in the installed transformers'
    # Qwen3.5 configuration; to verify on the hub. Its vocabulary is the family's, so a
    # brain begun with the 9B keeps distilling.
    "spark-max": TeacherChoice("remote:auto:Qwen/Qwen3.5-27B", "4bit", 0.0,
                               "on the 32 GB GPU PC (~19 GB in 4-bit); the Spark holds none of it"),
    "spark-max-chat": TeacherChoice("remote:auto:Qwen/Qwen3.5-27B", "4bit", 0.0,
                                    "on the 32 GB GPU PC (~19 GB in 4-bit); the Spark holds none of it"),
    "32gb": TeacherChoice("Qwen/Qwen3.5-4B", "4bit", 3.5, "NF4 beside a full card"),
    "24gb": TeacherChoice("Qwen/Qwen3.5-4B", "4bit", 3.5, "NF4 beside a full card"),
    "16gb": TeacherChoice("Qwen/Qwen3.5-2B", "none", 4.5, "bf16; small enough unquantized"),
    "12gb": TeacherChoice("Qwen/Qwen3.5-0.8B", "none", 1.8, "the smallest of the family"),
    "8gb": TeacherChoice("Qwen/Qwen3.5-0.8B", "none", 1.8, "the smallest of the family"),
    "6gb": TeacherChoice("Qwen/Qwen3.5-0.8B", "none", 1.8, "the smallest of the family"),
    "cpu": None,           # a teacher forward per text step would dominate a CPU run
}
DEFAULT_PRESET = "16gb"


# ------------------------------------------------------------------ the family, read on the hub
@dataclass(frozen=True)
class Member:
    """One of the family's chat models as its repository publishes it: the text model's
    parameters (``parameters``), those in its layers (``body``: what 4-bit quantizes), those in
    its embeddings and output layer (``edges``: left in bf16 by bitsandbytes), and whether it is
    a mixture of experts (``experts``: bitsandbytes leaves fused experts unquantized, so it does
    not shrink in 4-bit and is no teacher for a card)."""

    name: str
    parameters: float
    body: float
    edges: float
    experts: bool = False


#: The Qwen3.5 chat models Qwen publishes on huggingface.co, smallest first: read there on
#: 2026-12-26 (the hub's model list, and each repository's config.json, from which the text
#: model's parameters are counted here; 2B and 4B from their -Base twins' configs, the same
#: shapes). Every one of them has the same tokenizer.json (one file, by its hash on the hub),
#: so any of them teaches a brain of the family's chat vocabulary — the brain's
#: (``TeacherChoice.tokenizer``). The -Base models share the BPE and the ids but not four added
#: tokens (``<think>``, ``</think>``, ``<tool_response>``, ``</tool_response>``), so the strong
#: vocabulary check (``teacher.LanguageTeacher.agrees_with``) refuses them as teachers of a
#: chat-vocabulary brain; there is no 27B -Base at all.
FAMILY = (
    Member("Qwen/Qwen3.5-0.8B", 0.75e9, 0.50e9, 0.25e9),
    Member("Qwen/Qwen3.5-2B", 1.88e9, 1.37e9, 0.51e9),
    Member("Qwen/Qwen3.5-4B", 4.21e9, 3.57e9, 0.64e9),
    Member("Qwen/Qwen3.5-9B", 8.95e9, 6.92e9, 2.03e9),
    Member("Qwen/Qwen3.5-27B", 26.90e9, 24.35e9, 2.54e9),
    Member("Qwen/Qwen3.5-35B-A3B", 34.66e9, 33.64e9, 1.02e9, experts=True),
    Member("Qwen/Qwen3.5-122B-A10B", 122.11e9, 120.59e9, 1.52e9, experts=True),
)
#: Bytes a quantized layer parameter occupies: NF4 with its double-quantized scales (4.127
#: bits), int8 with its scales; bf16 otherwise.
QUANTIZED_BYTES = {"4bit": 0.516, "8bit": 1.03, "none": 2.0}
#: One teacher request's working memory: a 4,096-token row's logits over 248,320 tokens in
#: bf16 (2.03 GB; rows run one at a time) and its hidden states (``machines.TEACHER_WORKING_GB``).
WORKING_GB = 3.0


def member(name: str) -> Optional[Member]:
    """The family member ``name`` names (``remote:<device>:`` stripped), or None."""
    wanted = model_id(name)
    return next((m for m in FAMILY if m.name == wanted), None)


def resident_gb(chosen: Member, quantize: str = "4bit") -> float:
    """What ``chosen`` holds where it runs at ``quantize``, one request's working memory
    included (an estimate from its published shape; ``LanguageTeacher`` measures the real one)."""
    per = QUANTIZED_BYTES.get(quantize, 2.0)
    if chosen.experts and quantize != "none":
        per = 2.0                                        # its experts stay in bf16
    edges = 2.0 if quantize != "none" else per
    return (chosen.body * per + chosen.edges * edges) / 1e9 + WORKING_GB


def largest_teacher(memory_gb: float, beside_gb: float = 0.0, quantize: str = "4bit",
                    headroom: float = 0.10) -> Optional[Member]:
    """The largest dense member that fits ``memory_gb`` of a machine with ``beside_gb`` taken by
    what else runs there, ``headroom`` of it kept free: the teacher grows with the hardware it is
    given (a bigger card, a rented GPU), its vocabulary always the brain's. None when not even
    the smallest fits."""
    room = memory_gb * (1.0 - headroom) - beside_gb
    fitting = [m for m in FAMILY if not m.experts and resident_gb(m, quantize) <= room]
    return fitting[-1] if fitting else None


def for_hardware(memory_gb: float, beside_gb: float = 0.0, quantize: str = "4bit",
                 remote: bool = True) -> Optional[TeacherChoice]:
    """The teacher a machine of ``memory_gb`` serves beside ``beside_gb`` of other work
    (``largest_teacher``), as a choice: ``remote:auto:`` for a teacher host, its own name for a
    teacher beside the brain (a rented GPU on a trip). None when none fits."""
    chosen = largest_teacher(memory_gb, beside_gb, quantize)
    if chosen is None:
        return None
    name = f"remote:auto:{chosen.name}" if remote else chosen.name
    return TeacherChoice(name, quantize, 0.0 if remote else round(resident_gb(chosen, quantize), 1),
                         f"the largest of the family that fits {memory_gb:g} GB beside {beside_gb:g} GB "
                         f"(~{resident_gb(chosen, quantize):.1f} GB in {quantize})")


def choose_teacher(preset: Optional[str], flag: Optional[str] = "auto") -> Optional[TeacherChoice]:
    """``auto`` → the table; ``none`` → no teacher; anything else → that model.

    An explicit model gets 4-bit, the loader's fallback chain handles the rest, and the
    caller is responsible for its tokenizer being the one the run lives with.
    """
    flag = (flag or "auto").strip()
    if flag.lower() in {"none", "off", ""}:
        return None
    if flag.lower() != "auto":
        return TeacherChoice(flag, "4bit", 0.0, "chosen explicitly")
    return RECOMMENDED.get(preset or DEFAULT_PRESET, RECOMMENDED[DEFAULT_PRESET])


def describe(choice: Optional[TeacherChoice]) -> str:
    """A choice in one line for the person starting the run (or that there is no teacher)."""
    if choice is None:
        return "no teacher — language is learned from the corpus alone"
    size = f", ~{choice.resident_gb:g} GB" if choice.resident_gb else ""
    return f"{choice.name} ({choice.quantize}{size}) — {choice.note}"
