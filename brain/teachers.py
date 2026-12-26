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
