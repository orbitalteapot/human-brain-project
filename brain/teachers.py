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


@dataclass(frozen=True)
class TeacherChoice:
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
        model = self.name.split(":", 2)[2] if self.name.startswith("remote:") \
            and self.name.count(":") >= 2 else self.name
        return f"hf:{model}"


# Beside a brain that fills most of the machine, the teacher gets what is left.
RECOMMENDED: Dict[str, Optional[TeacherChoice]] = {
    "spark": TeacherChoice("Qwen/Qwen3.5-9B", "none", 20.0,
                           "bf16: no quantization kernels to break on aarch64"),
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
    if choice is None:
        return "no teacher — language is learned from the corpus alone"
    size = f", ~{choice.resident_gb:g} GB" if choice.resident_gb else ""
    return f"{choice.name} ({choice.quantize}{size}) — {choice.note}"
