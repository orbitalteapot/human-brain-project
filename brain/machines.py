"""The owner's machines, and what each of them holds: the plan the presets are sized to.

Standard library only, so that ``./hbp`` (any Python 3.9 on a host, no torch) reads the
same table as ``scripts/preflight.py``, ``system_check.py`` and the tests. The brain's
own memory on the Spark is computed by ``brain.hardware.life_plan`` (parameters counted on
the meta device); this module holds what is *not* the brain: the machines, the frozen
models the GPU PCs serve and what each of them costs resident.

**The hard rule.** The Spark holds only what is trained: the brain, its stores and its
record. Every borrowed model that is not trained there (the senses' frozen encoders, the
speaker model, the teacher, the speech recogniser) runs on a GPU PC; the phones run the
people's small models. The donor is the one exception, because it is not borrowed: its
layers *become* the brain's at the run's start and train with it.

**Which figures are what.** ``parameters`` are the counts the models' makers publish
(``facebook/dinov2-base``'s is the one the project measured, ``brain/regions/frozen.py``).
Every memory figure here is an *estimate* from those counts, the precision each model is
loaded in, and a working allowance for one request; nothing in this file was measured on
the machines it describes. ``./hbp check`` and ``scripts/preflight.py`` compare a plan
with the machine they run on, and the loaders print what they really hold.

**Which models exist.** ``evidence`` says what was checked where this was written:
huggingface.co was not reachable from here, so no model below was confirmed on the hub.
``project``: models the project already uses; ``transformers``: named in the installed
``transformers`` source (5.27.1); ``to verify``: from their makers' published families,
to be confirmed on first download (``scripts/fetch_models.py`` fails with the name if the
hub has no such model).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

GB = 1e9
#: The Qwen3.5 family's vocabulary (teacher, donor and the brain's tokenizer).
QWEN_VOCAB = 248_320

# ------------------------------------------------------------------ frozen models
#: The frozen models a GPU PC may serve. ``parameters`` as published; ``loaded``: bytes
#: per parameter as the host holds it (fp16 on a GPU); ``working_gb``: what one request
#: holds beside the weights (a batch of frames through the encoder, an utterance through
#: the recogniser). Estimates. DINOv2's does not grow with the size it reads frames at:
#: the host runs a shard's frames in passes sized to the image (64 frames at 224 px, 16 at
#: the presets' 448: ``brain/regions/frozen.py``, ``FRAMES_PER_PASS``).
FROZEN: Dict[str, dict] = {
    # The senses (brain/regions/frozen.py).
    "facebook/dinov2-base": {"kind": "vision", "parameters": 86.6e6, "width": 768,
                             "loaded": 2.0, "working_gb": 1.0, "evidence": "project, transformers"},
    "facebook/dinov2-large": {"kind": "vision", "parameters": 304.4e6, "width": 1024,
                              "loaded": 2.0, "working_gb": 1.5, "evidence": "to verify"},
    "facebook/dinov2-giant": {"kind": "vision", "parameters": 1136e6, "width": 1536,
                              "loaded": 2.0, "working_gb": 2.5, "evidence": "to verify"},
    # Whisper's encoder: large-v3-turbo's is large-v3's (32 layers at 1,280), the largest
    # Whisper has, so the hearing sense is already at its family's top.
    "openai/whisper-large-v3-turbo": {"kind": "hearing", "parameters": 635e6, "width": 1280,
                                      "whole": 809e6, "loaded": 2.0, "working_gb": 0.5,
                                      "evidence": "project"},
    "microsoft/wavlm-base-plus-sv": {"kind": "speaker", "parameters": 101.1e6, "width": 512,
                                     "loaded": 2.0, "working_gb": 0.2, "evidence": "project"},
    # The speech recogniser (world/asr_host.py): Whisper whole, its full decoder.
    "openai/whisper-large-v3": {"kind": "asr", "parameters": 1550e6, "whole": 1550e6,
                                "loaded": 2.0, "working_gb": 1.5, "evidence": "to verify"},
}

#: Teachers (brain/teachers.py): dense models of the Qwen3.5 family (a mixture of experts
#: does not shrink under 4-bit: bitsandbytes leaves fused experts unquantized).
TEACHERS: Dict[str, dict] = {
    "Qwen/Qwen3.5-9B": {"parameters": 9e9, "evidence": "project"},
    "Qwen/Qwen3.5-27B": {"parameters": 27e9,
                         "evidence": "transformers (its Qwen3.5 configuration names it); "
                                     "to verify on the hub"},
}
#: Resident bytes per parameter of a teacher by quantization: the estimates of
#: ``brain.hardware.TEACHER_BYTES_PER_PARAM`` (NF4 with the embeddings and the output
#: layer left in bf16 by bitsandbytes is ~0.7 on average).
TEACHER_BYTES = {"none": 2.0, "8bit": 1.2, "4bit": 0.7}
#: One teacher request: a 4,096-token row's logits over 248,320 tokens in bf16 (2.03 GB;
#: rows are run one at a time, ``brain/teacher.py``) and its hidden states. Estimate.
TEACHER_WORKING_GB = 3.0
#: A CUDA context per process that uses the GPU (driver, cuBLAS workspace). Estimate.
CUDA_CONTEXT_GB = 0.6

#: The Godot world server rendering the being's eyes: docs/realistic-world.md gives 6 GB
#: of VRAM at its medium quality (1K textures), 12 at high (2K, SDFGI), 16 at ultra (4K).
WORLD_GB = {"medium": 6.0, "high": 12.0, "ultra": 16.0}


def frozen_gb(name: str, whole: bool = False) -> float:
    """What a frozen model holds where it runs, in GB: weights as loaded plus one
    request's working memory (an estimate). ``whole``: the whole model (the recogniser's
    Whisper, decoder included), not only the encoder a sense reads."""
    info = FROZEN.get(name)
    if info is None:
        return 0.0
    count = info.get("whole", info["parameters"]) if whole else info["parameters"]
    return count * info["loaded"] / GB + info["working_gb"]


def teacher_gb(name: str, quantize: str = "4bit") -> float:
    """The teacher's weights at its quantization plus one request's working memory."""
    info = TEACHERS.get(name)
    if info is None:
        return 0.0
    return info["parameters"] * TEACHER_BYTES.get(quantize, 2.0) / GB + TEACHER_WORKING_GB


# ------------------------------------------------------------------ the GPU PCs
#: What each GPU PC serves, by the memory of its card. ``hosts``: the GPU containers of
#: ``./hbp setup gpu`` it runs (features: the frozen senses and the speaker model;
#: teacher; asr: the speech recogniser); ``world``: it is also the world PC.
#:
#: * ``32gb``: the teacher, the largest dense one of its family that fits in 4-bit beside
#:   the senses, and the senses at their largest sensible size: DINOv2 ViT-L/14 (3.5
#:   times ViT-B's parameters; ViT-g/14 would leave under 3 GB of the card), Whisper's
#:   encoder (already its family's largest) and the speaker model.
#: * ``16gb``: the world PC: the Godot world rendering the being's eyes, and the speech
#:   recogniser beside it (Whisper large-v3 whole: slower than turbo, the better
#:   transcriber).
#: * ``12gb``: one GPU PC for every host, as the project began: DINOv2-B, the 9B teacher
#:   in 4-bit and Whisper turbo.
GPU_PCS: Dict[str, dict] = {
    "32gb": {"memory_gb": 32.0, "hosts": ("features", "teacher"), "world": False,
             "teacher": "Qwen/Qwen3.5-27B", "teacher_quantize": "4bit",
             "vision": "facebook/dinov2-large", "hearing": "openai/whisper-large-v3-turbo",
             "speaker": "microsoft/wavlm-base-plus-sv", "asr": "",
             # Beside the GPU hosts, on the PC's own memory and CPU (no GPU): the being's
             # read-only web gateway and its search engine, moved off the Spark so the
             # Spark can be cut off the internet (the ``gateway`` role).
             "host_ram": {"gateway (web-net, gateway, SearXNG)": 2.0},
             "serves": "the teacher and the frozen senses (and the being's web gateway)"},
    "16gb": {"memory_gb": 16.0, "hosts": ("asr",), "world": True, "world_quality": "medium",
             "teacher": "", "vision": "", "hearing": "", "speaker": "",
             "asr": "openai/whisper-large-v3",
             "serves": "the Godot world and the speech recogniser"},
    "12gb": {"memory_gb": 12.0, "hosts": ("features", "teacher", "asr"), "world": False,
             "teacher": "Qwen/Qwen3.5-9B", "teacher_quantize": "4bit",
             "vision": "facebook/dinov2-base", "hearing": "openai/whisper-large-v3-turbo",
             "speaker": "microsoft/wavlm-base-plus-sv", "asr": "openai/whisper-large-v3-turbo",
             "serves": "every GPU host, as one GPU PC"},
}
#: A card keeps this share free: its CUDA allocator's slack, a desktop if one is drawn.
CARD_HEADROOM = 0.10
HOSTS = ("features", "teacher", "asr")
#: The Spark preset each card's plan serves (the senses' encoders are the brain's choice).
PRESET_FOR_CARD = {"32gb": "spark-max", "16gb": "spark-max", "12gb": "spark-donor"}


def card_plan(card: str, hosts: Optional[Sequence[str]] = None,
              world: Optional[bool] = None) -> List[Tuple[str, float, str]]:
    """``(part, GB, what)`` for each thing a GPU PC holds on its card (estimates)."""
    plan = GPU_PCS[card]
    hosts = tuple(plan["hosts"] if hosts is None else hosts)
    world = plan["world"] if world is None else world
    parts: List[Tuple[str, float, str]] = []
    if "features" in hosts:
        for key in ("vision", "hearing", "speaker"):
            name = plan.get(key) or GPU_PCS["12gb"][key]
            parts.append((f"{key} encoder", frozen_gb(name), name + " (fp16)"))
        parts.append(("feature host's CUDA context", CUDA_CONTEXT_GB, "one process"))
    if "teacher" in hosts:
        name = plan.get("teacher") or GPU_PCS["12gb"]["teacher"]
        quantize = plan.get("teacher_quantize", "4bit")
        parts.append(("teacher", teacher_gb(name, quantize),
                      f"{name} ({quantize}), one 4,096-token row at a time"))
        parts.append(("teacher's CUDA context", CUDA_CONTEXT_GB, "one process"))
    if "asr" in hosts:
        name = plan.get("asr") or GPU_PCS["12gb"]["asr"]
        parts.append(("speech recogniser", frozen_gb(name, whole=True), name + " whole (fp16)"))
        parts.append(("recogniser's CUDA context", CUDA_CONTEXT_GB, "one process"))
    if world:
        quality = plan.get("world_quality", "medium")
        parts.append(("Godot world", WORLD_GB[quality], f"the being's eyes, {quality} quality"))
    return parts


def host_ram_gb(card: str) -> List[Tuple[str, float]]:
    """What a GPU PC holds in its own memory, not the card's: ``(part, GB)`` (estimates)."""
    return list((GPU_PCS[card].get("host_ram") or {}).items())


def card_fits(card: str, hosts: Optional[Sequence[str]] = None, world: Optional[bool] = None,
              memory_gb: Optional[float] = None) -> Tuple[bool, float, float]:
    """``(fits, needed GB, usable GB)``: the plan against the card less its headroom."""
    total = memory_gb if memory_gb else GPU_PCS[card]["memory_gb"]
    usable = total * (1.0 - CARD_HEADROOM)
    needed = sum(gb for _, gb, _ in card_plan(card, hosts, world))
    return needed <= usable, needed, usable


def card_for(memory_gb: float) -> str:
    """The plan for a card of this much memory (GB as its driver reports it)."""
    for name in ("32gb", "16gb", "12gb"):
        if memory_gb >= 0.9 * GPU_PCS[name]["memory_gb"]:
            return name
    return "12gb"


def teacher_args(card: str) -> str:
    """The teacher worker's default options on this card (deploy/container/entry.sh)."""
    model = GPU_PCS[card].get("teacher") or GPU_PCS["12gb"]["teacher"]
    return f"--gpu --models {model} --cpu 0.5"


def asr_args(card: str) -> str:
    """The speech recogniser's default options on this card ("" for its default)."""
    model = GPU_PCS[card].get("asr") or ""
    return f"--model {model}" if model and model != GPU_PCS["12gb"]["asr"] else ""


# ------------------------------------------------------------------ the Spark
#: The DGX Spark: 128 GB of LPDDR5X shared by the CPU and the GPU (GB10, arm64), counted
#: here as 128e9 bytes, at or below what its operating system reports.
SPARK_GB = 128.0

#: What the Spark keeps for everything that is not the life's tensors, in GB. Every one an
#: estimate (nothing has run on the Spark); ``./hbp check`` and ``scripts/preflight.py``
#: compare the plan with the machine they run on.
SPARK_HEADROOM: Dict[str, Tuple[float, str]] = {
    "os": (6.0, "DGX OS, its desktop and services"),
    "containers": (3.0, "writer, page, door, web-relay, web-names, coordinator, record jobs, "
                        "clock (the web gateway and SearXNG are on the 32 GB PC)"),
    "runtime": (4.0, "the life's CUDA context, Python heap and threads, outside its tensors"),
    "page cache": (8.0, "kept free for checkpoint writes and the record's reads"),
}
#: The caching allocator's fragmentation, as a share of the life's tensors (expandable
#: segments are on: run_life.py). Estimate.
FRAGMENTATION = 0.05
#: The gate container's memory limit (``gate_memory`` in ``hbp.json``): counted whole in
#: the phases where it may run a self-change's test suite.
GATE_GB = 16.0


def spark_headroom_gb() -> float:
    """What the Spark keeps for everything but the life's tensors, in GB (``SPARK_HEADROOM`` summed)."""
    return sum(gb for gb, _ in SPARK_HEADROOM.values())
