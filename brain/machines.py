"""The owner's machines, and what each of them holds: the plan the presets are sized to.

Standard library only, so that ``./hbp`` (any Python 3.9 on a host, no torch) reads the
same table as ``scripts/preflight.py``, ``system_check.py`` and the tests. The brain's
own memory on the Spark is computed by ``brain.hardware.life_plan`` (parameters counted on
the meta device); this module holds what is *not* the brain: the machines, the frozen
models the GPU PCs serve and what each of them costs resident. (``host_dtype`` is the one
function that imports torch, when the hosts call it; ``./hbp`` never does.)

**The hard rule.** The Spark holds only what is trained: the brain, its stores and its
record. Every borrowed model that is not trained there (the senses' frozen encoders, the
speaker model, the teacher, the speech recogniser) runs on a GPU PC; the phones run the
people's small models. The donor is the one exception, because it is not borrowed: its
layers *become* the brain's at the run's start and train with it.

**Which figures are what.** The frozen models' ``parameters`` are counted on PyTorch's
meta device from each model's configuration (``config``: the published configuration's
shape, checked field by field against each model's ``config.json`` on Hugging Face in
December 2026; ``tests/test_pascal_helpers.py`` counts them again), and agree with
the counts their makers publish. The memory a model holds on an fp16 card is an
*estimate*: those counts at the precision it is loaded in, and an allowance for one
request. On a card that runs the helpers in fp32 (``8gb-pascal``) the working memory is
*measured*: one request at its real size (16 frames at 448 px, a shard of 16 two-second
windows, a 20 s utterance, a 30 s window transcribed to its longest), in fp32, on this
repository's CPU, with one layer at full width (a layer's activations are let go before
the next one runs, so the peak does not grow with depth), as the process's peak resident
memory above what it held before. Nothing here was measured on the machines it describes:
``./hbp check`` and ``scripts/preflight.py`` compare a plan with the machine they run on,
and the loaders print what they really hold.

**What a card can run** is told by its compute capability, not only its memory
(``refusal``, ``card_abilities``). The images' PyTorch is built for some architectures
only (``IMAGES``): the main image's (CUDA 13.2) for Turing (7.5) and newer, so an older
card cannot run it at all; the Pascal helpers' image (``pascal``: PyTorch 2.7.1, CUDA
12.6) for Maxwell (5.0) to Hopper (9.0). Training needs the main image, and the core's
bf16 needs Ampere (8.0) or newer; an older card serves inference only (the senses' frozen
encoders, the speech recogniser, the household's small models), in fp32 where its fp16 is
slow (``inference_precision``).

**Which models exist.** ``evidence`` says what was checked where this was written:
huggingface.co was not reachable from here, so no model below was confirmed on the hub.
``project``: models the project already uses; ``transformers``: named in the installed
``transformers`` source (5.27.1); ``to verify``: from their makers' published families,
to be confirmed on first download (``scripts/fetch_models.py`` fails with the name if the
hub has no such model).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

GB = 1e9
#: The Qwen3.5 family's vocabulary (teacher, donor and the brain's tokenizer).
QWEN_VOCAB = 248_320
#: A CUDA compute capability, (major, minor): (6, 1) for a GeForce GTX 1080.
Capability = Tuple[int, int]

# ------------------------------------------------------------------ frozen models
# The published configurations' shapes (checked against each model's config.json on Hugging
# Face, December 2026). DINOv2's checkpoints carry a 518 px position table.
_DINOV2 = {"image_size": 518, "patch_size": 14, "mlp_ratio": 4, "qkv_bias": True, "layerscale_value": 1.0}
_WHISPER = {"d_model": 1280, "encoder_layers": 32, "encoder_attention_heads": 20, "encoder_ffn_dim": 5120,
            "decoder_attention_heads": 20, "decoder_ffn_dim": 5120, "num_mel_bins": 128,
            "vocab_size": 51866, "max_source_positions": 1500, "max_target_positions": 448}

#: The frozen models a GPU PC may serve. ``parameters``: counted (above; for Whisper its
#: encoder, which the hearing sense reads; ``whole``: the model with its decoder, which the
#: recogniser runs); ``config``: the ``transformers`` class and the shape they are counted
#: from; ``loaded``: bytes per parameter as an fp16 host holds it; ``working_gb``: what one
#: request holds beside the weights on an fp16 card (an estimate); ``fp32_working_gb`` (and
#: ``fp32_whole_working_gb`` for the recogniser): one request's working memory in fp32,
#: measured (the module docstring says how). DINOv2's does not grow with the size it reads
#: frames at: the host runs a shard's frames in passes sized to the image (64 frames at
#: 224 px, 16 at the presets' 448: ``brain/regions/frozen.py``, ``FRAMES_PER_PASS``).
FROZEN: Dict[str, dict] = {
    # The senses (brain/regions/frozen.py). Measured in fp32: 16 frames at 448 px.
    "facebook/dinov2-base": {"kind": "vision", "parameters": 86_580_480, "width": 768,
                             "loaded": 2.0, "working_gb": 1.0, "fp32_working_gb": 0.57,
                             "config": ("Dinov2Model", dict(_DINOV2, hidden_size=768, num_hidden_layers=12,
                                                            num_attention_heads=12)),
                             "evidence": "project, transformers"},
    "facebook/dinov2-large": {"kind": "vision", "parameters": 304_368_640, "width": 1024,
                              "loaded": 2.0, "working_gb": 1.5, "fp32_working_gb": 0.76,
                              "config": ("Dinov2Model", dict(_DINOV2, hidden_size=1024, num_hidden_layers=24,
                                                             num_attention_heads=16)),
                              "evidence": "to verify"},
    "facebook/dinov2-giant": {"kind": "vision", "parameters": 1_136_480_768, "width": 1536,
                              "loaded": 2.0, "working_gb": 2.5,
                              "config": ("Dinov2Model", dict(_DINOV2, hidden_size=1536, num_hidden_layers=40,
                                                             num_attention_heads=24, use_swiglu_ffn=True)),
                              "evidence": "to verify"},
    # Whisper's encoder: large-v3-turbo's is large-v3's (32 layers at 1,280), the largest
    # Whisper has, so the hearing sense is already at its family's top. Measured in fp32:
    # a shard of 16 two-second windows through the encoder; and, as the recogniser, a 30 s
    # window transcribed to its longest (444 new tokens, the scores kept as world/asr_host.py
    # asks for them), with its four decoder layers.
    "openai/whisper-large-v3-turbo": {"kind": "hearing", "parameters": 636_968_960, "width": 1280,
                                      "whole": 808_878_080, "loaded": 2.0, "working_gb": 0.5,
                                      "fp32_working_gb": 0.14, "fp32_whole_working_gb": 0.47,
                                      "config": ("WhisperForConditionalGeneration",
                                                 dict(_WHISPER, decoder_layers=4)),
                                      "evidence": "project"},
    # WavLM Base+ with its x-vector head, 1,211 VoxCeleb1 speakers in its classifier.
    # Measured in fp32: one 20 s utterance (its max_seconds).
    "microsoft/wavlm-base-plus-sv": {"kind": "speaker", "parameters": 101_112_153, "width": 512,
                                     "loaded": 2.0, "working_gb": 0.2, "fp32_working_gb": 0.34,
                                     "config": ("WavLMForXVector", {
                                         "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
                                         "intermediate_size": 3072, "use_weighted_layer_sum": True,
                                         "tdnn_dim": (512, 512, 512, 512, 1500), "tdnn_kernel": (5, 3, 3, 1, 1),
                                         "tdnn_dilation": (1, 2, 3, 1, 1), "xvector_output_dim": 512,
                                         "num_labels": 1211}),
                                     "evidence": "project"},
    # The speech recogniser (world/asr_host.py): Whisper whole, its full decoder (32 layers).
    # In fp32: turbo's measured 0.47 GB, and the exact caches of the 28 decoder layers more
    # (cross-attention over 1,500 positions and self-attention over 448, 20 MB a layer).
    "openai/whisper-large-v3": {"kind": "asr", "parameters": 636_968_960, "whole": 1_543_490_560,
                                "loaded": 2.0, "working_gb": 1.5, "fp32_whole_working_gb": 1.03,
                                "config": ("WhisperForConditionalGeneration", dict(_WHISPER, decoder_layers=32)),
                                "evidence": "to verify"},
}
#: The speech recogniser's uploads transcribed at once (``world/asr_host.py``, MAX_UPLOADS):
#: an fp32 plan counts its measured working memory this many times.
ASR_AT_ONCE = 4

#: The household's small models (``world/people_host.py`` asks each person's "mind": an
#: OpenAI-compatible endpoint, llama.cpp's server or Ollama, never a model of its own):
#: Qwen3-1.7B in llama.cpp's Q4_K_M, the model ``world/household.json`` and docs/setup.md
#: name, for the household's four people, each a 4,096-token slot of one server
#: (``-c 16384 -np 4``). ``parameters`` counted from ``config`` as the frozen models are;
#: ``bits_per_weight``: Q4_K_M's average, from llama.cpp's own table (Llama 3.1 8B, 8.03B
#: parameters, is 4.9 GB in Q4_K_M); ``kv_bytes_per_token``: its fp16 cache, exact from the
#: shape (28 layers x keys and values x 8 heads x 128 x 2 bytes); ``compute_gb``: llama.cpp's
#: compute buffers (an estimate).
HOUSEHOLD = {"model": "Qwen/Qwen3-1.7B", "parameters": 1_720_574_976, "bits_per_weight": 4.88,
             "kv_bytes_per_token": 28 * 2 * 8 * 128 * 2, "people": 4, "context": 4096, "compute_gb": 0.5,
             "config": ("Qwen3ForCausalLM", {"hidden_size": 2048, "intermediate_size": 6144,
                                             "num_hidden_layers": 28, "num_attention_heads": 16,
                                             "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936,
                                             "tie_word_embeddings": True}),
             "evidence": "to verify"}

# ------------------------------------------------------------------ the advisor
#: The being's advisor (docs/advisor.md, brain/agency/advisor.py): a large open model at home that
#: the being asks a question when its own policy chooses to consult, and whose answer it hears
#: as the advisor's words. It runs under llama.cpp's own server, on the CPU of the machine that
#: holds the brain in its RAM, from a GGUF that ``./hbp fetch`` makes once from the maker's own
#: safetensors with llama.cpp's own converter and quantizer (``ADVISOR_RUNTIME``).
#:
#: ``shape``: the text model's shape from each repository's config.json (``text_config``, read on
#: Hugging Face in December 2026 at ``revision``); ``architecture``: the config's
#: ``architectures``, which llama.cpp's converter registers (conversion/qwen.py at ``release``:
#: ``Qwen3_5MoeForConditionalGeneration`` -> ``qwen35moe``, ``Qwen3_5ForConditionalGeneration`` ->
#: ``qwen35``); ``download_gb``: the repository's files as its file list gives them (the
#: vision tower and the multi-token-prediction layer included: the converter leaves both out of
#: the text model, ``--no-mtp``). Counts are exact from the shape (``advisor_counts``); the
#: parameters it holds agree with the repository's own count, its vision tower and MTP layer aside.
#: Every layer is Qwen3.5's hybrid: three of each four Gated DeltaNet (linear attention, a fixed
#: recurrent state per conversation), the fourth gated full attention (the only one with a
#: key-value cache).
ADVISOR_MODELS: Dict[str, dict] = {
    "Qwen/Qwen3.5-35B-A3B": {
        "kind": "moe", "architecture": "Qwen3_5MoeForConditionalGeneration", "gguf": "qwen35moe",
        "revision": "2508b2437e382c605eb0fc52b83f5545960f6b4a", "licence": "apache-2.0", "download_gb": 71.9,
        "shape": {"hidden_size": 2048, "num_hidden_layers": 40, "full_attention_interval": 4,
                  "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
                  "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
                  "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_experts": 256,
                  "num_experts_per_tok": 8, "moe_intermediate_size": 512,
                  "shared_expert_intermediate_size": 512, "vocab_size": QWEN_VOCAB,
                  "tie_word_embeddings": False}},
    "Qwen/Qwen3.5-27B": {
        "kind": "dense", "architecture": "Qwen3_5ForConditionalGeneration", "gguf": "qwen35",
        "revision": "81a287ca484a5e71148f5beb7f367bb5286d70f9", "licence": "apache-2.0", "download_gb": 55.6,
        "shape": {"hidden_size": 5120, "num_hidden_layers": 64, "full_attention_interval": 4,
                  "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
                  "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128,
                  "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "intermediate_size": 17408,
                  "vocab_size": QWEN_VOCAB, "tie_word_embeddings": False}},
}
#: The advisor chosen: the mixture of experts, ~35B parameters of knowledge of which ~3B work
#: on each token, so a CPU reads a tenth of what the dense 27B would make it read per token
#: (``brain/growth/speed.py`` ``advisor_speed``: ~9x faster on the owner's PC). Change it here,
#: then ``./hbp fetch`` (docs/advisor.md, "Changing the model").
ADVISOR = "Qwen/Qwen3.5-35B-A3B"
#: llama.cpp's 4-bit k-quant, and its average bits a weight (its own table: Llama 3.1 8B,
#: 8.03B parameters, is 4.9 GB in Q4_K_M; as ``HOUSEHOLD``).
ADVISOR_QUANT = "Q4_K_M"
ADVISOR_BITS = 4.88
#: One conversation slot of 8,192 tokens: a question and its answer are a few hundred.
ADVISOR_CONTEXT = 8192
ADVISOR_SLOTS = 1
#: llama.cpp's compute buffers for a 512-token batch (an estimate) and the server's own process.
ADVISOR_COMPUTE_GB = 1.0
#: The port its server listens on, on the advisor's own network (deploy/compose.yaml).
ADVISOR_PORT = 8090
#: Where ``./hbp fetch`` keeps its GGUF and the manifest that says how it was made, in the
#: models volume (read-only to everything that uses it).
ADVISOR_DIR = "/srv/hbp/models/advisor"
#: llama.cpp, from its makers only (github.com/ggml-org/llama.cpp, its images on ghcr.io/ggml-org),
#: pinned: the newest release whose images were published when this was written (``release``;
#: its source was read to see Qwen3.5 supported: the converter's ``Qwen3_5MoeTextModel``,
#: ``src/models/qwen35moe.cpp``), each image by its versioned tag and its digest. ``server``:
#: llama-server alone, for the CPU (built with every x86 CPU variant, AVX alone among them);
#: ``server-cuda``: the same with CUDA 12 (code for Pascal), for layers on a card; ``full``: its
#: converter, quantizer, llama-bench and llama-completion, for ``./hbp fetch`` and ``--measure``.
ADVISOR_RUNTIME: Dict[str, object] = {
    "release": "b13719",
    "source": "https://github.com/ggml-org/llama.cpp",
    "images": {
        "server": "ghcr.io/ggml-org/llama.cpp:server-b13719"
                  "@sha256:39d531ef01cf30b251ab62fcab590bd8476e8a47f03f371ac6b0830859759365",
        "server-cuda": "ghcr.io/ggml-org/llama.cpp:server-cuda-b13719"
                       "@sha256:06dc57316cfadf981ea168cc95758600125ec78b33ee6fe7617889b843daf809",
        "full": "ghcr.io/ggml-org/llama.cpp:full-b13719"
                "@sha256:d99dc226897d26b9aaae291b8e9c06503def9176592dd0dd9104f4cc3950967d",
        "full-cuda": "ghcr.io/ggml-org/llama.cpp:full-cuda-b13719"
                     "@sha256:791ae90666f8f02906e604782d519627770d0be32cf954c40fa3dff4f64e54c5",
    },
}


def advisor_counts(name: str = ADVISOR) -> Dict[str, int]:
    """Exact counts for advisor ``name`` from its shape (``ADVISOR_MODELS``): ``total``, the
    parameters of its text model as llama.cpp converts it (no vision tower, no MTP layer);
    ``active``, those that work on each token (every attention and DeltaNet weight, the experts
    a token is routed to and the shared expert, the router, the output layer: the embedding is
    a lookup); ``experts``, the routed experts' parameters (what ``--cpu-moe`` keeps in RAM);
    ``kv_bytes_per_token``, the fp16 key-value cache of its full-attention layers;
    ``state_bytes_per_slot``, the DeltaNet layers' fixed recurrent and convolution state (fp32)."""
    info = ADVISOR_MODELS[name]
    s = info["shape"]
    h, layers = s["hidden_size"], s["num_hidden_layers"]
    full = layers // s["full_attention_interval"]
    linear = layers - full
    heads, kv, hd = s["num_attention_heads"], s["num_key_value_heads"], s["head_dim"]
    keys = s["linear_key_head_dim"] * s["linear_num_key_heads"]
    values = s["linear_value_head_dim"] * s["linear_num_value_heads"]
    conv = 2 * keys + values
    # Gated attention: the query projection also gives the output gate (twice the heads' width).
    attention = h * heads * hd * 2 + 2 * h * kv * hd + heads * hd * h + 2 * hd
    deltanet = (h * conv + h * values + 2 * h * s["linear_num_value_heads"] + conv * s["linear_conv_kernel_dim"]
                + 2 * s["linear_num_value_heads"] + s["linear_value_head_dim"] + values * h)
    if info["kind"] == "moe":
        expert = 3 * h * s["moe_intermediate_size"]
        shared = 3 * h * s["shared_expert_intermediate_size"] + h       # and its gate
        router = h * s["num_experts"]
        mlp = s["num_experts"] * expert + shared + router
        mlp_active = s["num_experts_per_tok"] * expert + shared + router
        experts = layers * s["num_experts"] * expert
    else:
        mlp = mlp_active = 3 * h * s["intermediate_size"]
        experts = 0
    vocab = s["vocab_size"] * h
    total = full * (attention + mlp + 2 * h) + linear * (deltanet + mlp + 2 * h) + h + vocab * (
        1 if s.get("tie_word_embeddings") else 2)
    active = full * attention + linear * deltanet + layers * mlp_active + vocab
    state = linear * (conv * (s["linear_conv_kernel_dim"] - 1) * 4
                      + s["linear_num_value_heads"] * s["linear_key_head_dim"] * s["linear_value_head_dim"] * 4)
    return {"total": total, "active": active, "experts": experts,
            "kv_bytes_per_token": full * 2 * kv * hd * 2, "state_bytes_per_slot": state}


def advisor_gguf_gb(name: str = ADVISOR, bits: float = ADVISOR_BITS) -> float:
    """The advisor's GGUF on disk, GB: its text model at ``bits`` a weight (Q4_K_M's average)."""
    return advisor_counts(name)["total"] * bits / 8 / GB


def advisor_gb(name: str = ADVISOR, context: int = ADVISOR_CONTEXT, slots: int = ADVISOR_SLOTS,
               bits: float = ADVISOR_BITS) -> float:
    """What the advisor's server holds in RAM, GB: its weights at ``bits`` a weight, a
    ``context``-token key-value cache and the DeltaNet state for each of ``slots``
    conversations, and its compute buffers (``ADVISOR_COMPUTE_GB``)."""
    counts = advisor_counts(name)
    cache = slots * (context * counts["kv_bytes_per_token"] + counts["state_bytes_per_slot"])
    return advisor_gguf_gb(name, bits) + cache / GB + ADVISOR_COMPUTE_GB


def advisor_card_gb(name: str = ADVISOR, context: int = ADVISOR_CONTEXT, slots: int = ADVISOR_SLOTS,
                    bits: float = ADVISOR_BITS) -> float:
    """What a card holds of the advisor with its layers there and its routed experts kept in RAM
    (llama.cpp's ``--cpu-moe``), GB: every weight but the experts', the caches, compute buffers and
    a CUDA context. For a dense model, the whole model (it has no experts to leave behind)."""
    counts = advisor_counts(name)
    weights = (counts["total"] - counts["experts"]) * bits / 8 / GB
    cache = slots * (context * counts["kv_bytes_per_token"] + counts["state_bytes_per_slot"])
    return weights + cache / GB + ADVISOR_COMPUTE_GB + CUDA_CONTEXT_GB


def advisor_file(name: str = ADVISOR, quant: str = ADVISOR_QUANT) -> str:
    """The advisor's GGUF's file name in ``ADVISOR_DIR``: ``Qwen3.5-35B-A3B-Q4_K_M.gguf``."""
    return f"{name.split('/')[-1]}-{quant}.gguf"


def advisor_threads(cores: int) -> int:
    """Threads the advisor's server computes with on a machine of ``cores`` physical cores: half
    of them, two to eight, so the brain's moments keep the rest (its container also has a
    quarter of the life's CPU weight when both want the CPU: deploy/compose.yaml)."""
    return max(2, min(8, int(cores or 4) // 2))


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


def frozen_gb(name: str, whole: bool = False, precision: str = "fp16", at_once: int = 1) -> float:
    """What a frozen model holds where it runs, in GB: its weights at ``precision`` ("fp16"
    or "fp32") plus the working memory of ``at_once`` requests. ``whole``: the whole model
    (the recogniser's Whisper, decoder included), not only the encoder a sense reads. In
    fp16 the working memory is the estimated allowance; in fp32 the measured figure (twice
    the fp16 allowance for a model not measured)."""
    info = FROZEN.get(name)
    if info is None:
        return 0.0
    count = info.get("whole", info["parameters"]) if whole else info["parameters"]
    if precision == "fp32":
        measured = info.get("fp32_whole_working_gb" if whole else "fp32_working_gb")
        working = measured if measured is not None else 2.0 * info["working_gb"]
        return count * 4.0 / GB + working * at_once
    return count * info["loaded"] / GB + info["working_gb"] * at_once


def household_gb(people: Optional[int] = None, context: Optional[int] = None) -> float:
    """What one llama.cpp server holds on a card for the household's models (``HOUSEHOLD``),
    in GB: the weights in Q4_K_M, a ``context``-token cache for each of ``people``, and its
    compute buffers (its CUDA context is counted apart)."""
    people = HOUSEHOLD["people"] if people is None else people
    context = HOUSEHOLD["context"] if context is None else context
    weights = HOUSEHOLD["parameters"] * HOUSEHOLD["bits_per_weight"] / 8 / GB
    return weights + people * context * HOUSEHOLD["kv_bytes_per_token"] / GB + HOUSEHOLD["compute_gb"]


def _teachers():
    """``brain/teachers.py`` (the family, read on the hub): imported, or read beside this file where
    ``./hbp`` loads this one alone (both need the standard library only)."""
    try:
        from . import teachers
        return teachers
    except ImportError:
        import importlib.util
        import sys
        from pathlib import Path

        known = sys.modules.get("hbp_brain_teachers")
        if known is not None:
            return known
        spec = importlib.util.spec_from_file_location("hbp_brain_teachers", Path(__file__).with_name("teachers.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules["hbp_brain_teachers"] = module
        spec.loader.exec_module(module)
        return module


def teacher_gb(name: str, quantize: str = "4bit") -> float:
    """The teacher's weights at its quantization plus one request's working memory: for a model of
    the family, counted from its published shape (``brain/teachers.py``, ``resident_gb``: its
    embeddings and output layer stay in bf16 under 4-bit, so the 9B is ~10.6 GB, not the ~9.3 GB
    0.7 bytes a parameter gave); otherwise from ``TEACHERS``."""
    family = _teachers()
    chosen = family.member(name)
    if chosen is not None:
        return family.resident_gb(chosen, quantize)
    info = TEACHERS.get(name)
    if info is None:
        return 0.0
    return info["parameters"] * TEACHER_BYTES.get(quantize, 2.0) / GB + TEACHER_WORKING_GB


def card_teacher(card: str, hosts: Optional[Sequence[str]] = None, world: Optional[bool] = None) -> str:
    """The teacher a card serves: the largest of the family that fits beside everything else its
    plan holds, with the card's headroom kept (``teachers.largest_teacher``), or "" when none does;
    the plan's own teacher when it names one that fits."""
    largest_teacher = _teachers().largest_teacher
    plan = GPU_PCS[card]
    beside = sum(gb for part, gb, _ in card_plan(card, [h for h in (hosts or plan["hosts"]) if h != "teacher"],
                                                 world) if part != "teacher") + CUDA_CONTEXT_GB
    chosen = largest_teacher(float(plan["memory_gb"]), beside, plan.get("teacher_quantize", "4bit"),
                             headroom=CARD_HEADROOM)
    named = plan.get("teacher") or ""
    if named and chosen is not None and teacher_gb(named) <= teacher_gb(chosen.name):
        return named
    return chosen.name if chosen is not None else ""


# ------------------------------------------------------------------ what a card can run
#: NVIDIA's architectures by the first compute capability of each (NVIDIA's table of CUDA
#: GPUs): a card is the newest one at or below its own capability (8.7, Jetson Orin, is
#: Ampere; 12.1, the Spark's GB10, Blackwell).
ARCHITECTURES: Tuple[Tuple[Capability, str], ...] = (
    ((3, 0), "Kepler"), ((5, 0), "Maxwell"), ((6, 0), "Pascal"), ((7, 0), "Volta"), ((7, 5), "Turing"),
    ((8, 0), "Ampere"), ((8, 9), "Ada"), ((9, 0), "Hopper"), ((10, 0), "Blackwell"))

#: The images a GPU machine's Python parts run from (deploy/container/Dockerfile, built by
#: ``./hbp build`` as ``hbp:TAG``), and the CUDA architectures their PyTorch carries code for
#: (amd64; the Spark's arm64 wheels have their own list). ``torch``: what pip installs;
#: ``index``: where from ("" is PyPI); ``driver``: the NVIDIA driver the card's machine needs.
#:
#: * ``gpu``, the main image: PyPI's newest torch, CUDA 13.2. Its list was read where this was
#:   written from torch 2.16.0+cu132 itself (``torch._C._cuda_getArchFlags()``: sm_75 sm_80
#:   sm_86 sm_90 sm_100 sm_120). CUDA 13 has no code for cards older than Turing at all, so
#:   no later torch of it will run on one either.
#: * ``pascal``, the helpers' image for older cards: torch 2.7.1 from PyPI, whose Linux
#:   x86_64 wheels are PyTorch's CUDA 12.6 build (it requires nvidia-cuda-runtime-cu12
#:   12.6.77, PyPI's metadata says) with a cp313 wheel for the images' Python 3.13. Its list
#:   was read from the official wheel itself without downloading it: one file,
#:   ``torch/include/ATen/cuda/CUDAConfig.h`` (its ``NVCC_FLAGS_EXTRA``), fetched from
#:   files.pythonhosted.org by HTTP range requests: compute_50/sm_50, 60, 70, 75, 80, 86,
#:   90. The newest torch on PyPI with Pascal code: 2.8.0 is CUDA 12.8 and starts at sm_70,
#:   2.11 and later are CUDA 13. (PyTorch's own build tables say its cu126 wheels on
#:   download.pytorch.org kept sm_50 and sm_60 up to 2.14.1, and 2.15 has none; that index
#:   was not reachable from here, so the image takes the one that was read.) A card of 6.1
#:   runs sm_60's code: CUDA runs code built for X.y on any X.z with z >= y.
IMAGES: Dict[str, dict] = {
    "gpu": {"torch": "torch", "index": "", "cuda": "13.2",
            "arches": ((7, 5), (8, 0), (8, 6), (9, 0), (10, 0), (12, 0)),
            "driver": "one that runs CUDA 13.2 (580 or newer)"},
    "pascal": {"torch": "torch==2.7.1", "index": "", "cuda": "12.6",
               "arches": ((5, 0), (6, 0), (7, 0), (7, 5), (8, 0), (8, 6), (9, 0)),
               "driver": "525.60.13 or newer (CUDA 12's minor-version compatibility), within NVIDIA's "
                         "580 branch, which NVIDIA has said is the last to support Pascal"},
}

#: Cards whose fp16 arithmetic is at least as fast as their fp32: 5.3 (Jetson TX1), 6.0
#: (Tesla P100), 6.2 (Jetson TX2), and Volta (7.0) and newer. Other Maxwell and Pascal cards
#: (GeForce GTX 9xx and 10xx) run fp16 at 1/64 of fp32 (the throughput table of NVIDIA's
#: CUDA programming guide; not measured here): they run the helpers in fp32.
FAST_FP16: Tuple[Capability, ...] = ((5, 3), (6, 0), (6, 2))

#: What each role needs of a card: the oldest capability it runs on, and why. The inference
#: roles run on any card an image runs on; the teacher needs the main image (and its 4-bit
#: weights bitsandbytes'), and so does a region host training a sense (``train``); the core and
#: the life train the brain in bf16 (Ampere or newer).
ROLE_NEEDS: Dict[str, Tuple[Capability, str]] = {
    "features": ((5, 0), "the oldest the images' PyTorch runs on"),
    "asr": ((5, 0), "the oldest the images' PyTorch runs on"),
    "people": ((5, 0), "llama.cpp's CUDA 12 server image carries code for 5.0 and newer"),
    "advisor": ((5, 0), "llama.cpp's CUDA 12 server image carries code for 5.0 and newer"),
    "teacher": ((7, 5), "it runs from the main image, whose PyTorch (CUDA 13.2) has code for 7.5 and newer only"),
    "train": ((7, 5), "training runs from the main image, whose PyTorch (CUDA 13.2) has code for 7.5 and newer only"),
    "core": ((8, 0), "it trains the brain's layers in bf16, which needs Ampere (8.0) or newer"),
    "life": ((8, 0), "it trains the brain in bf16, which needs Ampere (8.0) or newer"),
}
#: ``./hbp add``'s names for the same roles.
ROLE_ALIASES = {"encoders": "features"}
#: Each role in words, for a refusal.
ROLE_WORDS = {"features": "a feature host (the frozen senses)", "asr": "the speech recogniser",
              "people": "a server of the household's models", "advisor": "the advisor's layers",
              "teacher": "the teacher", "core": "a core shard",
              "life": "the life", "train": "training a sense"}
#: The roles a card serves inference only for: what a card that cannot train is for.
HELPER_ROLES = ("features", "asr", "people")


def parse_capability(value: Union[str, Sequence[int], None]) -> Optional[Capability]:
    """A compute capability from what nvidia-smi or torch says ("6.1", (6, 1)); None when it
    is not one ("[N/A]", "", None)."""
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        return (int(value[0]), int(value[1])) if len(value) == 2 else None
    major, _, minor = str(value).strip().partition(".")
    try:
        return int(major), int(minor or 0)
    except ValueError:
        return None


def architecture(capability: Capability) -> str:
    """The architecture of a card of this compute capability ("Pascal" for 6.1); "" for one
    older than Kepler."""
    name = ""
    for first, called in ARCHITECTURES:
        if tuple(capability) >= first:
            name = called
    return name


def describe_card(capability: Capability) -> str:
    """A card's architecture and capability in words: "Pascal (6.1)"."""
    return f"{architecture(capability) or 'an older architecture'} ({capability[0]}.{capability[1]})"


def runs(image: str, capability: Capability) -> bool:
    """Whether ``image``'s PyTorch has code a card of this capability runs: code built for
    X.y runs on X.z for any z >= y (CUDA's binary compatibility), never across a major."""
    return any(major == capability[0] and minor <= capability[1] for major, minor in IMAGES[image]["arches"])


def image_for(capability: Capability) -> str:
    """The image a card of this capability runs: "gpu" (the main image) where it can, else
    "pascal" (the helpers' image), else "" (no image here runs on it)."""
    for image in ("gpu", "pascal"):
        if runs(image, capability):
            return image
    return ""


def has_bf16(capability: Capability) -> bool:
    """Whether the card computes in bf16 itself (Ampere, 8.0, and newer)."""
    return tuple(capability) >= (8, 0)


def inference_precision(capability: Capability) -> str:
    """The precision a frozen model runs in on a card of this capability: "fp16" where the
    card's fp16 is fast (``FAST_FP16``, and 7.0 and newer), "fp32" where it is slow."""
    return "fp16" if tuple(capability) >= (7, 0) or tuple(capability) in FAST_FP16 else "fp32"


def host_dtype(device):
    """The torch dtype a frozen model runs in on ``device`` (a torch device or its name):
    fp32 on the CPU, and on a GPU whose fp16 is slow (``inference_precision``); fp16 on any
    other GPU. Imports torch: for the hosts, never for ``./hbp``."""
    import torch

    device = torch.device(device)
    if device.type != "cuda":
        return torch.float32
    fast = inference_precision(torch.cuda.get_device_capability(device)) == "fp16"
    return torch.float16 if fast else torch.float32


def refusal(role: str, capability: Optional[Capability]) -> str:
    """Why a card of this compute capability cannot run ``role`` (a key of ``ROLE_NEEDS``, or
    ``./hbp add``'s name for one): "the teacher needs Turing or newer: this card is Pascal
    (6.1); it runs from the main image, ...". "" when it can, when the role asks nothing of
    the card, or when the capability is not known (nothing is refused for want of it)."""
    role = ROLE_ALIASES.get(role, role)
    if capability is None or role not in ROLE_NEEDS:
        return ""
    capability = (int(capability[0]), int(capability[1]))
    need, why = ROLE_NEEDS[role]
    if role in ("features", "asr"):
        able = bool(image_for(capability))
    elif role in ("people", "advisor"):
        able = capability >= need
    else:                       # the teacher, training, the core and the life: the main image
        able = runs("gpu", capability) and capability >= need
    if able:
        return ""
    return f"{ROLE_WORDS[role]} needs {architecture(need)} or newer: this card is {describe_card(capability)}; {why}"


def card_abilities(capability: Capability, memory_gb: Optional[float] = None) -> dict:
    """What a card of this compute capability (and memory, in GB, when known) can do here:
    its ``architecture``, the ``image`` it runs, whether it ``trains``, its inference
    ``precision``, whether it has ``bf16``, the ``roles`` it may run and why it may not run
    the others (``refused``), and the GPU PC ``card`` plan it follows."""
    capability = (int(capability[0]), int(capability[1]))
    refused = {role: refusal(role, capability) for role in ROLE_NEEDS if role not in ("life", "train")}
    return {"capability": capability, "architecture": architecture(capability), "image": image_for(capability),
            "trains": runs("gpu", capability), "bf16": has_bf16(capability),
            "precision": inference_precision(capability),
            "roles": [role for role, why in refused.items() if not why],
            "refused": {role: why for role, why in refused.items() if why},
            "card": card_for(memory_gb, capability) if memory_gb else ""}


# ------------------------------------------------------------------ the GPU PCs
#: What each GPU PC serves, by the memory of its card (and, for an older card, its
#: architecture). ``hosts``: the GPU containers of ``./hbp setup gpu`` it runs (features: the
#: frozen senses and the speaker model; teacher; asr: the speech recogniser), by default;
#: ``world``: it is also the world PC; ``image``: the image it runs (``IMAGES``, "gpu" when
#: not said); ``precision``: what its frozen models run in ("fp16" when not said);
#: ``capability``: the card the plan is for, when it is for one architecture only.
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
#: * ``8gb-pascal``: a helper with an 8 GB card older than Turing (a GeForce GTX 1080, 6.1):
#:   inference only, in fp32, from the Pascal helpers' image. One helper role a card: the
#:   senses at ``spark-max``'s size (DINOv2-L, Whisper's encoder, the speaker model: 6.0 GB),
#:   or the speech recogniser (Whisper turbo whole, four uploads at once: 5.7 GB; large-v3
#:   whole would be 7.8 GB for one upload, over the card), or the household's small models
#:   (``people``: 4.0 GB, under llama.cpp's server rather than an image of this project).
#:   Two of them together are over the card. Never the teacher or a core shard.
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
    "8gb-pascal": {"memory_gb": 8.0, "hosts": ("features",), "world": False, "image": "pascal",
                   "precision": "fp32", "capability": (6, 1),
                   "teacher": "", "vision": "facebook/dinov2-large", "hearing": "openai/whisper-large-v3-turbo",
                   "speaker": "microsoft/wavlm-base-plus-sv", "asr": "openai/whisper-large-v3-turbo",
                   "serves": "one helper role, inference only in fp32: the frozen senses, the speech "
                             "recogniser (Whisper turbo) or the household's small models"},
}
#: The plan for a card the main image cannot run (``card_for``).
HELPER_CARD = "8gb-pascal"
#: A card keeps this share free: its CUDA allocator's slack, a desktop if one is drawn.
CARD_HEADROOM = 0.10
#: The GPU hosts ``./hbp setup gpu`` runs as containers (``people`` is llama.cpp's server,
#: which ``card_plan`` counts too).
HOSTS = ("features", "teacher", "asr")
#: The Spark preset each card's plan serves (the senses' encoders are the brain's choice).
PRESET_FOR_CARD = {"32gb": "spark-max", "16gb": "spark-max", "12gb": "spark-donor", "8gb-pascal": "spark-max"}


def card_plan(card: str, hosts: Optional[Sequence[str]] = None,
              world: Optional[bool] = None) -> List[Tuple[str, float, str]]:
    """``(part, GB, what)`` for each thing a GPU PC holds on its card, in its plan's
    precision (estimates in fp16; in fp32 the measured working memory, the recogniser's for
    ``ASR_AT_ONCE`` uploads). ``hosts`` may name ``people``: the household's models under
    llama.cpp's server."""
    plan = GPU_PCS[card]
    hosts = tuple(plan["hosts"] if hosts is None else hosts)
    world = plan["world"] if world is None else world
    precision = plan.get("precision", "fp16")
    parts: List[Tuple[str, float, str]] = []
    if "features" in hosts:
        for key in ("vision", "hearing", "speaker"):
            name = plan.get(key) or GPU_PCS["12gb"][key]
            parts.append((f"{key} encoder", frozen_gb(name, precision=precision), f"{name} ({precision})"))
        parts.append(("feature host's CUDA context", CUDA_CONTEXT_GB, "one process"))
    if "teacher" in hosts:
        name = card_teacher(card, hosts, world) or plan.get("teacher") or GPU_PCS["12gb"]["teacher"]
        quantize = plan.get("teacher_quantize", "4bit")
        parts.append(("teacher", teacher_gb(name, quantize),
                      f"{name} ({quantize}), one 4,096-token row at a time"))
        parts.append(("teacher's CUDA context", CUDA_CONTEXT_GB, "one process"))
    if "asr" in hosts:
        name = plan.get("asr") or GPU_PCS["12gb"]["asr"]
        # The fp16 plans' allowance is for one upload (an estimate); an fp32 plan counts the
        # measured figure for every upload the host takes at once.
        at_once = ASR_AT_ONCE if precision == "fp32" else 1
        parts.append(("speech recogniser", frozen_gb(name, whole=True, precision=precision, at_once=at_once),
                      f"{name} whole ({precision})" + (f", {at_once} uploads at once" if at_once > 1 else "")))
        parts.append(("recogniser's CUDA context", CUDA_CONTEXT_GB, "one process"))
    if "people" in hosts:
        parts.append(("the household's models", household_gb(),
                      f"{HOUSEHOLD['model']} (Q4_K_M) under llama.cpp's server, {HOUSEHOLD['people']} people x "
                      f"{HOUSEHOLD['context']:,} tokens"))
        parts.append(("llama.cpp's CUDA context", CUDA_CONTEXT_GB, "one process"))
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


def card_for(memory_gb: float, capability: Optional[Capability] = None) -> str:
    """The plan for a card of this much memory (GB as its driver reports it) and, when known,
    this compute capability: ``HELPER_CARD`` for a card the main image cannot run but the
    helpers' image can, "" for one neither runs on."""
    if capability is not None:
        image = image_for((int(capability[0]), int(capability[1])))
        if image != "gpu":
            return HELPER_CARD if image else ""
    for name in ("32gb", "16gb", "12gb"):
        if memory_gb >= 0.9 * GPU_PCS[name]["memory_gb"]:
            return name
    return "12gb"


def plan_capability(card: str) -> Optional[Capability]:
    """The compute capability a card plan is for, when it is for one architecture only (the
    helpers' plan: Pascal, 6.1); None for the plans any card of the main image may follow."""
    return GPU_PCS.get(card, {}).get("capability")


def teacher_args(card: str) -> str:
    """The teacher worker's default options on this card (deploy/container/entry.sh)."""
    model = card_teacher(card) or GPU_PCS[card].get("teacher") or GPU_PCS["12gb"]["teacher"]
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
