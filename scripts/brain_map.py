"""The brain's map, read from the code: every region, its layers and matrices, and how they connect.

    python scripts/brain_map.py --preset spark-donor --out docs/img/          # the map in docs/brain-map.md
    python scripts/brain_map.py --preset spark-max --out /tmp/map/ --png      # another preset, and PNGs
    python scripts/brain_map.py --preset tiny --out /tmp/map/ --json-only     # the tests' brain

Nothing here is drawn by hand. The map is measured from the model the code builds, in two
ways, and written as one JSON file that the pictures are drawn from
(``scripts/brain_map_draw.py``):

**What each region holds.** The preset's brain is built on the **meta device** (shapes
only, no memory, as ``brain.hardware.meta_counts`` counts it) and every module is walked:
each layer stack with its type, depth, width, heads and key/value heads, head size,
feed-forward width, norm and positions; one block's matrices in full, then "x N"; the
embeddings and heads; and every parameter counted once (the shared lexicon is one table)
and sorted three ways:

* **grown** — trained here, from the life, starting from random;
* **inherited** — the donor's layers copied in when a new life begins
  (``brain/regions/donor.py``: ``graft``): trained from then on like the rest;
* **frozen** — borrowed and never trained. None of these is in the brain: the senses'
  encoders, the speaker model and the teacher run on the GPU PCs (``brain/machines.py``).

**How the regions connect.** A brain's forward pass is run with every tensor's
*provenance* tracked (a ``TorchFunctionMode`` that carries, through every operation, which
region last produced the tensor), and every entry into a region — a method of the region
or a call to one of its modules from outside it — records where each tensor it receives
came from. The pass is a life's moment as ``Brain.moment`` runs it, all regions at once,
twice (so what a moment hands the next is seen: memory, the narrative, the felt state, the
last prediction, the efference copy), with the policy and the outputs: the motor
cortex's action, the cerebellum's efference model, Broca's words, the event boundary,
the episode written to the store and the narrative's step.

It is run twice: on a **tiny brain on the CPU** (real numbers through real code: the
tests' check that the map is what the code does), and on the **preset's brain on the meta
device at full size** — the same code with the preset's dimensions, so every shape on the
map is the one the preset computes, not one scaled by hand. The two runs must record the
same connections; the map says so (``check``).

The few things a meta tensor cannot do are answered for it, and listed in the map
(``meta_answers``): a number read from one is 1 (the language gate is open), a yes/no is no
(no padding row is empty, no utterance has ended), ``unique`` of the decoded-frame indices
returns them as they are (they are already distinct), and the log-mel, which has no
weights, is measured on the CPU from a silent window of the same length.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import inspect
import json
import math
import sys
import time
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                                       # noqa: E402
import torch.nn as nn                                              # noqa: E402
from torch.overrides import TorchFunctionMode                      # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode         # noqa: E402

#: The presets the map is made for. ``tiny`` is the tests' brain: every code path of the
#: Spark presets (borrowed senses, an inherited hybrid language stack, a body, bonds), at a
#: size the CPU runs in a second.
PRESETS = ("spark-donor", "spark-max", "tiny")
#: What the life's brain is made with: every sense and a body (``docs/architecture.md``'s
#: ``run_life.py --modalities text,hearing,vision,scene``; ``tests/test_sizing.py``'s
#: ``new_life``).
LIFE_MODALITIES = "text,hearing,vision,scene"
#: Rows in the traced batch. Three, so a leading 3 is the batch and nothing else: no
#: dimension of the tiny brain that leads a tensor is 3.
BATCH = 3
#: Up to three life-memory tokens a moment: the person it is with and two recalled moments
#: (``brain/memory/recollection.py``: ``LifeMemory.workspace``).
REMEMBERED = 3
#: Tokens Broca writes in the traced moment (shapes only: one token's logits is enough).
SPOKEN = 2

# --------------------------------------------------------------------------- the tiny brain
#: The tiny donor: Qwen3.5's hybrid block types at toy widths, 8 layers in its 3:1 pattern.
TINY_DONOR = {"hidden": 48, "intermediate": 80, "heads": 2, "kv_heads": 1, "head_dim": 16,
              "rotary_dim": 4, "rope_theta": 10_000_000.0, "eps": 1e-6, "attention_bias": False,
              "linear_k_heads": 2, "linear_v_heads": 4, "linear_k_dim": 8, "linear_v_dim": 6,
              "conv_kernel": 4}
TINY_DEPTH = 8
TINY_VOCAB = 101
TINY_TOKENIZER = "hf:brain-map/tiny"
TINY = {
    "modalities": LIFE_MODALITIES, "senses": "pretrained",
    "vision_encoder": "stand-in:24", "hearing_encoder": "stand-in:20",
    "image_size": 56, "video_frames": 4, "decode_frames": 2, "num_object_slots": 7,
    "slot_iterations": 2, "identity_dim": 10, "model_dim": 48, "memory_dim": 40,
    "transformer_heads": 4, "transformer_layers": 3, "text_encoder_layers": 2,
    "temporal_encoder_layers": 1, "borrowed_hearing_layers": 1, "cerebellum_layers": 2,
    "narrative_layers": 1, "text_tokens": 24, "workspace_audio_tokens": 5,
    "workspace_text_tokens": 6, "workspace_memory_tokens": 4, "scene_objects": 9,
    "scene_word_tokens": 2, "episodic_capacity": 64, "sequence_length": 2, "dropout": 0.0,
    "param_dtype": "fp32", "gradient_checkpointing": False, "tokenizer": TINY_TOKENIZER,
    "language_init": "donor:brain-map/tiny",
}


def tiny_config():
    """The tiny brain's configuration (``TINY``), with a made-up donor of ``TINY_DEPTH`` layers
    recorded as if read from its files: small enough for a real pass on the CPU, built from
    the same code as the preset's."""
    from brain.config import Config

    types = ["linear_attention" if (i + 1) % 4 else "full_attention" for i in range(TINY_DEPTH)]
    arch = {"shape": dict(TINY_DONOR), "layer_types": types, "vocab_size": TINY_VOCAB,
            "tie": True, "model_type": "qwen3_5_text"}
    cfg = Config(**TINY)
    from brain.regions import donor

    cfg.donor_shape = donor.record(cfg, arch)
    return cfg


@contextlib.contextmanager
def preset_config(name: str) -> Iterator[Tuple[Any, List[str]]]:
    """``(cfg, notes)`` for the brain a new life with this preset makes: the preset, its
    teacher's vocabulary and every sense with a body; made countable here without the
    donor's or the vocabulary's files (``brain.hardware.sized``)."""
    from brain.config import Config, apply_preset
    from brain.data import tokenizer as tokenizers
    from brain.hardware import _SizeOnly, sized
    from brain.teachers import choose_teacher

    if name == "tiny":
        key = (TINY_TOKENIZER, TINY["text_tokens"])
        tokenizers._CACHE[key] = _SizeOnly(TINY_VOCAB, max_tokens=TINY["text_tokens"])
        try:
            yield tiny_config(), ["the tests' brain: every code path of the Spark presets at toy size"]
        finally:
            tokenizers._CACHE.pop(key, None)
        return
    cfg = apply_preset(Config(), name)
    choice = choose_teacher(name, "auto")
    cfg = dataclasses.replace(cfg, tokenizer=choice.tokenizer(), modalities=LIFE_MODALITIES)
    with sized(cfg) as (cfg, notes):
        yield cfg, list(notes)


def build(cfg, device: str = "meta", seed: int = 0):
    """The brain ``cfg`` makes and its narrative cortex (which the trainer holds beside it)."""
    from brain.brain import Brain
    from brain.memory import NarrativeCortex

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        with torch.device(device):
            brain = Brain(cfg)
            narrative = NarrativeCortex(cfg)
    return brain.eval(), narrative.eval()


# ---------------------------------------------------------------------------- the regions
#: What each region is, for the map: its name, the brain area it stands for, the band it
#: is drawn in and one line on what it does. A region the code has and this table does not
#: is still mapped, under its attribute name (``uncatalogued`` says so).
#:
#: **This table is the list of the brain's regions** (docs/brain-anatomy.md): its keys are the
#: brain's attributes (``Brain.named_children``, and ``narrative``, which the trainer and the
#: session hold beside it), stable from here on; the lesion study and every test of the
#: regions read them from here.
CATALOGUE: Dict[str, Dict[str, str]] = {
    "visual_cortex": {"title": "Visual cortex", "area": "occipital lobe, ventral stream",
                      "band": "senses", "does": "groups frozen DINOv2 patch features into object slots"},
    "auditory_cortex": {"title": "Auditory cortex", "area": "temporal lobe",
                        "band": "senses", "does": "a small transformer over frozen Whisper positions; spells by CTC"},
    "language_cortex": {"title": "Reading", "area": "Wernicke's area",
                        "band": "senses", "does": "the donor's first layers above the shared lexicon"},
    "scene_cortex": {"title": "Scene cortex", "area": "no single area: what a body perceives",
                     "band": "senses", "does": "each thing, voice, sound and its own body as a token"},
    "social": {"title": "Bonds", "area": "orbitofrontal and ventromedial prefrontal cortex: the value of a person",
               "band": "senses", "does": "adds each person's bond to their token"},
    "thalamus": {"title": "Thalamus", "area": "thalamus",
                 "band": "relay", "does": "relays the body's state on to the interoceptive cortex; gain on "
                                          "the senses; the basal ganglia's loop"},
    "brainstem": {"title": "Brainstem", "area": "brainstem",
                  "band": "relay", "does": "telemetry, drives and age as one token"},
    "vta": {"title": "Dopamine", "area": "ventral tegmental area and substantia nigra (dopamine)",
            "band": "relay", "does": "reward prediction error: valence's anchor, gain on the striatum"},
    "locus_coeruleus": {"title": "Noradrenaline", "area": "locus coeruleus (noradrenaline)",
                        "band": "relay", "does": "surprise: arousal's anchor, gain on the workspace, exploration"},
    "basal_forebrain": {"title": "Acetylcholine", "area": "basal forebrain (acetylcholine)",
                        "band": "relay", "does": "expected uncertainty: the precision of the relayed senses"},
    "prefrontal_cortex": {"title": "Workspace", "area": "prefrontal cortex (lateral; the global workspace)",
                          "band": "workspace", "does": "attends over every stream as tokens; CLS is the readout"},
    "insula": {"title": "Insula", "area": "insula (posterior to anterior)",
               "band": "self", "does": "the felt state: measures it, makes the self tokens, feels it"},
    "amygdala": {"title": "Amygdala", "area": "amygdala",
                 "band": "self", "does": "fast salience of percepts; appraisal into valence, arousal, salience"},
    "anterior_cingulate": {"title": "Cingulate", "area": "anterior cingulate cortex (dorsal)",
                           "band": "self", "does": "monitors itself: metacognition (confidence), the sense that "
                                                   "something is off, conflict; control"},
    "parietal": {"title": "Parietal", "area": "posterior parietal cortex: body schema, agency",
                 "band": "self", "does": "felt agency: the cerebellum's prediction against what it felt; "
                                         "its body as a token"},
    "temporoparietal": {"title": "Self and other", "area": "temporoparietal junction",
                        "band": "self", "does": "the other as seen from the self; empathy: how someone feels"},
    "self_cortex": {"title": "Self cortex", "area": "the default-mode and salience networks' cortex",
                    "band": "self", "does": "the donor's layers over the self's streams and the workspace"},
    "default_mode": {"title": "Default mode", "area": "medial prefrontal cortex and posterior midline (PCC, precuneus)",
                     "band": "self", "does": "the self-model; writes into the self tokens, choosing and speech"},
    "hippocampus": {"title": "Memory", "area": "hippocampus",
                    "band": "self", "does": "GRU trace; recalls episodes from the store"},
    "entorhinal": {"title": "Compass", "area": "entorhinal and retrosplenial cortex: head direction, grid "
                                               "and place cells (the fly's central complex)",
                   "band": "self", "does": "the inner compass: which way it faces and where it is, from its "
                                           "own moves and what it sees; places it knows; the way back"},
    "narrative": {"title": "Narrative", "area": "slow timescale (event by event)",
                  "band": "self", "does": "a recurrence over events: where it is in a longer arc"},
    "cerebellum": {"title": "Prediction", "area": "cerebellum",
                   "band": "self", "does": "predicts the next workspace; its error is surprise"},
    "hypothalamus": {"title": "Drives", "area": "hypothalamus",
                     "band": "self", "does": "curiosity, boredom, sleep pressure; with the body's needs, "
                                             "a pull on choosing and acting"},
    "association": {"title": "Association", "area": "association cortex",
                    "band": "self", "does": "which word is about which object"},
    "inquiry": {"title": "Inquiry", "area": "no single area: asking",
                "band": "choosing", "does": "turns the most uncertain slot into a question"},
    "basal_ganglia": {"title": "Choosing", "area": "basal ganglia (striatum: the policy and its critic)",
                      "band": "choosing", "does": "the policy over its eight actions, and their value"},
    "language_production": {"title": "Speaking", "area": "Broca's area",
                            "band": "output", "does": "the donor's whole decoder, attending the workspace"},
    "motor_cortex": {"title": "Motor cortex", "area": "motor cortex",
                     "band": "output", "does": "aims at a thing, moves, acts, decides to speak"},
    "connectome": {"title": "Connectome", "area": "long-range white matter",
                   "band": "night", "does": "pathways formed and pruned at night"},
}

#: The nodes outside the brain that the traced moment reads from or writes to.
NODES: Dict[str, Dict[str, str]] = {
    "camera": {"title": "Its eyes", "kind": "world", "does": "8 frames a window, as the world renders them"},
    "microphone": {"title": "Its ears", "kind": "world", "does": "a 2 s window of sound"},
    "world": {"title": "Its world", "kind": "world",
              "does": "what it sees of things, voices, sounds; its body; what it did"},
    "text": {"title": "Words", "kind": "world", "does": "what it reads, or heard said"},
    "dinov2": {"title": "DINOv2", "kind": "frozen", "does": "frozen vision encoder, on a GPU PC"},
    "whisper": {"title": "Whisper encoder", "kind": "frozen", "does": "frozen hearing encoder, on a GPU PC"},
    "lexicon": {"title": "Shared lexicon", "kind": "matrix",
                "does": "one table: reading, writing (the tied head) and the scene's words"},
    "life_memory": {"title": "Life memory", "kind": "store",
                    "does": "the person it is with and moments it recalls (recollection.py)"},
    "episodic_store": {"title": "Episodic store", "kind": "store",
                       "does": "episode vectors written at event boundaries"},
    "event_segmenter": {"title": "Event boundaries", "kind": "process",
                        "does": "surprise above its own 85th percentile closes an episode"},
    "curiosity": {"title": "Curiosity", "kind": "process",
                  "does": "learning progress: how fast surprise is falling"},
    "action": {"title": "The action sent", "kind": "process",
               "does": "its motor choice as sent: the efference copy the world and the cerebellum get"},
    "body_state": {"title": "Its measured state", "kind": "world",
                   "does": "telemetry, drives, age, the reading of its own state"},
}

#: Inputs of a moment and the node each comes from.
INPUT_NODES = {"video": "camera", "audio": "microphone", "text": "text", "text_target": "text",
               "world": "world", "telemetry": "body_state", "drives": "body_state",
               "age_fraction": "body_state", "sensors": "body_state", "interoception": "body_state",
               "language_gate": "body_state", "remembered": "life_memory",
               "episodic_store": "episodic_store"}


def owner_map(brain: nn.Module, narrative: nn.Module) -> Tuple["OrderedDict[str, nn.Module]", Dict[int, str]]:
    """The regions (the brain's children, and the narrative cortex) and, for every module,
    the region it belongs to. The shared lexicon is its own owner: one table that reading,
    writing and the scene cortex all read."""
    regions: "OrderedDict[str, nn.Module]" = OrderedDict()
    for name, module in brain.named_children():
        if module is not None:
            regions[name] = module
    regions["narrative"] = narrative
    owners: Dict[int, str] = {}
    lexicon = getattr(brain.language_production, "embedding", None)
    if lexicon is not None:
        owners[id(lexicon)] = "lexicon"
    for name, region in regions.items():
        for module in region.modules():
            owners.setdefault(id(module), name)
    return regions, owners


# --------------------------------------------------------------------------- the inventory
def _param_kinds(brain: nn.Module) -> Dict[int, str]:
    """``id(parameter) -> "inherited" | "grown" | "frozen"``, as ``donor.graft`` fills a new
    brain: the lexicon's rows, every hybrid block of speech, reading and the workspace, and
    speech's final norm come from the donor (the stacks' entry norm only takes its scale)."""
    from brain.nn import HybridStack

    kinds: Dict[int, str] = {}
    for parameter in brain.parameters():
        kinds[id(parameter)] = "grown" if parameter.requires_grad else "frozen"
    speech = brain.language_production
    from brain.regions.donor import GraftedSpeech

    if not isinstance(speech, GraftedSpeech):
        return kinds
    inherited = [speech.embedding.weight, speech.norm.weight]
    if not speech.tied:
        inherited.append(speech.head.weight)
    for module in brain.modules():
        if isinstance(module, HybridStack):
            inherited += [p for n, p in module.named_parameters() if not n.startswith("entry")]
    for parameter in inherited:
        if parameter.requires_grad:
            kinds[id(parameter)] = "inherited"
    return kinds


def _count(parameters) -> int:
    return int(sum(p.numel() for p in parameters))


def _shape(t) -> List[int]:
    return [int(s) for s in t.shape]


def _block_summary(block: nn.Module, theta: float = 10_000.0) -> Dict[str, Any]:
    """One block of a stack, as a line on the map and its matrices."""
    from brain.nn import CorticalBlock, GatedAttention, GatedDeltaNet, HybridBlock

    out: Dict[str, Any] = {"type": type(block).__name__}
    if isinstance(block, CorticalBlock):
        attention = block.attention
        out.update(kind="grouped-query attention", width=attention.q_proj.in_features,
                   heads=attention.heads, kv_heads=attention.kv_heads, head_dim=attention.head_dim,
                   ffn=block.ffn.down_proj.in_features, ffn_type="SwiGLU", norm="RMSNorm",
                   positions=(f"rotary, θ {theta:,.0f}" if attention.rotary is not None
                              else "none in the block (2-D or 1-D sines added by the caller)"))
    elif isinstance(block, HybridBlock):
        mixer = block.attention
        out.update(width=block.attention_norm.weight.shape[0], ffn=block.ffn.down_proj.in_features,
                   ffn_type="SwiGLU", norm="RMSNorm (1 + w)")
        if isinstance(mixer, GatedDeltaNet):
            out.update(kind="Gated DeltaNet (linear attention)", k_heads=mixer.k_heads,
                       v_heads=mixer.v_heads, k_dim=mixer.k_dim, v_dim=mixer.v_dim,
                       conv=mixer.kernel, positions="none: causal recurrence")
        elif isinstance(mixer, GatedAttention):
            out.update(kind="gated full attention", heads=mixer.heads, kv_heads=mixer.kv_heads,
                       head_dim=mixer.head_dim,
                       positions=f"rotary on {mixer.rotary_dim} of {mixer.head_dim} per head, θ {mixer.rope_theta:,.0f}")
    elif isinstance(block, nn.TransformerEncoderLayer):
        out.update(kind="legacy encoder layer", width=block.linear1.in_features,
                   heads=block.self_attn.num_heads, ffn=block.linear1.out_features,
                   ffn_type="GELU", norm="LayerNorm")
    else:
        # Broca's grown block (``_CachedBlock``) and anything else: read what is there.
        attention = getattr(block, "attention", None)
        if isinstance(attention, nn.MultiheadAttention):
            out.update(kind="multi-head attention", width=attention.embed_dim,
                       heads=attention.num_heads, head_dim=attention.head_dim, norm="LayerNorm")
    out["matrices"] = [{"name": n, "shape": _shape(p), "parameters": p.numel()}
                       for n, p in block.named_parameters()]
    out["parameters"] = _count(block.parameters())
    return out


def _stack_line(stack: Dict[str, Any]) -> str:
    """``16 x hybrid block · d 2048 · ...``: one line for a stack."""
    blocks = stack["blocks"]
    first = blocks[0]
    count = stack["count"]
    if first["type"] == "HybridBlock":
        kinds: Dict[str, int] = defaultdict(int)
        for block in blocks:
            kinds[block["kind"]] += 1
        attention = next((b for b in blocks if b["kind"] == "gated full attention"), None)
        delta = next((b for b in blocks if b["kind"].startswith("Gated DeltaNet")), None)
        parts = [f"{count} × hybrid block", f"d {first['width']}"]
        if delta is not None:
            parts.append(f"{kinds[delta['kind']]} DeltaNet ({delta['k_heads']} k / {delta['v_heads']} v heads)")
        if attention is not None:
            parts.append(f"{kinds['gated full attention']} attention ({attention['heads']} heads / "
                         f"{attention['kv_heads']} KV × {attention['head_dim']})")
        parts.append(f"FFN {first['ffn']} SwiGLU")
        return " · ".join(parts)
    if first.get("kind") == "grouped-query attention":
        return (f"{count} × block · d {first['width']} · {first['heads']} heads / {first['kv_heads']} KV"
                f" × {first['head_dim']} · FFN {first['ffn']} SwiGLU")
    if first.get("kind") == "multi-head attention":
        return f"{count} × block · d {first['width']} · {first['heads']} heads × {first['head_dim']}"
    return f"{count} × {first['type']}"


def _stacks(region: nn.Module, theta: float = 10_000.0) -> List[Dict[str, Any]]:
    """Every layer stack inside ``region``: a module whose ``layers`` are blocks."""
    from brain.nn import CorticalEncoder, HybridStack

    out = []
    for name, module in region.named_modules():
        layers = None
        if isinstance(module, (CorticalEncoder, HybridStack)):
            layers = list(module.layers)
        elif isinstance(module, nn.ModuleList) and module and all(
                type(m).__name__ == "_CachedBlock" for m in module):
            layers = list(module)
        if not layers:
            continue
        blocks = [_block_summary(layer, theta) for layer in layers]
        stack = {"path": name, "type": type(module).__name__, "count": len(layers),
                 "blocks": blocks, "parameters": _count(module.parameters()),
                 "causal": bool(getattr(module, "causal", False))}
        if isinstance(module, HybridStack):
            stack["entry_norm"] = module.entry is not None
        stack["line"] = _stack_line(stack)
        # One block in full: the first of each kind.
        seen, distinct = set(), []
        for index, block in enumerate(blocks):
            label = block.get("kind", block["type"])
            if label not in seen:
                seen.add(label)
                distinct.append({"index": index, **block, "repeats": sum(
                    1 for b in blocks if b.get("kind", b["type"]) == label)})
        stack["distinct_blocks"] = distinct
        del stack["blocks"]
        out.append(stack)
    return out


def describe(module: nn.Module) -> str:
    """One exact line for a part: its layer types and widths, read off the module."""
    from brain.nn import CorticalEncoder, HybridStack, RMSNorm, SwiGLU

    if isinstance(module, (CorticalEncoder, HybridStack)):
        return _stack_line({"blocks": [_block_summary(layer) for layer in module.layers],
                            "count": len(module.layers)})
    if isinstance(module, nn.Linear):
        return f"Linear {module.in_features} → {module.out_features}"
    if isinstance(module, nn.Embedding):
        return f"Embedding {module.num_embeddings:,} × {module.embedding_dim}"
    if isinstance(module, nn.GRUCell):
        return f"GRU cell {module.input_size} → {module.hidden_size}"
    if isinstance(module, nn.LayerNorm):
        return f"LayerNorm {module.normalized_shape[0]}"
    if isinstance(module, RMSNorm) or type(module).__name__.endswith("RMSNorm"):
        return f"{type(module).__name__} {module.weight.shape[0]}"
    if isinstance(module, nn.MultiheadAttention):
        return f"attention d {module.embed_dim}, {module.num_heads} heads"
    if isinstance(module, SwiGLU):
        return f"SwiGLU {module.gate_proj.in_features} → {module.gate_proj.out_features} → {module.down_proj.out_features}"
    if isinstance(module, nn.Sequential):
        widths, norm, convs = [], False, []
        for layer in module:
            if isinstance(layer, nn.Linear):
                if not widths:
                    widths.append(layer.in_features)
                widths.append(layer.out_features)
            elif isinstance(layer, nn.LayerNorm):
                norm = True
            elif isinstance(layer, nn.Conv2d):
                convs.append(f"conv {layer.in_channels}→{layer.out_channels}")
        if convs:
            return " · ".join(convs)
        if widths:
            kind = "Linear" if len(widths) == 2 else "MLP"
            return ("LayerNorm, " if norm and isinstance(module[0], nn.LayerNorm) else "") + \
                f"{kind} " + " → ".join(str(w) for w in widths)
    if isinstance(module, (nn.ModuleList, nn.ModuleDict)):
        items = list(module.values() if isinstance(module, nn.ModuleDict) else module)
        if not items:
            return "empty"
        lines = {describe(item) for item in items}
        if len(lines) == 1:
            return f"{len(items)} × ({lines.pop()})"
        return f"{len(items)} parts"
    name = type(module).__name__
    if name == "PerceiverPool":
        return (f"{module.queries.shape[1]} learned queries × {module.queries.shape[2]}, "
                f"cross-attention {module.attention.num_heads} heads")
    if name == "SlotAttention":
        slots = getattr(module, "num_slots", None)
        iterations = getattr(module, "iterations", None)
        return f"slot attention: {slots} slots, {iterations} iterations"
    if name == "TopDownModulation":
        first, last = module.project[0], module.project[-1]
        return f"MLP {first.in_features} → {first.out_features} → {last.out_features} (gain, shift)"
    if name == "BodyInput":
        return f"body descriptor {module.weight.shape[1]} → {module.weight.shape[0]} (zero at first)"
    children = [n for n, _ in module.named_children()]
    return name + (f" ({', '.join(children[:4])}{', …' if len(children) > 4 else ''})" if children else "")


def _parts(region: nn.Module, mine: set, kinds: Dict[int, str]) -> List[Dict[str, Any]]:
    """The region's direct parts, with the parameters it holds, each counted once (a table
    tied to another part is said, and counted where it first appears; a table another
    region holds is said, and counted there)."""
    out, seen = [], set()
    for name, module in region.named_children():
        params = list({id(p): p for p in module.parameters()}.values())
        held = [p for p in params if id(p) in mine and id(p) not in seen]
        entry = {"path": name, "type": type(module).__name__, "describe": describe(module),
                 "parameters": _count(held), "status": _status(held, kinds)}
        tied = [p for p in params if id(p) in seen]
        if tied:
            entry["tied_parameters"] = _count(tied)
        elsewhere = [p for p in params if id(p) not in mine]
        if elsewhere:
            entry["shared_parameters"] = _count(elsewhere)
        seen |= {id(p) for p in held}
        out.append(entry)
    for name, parameter in region.named_parameters(recurse=False):
        out.append({"path": name, "type": "Parameter", "shape": _shape(parameter),
                    "describe": " × ".join(str(d) for d in parameter.shape),
                    "parameters": parameter.numel() if id(parameter) in mine else 0,
                    "status": kinds.get(id(parameter), "grown")})
    return out


def _matrices(region: nn.Module, stacks: List[Dict[str, Any]], kinds: Dict[int, str],
              shared: Dict[int, str]) -> List[Dict[str, Any]]:
    """The region's parameters outside its stacks (the stacks are listed by block)."""
    inside = tuple(s["path"] + "." for s in stacks)
    out = []
    for name, parameter in region.named_parameters(remove_duplicate=False):
        if name.startswith(inside):
            continue
        entry = {"name": name, "shape": _shape(parameter), "parameters": parameter.numel(),
                 "status": kinds.get(id(parameter), "grown")}
        if id(parameter) in shared:
            entry["shared"] = shared[id(parameter)]
        out.append(entry)
    return out


def inventory(brain: nn.Module, narrative: nn.Module, cfg) -> Dict[str, Any]:
    """Every region: its stacks, matrices and parameters, each parameter counted once."""
    regions, owners = owner_map(brain, narrative)
    kinds = _param_kinds(brain)
    for parameter in narrative.parameters():
        kinds[id(parameter)] = "grown" if parameter.requires_grad else "frozen"
    # A parameter shared between regions (the lexicon: reading's embedding is speech's) is
    # counted once, under the region the code builds it in last and owns it in: speech.
    holder: Dict[int, str] = {}
    for name, region in regions.items():
        for parameter in region.parameters():
            holder.setdefault(id(parameter), name)
    lexicon = getattr(brain.language_production, "embedding", None)
    shared: Dict[int, str] = {}
    if lexicon is not None:
        holder[id(lexicon.weight)] = "language_production"
        users = [n for n, r in regions.items() if any(p is lexicon.weight for p in r.parameters())]
        shared[id(lexicon.weight)] = "the shared lexicon: " + ", ".join(users)
    out = []
    for name, region in regions.items():
        mine = [p for p in {id(q): q for q in region.parameters()}.values() if holder[id(p)] == name]
        stacks = _stacks(region, float(getattr(cfg, "rope_theta", 10_000.0)))
        for stack in stacks:
            module = region.get_submodule(stack["path"]) if stack["path"] else region
            stack["status"] = _status(module.parameters(), kinds)
        counts = {k: _count(p for p in mine if kinds[id(p)] == k) for k in ("grown", "inherited", "frozen")}
        entry = {
            "name": name, "class": type(region).__name__,
            "source": _source_of(region),
            **CATALOGUE.get(name, {"title": name, "area": "", "band": "other", "does": ""}),
            "uncatalogued": name not in CATALOGUE,
            "parameters": sum(counts.values()), **counts,
            "trainable": counts["grown"] + counts["inherited"],
            "status": _status(mine, kinds),
            "where": "Spark",
            "stacks": stacks,
            "matrices": _matrices(region, stacks, kinds, shared),
            "parts": _parts(region, {id(p) for p in mine}, kinds),
        }
        if name == "connectome":
            entry["where"] = "Spark (formed at night)"
        out.append(entry)
    return {"regions": out, "kinds": kinds}


def _status(parameters, kinds: Dict[int, str]) -> str:
    seen = {kinds.get(id(p), "grown") for p in parameters}
    if not seen:
        return "empty"
    return seen.pop() if len(seen) == 1 else "mixed"


def _source_of(module: nn.Module) -> str:
    try:
        path = Path(inspect.getsourcefile(type(module))).resolve()
        return str(path.relative_to(ROOT))
    except (TypeError, ValueError, OSError):
        return ""


# --------------------------------------------------------------------------- off the Spark
def off_spark(cfg, preset: str) -> List[Dict[str, Any]]:
    """What is borrowed and never trained, where it runs, and the instruments the policy
    picks up: from ``brain/machines.py``, ``brain/regions/frozen.py``, ``brain/teachers.py``."""
    from brain import machines
    from brain.regions import frozen
    from brain.regions.basal_ganglia import ACTIONS
    from brain.teachers import choose_teacher, model_id

    card = next((c for c, p in machines.PRESET_FOR_CARD.items() if p == preset and c != "16gb"), None)
    pc = f"GPU PC ({card[:-2]} GB)" if card else "a GPU PC"
    out = []
    specs = frozen.specs_for(cfg)
    for modality, spec in specs.items():
        name = spec.get("name") or "stand-in (" + spec["kind"] + ")"
        out.append({"name": "dinov2" if modality == "vision" else "whisper",
                    "title": name, "kind": "frozen", "role": f"the {modality} encoder",
                    "parameters": frozen.spec_parameters(spec), "where": pc,
                    "feature_width": frozen.feature_width(spec),
                    "tokens": (frozen.grid_side(spec) ** 2 if modality == "vision"
                               else frozen.frames_per_window(spec)),
                    "grid": [frozen.grid_side(spec)] * 2 if modality == "vision" else None,
                    "image_size": spec.get("image_size"), "pool": spec.get("pool")})
    speaker = frozen.speaker_spec(getattr(cfg, "speaker_encoder", frozen.SPEAKER_MODEL))
    if speaker is not None:
        out.append({"name": "speaker", "title": speaker.get("name", "stand-in"), "kind": "frozen",
                    "role": "voice prints for the people memory (not a sense)",
                    "parameters": frozen.spec_parameters(speaker), "where": pc,
                    "feature_width": frozen.feature_width(speaker)})
    choice = choose_teacher(preset if preset in ("spark-donor", "spark-max") else None, "auto")
    if choice is not None and preset != "tiny":
        model = model_id(choice.name)
        out.append({"name": "teacher", "title": model, "kind": "frozen",
                    "role": "distils language in training (its top-k tokens); not an action",
                    "parameters": machines.TEACHERS.get(model, {}).get("parameters"),
                    "where": pc, "quantize": choice.quantize})
    out += [
        {"name": "advisers", "title": "Advisers", "kind": "instrument", "action": "consult",
         "role": "borrowed models asked a question; one of the eight actions (brain/agency/mind.py, Advisors)",
         "where": "enrolled devices: small models on phones and PCs, a larger one on a GPU PC"},
        {"name": "tools", "title": "Tools", "kind": "instrument", "action": "use_tool",
         "role": "declared tools and ones it wrote, run contained (brain/agency/tools.py)",
         "where": "the Spark, in a sandbox"},
        {"name": "computer", "title": "Its computer", "kind": "instrument", "action": "use_tool",
         "role": "look_up / open_page at its desk, through the read-only web gateway (brain/agency/computer.py)",
         "where": "the gateway PC"},
        {"name": "code_writer", "title": "Code writer", "kind": "instrument", "action": "improve (night)",
         "role": "the owner's Claude model writes a code change the night chose; the gate tests it (world/code_writer.py)",
         "where": "the gateway PC, at night only"},
    ]
    for item in out:
        if item.get("action") and item["action"] in ACTIONS:
            item["action_index"] = ACTIONS.index(item["action"])
    return out


# ------------------------------------------------------------------------------ the trace
def _walk(value, path: str = "") -> Iterator[Tuple[str, torch.Tensor]]:
    """Every tensor in an argument or a result, with where it sits."""
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _walk(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _walk(item, f"{path}[{index}]")
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield from _walk(getattr(value, field.name), f"{path}.{field.name}" if path else field.name)


class Tracer:
    """Where every tensor of a forward pass came from, region by region.

    ``tags`` maps a tensor to the set of ``(node, moment)`` that produced it; what a region
    returns is tagged with the region alone (what it merely passed through keeps its tags),
    and every other operation's output with the union of its inputs' tags. An entry into a
    region records, for each tensor it is given, an edge from every tag the tensor carries.
    A dict it is given records only the entries it reads. A region called from inside
    another (the lexicon from reading) records an edge from the caller, and one back."""

    #: Operations whose output depends on an input's shape, not on its values.
    SHAPE_ONLY = frozenset(getattr(torch.Tensor, n) for n in (
        "new_zeros", "new_ones", "new_full", "new_empty", "new_tensor")) | frozenset(
        getattr(torch, n) for n in ("zeros_like", "ones_like", "empty_like", "full_like",
                                    "rand_like", "randn_like", "randint_like"))

    def __init__(self, owners: Dict[int, str], batch: int):
        self.owners = owners
        self.batch = batch
        self.moment = 0
        self._tags: Dict[int, Tuple[torch.Tensor, frozenset]] = {}
        self.stack: List[Tuple[str, bool, set, str]] = []
        self.edges: Dict[Tuple, Dict[str, Any]] = OrderedDict()
        self.returns: Dict[Tuple[str, str], Any] = {}
        #: What each region returned when called from outside any region: ``(region, how)``
        #: -> ``{path: shape}`` (its outputs, read or not).
        self.produced: Dict[Tuple[str, str], Dict[str, List[int]]] = OrderedDict()
        self._busy = False

    # tags
    def tags(self, value) -> frozenset:
        """Every ``(node, moment)`` the tensors in ``value`` came from."""
        found = set()
        for _, tensor in _walk(value):
            entry = self._tags.get(id(tensor))
            if entry is not None and entry[0] is tensor:
                found |= entry[1]
        return frozenset(found)

    def tag(self, value, tags, replace: bool = False, keep: Optional[set] = None) -> None:
        """Mark the tensors in ``value`` as coming from ``tags`` (added to what they carry, or in
        its place with ``replace``); those whose ids are in ``keep`` are left as they are."""
        for _, tensor in _walk(value):
            if keep is not None and id(tensor) in keep:
                continue
            entry = self._tags.get(id(tensor))
            old = entry[1] if (entry is not None and entry[0] is tensor and not replace) else frozenset()
            self._tags[id(tensor)] = (tensor, frozenset(old | set(tags)))

    def source(self, node: str, value) -> Any:
        """``value`` as an input of this moment, from ``node``."""
        self.tag(value, {(node, self.moment)}, replace=True)
        return value

    # edges
    def record(self, src: Tuple[str, int], dst: str, how: str, path: str, tensor: torch.Tensor,
               back: bool = False) -> None:
        """Record a connection from ``src`` (a node, at a moment) into ``dst`` through ``how``'s
        argument ``path``, with the shape it carries; ``back`` for what a region called from
        inside another returns to it. A node into itself in one moment is not a connection."""
        node, moment = src
        delayed = moment != self.moment
        if node == dst and not delayed:
            return
        key = (node, dst, how, path, delayed, back)
        shape = self.per_moment(tensor)
        if key in self.edges:
            self.edges[key]["moments"].add(self.moment)
            self.edges[key]["shapes"][self.moment] = shape
            self.edges[key]["shape"] = shape
            return
        self.edges[key] = {
            "from": node, "to": dst, "via": how, "arg": path, "delayed": delayed, "return": back,
            "shape": shape, "shapes": {self.moment: shape},
            "batched": bool(tensor.dim()) and int(tensor.shape[0]) == self.batch,
            "dtype": str(tensor.dtype).replace("torch.", ""), "moments": {self.moment},
        }

    def per_moment(self, tensor: torch.Tensor) -> List[int]:
        """A tensor's shape for one moment of one being: without the batch's rows."""
        shape = [int(s) for s in tensor.shape]
        return shape[1:] if shape and shape[0] == self.batch else shape

    def _given(self, region: str, how: str, path: str, value, caller: Optional[str]) -> None:
        for sub, tensor in _walk(value, path):
            if caller is not None:
                if self.tags(tensor):
                    self.record((caller, self.moment), region, how, sub, tensor)
                continue
            for src in sorted(self.tags(tensor)):
                self.record(src, region, how, sub, tensor)

    def enter(self, region: str, how: str, bound: Dict[str, Any]) -> Dict[str, Any]:
        """Record what ``region`` is given; returns the arguments to call it with (a dict
        argument watched, so only what it reads is recorded)."""
        if self.stack and self.stack[-1][0] == region:
            self.stack.append((region, False, set(), how))
            return bound
        caller = self.stack[-1][0] if self.stack else None
        given = {id(t) for _, t in _walk(bound)}
        out = dict(bound)
        for name, value in bound.items():
            if isinstance(value, dict) and not isinstance(value, _Watched):
                out[name] = _Watched(value, self, region, how, name, caller)
            else:
                self._given(region, how, name, value, caller)
        self.stack.append((region, True, given, how))
        return out

    def leave(self, region: str, how: str, result) -> None:
        """A region's call returns: its new outputs are tagged with the region, kept as what it
        produced (for a call from outside any region), and recorded back into its caller."""
        _, entered, given, _ = self.stack.pop()
        if not entered:
            return
        self.tag(result, {(region, self.moment)}, replace=True, keep=given)
        if not self.stack:
            made = self.produced.setdefault((region, how), OrderedDict())
            for path, tensor in _walk(result):
                if id(tensor) not in given:
                    made[path or "out"] = self.per_moment(tensor)
        if self.stack and self.stack[-1][0] != region:
            caller = self.stack[-1][0]
            for path, tensor in _walk(result):
                if id(tensor) not in given:
                    self.record((region, self.moment), caller, how, "→ " + (path or "out"), tensor, back=True)

    def active(self, region: str, how: str) -> bool:
        """Whether ``region`` is inside its call ``how`` now (a watched dict records only then)."""
        return any(entry[0] == region and entry[1] and entry[3] == how for entry in self.stack)

    # installing
    @contextlib.contextmanager
    def watching(self, regions: Dict[str, nn.Module]):
        """Wrap every public method of every region, and hook every module, while inside."""
        undo: List[Callable[[], None]] = []
        tracer = self

        def wrap(region_name: str, module: nn.Module, method_name: str):
            method = getattr(module, method_name)
            signature = _safe_signature(method)
            how = f"{type(module).__name__}.{method_name}"

            def wrapped(*args, **kwargs):
                args, kwargs = tracer.call(region_name, how, signature, args, kwargs)
                try:
                    result = method(*args, **kwargs)
                except BaseException:
                    tracer.stack.pop()
                    raise
                tracer.leave(region_name, how, result)
                tracer.returns[(region_name, method_name)] = result
                return result

            setattr(module, method_name, wrapped)
            undo.append(lambda: module.__dict__.pop(method_name, None))

        hooked = set()
        for name, module in regions.items():
            for method_name in _public_methods(module):
                wrap(name, module, method_name)
            for sub in module.modules():
                if sub is module or id(sub) in hooked:
                    continue
                hooked.add(id(sub))
                owner = self.owners.get(id(sub), name)
                sig = _safe_signature(sub.forward)
                how = f"{type(sub).__name__} ({_path_in(module, sub)})"

                def pre(mod, args, kwargs, owner=owner, sig=sig, how=how):
                    return tracer.call(owner, how, sig, args, kwargs)

                def post(mod, args, kwargs, result, owner=owner, how=how):
                    tracer.leave(owner, how, result)

                undo.append(sub.register_forward_pre_hook(pre, with_kwargs=True).remove)
                undo.append(sub.register_forward_hook(post, with_kwargs=True).remove)
        with _Propagate(self):
            try:
                yield self
            finally:
                for step in reversed(undo):
                    step()

    def call(self, region: str, how: str, signature, args, kwargs):
        """``enter`` for a call ``(args, kwargs)``: the same call, its dicts watched."""
        bound = _bind(signature, args, kwargs)
        watched = self.enter(region, how, bound)
        if watched is bound or signature is None:
            return args, kwargs
        try:
            binding = signature.bind_partial(*args, **kwargs)
        except TypeError:
            return args, kwargs
        for name, value in watched.items():
            if name in binding.arguments and isinstance(value, _Watched):
                binding.arguments[name] = value
        return tuple(binding.args), dict(binding.kwargs)


class _Watched(dict):
    """A dict handed to a region: what the region reads of it is recorded, as it reads it."""

    def __init__(self, data, tracer: Tracer, region: str, how: str, name: str,
                 caller: Optional[str]):
        super().__init__(data)
        self._trace = (tracer, region, how, name, caller)

    def _read(self, key, value):
        tracer, region, how, name, caller = self._trace
        if tracer.active(region, how):
            tracer._given(region, how, f"{name}.{key}", value, caller)
        return value

    def __getitem__(self, key):
        return self._read(key, super().__getitem__(key))

    def get(self, key, default=None):
        """``dict.get``, recording the read."""
        if key in self:
            return self[key]
        return default

    def items(self):
        """``dict.items``, recording every value read."""
        return [(k, self._read(k, v)) for k, v in super().items()]

    def values(self):
        """``dict.values``, recording every value read."""
        return [v for _, v in self.items()]


class _Propagate(TorchFunctionMode):
    """Every operation's output carries its inputs' provenance (an operation that reads only
    an input's shape passes none on)."""

    def __init__(self, tracer: Tracer):
        super().__init__()
        self.tracer = tracer

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        tracer = self.tracer
        if tracer._busy or func in Tracer.SHAPE_ONLY:
            return out
        tracer._busy = True
        try:
            tags = tracer.tags((args, kwargs))
            if tags:
                if out is None and func is torch.Tensor.__setitem__ and isinstance(args[0], torch.Tensor):
                    tracer.tag(args[0], tags)
                elif isinstance(out, (torch.Tensor, list, tuple, dict)):
                    tracer.tag(out, tags)
        finally:
            tracer._busy = False
        return out


def _bind(signature, args, kwargs) -> Dict[str, Any]:
    """A call's arguments by name (``self`` left out, ``**kwargs`` spread, ``*args`` as a list);
    by position under ``args`` when the signature is unknown or does not bind them."""
    if signature is None:
        return {"args": list(args), **kwargs}
    try:
        bound = signature.bind_partial(*args, **kwargs)
    except TypeError:
        return {"args": list(args), **kwargs}
    out = {}
    for name, value in bound.arguments.items():
        if name == "self":
            continue
        kind = signature.parameters[name].kind
        if kind is inspect.Parameter.VAR_KEYWORD:
            out.update(value)
        elif kind is inspect.Parameter.VAR_POSITIONAL:
            out[name] = list(value)
        else:
            out[name] = value
    return out


def _safe_signature(function):
    try:
        return inspect.signature(function)
    except (TypeError, ValueError):
        return None


def _public_methods(module: nn.Module) -> List[str]:
    """The methods a region defines itself (and ``forward``): what the brain calls it by."""
    names = []
    for cls in type(module).__mro__:
        if cls in (nn.Module, object):
            break
        for name, value in vars(cls).items():
            if (name == "forward" or not name.startswith("_")) and inspect.isfunction(value) \
                    and name not in names:
                names.append(name)
    return names


def _path_in(root: nn.Module, target: nn.Module) -> str:
    for name, module in root.named_modules():
        if module is target:
            return name
    return "?"


class _MetaAnswers(TorchDispatchMode):
    """What a meta tensor cannot say, answered (and counted): a number read from one is 1
    (the language gate is open, the moment's age and surprise are some value), a yes/no is
    no (no padding row is empty, no utterance has ended), and ``unique`` returns its input
    (the decoded frames are already distinct). The tiny brain's real pass must record the
    same connections, which is how a wrong answer here would show."""

    def __init__(self):
        super().__init__()
        self.answered: Dict[str, int] = defaultdict(int)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten._local_scalar_dense.default and args[0].device.type == "meta":
            if args[0].dtype == torch.bool:
                self.answered["a yes/no read as no"] += 1
                return False
            self.answered["a number read as 1"] += 1
            return 1.0 if args[0].dtype.is_floating_point else 1
        if func is torch.ops.aten._unique2.default and args[0].device.type == "meta":
            self.answered["unique() of the decoded frames returned as they are"] += 1
            empty = torch.empty(0, dtype=torch.long, device="meta")
            return args[0].clone(), empty, empty
        return func(*args, **kwargs)


@contextlib.contextmanager
def _meta_patches(cfg, answers: _MetaAnswers):
    """The log-mel (no weights) measured on the CPU, autocast on meta read as the CPU's, and
    distributions not asked to check values a meta tensor does not have."""
    from brain.audio import AudioFrontEnd

    original = AudioFrontEnd.forward
    cpu_front = AudioFrontEnd(cfg)

    def forward(self, waveform, *args, **kwargs):
        if waveform.device.type != "meta":
            return original(self, waveform, *args, **kwargs)
        answers.answered["the log-mel measured on the CPU from a silent window"] += 1
        out = cpu_front(torch.zeros(waveform.shape), *args, **kwargs)
        return torch.empty(out.shape, dtype=out.dtype, device="meta")

    real_autocast = torch.autocast

    def autocast(device_type, *args, **kwargs):
        return real_autocast("cpu" if device_type == "meta" else device_type, *args, **kwargs)

    AudioFrontEnd.forward = forward
    torch.autocast = autocast
    # A distribution checks its parameters' values, which meta tensors do not have.
    validating = torch.distributions.Distribution._validate_args
    torch.distributions.Distribution.set_default_validate_args(False)
    try:
        yield
    finally:
        AudioFrontEnd.forward = original
        torch.autocast = real_autocast
        torch.distributions.Distribution.set_default_validate_args(validating)


# ------------------------------------------------------------------------- the moment lived
class _Processes:
    """What the life does between the regions, as calls the tracer can see: the frozen
    encoders' features (on a GPU PC), the event segmenter and curiosity reading surprise,
    the episode written to the store, and the world answering an action."""

    def __init__(self, cfg, device: str, real_encoders: bool):
        from brain.curiosity import Curiosity
        from brain.memory.segmenter import EventSegmenter
        from brain.regions import frozen

        self.cfg, self.device = cfg, device
        self.specs = frozen.specs_for(cfg)
        self.encoders = ({m: frozen.build_encoder(s) for m, s in self.specs.items()}
                         if real_encoders else {})
        self.segmenter = EventSegmenter(cfg.event_boundary_percentile, warmup=0, min_windows=1)
        self.curious = Curiosity(warmup_visits=1)

    def dinov2(self, video: torch.Tensor) -> Dict[str, torch.Tensor]:
        """The vision encoder's patches and class tokens for ``video``: the real encoder's when it
        is built, else empty tensors of its output's shape (all a meta pass needs)."""
        from brain.regions import frozen

        spec = self.specs["vision"]
        if "vision" in self.encoders:
            return {k: v.float() for k, v in self.encoders["vision"](video).items()}
        batch, frames = video.shape[:2]
        side, width = frozen.grid_side(spec), frozen.feature_width(spec)
        return {"patches": torch.empty(batch, frames, side * side, width, device=video.device),
                "cls": torch.empty(batch, frames, width, device=video.device)}

    def whisper(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """The hearing encoder's frames for ``audio``: the real encoder's, or empty ones of its shape."""
        from brain.regions import frozen

        spec = self.specs["hearing"]
        if "hearing" in self.encoders:
            return {k: v.float() for k, v in self.encoders["hearing"](audio).items()}
        return {"frames": torch.empty(audio.shape[0], frozen.frames_per_window(spec),
                                      frozen.feature_width(spec), device=audio.device)}

    def wavlm(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Who is speaking in ``audio``: the frozen speaker model's embedding (``frozen.voice_specs``),
        the real model's when it is built, else an empty one of its shape (round eight)."""
        from brain.regions import frozen

        specs = frozen.voice_specs(self.cfg)
        if not specs:
            return {}
        spec = next(iter(specs.values()))
        return {"embedding": torch.empty(audio.shape[0], frozen.feature_width(spec), device=audio.device)
                if audio.device.type == "meta" else
                torch.nn.functional.normalize(torch.randn(audio.shape[0], frozen.feature_width(spec),
                                                          generator=torch.Generator().manual_seed(0)), dim=-1)}

    def event_segmenter(self, surprise: torch.Tensor) -> torch.Tensor:
        """Whether an event ends at this moment, for each being, from its surprise (always, on meta)."""
        closed = [self.segmenter.observe(float(s)) for s in surprise.detach().reshape(-1).tolist()] \
            if surprise.device.type != "meta" else [True] * surprise.shape[0]
        return torch.tensor(closed, device=surprise.device)

    def curiosity(self, surprise: torch.Tensor) -> torch.Tensor:
        """Curiosity's reading of each being's surprise (learning progress); empty on meta."""
        if surprise.device.type == "meta":
            return torch.empty(surprise.shape[0], device="meta")
        return torch.tensor([self.curious.observe("world", float(s)) for s in surprise.reshape(-1).tolist()])

    def episodic_store(self, store: torch.Tensor, episode: torch.Tensor, visual: torch.Tensor,
                       boundary: torch.Tensor) -> torch.Tensor:
        """``EpisodicStore.write`` where an event closed: the episode vector into the ring
        (and its visual key beside it, in its own table)."""
        rows = episode.detach().to(store.dtype)
        if store.device.type != "meta":
            rows = rows[boundary.bool()]
        return torch.cat([store[rows.shape[0]:], rows], dim=0)

    def action(self, choice) -> torch.Tensor:
        """The efference copy of the action sent, as the world returns it next moment
        (``brain/embodiment/senses.py``: ``efference``; ``life.action_of``)."""
        from brain.embodiment.senses import EFFERENCE, POINTER_PREFIX
        from world.api import VERBS

        sent = torch.tanh(choice.raw.float())
        verb = torch.nn.functional.one_hot(choice.verb.long(), len(VERBS)).float()
        kind = torch.nn.functional.one_hot(choice.target.long().clamp(max=2), len(POINTER_PREFIX) + 1).float()
        copy = torch.cat([sent, verb, kind, choice.speak.float().unsqueeze(-1),
                          torch.zeros_like(choice.speak.float()).unsqueeze(-1)], dim=-1)
        assert copy.shape[-1] == len(EFFERENCE), (copy.shape, len(EFFERENCE))
        return copy


def moment_inputs(cfg, device: str, batch: int, generator: Optional[torch.Generator]) -> Dict[str, Any]:
    """A moment's inputs, at ``cfg``'s sizes (random on the CPU, empty on meta)."""
    from brain.embodiment.bodies import DESCRIPTOR
    from brain.embodiment.senses import (EFFERENCE, FEATURES, INTEROCEPTION, NEEDS, PROPRIOCEPTION,
                                         SPEECH_TIMING, SPEECH_TOKENS)
    from brain.selfhood import InteroceptiveState
    from brain.selfhood.bonds import BOND_FEATURES
    from brain.selfhood.empathy import CUES, SAID_TOKENS

    meta = device == "meta"

    def real(*shape):
        return torch.empty(*shape, device="meta") if meta else torch.rand(*shape, generator=generator)

    def ids(*shape, top=50):
        return (torch.empty(*shape, dtype=torch.long, device="meta") if meta
                else torch.randint(1, top, shape, generator=generator))

    B, N, W = batch, cfg.scene_objects, cfg.scene_word_tokens
    types = torch.zeros(B, N, dtype=torch.long, device=device)
    mask = torch.ones(B, N, dtype=torch.bool, device=device)
    world = {"words": ids(B, N, W), "names": ids(B, N, W), "features": real(B, N, len(FEATURES)),
             "types": types, "mask": mask, "body": real(B, len(PROPRIOCEPTION)),
             "efference": torch.zeros(B, len(EFFERENCE), device=device),
             "interoception": real(B, len(INTEROCEPTION)), "needs": real(B, len(NEEDS)),
             "build": real(B, len(DESCRIPTOR)), "bonds": real(B, N, len(BOND_FEATURES)),
             "said": ids(B, N, SAID_TOKENS), "cues": real(B, N, len(CUES)),
             # the efference copy of its speech: speaking, its words in the window (round eight)
             "speech": ids(B, SPEECH_TOKENS),
             "speech_timing": torch.ones(B, len(SPEECH_TIMING), device=device)}
    return {
        "video": real(B, cfg.video_frames, 3, cfg.image_size, cfg.image_size),
        "audio": (torch.empty(B, cfg.audio_samples, device="meta") if meta
                  else (torch.rand(B, cfg.audio_samples, generator=generator) - 0.5) * 0.2),
        "text": ids(B, cfg.text_tokens),
        "sensors": torch.zeros(B, cfg.sensor_dim, device=device),
        "telemetry": real(B, cfg.telemetry_dim), "drives": real(B, cfg.drive_dim),
        "age_fraction": torch.full((B, 1), 0.3, device=device),
        "language_gate": torch.ones(B, 1, device=device),
        "interoception": InteroceptiveState().to_tensor(B, torch.device(device), torch.float32),
        "world": world,
        "remembered": real(1, REMEMBERED, cfg.model_dim),
    }


def live_two_moments(brain, narrative, cfg, device: str, tracer: Tracer,
                     processes: "_Processes") -> Dict[str, Any]:
    """Two moments of a life, as ``Brain.moment`` runs them (the one function every lived moment
    goes through), with what happens between.

    Moment 1 is a first moment (no memory, narrative or prediction yet). After it: the
    motor cortex acts and the cerebellum's efference model predicts what that will change
    (``brain/embodiment/life.py``: ``decide``, ``sent_and_felt``), Broca writes a word
    (``life.words``), surprise goes to curiosity and the event segmenter, the episode is
    written to the store and the narrative takes a step (``brain/interface/session.py``,
    ``continuity.after``). Moment 2 then perceives with all of it: the memory and narrative
    carried, the felt state, the affect's gain, the last prediction, the efference copy."""
    from brain.embodiment.forward import felt_agency

    generator = torch.Generator().manual_seed(0) if device != "meta" else None
    capacity = cfg.episodic_capacity
    store = (torch.empty(capacity, cfg.model_dim, device="meta") if device == "meta"
             else torch.randn(capacity, cfg.model_dim, generator=generator))
    state = None
    outputs = {}
    previous: Dict[str, Any] = {}
    for moment in (1, 2):
        tracer.moment = moment
        inputs = moment_inputs(cfg, device, BATCH, generator)
        for name, value in inputs.items():
            tracer.source(INPUT_NODES[name], value)
        if moment == 1:
            tracer.source("episodic_store", store)
        features = {"vision": processes.dinov2(inputs["video"]),
                    "hearing": processes.whisper(inputs["audio"])}
        speaker = processes.wavlm(inputs["audio"])                          # who is speaking
        if speaker:
            features["speaker"] = speaker
        if moment == 2:
            inputs["world"]["efference"] = previous["efference"]
            # The regulated drives, as ``continuity.after`` carries them.
            inputs["drives"] = (inputs["drives"] + 0.01 * previous["drive_delta"]).clamp(0.0, 1.0)
        senses = dict(inputs, features=features, episodic_store=store)
        text_target = senses["text"]
        extra = {}
        if moment == 2:
            extra = dict(memory=previous["memory"], narrative_state=state,
                         previous_prediction=previous["predicted_next"],
                         affect_gain=previous["gain"], previous=previous.get("sources"))
            senses["interoception"] = previous["interoception_next"]
        out = brain.moment(text_target=text_target, **senses, **extra)
        outputs[moment] = out
        # The policy and the outputs of the moment.
        acted = brain.motor_cortex.act(out, greedy=True)
        copy = processes.action(acted["choice"])
        felt_agency(brain, out, copy)
        brain.speak(out.get("production_state", out["memory_latent"]), max_len=SPOKEN,
                    greedy=True, context=out["workspace_tokens"])
        # What the life does with the moment.
        closed = processes.event_segmenter(out["surprise"])
        processes.curiosity(out["surprise"])
        episode = brain.hippocampus.summarize(out["memory"])
        store = processes.episodic_store(store, episode, out["identity_summary"], closed)
        stepped = narrative(episode.unsqueeze(1), state)
        state = stepped["state"]
        previous = {"memory": out["memory"], "predicted_next": out["predicted_next"],
                    "drive_delta": out["drive_delta"],
                    "interoception_next": out["interoception_next"], "efference": copy,
                    "gain": out.get("affect_gain"),
                    "sources": out.get("sources")}
    return outputs


def trace(cfg, device: str, real_encoders: bool) -> Dict[str, Any]:
    """The connections of a lived moment, on ``device`` (``cpu``: a real pass; ``meta``:
    shapes at full size)."""
    brain, narrative = build(cfg, device)
    regions, owners = owner_map(brain, narrative)
    tracer = Tracer(owners, BATCH)
    answers = _MetaAnswers()
    started = time.time()
    patched = _meta_patches(cfg, answers) if device == "meta" else contextlib.nullcontext()
    processes = _Processes(cfg, device, real_encoders)
    # The processes are nodes of their own: each call is an entry, as a region's is.
    for name in ("dinov2", "whisper", "event_segmenter", "curiosity", "episodic_store", "action"):
        method = getattr(processes, name)
        signature = _safe_signature(method)

        def wrapped(*a, _name=name, _method=method, _sig=signature, **k):
            a, k = tracer.call(_name, _name, _sig, a, k)
            result = _method(*a, **k)
            tracer.leave(_name, _name, result)
            return result

        setattr(processes, name, wrapped)
    with patched, (answers if device == "meta" else contextlib.nullcontext()), torch.no_grad(), \
            tracer.watching(regions):
        lived = live_two_moments(brain, narrative, cfg, device, tracer, processes)
    # The workspace's sequence as the second moment (memory, narrative and all) built it:
    # each stream's place, in the brain's own order (``cfg.workspace_order``).
    spans = lived[2]["workspace_spans"]
    sequence = [{"stream": name, "start": int(a), "count": int(b) - int(a)}
                for name, (a, b) in sorted(spans.items(), key=lambda item: item[1][0])]
    edges = []
    for edge in tracer.edges.values():
        edge = dict(edge)
        edge["moments"] = sorted(edge["moments"])
        edges.append(edge)
    produced = [{"region": region, "via": how, "outputs": dict(made)}
                for (region, how), made in tracer.produced.items()]
    return {"edges": edges, "produced": produced, "seconds": round(time.time() - started, 2),
            "meta_answers": dict(sorted(answers.answered.items())), "sequence": sequence}


def edge_key(edge: Dict[str, Any]) -> str:
    """A connection's identity: its ends, the call and argument it went through, and whether it
    is delayed or a return; how the committed map and a fresh one are compared."""
    return f"{edge['from']}->{edge['to']}|{edge['via']}|{edge['arg']}|{int(edge['delayed'])}|{int(edge['return'])}"


# ------------------------------------------------------------------------------ the connectome
def connectome_map(brain, cfg) -> Dict[str, Any]:
    """Which regions the night can connect, and what one pathway is made of."""
    from brain.regions import connectome as wiring

    if brain.connectome is None:
        return {"enabled": False}
    graph = brain.connectome
    sources = {name: {"dim": dim, "region": wiring.SOURCE_REGIONS.get(name)}
               for name, dim in graph.sources.items()}
    targets = {name: {"dim": dim, "regions": list(wiring.TARGET_REGIONS.get(name, ()))}
               for name, dim in graph.targets.items()}
    anatomy = sorted([list(p) for p in graph.anatomy if p[0] in graph.sources and p[1] in graph.targets])
    example = graph.candidates[0] if graph.candidates else None
    pathway = None
    if example is not None:
        with torch.device("meta"):
            built = graph._new(example, 0, torch.float32)
        pathway = {"example": example, "matrices": [{"name": n, "shape": _shape(p)}
                                                    for n, p in built.named_parameters()],
                   "parameters": _count(built.parameters()),
                   "how": "LayerNorm(source) → down [rank × source] → up [target × rank], "
                          "up starts at zero (born silent); last moment's source, added to the target's input"}
    sizes = {}
    for name in graph.candidates:
        source, target = wiring.unkey(name)
        rank = graph.rank_for(source, target)
        s, t = graph.sources[source], graph.targets[target]
        sizes[name] = 2 * s + rank * s + t * rank
    # >>> fast connections (brain/plasticity.py): the pathways the day writes fast traces on, and
    # what one costs (no parameter: plain tensors beside the brain, kept at night as a pathway)
    from brain.plasticity import PATHWAYS, FastSettings

    settings = FastSettings()
    main = [wiring.key(s, t) for s, t in PATHWAYS if wiring.key(s, t) in graph._candidate_index]
    fast = {"pathways": main, "rank": settings.rank, "gate": settings.gate,
            "tentative": settings.tentative, "tentative_gate": settings.tentative_gate,
            "half_life_hours": settings.half_life / 3600.0,
            "bytes": {name: 4 * settings.rank * (graph.sources[wiring.unkey(name)[0]]
                                                 + graph.targets[wiring.unkey(name)[1]] + 1)
                      for name in main},
            "how": "a low-rank delta-rule trace, written every moment by day and added to the night's "
                   "weights (never changing them); kept at night as a pathway where it helped on the "
                   "day's held-out moments, let go where it did not (brain/plasticity.py)",
            "layers": {"scope": settings.layers, "rank": settings.layer_rank,
                       "how": "every weight matrix of every part, the language layers included, carries a "
                              "low-rank Hebbian trace by day, gated by the neuromodulators' importance and "
                              "signed by the reward error; made permanent at night where it helped, removed "
                              "where it did not, then turned down (brain/plasticity_layers.py)"}}
    # <<< fast connections
    return {"enabled": True, "rank": graph.rank, "max_pathways": graph.max_pathways,
            "sources": sources, "targets": targets, "anatomy": anatomy,
            "candidates": list(graph.candidates), "pathway_parameters": sizes,
            "largest_pathway": max(sizes.values()) if sizes else 0,
            "formed_at_birth": len(graph.pathways), "pathway": pathway, "fast": fast,
            "when": "at night (01:00-05:00), where the day's gradient evidence is several times "
                    "above chance, or where a fast connection of the day helped; pruned when it never "
                    "comes to matter (brain/connectome_training.py, brain/plasticity.py)"}


# ------------------------------------------------------------------------------- the block
def workspace_block(brain, cfg) -> Dict[str, Any]:
    """Inside one workspace block: the matrices in the order a token meets them."""
    stack = brain.prefrontal_cortex.workspace
    layers = list(stack.layers)
    out = {"stack": type(stack).__name__, "count": len(layers), "kinds": [], "tokens": None,
           "sequence": [getattr(layer, "kind", "cortical") for layer in layers],
           "causal": bool(getattr(stack, "causal", False)),
           "order": brain.prefrontal_cortex.order_name,
           "entry_norm": getattr(stack, "entry", None) is not None}
    seen = set()
    for index, layer in enumerate(layers):
        kind = getattr(layer, "kind", "cortical")
        if kind in seen:
            continue
        seen.add(kind)
        out["kinds"].append({"kind": kind, "first_index": index,
                             "repeats": sum(1 for other in layers if getattr(other, "kind", "cortical") == kind),
                             **_block_summary(layer, float(getattr(cfg, "rope_theta", 10_000.0)))})
    out["tokens"] = cfg.workspace_tokens
    if getattr(brain, "scene_cortex", None) is not None:
        out["scene_tokens"] = cfg.scene_objects + 2
    return out


# -------------------------------------------------------------------------------- the map
def summary_config(cfg) -> Dict[str, Any]:
    """The configuration the map is of: the settings that shape the brain, its workspace's token
    count, the donor's shape (when it inherits) and the vocabulary's size."""
    keep = ("modalities", "senses", "vision_encoder", "hearing_encoder", "image_size", "vision_grid", "vision_pool",
            "hearing_pool", "video_frames", "num_object_slots", "identity_dim", "model_dim",
            "memory_dim", "transformer_heads", "transformer_layers", "text_encoder_layers",
            "temporal_encoder_layers", "borrowed_hearing_layers", "cerebellum_layers",
            "cerebellum_expansion", "narrative_layers", "text_tokens", "workspace_audio_tokens",
            "workspace_text_tokens", "workspace_memory_tokens", "workspace_self_tokens",
            "workspace_order",
            "scene_objects", "scene_word_tokens", "action_dim", "drive_dim", "sensor_dim",
            "telemetry_dim", "episodic_capacity", "tokenizer", "language_init", "connectome_rank",
            "connectome_max_pathways", "window_seconds", "sample_rate", "mel_bins", "ctc_upsample")
    out = {k: getattr(cfg, k) for k in keep if hasattr(cfg, k)}
    out["modalities"] = list(cfg.modalities)
    out["workspace_tokens"] = cfg.workspace_tokens
    if (cfg.donor_shape or "").strip():
        data = json.loads(cfg.donor_shape)
        out["donor"] = {"name": data.get("name"), "depth": len(data["layer_types"]),
                        "workspace_layers": data.get("workspace"), "reading_layers": data.get("reading"),
                        "shape": data["shape"], "vocab_size": data.get("vocab_size"),
                        "tie": data.get("tie")}
    from brain.data.tokenizer import tokenizer_for

    out["vocab_size"] = int(tokenizer_for(cfg).vocab_size)
    return out


def brain_map(preset: str, check: bool = True) -> Dict[str, Any]:
    """The whole map for ``preset``: inventory and connections at its sizes, checked
    against a real pass of the tiny brain."""
    from brain.regions.basal_ganglia import ACTIONS
    from brain.regions.motor_cortex import LOCOMOTION
    from world.api import VERBS

    with preset_config(preset) as (cfg, notes):
        brain, narrative = build(cfg, "meta")
        held = inventory(brain, narrative, cfg)
        held.pop("kinds")
        regions = held["regions"]
        counted = {k: sum(r[k] for r in regions) for k in ("parameters", "grown", "inherited", "frozen")}
        unique = {id(p): p for p in list(brain.parameters()) + list(narrative.parameters())}
        total = _count(unique.values())
        assert total == counted["parameters"], (total, counted)
        block = workspace_block(brain, cfg)
        wiring = connectome_map(brain, cfg)
        config = summary_config(cfg)
        outside = off_spark(cfg, preset)
        full = trace(cfg, "meta", real_encoders=False)
    tiny = None
    if check:
        with preset_config("tiny") as (tiny_cfg, _):
            tiny = trace(tiny_cfg, "cpu", real_encoders=True)
    connections = full["edges"]
    result: Dict[str, Any] = {
        "about": "The brain's map, measured from the code by scripts/brain_map.py: built on the meta "
                 "device, its forward pass traced; nothing drawn by hand.",
        "preset": preset, "notes": notes, "config": config,
        "totals": {"parameters": total, "trainable": counted["grown"] + counted["inherited"],
                   "grown": counted["grown"], "inherited": counted["inherited"],
                   "frozen_in_brain": counted["frozen"],
                   "frozen_off_spark": sum(int(x.get("parameters") or 0) for x in outside
                                           if x["kind"] == "frozen" and x["name"] != "teacher"),
                   "teacher": next((int(x.get("parameters") or 0) for x in outside
                                    if x["name"] == "teacher"), 0)},
        "regions": regions, "nodes": NODES, "off_spark": outside,
        "connections": connections, "workspace_block": block, "connectome": wiring,
        "workspace_sequence": full["sequence"],
        "actions": list(ACTIONS), "verbs": list(VERBS), "locomotion": list(LOCOMOTION),
        "outputs": full["produced"], "meta_answers": full["meta_answers"],
    }
    if tiny is not None:
        full_keys = {edge_key(e) for e in connections}
        tiny_keys = {edge_key(e) for e in tiny["edges"]}
        result["check"] = {
            "traced_on": "the tiny brain on the CPU, and this preset on the meta device",
            "same_connections": full_keys == tiny_keys,
            "only_at_full_size": sorted(full_keys - tiny_keys),
            "only_in_tiny": sorted(tiny_keys - full_keys),
            "same_order": [t["stream"] for t in tiny["sequence"]] == [t["stream"] for t in full["sequence"]],
            "tiny_shapes": {edge_key(e): e["shape"] for e in tiny["edges"]},
        }
    return result


def write(result: Dict[str, Any], out: Path, json_only: bool, png: bool,
          compare: Optional[Dict[str, Any]] = None) -> List[Path]:
    """Write ``brain-map.json`` into ``out`` and, unless ``json_only``, the pictures drawn from it
    as written (with ``compare`` beside it in picture 4), and PNGs of them with ``png``."""
    out.mkdir(parents=True, exist_ok=True)
    written = []
    path = out / "brain-map.json"
    text = json.dumps(_jsonable(result), indent=1, sort_keys=False) + "\n"
    path.write_text(text, encoding="utf-8")
    written.append(path)
    if json_only:
        return written
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import brain_map_draw as draw

    # Drawn from the JSON as written, so the pictures are the file's, read back.
    data = json.loads(text)
    other = json.loads(json.dumps(_jsonable(compare))) if compare is not None else None
    for svg in draw.render_all(data, out, compare=other):
        written.append(svg)
    if png:
        written += draw.render_png([p for p in written if p.suffix == ".svg"])
    return written


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: map the preset (and the one to compare), write the map and its
    pictures, and say what was counted and whether the tiny brain's pass agreed."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", default="spark-donor", choices=PRESETS)
    parser.add_argument("--out", default=str(ROOT / "docs" / "img"),
                        help="folder for brain-map.json and the pictures")
    parser.add_argument("--compare", default="auto",
                        help="a second preset for the parameter table (auto: spark-max beside "
                             "spark-donor; none: no second column)")
    parser.add_argument("--json-only", action="store_true", help="the JSON alone, no pictures")
    parser.add_argument("--png", action="store_true",
                        help="also PNGs at 2x (Playwright and the system Chromium, through node)")
    parser.add_argument("--no-check", action="store_true",
                        help="skip the tiny brain's real pass on the CPU")
    args = parser.parse_args(argv)
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    result = brain_map(args.preset, check=not args.no_check)
    compare = None
    other = {"auto": "spark-max" if args.preset == "spark-donor" else None,
             "none": None}.get(args.compare, args.compare)
    if other and other != args.preset and not args.json_only:
        compare = brain_map(other, check=False)
    paths = write(result, Path(args.out), args.json_only, args.png, compare=compare)
    totals = result["totals"]
    print(f"{args.preset}: {totals['parameters']:,} parameters in the brain "
          f"({totals['inherited']:,} inherited, {totals['grown']:,} grown, "
          f"{totals['frozen_in_brain']:,} frozen); {len(result['connections'])} connections traced"
          + ("" if "check" not in result else
             f"; the tiny brain's pass {'records the same' if result['check']['same_connections'] else 'DIFFERS'}"))
    for path in paths:
        print(f"  wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
