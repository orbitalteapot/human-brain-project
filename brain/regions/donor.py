"""Inherited language: the brain's language layers begin as a pretrained open model's.

``cfg.language_init = "donor:<model>"`` (``--language-init donor:<model>``). The owner's
decision, for the fastest road to a self that can reason: the being's reading, its
speech and its workspace start from a pretrained language model — ideally a reasoning
one — instead of from zero. What it *is* stays grown from its life: the self-system,
memory, choosing, drives, feelings, prediction, the senses above their encoders, and
every projection that carries those into language.

**What is inherited, and where it goes** (the donor's layers are copied, never shared
or frozen — from the first step they are the being's own and train like everything):

* **the lexicon** — the donor's token embeddings become the one shared lexicon (reading
  embedding, writing embedding and, for a donor that ties them, the output head), by
  row selection where the brain's vocabulary is a cut of the donor's (``sub:``);
* **speech** (Broca, ``language_production``) — the donor's whole decoder stack, final
  norm and LM head. With no prefix it *is* the donor: same next-token distribution;
* **reading** (``language_cortex``) — the donor's first ``text_encoder_layers`` layers
  above the shared lexicon, so words arrive already contextualised;
* **the workspace** (``prefrontal_cortex``) — ``transformer_layers`` of the donor's
  layers, evenly spaced from the first to the last, so the global workspace starts as a
  reasoning network whose inputs are the other regions' outputs;
* **the self cortex** (``self_cortex``, docs/brain-anatomy.md) — ``self_cortex_layers`` of
  the donor's layers, chosen as the workspace's are, so the self's own association cortex
  starts out understanding words and concepts rather than as noise. A life that predates
  it takes them from its own workspace instead (``checkpoint.seed_self_cortex``).

**Why evenly spaced.** The workspace reads tokens no language model has seen — object
slots, sounds, memories, interoception — so what it needs from the donor is not a
particular layer's features but its *processing*: the whole range from the first
layer (which turns embeddings into working representations) to the last (which forms
what is said). Layer-dropping studies on pretrained transformers find the network
degrades gracefully when layers are skipped evenly and badly when the first or last is
removed; evenly spaced keeps both ends, and on Qwen3.5's 3:1 DeltaNet/attention
pattern it keeps about the same ratio. A workspace layer added later by the brain's own
tuning (``brain/agency/tuning.py``) is a copy of the last, so the recorded plan grows
by repeating the last layer's type.

**What stays its own and trained from scratch:** the projections that put the brain's
state and workspace into speech's prefix (``state_proj``, ``context_proj``, with a norm
that sets them to the scale of the donor's embeddings), the workspace's entry norm, the
modality embeddings and pools that make the regions' outputs into workspace tokens, and
everything outside language.

**The vocabulary is the teacher's family.** The brain's tokenizer stays its teacher's —
full (``hf:``) or the corpus cut (``sub:``) — so distillation stays defined; the
donor's rows are found by token *string*, and a donor whose vocabulary does not cover
the brain's is refused. A brain that reads bytes cannot inherit language.

**The architecture** (from the installed ``transformers``, ``models/qwen3_5``): Qwen3.5
is a hybrid — three Gated DeltaNet layers to one gated full-attention layer — whose
block types are in ``brain/nn.py`` (``HybridStack``); a donor of another architecture is
refused with the reason. ``cfg.donor_shape`` records the donor's architecture when a
run starts, so a checkpoint rebuilds without the donor's files.

The weights are read tensor by tensor from the donor's safetensors — a local folder, or
the local Hugging Face cache, read with the hub offline (the owner fetches the donor once
with ``scripts/fetch_models.py``; ``run_pipeline.py`` does it at its start) — and nothing
of the donor is kept outside the brain.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

PREFIX = "donor:"
#: The block kinds this brain can take as they are.
KINDS = ("linear_attention", "full_attention")
#: The least share of the brain's vocabulary the donor must have rows for.
COVERAGE = 0.98


class DonorError(ValueError):
    """A donor this brain cannot inherit from, and why."""


# ------------------------------------------------------------------- the donor
def donor_name(cfg) -> str:
    """The donor model ``cfg.language_init`` names (``donor:<model>``), or the empty string when the
    brain grows its own language."""
    spec = (getattr(cfg, "language_init", "") or "").strip()
    return spec[len(PREFIX):].strip() if spec.startswith(PREFIX) else ""


def enabled(cfg) -> bool:
    """Whether ``cfg`` asks for its language to be inherited from a donor."""
    return bool(donor_name(cfg))


def locate(name: str, download: bool = False) -> Path:
    """The folder holding the donor's config, tokenizer and safetensors.

    A local folder as given; otherwise the local Hugging Face cache, read with the hub
    offline. A download happens only when asked for (``download``: what
    ``scripts/fetch_models.py`` does, once): a living brain never reaches the network."""
    folder = Path(name).expanduser()
    if folder.is_dir():
        return folder
    try:
        from huggingface_hub import snapshot_download
    except Exception as error:      # pragma: no cover - huggingface_hub ships with transformers
        raise DonorError(f"{name} is not a folder and huggingface_hub does not import "
                         f"({error})") from error
    patterns = ["*.json", "*.safetensors", "tokenizer*", "*.txt", "*.model"]
    from ..hub import fetch_command, offline

    try:
        with offline():
            return Path(snapshot_download(name, allow_patterns=patterns, local_files_only=True))
    except Exception as error:
        if not download:
            raise DonorError(f"{name} is not in the local Hugging Face cache; fetch it once "
                             f"with `{fetch_command(name)}`") from error
    try:
        return Path(snapshot_download(name, allow_patterns=patterns))
    except Exception as error:
        raise DonorError(f"{name} could not be had here "
                         f"({type(error).__name__}: {error})") from error


def read_config(name: str) -> Dict[str, object]:
    """The donor's ``config.json``, parsed. Raises ``DonorError`` when the donor has none."""
    path = locate(name) / "config.json"
    if not path.exists():
        raise DonorError(f"{name} has no config.json")
    return json.loads(path.read_text())


def architecture(config: Dict[str, object]) -> Dict[str, object]:
    """The donor's text architecture from its ``config.json``, as this brain records it.

    Reads a causal-LM config or the ``text_config`` of a multimodal one (Qwen3.5 ships
    as ``Qwen3_5ForConditionalGeneration``). Refuses what the hybrid blocks cannot hold.
    """
    from ..nn import HybridShape

    text = dict(config.get("text_config") or config)
    model_type = str(text.get("model_type", config.get("model_type", "")))
    if not model_type.startswith(("qwen3_5", "qwen3_next", "qwen3_6", "qwen4")):
        if "linear_num_value_heads" not in text and "layer_types" not in text:
            raise DonorError(
                f"model type {model_type!r} is not the Qwen3.5 hybrid this brain's language "
                f"blocks hold (brain/nn.py HybridStack); choose a donor of the teacher's family")
    if str(text.get("hidden_act", "silu")) != "silu":
        raise DonorError(f"activation {text.get('hidden_act')!r}: only SwiGLU (silu) is held")
    if text.get("num_experts") or text.get("num_local_experts"):
        raise DonorError("a mixture-of-experts donor is not held: choose a dense model "
                         "(its experts would not fit the brain's blocks)")
    hidden = int(text["hidden_size"])
    heads = int(text["num_attention_heads"])
    head_dim = int(text.get("head_dim") or hidden // heads)
    rope = dict(text.get("rope_parameters") or text.get("rope_scaling") or {})
    kind = str(rope.get("rope_type", rope.get("type", "default")) or "default")
    if kind != "default":
        raise DonorError(f"rope type {kind!r}: only the default rotary positions are held")
    theta = float(rope.get("rope_theta", text.get("rope_theta", 10_000.0)))
    partial = float(rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0)))
    layers = int(text["num_hidden_layers"])
    types = list(text.get("layer_types") or [])
    if not types:
        interval = int(text.get("full_attention_interval", 4))
        types = ["linear_attention" if (i + 1) % interval else "full_attention"
                 for i in range(layers)]
    unknown = sorted(set(types) - set(KINDS))
    if unknown or len(types) != layers:
        raise DonorError(f"layer types {unknown or types} are not ones this brain holds ({KINDS})")
    tie = config.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
    shape = HybridShape(
        hidden=hidden, intermediate=int(text["intermediate_size"]), heads=heads,
        kv_heads=int(text.get("num_key_value_heads") or heads), head_dim=head_dim,
        rotary_dim=int(head_dim * partial), rope_theta=theta,
        eps=float(text.get("rms_norm_eps", 1e-6)),
        attention_bias=bool(text.get("attention_bias", False)),
        linear_k_heads=int(text.get("linear_num_key_heads", 16)),
        linear_v_heads=int(text.get("linear_num_value_heads", 32)),
        linear_k_dim=int(text.get("linear_key_head_dim", 128)),
        linear_v_dim=int(text.get("linear_value_head_dim", 128)),
        conv_kernel=int(text.get("linear_conv_kernel_dim", 4)),
    )
    if shape.rotary_dim % 2:
        raise DonorError("rotary dimension must be even")
    return {"shape": shape.to_dict(), "layer_types": types,
            "vocab_size": int(text.get("vocab_size", config.get("vocab_size", 0))),
            "tie": bool(tie), "model_type": model_type}


def evenly_spaced(depth: int, count: int) -> List[int]:
    """``count`` layer indices from ``0`` to ``depth - 1``, first and last included."""
    if count <= 0 or depth <= 0:
        return []
    if count == 1:
        return [depth - 1]
    if count >= depth:
        return list(range(depth)) + [depth - 1] * (count - depth)
    return [round(i * (depth - 1) / (count - 1)) for i in range(count)]


@dataclass
class Plan:
    """Where each inherited layer goes, read from ``cfg``."""

    name: str
    shape: "object"                    # brain.nn.HybridShape
    layer_types: List[str]
    vocab_size: int
    tie: bool
    workspace: List[int] = field(default_factory=list)    # donor layer per workspace layer
    reading: List[int] = field(default_factory=list)      # donor layers reading takes
    self_cortex: List[int] = field(default_factory=list)  # donor layer per self-cortex layer

    @property
    def depth(self) -> int:
        """How many layers the donor has."""
        return len(self.layer_types)

    def kinds(self, layers: Sequence[int]) -> List[str]:
        """The kind of each donor layer in ``layers``, in order."""
        return [self.layer_types[i] for i in layers]


def record(cfg, arch: Optional[Dict[str, object]] = None) -> str:
    """The JSON ``cfg.donor_shape`` keeps: the donor's architecture and where its layers
    went, so the brain rebuilds from its sidecar alone."""
    arch = dict(arch or architecture(read_config(donor_name(cfg))))
    depth = len(arch["layer_types"])
    arch["name"] = donor_name(cfg)
    arch["workspace"] = evenly_spaced(depth, int(cfg.transformer_layers))
    arch["reading"] = list(range(min(int(cfg.text_encoder_layers), depth)))
    arch["self"] = evenly_spaced(depth, self_cortex_depth(cfg))
    return json.dumps(arch, sort_keys=True)


def self_cortex_depth(cfg) -> int:
    """The self cortex's depth (``cfg.self_cortex_layers``), resolved and kept the first time:
    -1 means as deep as the workspace is then (the human proportion, docs/brain-anatomy.md),
    and is written back so a workspace grown later does not move it."""
    layers = int(getattr(cfg, "self_cortex_layers", -1))
    if layers < 0:
        layers = int(cfg.transformer_layers)
        try:
            cfg.self_cortex_layers = layers
        except (AttributeError, dataclasses.FrozenInstanceError):   # a frozen config: computed each time
            pass
    return layers


def _grown_plan(recorded: List[int], count: int, depth: int) -> List[int]:
    """A stack's donor layers when it has ``count`` layers and ``recorded`` were planned: a
    layer grown since is a copy of the last, so it repeats the last layer's type."""
    return recorded[:count] + [recorded[-1] if recorded else depth - 1] * max(count - len(recorded), 0)


def plan(cfg) -> Plan:
    """The plan for ``cfg``'s brain. Fills ``cfg.donor_shape`` in place (from the
    donor's config) the first time, so the sidecar written later records it."""
    from ..nn import HybridShape

    if not enabled(cfg):
        raise DonorError("this brain grows its language (no language_init=donor:...)")
    if not (getattr(cfg, "donor_shape", "") or "").strip():
        cfg.donor_shape = record(cfg)
    data = json.loads(cfg.donor_shape)
    shape = HybridShape.from_dict(data["shape"])
    if int(cfg.model_dim) != shape.hidden:
        raise DonorError(
            f"the core's width follows the donor's hidden size: model_dim must be "
            f"{shape.hidden}, not {cfg.model_dim} (donor.resolve sets it; or --set "
            f"model_dim={shape.hidden})")
    types = list(data["layer_types"])
    recorded = list(data.get("workspace") or evenly_spaced(len(types), cfg.transformer_layers))
    # A workspace grown (or shrunk) since the plan was recorded: a grown layer is a copy
    # of the last, so it repeats the last layer's type.
    count = int(cfg.transformer_layers)
    workspace = _grown_plan(recorded, count, len(types))
    reading = list(range(min(int(cfg.text_encoder_layers), len(types))))
    # The self cortex's plan, recorded the first time a brain has one (a life from before it
    # records it as it gains one), so its layers keep their kinds when it grows.
    depth = self_cortex_depth(cfg)
    if "self" not in data:
        data["self"] = evenly_spaced(len(types), depth)
        try:
            cfg.donor_shape = json.dumps(data, sort_keys=True)
        except (AttributeError, dataclasses.FrozenInstanceError):
            pass
    self_cortex = _grown_plan(list(data["self"]), depth, len(types))
    return Plan(name=str(data.get("name") or donor_name(cfg)), shape=shape,
                layer_types=types, vocab_size=int(data.get("vocab_size", 0)),
                tie=bool(data.get("tie", False)), workspace=workspace, reading=reading,
                self_cortex=self_cortex)


def resolve(cfg, log: Callable[[str], None] = print):
    """``cfg`` for a NEW brain that inherits from its donor: the core's width set to the
    donor's hidden size (and the head count to one that divides it), the architecture
    recorded. A brain that grows its language is returned unchanged."""
    if not enabled(cfg):
        return cfg
    arch = architecture(read_config(donor_name(cfg)))
    hidden = int(arch["shape"]["hidden"])
    if hidden % 4:
        raise DonorError(f"hidden size {hidden} is not divisible by 4 (2-D positions need it)")
    heads = max(int(cfg.transformer_heads), 1)
    while hidden % heads:
        heads -= 1
    changed = dataclasses.replace(cfg, model_dim=hidden, transformer_heads=max(heads, 1),
                                  donor_shape="")
    changed.donor_shape = record(changed, arch)
    if hidden != cfg.model_dim:
        log(f"Language: inherited from {donor_name(cfg)} — the core's width follows its "
            f"hidden size, {cfg.model_dim} → {hidden}.")
    return changed


# ---------------------------------------------------------------- the regions
def stack_for(cfg, part: str):
    """A region's inherited stack (``reading``, ``workspace`` or ``self``: the self cortex),
    or None for a brain that grows its language. Built with the donor's block types;
    ``graft`` fills it."""
    if not enabled(cfg):
        return None
    from ..nn import HybridStack

    layout = plan(cfg)
    layers = {"reading": layout.reading, "self": layout.self_cortex}.get(part, layout.workspace)
    return HybridStack(layout.shape, layout.kinds(layers), entry=(part != "reading"),
                       gradient_checkpointing=bool(getattr(cfg, "gradient_checkpointing", False)))


def speech(cfg):
    """Broca's area with the donor's whole decoder, or None for a grown brain."""
    if not enabled(cfg):
        return None
    return GraftedSpeech(cfg, plan(cfg))


def _speech_base():
    from .language_production import LanguageProductionCortex

    return LanguageProductionCortex


#: How loud its own state enters inherited speech at birth, against a word's 1. Learned from there.
PREFIX_GAIN = 0.05


class GraftedSpeech(_speech_base()):
    """Language production over the donor's decoder (``brain/nn.py`` HybridStack).

    The same contract as ``LanguageProductionCortex`` — prefix from the brain's state
    and workspace, teacher-forced logits, chunked loss, cached generation — with the
    donor's blocks in place of the grown ones and its rotary positions in place of the
    added sinusoids. With no prefix (``language_model``) it computes exactly the
    donor's next-token distribution until training moves it.
    """

    repeat_guard = True                   # its tokens are words: keep replies from looping
    #: Speak in English letters only: the donor knows many scripts, and a young brain's speech
    #: wanders between them. What it hears, reads and learns from is not limited.
    english_only = True

    #: It continues a text when it is given one (``brain/agency/talk.py``): one line of a talk.
    converses = True

    def _begin(self, prefix: torch.Tensor) -> torch.Tensor:
        opening = self.__dict__.get("_opening")
        if not opening:
            return prefix
        self.__dict__["_first"] = True
        ids = torch.tensor([list(opening)], dtype=torch.long, device=prefix.device).expand(prefix.shape[0], -1)
        return torch.cat([prefix, self.embedding(ids).to(prefix.dtype)], dim=1)

    def _new_lines(self, device) -> torch.Tensor:
        """Which tokens hold a line break: in a talk, the end of its turn."""
        breaks = self.__dict__.get("_breaks")
        if breaks is None or breaks.device != device:
            strings = _strings_if_any(self.cfg)
            breaks = (torch.zeros(self.embedding.weight.shape[0], dtype=torch.bool, device=device) if strings is None
                      else torch.tensor([t is not None and "\u010a" in t for t in strings], dtype=torch.bool, device=device))
            self.__dict__["_breaks"] = breaks
        return breaks

    def _ending(self, token: torch.Tensor) -> torch.Tensor:
        if not self.__dict__.get("_opening"):
            return token
        self.__dict__["_first"] = False
        return torch.where(self._new_lines(token.device)[token], torch.full_like(token, self.pad_id), token)

    def _speakable(self, step: torch.Tensor) -> torch.Tensor:
        """``step`` with every token of another script (or part of one of its letters) ruled out,
        and in a talk no empty turn."""
        if self.__dict__.get("_opening") and self.__dict__.get("_first"):
            step = step.masked_fill(self._new_lines(step.device), float("-inf"))
            step[:, self.pad_id] = float("-inf")
        if not self.english_only:
            return step
        barred = self.__dict__.get("_barred")
        if barred is None or barred.device != step.device:
            strings = _strings_if_any(self.cfg)
            # A brain whose ids are not the donor's tokens (bytes, or a stand-in tokenizer) has no
            # scripts to bar: nothing is ruled out.
            barred = (torch.zeros(step.shape[-1], dtype=torch.bool, device=step.device) if strings is None
                      else torch.tensor([not in_english_letters(t) for t in strings], dtype=torch.bool,
                                        device=step.device))
            self.__dict__["_barred"] = barred
        return step.masked_fill(barred, float("-inf"))

    def __init__(self, cfg, layout: Plan):
        nn.Module.__init__(self)
        from ..data.tokenizer import tokenizer_for
        from ..nn import HybridStack, RMSNorm, ZeroCenteredRMSNorm

        self.cfg = cfg
        dim = cfg.model_dim
        self.max_tokens = cfg.text_tokens
        tokenizer = tokenizer_for(cfg)
        self.vocab_size = tokenizer.vocab_size
        self.pad_id = tokenizer.pad_id
        self.embedding = nn.Embedding(tokenizer.vocab_size, dim, padding_idx=tokenizer.pad_id)
        # Its own, trained from scratch: what puts the brain's state and workspace into
        # the donor's stream, at the scale of the donor's embeddings (``graft`` sets the
        # norm's gain to that scale).
        self.state_proj = nn.Linear(dim, dim)
        self.context_proj = nn.Linear(dim, dim)
        self.prefix_norm = RMSNorm(dim)
        self.blocks = HybridStack(layout.shape, layout.layer_types,
                                  gradient_checkpointing=bool(getattr(cfg, "gradient_checkpointing", False)))
        self.norm = ZeroCenteredRMSNorm(dim, eps=layout.shape.eps)
        self.head = nn.Linear(dim, tokenizer.vocab_size)
        self.tied = bool(layout.tie)
        if self.tied:
            # One lexicon, as the project ties it — the donor ties it too.
            self.head.weight = self.embedding.weight
        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.embedding.weight[tokenizer.pad_id].zero_()

    def _trunk(self, sequence: torch.Tensor, offset: int = 0, caches=None):
        # Caches are kept whenever no gradient is wanted (conversation, generation): a
        # reference to tensors computed anyway. In training they are not.
        hidden, updated = self.blocks.run(sequence, caches=caches, offset=offset,
                                          want_cache=not torch.is_grad_enabled())
        return self.norm(hidden), updated

    def _prefix(self, state: torch.Tensor, context: Optional[torch.Tensor]) -> torch.Tensor:
        """``LanguageProductionCortex._prefix``'s: ``state`` ``[B, D]`` or ``[B, K, D]``, the context's
        tokens before it."""
        projected = self.prefix_norm(self.state_proj(state))
        projected = projected.unsqueeze(1) if projected.dim() == 2 else projected
        if context is None or context.numel() == 0:
            return projected
        return torch.cat([self.prefix_norm(self.context_proj(context)), projected], dim=1)


# ------------------------------------------------------------------- weights
class DonorWeights:
    """The donor's tensors, read one at a time from its safetensors."""

    TEXT_PREFIXES = ("model.language_model.", "model.", "language_model.model.", "")

    def __init__(self, folder: Path):
        from safetensors import safe_open

        self.folder = Path(folder)
        index = self.folder / "model.safetensors.index.json"
        if index.exists():
            weight_map = json.loads(index.read_text())["weight_map"]
        else:
            files = sorted(self.folder.glob("*.safetensors"))
            if not files:
                raise DonorError(f"no safetensors in {self.folder}")
            weight_map = {}
            for file in files:
                with safe_open(str(file), framework="pt") as handle:
                    weight_map.update({key: file.name for key in handle.keys()})
        self.weight_map: Dict[str, str] = weight_map
        self._open: Dict[str, object] = {}
        self._safe_open = safe_open
        self.prefix = next((p for p in self.TEXT_PREFIXES
                            if f"{p}embed_tokens.weight" in weight_map), None)
        if self.prefix is None:
            raise DonorError(f"no token embedding in {self.folder}'s weights")

    def has(self, name: str, text: bool = True) -> bool:
        """Whether the donor's weights hold ``name`` (under its text model's prefix unless ``text`` is
        False)."""
        return ((self.prefix + name) if text else name) in self.weight_map

    def get(self, name: str, text: bool = True) -> torch.Tensor:
        """The donor's tensor ``name`` (under its text model's prefix unless ``text`` is False), read from
        its safetensors file, which stays open for the next read. Raises ``DonorError`` when it has
        none."""
        key = (self.prefix + name) if text else name
        file = self.weight_map.get(key)
        if file is None:
            raise DonorError(f"{key} is not in the donor's weights")
        if file not in self._open:
            self._open[file] = self._safe_open(str(self.folder / file), framework="pt")
        return self._open[file].get_tensor(key)


#: Donor tensor names (relative to its layer) for each brain parameter of a block.
_COMMON = {"attention_norm.weight": "input_layernorm.weight",
           "ffn_norm.weight": "post_attention_layernorm.weight",
           "ffn.gate_proj.weight": "mlp.gate_proj.weight",
           "ffn.up_proj.weight": "mlp.up_proj.weight",
           "ffn.down_proj.weight": "mlp.down_proj.weight"}
_LINEAR = {"attention.in_proj_qkv.weight": "linear_attn.in_proj_qkv.weight",
           "attention.in_proj_z.weight": "linear_attn.in_proj_z.weight",
           "attention.in_proj_b.weight": "linear_attn.in_proj_b.weight",
           "attention.in_proj_a.weight": "linear_attn.in_proj_a.weight",
           "attention.conv1d.weight": "linear_attn.conv1d.weight",
           "attention.dt_bias": "linear_attn.dt_bias",
           "attention.A_log": "linear_attn.A_log",
           "attention.norm.weight": "linear_attn.norm.weight",
           "attention.o_proj.weight": "linear_attn.out_proj.weight"}
_FULL = {f"attention.{w}.{p}": f"self_attn.{w}.{p}"
         for w in ("q_proj", "k_proj", "v_proj", "o_proj") for p in ("weight", "bias")}
_FULL.update({"attention.q_norm.weight": "self_attn.q_norm.weight",
              "attention.k_norm.weight": "self_attn.k_norm.weight"})


def layer_names(kind: str) -> Dict[str, str]:
    """Brain parameter name to donor tensor name (relative to the layer), for a block of ``kind``."""
    return {**_COMMON, **(_LINEAR if kind == "linear_attention" else _FULL)}


@torch.no_grad()
def copy_layer(block: nn.Module, weights: DonorWeights, index: int) -> int:
    """Donor layer ``index`` into ``block``; returns the parameters copied."""
    mine = dict(block.named_parameters())
    copied = 0
    for name, theirs in layer_names(block.kind).items():
        if name not in mine:
            continue
        tensor = weights.get(f"layers.{index}.{theirs}")
        target = mine[name]
        if tuple(tensor.shape) != tuple(target.shape):
            raise DonorError(f"layer {index} {theirs}: {tuple(tensor.shape)} does not fit "
                             f"{tuple(target.shape)}")
        target.copy_(tensor.to(target.dtype))
        copied += target.numel()
    return copied


# ---------------------------------------------------------------- vocabulary
def in_english_letters(token: Optional[str]) -> bool:
    """Whether a token string (byte-level: a space is ``Ġ``, a new line ``Ċ``) is plain ASCII, as
    English is written. Tokens the brain added (``None``) and markers such as ``<|im_end|>`` are."""
    return token is None or all(" " <= c <= "~" or c in "\u0120\u010a\u0109\u010d" for c in token)


def _strings_if_any(cfg) -> Optional[List[Optional[str]]]:
    """The brain's ids as token strings (``_token_strings``), or None where it has none to give: a brain
    that reads bytes, or one whose tokenizer cannot name its tokens (a stand-in's)."""
    try:
        return _token_strings(cfg)[0]
    except (DonorError, AttributeError, OSError, ValueError):
        return None


def _token_strings(cfg) -> Tuple[List[Optional[str]], str]:
    """The brain's ids as token strings, and what kind of vocabulary it is."""
    from ..data.subvocab import _Vocabulary
    from ..data.tokenizer import ByteTokenizer, tokenizer_for

    tokenizer = tokenizer_for(cfg)
    if isinstance(tokenizer, ByteTokenizer):
        raise DonorError("this brain reads bytes, which are not the donor's tokens: a brain "
                         "that inherits language must speak its teacher's vocabulary "
                         "(hf:<teacher> or a sub: cut of it)")
    inner = getattr(tokenizer, "_inner", tokenizer)
    subvocab = getattr(tokenizer, "subvocab", None)
    ids = list(subvocab.kept) if subvocab is not None else list(range(tokenizer.vocab_size))
    strings = _Vocabulary(inner).tokens(ids)
    strings += [None] * (tokenizer.vocab_size - len(strings))   # tokens the brain added
    return strings, ("cut" if subvocab is not None else "full")


def _donor_vocabulary(folder: Path) -> Optional[Dict[str, int]]:
    path = Path(folder) / "tokenizer.json"
    if not path.exists():
        return None
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path)).get_vocab(with_added_tokens=True)


def vocabulary_rows(cfg, folder: Path, donor_rows: int) -> Tuple[torch.Tensor, str]:
    """For each brain id, the donor row it starts from (-1: none), and how it was found.

    By token string against the donor's own tokenizer: the same tokenizer gives the
    identity, a ``sub:`` cut gives row selection. Refused if the donor lacks rows for
    more than ``1 - COVERAGE`` of the brain's tokens — then it is not the teacher's family.
    """
    strings, kind = _token_strings(cfg)
    vocabulary = _donor_vocabulary(folder)
    if vocabulary is None:
        raise DonorError(f"{folder} has no tokenizer.json to match the brain's tokens against")
    rows = torch.tensor([vocabulary.get(s, -1) if s is not None else -1 for s in strings],
                        dtype=torch.long)
    rows = rows.masked_fill(rows >= donor_rows, -1)
    known = sum(s is not None for s in strings)
    found = int((rows >= 0).sum())
    if known == 0 or found < COVERAGE * known:
        raise DonorError(
            f"the donor has rows for {found:,} of the brain's {known:,} tokens: it does not "
            f"speak the brain's vocabulary (its teacher's family), so distillation and "
            f"inheritance would disagree")
    identity = bool(torch.equal(rows[rows >= 0], torch.arange(len(rows))[rows >= 0]))
    how = ("the same ids" if identity else
           "row selection through the cut" if kind == "cut" else "matched by token")
    return rows, how


# ------------------------------------------------------------------- grafting
def _size(count: int) -> str:
    return f"{count / 1e9:.2f}B" if count >= 1e8 else f"{count / 1e6:.1f}M"


def _rms(table: torch.Tensor) -> float:
    return float(table.float().pow(2).mean(dim=-1).sqrt().mean())


@torch.no_grad()
def graft(model, cfg, log: Callable[[str], None] = print) -> Dict[str, object]:
    """Copy the donor's weights into a NEW brain built with ``language_init=donor:``.

    Returns what was inherited. Never called on a brain that has lived: its language is
    what it learned (``LifespanTrainer.begin_life``)."""
    layout = plan(cfg)
    folder = locate(layout.name)
    weights = DonorWeights(folder)
    speaking = model.language_production
    if not isinstance(speaking, GraftedSpeech):
        raise DonorError("this brain was not built to inherit language (language_init)")
    embedding = weights.get("embed_tokens.weight")
    rows, how = vocabulary_rows(cfg, folder, embedding.shape[0])
    chosen = rows >= 0
    table = speaking.embedding.weight
    table[chosen] = embedding[rows[chosen]].to(table)
    inherited = {"lexicon_rows": int(chosen.sum()), "vocabulary": how}
    if not speaking.tied:
        if weights.has("lm_head.weight", text=False):
            head = weights.get("lm_head.weight", text=False)
        else:
            head = embedding
        speaking.head.weight[chosen] = head[rows[chosen]].to(speaking.head.weight)

    count = 0
    for index, block in enumerate(speaking.blocks.layers):
        count += copy_layer(block, weights, index)
    speaking.norm.weight.copy_(weights.get("norm.weight").to(speaking.norm.weight.dtype))
    count += speaking.norm.weight.numel()
    inherited["speech_layers"] = len(speaking.blocks.layers)

    reading = getattr(model.language_cortex, "transformer", None)
    for index, block in zip(layout.reading, getattr(reading, "layers", [])):
        count += copy_layer(block, weights, index)
    inherited["reading_layers"] = len(getattr(reading, "layers", []))
    workspace = model.prefrontal_cortex.workspace
    for index, block in zip(layout.workspace, workspace.layers):
        count += copy_layer(block, weights, index)
    inherited["workspace_layers"] = list(layout.workspace[: len(workspace.layers)])
    selfish = getattr(getattr(model, "self_cortex", None), "stack", None)
    if selfish is not None and hasattr(selfish, "layers"):
        for index, block in zip(layout.self_cortex, selfish.layers):
            count += copy_layer(block, weights, index)
    inherited["self_cortex_layers"] = list(layout.self_cortex[: len(getattr(selfish, "layers", []))])

    # What the brain's own inputs to these stacks are scaled to: the donor's embeddings.
    scale = _rms(embedding)
    # Its state's way into speech is untrained: at full strength it drowns the words.
    speaking.prefix_norm.weight.fill_(scale * PREFIX_GAIN)
    for stack in (workspace, selfish):
        if getattr(stack, "entry", None) is not None:
            stack.entry.weight.fill_(scale)
    inherited["entry_scale"] = scale
    inherited["parameters"] = count + int(chosen.sum()) * table.shape[1]
    trainable = sum(p.numel() for p in {id(q): q for q in model.parameters()}.values()
                    if p.requires_grad)
    log(f"Language: inherited from {layout.name} — {inherited['lexicon_rows']:,} lexicon "
        f"rows ({how}); speech takes all {inherited['speech_layers']} of its layers and its "
        f"head, reading its first {inherited['reading_layers']}, the workspace layers "
        f"{inherited['workspace_layers']}, the self cortex layers "
        f"{inherited['self_cortex_layers']}: {_size(inherited['parameters'])} of "
        f"{_size(trainable)} trainable. All of it trainable — the being's own from "
        f"here; the self's regions around its cortex, memory, choosing, drives and feelings "
        f"are grown.")
    return inherited


# ---------------------------------------------------------------- reporting
def parameter_table(model) -> List[Tuple[str, int, int]]:
    """``(region, trainable, of which inherited-from-the-donor)`` for a donor brain."""
    from ..nn import HybridStack

    shared = {id(p) for p in model.language_production.embedding.parameters()}
    rows = []
    for name, region in model.named_children():
        if region is None:
            continue
        total = inherited = 0
        for module in region.modules():
            if isinstance(module, HybridStack):
                inherited += sum(p.numel() for n, p in module.named_parameters()
                                 if not n.startswith("entry"))
        for parameter in region.parameters():
            total += parameter.numel()
        if name == "language_production":
            # Beside its blocks, speech inherits the lexicon (and an untied head) and its
            # final norm: ``graft`` copies all of them.
            inherited += model.language_production.embedding.weight.numel()
            inherited += model.language_production.norm.weight.numel()
            if not model.language_production.tied:
                inherited += model.language_production.head.weight.numel()
        if name == "language_cortex":
            # The shared lexicon is counted once, under speech.
            total -= sum(p.numel() for p in region.parameters() if id(p) in shared)
        rows.append((name, total, inherited))
    return rows


def add_argument(parser: argparse.ArgumentParser, dest: str = "set") -> None:
    """``--language-init donor:<model>``, appended to ``--set``."""

    class _Init(argparse.Action):
        def __call__(self, parser, namespace, value, option_string=None):
            value = str(value).strip()
            if value and value not in ("grown", "none") and not value.startswith(PREFIX):
                parser.error(f"--language-init takes donor:<model> (or grown), not {value!r}")
            items = list(getattr(namespace, self.dest, None) or [])
            items.append("language_init=" + ("" if value in ("grown", "none") else value))
            setattr(namespace, self.dest, items)

    parser.add_argument(
        "--language-init", dest=dest, action=_Init, default=argparse.SUPPRESS,
        metavar="donor:<model>",
        help="new runs: begin reading, speech and the workspace from a pretrained open "
             "model of the teacher's family (e.g. donor:Qwen/Qwen3.5-2B); the self, memory, "
             "choosing and feelings stay grown (docs/language.md)")
