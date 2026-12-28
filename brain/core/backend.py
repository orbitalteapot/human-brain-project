"""One interface over two kinds of language core.

The project began on the principle that no weight is borrowed. That principle
produces an interesting artifact and it does not produce a system that can watch a
film and tell you what happened — the reachable ceiling from scratch on one consumer
GPU is a small, coherent model with no world knowledge to reason with.

So the core is pluggable rather than chosen once:

``ScratchCore``  our own ``LanguageCore``, every weight trained by you.
``OpenCore``     an open-weights decoder loaded through ``transformers``, optionally
                 quantized to 4-bit so a 14B model occupies about 9 GB.

Everything downstream — the projector, the film memory, the question answerer —
talks to whichever is loaded through the same six methods. Swapping cores is a
config change, not a rewrite, so the two can be compared on the same evaluation
rather than argued about.

A note on the VRAM budget, which is the whole constraint. Answering questions about
a film is *inference*, and inference is cheap: a 4-bit 14B core is ~9 GB, a SigLIP
vision tower ~0.8 GB, Whisper-small ~0.5 GB, and a 32k KV cache under GQA ~2 GB.
That is comfortably inside 16 GB and leaves room to spare at 32 GB. Training the
core from scratch is what does not fit, which is exactly why the option to borrow
one exists.

Quantization is asked for, not assumed. ``bitsandbytes``, the library behind 4- and
8-bit weights here, has historically shipped no aarch64 wheel — the architecture of the
Grace Blackwell machine this project is sized for — and has lagged new GPU generations.
So an open core walks a fallback chain, 4-bit, then 8-bit, then unquantized, and every
step down is printed with its reason and its memory cost. The core that comes back
records what it actually is (``quantization``) and what it actually occupies
(``resident_bytes``, measured from its tensors), so nothing downstream has to trust the
flag it asked with.
"""

from __future__ import annotations

import gc
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import CORE_PRESETS, CoreConfig, LanguageCore
from .tokenizer import BPETokenizer, ByteTokenizer, HFTokenizer, encode_batch


# What a request for an open core may degrade to, in order, when the format asked for
# cannot be had. Each step down costs memory rather than quality: NF4 and LLM.int8 sit
# close to the unquantized model, so a bf16 teacher teaches at least as well as a 4-bit
# one. It is bigger — and, where bandwidth binds, slower to read — which is why every
# step is announced.
FALLBACKS = {
    "4bit": ("4bit", "8bit", "none"),
    "8bit": ("8bit", "none"),
    "none": ("none",),
}

# The library each format needs. When it will not import, every format that needs it
# is skipped in one step — trying 8-bit after bitsandbytes failed to import for 4-bit
# would only print the same reason twice.
_LIBRARY = {"4bit": "bitsandbytes", "8bit": "bitsandbytes", "none": None}

# Bytes per weight of a linear layer once quantized. NF4 packs two weights a byte and,
# with double quantization, adds an 8-bit scale per 64 weights and an fp32 scale per
# 256 of those; LLM.int8 is a byte a weight plus an fp32 scale per row, which rounds to
# nothing. Embeddings, norms, biases and the output head are left alone by
# bitsandbytes and stay in the compute dtype. Used only for estimates made *before*
# loading; every figure reported afterwards is measured.
_LINEAR_BYTES = {"4bit": 0.5 + 1 / 64 + 4 / (64 * 256), "8bit": 1.0}

GB = 2 ** 30   # as brain/hardware.py counts a card's memory

_DTYPE_NAMES = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


class CoreTooLarge(RuntimeError):
    """A core refused because it would exceed ``CoreSpec.max_resident_gb``.

    Its own type so a caller can tell "this would not fit beside what shares the
    memory" from "this could not be loaded at all" — the remedies differ.
    """


class _LibraryMissing(RuntimeError):
    """The library a quantization format needs will not import."""


@dataclass
class CoreSpec:
    """How to build the language core.

    ``kind='scratch'``  train it yourself; ``preset`` names the size.
    ``kind='open'``     load open weights; ``name`` is the model id.
    """

    kind: str = "scratch"
    preset: str = "350m"
    name: str = ""
    tokenizer_path: str = ""
    quantize: str = "none"     # none | 4bit | 8bit — open cores only; see FALLBACKS
    device: str = "auto"
    dtype: str = "auto"
    max_context: int = 0       # 0 = the model's own; larger applies RoPE scaling
    # Open cores only: refuse a load that would occupy more than this, in GB; 0 = no
    # cap. Checked against an estimate before loading and the measurement after.
    max_resident_gb: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in {"scratch", "open"}:
            raise ValueError("core kind must be 'scratch' or 'open'")
        # An unknown format is an error, not a quiet unquantized load — that would be
        # exactly the silent degradation the fallback chain exists to prevent.
        if self.quantize not in FALLBACKS:
            raise ValueError(
                f"unknown quantization {self.quantize!r}; try {sorted(FALLBACKS)}"
            )
        if self.max_resident_gb < 0:
            raise ValueError("max_resident_gb must be 0 (no cap) or positive")
        if self.kind == "open" and not self.name:
            raise ValueError("an open core needs a model name")
        if self.kind == "scratch" and self.preset not in CORE_PRESETS:
            raise ValueError(f"unknown preset {self.preset!r}; try {sorted(CORE_PRESETS)}")


#: Where an open core asked for at ``auto`` loads, when this variable names a device (``cuda:1``):
#: on a rented machine of several cards, the trip's teacher on a card of its own, so the brain has
#: card 0 whole (``brain/trip.py`` ``trip_teacher``). Unset, ``auto`` is as before: the GPU, or
#: across the GPUs as ``accelerate`` spreads a model too large for one.
OPEN_CORE_DEVICE = "HBP_OPEN_CORE_DEVICE"


def resolve_device(request: str = "auto") -> torch.device:
    """``request`` as a device; ``"auto"`` is the GPU when there is one, else
    the CPU."""
    if request != "auto":
        return torch.device(request)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def open_core_device(request: str = "auto") -> str:
    """The device an open core asked for at ``request`` loads on: ``request`` itself unless it is
    ``auto`` and ``OPEN_CORE_DEVICE`` names a card this machine has (an index past its cards is
    said and ignored); else ``auto``."""
    import os

    named = (os.environ.get(OPEN_CORE_DEVICE) or "").strip()
    if request != "auto" or not named:
        return request
    try:
        wanted = torch.device(named)
    except RuntimeError:
        print(f"{OPEN_CORE_DEVICE}={named!r} is not a device: the open core loads as auto")
        return request
    if wanted.type == "cuda" and (not torch.cuda.is_available()
                                  or (wanted.index or 0) >= torch.cuda.device_count()):
        print(f"{OPEN_CORE_DEVICE}={named}: this machine has no such card; the open core loads as auto")
        return request
    return named


class Core(nn.Module):
    """Base class fixing the contract every core honours."""

    tokenizer: object
    hidden_size: int
    # What the weights are actually stored as. For an open core this is what loaded,
    # which is not necessarily what was asked for; a scratch core is never quantized.
    quantization: str = "none"

    @property
    def device(self) -> torch.device:
        """The device its parameters are on (the first parameter's)."""
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        """The dtype its parameters are stored in (the first parameter's)."""
        return next(self.parameters()).dtype

    @property
    def resident_bytes(self) -> int:
        """Memory the core's tensors occupy, measured now. See ``resident_bytes``."""
        return resident_bytes(self)

    def describe(self) -> str:
        """What the core is stored as and what it costs, in one phrase."""
        return (
            f"{format_label(self.quantization, self.dtype)}, "
            f"{self.resident_bytes / GB:.1f} GB resident"
        )

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token embeddings ``[B, T, hidden]`` for ``input_ids``: what the vision
        projector's tokens are interleaved with."""
        raise NotImplementedError

    def forward(self, **kwargs) -> torch.Tensor:
        """Logits ``[B, T, vocab]`` for ``input_ids`` or ``inputs_embeds`` (with an
        optional ``padding_mask``)."""
        raise NotImplementedError

    def generate_ids(self, **kwargs) -> torch.Tensor:
        """Sample a continuation; returns only the new token ids ``[B, new]``."""
        raise NotImplementedError

    # --------------------------------------------------------------- convenience
    def generate_text(self, max_new_tokens: int = 128, **kwargs) -> List[str]:
        """Sample a continuation (as ``generate_ids``) and decode each row to text."""
        ids = self.generate_ids(max_new_tokens=max_new_tokens, **kwargs)
        return [self.tokenizer.decode(row.tolist()) for row in ids]

    @torch.no_grad()
    def encode_text(self, texts: Sequence[str], max_length: int = 512) -> torch.Tensor:
        """A vector per text, for episodic retrieval.

        Mean-pooled final hidden states over real tokens only. Pooling *with* the pad
        positions included would make the vector depend on how long the batch's
        longest neighbour happened to be, which silently degrades recall.
        """
        was_training = self.training
        self.eval()
        try:
            ids, mask = encode_batch(
                self.tokenizer, list(texts), max_length, add_eos=False, device=self.device
            )
            hidden = self.last_hidden(ids, mask)
            weights = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
            return F.normalize(pooled.float(), dim=-1)
        finally:
            self.train(was_training)

    def last_hidden(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Final hidden states ``[B, T, hidden]`` for right-padded ``input_ids``;
        ``mask`` marks the real tokens."""
        raise NotImplementedError


class ScratchCore(Core):
    """Our own transformer. Every weight trained by you."""

    def __init__(self, cfg: CoreConfig, tokenizer):
        super().__init__()
        self.model = LanguageCore(cfg)
        self.tokenizer = tokenizer
        self.hidden_size = cfg.dim
        self.cfg = cfg

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token embeddings from its own embedding table."""
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Logits from its own transformer (no cache)."""
        logits, _ = self.model(
            input_ids=input_ids, inputs_embeds=inputs_embeds, padding_mask=padding_mask
        )
        return logits

    def last_hidden(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Final hidden states. ``mask`` is not needed: padding is on the right and
        attention is causal, so no real token sees a pad, and ``encode_text`` pools only
        real tokens."""
        return self.model.hidden_states(input_ids=input_ids)

    def generate_ids(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        greedy: bool = False,
    ) -> torch.Tensor:
        """Sample with its own ``generate``, stopping a row at the tokenizer's end
        of sequence."""
        return self.model.generate(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            greedy=greedy,
            eos_id=self.tokenizer.eos_id,
        )


class OpenCore(Core):
    """An open-weights decoder, loaded through ``transformers``.

    ``inputs_embeds`` is the reason this wrapper is thin: every ``transformers``
    causal LM accepts it, which is exactly the hook the vision projector needs to
    put a frame of film into the same sequence as the question about it.
    """

    def __init__(
        self,
        model,
        tokenizer,
        quantization: str = "none",
        requested: Optional[str] = None,
        downgrades: Sequence[str] = (),
    ):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.hidden_size = model.config.hidden_size
        self.quantization = quantization
        self.requested_quantization = requested or quantization
        # One printed line per step down the fallback chain, kept so a caller that
        # missed the console can still find out why the core is not what it asked for.
        self.downgrades = list(downgrades)

    def describe(self) -> str:
        """As ``Core.describe``, and also what was asked for when the format fell back,
        and whether ``accelerate`` spilled layers to the CPU or disk."""
        text = super().describe()
        if self.quantization != self.requested_quantization:
            text += f" — asked for {self.requested_quantization}"
        device_map = getattr(self.model, "hf_device_map", None) or {}
        placements = {str(where) for where in device_map.values()}
        spilled = sorted(placements & {"cpu", "disk"})
        if spilled and placements - {"cpu", "disk"}:
            # accelerate fills the GPU and spills the rest without a word. On a discrete
            # card every forward pass then streams those layers across the bus.
            text += f", partly offloaded to {' and '.join(spilled)}"
        return text

    @classmethod
    def load(cls, spec: CoreSpec) -> "OpenCore":
        """Load the weights in the format asked for, or the nearest one that works.

        Walks ``FALLBACKS[spec.quantize]``. A format is abandoned — with one printed
        line giving the reason and what the next format will cost — when its library
        will not import, when loading raises, or when the loaded model cannot run a
        single token. That last check is the one that matters on new hardware: a
        quantization library can import, and even quantize the weights, on a GPU it has
        no matmul kernels for, and then fail at the first forward pass — for a teacher,
        the first training step, where nothing can fall back any more.

        Two things are never fallen back from. Running out of memory, because every
        later format in the chain is larger. And ``spec.max_resident_gb``: a format that
        would exceed it is refused *before* it is loaded whenever its size can be
        estimated, and otherwise after, against the measured size. On unified memory
        that ordering matters — the pool is the operating system's as well, and running
        it dry need not raise a catchable CUDA error at all.
        """
        tokenizer = HFTokenizer.load(spec.name)
        if spec.dtype != "auto":
            dtype = getattr(torch, spec.dtype)
        else:
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        element = torch.empty((), dtype=dtype).element_size()
        cap = spec.max_resident_gb * GB

        estimated: List[Optional[Footprint]] = []

        def estimate(quantization: str) -> Optional[float]:
            """Bytes ``quantization`` would occupy, estimated once and only on demand."""
            if not estimated:
                try:
                    estimated.append(estimate_footprint(spec.name))
                except Exception as error:
                    estimated.append(None)
                    if cap:
                        print(
                            f"Open core {spec.name}: its size cannot be estimated before "
                            f"loading ({type(error).__name__}: {error}); the "
                            f"{spec.max_resident_gb:g} GB cap is checked against the "
                            f"measured size instead."
                        )
            footprint = estimated[0]
            return None if footprint is None else footprint.bytes(quantization, element)

        def label(quantization: str) -> str:
            return format_label(quantization, dtype)

        def refuse_if_over_cap(quantization: str, failures: Sequence[str]) -> None:
            expected = estimate(quantization) if cap else None
            if expected is not None and expected > cap:
                raise CoreTooLarge(_over_cap(
                    spec, label(quantization), f"would occupy about {expected / GB:.1f} GB",
                    failures,
                ))

        chain = FALLBACKS[spec.quantize]
        downgrades: List[str] = []
        failures: List[str] = []
        index = 0
        refuse_if_over_cap(chain[index], failures)
        while True:
            quantization = chain[index]
            model = None
            try:
                model = cls._load_as(spec, quantization, dtype, tokenizer)
            except Exception as error:
                missing = isinstance(error, _LibraryMissing)
                reason = str(error) if missing else f"{type(error).__name__}: {error}"
                if _out_of_memory(error):
                    raise RuntimeError(
                        f"{spec.name} does not fit as {label(quantization)} ({reason}). Every "
                        f"later format in the fallback chain is larger, so no other is tried: "
                        f"free memory or choose a smaller model."
                    ) from error
                failures.append(f"{quantization}: {reason}")
                skip = index + 1
                while missing and skip < len(chain) and _LIBRARY[chain[skip]] == _LIBRARY[quantization]:
                    skip += 1
                if skip >= len(chain):
                    tried = "; ".join(failures)
                    raise RuntimeError(f"{spec.name} did not load in any format — {tried}") from error
            if model is not None:
                break

            # Released here, after the except block, because until it ends the traceback
            # still holds the frames that hold the failed attempt's weights.
            _release_memory()
            fallback = chain[skip]
            refuse_if_over_cap(fallback, failures)   # before announcing it, not after
            skipped = [label(q) for q in chain[index + 1: skip]]
            also = ""
            if skipped:
                also = f"; {' and '.join(skipped)} need{'s' if len(skipped) == 1 else ''} it too"
            cost = _cost(
                estimate(fallback), estimate(spec.quantize), label(spec.quantize),
                _weight_ratio(fallback, spec.quantize, element),
            )
            line = (
                f"Open core {spec.name}: {label(quantization)} unavailable — {reason}{also}. "
                f"Falling back to {label(fallback)}, {cost}."
            )
            print(line)
            downgrades.append(line)
            index = skip

        core = cls(model, tokenizer, quantization=quantization, requested=spec.quantize,
                   downgrades=downgrades)
        if cap:
            measured = core.resident_bytes
            if measured > cap:
                del core, model
                _release_memory()
                raise CoreTooLarge(_over_cap(
                    spec, label(quantization), f"occupies {measured / GB:.1f} GB, measured",
                    failures,
                ))
        return core

    @staticmethod
    def _load_as(spec: CoreSpec, quantization: str, dtype: torch.dtype, tokenizer):
        """One attempt: the weights in one format, grown for added tokens, run once."""
        library = _LIBRARY[quantization]
        if library is not None:
            try:
                importlib.import_module(library)
            except Exception as error:   # absent, or a wheel built for another platform
                raise _LibraryMissing(
                    f"{library} will not import ({type(error).__name__}: {error})"
                ) from error

        from transformers import AutoModelForCausalLM

        kwargs: dict = {"dtype": dtype}
        if quantization in _LINEAR_BYTES:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=quantization == "4bit",
                load_in_8bit=quantization == "8bit",
                # NF4 with double quantization is the configuration that costs the
                # least quality per byte saved; plain fp4 measurably degrades.
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            kwargs["device_map"] = "auto"
        elif spec.device != "cpu":
            kwargs["device_map"] = "auto"
        where = open_core_device(spec.device)
        if spec.device == "auto" and where not in ("auto", "cpu"):
            # The whole model on that one card (a trip's teacher on its own), not spread by accelerate.
            kwargs["device_map"] = {"": where}

        from ..hub import cached

        model = cached(AutoModelForCausalLM.from_pretrained, spec.name, **kwargs)  # cache only
        try:
            # The <|vision|> placeholder is new to the vocabulary, so the embedding
            # table has to grow to match or the id indexes out of bounds on the first
            # frame.
            if getattr(tokenizer, "added_tokens", 0):
                model.resize_token_embeddings(tokenizer.vocab_size)
            if spec.max_context:
                _extend_context(model, spec.max_context)
            _probe(model, tokenizer)
        except BaseException:
            del model   # this frame stays alive in the traceback; its weights need not
            raise
        return model

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token embeddings from the model's input embedding table."""
        return self.model.get_input_embeddings()(input_ids)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Logits from the model; ``padding_mask`` is passed as its
        ``attention_mask``."""
        out = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=None if padding_mask is None else padding_mask.long(),
        )
        return out.logits

    def last_hidden(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The model's last hidden layer, with ``mask`` as its attention mask."""
        out = self.model(
            input_ids=input_ids, attention_mask=mask.long(), output_hidden_states=True
        )
        return out.hidden_states[-1]

    def generate_ids(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        greedy: bool = False,
    ) -> torch.Tensor:
        """Sample with ``transformers``' ``generate`` and return only the new tokens.
        Greedy decoding passes no temperature or top-p (``transformers`` warns about
        unused ones)."""
        kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=not greedy,
            pad_token_id=self.tokenizer.pad_id,
            eos_token_id=self.tokenizer.eos_id,
        )
        if not greedy:
            kwargs.update(temperature=temperature, top_p=top_p)
        if inputs_embeds is not None:
            out = self.model.generate(inputs_embeds=inputs_embeds, **kwargs)
            # With inputs_embeds there is no prompt in the id space, so generate()
            # already returns only new tokens.
            return out
        out = self.model.generate(input_ids=input_ids, **kwargs)
        return out[:, input_ids.shape[1]:]


def _extend_context(model, target: int) -> None:
    """Apply RoPE scaling so a longer film fits in one context.

    Only touches models whose config exposes rotary settings; anything else is left
    alone rather than silently mis-configured.
    """
    config = model.config
    trained = getattr(config, "max_position_embeddings", 0)
    if not trained or target <= trained:
        return
    factor = target / trained
    if hasattr(config, "rope_scaling"):
        config.rope_scaling = {"rope_type": "linear", "factor": factor}
        config.max_position_embeddings = target


# ------------------------------------------------------------ what a core costs
def format_label(quantization: str, dtype: torch.dtype) -> str:
    """How a format reads in a message: ``4-bit NF4``, ``unquantized bf16``."""
    if quantization == "4bit":
        return "4-bit NF4"
    if quantization == "8bit":
        return "8-bit LLM.int8"
    return f"unquantized {_DTYPE_NAMES.get(dtype, str(dtype).replace('torch.', ''))}"


def resident_bytes(module: nn.Module) -> int:
    """What a module's tensors occupy, measured rather than inferred from a flag.

    Parameters and buffers are counted at the size they are stored in, and a region of
    memory once however many tensors alias it — a tied embedding is one table. A 4-bit
    weight is a packed ``uint8`` tensor with half the elements, so its true cost falls
    out of ``numel * element_size`` with no knowledge of the format, and a layer a
    backend quietly left unquantized shows up as the bytes it really takes. The scales
    bitsandbytes keeps *beside* a quantized weight rather than in the module
    (``quant_state``, ``SCB``) are counted too. A tensor on the meta device occupies
    nothing — a layer offloaded to disk — and is not counted.
    """
    seen = set()
    total = 0
    for tensor in [*module.parameters(), *module.buffers()]:
        for piece in (tensor, *_side_tensors(tensor)):
            if piece.is_meta:
                continue
            size = piece.numel() * piece.element_size()
            key = (str(piece.device), piece.data_ptr(), size) if size else (id(piece),)
            if key not in seen:
                seen.add(key)
                total += size
    return total


def _side_tensors(tensor: torch.Tensor) -> Iterator[torch.Tensor]:
    """Tensors bitsandbytes hangs off a quantized weight instead of registering."""
    for name in ("quant_state", "SCB"):
        yield from _tensors_within(getattr(tensor, name, None))


def _tensors_within(value, depth: int = 0) -> Iterator[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif value is not None and depth < 2 and hasattr(value, "__dict__"):
        # A QuantState: its scales, its code book, and a nested state for the
        # double-quantized scales.
        for item in vars(value).values():
            yield from _tensors_within(item, depth + 1)


@dataclass
class Footprint:
    """A model's size counted from its architecture, before any weight exists."""

    parameters: int     # every parameter, once
    quantizable: int    # the weights of the linear layers bitsandbytes would convert

    def bytes(self, quantization: str, element_size: int) -> float:
        """Estimated bytes in ``quantization``; non-quantized tensors at ``element_size``."""
        if quantization in _LINEAR_BYTES:
            rest = self.parameters - self.quantizable
            return self.quantizable * _LINEAR_BYTES[quantization] + rest * element_size
        return float(self.parameters * element_size)


def estimate_footprint(name: str) -> Footprint:
    """Count an open model's parameters without loading a weight.

    Builds the architecture on the meta device from its config file alone — a few
    kilobytes — so that a format too big for its cap can be refused before a byte of it
    is allocated, rather than discovered by allocating it.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    from ..hub import cached

    config = cached(AutoConfig.from_pretrained, name)
    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(config)
    head = skeleton.get_output_embeddings()
    quantizable = sum(
        module.weight.numel()
        for module in skeleton.modules()
        if isinstance(module, nn.Linear) and module is not head
    )
    return Footprint(sum(p.numel() for p in skeleton.parameters()), quantizable)


@torch.no_grad()
def _probe(model, tokenizer) -> None:
    """Run one token through a freshly loaded model.

    Loading is not computing. A quantization library can import, and even quantize the
    weights, on a GPU it has no matmul kernels for; the failure then arrives at the
    first forward pass. One token here moves it to load time, where there is still a
    fallback. Non-finite logits count as a failure too: a kernel that runs and returns
    NaN is broken, just more quietly.
    """
    token = tokenizer.eos_id if tokenizer.eos_id is not None else 0
    device = next(model.parameters()).device
    logits = model(input_ids=torch.tensor([[int(token)]], device=device)).logits
    if not bool(torch.isfinite(logits.float()).all()):
        raise RuntimeError("a one-token probe produced non-finite logits")


def _out_of_memory(error: BaseException) -> bool:
    """Whether a failed load ran out of memory — where a bigger format cannot help."""
    oom = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
    if isinstance(error, (MemoryError, oom)):
        return True
    text = str(error).lower()
    # bitsandbytes refuses to spill a quantized model to the CPU, in these words.
    return "out of memory" in text or "enough gpu ram" in text


def _release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _weight_ratio(fallback: str, requested: str, element_size: int) -> float:
    """How many times the bytes per weight ``fallback`` costs against ``requested``."""
    return _LINEAR_BYTES.get(fallback, element_size) / _LINEAR_BYTES.get(requested, element_size)


def _cost(fallback: Optional[float], requested: Optional[float], asked: str, ratio: float) -> str:
    """What a fallback will cost: in GB when the size is known, as a ratio when not."""
    if fallback is not None and requested is not None:
        return f"about {fallback / GB:.1f} GB against about {requested / GB:.1f} GB as {asked}"
    return f"about {ratio:.1f}x the weight memory of {asked}"


def _over_cap(spec: CoreSpec, label: str, how: str, failures: Sequence[str]) -> str:
    if failures:
        because = f" (the fallback after {'; '.join(failures)})"
        remedy = f"make {spec.quantize} loadable on this machine, choose a smaller model"
    else:
        because, remedy = "", "choose a smaller model"
    return (
        f"{spec.name} as {label} {how}, over the {spec.max_resident_gb:g} GB cap{because}. "
        f"Refused rather than crowd the memory it would share — {remedy}, or raise "
        f"max_resident_gb."
    )


def build_core(spec: CoreSpec) -> Core:
    """Construct whichever core the spec names."""
    if spec.kind == "open":
        return OpenCore.load(spec)

    cfg = CORE_PRESETS[spec.preset]
    if spec.tokenizer_path and Path(spec.tokenizer_path).exists():
        tokenizer = BPETokenizer.load(spec.tokenizer_path)
    else:
        tokenizer = ByteTokenizer()
    cfg = CoreConfig(**{**cfg.__dict__, "vocab_size": tokenizer.vocab_size})
    if spec.max_context and spec.max_context > cfg.max_position:
        cfg.rope_scaling = spec.max_context / cfg.max_position
    core = ScratchCore(cfg, tokenizer)
    device = resolve_device(spec.device)
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    return core.to(device=device, dtype=dtype)
