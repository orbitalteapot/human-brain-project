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
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import CORE_PRESETS, CoreConfig, LanguageCore
from .tokenizer import BPETokenizer, ByteTokenizer, HFTokenizer, encode_batch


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
    quantize: str = "none"     # none | 4bit | 8bit — open cores only
    device: str = "auto"
    dtype: str = "auto"
    max_context: int = 0       # 0 = the model's own; larger applies RoPE scaling

    def __post_init__(self) -> None:
        if self.kind not in {"scratch", "open"}:
            raise ValueError("core kind must be 'scratch' or 'open'")
        if self.kind == "open" and not self.name:
            raise ValueError("an open core needs a model name")
        if self.kind == "scratch" and self.preset not in CORE_PRESETS:
            raise ValueError(f"unknown preset {self.preset!r}; try {sorted(CORE_PRESETS)}")


def resolve_device(request: str = "auto") -> torch.device:
    if request != "auto":
        return torch.device(request)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Core(nn.Module):
    """Base class fixing the contract every core honours."""

    tokenizer: object
    hidden_size: int

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, **kwargs) -> torch.Tensor:
        raise NotImplementedError

    def generate_ids(self, **kwargs) -> torch.Tensor:
        raise NotImplementedError

    # --------------------------------------------------------------- convenience
    def generate_text(self, max_new_tokens: int = 128, **kwargs) -> List[str]:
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
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits, _ = self.model(
            input_ids=input_ids, inputs_embeds=inputs_embeds, padding_mask=padding_mask
        )
        return logits

    def last_hidden(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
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

    def __init__(self, model, tokenizer):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.hidden_size = model.config.hidden_size

    @classmethod
    def load(cls, spec: CoreSpec) -> "OpenCore":
        from transformers import AutoModelForCausalLM

        tokenizer = HFTokenizer.load(spec.name)
        kwargs: dict = {}
        if spec.dtype != "auto":
            kwargs["dtype"] = getattr(torch, spec.dtype)
        else:
            kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        if spec.quantize in {"4bit", "8bit"}:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=spec.quantize == "4bit",
                load_in_8bit=spec.quantize == "8bit",
                # NF4 with double quantization is the configuration that costs the
                # least quality per byte saved; plain fp4 measurably degrades.
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            kwargs["device_map"] = "auto"
        elif spec.device != "cpu":
            kwargs["device_map"] = "auto"

        model = AutoModelForCausalLM.from_pretrained(spec.name, **kwargs)
        # The <|vision|> placeholder is new to the vocabulary, so the embedding table
        # has to grow to match or the id indexes out of bounds on the first frame.
        if getattr(tokenizer, "added_tokens", 0):
            model.resize_token_embeddings(tokenizer.vocab_size)
        if spec.max_context:
            _extend_context(model, spec.max_context)
        return cls(model, tokenizer)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings()(input_ids)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=None if padding_mask is None else padding_mask.long(),
        )
        return out.logits

    def last_hidden(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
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
