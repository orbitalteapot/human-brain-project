"""The borrowed voice, wired into the brain: its state as prefix vectors in the voice's own input.

A borrowed voice (``--voice``, ``brain/agency/build.py``) whose weights are local — an ``open:``
model or a ``scratch:`` one (``brain/core/backend.py``'s ``Core``: ``embed``, ``forward`` and
``generate_ids`` take ``inputs_embeds``) — is not told what to say in an instruction prompt. The
brain conditions it the way its inherited speech is conditioned (``brain/regions/donor.py``'s
prefix): through a learned connection of its own.

**The bridge** (``VoiceBridge``): the state the brain's speech speaks from (``production_state``,
``[B, model_dim]``) projected to ``tokens`` vectors in the voice's embedding space, scaled by a
learned ``gain`` that starts at **0**: an untrained bridge adds nothing, and the voice then has
only the brain's own draft to render. The voice is given ``[prefix] + its draft's tokens`` and
nothing else — no instruction, no heard words — and continues from there (``render``).

**Its objective** (``loss``): the voice's rendering should carry what the brain's state says. The
bridge is trained so the frozen voice, given the prefix, finds the brain's own words of the
moment likely: the voice's next-token loss on the draft, after the prefix and before any of the
draft's words (so only the prefix can tell it what comes). Only the bridge learns; the voice's
weights are never touched (``freeze_voice``), the gradient passes through them to the prefix.

**By day, kept or undone at night** (``learn``, ``judge``). Each rendering is a day step on that
moment (a small Adam step of the bridge's own, finite or reverted); one moment in ``HELD_EVERY``
is never trained on and kept to judge with. The night's weights are kept (``night_state``) when the
day begins. At night ``judge`` measures the loss on the held-out moments with the day's bridge and
with the night's: the day's change is **kept** where it lowered the loss, and **undone** (the
night's weights back) where it did not, or where too few moments were held out to tell. Its
parameters are the brain's (``Brain.voice_bridge``): in every checkpoint, under every night's
guard that restores the brain, and its linear layers carry the day's fast traces as every layer
does (``brain/plasticity_layers.py``), from the moment it is attached (``attach``).

A text-only voice (``remote:``, ``advisor:``) has no embedding to give vectors to: it keeps the
content-only prompt (``Mind._reply_prompt``), and proper wiring needs local weights.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

#: Prefix vectors the brain's state becomes in the voice's input.
TOKENS = 4
#: One rendering in this many is held out of the day's learning, to judge it with at night.
HELD_EVERY = 4
#: Held-out moments kept for the night, at most.
HELD_KEPT = 64
#: The least held-out moments a night's judgement needs; fewer: the day's change is undone.
HELD_LEAST = 2


def is_local(voice) -> bool:
    """Whether ``voice`` has local weights the brain can give vectors to (a ``Core``: ``embed``,
    ``hidden_size`` and ``forward``/``generate_ids`` with ``inputs_embeds``)."""
    return (voice is not None and callable(getattr(voice, "embed", None))
            and isinstance(getattr(voice, "hidden_size", None), int)
            and callable(getattr(voice, "generate_ids", None)) and isinstance(voice, nn.Module))


def freeze_voice(voice) -> None:
    """The voice's own weights never learn (its parameters stop asking for gradients)."""
    for parameter in voice.parameters():
        parameter.requires_grad_(False)


class VoiceBridge(nn.Module):
    """The brain's state as ``tokens`` prefix vectors in a voice's embedding space (see the module)."""

    def __init__(self, state_dim: int, voice_dim: int, tokens: int = TOKENS):
        super().__init__()
        self.state_dim, self.voice_dim, self.tokens = int(state_dim), int(voice_dim), int(tokens)
        self.norm = nn.LayerNorm(self.state_dim)
        self.project = nn.Linear(self.state_dim, self.tokens * self.voice_dim)
        self.gain = nn.Parameter(torch.zeros(()))
        self._optimizer: Optional[torch.optim.Optimizer] = None
        self.held: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.night_state: Optional[Dict[str, torch.Tensor]] = None
        self.renders = 0

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """``[B, tokens, voice_dim]`` from ``state`` ``[B, state_dim]`` (the gain starts at 0)."""
        state = state.reshape(state.shape[0], -1)[:, : self.state_dim].to(self.project.weight.dtype)
        out = self.project(self.norm(state)) * self.gain
        return out.view(state.shape[0], self.tokens, self.voice_dim)

    # ------------------------------------------------------------- speaking
    def _inputs(self, voice, state: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """``[prefix] + embed(ids)`` in the voice's dtype and device."""
        embedded = voice.embed(ids.to(voice.device))
        prefix = self(state.to(self.project.weight.device)).to(embedded.device, embedded.dtype)
        return torch.cat([prefix, embedded], dim=1)

    @torch.no_grad()
    def render(self, voice, state: torch.Tensor, draft: str, max_new_tokens: int = 60,
               greedy: bool = True) -> str:
        """What the voice says from the brain's state (the prefix) and the brain's own ``draft``:
        its continuation of ``[prefix] + draft + newline``, its first line. Nothing else goes in."""
        ids = _ids(voice, draft.strip() + "\n")
        if ids.numel() == 0:
            return ""
        out = voice.generate_ids(inputs_embeds=self._inputs(voice, state, ids),
                                 max_new_tokens=max_new_tokens, greedy=greedy)
        text = voice.tokenizer.decode(out[0].tolist()) if out.numel() else ""
        return text.strip().split("\n")[0].strip()

    # ------------------------------------------------------------- learning
    def loss(self, voice, state: torch.Tensor, draft: str) -> Optional[torch.Tensor]:
        """The objective: the frozen voice's next-token loss on the brain's ``draft``, given only the
        prefix before it (so the prefix must carry what the brain says). None for an empty draft."""
        ids = _ids(voice, draft.strip())
        if ids.shape[1] < 1:
            return None
        inputs = self._inputs(voice, state, ids[:, :-1]) if ids.shape[1] > 1 else \
            self(state.to(self.project.weight.device)).to(voice.device, voice.embed(ids).dtype)
        logits = voice(inputs_embeds=inputs)[:, self.tokens - 1:].float()
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids.to(logits.device).reshape(-1))

    def learn(self, voice, state: torch.Tensor, draft: str, lr: float = 1e-3) -> Optional[float]:
        """One day step on this moment (or, one in ``HELD_EVERY``, kept held out for the night): a
        small Adam step of the bridge's own, reverted when anything is not finite. Returns the loss
        before the step, None when nothing was learned."""
        if self.night_state is None:
            self.begin_day()
        self.renders += 1
        state = state.detach()
        if self.renders % HELD_EVERY == 0:
            self.held = (self.held + [(state.cpu(), _ids(voice, draft.strip()).cpu())])[-HELD_KEPT:]
            return None
        if self._optimizer is None:
            self._optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        before = {k: v.detach().clone() for k, v in self.state_dict().items()}
        with torch.enable_grad():
            loss = self.loss(voice, state, draft)
            if loss is None or not torch.isfinite(loss):
                return None
            self._optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grads = [p.grad for p in self.parameters() if p.grad is not None]
            if any(not torch.isfinite(g).all() for g in grads):
                self._optimizer.zero_grad(set_to_none=True)
                return None
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self._optimizer.step()
        if any(not torch.isfinite(p).all() for p in self.parameters()):
            self.load_state_dict(before)                          # a step that broke it is undone
            return None
        return float(loss.detach())

    # ------------------------------------------------------------- the night
    def begin_day(self) -> None:
        """Keep the night's weights, so the night can undo the day's change."""
        self.night_state = {k: v.detach().clone() for k, v in self.state_dict().items()}

    @torch.no_grad()
    def held_loss(self, voice) -> Optional[float]:
        """The mean loss on the held-out moments with the bridge as it is now (None: none held)."""
        values = []
        for state, ids in self.held:
            text = voice.tokenizer.decode(ids[0].tolist())
            loss = self.loss(voice, state, text)
            if loss is not None and torch.isfinite(loss):
                values.append(float(loss))
        return sum(values) / len(values) if values else None

    @torch.no_grad()
    def judge(self, voice) -> Dict[str, object]:
        """The night's judgement of the day's change: kept where the held-out loss fell with it,
        undone (the night's weights back) where it did not or where too few moments were held out.
        The next day begins from what was kept. Returns the decision and its numbers."""
        if self.night_state is None:
            self.begin_day()
            return {"kept": False, "why": "nothing learned today"}
        day = {k: v.detach().clone() for k, v in self.state_dict().items()}
        if len(self.held) < HELD_LEAST or voice is None:
            self.load_state_dict(self.night_state)
            decision = {"kept": False, "why": f"{len(self.held)} moments held out: too few to tell"}
        else:
            with_day = self.held_loss(voice)
            self.load_state_dict(self.night_state)
            without = self.held_loss(voice)
            kept = with_day is not None and without is not None and with_day < without
            if kept:
                self.load_state_dict(day)
            decision = {"kept": kept, "with": with_day, "without": without, "held": len(self.held)}
        self.held, self._optimizer = [], None
        self.begin_day()
        return decision


def _ids(voice, text: str) -> torch.Tensor:
    """``[1, T]`` token ids of ``text`` in the voice's own tokenizer (no padding)."""
    encode = getattr(voice.tokenizer, "encode_ids", None)
    if callable(encode):
        ids = [int(i) for i in encode(text)]
    else:
        raw = voice.tokenizer.encode(text)
        ids = raw.tolist() if isinstance(raw, torch.Tensor) else list(raw)
        pad = getattr(voice.tokenizer, "pad_id", None)
        ids = [int(i) for i in ids if pad is None or int(i) != int(pad)]
    return torch.tensor([ids], dtype=torch.long)


def recreate(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    """A checkpoint that holds a voice bridge: the brain gets one of its shape before the weights
    load (``checkpoint.load_compatible``), so the bridge the days and nights trained comes back."""
    weight = state_dict.get("voice_bridge.project.weight")
    if weight is None or getattr(model, "voice_bridge", None) is not None:
        return
    state_dim = int(weight.shape[1])
    voice_dim_tokens = int(weight.shape[0])
    norm = state_dict.get("voice_bridge.norm.weight")
    tokens = TOKENS
    voice_dim = voice_dim_tokens // tokens
    if norm is not None and voice_dim * tokens == voice_dim_tokens:
        model.voice_bridge = VoiceBridge(state_dim, voice_dim, tokens).to(weight.device)


def attach(model: nn.Module, voice, tokens: int = TOKENS) -> Optional[VoiceBridge]:
    """The brain's bridge to a local ``voice`` (made, or the one its checkpoint brought when it fits
    this voice), the voice frozen; None for a voice with no local weights (it keeps the prompt). A
    bridge attached to a living brain whose day traces are already planned is traced at once
    (``plasticity_layers.adopt``): it adjusts by day from the moment it exists, not from the first
    morning after."""
    if not is_local(voice):
        return None
    freeze_voice(voice)
    state_dim = int(getattr(getattr(model, "cfg", None), "model_dim", 0) or 0)
    bridge = getattr(model, "voice_bridge", None)
    if bridge is None or bridge.voice_dim != voice.hidden_size or (state_dim and bridge.state_dim != state_dim):
        bridge = VoiceBridge(state_dim, voice.hidden_size, tokens)
        bridge = bridge.to(next(model.parameters()).device)
        model.voice_bridge = bridge
    bridge.float()
    from ..plasticity_layers import adopt

    adopt(model, "voice_bridge")
    return bridge
