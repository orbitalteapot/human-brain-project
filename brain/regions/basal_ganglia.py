"""Basal ganglia: action selection.

With no body, choosing is epistemic. The being decides where to look, what to read,
what to ask about, and what to consolidate — actions on its own knowledge rather than
on the world.

The docstring here used to claim "each action is rewarded by learning progress" while
no such objective existed anywhere: the action head, the value head and a turn-taking
head together held about 4.2M parameters that took zero gradient for the life of every
run, and the dashboard displayed the turn probability as though it meant something.

It means something now. ``policy_loss`` below is an advantage-weighted policy gradient
whose reward is the learning progress measured by ``brain/curiosity.py`` — the
derivative of prediction error, not the error itself, so a noisy stream that can never
be predicted pays nothing and cannot capture attention. The value head is the baseline
that makes that advantage low-variance, which is the only reason it exists.

That closes the loop the whole self-system turns on:

    curiosity measures progress -> policy chooses where to attend -> agency measures
    what that choice changed -> appraisal turns it into affect -> affect biases the
    next choice

The turn-taking head is gone. Conversational timing is a motor competence, and this
being has no motor output.

**The policy may be kept at a higher precision than the brain around it.** The Mind
(``brain/agency/mind.py``) trains this module live, a few small steps per conversation,
and keeps it in float32 even inside a bf16 brain: an Adam step of about 1e-4 is below
half a bf16 ulp for any weight larger than about 0.03, so on bf16 weights most live
updates would round away and the policy would not learn from talking at all.
``forward`` and ``policy`` therefore cast their input to this module's own parameter
dtype, so a float32 ganglia runs inside a bf16 ``Brain.encode`` unchanged; its logits
and value come out in float32.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config

# Index order is fixed and persisted: the interface and the autonomy loop both
# read it, and a checkpoint's action embeddings are indexed by it. New actions are
# appended, never inserted (brain/checkpoint.py carries an older policy forward by name).
ACTIONS = ("attend", "ask", "consult", "use_tool", "read", "replay", "report",
           "think")    # >>> think: its own inner speech (brain/agency/thinking.py) <<<

# The actions that pick up an instrument. They exist only where instruments do — in
# conversation — and must never be chosen or credited anywhere else.
INSTRUMENTS = ("consult", "use_tool")

# >>> think: the actions that exist only in a lived moment — conversation, practice, the
# world. Passive training has no instrument and no moment to think in: whichever of these
# happened to be the argmax would be credited with the step's learning progress, so they
# are masked there and learned only where they have consequences.
LIVE_ONLY = INSTRUMENTS + ("think",)
# <<< think

#: How far the striatum's values of its actions of mind decide what it chooses: each action's logit
#: gains this times what choosing it is worth (``BasalGanglia.worth``, in the reward's own units: a
#: situation met earns 0.5, ``embodiment/epistemic.PAID``), so an action worth 0.05 more than the
#: rest is seven times as likely as each of them, and one worth 0.5 more is all but sure. A value is
#: learnt slowly (one lived step a round, under a learning rate that falls to a twentieth), and a
#: choice that waits for it to stand out waits too long: on a trained brain's frozen inputs, with
#: words that pay nothing in two of five moments as in its life, the striatum passed three or four
#: situations of four by 450 updates at 40 (two seeds of two) and one or two at 20 (docs/training.md,
#: round six continued). A fixed gain, not the felt temperature: a lived choice is drawn at a
#: temperature of one (``epistemic.choose``), and scored at the temperature the same loss trained,
#: the temperature fell to its floor (docs/training.md, round six).
VALUE_GAIN = 40.0


def mask_actions(logits: torch.Tensor, unavailable=LIVE_ONLY) -> torch.Tensor:
    """Remove actions that cannot run here from a ``[..., len(ACTIONS)]`` logit tensor.

    A large negative rather than -inf: exp underflows to exactly zero either way, so
    the action is never chosen and its row receives exactly no gradient, but the
    entropy term's ``p * log p`` stays 0 instead of becoming 0 * -inf = NaN.
    """
    mask = torch.zeros(len(ACTIONS), dtype=torch.bool, device=logits.device)
    for action in unavailable:
        mask[ACTIONS.index(action)] = True
    return logits.masked_fill(mask, -1e4)


def word_heads(cfg) -> int:
    """How many heads the striatum's attention over the words it heard has (``WordAttention``): the
    brain's heads when it was born over the words' width capped at ``nn.HEAD_RANK`` (one where they
    do not divide it), each kept the size it was born as when the brain grows wider
    (``growth.width``), so a widened brain attends with its old heads, and new ones beside them, as
    it did. Counted from the brain's heads now, 256 wide with four heads became 384 wide with six,
    which do not divide 128: one head, and the striatum heard other words than it had."""
    from ..config import born_width
    from ..nn import HEAD_RANK

    size = max(int(cfg.model_dim) // max(int(cfg.transformer_heads), 1), 1)
    born = born_width(cfg)
    born_heads = max(born // size, 1)
    born_rank = min(born, HEAD_RANK)
    each = born_rank // (born_heads if born_rank % born_heads == 0 else 1)
    width = min(int(cfg.model_dim), HEAD_RANK)
    return width // each if width % each == 0 else 1


class WordAttention(nn.Module):
    """The striatum's attention over the words it heard, one vector per word piece as the lexicon
    holds them (``BasalGanglia.hear``, ``Brain.encode``).

    Each word token is taken against the mean of the words it was said with, then standardized
    against the words it usually hears (a running mean and spread, learnt while training from the
    tokens of words, never of the padding after them or of a silent moment: ``RunningStandardiser``).
    Each head's query is one of its own plus one read from the striatum's state; keys and values are
    the tokens in a space of ``HEAD_RANK`` at most (a wide brain's striatum needs no layer's worth of
    weights to tell a few sentences apart); the padding is never attended to, and a moment with no
    words gives nothing. What the heads find (``forward``) is mapped into the striatum's input by
    ``out`` (``into``), zero at first, and read as it is by the striatum's values of its actions of
    mind (``BasalGanglia.worth``).

    Until round six it attended over the workspace's word tokens: the language cortex's tokens
    pooled by the workspace's few learnt queries, an average over the sentence. On round five's
    900-round brain the four situations' sentences differed there by 0.4% of those tokens' length
    (3% once standardized). The language cortex's own word tokens are nearly one vector too (a
    feature's spread 0.05 of a length of 8), but standardized against words, word differs from word
    by more than a token's length. A policy learning on-policy from the situations' reward on that
    brain's frozen inputs told none of the four apart in 600 updates from the pooled tokens, and
    three of the four within 300 from the language cortex's (docs/training.md, round six). In a life,
    though, the language cortex's tokens moved 3 to 11% of their length a round as reading trained
    it, and what the heads found moved by as much as the four sentences differ within a few rounds,
    faster than values taught a few moments a round could follow; the lexicon's rows move 1% a round
    (docs/training.md, round six continued).
    """

    def __init__(self, state_dim: int, token_dim: int, heads: int):
        super().__init__()
        from ..nn import HEAD_RANK
        from ..selfhood.introspection import RunningStandardiser

        width = min(token_dim, HEAD_RANK)
        self.heads = heads if heads > 0 and width % heads == 0 else 1
        self.standardise = RunningStandardiser(token_dim)
        self.probe = nn.Parameter(torch.randn(width) * 0.02)
        self.query = nn.Linear(state_dim, width)
        self.key = nn.Linear(token_dim, width)
        self.value = nn.Linear(token_dim, width)
        self.out = nn.Linear(width, state_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, state: torch.Tensor, words: torch.Tensor,
                padding: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``[B, width]``: what the heads find in ``words`` ``[B, T, token_dim]`` (``padding``
        ``[B, T]``, true where there is no word: never attended to), queried from ``state``
        ``[B, state_dim]``; zero for a row with no words."""
        dtype = self.out.weight.dtype
        batch, count = words.shape[:2]
        heads, width = self.heads, self.probe.shape[0]
        heard = (torch.ones(batch, count, dtype=torch.bool, device=words.device) if padding is None
                 else ~padding.to(words.device).bool())
        # Each word against the others it was said with: the language cortex's word tokens are one
        # vector (8 long) plus a word's own part a few hundredths of it, and that vector turns as
        # reading trains the language cortex, faster than a running mean follows (it lagged it by
        # half its length, and every sentence read alike). Taken from the sentence's own mean, what
        # is left is which words, whatever the language cortex holds in common this week.
        weight = heard.unsqueeze(-1).to(dtype)
        words = words.to(dtype)
        centre = (words * weight).sum(1, keepdim=True) / weight.sum(1, keepdim=True).clamp_min(1.0)
        tokens = self.standardise(words - centre, mask=heard).to(dtype)

        def split(x: torch.Tensor) -> torch.Tensor:
            """``[B, T, width]`` to ``[B, heads, T, width / heads]``."""
            return x.view(batch, x.shape[1], heads, width // heads).transpose(1, 2)

        query = split((self.probe + self.query(state.to(dtype))).unsqueeze(1))
        scores = (query @ split(self.key(tokens)).transpose(-1, -2) / math.sqrt(width // heads))
        # A large negative, not -inf: a row of padding alone stays finite (and is zeroed below).
        weights = torch.softmax(scores.masked_fill(~heard[:, None, None, :], -1e4), dim=-1)
        found = (weights @ split(self.value(tokens))).reshape(batch, width)
        return found * heard.any(dim=1, keepdim=True).to(dtype)

    def into(self, found: torch.Tensor) -> torch.Tensor:
        """``[B, state_dim]``: what the heads found (``forward``) mapped into the striatum's input;
        zero for a row with no words (``out``'s bias included: nothing heard, nothing added)."""
        found = found.to(self.out.weight.dtype)
        return self.out(found) * found.ne(0).any(dim=-1, keepdim=True).to(found.dtype)


class BasalGanglia(nn.Module):
    """Action selection over ``ACTIONS``: an action head and a value head (the policy gradient's
    baseline) read the memory state. Trained by ``policy_loss`` with learning progress as the
    reward, and possibly held at a higher precision than the brain around it."""

    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.action_dim != len(ACTIONS):
            raise ValueError(f"action_dim must be {len(ACTIONS)} for {ACTIONS}")
        dim = cfg.memory_dim
        self.action_head = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, cfg.action_dim)
        )
        self.value_head = nn.Sequential(
            nn.Linear(dim, dim // 4), nn.GELU(), nn.Linear(dim // 4, 1)
        )
        # The words of the moment, as the workspace holds them (the cortex's projection to the
        # striatum, Haber 2003; the language areas' among it, Yeterian & Van Hoesen 1978): what
        # the policy over its mind chooses from had barely carried what it heard, so a question,
        # a page held out or a puzzle could not decide what it did. Zero at first (a life from
        # before chooses as it did), on a generator of its own.
        with torch.random.fork_rng(devices=[]):
            self.from_words = nn.Linear(cfg.model_dim, dim)
        nn.init.zeros_(self.from_words.weight)
        nn.init.zeros_(self.from_words.bias)
        # Which words: the mean of the workspace's word tokens carried the scene, not the sentence
        # (four situations over eight scenes were told apart at 0.00 by it, chance 0.25), so the
        # striatum attends over the words as the lexicon holds them (temporal cortex projects to the
        # caudate: Yeterian & Van Hoesen 1978), a query from its own state and one of its own
        # (``hear``). Its output is zero at first; drawn from a generator of its own.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0xB62) % 2**63)
            self.word_attention = WordAttention(dim, cfg.model_dim, word_heads(cfg))
        # What each action of mind is worth now (``worth``), in a brain that lives in a world, where
        # its choices of mind are carried out and earn something: the striatum's action values
        # (Samejima et al. 2005), learnt from what each choice earned by dopamine's error on the
        # action drawn alone, as its values of the body's options are. A policy's logits are
        # squeezed for every action it does not draw (its gradient on an action scales with that
        # action's probability), so in every round-six run a situation that went over to another's
        # action stayed there; a value is moved only where its action is chosen, so one found worth
        # having stays found (docs/training.md, round six continued). Zero at first, and zero in a
        # life that gains them (``checkpoint.QUIET_FOR_A_LIFE``): it chooses as it did until it
        # learns; made on a generator of their own, so every other weight of a new brain is what it
        # was.
        from .. import modalities

        if modalities.embodied(cfg):
            with torch.random.fork_rng(devices=[]):
                self.action_values = nn.Linear(dim, cfg.action_dim)
                # and from which words it heard, as its attention finds them: a value reading only
                # the striatum's input learns which words from the attention's output into it, zero
                # at first and trained by nothing else where only values learn, so it told no
                # situation from another in 225 rounds (docs/training.md, round six continued)
                self.word_values = nn.Linear(self.word_attention.probe.shape[0], cfg.action_dim)
            for layer in (self.action_values, self.word_values):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        # >>> the body's choice (a brain with a body only): what each thing it could aim at is
        # worth to it now (``option_values``), the striatum's action values over the motor
        # cortex's options. Drawn from a generator of its own, so every other weight of a new
        # brain is what it was; zero in a life that gains them (``checkpoint.QUIET_FOR_A_LIFE``).
        from .. import modalities

        if modalities.embodied(cfg):
            from ..config import born_width

            from ..nn import HEAD_RANK

            # Compared in a space of the born width, or of ``HEAD_RANK`` in a wider brain; its
            # scale is that space's, at the width it was born at.
            self.scale_width = min(born_width(cfg), HEAD_RANK)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed((torch.initial_seed() + 0xB61) % 2**63)
                self.option_query = nn.Linear(dim, self.scale_width)
                self.option_key = nn.Linear(cfg.model_dim, self.scale_width)
            # What each option relieves of each felt need (the hypothalamus's ``NEEDS``): zero at
            # first, learnt from what going for it was worth with that need unmet. Made on a
            # generator of its own too: a layer's construction draws its first weights even when
            # they are then zeroed, and drawn from the brain's own it shifted every weight after it.
            from .hypothalamus import NEEDS

            with torch.random.fork_rng(devices=[]):
                self.option_relief = nn.Linear(cfg.model_dim, len(NEEDS))
            nn.init.zeros_(self.option_relief.weight)
            nn.init.zeros_(self.option_relief.bias)
        # <<< the body's choice

    def words(self, latent: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """``[B, memory_dim]``: the striatum's input from the moment's words as the workspace holds
        them (``latent`` ``[B, model_dim]``: its word tokens' mean); None without words."""
        if latent is None:
            return None
        return self.from_words(latent.to(self.from_words.weight.dtype))

    def hear(self, state: torch.Tensor, words: Optional[torch.Tensor],
             padding: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        """``[B, width]``: which words were said, as the striatum's attention over ``words``
        ``[B, L, model_dim]`` (the lexicon's rows of the words; ``padding`` ``[B, L]``, true where there
        is no word) finds them from its input ``state`` ``[B, memory_dim]``, zero for a row with no
        words (``into`` maps it into the striatum's input; ``worth`` reads it); None without words
        or in a brain made before it."""
        attention = getattr(self, "word_attention", None)
        if words is None or attention is None or words.shape[1] == 0:
            return None
        return attention(state, words, padding)

    def into(self, heard: torch.Tensor) -> torch.Tensor:
        """``[B, memory_dim]``: what ``hear`` found, as the striatum's input from it (zero where
        nothing was heard)."""
        return self.word_attention.into(heard)

    @property
    def dtype(self) -> torch.dtype:
        """The precision the policy is held at, which may differ from the brain's."""
        return self.action_head[0].weight.dtype

    def forward(self, memory: torch.Tensor, heard: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(logits, value)`` for ``memory`` ``(batch, memory_dim)`` (and ``heard``, which words it
        heard: ``hear``): ``(batch, len(ACTIONS))`` and ``(batch,)``, in this module's own dtype. The
        logits are the action head's plus ``VALUE_GAIN`` times what each action is worth
        (``worth``), never less than nothing, the values carrying no gradient back: only what a
        choice earned moves a value."""
        # Cast to this module's own precision: the Mind keeps the policy in float32
        # inside a bf16 brain, and memory arrives in the brain's dtype.
        memory = memory.to(self.dtype)
        logits = self.action_head(memory)
        worth = self.worth(memory, heard)
        if worth is not None:
            # Worth nothing at worst, as a firing rate is: a value a changing input carried below
            # nothing (passage's reading to -0.38 in 50 rounds of one run, after it had reached
            # +0.33) left its action drawn once in a hundred times, too seldom to be put right,
            # and the page was never read again (docs/training.md, round six continued).
            logits = logits + VALUE_GAIN * worth.detach().clamp_min(0.0).to(logits.dtype)
        return logits, self.value_head(memory).squeeze(-1)

    def worth(self, memory: torch.Tensor, heard: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        """``[B, len(ACTIONS)]``, float32: what each action of mind is worth now, from the striatum's
        input ``memory`` ``[B, memory_dim]`` and which words it heard (``heard``, ``hear``'s; none:
        nothing heard) — what choosing it is expected to earn in this moment (``epistemic.paid`` in
        a stretch of life). Learnt by dopamine's error on the action carried out alone
        (``policy_loss``'s ``values``), so an action not chosen keeps its worth. None in a brain
        made before it."""
        values = getattr(self, "action_values", None)
        if values is None:
            return None
        # Its input read without being taught: it is the memory, the hypothalamus's pull, the
        # cingulate's control and the default mode's self, which the motor cortex and the body's
        # values read too. Taught by these values, a hungry body no longer learnt to walk to food
        # and eat it (0.15 of its trials on three seeds, against 1.00; docs/training.md, round six
        # continued). Which words it heard is the striatum's own attention, and learns from them.
        worth = values(memory.detach().to(values.weight.dtype)).float()
        if heard is not None and getattr(self, "word_values", None) is not None:
            worth = worth + self.word_values(heard.to(self.word_values.weight.dtype)).float()
        return worth

    def option_values(self, state: torch.Tensor, options: torch.Tensor,
                      needs: Optional[torch.Tensor] = None) -> torch.Tensor:
        """What each option is worth now, ``[B, O]``: the striatum's value of aiming at each of
        ``options`` ``[B, O, model_dim]`` (its own body, the things in view: the motor cortex's
        tokens of them) from its input ``state`` ``[B, memory_dim]`` — the memory, with the
        hypothalamus's pull of its drives and felt needs, the cingulate's control and the default
        mode's self, under dopamine's gain (``Brain.encode``'s ``choice_input``). Hunger makes food
        worth more because the hypothalamus's pull is in ``state``. Learned from what aiming at
        an option was then worth (the return), with dopamine's error as the teaching signal
        (``brain/embodiment/objective.py``; Schultz, Dayan & Montague 1997). In float32 like the
        rest of the region's outputs.

        ``needs`` ``[B, len(NEEDS)]``, how much each felt need is unmet (``Hypothalamus.needs_of``):
        beside that, each option is worth what it relieves of each need times how much that need is
        unmet — incentive salience, wanting scaled by need (Berridge 2004; Zhang et al. 2009): food
        is worth something to a hungry body and nothing more to a fed one."""
        query = self.option_query(state.to(self.dtype)).float()
        key = self.option_key(options.to(self.dtype)).float()
        values = (query.unsqueeze(1) * key).sum(-1) / float(self.scale_width) ** 0.5
        if needs is not None and getattr(self, "option_relief", None) is not None:
            relief = self.option_relief(options.to(self.dtype)).float()            # [B, O, needs]
            values = values + (relief * needs.float().to(relief.device).unsqueeze(1)).sum(-1)
        return values

    def critic_value(self, memory: torch.Tensor) -> torch.Tensor:
        """The critic's value of ``memory`` alone, ``(batch,)``: what ``forward`` gives beside
        the logits, computed at the value head's own precision (the day's step runs it with its
        float32 weights in place: ``brain/day_learning.py``)."""
        return self.value_head(memory.to(self.value_head[0].weight.dtype)).squeeze(-1)

    def critic_parameters(self) -> list:
        """The critic — the value head, the striatum's estimate of what its state is worth —
        and nothing else: the group a small step by day trains from dopamine's error
        (``Brain.day_learning_groups``). The action head is not in it."""
        return list(self.value_head.parameters())

    def policy(self, memory: torch.Tensor, temperature: float = 1.0,
               heard: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """What it would choose: the logits, the value, the action probabilities at ``temperature`` and
        the most probable action's index, each per row of ``memory`` (with ``heard``: ``forward``)."""
        logits, value = self(memory.to(self.dtype), heard)
        probabilities = (logits / max(temperature, 1e-6)).softmax(dim=-1)
        return {
            "logits": logits,
            "value": value,
            "probabilities": probabilities,
            "choice": probabilities.argmax(dim=-1),
        }


def policy_loss(
    logits: torch.Tensor,
    value: torch.Tensor,
    action: torch.Tensor,
    reward: torch.Tensor,
    entropy_weight: float = 0.01,
    teach=None,
    values: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Advantage-weighted policy gradient over the epistemic actions.

    The reward is learning progress on whatever the being engaged with, which is
    available every step at no cost — no annotation, no environment, no episode
    boundary. That is what makes an intrinsically motivated policy trainable inside a
    passive corpus loop at all.

    The entropy term is not decoration either. Learning progress is nearly flat early
    in training, when nothing is yet predictable enough for its derivative to mean
    much, and a policy trained on a flat reward collapses onto whichever action it
    happened to favour at initialization and stops exploring. Entropy holds it open
    until the reward has shape.

    ``teach(outcome, expected)``: where the advantage comes from — dopamine's reward
    prediction error (``VentralTegmental.teach``), so silencing the VTA silences what the
    policy learns from. None: the difference itself.

    ``values`` ``[N, len(ACTIONS)]`` (``BasalGanglia.worth``, where the actions were carried out and
    had their consequences): the value of the action taken is moved toward what it earned by the
    same teaching signal — a semi-gradient temporal-difference step at a discount of zero (Sutton
    & Barto 2018, ch. 9), its error dopamine's (Schultz, Dayan & Montague 1997) — and no other
    action's value is moved (``worth``). There the values choose, and the policy gradient and the
    entropy bonus are left out of ``total`` (still reported): kept, the head's gradient pushed an
    action paid in one situation up in all of them (its corrections elsewhere scaled by how little
    the critic expected there) until it outweighed every value, and it reshaped which words the
    striatum hears faster than the values could follow, carrying them to -0.5 (docs/training.md,
    round six continued).
    """
    logits = logits.float()
    log_probabilities = logits.log_softmax(dim=-1)
    probabilities = log_probabilities.exp()

    chosen = log_probabilities.gather(-1, action.unsqueeze(-1)).squeeze(-1)

    def taught(expected: torch.Tensor) -> torch.Tensor:
        """What came less what was expected, as dopamine teaches it (no gradient)."""
        return (teach(reward.float(), expected.float()).reshape(expected.shape) if teach is not None
                else reward.float() - expected.float()).detach()

    advantage = taught(value)
    policy = -(chosen * advantage).mean()
    # The baseline is regressed onto the reward it is meant to predict; without it the
    # advantage is just the reward and the gradient is far noisier.
    baseline = F.smooth_l1_loss(value.float(), reward.float().detach())
    entropy = -(probabilities * log_probabilities).sum(dim=-1).mean()
    out = {"policy": policy, "value": baseline, "entropy": entropy}
    if values is None:
        out["total"] = policy + 0.5 * baseline - entropy_weight * entropy
        return out
    worth = values.float().gather(-1, action.unsqueeze(-1)).squeeze(-1)
    out["worth"] = -(taught(worth) * worth).mean()
    out["total"] = 0.5 * baseline + out["worth"]
    return out
