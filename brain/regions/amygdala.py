"""Amygdala: what matters, how much, and whether it is good or bad.

The amygdala evaluates — fast, from coarse percepts, before the cortex has finished — how
salient and how good or bad what is happening is, and its evaluation changes what the rest
of the brain does with it: it raises the gain of the sensory cortex on what matters
(Vuilleumier 2005; Amaral et al. 1992 traced its projections back to every stage of the
ventral visual stream), it tags what the hippocampus keeps (McGaugh 2004: emotional
arousal strengthens consolidation), and through its central nucleus it drives the locus
coeruleus's arousal (Van Bockstaele et al. 2001). LeDoux's two routes map onto its two parts
here:

* **the fast route** (``fast``, new: ``perceive``) reads the workspace's percept tokens
  (the objects, the sounds, the scene's things and people, the words) the moment they are
  there and estimates how salient the moment is, and which percepts carry it, before the
  self-loop has appraised anything. It is trained to predict what the slow appraisal will
  feel (``salience_target``: how strongly the moment was felt), the label arriving at the
  end of the same moment. Its token is one of the self cortex's inputs.
* **the slow appraisal** (``affect``: ``AffectCore``, ``brain/selfhood/affect.py``) reads
  the memory and the four appraisals (novelty, goal congruence, certainty, control) after
  the moment, and gives valence, arousal, the salience that tags memory, the gain on the
  senses, and the prosody it hears. Valence is anchored to dopamine's error and arousal to
  noradrenaline's (``regions/neuromodulators.py``).

* **the lateral nucleus** (``lateral``, round eight: ``weigh``) is where the amygdala takes in
  what matters in the moment that the appraisal is not handed, and tags the moment with it:
  the felt body, as the insula holds it (the felt state's channels, its pain among them:
  ``Insula.carry``; the posterior insula projects to the amygdala, Shi & Cassell 1998, and
  pain reaches it from the parabrachial nucleus too, Bernard & Besson 1990), and the people in
  view, each by the cues of their face and voice and by the temporoparietal junction's reading
  of how they feel (faces and voices reach it from the temporal cortex, Aggleton, Burton &
  Passingham 1980, and fast, from the pulvinar, Morris, Öhman & Dolan 1999; the most
  distressed one counts).
  Each is a linear weighing, from zero: what it makes of them is added to the slow appraisal's
  salience before its sigmoid, so a brain from before it tags what it did until the nucleus
  learns. Its inputs are read, not taught: the salience label trains the nucleus, not the
  insula or the junction. (Read through a layer of its own from the anterior insula's feeling
  instead, a 300-round pilot's nucleus barely learnt: salience followed its pain at r 0.14 on
  lived moments; docs/training.md, round eight.)

The affect core was the self-system's (``self_system.affect``); it is the amygdala's now,
with its weights, less the exploration temperature, which went to the locus coeruleus.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..selfhood.affect import AffectCore

#: The workspace's streams that are percepts: what the fast route evaluates.
PERCEPTS = ("slots", "audio", "scene", "text")


class Amygdala(nn.Module):
    """The fast route over the percepts, and the slow appraisal into affect."""

    def __init__(self, memory_dim: int, model_dim: int, prosody: bool = True, gain: bool = True,
                 others: int = 0):
        """``others``: the width of what it takes in of each person in view (the cues of their face
        and voice and the junction's reading of how they feel; a brain with a body), 0: none."""
        super().__init__()
        # The appraisal: drawn where the self-system drew it, temperature head included (the
        # locus coeruleus takes that from it after).
        self.affect = AffectCore(memory_dim=memory_dim, model_dim=model_dim, prosody=prosody, gain=gain)
        # The appraisal the last moment made, for the forecast objective (mind state, not weights).
        self.last_appraisal: Optional[torch.Tensor] = None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0xA9) % 2**63)
            self.fast = nn.ModuleDict({
                "norm": nn.LayerNorm(model_dim),
                "score": nn.Linear(model_dim, 1),         # how much each percept matters
                "token": nn.Linear(model_dim, model_dim),  # what it evaluated, for the self cortex
                "salience": nn.Linear(model_dim, 1),       # how salient the moment is
            })
        # The lateral nucleus (round eight): made on a generator of its own, after everything
        # above, so every other weight is what it was; zero at first.
        from ..selfhood.interoception import CHANNELS

        with torch.random.fork_rng(devices=[]):
            self.lateral = nn.ModuleDict({"body": nn.Linear(len(CHANNELS), 1)})
            if others:
                self.lateral["others"] = nn.Linear(int(others), 1)
            for layer in self.lateral.values():
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    #: How large the lateral nucleus reads what it takes in (``weigh``). Under Adam a weight moves
    #: about the same each step whatever its size, so the scale of its inputs sets how fast what it
    #: makes of them can change: read at their own size, after 300 rounds of the lesion study's
    #: training it weighed a pain of 1 at 0.15 to 0.19 of a logit and a crying face at 0.04 to 0.12,
    #: where its label asks about 2 (docs/training.md, round eight). The amygdala learns what matters
    #: in a trial or a few (fear conditioning; LeDoux 2000).
    LATERAL_GAIN = 8.0

    def appraise(self, memory: torch.Tensor, arousal_drive: Optional[torch.Tensor] = None,
                 body: Optional[torch.Tensor] = None, others: Optional[Dict[str, torch.Tensor]] = None,
                 **appraisals: torch.Tensor) -> Dict[str, torch.Tensor]:
        """The slow appraisal (``AffectCore.appraise``): valence, arousal (around the locus
        coeruleus's burst, ``arousal_drive``, when it is given), the outlets; its salience with
        what the lateral nucleus makes of the felt body and the people in view (``weigh``)."""
        return self.affect.appraise(memory, arousal_drive=arousal_drive,
                                    salience_drive=self.weigh(body, others), **appraisals)

    def weigh(self, body: Optional[torch.Tensor] = None,
              others: Optional[Dict[str, torch.Tensor]] = None) -> Optional[torch.Tensor]:
        """The lateral nucleus: ``[B]``, how much what it takes in of the moment adds to its
        salience (before the sigmoid), or None when it takes in nothing. ``body`` ``[B, channels]``:
        the felt state as the insula holds it (``Insula.carry``: its body's pain among it), read at
        ``LATERAL_GAIN`` times its size, as the people are.
        ``others``: ``{"cues": [B, N, C], "present": [B, N]}``, per scene token the cues of a
        person's face and voice beside the temporoparietal junction's reading of how they feel,
        and which tokens are people; each person weighed alone, the one weighed most counts. Both
        are read without being taught (detached)."""
        lateral = getattr(self, "lateral", None)
        if lateral is None:
            return None
        dtype = lateral["body"].weight.dtype
        drive = None
        if body is not None:
            from ..selfhood.interoception import widen

            drive = lateral["body"](self.LATERAL_GAIN * widen(body.detach()).to(dtype)).squeeze(-1)
        if others is not None and "others" in lateral and others.get("cues") is not None:
            cues, present = self.LATERAL_GAIN * others["cues"].detach().to(dtype), others["present"].bool()
            each = lateral["others"](cues).squeeze(-1)                          # [B, N]
            each = each.masked_fill(~present, torch.finfo(each.dtype).min)
            most = torch.where(present.any(dim=1), each.amax(dim=1), torch.zeros_like(each[:, 0]))
            drive = most if drive is None else drive + most
        return drive

    def startled(self, salience: torch.Tensor, startle: torch.Tensor) -> torch.Tensor:
        """The fast route's ``salience`` ``[B]`` with a startle on it (``startle`` ``[B]`` in [0, 1], the
        brainstem's: ``regions/instincts.py``): what is left below 1 filled by its share. A sudden loud
        sound or a looming thing reaches the amygdala by the short route (LeDoux 1996) and matters at
        once, before anything knows what it was."""
        startle = startle.to(salience.device, salience.dtype)
        return salience + (1.0 - salience) * startle

    def perceive(self, tokens: torch.Tensor, spans: Dict[str, Tuple[int, int]]) -> Optional[Dict[str, torch.Tensor]]:
        """The fast route over this moment's workspace ``tokens`` ``[B, T, D]``: ``salience``
        ``[B]`` in [0, 1], ``weights`` over the percept tokens and a ``token`` ``[B, D]``.
        None when the moment has no percepts at all."""
        parts = [tokens[:, slice(*spans[name])] for name in PERCEPTS if name in spans]
        if not parts:
            return None
        percepts = torch.cat(parts, dim=1)
        dtype = self.fast["score"].weight.dtype
        normed = self.fast["norm"](percepts.to(dtype))
        weights = self.fast["score"](normed).squeeze(-1).float().softmax(dim=-1)
        pooled = (weights.unsqueeze(-1).to(dtype) * normed).sum(dim=1)
        return {"salience": torch.sigmoid(self.fast["salience"](pooled).squeeze(-1)),
                "weights": weights, "token": self.fast["token"](pooled)}
