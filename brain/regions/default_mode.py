"""The default-mode network's self-model: medial prefrontal cortex and posterior cingulate.

The medial prefrontal cortex and the posterior cingulate/precuneus are the hubs of the
default-mode network: most active at rest and in thought directed inward — about oneself,
one's past and future — and suppressed when attention turns to an external task (Raichle et
al. 2001; Fox et al. 2005 for the anticorrelation; Buckner, Andrews-Hanna & Schacter 2008).
Self-referential judgement recruits the medial prefrontal cortex (Kelley et al. 2002;
Northoff et al. 2006), and the hippocampus and the mPFC replay the day together in sleep,
the hippocampus's memories becoming the cortex's (Buzsáki 1989; Frankland & Bontempi 2005).

This region is what the self cortex's queries make of the moment (``regions/self_cortex.py``),
and the one place the self cortex writes out from:

* **the self-model** (``predict``) — its own forthcoming felt state, all of its interoceptive
  channels, predicted before the self-loop measures it at the end of the same moment: a
  model of itself, self-supervised on every moment of its life (``self_prediction``; Seth
  2013's interoceptive inference is the idea), and the self cortex's own training signal;
* **back into the workspace** (``to_workspace``) — added to the insula's feeling tokens the
  next moment: the self tokens the workspace attends are then what it feels *and* what it
  makes of itself;
* **to choosing** (``to_choice``) — added to the striatum's input now (mPFC -> striatum);
* **to speech** (``to_speech``) — added to the state speech's prefix is made from, so it
  speaks from its self.

**What it writes has consequences.** In a new brain the projections out start live (a
linear layer's own initialisation, halved): what the basal ganglia choose from and what
speech speaks from carry the self cortex's reading of the moment from the first one, so
silencing the self cortex costs something (``tests/test_anatomy.py``, through the lesion
harness). A life from before it gets them at zero (``checkpoint.seed_self_cortex``), so it
computes exactly what it did until they learn. **The default mode's gain**: what it writes is at full strength at
rest (no words and no world reaching it) and when it chose to ``think`` the moment before,
and at half strength while it is engaged with the world — a fixed prior from the
anticorrelation of the default and task networks, not a learned one.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..nn import projection_head

#: What its projections out are scaled by while it is engaged with the world (1 at rest).
ENGAGED_GAIN = 0.5


#: The projections out (``LIVE``): a linear layer's own initialisation times this in a new
#: brain; zero in a life that gains them (``checkpoint.seed_self_cortex``).
LIVE_SCALE = 0.5
#: The default mode's projections that write into what already worked.
LIVE = ("to_workspace", "to_choice", "to_speech")
#: How fast its sense of how it usually feels (``DefaultMode.usual``) follows each moment, once it
#: has seen enough of them: about the last ten thousand moments it has lived. At the standardiser's
#: usual 0.01 it followed the last few steps, and a step's felt state then read as how it had
#: changed lately; glad and sad, which hold for whole stretches, were lost.
USUAL_RATE = 1e-4


def _live(layer: nn.Linear) -> nn.Linear:
    with torch.no_grad():
        layer.weight.mul_(LIVE_SCALE)
        layer.bias.zero_()
    return layer


class DefaultMode(nn.Module):
    """The self-model and the self cortex's projections out."""

    #: How many moments ahead its foresight looks.
    FORESIGHT = 12

    def __init__(self, model_dim: int, memory_dim: int, channels: int, embodied: bool = True):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0xD3F) % 2**63)
            self.predict = nn.Linear(model_dim, channels)
            self.to_workspace = _live(nn.Linear(model_dim, model_dim))
            self.to_choice = _live(nn.Linear(model_dim, memory_dim))
            self.to_speech = _live(nn.Linear(model_dim, model_dim))
        # The anterior insula's feeling read directly beside what the self cortex made of the
        # moment (AI -> mPFC: Craig 2009; Menon & Uddin 2010): live in a new brain, as the
        # projections out are; zero for a life that gains it (``checkpoint.QUIET_FOR_A_LIFE``), so
        # it computes what it did. On a generator of its own: every other weight is as it was.
        # Through a low-rank bottleneck in a wide brain (``nn.projection_head``): a feeling has few
        # dimensions, and a full matrix would add a layer's worth of weights for it.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0xD5E) % 2**63)
            self.feeling = projection_head(model_dim)
            _live(self.feeling if isinstance(self.feeling, nn.Linear) else self.feeling[-1])
            # And the felt state's own channels as the insula carries them (its body's energy,
            # rest, warmth, pain and health among them): the anterior insula's vector is made
            # from the workspace's feeling tokens, where how hungry or tired it is was faint
            # (a held-out linear read of hunger from it, 0.66 AUC, of valence 0.99).
            self.interoceptive = _live(nn.Linear(channels, model_dim))
        # What it says of how it is reads the felt state's channels once more, on a token of its
        # own beside the write into speech (``forward``'s ``report``): each channel against how it
        # usually feels (its mean and spread over its life, ``RunningStandardiser``, slow so that
        # how hungry it is stays a level and not how much hungrier than a moment ago) and
        # squashed, so every channel shares a range and none rides on a constant or swamps the
        # rest by its size (as the monitor squashes what it normalizes). Zero at first, a new
        # pathway; on a generator of its own.
        from ..selfhood.introspection import RunningStandardiser

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0x5E1F) % 2**63)
            self.felt_now = nn.Linear(channels, model_dim)
        nn.init.zeros_(self.felt_now.weight)
        nn.init.zeros_(self.felt_now.bias)
        self.usual = RunningStandardiser(channels, momentum=USUAL_RATE)
        # Its foresight: the change in each channel of its felt state over the next ``FORESIGHT``
        # moments (hunger rising, tiredness building), from what it knows of itself now. Scored
        # when that moment comes (``LifespanTrainer._foresight``); only a brain with a body lives
        # the moments to score it on. On a generator of its own.
        if embodied:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed((torch.initial_seed() + 0xF02E) % 2**63)
                self.foresee = nn.Linear(model_dim, channels)
            # And from the efference copy of what its body is doing (``world.api.VERBS``, one-hot):
            # "if I eat, my hunger falls" is what an onlooker who sees it now does not know. Zero at
            # first (the foresight as it was), on a generator of its own.
            from world.api import VERBS

            with torch.random.fork_rng(devices=[]):
                self.foresee_act = nn.Linear(len(VERBS), channels)
            nn.init.zeros_(self.foresee_act.weight)
            nn.init.zeros_(self.foresee_act.bias)
        else:
            self.foresee = self.foresee_act = None

    def felt_token(self, state: torch.Tensor) -> torch.Tensor:
        """Its read of the felt state's channels ``state`` ``[B, channels]`` against how it usually
        feels, ``[B, D]``: added to its write into speech (the state's way into what it says, through
        the prefix) and, for the probe, a token of its own beside it (``forward``'s ``report``,
        before the gain)."""
        usual = self.usual(state.float().reshape(-1, state.shape[-1])).reshape(state.shape)
        return self.felt_now(torch.tanh(0.5 * usual).to(self.felt_now.weight.dtype))

    def against_usual(self, state: torch.Tensor) -> torch.Tensor:
        """The felt state's channels ``state`` ``[B, channels]`` against how it usually feels and
        squashed, as its read of them takes them (``felt_token``), float32 and without taking them
        into how it usually feels: what the workspace's readout is asked to keep of how it feels
        (``LifespanTrainer._readout_senses``)."""
        flat = state.detach().float().reshape(-1, state.shape[-1])
        return torch.tanh(0.5 * self.usual.scaled(flat)).reshape(state.shape)

    def acted(self, foresight: torch.Tensor, verbs: Optional[torch.Tensor]) -> torch.Tensor:
        """``foresight`` ``[B, channels]`` with what the efference copy of the action its body is
        taking (``verbs`` ``[B]``, indices into ``world.api.VERBS``; None: nothing more) adds."""
        if verbs is None or self.foresee_act is None:
            return foresight
        from world.api import VERBS

        copy = F.one_hot(verbs.long().reshape(-1), len(VERBS)).to(self.foresee_act.weight)
        return foresight + self.foresee_act(copy).to(foresight.dtype)

    @staticmethod
    def gain(engaged: torch.Tensor, thinking: Optional[torch.Tensor]) -> torch.Tensor:
        """``[B]``: 1 at rest or when it chose to think, ``ENGAGED_GAIN`` while engaged.
        ``engaged`` ``[B]`` in [0, 1]; ``thinking`` the probability it chose ``think`` last
        moment (None: it did not)."""
        inward = 1.0 - engaged.float()
        if thinking is not None:
            inward = torch.maximum(inward, thinking.float().to(inward.device))
        return ENGAGED_GAIN + (1.0 - ENGAGED_GAIN) * inward.clamp(0.0, 1.0)

    def forward(self, cortex: Dict[str, torch.Tensor], engaged: torch.Tensor,
                thinking: Optional[torch.Tensor] = None,
                felt: Optional[torch.Tensor] = None,
                state: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """From the self cortex's ``tokens`` and ``readout`` (and, read beside it, the anterior
        insula's ``felt`` vector ``[B, D]`` and the felt ``state`` ``[B, channels]`` the insula
        carries): ``prediction`` ``[B, channels]``, ``workspace`` ``[B, Q, D]`` (for the next moment's
        self tokens), ``choice`` ``[B, M]``, ``speech`` ``[B, D]``, ``report`` ``[B, 2, D]`` (what it
        says of how it is spoken from: that write, and its read of the felt state's channels against
        how it usually feels; ``[B, 1, D]`` without a felt state), and the ``gain`` they carry."""
        dtype = self.predict.weight.dtype
        tokens, readout = cortex["tokens"].to(dtype), cortex["readout"].to(dtype)
        feeling = None
        if felt is not None and getattr(self, "feeling", None) is not None:
            feeling = self.feeling(felt.to(dtype))
            if state is not None and getattr(self, "interoceptive", None) is not None:
                feeling = feeling + self.interoceptive(state.to(dtype))
        # What it predicts of itself reads what it feels beside what the self cortex made of the
        # moment; what it says of itself carries it too, as directly (the readout's own reading
        # of the moment is large and steady, and a feeling mixed into it first would be a ripple).
        known = readout if feeling is None else readout + feeling
        gain = self.gain(engaged, thinking).to(readout.device, dtype)
        speech = self.to_speech(readout) if feeling is None else self.to_speech(readout) + feeling
        # What it says of how it is (``selfhood/report.py``) is spoken from the same write and, on a
        # token of its own beside it, its read of the felt state's channels against how it usually
        # feels: summed into the write, how hungry or tired it is moved it by a hundredth of its
        # length (energy 0.1 a unit in a write of norm 18 in a lived moment, the insula's feeling
        # 8.5 of its spread), and Broca's area, which reads each prefix token through a norm, did
        # not learn to hear it (docs/training.md, round six).
        report = speech.unsqueeze(1)
        if state is not None and getattr(self, "felt_now", None) is not None:
            felt = self.felt_token(state).to(speech.dtype)
            # Its read of how it feels joins the write into speech itself, so its state reaches its
            # speech through the prefix (nothing trains fixed sentences about it: ``selfhood/report.py``
            # is a probe); zero at first, as the read is.
            speech = speech + felt
            report = torch.stack([speech, felt], dim=1)
        return {
            "prediction": self.predict(known),
            # what it knows of itself now, kept until the moment its foresight is about comes
            "known": known,
            "foresight": None if self.foresee is None else self.foresee(known),
            "workspace": self.to_workspace(tokens) * gain[:, None, None],
            "choice": self.to_choice(known) * gain[:, None],
            "speech": speech * gain[:, None],
            "report": report * gain[:, None, None],
            "gain": gain,
        }


def self_prediction_loss(prediction: torch.Tensor, felt: torch.Tensor) -> torch.Tensor:
    """The self-model against the felt state the self-loop then measured (its label, arriving
    at the end of the same moment): a squared error over every channel."""
    import torch.nn.functional as F

    return F.mse_loss(prediction.float(), felt.detach().float().to(prediction.device))
