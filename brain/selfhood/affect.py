"""Affect: feelings that change what happens.

The old amygdala produced a three-number "affect" vector on every forward pass. No loss
trained it and nothing read it — the audit measured its gradient as exactly zero across
every corpus. It was a feeling in the sense that a painted-on dial is a speedometer.

Two things have to be true before calling something affect, and both are testable:

**It has to be about something.** Core affect is not a free-floating mood; appraisal
theory derives it from specific evaluations of the situation. The four appraisal
variables used here are ones the brain already computes for other reasons, so none of
them is invented for the occasion:

    novelty          world-model prediction error        (cerebellum)
    goal congruence  learning progress                   (curiosity)
    certainty        confidence and retrieval margin     (metacognition, hippocampus)
    control          did my own attention change this    (agency)

Valence and arousal are read *out* of those, which is what makes the affect
interpretable: you can ask why it is negative and get an answer in terms of the four.

**It has to do something.** A feeling that changes no behaviour is decoration, and
decoration is the specific sin being corrected. Affect here has three causal outlets,
each of which can be ablated and measured:

    salience         raises or lowers the chance an episode is written to memory, and
                     how strongly what is written is kept (``salience_weight``)
    gain             modulates top-down gain on vision and hearing
    temperature      widens or narrows exploration in action selection

``brain/eval/selfhood.py`` ablates each one and asserts behaviour changes. If removing
affect leaves behaviour identical, the module is decoration again and the test fails —
which is the only guarantee worth having here.

Training is self-supervised twice over. Affect must predict its own appraisal variables
one step ahead, using labels that arrive for free a step later; and where speech is
present it must predict the prosody of what was heard, which is measurable directly
from the waveform. The second objective is what the original design intended
``prosody_weight`` for; that config field weights it (``SelfWeights.prosody``).

Salience has a label of its own (``salience_loss``): what in this moment matters, each
row its own (``salience_target``). Something new: its surprise against what it usually
meets, the quantity arousal is anchored to. And where it lives in a body, what matters to
it (``matters``): how much it hurts, how upset the most upset person in view is, and the
hurt the moment brings (a threat). A memory outlet is about what mattered; these push the
head up as readily as down. (Weighting a loss by it could not train it: a weight on a
positive loss is only ever pushed down.) How much better or worse than expected the step
went is not in it: that is one number for every moment of a step, near its ceiling in a
lived one, and beside it what mattered in the moment counted for little (docs/lesions.md,
round eight). What hurts and who is upset the appraisal does not hand it: they reach the
amygdala by pathways of their own, the insula's felt body and the people's faces, voices
and the temporoparietal junction's reading of them (``salience_drive``,
``regions/amygdala.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Appraisal variables, in the order the head consumes them.
APPRAISALS = ("novelty", "goal_congruence", "certainty", "control")


@dataclass
class Affect:
    """Core affect plus the appraisal that produced it."""

    valence: float = 0.0        # [-1, 1] — bad to good
    arousal: float = 0.0        # [0, 1]  — calm to activated
    novelty: float = 0.0        # [0, 1]  — surprise against this being's own history
    goal_congruence: float = 0.0  # [-1, 1] — progress against what it expected
    certainty: float = 0.0
    control: float = 0.0

    def describe(self) -> str:
        """Why it feels the way it does, in terms of the appraisal.

        The point of naming the state is not the label but the *because* — a system
        that says "frustrated because effort is not paying off" is reporting the
        appraisal variables, which can be checked against their measured values.
        """
        if self.arousal < 0.25 and abs(self.valence) < 0.2:
            mood = "quiet"
        elif self.valence >= 0.2 and self.novelty >= 0.5:
            mood = "interested"
        elif self.valence >= 0.2:
            mood = "settled"
        elif self.valence <= -0.2 and self.certainty < 0.4:
            mood = "confused"
        elif self.valence <= -0.2 and self.goal_congruence <= -0.3:
            mood = "frustrated"
        elif self.valence <= -0.2:
            mood = "uneasy"
        else:
            mood = "neutral"

        because = []
        if self.novelty >= 0.6:
            because.append("this is unlike what I predicted")
        elif self.novelty <= 0.2:
            because.append("this is going as expected")
        if self.goal_congruence >= 0.3:
            because.append("I am getting it faster than I expected")
        elif self.goal_congruence <= -0.3:
            because.append("I expected to be getting somewhere and I am not")
        if self.certainty <= 0.3:
            because.append("I am unsure")
        if self.control >= 0.6:
            because.append("what I attend to is changing what I see")
        elif self.control <= 0.2:
            because.append("what I do makes little difference here")
        return f"{mood}: {'; '.join(because)}" if because else mood


def prosody_targets(mel: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Measurable prosody of a heard utterance, ``[B, 4]``.

    Mean and spread of log-energy and of spectral centroid, over the frames of a
    window. These are *measurements*, not annotations — which is the entire reason the
    affect system can be trained at all without anyone labelling emotions.

    Energy carries loudness and stress; the centroid tracks where the spectral mass
    sits, which moves with pitch and voice quality. Neither is f0, and a pitch tracker
    would be better — but a tracker is a dependency and an error source, and these two
    correlate with the prosodic contour well enough to shape a four-dimensional target.

    ``mel`` is ``[B, T, M]`` log-mel. ``mask`` marks real frames ``[B, T]``.
    """
    mel = mel.float()
    if mel.dim() != 3:
        raise ValueError(f"expected [B, T, M] log-mel, got {tuple(mel.shape)}")
    batch, frames, bins = mel.shape

    if mask is None:
        weights = torch.ones(batch, frames, device=mel.device)
    else:
        weights = mask.float()
        # Neutralize padded frames *before* any arithmetic. Zeroing the weights alone
        # is not enough: the centroid below exponentiates, a padded frame carrying a
        # large value overflows to inf, inf/inf is NaN, and NaN multiplied by a zero
        # weight is still NaN — so one padded window silently destroys the whole
        # batch's prosody target. Verified by test.
        mel = mel.masked_fill(~mask.unsqueeze(-1), 0.0)
    total = weights.sum(dim=1).clamp_min(1.0)

    # Log-mel is already logarithmic, so the mean over bins is a log-energy proxy.
    energy = mel.mean(dim=-1)                                   # [B, T]

    # Spectral centroid over mel bins. Exponentiate first: a centroid computed on log
    # magnitudes is dominated by near-silent bins, which inverts the quantity. Clamped
    # because real log-mel of near-silence is very negative and a bad frame can be
    # very positive; neither should become inf.
    magnitude = mel.clamp(-30.0, 30.0).exp().clamp_min(1e-6)
    positions = torch.arange(bins, device=mel.device, dtype=torch.float32)
    centroid = (magnitude * positions).sum(dim=-1) / magnitude.sum(dim=-1).clamp_min(1e-6)
    centroid = centroid / max(bins - 1, 1)                      # to [0, 1]

    def moments(signal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = (signal * weights).sum(dim=1) / total
        variance = ((signal - mean.unsqueeze(1)) ** 2 * weights).sum(dim=1) / total
        return mean, variance.clamp_min(1e-8).sqrt()

    energy_mean, energy_std = moments(energy)
    centroid_mean, centroid_std = moments(centroid)
    return torch.stack([energy_mean, energy_std, centroid_mean, centroid_std], dim=-1)


class AffectCore(nn.Module):
    """Appraisal to core affect, with the three causal outlets.

    Replaces ``regions/amygdala.py``. Sized far larger than the 0.2M it had, because
    parameters freed by removing the vocal cortex go here — but it is still small,
    since the job is a mapping from four appraisal variables and a cognitive state to
    two numbers and three modulations, not a representation of the world.
    """

    def __init__(
        self,
        memory_dim: int,
        model_dim: int,
        hidden: int = 512,
        prosody_dim: int = 4,
        prosody: bool = True,
        gain: bool = True,
    ):
        """``prosody`` / ``gain``: whether the brain has hearing to ground prosody in,
        and any sense for the gain to act on (``brain/modalities.py``); a head with
        nothing to read or drive is not built."""
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(memory_dim + len(APPRAISALS), hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        # Valence is signed, arousal is not; separate activations rather than one
        # tanh over both, since an arousal of -1 is not a state.
        self.valence_head = nn.Sequential(nn.Linear(hidden, 1), nn.Tanh())
        self.arousal_head = nn.Sequential(nn.Linear(hidden, 1), nn.Sigmoid())

        # Grounding: predict the prosody of what was heard. Measurable target.
        if prosody:
            self.prosody_head = nn.Linear(hidden, prosody_dim)
        # Self-prediction: forecast the next step's appraisal variables. The label
        # arrives one step later for free, which is what makes it self-supervised.
        self.appraisal_forecast = nn.Linear(hidden, len(APPRAISALS))

        # The three outlets read the affect itself, not merely the trunk beneath it.
        # That ordering is the difference between valence and arousal *being* the
        # affect and being two more readouts sitting beside it: measured, a parallel
        # arrangement leaves both heads with no gradient at all, because nothing
        # downstream consumes them.
        outlet = hidden + 2

        # Causal outlet 1: how strongly this moment should be written to memory.
        self.salience_head = nn.Sequential(nn.Linear(outlet, 1), nn.Sigmoid())
        # Causal outlet 2: top-down gain on the sensory cortices. Zero-initialized so
        # it starts as the identity and has to earn its influence — the same discipline
        # TopDownModulation uses.
        if gain:
            self.gain_head = nn.Linear(outlet, model_dim)
            nn.init.zeros_(self.gain_head.weight)
            nn.init.zeros_(self.gain_head.bias)
        # Causal outlet 3: exploration temperature for action selection. Drawn here, where it
        # always was; in a brain it is the locus coeruleus's (``regions/neuromodulators.py``),
        # which takes it with its weights: exploration is noradrenaline's job.
        self.temperature_head = nn.Sequential(nn.Linear(outlet, 1), nn.Softplus())

    def forward(
        self, memory: torch.Tensor, appraisal: torch.Tensor,
        arousal_drive: Optional[torch.Tensor] = None,
        salience_drive: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """``memory`` ``[B, memory_dim]``, ``appraisal`` ``[B, 4]``. ``arousal_drive`` ``[B]``:
        the locus coeruleus's burst (``LocusCoeruleus.arouse``), added to arousal before its
        sigmoid, so what the trunk makes of the moment shapes arousal around it; None: arousal
        is the trunk's alone, as it was. ``salience_drive`` ``[B]``: what the amygdala's lateral
        nucleus makes of the felt body and the people in view (``Amygdala.weigh``), added to
        salience before its sigmoid; None: salience is the trunk's alone, as it was."""
        if appraisal.shape[-1] != len(APPRAISALS):
            raise ValueError(
                f"expected {len(APPRAISALS)} appraisal variables {APPRAISALS}, "
                f"got {appraisal.shape[-1]}"
            )
        hidden = self.trunk(torch.cat([memory, appraisal.to(memory.dtype)], dim=-1))
        valence = self.valence_head(hidden).squeeze(-1)
        # The head's linear layer, then its sigmoid (``arousal_head``'s two), with the drive
        # between them: the same arousal as before when there is none.
        logit = self.arousal_head[0](hidden).squeeze(-1)
        if arousal_drive is not None:
            logit = logit + arousal_drive.to(logit.dtype).reshape(logit.shape)
        arousal = self.arousal_head[1](logit)
        # Everything the affect *does*, it does through valence and arousal.
        felt = torch.cat([hidden, valence.unsqueeze(-1), arousal.unsqueeze(-1)], dim=-1)
        # The head's linear layer, then its sigmoid, with the lateral nucleus's drive between
        # them: the same salience as before when there is none.
        tagged = self.salience_head[0](felt).squeeze(-1)
        if salience_drive is not None:
            tagged = tagged + salience_drive.to(tagged.dtype).reshape(tagged.shape)
        out = {
            "valence": valence,
            "arousal": arousal,
            "appraisal_forecast": self.appraisal_forecast(hidden),
            "salience": self.salience_head[1](tagged),
            # What the outlets read: the locus coeruleus reads it for the temperature.
            "felt": felt,
        }
        if hasattr(self, "temperature_head"):
            # Centred on 1.0: neutral affect leaves action selection exactly as it was.
            out["temperature"] = 1.0 + self.temperature_head(felt).squeeze(-1) - 0.6931472
        if hasattr(self, "prosody_head"):
            out["prosody"] = self.prosody_head(hidden)
        if hasattr(self, "gain_head"):
            out["gain"] = self.gain_head(felt)
        return out

    def appraise(
        self,
        memory: torch.Tensor,
        novelty: torch.Tensor,
        goal_congruence: torch.Tensor,
        certainty: torch.Tensor,
        control: torch.Tensor,
        arousal_drive: Optional[torch.Tensor] = None,
        salience_drive: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Convenience wrapper taking the appraisal variables by name (and the locus
        coeruleus's drive of arousal and the lateral nucleus's of salience, ``forward``'s)."""
        appraisal = torch.stack(
            [
                novelty.reshape(-1),
                goal_congruence.reshape(-1),
                certainty.reshape(-1),
                control.reshape(-1),
            ],
            dim=-1,
        )
        out = self(memory, appraisal, arousal_drive, salience_drive)
        out["appraisal"] = appraisal
        return out

    @staticmethod
    def to_affect(outputs: Dict[str, torch.Tensor], row: int = 0) -> Affect:
        """Row ``row`` of the affect core's ``outputs`` as an ``Affect``: valence, arousal and the four
        appraisals."""
        appraisal = outputs["appraisal"][row]
        return Affect(
            valence=float(outputs["valence"][row]),
            arousal=float(outputs["arousal"][row]),
            novelty=float(appraisal[0]),
            goal_congruence=float(appraisal[1]),
            certainty=float(appraisal[2]),
            control=float(appraisal[3]),
        )


# ------------------------------------------------------------------------ losses
def prosody_loss(
    predicted: torch.Tensor, mel: Optional[torch.Tensor],
    mask: Optional[torch.Tensor] = None,
    present: Optional[torch.Tensor] = None,
    target: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Ground affect in how things were said.

    Scored only on samples that actually contain speech; a silent window has no
    prosody, and training the head to predict the prosody of silence would teach it
    that the average utterance is flat. ``target`` is ``prosody_targets(mel, mask)``
    already measured (by the ear, wherever it runs); otherwise it is measured here.
    """
    target = (prosody_targets(mel, mask) if target is None else target).detach()
    if present is not None:
        keep = present.reshape(-1).bool()
        if not bool(keep.any()):
            return predicted.sum() * 0.0
        predicted, target = predicted[keep], target[keep]
    return F.smooth_l1_loss(predicted.float(), target)


def appraisal_forecast_loss(
    forecast: torch.Tensor, next_appraisal: torch.Tensor
) -> torch.Tensor:
    """Affect must predict the situation it is about to be in.

    This is the objective that makes affect *anticipatory* rather than a running
    commentary. Its label is the next step's appraisal, which arrives for free — and
    it is available on every corpus, including the silent ones where prosody is not.
    """
    return F.smooth_l1_loss(forecast.float(), next_appraisal.detach().float())


def salience_weight(salience: torch.Tensor) -> torch.Tensor:
    """How strongly a moment of ``salience`` (in [0, 1]) is written and kept: twice it, so
    neutral salience (0.5) weighs 1.0 and leaves surprise alone to decide, as before there
    was any affect. Carries no gradient: it is an outlet, trained by ``salience_loss``."""
    return (2.0 * salience.detach().float()).clamp(0.0, 2.0)


def salience_target(targets: Dict[str, torch.Tensor]) -> torch.Tensor:
    """What in this moment matters, as measured, each row its own, in [0, 1]: something new (the
    arousal target: its surprise against what it usually meets, ``targets["arousal"]``) and,
    where it is measured (``targets["matters"]``, ``[B, k]``: a lived moment), what matters to
    it in the moment (how much it hurts, how upset the most upset person in view is, the hurt
    the moment brings: ``LifespanTrainer._what_matters``), as the chance of any of them:
    ``1 - (1 - new) x prod(1 - matters)``. The valence target is not in it: how much better or
    worse than expected the step went is one number for every moment of a step, near its
    ceiling in a lived one (|valence| 0.81 to 0.90 on the mean in round seven's brains), and
    as the larger of it and the arousal target the label was that number, with what mattered
    in the moment adding little on top (docs/lesions.md, round eight)."""
    new = targets["arousal"].float().reshape(-1).clamp(0.0, 1.0)
    quiet = 1.0 - new
    matters = targets.get("matters")
    if matters is not None:
        matters = matters.float().to(new.device).reshape(new.shape[0], -1).clamp(0.0, 1.0)
        quiet = quiet * (1.0 - matters).prod(dim=-1)
    return 1.0 - quiet


def salience_loss(affect: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Salience against what in the moment mattered (``salience_target``): a squared error, so
    the head is pushed up where the moment mattered and down where it did not."""
    return F.mse_loss(affect["salience"].float(), salience_target(targets).detach())


def affect_anchor_loss(
    affect: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]
) -> torch.Tensor:
    """Fix what valence and arousal *mean*, without fixing what they compute.

    Without this, valence is a learned readout whose sign nothing determines: the
    outlets it feeds (salience, gain, temperature) are indifferent to whether "good"
    is +1 or -1, so the words ``Affect.describe`` attaches to a state — content,
    frustrated, curious — would rest on a sign chosen by initialization.

    The anchor follows predictive accounts of emotion, in which valence is the rate at
    which prediction error falls relative to what was expected (Joffily & Coricelli,
    2013; Van de Cruys, 2017) and arousal tracks unexpectedness:

        valence -> tanh((learning progress - expected progress) / running scale)
        arousal -> sigmoid(standardized surprise)

    Both are measured, both arrive free, and the weight is small: the trunk still reads
    memory and all four appraisals, and the outlets still shape what it learns. This
    pins the axes, not the function. It is one theory of affect, not the only one, and
    it is chosen because its quantities exist here and can be checked.
    """
    valence = F.mse_loss(affect["valence"].float(), targets["valence"].float())
    arousal = F.mse_loss(affect["arousal"].float(), targets["arousal"].float())
    return valence + arousal
