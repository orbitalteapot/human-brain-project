"""The self-system as one module, so wiring it into the brain is a small change.

Interoception, affect, metacognition and agency are separate ideas but they form one
loop, and the loop is the point:

    the world model is surprised          -> novelty
    curiosity measures learning progress  -> goal congruence
    metacognition reports its confidence  -> certainty
    agency measures its own leverage      -> control
                                             |
                                             v
                                    appraisal -> affect
                                             |
        +------------------+------------------+
        |                  |                  |
   memory salience    perceptual gain    action temperature
        |                  |                  |
        +------------------+------------------+
                           |
              measured, and fed back as workspace tokens

Every arrow is a real tensor and every box has an objective. That is the whole
difference from the previous design, where the same diagram could have been drawn and
none of the arrows existed.

``SelfSystem`` owns the modules and the running monitors, produces the tokens the
workspace attends over, and returns the losses that train it. ``Brain`` needs to know
about one attribute rather than five, and the trainer needs to add one loss term rather
than six — which is what keeps the integration reviewable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .affect import AffectCore, appraisal_forecast_loss, prosody_loss
from .agency import AgencyModel, agency_loss, realized_control
from .interoception import (
    CHANNELS,
    InteroceptiveEncoder,
    InteroceptiveMonitor,
    InteroceptiveState,
)
from .metacognition import Metacognition, confidence_loss, error_forecast_loss


@dataclass
class SelfWeights:
    """How much each self-objective counts.

    Small on purpose. These objectives are cheap auxiliary heads reading a state that
    other losses are responsible for shaping; if they were weighted comparably to the
    world model they would start dictating the representation, and a workspace
    optimized to make its own confidence predictable is not a workspace optimized to
    perceive anything.
    """

    confidence: float = 0.10
    error_forecast: float = 0.05
    prosody: float = 0.05
    appraisal_forecast: float = 0.05
    agency: float = 0.10


class SelfSystem(nn.Module):
    """The being's model of itself: perceived, appraised, and scored."""

    def __init__(
        self,
        model_dim: int,
        memory_dim: int,
        action_dim: int = 5,
        dropout: float = 0.0,
        weights: Optional[SelfWeights] = None,
    ):
        super().__init__()
        self.weights = weights or SelfWeights()
        self.encoder = InteroceptiveEncoder(model_dim, dropout=dropout)
        self.affect = AffectCore(memory_dim=memory_dim, model_dim=model_dim)
        self.metacognition = Metacognition(memory_dim=memory_dim)
        self.agency = AgencyModel(memory_dim=memory_dim, action_dim=action_dim)

        # Running, non-parametric state. Not nn.Module members: they hold Python
        # floats and belong with the mind state rather than the weights.
        self.monitor = InteroceptiveMonitor()
        self._last_appraisal: Optional[torch.Tensor] = None

    @property
    def num_tokens(self) -> int:
        return self.encoder.num_tokens

    # ------------------------------------------------------------------ forward
    def tokens(self, state: torch.Tensor) -> torch.Tensor:
        """Interoceptive state to workspace tokens, ``[B, num_tokens, model_dim]``."""
        return self.encoder(state)

    def appraise(
        self,
        memory: torch.Tensor,
        *,
        novelty: torch.Tensor,
        goal_congruence: torch.Tensor,
        certainty: torch.Tensor,
        control: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Appraisal to affect, keeping the appraisal for the forecast objective."""
        out = self.affect.appraise(
            memory, novelty=novelty, goal_congruence=goal_congruence,
            certainty=certainty, control=control,
        )
        return out

    def observe(
        self,
        memory: torch.Tensor,
        *,
        surprise: torch.Tensor,
        learning_progress: float = 0.0,
        expected_progress: float = 0.0,
        memory_margin: float = 0.0,
        familiarity: float = 0.0,
        action: Optional[torch.Tensor] = None,
        logits: Optional[torch.Tensor] = None,
        drives: Optional[torch.Tensor] = None,
        age_fraction: float = 0.0,
        boundary: bool = False,
    ) -> Dict[str, object]:
        """One full pass of the self-loop.

        Returns the tensors the losses need, the measured
        :class:`InteroceptiveState` for logging and self-report, and the three causal
        modulations affect produces.
        """
        batch = memory.shape[0]
        device = memory.device

        if action is None:
            action = torch.zeros(batch, dtype=torch.long, device=device)
        agency = self.agency(memory, action)

        meta = self.metacognition(memory, logits=logits) if logits is not None else None
        certainty = (
            meta["confidence"]
            if meta is not None
            else torch.full((batch,), 0.5, device=device, dtype=memory.dtype)
        )

        normalized_surprise = surprise.detach().reshape(-1).float()
        progress = torch.full_like(normalized_surprise, float(learning_progress))
        affect = self.appraise(
            memory,
            novelty=normalized_surprise.to(memory.dtype),
            goal_congruence=progress.to(memory.dtype),
            certainty=certainty.detach().to(memory.dtype),
            control=agency["control"].detach().to(memory.dtype),
        )

        drive_values = None
        if drives is not None:
            drive_values = drives.detach().float().reshape(batch, -1)[0].tolist()

        state = self.monitor.observe(
            surprise=float(normalized_surprise.mean()),
            learning_progress=learning_progress,
            expected_progress=expected_progress,
            confidence=float(certainty.detach().float().mean()),
            memory_margin=memory_margin,
            familiarity=familiarity,
            valence=float(affect["valence"].detach().float().mean()),
            arousal=float(affect["arousal"].detach().float().mean()),
            control=float(agency["control"].detach().float().mean()),
            drives=drive_values,
            age_fraction=age_fraction,
            boundary=boundary,
        )

        previous, self._last_appraisal = self._last_appraisal, affect["appraisal"].detach()
        return {
            "state": state,
            "tensor": state.to_tensor(batch, device, memory.dtype),
            "affect": affect,
            "agency": agency,
            "metacognition": meta,
            "previous_appraisal": previous,
            # The three causal outlets, named so a caller cannot use them by accident.
            "salience": affect["salience"],
            "gain": affect["gain"],
            "temperature": affect["temperature"],
        }

    # ------------------------------------------------------------------- losses
    def losses(
        self,
        observation: Dict[str, object],
        *,
        correct: Optional[torch.Tensor] = None,
        actual_error: Optional[torch.Tensor] = None,
        actual_next_memory: Optional[torch.Tensor] = None,
        mel: Optional[torch.Tensor] = None,
        mel_mask: Optional[torch.Tensor] = None,
        speech_present: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Every self-objective that has a label available this step.

        Each is skipped rather than faked when its label is absent — a silent corpus
        has no prosody, and a step with nothing checkable has no correctness. Returning
        a zero for a missing label would train the head toward the mean of nothing.
        """
        device = observation["affect"]["valence"].device
        total = torch.zeros((), device=device)
        metrics: Dict[str, float] = {}

        meta = observation["metacognition"]
        if meta is not None and correct is not None:
            value = confidence_loss(meta["logit"], correct)
            total = total + self.weights.confidence * value
            metrics["self_confidence"] = float(value.detach())

            if actual_error is not None:
                value = error_forecast_loss(meta["expected_error"], actual_error)
                total = total + self.weights.error_forecast * value
                metrics["self_error_forecast"] = float(value.detach())

        if mel is not None:
            value = prosody_loss(
                observation["affect"]["prosody"], mel, mel_mask, speech_present
            )
            total = total + self.weights.prosody * value
            metrics["self_prosody"] = float(value.detach())

        previous = observation["previous_appraisal"]
        if previous is not None and previous.shape == observation["affect"]["appraisal"].shape:
            # The forecast made last step is scored against this step's appraisal, so
            # the label is simply the future arriving.
            value = appraisal_forecast_loss(
                observation["affect"]["appraisal_forecast"],
                observation["affect"]["appraisal"],
            )
            total = total + self.weights.appraisal_forecast * value
            metrics["self_appraisal"] = float(value.detach())

        if actual_next_memory is not None:
            value = agency_loss(observation["agency"], actual_next_memory)
            total = total + self.weights.agency * value
            metrics["self_agency"] = float(value.detach())
            with torch.no_grad():
                # Reported, never optimized. Rewarding control directly would teach the
                # being to claim agency it does not have.
                metrics["self_control"] = float(
                    realized_control(observation["agency"], actual_next_memory).mean()
                )

        state: InteroceptiveState = observation["state"]
        metrics.update(
            {
                "self_valence": state.valence,
                "self_arousal": state.arousal,
                "self_confidence_value": state.confidence,
                "self_surprise": state.surprise,
            }
        )
        return total, metrics

    # -------------------------------------------------------------- persistence
    def state(self) -> Dict[str, object]:
        return {"monitor": self.monitor.state()}

    def load_state(self, state: Dict[str, object]) -> None:
        self.monitor.load_state((state or {}).get("monitor", {}))


def neutral_tokens(
    system: SelfSystem, batch: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Workspace tokens for a default self-state — the ablation control.

    Used by ``brain/eval/selfhood.py`` to run the identical input with the self-system
    neutralized. If behaviour does not change between this and the real state, the
    interoceptive channel is carrying nothing and the whole system is decoration
    again, which is precisely the regression the ablation test exists to catch.
    """
    return system.tokens(InteroceptiveState().to_tensor(batch, device, dtype))
