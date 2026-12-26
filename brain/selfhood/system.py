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
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .affect import (
    AffectCore, affect_anchor_loss, appraisal_forecast_loss, prosody_loss, salience_loss,
)
from .agency import AgencyModel, agency_loss, realized_control
from .interoception import (
    CHANNEL_INDEX,
    InteroceptiveEncoder,
    InteroceptiveMonitor,
    InteroceptiveState,
)
from .introspection import Introspection, introspection_loss
from .metacognition import Metacognition, confidence_loss, error_forecast_loss

# The running scales that say what a surprise or a setback is *for this being*. They are
# kept in float32 whatever dtype the rest of the module is cast to; see
# ``SelfSystem._apply`` for why and ``tests/test_selfhood_precision.py`` for the proof.
RUNNING_SCALES = ("rpe_scale", "surprise_mean", "surprise_var")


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
    affect_anchor: float = 0.05
    # Salience against how strongly the moment was felt (``affect.salience_loss``).
    salience: float = 0.05
    # The sense that its processing was disturbed. Unlike the others it is meant to
    # shape the representation a little — its loss reaches the core so the core comes
    # to hold that something was off — so it is weighted like confidence, not lower.
    introspection: float = 0.10


class SelfSystem(nn.Module):
    """The being's model of itself: perceived, appraised, and scored."""

    def __init__(
        self,
        model_dim: int,
        memory_dim: int,
        action_dim: int = 7,
        dropout: float = 0.0,
        weights: Optional[SelfWeights] = None,
        prosody: bool = True,
        gain: bool = True,
        streams: int = 4,
    ):
        super().__init__()
        self.weights = weights or SelfWeights()
        self.encoder = InteroceptiveEncoder(model_dim, dropout=dropout)
        self.affect = AffectCore(memory_dim=memory_dim, model_dim=model_dim,
                                 prosody=prosody, gain=gain)
        self.metacognition = Metacognition(memory_dim=memory_dim)
        self.agency = AgencyModel(memory_dim=memory_dim, action_dim=action_dim)
        # Drawn from its own generator, seeded from the brain's seed without consuming a
        # draw, so every other module of a new brain starts exactly as it did before this
        # head existed (``tests/test_introspection.py``).
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0x1D) % 2**63)
            self.introspection = Introspection(memory_dim=memory_dim, workspace_dim=model_dim,
                                               streams=streams)

        # Running, non-parametric state. Not nn.Module members: they hold Python
        # floats and belong with the mind state rather than the weights.
        self.monitor = InteroceptiveMonitor()
        self._last_appraisal: Optional[torch.Tensor] = None

        # Running scales for the affect anchor. Buffers, so they are saved with the
        # weights: how big a surprise or a setback is *for this being* is learned over
        # its life and belongs to it, not to a constant in this file. Always float32,
        # even when every weight around them is bf16 (``_apply`` below).
        self.register_buffer("rpe_scale", torch.tensor(0.05, dtype=torch.float32))
        self.register_buffer("surprise_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("surprise_var", torch.tensor(1.0, dtype=torch.float32))

    # ------------------------------------------------------------- precision
    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True):
        """Move with the module, but never leave float32.

        The trainer casts the whole brain with ``model.to(dtype=bfloat16)``, and a
        plain buffer is cast with it. These three are exponential moving averages at
        rate 0.01, and bf16 keeps 8 bits of mantissa: near a surprise level of 3 its
        step is 1/64, so the increment each update adds is mostly rounded away and
        the estimate stalls well short of the truth. Over 3000 updates of surprise
        ~3.0 +/- 0.3 and a progress error of 0.002, float32 reaches surprise_mean 2.999
        and rpe_scale 0.0020 (arousal 0.50 at the mean surprise, as it should be);
        bf16 stalls near 2.69 and 0.0045, and the mean surprise then reads as arousal
        0.69. Valence and arousal are defined against these numbers, so in bf16 the
        being would feel persistently surprised by its own ordinary day.

        Restoring from the tensor held *before* the cast, rather than re-floating the
        cast result, means a ``.to(bfloat16)`` costs these values nothing at all — not
        even one rounding. Device moves (``.to(device)``, ``.cuda()``, ``to_empty``)
        still apply, because the result's device is what is kept. They stay registered
        buffers, so ``state_dict`` saves them and ``load_state_dict`` restores them.
        """
        before = {name: self._buffers[name] for name in RUNNING_SCALES}
        super()._apply(fn, recurse)
        for name, original in before.items():
            moved = self._buffers[name]
            if original is not None and moved is not None and moved.dtype != torch.float32:
                self._buffers[name] = original.to(device=moved.device, dtype=torch.float32)
        return self

    def _load_from_state_dict(self, *args, **kwargs) -> None:
        """Load the scales, then make sure they are still float32.

        A normal load copies into the existing float32 buffer, so a checkpoint written
        before this fix — when the scales were saved as bf16 — loads into float32 (with
        the rounding the old run already suffered, which cannot be undone). The guard
        is for ``load_state_dict(..., assign=True)``, which replaces the buffer with
        the checkpoint's own tensor and would otherwise bring bf16 straight back.
        """
        super()._load_from_state_dict(*args, **kwargs)
        for name in RUNNING_SCALES:
            value = self._buffers.get(name)
            if value is not None and value.dtype != torch.float32:
                self._buffers[name] = value.float()

    @property
    def num_tokens(self) -> int:
        """How many tokens the self hands the workspace."""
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
        evidence: Optional[torch.Tensor] = None,
        drives: Optional[torch.Tensor] = None,
        age_fraction: float = 0.0,
        boundary: bool = False,
        embodiment: Optional[Dict[str, float]] = None,
        workspace: Optional[torch.Tensor] = None,
        introspect_from: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """One full pass of the self-loop.

        Returns the tensors the losses need, the measured
        :class:`InteroceptiveState` for logging and self-report, and the three causal
        modulations affect produces. ``embodiment`` is the body schema's reading
        (conversation only; training leaves it out and the body reads whole).

        ``workspace`` is the workspace's summary of this moment (``encode``'s
        ``"workspace"``), which the introspective head reads beside memory; only that
        head reads it. ``introspect_from`` is the same memory with its graph, for that
        head alone. Training passes ``memory`` detached — the other heads read a state
        other losses shape — and the undetached memory and workspace here, because the
        introspection loss is meant to reach the core. Without it the head reads
        ``memory``.

        The ``disturbance`` channel is per row in the returned ``tensor`` (each row of a
        batch perceives its own sense of disturbance next moment, since moments are
        perturbed row by row); every other channel is the batch's, as before. The
        :class:`InteroceptiveState` holds its batch mean.
        """
        batch = memory.shape[0]
        device = memory.device

        if action is None:
            action = torch.zeros(batch, dtype=torch.long, device=device)
        agency = self.agency(memory, action)

        meta = (
            self.metacognition(memory, logits=logits, evidence=evidence)
            if logits is not None or evidence is not None
            else None
        )
        certainty = (
            meta["confidence"]
            if meta is not None
            else torch.full((batch,), 0.5, device=device, dtype=memory.dtype)
        )

        normalized_surprise = surprise.detach().reshape(-1).float()
        # Appraisals are evaluations against this being's own norms, not raw readings:
        # novelty is surprise relative to what it usually meets, and goal congruence is
        # progress relative to what it expected. Those two are also exactly what
        # valence and arousal are anchored to, so the affect reads its appraisal rather
        # than having to discover the expectation it was never shown.
        targets = self._affect_targets(
            normalized_surprise, float(learning_progress), float(expected_progress)
        )
        affect = self.appraise(
            memory,
            novelty=targets["arousal"].to(memory.dtype),
            goal_congruence=targets["valence"].to(memory.dtype),
            certainty=certainty.detach().to(memory.dtype),
            control=agency["control"].detach().to(memory.dtype),
        )

        drive_values = None
        if drives is not None:
            drive_values = drives.detach().float().reshape(batch, -1)[0].tolist()

        # Whether something is off: read from the core's state after the moment.
        introspection = self.introspection(
            memory if introspect_from is None else introspect_from, workspace)
        disturbance = introspection["disturbance"].detach().float().reshape(-1)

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
            embodiment=embodiment,
            disturbance=float(disturbance.mean()),
        )
        tensor = state.to_tensor(batch, device, memory.dtype)
        if disturbance.numel() == batch:
            tensor[:, CHANNEL_INDEX["disturbance"]] = disturbance.clamp(0.0, 1.0).to(
                device, memory.dtype)

        previous, self._last_appraisal = self._last_appraisal, affect["appraisal"].detach()
        return {
            "state": state,
            "tensor": tensor,
            "affect": affect,
            "agency": agency,
            "metacognition": meta,
            "introspection": introspection,
            "previous_appraisal": previous,
            "affect_targets": targets,
            # The three causal outlets, named so a caller cannot use them by accident.
            "salience": affect["salience"],
            "gain": affect.get("gain"),
            "temperature": affect["temperature"],
        }

    @torch.no_grad()
    def _affect_targets(
        self, surprise: torch.Tensor, progress: float, expected: float
    ) -> Dict[str, torch.Tensor]:
        """What valence and arousal should read, from measured quantities.

        Better-than-expected progress is positive, a plateau after expecting progress
        is negative; surprise relative to this being's own history is arousing. The
        running scales update only while training, so a conversation cannot slowly
        recalibrate what counts as a setback.

        All of it is float32 — the input is floated and autocast is switched off — and
        so are the returned targets, whatever the module's dtype. That is what both
        callers expect: ``observe`` casts them to the activation dtype for the
        appraisal, and ``affect_anchor_loss`` scores them in float32. Computing a target
        in bf16 would put back exactly the rounding the float32 buffers exist to avoid.
        """
        rpe = float(progress) - float(expected)
        surprise = surprise.detach().float()
        with torch.autocast(device_type=surprise.device.type, enabled=False):
            if self.training:
                self.rpe_scale.mul_(0.99).add_(0.01 * abs(rpe)).clamp_(min=1e-4)
                level = float(surprise.mean())
                delta = level - float(self.surprise_mean)
                self.surprise_mean.add_(0.01 * delta)
                self.surprise_var.mul_(0.99).add_(0.01 * delta * delta).clamp_(min=1e-6)
            scale = self.rpe_scale.to(surprise.device, torch.float32)
            mean = self.surprise_mean.to(surprise.device, torch.float32)
            var = self.surprise_var.to(surprise.device, torch.float32)
            valence = torch.full_like(surprise, rpe).div(2.0 * scale).tanh()
            z = (surprise - mean) / var.sqrt()
            return {"valence": valence, "arousal": torch.sigmoid(z)}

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
        prosody: Optional[torch.Tensor] = None,
        perturbed: Optional[torch.Tensor] = None,
        perturbed_stream: Optional[torch.Tensor] = None,
        labelled: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Every self-objective that has a label available this step.

        Each is skipped rather than faked when its label is absent — a silent corpus
        has no prosody, and a step with nothing checkable has no correctness. Returning
        a zero for a missing label would train the head toward the mean of nothing.

        ``perturbed`` / ``perturbed_stream`` are introspection's labels: which rows of
        this moment had a stream disturbed, and which (``brain/eval/perturbation.py``).
        Training always gives them — all False when nothing was planted, so the head
        learns from clean moments too.

        ``labelled`` (``[B]`` bool) names the rows whose ``correct``/``actual_error`` are
        real labels; the others (a window with no words to describe) are left out of the
        confidence and error-forecast losses, and with no labelled row both are skipped.
        None: every row is labelled.
        """
        device = observation["affect"]["valence"].device
        total = torch.zeros((), device=device)
        metrics: Dict[str, float] = {}

        meta = observation["metacognition"]
        logit = expected = None
        if meta is not None and correct is not None:
            logit, expected = meta["logit"], meta["expected_error"]
            if labelled is not None:
                keep = labelled.reshape(-1).to(logit.device, torch.bool)
                logit, expected = logit[keep], expected[keep]
                correct = correct.reshape(-1).to(logit.device)[keep]
                if actual_error is not None:
                    actual_error = actual_error.reshape(-1).to(logit.device)[keep]
        if logit is not None and logit.numel():
            value = confidence_loss(logit, correct)
            total = total + self.weights.confidence * value
            metrics["self_confidence"] = float(value.detach())

            if actual_error is not None:
                value = error_forecast_loss(expected, actual_error)
                total = total + self.weights.error_forecast * value
                metrics["self_error_forecast"] = float(value.detach())

        if (mel is not None or prosody is not None) and "prosody" in observation["affect"]:
            # ``prosody`` is the measured target itself (``prosody_targets``), as the
            # ear hands it over (``brain/regions/senses.py``); ``mel`` is measured here.
            value = prosody_loss(
                observation["affect"]["prosody"], mel, mel_mask, speech_present,
                target=prosody,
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

        targets = observation.get("affect_targets")
        if targets is not None:
            value = affect_anchor_loss(observation["affect"], targets)
            total = total + self.weights.affect_anchor * value
            metrics["self_affect_anchor"] = float(value.detach())
            value = salience_loss(observation["affect"], targets)
            total = total + self.weights.salience * value
            metrics["self_salience"] = float(value.detach())

        introspection = observation.get("introspection")
        if introspection is not None and perturbed is not None:
            stream = perturbed_stream if perturbed_stream is not None else \
                torch.zeros_like(perturbed, dtype=torch.long)
            value = introspection_loss(introspection, perturbed, stream)
            total = total + self.weights.introspection * value
            metrics["self_introspection"] = float(value.detach())
            metrics["self_disturbance"] = float(introspection["disturbance"].detach().float().mean())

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
        """The interoceptive monitor's running scales, for saving."""
        return {"monitor": self.monitor.state()}

    def load_state(self, state: Dict[str, object]) -> None:
        """Restore the interoceptive monitor's running scales."""
        self.monitor.load_state((state or {}).get("monitor", {}))


def neutral_tokens(
    system: SelfSystem, batch: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Workspace tokens for a default self-state: the ablation's control.

    ``brain/eval/selfstate.py`` runs the identical moments once with the real self-state
    and once with these tokens (and once with another moment's own), and compares its
    policy's choices — a permutation test on draws, a threshold fixed beforehand, and
    ``causal_efficacy``'s paired score beside it — in ``selfcheck.py`` and the daily
    battery. If its choices did not change between this and the real state, the channel
    would be carrying nothing it acts on.
    """
    return system.tokens(InteroceptiveState().to_tensor(batch, device, dtype))
