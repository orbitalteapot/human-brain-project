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

**Where the parts are** (docs/brain-anatomy.md). The loop runs through regions of their own,
as it does in a brain, and this module is the order it runs them in — not a region:

    insula              the felt state: the monitor, the feeling tokens, the anterior insula
    amygdala            appraisal -> valence, arousal, salience, the senses' gain; a fast route
    anterior_cingulate  metacognition, the sense that something is off, control
    parietal            agency: what its own choice changes
    vta                 dopamine: the error valence is anchored to, and its scale
    locus_coeruleus     noradrenaline: the surprise arousal is anchored to, and exploration

In a ``Brain`` they are the brain's own regions (``brain.insula`` ...) and this object only
refers to them (``SelfSystem(parts=...)``); made on its own (``SelfSystem(model_dim, ...)``,
the tests' way) it owns them. ``Brain`` still needs one attribute for the loop, and the
trainer one loss term — which is what keeps the integration reviewable.
"""

from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .affect import (
    affect_anchor_loss, appraisal_forecast_loss, prosody_loss, salience_loss, salience_target,
)
from .agency import agency_loss, realized_control
from .interoception import InteroceptiveState
from .introspection import introspection_loss
from .metacognition import confidence_loss, error_forecast_loss

# The running scales that say what a surprise or a setback is *for this being*. They are
# kept in float32 whatever dtype the rest of the module is cast to; see
# ``regions.neuromodulators.Float32Scales`` for why and ``tests/test_selfhood_precision.py``
# for the proof. Dopamine's (``vta``) and noradrenaline's (``locus_coeruleus``).
RUNNING_SCALES = ("rpe_scale", "surprise_mean", "surprise_var")
#: Where each running scale lives.
SCALE_REGION = {"rpe_scale": "vta", "surprise_mean": "locus_coeruleus", "surprise_var": "locus_coeruleus"}
#: The regions the self-loop runs, in the order they are made (and were, before they were
#: regions: the random draws a new brain makes are the ones it always made).
PARTS = ("insula", "amygdala", "anterior_cingulate", "parietal", "vta", "locus_coeruleus")


def build_parts(model_dim: int, memory_dim: int, action_dim: int = 7, dropout: float = 0.0,
                prosody: bool = True, gain: bool = True, streams: int = 4,
                workspace_streams=None, efference: int = 0) -> Dict[str, nn.Module]:
    """The self-loop's regions, made in the order — and with the random draws — the
    self-system made its parts in: the feeling tokens, the affect core (its temperature head
    included, which the locus coeruleus then takes), metacognition, the sense that something
    is off (its own seeded generator), agency. What is new draws from generators of its own.
    ``efference``: the width of a body's efference copy the parietal cortex reads (0: none)."""
    from ..regions.amygdala import Amygdala
    from ..regions.cingulate import AnteriorCingulate
    from ..regions.insula import Insula
    from ..regions.neuromodulators import LocusCoeruleus, VentralTegmental
    from ..regions.parietal import Parietal

    if workspace_streams is None:
        from ..regions.prefrontal_cortex import PrefrontalCortex

        workspace_streams = PrefrontalCortex.STREAMS + ("scene",)
    insula = Insula(model_dim, dropout=dropout)
    # With a body it sees people, and takes in each one's face, voice and how the junction reads
    # them (``Amygdala.weigh``).
    from .empathy import CUES

    amygdala = Amygdala(memory_dim=memory_dim, model_dim=model_dim, prosody=prosody, gain=gain,
                        others=len(CUES) + 1 if efference else 0)
    cingulate = AnteriorCingulate(memory_dim=memory_dim, model_dim=model_dim, streams=streams)
    parietal = Parietal(memory_dim=memory_dim, model_dim=model_dim, action_dim=action_dim,
                        efference=efference)
    temperature = amygdala.affect.temperature_head
    del amygdala.affect.temperature_head
    return {"insula": insula, "amygdala": amygdala, "anterior_cingulate": cingulate,
            "parietal": parietal, "vta": VentralTegmental(memory_dim),
            "locus_coeruleus": LocusCoeruleus(temperature, workspace_streams)}


def lateral_inputs(moment: Optional[Dict[str, torch.Tensor]]):
    """What the amygdala's lateral nucleus takes in of a moment (``Amygdala.weigh``), from the
    moment's own outputs: ``(body, others)``. ``body``: the felt state as the insula holds it
    (``"felt_state"``: ``Insula.carry``); ``others``: per scene token the cues of a person's face
    and voice and the temporoparietal junction's reading of how they feel (``"other_cues"``,
    ``"other_valence"``), and which tokens are people (``"other_present"``; ``empathy.finish``),
    or None. Each None where the moment has none."""
    moment = moment or {}
    body = moment.get("felt_state")
    cues, reading, present = (moment.get(k) for k in ("other_cues", "other_valence", "other_present"))
    others = None
    if cues is not None and reading is not None and present is not None:
        others = {"cues": torch.cat([cues.float(), reading.detach().float().unsqueeze(-1)], dim=-1),
                  "present": present}
    return body, others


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
    # The amygdala's fast route against how strongly the moment was then felt
    # (``regions/amygdala.py``).
    fast_salience: float = 0.05
    # The default mode's self-model against the felt state the moment then had
    # (``regions/default_mode.py``): the self cortex's own signal, weighted like
    # introspection because it is meant to shape that cortex.
    self_prediction: float = 0.10


class SelfSystem(nn.Module):
    """The being's model of itself: perceived, appraised, and scored — the order its regions run
    the self-loop in. In a ``Brain`` the regions are the brain's (``parts``) and this owns
    none of them; on its own it makes and owns them."""

    def __init__(
        self,
        model_dim: int = 0,
        memory_dim: int = 0,
        action_dim: int = 7,
        dropout: float = 0.0,
        weights: Optional[SelfWeights] = None,
        prosody: bool = True,
        gain: bool = True,
        streams: int = 4,
        parts: Optional[Dict[str, nn.Module]] = None,
    ):
        super().__init__()
        self.weights = weights or SelfWeights()
        if parts is None:
            for name, part in build_parts(model_dim, memory_dim, action_dim, dropout, prosody,
                                          gain, streams).items():
                setattr(self, name, part)              # registered: a self of its own
        else:
            for name in PARTS:
                object.__setattr__(self, name, parts[name])   # the brain's regions, referred to

    # ------------------------------------------------- the parts, by their old names
    # Every caller that reached into the self-system keeps working: each part is where its
    # region is now.
    @property
    def encoder(self) -> nn.Module:
        """The feeling tokens (the insula's)."""
        return self.insula.encoder

    @property
    def affect(self) -> nn.Module:
        """The appraisal into affect (the amygdala's)."""
        return self.amygdala.affect

    @property
    def metacognition(self) -> nn.Module:
        """Confidence in its own answer (the anterior cingulate's)."""
        return self.anterior_cingulate.metacognition

    @property
    def introspection(self) -> nn.Module:
        """The sense that something is off (the anterior cingulate's)."""
        return self.anterior_cingulate.introspection

    @property
    def agency(self) -> nn.Module:
        """What its own choice changes (the parietal cortex's)."""
        return self.parietal.agency

    @property
    def monitor(self):
        """The felt state's running scales (the insula's)."""
        return self.insula.monitor

    @monitor.setter
    def monitor(self, value) -> None:
        """Put back the felt state's running scales (a snapshot restored)."""
        self.insula.monitor = value

    @property
    def _last_appraisal(self) -> Optional[torch.Tensor]:
        return self.amygdala.last_appraisal

    @_last_appraisal.setter
    def _last_appraisal(self, value: Optional[torch.Tensor]) -> None:
        self.amygdala.last_appraisal = value

    @property
    def rpe_scale(self) -> torch.Tensor:
        """Dopamine's running scale (the VTA's)."""
        return self.vta.rpe_scale

    @property
    def surprise_mean(self) -> torch.Tensor:
        """Noradrenaline's running baseline (the locus coeruleus's)."""
        return self.locus_coeruleus.surprise_mean

    @property
    def surprise_var(self) -> torch.Tensor:
        """Noradrenaline's running spread (the locus coeruleus's)."""
        return self.locus_coeruleus.surprise_var

    @property
    def num_tokens(self) -> int:
        """How many tokens the self hands the workspace."""
        return self.insula.num_tokens

    # ------------------------------------------------------------------ forward
    def tokens(self, state: torch.Tensor) -> torch.Tensor:
        """Interoceptive state to workspace tokens, ``[B, num_tokens, model_dim]`` (the
        insula's feeling tokens). ``brain/eval/selfstate.py`` replaces this to ablate them."""
        return self.insula.tokens(state)

    def appraise(
        self,
        memory: torch.Tensor,
        *,
        novelty: torch.Tensor,
        goal_congruence: torch.Tensor,
        certainty: torch.Tensor,
        control: torch.Tensor,
        moment: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """The amygdala's appraisal to affect, keeping the appraisal for the forecast objective:
        arousal around the locus coeruleus's burst at the novelty (its phasic response, which
        ``novelty`` is), and its exploration temperature beside it. ``moment``: the moment's own
        outputs, when the caller has them: the amygdala's lateral nucleus then takes in the
        insula's felt body and the people in view (``lateral_inputs``)."""
        body, others = lateral_inputs(moment)
        out = self.amygdala.appraise(
            memory, novelty=novelty, goal_congruence=goal_congruence,
            certainty=certainty, control=control,
            arousal_drive=self.locus_coeruleus.arouse(novelty),
            body=body, others=others,
        )
        out["temperature"] = self.locus_coeruleus.explore(out["felt"])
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
        moment: Optional[Dict[str, torch.Tensor]] = None,
        matters: Optional[torch.Tensor] = None,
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

        ``moment`` is the moment's own outputs (``Brain.encode``'s), when the caller has them:
        the amygdala's fast route and the default mode's self-model are then scored against
        what this pass measures (``losses``), and dopamine's error against the striatum's
        value is reported (``dopamine``).

        ``matters`` ``[B, k]`` in [0, 1], where a lived moment measures it (training): what in that
        moment mattered to it — how much it hurt, how upset the most upset person in view was, the
        hurt the moment brought (``LifespanTrainer._what_matters``). Part of salience's label
        (``affect.salience_target``), never of the appraisal it reads: the amygdala has to find it
        in the moment, through its lateral nucleus (``moment``'s felt body and people in view).
        """
        batch = memory.shape[0]
        device = memory.device

        if action is None:
            action = torch.zeros(batch, dtype=torch.long, device=device)
        agency = self.parietal.agency(memory, action)

        meta = (
            self.anterior_cingulate.metacognition(memory, logits=logits, evidence=evidence)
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
        if matters is not None and matters.numel() and matters.shape[0] == batch:
            targets["matters"] = matters.detach().float().reshape(batch, -1).clamp(0.0, 1.0).to(device)
        affect = self.appraise(
            memory,
            novelty=targets["arousal"].to(memory.dtype),
            goal_congruence=targets["valence"].to(memory.dtype),
            certainty=certainty.detach().to(memory.dtype),
            control=agency["control"].detach().to(memory.dtype),
            moment=moment,
        )

        drive_values = None
        if drives is not None:
            drive_values = drives.detach().float().reshape(batch, -1)[0].tolist()

        # Whether something is off: read from the core's state after the moment.
        introspection = self.anterior_cingulate.introspection(
            memory if introspect_from is None else introspect_from, workspace)
        disturbance = introspection["disturbance"].detach().float().reshape(-1)

        state = self.insula.monitor.observe(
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
        tensor = self.insula.felt_state(state, disturbance, batch, device, memory.dtype,
                                        surprise=self.insula.monitor.rows("surprise", normalized_surprise))

        previous, self._last_appraisal = self._last_appraisal, affect["appraisal"].detach()
        moment = moment or {}
        value = moment.get("value")
        dopamine = None
        if value is not None:
            # The striatum's critic's error, with its graph: what a step of the critic by day
            # would learn from (``Brain.moment``'s ``dopamine_rpe``).
            dopamine = float(learning_progress) - value.float().reshape(-1)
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
            # What the moment's own regions said before the self-loop measured it.
            "fast_salience": moment.get("fast_salience"),
            "self_prediction": moment.get("self_prediction"),
            "dopamine": dopamine,
        }

    @torch.no_grad()
    def _affect_targets(
        self, surprise: torch.Tensor, progress: float, expected: float
    ) -> Dict[str, torch.Tensor]:
        """What valence and arousal should read, from measured quantities: dopamine's phasic
        response to progress beyond what was expected (the VTA's), and noradrenaline's to
        surprise against this being's own history (the locus coeruleus's).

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
        surprise = surprise.detach().float()
        valence = self.vta.phasic(float(progress) - float(expected), surprise.numel(), surprise.device)
        arousal = self.locus_coeruleus.phasic(surprise)
        return {"valence": valence, "arousal": arousal}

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
        terms: Optional[Dict[str, torch.Tensor]] = None,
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

        ``terms``: when given, each objective's weighted value is added to it under its name
        (``self.confidence`` ...), so a trainer can see, scale or audit each one apart
        (``brain/eval/objectives.py``); the total is the same.
        """
        device = observation["affect"]["valence"].device
        total = torch.zeros((), device=device)
        metrics: Dict[str, float] = {}

        def counted(name: str, weighted: torch.Tensor) -> torch.Tensor:
            if terms is not None:
                key = f"self.{name}"
                terms[key] = terms[key] + weighted if key in terms else weighted
            return weighted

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
            total = total + counted("confidence", self.weights.confidence * value)
            metrics["self_confidence"] = float(value.detach())

            if actual_error is not None:
                value = error_forecast_loss(expected, actual_error)
                total = total + counted("error_forecast", self.weights.error_forecast * value)
                metrics["self_error_forecast"] = float(value.detach())

        if (mel is not None or prosody is not None) and "prosody" in observation["affect"]:
            # ``prosody`` is the measured target itself (``prosody_targets``), as the
            # ear hands it over (``brain/regions/senses.py``); ``mel`` is measured here.
            value = prosody_loss(
                observation["affect"]["prosody"], mel, mel_mask, speech_present,
                target=prosody,
            )
            total = total + counted("prosody", self.weights.prosody * value)
            metrics["self_prosody"] = float(value.detach())

        previous = observation["previous_appraisal"]
        if previous is not None and previous.shape == observation["affect"]["appraisal"].shape:
            # The forecast made last step is scored against this step's appraisal, so
            # the label is simply the future arriving.
            value = appraisal_forecast_loss(
                observation["affect"]["appraisal_forecast"],
                observation["affect"]["appraisal"],
            )
            total = total + counted("appraisal_forecast", self.weights.appraisal_forecast * value)
            metrics["self_appraisal"] = float(value.detach())

        targets = observation.get("affect_targets")
        if targets is not None:
            value = affect_anchor_loss(observation["affect"], targets)
            total = total + counted("affect_anchor", self.weights.affect_anchor * value)
            metrics["self_affect_anchor"] = float(value.detach())
            value = salience_loss(observation["affect"], targets)
            total = total + counted("salience", self.weights.salience * value)
            metrics["self_salience"] = float(value.detach())

        introspection = observation.get("introspection")
        if introspection is not None and perturbed is not None:
            stream = perturbed_stream if perturbed_stream is not None else \
                torch.zeros_like(perturbed, dtype=torch.long)
            value = introspection_loss(introspection, perturbed, stream)
            total = total + counted("introspection", self.weights.introspection * value)
            metrics["self_introspection"] = float(value.detach())
            metrics["self_disturbance"] = float(introspection["disturbance"].detach().float().mean())

        fast = observation.get("fast_salience")
        if fast is not None and targets is not None:
            # The amygdala's fast route against how strongly the moment was then felt.
            value = F.mse_loss(fast.float().reshape(-1),
                               salience_target(targets).detach().reshape(-1).to(fast.device))
            total = total + counted("fast_salience", self.weights.fast_salience * value)
            metrics["self_fast_salience"] = float(value.detach())

        predicted = observation.get("self_prediction")
        if predicted is not None:
            # The default mode's self-model against the felt state the moment then had.
            from ..regions.default_mode import self_prediction_loss

            value = self_prediction_loss(predicted, observation["tensor"])
            total = total + counted("prediction", self.weights.self_prediction * value)
            metrics["self_prediction"] = float(value.detach())

        if actual_next_memory is not None:
            value = agency_loss(observation["agency"], actual_next_memory)
            total = total + counted("agency", self.weights.agency * value)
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

    @contextlib.contextmanager
    def kept(self):
        """Within: moments lived without moving what the self-loop carries between them (the
        felt state's running scales, the last appraisal) — a stretch of life that training then
        lives again, or an evaluation of the living brain. Restored on the way out."""
        monitor, appraisal = copy.deepcopy(self.monitor), self._last_appraisal
        try:
            yield self
        finally:
            self.monitor, self._last_appraisal = monitor, appraisal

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
