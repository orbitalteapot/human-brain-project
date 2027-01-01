"""The whole brain.

Wires the anatomical regions into one object-centric, predictive learner with recurrent
memory, episodic recall, and language in both directions. ``encode`` is the flow of
information through the brain for a single perceptual moment.

**There is no motor output of any kind.** No motor cortex, no vocal cortex, no larynx:
the being sees and hears, and everything it emits it emits as text. That is a deliberate
boundary, not an omission waiting to be filled — the only channels out are the words
Broca's area writes and the questions the inquiry cortex asks. *Unless it is given a
body:* a brain made with the ``scene`` modality lives in a world (``world/api.py``) and
has a motor cortex that acts there (``brain/embodiment/``); every other brain is made
exactly as described here.

Two structural properties matter more than any individual module.

Nothing is pooled before it reaches the workspace. Objects arrive as slots, speech as
frames, language as tokens, and recalled episodes as retrieved vectors — so binding a
word to a thing is something attention can express rather than something that has
already been averaged away.

Gated modules are skipped, not zero-weighted. When the curriculum has not opened
hearing or reading yet, those stacks do not run at all.

**Grown or borrowed senses** (``cfg.senses``). Grown senses learn from pixels and
waveforms like everything else. Borrowed ones (``regions/borrowed.py``) are trainable
cortex above frozen DINOv2 / Whisper features that the feature hosts compute: ``encode``
takes those ``features``, and the top-down context the grown senses perceive in becomes
a gain at the thalamic relay. The frozen encoders are never part of this module — not
its parameters, not its state — and the coordinator never runs them unless its owner
attaches a local ``feature_source`` (``brain/regions/sources.py``).
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import torch
import torch.nn as nn

from .config import Config, born_width
from .data.tokenizer import ByteTokenizer
from . import modalities
from .eval.perturbation import streams_of
from .selfhood.system import PARTS, SelfSystem, SelfWeights, build_parts
from .regions import senses as sense_tokens
from .regions.borrowed import BorrowedAuditoryCortex, BorrowedVisualCortex, blank_tokens
from .regions.connectome import Wiring, for_brain as connectome_for   # connectome
from .embodiment import wiring as embodied                            # embodiment
from .selfhood import empathy as social                               # friendship
from .regions import (
    AssociationCortex,
    AuditoryCortex,
    BasalGanglia,
    Brainstem,
    Cerebellum,
    Hippocampus,
    Hypothalamus,
    InquiryCortex,
    LanguageCortex,
    LanguageProductionCortex,
    PrefrontalCortex,
    Thalamus,
    VisualCortex,
)

#: Keys of ``output["sources"]`` that carry the anatomy's state to the next moment (beside the
#: connectome's sources, which never use the prefix): the choice, the control, the self.
CARRY = "anatomy."


def _carried(previous: Optional[Dict[str, torch.Tensor]], batch: int) -> Dict[str, torch.Tensor]:
    """What the last moment carried for the anatomy (``CARRY``), by name, for this batch."""
    out: Dict[str, torch.Tensor] = {}
    for key, value in (previous or {}).items():
        if key.startswith(CARRY) and torch.is_tensor(value) and value.shape[0] == batch:
            out[key[len(CARRY):]] = value
    return out


# Regions the EMA target encoder mirrors: everything on the path to a workspace state.
TARGET_MODULES = (
    "visual_cortex",
    "auditory_cortex",
    "language_cortex",
    "thalamus",
    "brainstem",
    "prefrontal_cortex",
    "scene_cortex",            # embodiment: absent (None) in a brain without a body
)


class Brain(nn.Module):
    """Object-centric predictive learner with memory and language. Senses only, no motor."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # Sensory cortices: grown from the life, or trainable cortex above frozen
        # pretrained encoders that run on the feature hosts.
        # Only the senses it is made with exist (``brain/modalities.py``): an absent
        # one is None — no region, no parameter — and everything downstream runs on the
        # streams there are.
        self.borrowed = getattr(cfg, "senses", "grown") == "pretrained"
        sees, hears = modalities.sees(cfg), modalities.hears(cfg)
        if self.borrowed:
            self.visual_cortex = BorrowedVisualCortex(cfg) if sees else None
            self.auditory_cortex = BorrowedAuditoryCortex(cfg) if hears else None
        else:
            self.visual_cortex = VisualCortex(cfg) if sees else None
            self.auditory_cortex = AuditoryCortex(cfg) if hears else None
        # Where raw frames and sound become frozen features when a caller hands this
        # brain raw input (a conversation, the autonomy loop): a feature host, or this
        # machine only when its owner said so. Not a module: nothing of it is saved.
        self.feature_source = None
        # >>> senses: a new vision encoder's features carried to the space its visual pathway was
        # trained in (``brain/growth/senses.py``: ``FeatureBridge``, frozen), made only when the
        # config names one (``vision_bridge``: "NEW>OLD" widths), so a brain without is as it was.
        self.vision_bridge = None
        if getattr(cfg, "vision_bridge", ""):
            from .growth.senses import FeatureBridge

            new, _, old = str(cfg.vision_bridge).partition(">")
            self.vision_bridge = FeatureBridge(int(new), int(old))
        # <<< senses
        self.language_cortex = LanguageCortex(cfg)

        # The only expressive cortex there is: text. Nothing here drives a muscle.
        # >>> donor: speech is the donor's decoder when language is inherited
        # (cfg.language_init, brain/regions/donor.py); otherwise it is grown.
        from .regions import donor

        self.language_production = donor.speech(cfg) or LanguageProductionCortex(cfg)
        # <<< donor
        if getattr(cfg, "tokenizer", "byte") != "byte":
            # One lexicon for reading and writing. With a teacher's vocabulary each
            # matrix is vocab x model_dim — 0.43B parameters at full size for a 152k
            # vocabulary — and separate copies for comprehension and production would
            # spend that twice on rows that rare tokens barely train. The language
            # cortex reads through Broca's embedding, which Broca's output head is
            # already tied to. Byte checkpoints keep their separate 257-row tables.
            self.language_cortex.embedding = self.language_production.embedding

        # Relays and homeostatic core.
        self.thalamus = Thalamus(cfg)
        self.brainstem = Brainstem(cfg)

        # Integration and memory.
        self.prefrontal_cortex = PrefrontalCortex(cfg)
        self.hippocampus = Hippocampus(cfg)

        # Subcortical decision, affect and drive systems.
        self.basal_ganglia = BasalGanglia(cfg)
        self.hypothalamus = Hypothalamus(cfg)

        # The self's regions (docs/brain-anatomy.md): the insula (the felt state), the
        # amygdala (appraisal, salience), the anterior cingulate (metacognition, the sense
        # that something is off, control), the parietal cortex (agency, the body schema), and
        # the dopamine and noradrenaline nuclei the affect is anchored to. Made in the order
        # and with the random draws the self-system made its parts in. The introspective head
        # names which of the workspace's input streams was disturbed — the streams this brain
        # has (``streams_of``), in the order the perturbations are defined.
        from .embodiment.senses import EFFERENCE

        parts = build_parts(cfg.model_dim, cfg.memory_dim, cfg.action_dim, cfg.dropout,
                            prosody=hears, gain=sees or hears, streams=len(streams_of(cfg)),
                            efference=len(EFFERENCE) if modalities.embodied(cfg) else 0)
        for name in PARTS:
            setattr(self, name, parts[name])
        # The self-loop: the order those regions run in, not a region (it owns none of them).
        object.__setattr__(self, "self_system", SelfSystem(
            weights=SelfWeights(introspection=getattr(cfg, "introspection_weight", 0.10),
                                prosody=getattr(cfg, "prosody_weight", 0.05)),
            parts=parts))

        # Forward models, binding, and asking.
        self.cerebellum = Cerebellum(cfg)
        # Binding words to objects needs objects: none without sight.
        self.association = AssociationCortex(cfg) if sees else None
        self.inquiry = InquiryCortex(cfg)

        # >>> embodiment: a body in a world — scene cortex, motor cortex, and the
        # cerebellum's efference model — only for a brain made with ``scene``; None
        # otherwise, and nothing else is made differently (brain/embodiment/wiring.py).
        embodied.build(self, cfg)
        # <<< embodiment

        # >>> connectome: the connections it forms between its regions
        # (brain/regions/connectome.py). Built last and drawing nothing from the random
        # stream, so every region above is initialised as it was. None with
        # cfg.connectome off. ``_connectome_probe`` is set by a trainer for one step.
        self.connectome = connectome_for(cfg)
        self._connectome_probe = None
        # <<< connectome
        # >>> friendship: who is here as it feels about them, and how they feel
        # (brain/selfhood/empathy.py) — a brain with a body only; made on its own random
        # stream, so every region above is initialised as it was. None otherwise.
        social.build(self, cfg)
        # <<< friendship
        # >>> anatomy: the self's cortex and the regions around it that are new, each on a
        # generator of its own, so every region above is initialised as it was
        # (docs/brain-anatomy.md): the temporoparietal junction (self and other; with a body,
        # reading how someone feels), the basal forebrain (acetylcholine at the relay), the
        # self cortex (the donor's layers) and the default mode's self-model.
        from .regions.default_mode import DefaultMode
        from .regions.neuromodulators import BasalForebrain
        from .regions.self_cortex import SelfCortex
        from .regions.temporoparietal import TemporoparietalJunction
        from .selfhood.interoception import CHANNELS

        self.temporoparietal = TemporoparietalJunction(cfg.model_dim, embodied=modalities.embodied(cfg),
                                                       born=born_width(cfg))
        self.basal_forebrain = BasalForebrain(Thalamus.RELAYED,
                                              sensing=modalities.sees(cfg) or modalities.hears(cfg),
                                              seeing=modalities.sees(cfg))
        self.self_cortex = SelfCortex(cfg, queries=self.insula.num_tokens)
        self.default_mode = DefaultMode(cfg.model_dim, cfg.memory_dim, len(CHANNELS),
                                        embodied=modalities.embodied(cfg))
        # <<< anatomy
        # >>> width: a brain grown wider than it was born computes what it did (brain/nn.py)
        from .nn import born_norms

        born_norms(self, cfg)
        # <<< width
        # >>> growth: the regions' own layers at the shape they grew to (brain/growth/regions.py),
        # made without drawing from the random stream, so a grown brain's weights load into it
        from .growth.regions import regrow

        regrow(self, cfg)
        # <<< growth

    # ------------------------------------------------------------------ memory
    def initial_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """The hippocampus's empty working memory for ``batch_size`` lives: the state a first moment
        starts from."""
        return self.hippocampus.initial_memory(batch_size, device)

    # ------------------------------------------------------------------ a moment
    def _perceived(self, senses: Dict[str, object], target_regions: Optional[nn.Module],
                   found: Dict[str, object]) -> Optional[torch.Tensor]:
        """This moment as the world model is trained to predict it (``LifespanTrainer``'s
        target: ``continuity.perceived_target``): the senses and the scene through
        ``target_regions`` (the EMA copy; None: this brain's own modules), the workspace over
        perception alone; the world as the brain had it (``embodied.believed``: where it is and
        which way it faces by its compass, from ``found``, this moment's outputs). None where it
        cannot be had (borrowed senses, or a moment without the brainstem's inputs)."""
        from .interface.continuity import perceived_target

        needed = ("text", "sensors", "telemetry", "drives", "age_fraction", "language_gate")
        if any(senses.get(name) is None for name in needed):
            return None
        return perceived_target(
            self, self.cfg, video=senses.get("video"), audio=senses.get("audio"), text=senses["text"],
            sensors=senses["sensors"], telemetry=senses["telemetry"], drives=senses["drives"],
            age_fraction=senses["age_fraction"], language_gate=senses["language_gate"],
            regions=target_regions, world=embodied.believed(self, senses.get("world"), found))

    def moment(
        self,
        *,
        text_target: Optional[torch.Tensor] = None,
        narrative_state: Optional[torch.Tensor] = None,
        speak: bool = True,
        previous_prediction: Optional[torch.Tensor] = None,
        target_regions: Optional[nn.Module] = None,
        appraise: Optional[Callable[[Dict[str, torch.Tensor]], Dict[str, object]]] = None,
        own_answer: bool = True,
        observe: bool = True,
        associate: bool = True,
        inquire: bool = True,
        **senses,
    ) -> Dict[str, torch.Tensor]:
        """One moment of the brain, **every region in its anatomical order** — the one
        function every lived moment goes through: a conversation (``InteractionSession``), the
        practice and infancy lives in a world (``brain/embodiment/life.py``), the brain map's
        trace and the evaluators. What is measured is what lives.

        The order (docs/brain-anatomy.md):

        1. ``encode``: the neuromodulators read the felt state; the senses, reading and a
           body's scene; the thalamus relays them under the basal ganglia's last choice and
           acetylcholine; the brainstem; the hippocampus recalls; the insula's feeling tokens
           (with what the self cortex made of itself a moment ago); the workspace, under
           noradrenaline and the anterior cingulate's control; the hippocampus's trace; the
           self's regions and the self cortex (``_selfhood``); the basal ganglia choose from
           memory, the cingulate, the default mode and dopamine; the hypothalamus regulates.
        2. the cerebellum predicts the next moment, and how wrong its last prediction was
           (``prediction_error``, with its graph: what a step by day would learn from),
           graded against this moment as the world model is trained to predict it
           (``perceived``: ``continuity.perceived_target``, perception alone through
           ``target_regions``, the EMA copy, the scene included in a body; the brain's own
           modules without one; the online workspace only where that cannot be had: borrowed
           senses);
        3. the association cortex binds words to objects (``associate``);
        4. Broca's area writes (``speak`` with a ``text_target``) or judges its own attempt at
           the words it perceived (``own_answer``): what metacognition reads;
        5. the self-loop (``observe``): the parietal cortex's agency, the cingulate's
           metacognition and sense that something is off, the nuclei's errors, the amygdala's
           appraisal, the locus coeruleus's exploration, the insula's felt state for the next
           moment. ``appraise(outputs)`` lets the caller give what the loop reads that only it
           measures (learning progress, familiarity, its drives, a body's channels, the
           surprise it felt): a dict of ``SelfSystem.observe``'s arguments;
        6. the inquiry cortex asks about what it cannot resolve (``inquire``).

        A flag turned off skips that step for a caller that pays for it elsewhere (a trainer
        scoring the output cortex itself); the default is the whole brain. ``narrative`` may be
        given as ``narrative_state`` (the name ``think`` took).
        """
        # The self-system runs on every moment. Without an interoceptive state the
        # workspace has nothing of its own to attend to and the channel is dormant —
        # which is exactly the dead pathway this whole change exists to close. A
        # neutral state is supplied when the caller has none, so the pathway is always
        # live even on the first moment of a life.
        if senses.get("interoception") is None:
            from .selfhood import InteroceptiveState

            reference = senses.get("video")
            reference = senses["telemetry"] if reference is None else reference
            senses["interoception"] = InteroceptiveState().to_tensor(
                reference.shape[0], reference.device, reference.dtype
            )
        if narrative_state is not None:
            senses["narrative"] = narrative_state

        outputs = self.encode(**senses)
        memory, latent = outputs["memory"], outputs["memory_latent"]
        workspace_tokens = outputs["workspace_tokens"]

        # Cerebellum: what is about to happen, and how wrong the last guess was. The
        # last guess is the caller's to carry (``previous_prediction``, this call's
        # ``predicted_next`` passed back next time); scoring this moment's prediction
        # of the next against this moment would grade the future against the present.
        # This moment as the world model is trained to predict it is also what the trace of the
        # place takes in (``Cerebellum.place``, carried in ``sources`` as the anatomy's state):
        # the next moment is predicted from where it is lived (docs/training.md, round six).
        actual = self._perceived(senses, target_regions, outputs)
        if actual is None or actual.shape != outputs["workspace"].shape:
            actual = outputs["workspace"]
        carried = _carried(senses.get("previous"), int(memory.shape[0]))
        place, seen = self.cerebellum.place(carried.get("place"), carried.get("place_seen"), actual)
        outputs["place"] = place
        outputs["predicted_next"] = self.cerebellum.predict_next_passive(
            outputs.get("cerebellum_input", memory), place)                 # connectome
        outputs["sources"] = {**(outputs.get("sources") or {}),
                              f"{CARRY}place": place, f"{CARRY}place_seen": seen}
        if previous_prediction is not None and previous_prediction.shape == outputs["workspace"].shape:
            outputs["perceived"] = actual
            outputs["prediction_error"] = self.cerebellum.surprise(previous_prediction, actual)
            outputs["surprise"] = outputs["prediction_error"].detach()
        else:
            outputs["surprise"] = outputs["workspace"].new_zeros(outputs["workspace"].shape[0]).float()

        # Association: which words are attached to which objects right now.
        if associate and self.association is not None and "object_slots" in outputs:
            grounding = self.association.ground_words_to_objects(
                outputs["object_slots"], outputs["text_tokens"], outputs["text_padding"]
            )
            outputs["word_object_alignment"] = grounding["alignment"]
            outputs["binding_strength"] = grounding["binding_strength"]

        # Basal ganglia: what to do about any of it (the policy over what encode chose from).
        heard = outputs.get("heard_words")
        chooser = outputs.get("choice_input", memory)                                    # connectome
        outputs["policy"] = (self.basal_ganglia.policy(chooser) if heard is None
                             else self.basal_ganglia.policy(chooser, heard=heard))

        # Broca: what it would write, conditioned on the whole workspace rather than a
        # single summary vector. This is the whole of its output side. It runs before the
        # self-loop, because metacognition judges this moment's answer: it once ran after,
        # so the self-loop read logits that did not exist yet and confidence stayed at its
        # 0.5 default on every ``think``.
        production_state = outputs.get("production_state", latent)              # connectome
        if speak and text_target is not None:
            outputs["language_logits"] = self.language_production(
                production_state, text_target, context=workspace_tokens
            )
        evidence = (self._own_answer(outputs, production_state, workspace_tokens, senses)
                    if own_answer or "language_logits" in outputs else None)
        if evidence is not None:
            outputs["answer_evidence"] = evidence

        # The self-loop: appraise the moment, feel something about it, judge how sure it
        # is, and measure how much of what just happened it brought about. The reading
        # produced here is what the *next* moment perceives.
        if observe:
            reading = dict(
                surprise=outputs["surprise"].detach().reshape(-1),
                action=outputs["policy"]["choice"].detach(),
                evidence=evidence,
                age_fraction=float(senses["age_fraction"].reshape(-1)[0]),
                workspace=outputs["workspace"],
            )
            if appraise is not None:
                reading.update(appraise(outputs) or {})
            observation = self.self_system.observe(memory, moment=outputs, **reading)
            outputs["observation"] = observation
            outputs["self_state"] = observation["state"]
            outputs["interoception_next"] = observation["tensor"]
            outputs["valence"] = observation["affect"]["valence"]
            outputs["arousal"] = observation["affect"]["arousal"]
            outputs["salience"] = observation["salience"]
            outputs["control"] = observation["agency"]["control"]
            outputs["temperature"] = observation["temperature"]
            if observation.get("gain") is not None:
                outputs["affect_gain"] = observation["gain"]
            if observation.get("dopamine") is not None:
                # The striatal critic's error, with its graph: a step by day learns from it.
                outputs["dopamine_rpe"] = observation["dopamine"]
            if observation["metacognition"] is not None:
                outputs["confidence"] = observation["metacognition"]["confidence"]

        # Inquiry: what it cannot resolve, and how much that is worth asking about.
        if inquire:
            if "object_slots" in outputs:
                entity, slot_index = self.inquiry.most_uncertain_slot(outputs["object_slots"])
                kind = "object"
            else:   # made without sight: what it heard or read is what it can ask about
                entity, slot_index, kind = outputs.get("audio", outputs["text"]), None, "word"
            question = self.inquiry(latent, entity, kind=kind)
            outputs["question_prompt"] = question["prompt"]
            outputs["question_worth"] = question["worth"]
            outputs["uncertain_slot"] = slot_index

        # >>> fast connections (brain/plasticity.py): the moment's end, once the self-loop has said how
        # much it mattered (the neuromodulators' importance): what the day's traces write from it
        fast = senses.get("fast")
        if fast is not None and hasattr(fast, "conclude"):
            fast.conclude(outputs, self)
        # <<< fast connections
        return outputs

    def think(self, **kwargs) -> Dict[str, torch.Tensor]:
        """One moment with every region active at once: ``moment`` (the name it had)."""
        return self.moment(**kwargs)

    def _own_answer(self, outputs: Dict[str, torch.Tensor], state: torch.Tensor,
                    context: torch.Tensor, senses: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
        """What metacognition reads about this moment's answer, ``[B, 4]``, or None.

        The answer is what Broca wrote this moment when it spoke (``language_logits``).
        When it did not, it is its own attempt at the words it perceived — what training
        reads every window its language gate is open (``describe_terms``) and what a
        conversation reads every moment (``InteractionSession.perceive``), so ``think``
        judges the same thing they do. A moment with no words perceived or written has
        no answer to judge: None, and confidence is the neutral 0.5, as in training's
        windows before language. The evidence is an observation and carries no gradient
        (``describe_terms``): the confidence loss must not reshape what it speaks.
        """
        from .selfhood.metacognition import prediction_evidence

        if "language_logits" in outputs:
            with torch.no_grad():
                return prediction_evidence(outputs["language_logits"].detach())
        text, gate = senses.get("text"), senses.get("language_gate")
        if text is None or gate is None or not gate.numel() or float(gate.reshape(-1)[0]) <= 0.0:
            return None
        with torch.no_grad():
            own = self.language_production.describe_terms(
                state.detach(), text, torch.ones(text.shape[0], dtype=torch.bool, device=text.device),
                context=context.detach(), with_loss=False)
        outputs["understanding"] = own["correct"]
        return own["evidence"]

    def active_regions(self, outputs: Dict[str, torch.Tensor]) -> Dict[str, bool]:
        """Which regions contributed to this pass — what the dashboard reports."""
        return {
            "visual_cortex": "object_slots" in outputs,
            "auditory_cortex": "audio_frames" in outputs,
            "language_cortex": "text_tokens" in outputs,
            "thalamus": "workspace" in outputs,
            "brainstem": "workspace" in outputs,
            "prefrontal_cortex": "workspace_tokens" in outputs,
            "hippocampus": "memory" in outputs,
            "cerebellum": "predicted_next" in outputs,
            "association": "word_object_alignment" in outputs,
            "basal_ganglia": "policy" in outputs,
            "insula": "felt" in outputs,
            "amygdala": "fast_salience" in outputs or "valence" in outputs,
            "anterior_cingulate": "control_state" in outputs,
            "parietal": "self_cortex" in outputs,
            "temporoparietal": "self_cortex" in outputs,
            "self_cortex": "self_cortex" in outputs,
            "default_mode": "self_prediction" in outputs,
            "vta": "dopamine" in outputs,
            "locus_coeruleus": "noradrenaline" in outputs,
            "basal_forebrain": "acetylcholine" in outputs,
            "hypothalamus": "drive_delta" in outputs,
            "inquiry": "question_prompt" in outputs,
            "language_production": "language_logits" in outputs,
            # >>> embodiment
            **({"scene_cortex": "scene" in outputs,
                "motor_cortex": "scene_things" in outputs}
               if getattr(self, "motor_cortex", None) is not None else {}),
            # <<< embodiment
        }

    # ---------------------------------------------------------------- language
    def language_logits(
        self,
        state: torch.Tensor,
        tokens: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Teacher-forced next-token logits for grounded text production."""
        return self.language_production(state, tokens, context=context)

    @torch.no_grad()
    def speak(
        self,
        state: torch.Tensor,
        max_len: int = 64,
        greedy: bool = True,
        temperature: float = 1.0,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Write text from a cognitive state, optionally attending the workspace.

        Named for the act, not the medium: what comes out is bytes, never audio.
        """
        return self.language_production.generate(
            state, max_len=max_len, greedy=greedy, temperature=temperature, context=context
        )

    @torch.no_grad()
    def hear(self, waveform: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Byte log-probabilities per frame — the brain's own ear, for CTC decoding.

        A borrowed ear hears through its frozen encoder's host; with none available it
        hears nothing (one blank frame), rather than this machine running the encoder.
        """
        if self.auditory_cortex is None:
            raise RuntimeError("this brain was made without hearing: it has no ear")
        if self.borrowed:
            features = self._fetch("hearing", waveform, long=True)
            if features is None:
                blank = torch.full((waveform.shape[0], 1, ByteTokenizer.VOCAB_SIZE), -1e4,
                                   device=waveform.device)
                blank[..., ByteTokenizer.PAD] = 0.0
                return blank
            encoded = self.auditory_cortex(waveform, lengths=lengths, mask_input=False,
                                           features=features)
            return self.auditory_cortex.log_probs(encoded["frames"])
        encoded = self.auditory_cortex(waveform, lengths=lengths, mask_input=False)
        return self.auditory_cortex.log_probs(encoded["frames"])

    # ------------------------------------------------------------ borrowed senses
    def _fetch(self, modality: str, raw: Optional[torch.Tensor], long: bool = False):
        """Frozen features for raw input, from the attached ``feature_source``; None
        when the sense is unavailable (no source, or no host serving it now)."""
        if raw is None or self.feature_source is None:
            return None
        return self.feature_source.encode(modality, raw, long=long)

    def _speaker(self, features: Dict[str, object], audio: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Who is speaking in this moment's window (round eight): the frozen speaker model's
        embedding ``[B, W]``, given with the moment (``features["speaker"]["embedding"]``) or asked
        of the attached feature source for the raw window when it serves the speaker model
        (``frozen.voice_specs``); None where neither has it (the hearing pathway then hears as
        before) or the brain hears through no ``voice`` pathway."""
        if getattr(self.auditory_cortex, "voice", None) is None:
            return None
        given = (features or {}).get("speaker")
        if isinstance(given, dict):
            given = given.get("embedding")
        if given is None and audio is not None and self.feature_source is not None:
            from .regions.frozen import SPEAKER

            available = getattr(self.feature_source, "available", None)
            if available is None or available(SPEAKER):
                fetched = self._fetch(SPEAKER, audio)
                given = None if fetched is None else fetched.get("embedding")
        return given

    def _borrowed_senses(self, video, audio, features, audio_lengths, mask_audio,
                         decode_visual, batch, device, dtype):
        """Both borrowed senses for one moment: ``(visual, seen, acoustic, heard,
        unavailable)``. Features come from the caller (the trainer reads them from the
        feature hosts) or from the attached source; a sense with neither is
        unavailable — blank tokens out of training, an error in it."""
        features = dict(features or {})
        unavailable = []
        visual = seen = acoustic = heard = None
        sees, hears = self.visual_cortex is not None, self.auditory_cortex is not None
        vision = features.get("vision")
        if vision is None and sees:
            vision = self._fetch("vision", video)
        if vision is not None and self.vision_bridge is not None:          # senses
            vision = self.vision_bridge.bridge(vision)
        if vision is not None and sees:
            visual = self.visual_cortex(features=vision, decode=decode_visual)
            seen = sense_tokens.vision_tokens(visual, born_width(self.cfg))
        hearing = features.get("hearing")
        if hearing is None and hears:
            hearing = self._fetch("hearing", audio)
        if hearing is not None and hears:
            acoustic = self.auditory_cortex(audio, lengths=audio_lengths,
                                            mask_input=mask_audio, features=hearing,
                                            speaker=self._speaker(features, audio))
            heard = sense_tokens.hearing_tokens(acoustic)
        # A sense it was made without is absent, not unavailable: no tokens at all.
        for name, value, has in (("vision", seen, sees), ("hearing", heard, hears)):
            if value is None and has:
                if self.training:
                    raise RuntimeError(
                        f"no {name} features for a training step: borrowed senses are "
                        f"never trained blind (the trainer waits for a feature host)")
                unavailable.append(name)
        if seen is None and sees:
            seen = blank_tokens(self.cfg, batch, device, dtype, "vision")
        if heard is None and hears:
            heard = blank_tokens(self.cfg, batch, device, dtype, "hearing")
        return visual, seen, acoustic, heard, unavailable

    def ask(
        self, state: torch.Tensor, entity: torch.Tensor, kind: str = "object", max_len: int = 40
    ) -> torch.Tensor:
        """Generate a question about something unresolved."""
        prompt = self.inquiry(state, entity, kind=kind)["prompt"]
        return self.speak(prompt, max_len=max_len, greedy=False)

    # ------------------------------------------------------------------ encode
    def encode(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        text: torch.Tensor,
        sensors: torch.Tensor,
        telemetry: torch.Tensor,
        drives: torch.Tensor,
        age_fraction: torch.Tensor,
        language_gate: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        episodic_store: Optional[torch.Tensor] = None,
        audio_lengths: Optional[torch.Tensor] = None,
        narrative: Optional[torch.Tensor] = None,
        interoception: Optional[torch.Tensor] = None,
        affect_gain: Optional[torch.Tensor] = None,
        decode_visual: bool = True,
        mask_audio: bool = True,
        seen: Optional[Dict[str, torch.Tensor]] = None,
        heard: Optional[Dict[str, torch.Tensor]] = None,
        features: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
        previous: Optional[Dict[str, torch.Tensor]] = None,
        world: Optional[Dict[str, torch.Tensor]] = None,                # embodiment
        remembered: Optional[torch.Tensor] = None,                      # life memory
        fast: Optional[object] = None,                                  # fast connections
    ) -> Dict[str, torch.Tensor]:
        """One perceptual moment. ``language_gate`` scalar in [0,1] gates comprehension.

        ``features`` (borrowed senses): the frozen encoders' output for this moment,
        ``{"vision": {"patches", "cls"}, "hearing": {"frames"}}``, from the feature
        hosts. ``video`` / ``audio`` are then only measured (the mel for prosody).

        ``interoception`` is the being's own measured state, ``[B, len(CHANNELS)]``.
        Passing it puts "how am I" into the workspace beside "what do I see", which is
        the mechanism self-directed attention needs to exist at all. Omitting it falls
        back to the previous behaviour, so an older checkpoint still runs.

        ``seen`` / ``heard`` are a sense's token sets (``brain/regions/senses.py``)
        computed elsewhere — by that sense trained on another machine
        (``brain/regionparallel``). Given, the sense does not run here and ``video`` /
        ``audio`` may be None; everything after the senses is the same computation.

        ``previous`` is the last moment's ``output["sources"]`` (connectome): what the
        pathways it formed carry into this moment. None on a first moment, and with no
        pathways formed nothing is added — the moment is computed exactly as without.

        ``world`` (a brain with a body): this moment of its life in a world, as
        ``brain/embodiment/senses.py`` stacks it — the scene's tokens join the
        workspace, and its body is felt. None, or a brain without a body: nothing
        changes.

        ``fast`` (a living session's, ``brain/plasticity.py``): the day's fast connections,
        added to the inputs of the regions they reach and learning from this moment. None
        (every trainer and evaluator): nothing changes.
        """
        # >>> connectome (and the day's fast connections, brain/plasticity.py: given by the living
        # session only; None everywhere else, and the moment is computed as it was)
        wiring = Wiring.begin(self, previous, fast)
        # <<< connectome
        reference = video if video is not None else telemetry
        batch = reference.shape[0]
        device, dtype = reference.device, reference.dtype
        if self.borrowed:
            dtype = telemetry.dtype

        # Top-down context: computed for a sense that runs here. A sense that runs
        # elsewhere was given the same context, detached, by its caller. Borrowed
        # senses always need it: the thalamus attends with it.
        context = None
        if seen is None or heard is None or self.borrowed:
            context = self.top_down_context(memory, narrative, affect_gain)
            if wiring is not None:
                context = wiring.into("senses", context)             # connectome

        visual = acoustic = None
        unavailable: list = []
        if self.borrowed:
            if seen is None or heard is None:
                visual, own_seen, acoustic, own_heard, unavailable = self._borrowed_senses(
                    video, audio, features, audio_lengths, mask_audio, decode_visual,
                    batch, device, dtype)
                seen = own_seen if seen is None else seen
                heard = own_heard if heard is None else heard
            heard = embodied.discharge(self, heard, world)               # embodiment: its own voice
            # Attention at the relay, before the workspace: the frozen encoders cannot
            # be modulated, so the context sets a gain on each sense's tokens here.
            attended_seen, attended_heard = self.thalamus.attend(seen, heard, context)
        else:
            if seen is None and self.visual_cortex is not None:
                visual = self.visual_cortex(video, decode=decode_visual, modulation=context)
                seen = sense_tokens.vision_tokens(visual, born_width(self.cfg))
            if heard is None and self.auditory_cortex is not None:
                acoustic = self.auditory_cortex(
                    audio, lengths=audio_lengths, mask_input=mask_audio, modulation=context
                )
                heard = sense_tokens.hearing_tokens(acoustic)
            heard = embodied.discharge(self, heard, world)               # embodiment: its own voice
            attended_seen, attended_heard = seen, heard

        # A fully closed gate means the language cortex does not run. Zero-weighting it
        # instead would burn a forward and backward pass to produce no gradient, while
        # weight decay eroded the module in the meantime.
        gate_value = float(language_gate.reshape(-1)[0]) if language_gate.numel() else 0.0
        if gate_value > 0.0:
            language = self.language_cortex(text)
            text_tokens = language["tokens"] * language_gate.reshape(-1, 1, 1)
            text_latent = language["latent"] * language_gate
            text_padding = language["padding_mask"]
        else:
            width = self.cfg.model_dim
            text_tokens = torch.zeros(batch, text.shape[1], width, device=device, dtype=dtype)
            text_latent = torch.zeros(batch, width, device=device, dtype=dtype)
            text_padding = torch.zeros(batch, text.shape[1], dtype=torch.bool, device=device)
            language = {"tokens": text_tokens, "latent": text_latent}

        # >>> embodiment: the body felt (brain/embodiment/wiring.py); the scene, once its inner
        # compass has said where it is (below)
        interoception, drives = embodied.feel(self, world, interoception, drives)
        # <<< embodiment

        # >>> anatomy: what the last moment left (its choice, its control, what the self
        # cortex made of itself) and the neuromodulators' levels, read from the felt state
        # the insula carried (docs/brain-anatomy.md).
        carried = _carried(previous, batch)
        # The felt state, as the insula holds it: everything after reads it from there, so it
        # reaches choosing and speaking through the insula, not around it. The thalamus relays
        # the body's state itself (below), to the insula.
        body_state = interoception
        if interoception is not None:
            interoception = self.insula.carry(interoception)
        # Instincts: the brainstem's innate circuits, the hypothalamus's needs (of the felt state, as
        # the insula holds it) driving their seeking.
        innate = embodied.instincts(self, world, age_fraction, None if interoception is None else
                                    self.hypothalamus.needs_of(interoception, batch, device, dtype))
        # The inner compass (regions/compass.py: the entorhinal cortex's head direction and grid, the
        # hippocampus's places): turned and stepped by what its body did, pinned by what it sees, the
        # hypothalamus's needs pressing on its way back; its token joins the scene's span.
        compass = embodied.compass(self, world, None if interoception is None else
                                   self.hypothalamus.needs_of(interoception, batch, device, dtype),
                                   carried.get("compass"))
        # >>> embodiment: the world as it has it (where it is and which way it faces: its compass's
        # belief, never its world's), and the scene from that
        world = embodied.believed(self, world, compass)
        scene = embodied.sense(self, world)
        scene = social.sense(self, scene, world)          # friendship: each person's bond
        # <<< embodiment
        scene = embodied.join_compass(self, scene, compass)
        dopamine = self.vta.level(interoception)
        noradrenaline = self.locus_coeruleus.level(interoception)
        if innate is not None:                                            # instincts: a startle's burst
            noradrenaline = self.locus_coeruleus.startled(noradrenaline, innate["startle"])
        acetylcholine = self.basal_forebrain.level(interoception, self.basal_forebrain.uncertainty(seen))
        # <<< anatomy

        # The thalamus relays the interoceptive state, not a zero vector. When no
        # state is supplied the caller's `sensors` is used, which preserves the old
        # contract for checkpoints and callers that predate the self-system.
        sensor_latent = self.thalamus(
            body_state.to(dtype) if body_state is not None else sensors
        )
        if wiring is not None:
            sensor_latent = wiring.into("thalamus", sensor_latent)   # connectome
        # >>> anatomy: the relay under the basal ganglia's last choice (the cortico-basal
        # ganglia-thalamo-cortical loop) and acetylcholine's precision
        attended_seen, attended_heard, sensor_latent = self.thalamus.relay_gained(
            attended_seen, attended_heard, sensor_latent,
            self.thalamus.gains(carried.get("choice"),
                                self.basal_forebrain.precision(acetylcholine, sensor_latent.dtype),
                                sensor_latent))
        # The relayed body state reaches the workspace through the posterior insula.
        sensor_latent = self.insula.receive(sensor_latent)
        # <<< anatomy
        brainstem_latent = self.brainstem(telemetry, drives, age_fraction)

        if memory is None:
            memory = self.hippocampus.initial_memory(batch, device).to(dtype)
        recalled = self.hippocampus.recall(
            self.hippocampus.memory_to_latent(memory),
            episodic_store,
            self.cfg.workspace_memory_tokens,
        )
        if narrative is not None:
            # The slow timescale joins the workspace as a token, so where the being is
            # in a longer arc is available to perception and to what it says next.
            recalled = torch.cat([recalled, narrative.unsqueeze(1)], dim=1)
        # >>> life memory: people it recognises and moments its lifelog recalled
        # (``brain/memory/recollection.py``), ``[B, K, model_dim]`` hippocampal summaries,
        # projected exactly as a recalled episode is. None: nothing changes.
        if remembered is not None and remembered.shape[-1] == self.cfg.model_dim:
            extra = self.hippocampus.retrieval_project(
                remembered.to(device, recalled.dtype).expand(recalled.shape[0], -1, -1))
            recalled = torch.cat([recalled, self.hippocampus.retrieval_norm(extra)], dim=1)
        # <<< life memory

        # Interoception: the being's own state, perceived. The thalamic ``sensors``
        # channel was fed literal zeros in every code path that ever produced it, so
        # this is the first signal that pathway has carried.
        self_tokens = None
        # >>> anatomy: the insula's feeling tokens, and what the self cortex made of itself
        # a moment ago added to them (the default mode's projection, zero at first). Without
        # a felt state the workspace has no self stream (the old contract) and the self's
        # regions read a neutral one.
        felt_state = interoception
        if felt_state is None:
            from .selfhood import InteroceptiveState

            felt_state = InteroceptiveState().to_tensor(batch, device, dtype)
        feeling = self.self_system.tokens(felt_state.to(dtype))
        if interoception is not None:
            self_tokens = feeling
            reflected = carried.get("self")
            if reflected is not None and reflected.shape == feeling.shape:
                self_tokens = feeling + reflected.to(feeling.dtype)
        # <<< anatomy
        if self_tokens is not None:
            if wiring is not None:
                self_tokens = wiring.into("self", self_tokens)       # connectome

        # >>> anatomy: noradrenaline's gain per stream and the anterior cingulate's control of
        # the last moment as a gain and shift per channel, on the workspace's input (both the
        # identity at first)
        streams = self.locus_coeruleus.stream_gains(noradrenaline, dtype)
        bias = self.anterior_cingulate.bias_workspace(carried.get("control"))
        modulation = dict(stream_gain=streams, stream_names=tuple(self.locus_coeruleus.streams),
                          control_gain=None if bias is None else bias[0],
                          control_shift=None if bias is None else bias[1],
                          readout_gain=self.locus_coeruleus.readout_gain(noradrenaline, dtype),
                          sense_mix=self.basal_forebrain.readout_precision(acetylcholine, dtype))
        # <<< anatomy

        # A sense the brain was made without hands the workspace no stream at all.
        workspace = self.prefrontal_cortex(
            slots=None if attended_seen is None else attended_seen["slots_last"],
            audio_frames=None if attended_heard is None else attended_heard["frames"],
            text_tokens=text_tokens,
            sensor=sensor_latent,
            brainstem=brainstem_latent,
            memory_tokens=recalled,
            self_tokens=self_tokens,
            audio_padding=None if heard is None else heard["padding_mask"],
            text_padding=text_padding,
            **embodied.extra(scene),                                    # embodiment
            **modulation,                                               # anatomy
        )
        workspace_latent = workspace["latent"]
        new_memory = self.hippocampus(
            workspace_latent if wiring is None else wiring.into("hippocampus", workspace_latent),
            memory)
        memory_latent = self.hippocampus.memory_to_latent(new_memory)

        # >>> anatomy: the self's regions around its cortex, and the cortex
        selfhood = self._selfhood(workspace, memory_latent, narrative, feeling, interoception,
                                  carried, scene, world, text_padding, gate_value)
        # <<< anatomy
        choice_input = new_memory if wiring is None else wiring.into("basal_ganglia", new_memory)
        # >>> anatomy: the striatum's input from the cortex that projects to it — the
        # anterior cingulate's control and the default mode's self (both zero at first) —
        # under dopamine's gain (one at first)
        motivation = self.hypothalamus.motivate(drives, interoception)
        choice_input = choice_input + (selfhood["control"]["choice"] + selfhood["default_mode"]["choice"]
                                       + motivation["choice"]).to(choice_input.dtype)
        # and the words of the moment, as the workspace holds them (zero at first)
        striatal = choice_input
        heard_words = getattr(self.basal_ganglia, "words", None)
        if heard_words is not None and "text" in workspace["spans"]:
            start, stop = workspace["spans"]["text"]
            choice_input = choice_input + heard_words(
                workspace["tokens"][:, start:stop].mean(1)).to(choice_input.dtype)
        # and which words they were: its attention over them as the lexicon holds them (the
        # workspace's pool of them carried the sentence at 0.4% of its length), queried from its own
        # input (zero at first); nothing while the language cortex does not run
        said = None
        which = getattr(self.basal_ganglia, "hear", None)
        if which is not None and gate_value > 0.0:
            # A moment with no words keeps one zeroed column open for the language cortex's own
            # attention (``LanguageCortex.forward``'s ``empty``): to the striatum it is silence.
            # The words as the lexicon holds them, as the scene cortex reads its things' names:
            # the language cortex's tokens, what reading makes of each word in its sentence, moved
            # 3 to 11% of their length a round as reading trained it, and what the striatum found
            # in them moved by as much as the four situations' sentences differ within a few rounds;
            # its values, taught a few moments a round, never caught up (the lexicon's rows move 1%
            # a round). How open the gate into the workspace is says how much it perceives, not
            # which words they were. Read without teaching it: what the striatum learns from its
            # choices is learnt at its own synapses (docs/training.md, round six and continued).
            silent = language.get("empty")
            lexicon = self.language_cortex.embedding
            pad = int(lexicon.padding_idx) if lexicon.padding_idx is not None else 0
            said = which(striatal, lexicon(text.masked_fill(text < 0, pad)).detach(),
                         text_padding if silent is None else text_padding | silent.unsqueeze(1))
        which = None if said is None else self.basal_ganglia.into(said)
        if which is not None and world is None and modalities.embodied(self.cfg):
            # A brain that lives in a world learns which words matter where its choices are carried
            # out; outside one (a film: its argmax is credited with the step's learning progress,
            # never drawn) which words it heard is read, not taught. A film's step put nine times
            # the lived step's gradient on the attention's query, keys and values, and twice on its
            # output: the word route was trained by what a film's argmax was credited with, not by
            # what its choices earned, and over 400 rounds the values never told the situations
            # apart (docs/training.md, round six continued). A brain with no world has only a
            # film's step to learn it from, and does.
            said, which = said.detach(), which.detach()
        if which is not None:
            choice_input = choice_input + which.to(choice_input.dtype)
        vigor = self.vta.invigorate(dopamine, choice_input.dtype)
        if vigor is not None:
            choice_input = choice_input * vigor
        # What the body's option values read below: the same input, but which words it heard is
        # learnt from what its choices of mind earn, not from the body's aim. The body's terms (its
        # values, and imitating the caregiver's aim through them) made 85% of the gradient the word
        # route took, and under one Adam step per weight the policy's share moved it a tenth as far.
        valued = choice_input
        if which is not None:
            words_in = which.to(choice_input.dtype) * (1.0 if vigor is None else vigor)
            valued = choice_input - words_in + words_in.detach()
        # <<< anatomy
        # (Which words it heard only where it hears them: a stand-in striatum that does not, as the
        # lesion study's positive control is, is called as before.)
        action_logits, value = (self.basal_ganglia(choice_input) if said is None
                                else self.basal_ganglia(choice_input, said))
        # What each action of mind is worth now, with its gradient: what its choices earn teaches it
        # (``LifespanTrainer._policy_loss``); the logits above carry it without one.
        worth = getattr(self.basal_ganglia, "worth", None)
        action_values = None if worth is None else worth(choice_input, said)
        drive = self.hypothalamus.regulate(
            new_memory if wiring is None else wiring.into("hypothalamus", new_memory))

        output: Dict[str, torch.Tensor] = {}
        if seen is not None:
            output.update({
                "video": seen["latent"],
                "slots_last": seen["slots_last"],
                "slots_mean": seen["slots_mean"],
                "slot_instability": seen["slot_instability"],
                "identity_summary": seen["identity_summary"],
            })
        if heard is not None:
            output.update({
                "audio": heard["latent"],
                "audio_frames": heard["frames"],
                "audio_padding": heard["padding_mask"],
                "prosody": heard["prosody"],
            })
            if "expected_sound" in heard:
                # What it expected to hear of its own voice, and the sound as it came (round eight).
                output["expected_sound"] = heard["expected_sound"]
                output["heard_sound"] = heard["heard_sound"]
        output.update({
            "text": language["latent"],
            "text_tokens": language["tokens"],
            "text_padding": text_padding,
            "workspace": workspace_latent,
            "workspace_tokens": workspace["tokens"],
            # Where each stream sits in ``workspace_tokens`` (``cfg.workspace_order``).
            "workspace_spans": workspace["spans"],
            "memory": new_memory,
            "memory_latent": memory_latent,
            "action_logits": action_logits,
            "value": value,
            "drive_delta": drive["drive_delta"],
            "expected_progress": drive["expected_progress"],
        })
        if visual is not None:
            # Everything vision computed, for the callers that run it here: its own
            # objectives, the dashboard, and the conversation's recognition.
            output["object_slots"] = visual["slots"]
            output["identity"] = visual["identity"]
            output["patch_attention"] = visual["patch_attention"]
            if decode_visual:
                output["visual_reconstruction"] = visual["reconstruction"]
                output["decoder_masks"] = visual["decoder_masks"]
                output["decoded_frames"] = visual["decoded_frames"]
                if "feature_target" in visual:
                    output["visual_target"] = visual["feature_target"]
        elif self.borrowed and seen is not None:
            # Sight unavailable: no objects to report, of the right shape.
            output["object_slots"] = seen["slots_last"].unsqueeze(1)
            output["identity"] = seen["identity_summary"][:, None, None].expand(
                -1, 1, self.cfg.num_object_slots, -1)
        if acoustic is not None:
            if acoustic.get("mel") is not None:
                output["mel"] = acoustic["mel"]
            if "mel_reconstruction" in acoustic:
                output["mel_reconstruction"] = acoustic["mel_reconstruction"]
                output["mel_mask"] = acoustic["mel_mask"]
            if "feature_reconstruction" in acoustic:
                output["audio_reconstruction"] = acoustic["feature_reconstruction"]
                output["audio_target"] = acoustic["feature_target"]
                output["audio_mask"] = acoustic["feature_mask"]
        if action_values is not None:
            output["action_values"] = action_values
        if said is not None:
            # Which words the striatum heard (``BasalGanglia.hear``), for what chooses from its input
            # again (``think``'s policy, the Mind's choice).
            output["heard_words"] = said
        if unavailable:
            output["unavailable"] = tuple(unavailable)
        if self_tokens is not None:
            output["self_tokens"] = self_tokens
        if interoception is not None:
            # The felt state as the insula holds it (``Insula.carry``), its body's channels in it:
            # what the amygdala's lateral nucleus weighs of the body (``Amygdala.weigh``).
            output["felt_state"] = interoception
        embodied.finish(output, workspace, scene)                       # embodiment
        if "scene_things" in output and getattr(self.basal_ganglia, "option_key", None) is not None:
            # The striatum's value of each thing the body could aim at, now (nothing is the
            # reference, worth zero): the basal ganglia's say in what the motor cortex aims at.
            options = torch.cat([output["scene_body"].unsqueeze(1), output["scene_things"]], dim=1)
            needs = self.hypothalamus.needs_of(interoception, batch, device, dtype)
            values = self.basal_ganglia.option_values(valued, options, needs)
            output["striatal_values"] = torch.cat([values.new_zeros(batch, 1), values], dim=1)
        social.finish(self, output, world)               # friendship: how they seem to feel
        # >>> connectome: what is read outside encode, and this moment's sources
        if wiring is not None:
            wiring.finish(self, output, seen=seen, heard=heard,
                          reading=text_latent if gate_value > 0.0 else None,
                          narrative=narrative, self_tokens=self_tokens, new_memory=new_memory,
                          choice_input=choice_input, unavailable=unavailable)
        # <<< connectome
        if innate is not None:
            # Instincts: their pushes, for the motor cortex (``MotorCortex``), and the startle, which
            # the amygdala's fast route marks as salient.
            output.update(innate)
            if selfhood["fast"] is not None:
                selfhood["fast"]["salience"] = self.amygdala.startled(selfhood["fast"]["salience"],
                                                                      innate["startle"])
        if compass is not None:
            # The inner compass: its readings (the hippocampus tags episodes with them), its way back (for
            # the motor cortex), and its state, carried to the next moment.
            output.update({k: v for k, v in compass.items() if k != "compass_state"})
            output["sources"] = {**(output.get("sources") or {}), f"{CARRY}compass": compass["compass_state"]}
        # >>> anatomy: what the moment hands on, and the self's readings
        self._finish_selfhood(output, selfhood, choice_input, action_logits,
                              dopamine, noradrenaline, acetylcholine)
        if getattr(self, "motor_cortex", None) is not None and motivation["motor"] is not None:
            # The hypothalamus's pull on acting: added to the state the motor cortex acts from.
            acting = output.get("motor_input", output["memory_latent"])
            output["motor_input"] = acting + motivation["motor"].to(acting.dtype)
        # <<< anatomy
        return output

    # ---------------------------------------------------------------- anatomy
    def _selfhood(self, workspace, memory_latent, narrative, feeling, interoception, carried,
                  scene, world, text_padding, gate_value) -> Dict[str, object]:
        """The self's regions in their order after the workspace (docs/brain-anatomy.md): the
        anterior insula's feeling, the amygdala's fast evaluation of the percepts, the
        temporoparietal junction's self and other, the parietal cortex's body and agency, the
        anterior cingulate's control, then the self cortex reading all of them with the
        workspace and memory, and the default mode's self-model and projections out."""
        tokens, spans = workspace["tokens"], workspace["spans"]
        batch, device = tokens.shape[0], tokens.device
        felt = self.insula.feel(feeling)
        fast = self.amygdala.perceive(tokens, spans)
        other = self.temporoparietal.compare(felt, tokens, spans)
        # The efference copy of what its body last did, as the world returns it.
        efference = world.get("efference") if isinstance(world, dict) and scene is not None else None
        schema = self.parietal.sense(carried.get("choice"), interoception, efference, batch, device)
        control = self.anterior_cingulate.regulate(felt, interoception, carried.get("choice"))
        cortex = self.self_cortex(tokens, memory_latent, narrative, {
            "insula": felt, "amygdala": None if fast is None else fast["token"],
            "anterior_cingulate": control["token"], "temporoparietal": other, "parietal": schema})
        # Engaged with the world: words reached it this moment, or a world did.
        words = (~text_padding).any(dim=1).float() if gate_value > 0.0 \
            else torch.zeros(batch, device=device)
        engaged = torch.ones(batch, device=device) if world is not None else words
        choice = carried.get("choice")
        from .regions.basal_ganglia import ACTIONS

        thinking = None if choice is None else choice[:, ACTIONS.index("think")]
        default_mode = self.default_mode(cortex, engaged, thinking, felt=felt, state=interoception)
        return {"felt": felt, "fast": fast, "control": control, "cortex": cortex,
                "default_mode": default_mode}

    def _finish_selfhood(self, output, selfhood, choice_input, action_logits,
                         dopamine, noradrenaline, acetylcholine) -> None:
        """Speech's state from the default mode (zero at first), the striatum's input, the
        self's readings, and what the next moment receives (``sources``: its choice, the
        cingulate's control, the default mode's self tokens)."""
        default_mode = selfhood["default_mode"]
        production = output.get("production_state", output["memory_latent"])
        output["production_state"] = production + default_mode["speech"].to(production.dtype)
        # What it says about how it is is spoken from this alone (``brain/selfhood/report.py``):
        # the same write as two prefix tokens, its read of the felt state's channels apart.
        output["self_report"] = default_mode["report"]
        output["choice_input"] = choice_input
        output["felt"] = selfhood["felt"]
        output["self_cortex"] = selfhood["cortex"]["readout"]
        output["self_prediction"] = default_mode["prediction"]
        output["self_foresight"] = default_mode["foresight"]
        output["self_known"] = default_mode["known"]
        output["default_mode_gain"] = default_mode["gain"]
        output["control_state"] = selfhood["control"]["control"]
        output["conflict"] = selfhood["control"]["conflict"]
        if selfhood["fast"] is not None:
            output["fast_salience"] = selfhood["fast"]["salience"]
        for name, level in (("dopamine", dopamine), ("noradrenaline", noradrenaline),
                            ("acetylcholine", acetylcholine)):
            if level is not None:
                output[name] = level
        carry = {f"{CARRY}choice": action_logits.detach().float().softmax(dim=-1),
                 f"{CARRY}control": selfhood["control"]["control"],
                 f"{CARRY}self": default_mode["workspace"]}
        output["sources"] = {**(output.get("sources") or {}), **carry}

    def day_learning_groups(self) -> Dict[str, list]:
        """The parameters a small step by day would train (docs/brain-anatomy.md): the
        cerebellum's predictor of the next moment (from ``Brain.moment``'s
        ``prediction_error``) and the striatum's critic (from its ``dopamine_rpe``). Each is
        its own group: nothing else in them."""
        return {"cerebellum": self.cerebellum.predictor_parameters(),
                "critic": self.basal_ganglia.critic_parameters()}

    def top_down_context(
        self,
        memory: Optional[torch.Tensor],
        narrative: Optional[torch.Tensor] = None,
        affect_gain: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """What the brain was holding a moment ago, as the context the senses perceive in.

        Top-down: descending connections outnumber ascending ones in real cortex, and
        without them the workspace only ever reads from perception, never writes to it.
        Affect modulates perception too: what the being felt a moment ago changes the
        gain on what it sees and hears now. Within a training sequence the moments
        share one graph, so the gain head is trained by whether that modulation helped
        — for a sense that runs on this machine. A sense trained on another machine is
        given this context detached (``docs/region-parallel.md``).
        """
        context = None
        if memory is not None:
            context = self.hippocampus.memory_to_latent(memory)
            if narrative is not None:
                context = context + narrative
        if affect_gain is not None:
            context = affect_gain if context is None else context + affect_gain
        return context
