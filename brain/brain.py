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

from typing import Dict, Optional

import torch
import torch.nn as nn

from .config import Config
from .data.tokenizer import ByteTokenizer
from . import modalities
from .eval.perturbation import streams_of
from .selfhood.system import SelfSystem, SelfWeights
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

        # The self-system: interoception, affect, metacognition, agency. Replaces the
        # amygdala's decorative affect head with one that is trained and that changes
        # behaviour, and gives the workspace its own state to attend over.
        # Its introspective head names which of the workspace's input streams was
        # disturbed — the streams this brain has (``streams_of``), in the order the
        # perturbations are defined.
        self.self_system = SelfSystem(
            model_dim=cfg.model_dim,
            memory_dim=cfg.memory_dim,
            action_dim=cfg.action_dim,
            dropout=cfg.dropout,
            prosody=hears,
            gain=sees or hears,
            weights=SelfWeights(introspection=getattr(cfg, "introspection_weight", 0.10),
                                prosody=getattr(cfg, "prosody_weight", 0.05)),
            streams=len(streams_of(cfg)),
        )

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

    # ------------------------------------------------------------------ memory
    def initial_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """The hippocampus's empty working memory for ``batch_size`` lives: the state a first moment
        starts from."""
        return self.hippocampus.initial_memory(batch_size, device)

    # ------------------------------------------------------------------- think
    def think(
        self,
        *,
        text_target: Optional[torch.Tensor] = None,
        narrative_state: Optional[torch.Tensor] = None,
        speak: bool = True,
        previous_prediction: Optional[torch.Tensor] = None,
        **senses,
    ) -> Dict[str, torch.Tensor]:
        """One moment with **every region active at once**.

        ``encode`` deliberately stops at the workspace and its immediate readouts, so
        the trainers can skip the output cortex they are not scoring. That leaves
        several regions dormant in any single call, which is fine for training and wrong
        for a brain that is supposed to be running as a whole.

        ``think`` closes the loop: perception feeds the workspace, the workspace feeds
        memory, memory drives prediction, narrative, policy, writing, and asking — and
        what comes back out modulates the next perception. Every region is co-active and
        the outputs of each are available to the others.
        """
        # The self-system runs on every ``think``. Without an interoceptive state the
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

        outputs = self.encode(narrative=narrative_state, **senses)
        memory, latent = outputs["memory"], outputs["memory_latent"]
        workspace_tokens = outputs["workspace_tokens"]

        # Cerebellum: what is about to happen, and how wrong the last guess was. The
        # last guess is the caller's to carry (``previous_prediction``, this call's
        # ``predicted_next`` passed back next time); scoring this moment's prediction
        # of the next against this moment would grade the future against the present.
        outputs["predicted_next"] = self.cerebellum.predict_next_passive(
            outputs.get("cerebellum_input", memory))                 # connectome
        if previous_prediction is not None and previous_prediction.shape == outputs["workspace"].shape:
            outputs["surprise"] = self.cerebellum.surprise(previous_prediction, outputs["workspace"])
        else:
            outputs["surprise"] = outputs["workspace"].new_zeros(outputs["workspace"].shape[0]).float()

        # Association: which words are attached to which objects right now.
        if self.association is not None and "object_slots" in outputs:
            grounding = self.association.ground_words_to_objects(
                outputs["object_slots"], outputs["text_tokens"], outputs["text_padding"]
            )
            outputs["word_object_alignment"] = grounding["alignment"]
            outputs["binding_strength"] = grounding["binding_strength"]

        # Basal ganglia: what to do about any of it.
        outputs["policy"] = self.basal_ganglia.policy(outputs.get("choice_input", memory))  # connectome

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
        evidence = self._own_answer(outputs, production_state, workspace_tokens, senses)

        # The self-loop: appraise the moment, feel something about it, judge how sure it
        # is, and measure how much of what just happened it brought about. The reading
        # produced here is what the *next* moment perceives.
        observation = self.self_system.observe(
            memory,
            surprise=outputs["surprise"].detach().reshape(-1),
            action=outputs["policy"]["choice"].detach(),
            evidence=evidence,
            age_fraction=float(senses["age_fraction"].reshape(-1)[0]),
            workspace=outputs["workspace"],
        )
        outputs["self_state"] = observation["state"]
        outputs["interoception_next"] = observation["tensor"]
        outputs["valence"] = observation["affect"]["valence"]
        outputs["arousal"] = observation["affect"]["arousal"]
        outputs["salience"] = observation["salience"]
        outputs["control"] = observation["agency"]["control"]
        if observation["metacognition"] is not None:
            outputs["confidence"] = observation["metacognition"]["confidence"]

        # Inquiry: what it cannot resolve, and how much that is worth asking about.
        if "object_slots" in outputs:
            entity, slot_index = self.inquiry.most_uncertain_slot(outputs["object_slots"])
            kind = "object"
        else:   # made without sight: what it heard or read is what it can ask about
            entity, slot_index, kind = outputs.get("audio", outputs["text"]), None, "word"
        question = self.inquiry(latent, entity, kind=kind)
        outputs["question_prompt"] = question["prompt"]
        outputs["question_worth"] = question["worth"]
        outputs["uncertain_slot"] = slot_index

        return outputs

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
            "self_system": "self_tokens" in outputs,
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
        if vision is not None and sees:
            visual = self.visual_cortex(features=vision, decode=decode_visual)
            seen = sense_tokens.vision_tokens(visual)
        hearing = features.get("hearing")
        if hearing is None and hears:
            hearing = self._fetch("hearing", audio)
        if hearing is not None and hears:
            acoustic = self.auditory_cortex(audio, lengths=audio_lengths,
                                            mask_input=mask_audio, features=hearing)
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
        """
        # >>> connectome
        wiring = Wiring.begin(self, previous)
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
            # Attention at the relay, before the workspace: the frozen encoders cannot
            # be modulated, so the context sets a gain on each sense's tokens here.
            attended_seen, attended_heard = self.thalamus.attend(seen, heard, context)
        else:
            if seen is None and self.visual_cortex is not None:
                visual = self.visual_cortex(video, decode=decode_visual, modulation=context)
                seen = sense_tokens.vision_tokens(visual)
            if heard is None and self.auditory_cortex is not None:
                acoustic = self.auditory_cortex(
                    audio, lengths=audio_lengths, mask_input=mask_audio, modulation=context
                )
                heard = sense_tokens.hearing_tokens(acoustic)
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

        # >>> embodiment: the scene, and the body felt (brain/embodiment/wiring.py)
        scene, interoception, drives = embodied.sense(self, world, interoception, drives)
        scene = social.sense(self, scene, world)          # friendship: each person's bond
        # <<< embodiment

        # The thalamus relays the interoceptive state, not a zero vector. When no
        # state is supplied the caller's `sensors` is used, which preserves the old
        # contract for checkpoints and callers that predate the self-system.
        sensor_latent = self.thalamus(
            interoception.to(dtype) if interoception is not None else sensors
        )
        if wiring is not None:
            sensor_latent = wiring.into("thalamus", sensor_latent)   # connectome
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
        if interoception is not None:
            self_tokens = self.self_system.tokens(interoception.to(dtype))
            if wiring is not None:
                self_tokens = wiring.into("self", self_tokens)       # connectome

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
        )
        workspace_latent = workspace["latent"]
        new_memory = self.hippocampus(
            workspace_latent if wiring is None else wiring.into("hippocampus", workspace_latent),
            memory)

        choice_input = new_memory if wiring is None else wiring.into("basal_ganglia", new_memory)
        action_logits, value = self.basal_ganglia(choice_input)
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
        output.update({
            "text": language["latent"],
            "text_tokens": language["tokens"],
            "text_padding": text_padding,
            "workspace": workspace_latent,
            "workspace_tokens": workspace["tokens"],
            # Where each stream sits in ``workspace_tokens`` (``cfg.workspace_order``).
            "workspace_spans": workspace["spans"],
            "memory": new_memory,
            "memory_latent": self.hippocampus.memory_to_latent(new_memory),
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
        if unavailable:
            output["unavailable"] = tuple(unavailable)
        if self_tokens is not None:
            output["self_tokens"] = self_tokens
        embodied.finish(output, workspace, scene)                       # embodiment
        social.finish(self, output, world)               # friendship: how they seem to feel
        # >>> connectome: what is read outside encode, and this moment's sources
        if wiring is not None:
            wiring.finish(self, output, seen=seen, heard=heard,
                          reading=text_latent if gate_value > 0.0 else None,
                          narrative=narrative, self_tokens=self_tokens, new_memory=new_memory,
                          choice_input=choice_input, unavailable=unavailable)
        # <<< connectome
        return output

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
