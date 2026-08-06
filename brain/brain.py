"""The whole brain.

Wires the anatomical regions into one object-centric, predictive learner with recurrent
memory, episodic recall, and language in both directions. ``encode`` is the flow of
information through the brain for a single perceptual moment.

Two structural properties matter more than any individual module.

Nothing is pooled before it reaches the workspace. Objects arrive as slots, speech as
frames, language as tokens, and recalled episodes as retrieved vectors — so binding a
word to a thing is something attention can express rather than something that has
already been averaged away.

Gated modules are skipped, not zero-weighted. When the curriculum has not opened
hearing or reading yet, those stacks do not run at all.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .config import Config
from .regions import (
    Amygdala,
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
    VocalCortex,
)

# Regions the EMA target encoder mirrors: everything on the path to a workspace state.
TARGET_MODULES = (
    "visual_cortex",
    "auditory_cortex",
    "language_cortex",
    "thalamus",
    "brainstem",
    "prefrontal_cortex",
)


class Brain(nn.Module):
    """Object-centric predictive learner with memory, language, and a voice."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # Sensory cortices.
        self.visual_cortex = VisualCortex(cfg)
        self.auditory_cortex = AuditoryCortex(cfg)
        self.language_cortex = LanguageCortex(cfg)

        # Expressive cortices: writing and speaking.
        self.language_production = LanguageProductionCortex(cfg)
        self.vocal_cortex = VocalCortex(cfg)

        # Relays and homeostatic core.
        self.thalamus = Thalamus(cfg)
        self.brainstem = Brainstem(cfg)

        # Integration and memory.
        self.prefrontal_cortex = PrefrontalCortex(cfg)
        self.hippocampus = Hippocampus(cfg)

        # Subcortical decision, affect and drive systems.
        self.basal_ganglia = BasalGanglia(cfg)
        self.amygdala = Amygdala(cfg)
        self.hypothalamus = Hypothalamus(cfg)

        # Forward models, binding, and asking.
        self.cerebellum = Cerebellum(cfg)
        self.association = AssociationCortex(cfg)
        self.inquiry = InquiryCortex(cfg)

    # ------------------------------------------------------------------ memory
    def initial_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.hippocampus.initial_memory(batch_size, device)

    # ------------------------------------------------------------------- think
    def think(
        self,
        *,
        text_target: Optional[torch.Tensor] = None,
        narrative_state: Optional[torch.Tensor] = None,
        speak: bool = True,
        vocalize: bool = True,
        **senses,
    ) -> Dict[str, torch.Tensor]:
        """One moment with **every region active at once**.

        ``encode`` deliberately stops at the workspace and its immediate readouts, so
        the trainers can skip output cortices they are not scoring. That leaves five
        regions dormant in any single call, which is fine for training and wrong for a
        brain that is supposed to be running as a whole.

        ``think`` closes the loop: perception feeds the workspace, the workspace feeds
        memory, memory drives prediction, narrative, policy, writing, speaking, and
        asking — and what comes back out modulates the next perception. Every region is
        co-active and the outputs of each are available to the others.
        """
        outputs = self.encode(narrative=narrative_state, **senses)
        memory, latent = outputs["memory"], outputs["memory_latent"]
        workspace_tokens = outputs["workspace_tokens"]

        # Cerebellum: what is about to happen, and how wrong the last guess was.
        outputs["predicted_next"] = self.cerebellum.predict_next_passive(memory)
        outputs["surprise"] = self.cerebellum.surprise(
            outputs["predicted_next"], outputs["workspace"]
        )

        # Association: which words are attached to which objects right now.
        grounding = self.association.ground_words_to_objects(
            outputs["object_slots"], outputs["text_tokens"], outputs["text_padding"]
        )
        outputs["word_object_alignment"] = grounding["alignment"]
        outputs["binding_strength"] = grounding["binding_strength"]

        # Basal ganglia: what to do about any of it.
        outputs["policy"] = self.basal_ganglia.policy(memory)

        # Inquiry: what it cannot resolve, and how much that is worth asking about.
        entity, slot_index = self.inquiry.most_uncertain_slot(outputs["object_slots"])
        question = self.inquiry(latent, entity, kind="object")
        outputs["question_prompt"] = question["prompt"]
        outputs["question_worth"] = question["worth"]
        outputs["uncertain_slot"] = slot_index

        # Broca: what it would write, conditioned on the whole workspace rather than a
        # single summary vector.
        if speak and text_target is not None:
            outputs["language_logits"] = self.language_production(
                latent, text_target, context=workspace_tokens
            )

        # Vocal cortex: what it would sound like saying it.
        if vocalize:
            outputs["mel_prediction"] = self.vocal_cortex(
                latent, text_target if text_target is not None else None
            )
        return outputs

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
            "amygdala": "affect" in outputs,
            "hypothalamus": "drive_delta" in outputs,
            "inquiry": "question_prompt" in outputs,
            "language_production": "language_logits" in outputs,
            "vocal_cortex": "mel_prediction" in outputs,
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
        """Generate text from a cognitive state, optionally attending the workspace."""
        return self.language_production.generate(
            state, max_len=max_len, greedy=greedy, temperature=temperature, context=context
        )

    @torch.no_grad()
    def vocalize(
        self, state: torch.Tensor, tokens: Optional[torch.Tensor] = None, frames: Optional[int] = None
    ) -> torch.Tensor:
        """Render speech as log-mel, ready for the vocoder. ``tokens=None`` is babble."""
        return self.vocal_cortex(state, tokens, frames=frames)

    @torch.no_grad()
    def hear(self, waveform: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Byte log-probabilities per frame — the brain's own ear, for CTC decoding."""
        encoded = self.auditory_cortex(waveform, lengths=lengths, mask_input=False)
        return self.auditory_cortex.log_probs(encoded["frames"])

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
        decode_visual: bool = True,
        mask_audio: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """One perceptual moment. ``language_gate`` scalar in [0,1] gates comprehension."""
        batch = video.shape[0]
        device, dtype = video.device, video.dtype

        # Top-down: what the brain was holding a moment ago shapes how it perceives this
        # one. Descending connections outnumber ascending ones in real cortex, and
        # without them the workspace only ever reads from perception, never writes to it.
        context = None
        if memory is not None:
            context = self.hippocampus.memory_to_latent(memory)
            if narrative is not None:
                context = context + narrative

        visual = self.visual_cortex(video, decode=decode_visual, modulation=context)
        acoustic = self.auditory_cortex(
            audio, lengths=audio_lengths, mask_input=mask_audio, modulation=context
        )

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

        sensor_latent = self.thalamus(sensors)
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

        workspace = self.prefrontal_cortex(
            slots=visual["slots"][:, -1],
            audio_frames=acoustic["frames"],
            text_tokens=text_tokens,
            sensor=sensor_latent,
            brainstem=brainstem_latent,
            memory_tokens=recalled,
            audio_padding=acoustic["padding_mask"],
            text_padding=text_padding,
        )
        workspace_latent = workspace["latent"]
        new_memory = self.hippocampus(workspace_latent, memory)

        action_logits, value = self.basal_ganglia(new_memory)
        affect = self.amygdala.appraise(new_memory)
        drive = self.hypothalamus.regulate(new_memory)

        output: Dict[str, torch.Tensor] = {
            "video": visual["latent"],
            "audio": acoustic["latent"],
            "audio_frames": acoustic["frames"],
            "audio_padding": acoustic["padding_mask"],
            "mel": acoustic["mel"],
            "text": language["latent"],
            "text_tokens": language["tokens"],
            "text_padding": text_padding,
            "workspace": workspace_latent,
            "workspace_tokens": workspace["tokens"],
            "memory": new_memory,
            "memory_latent": self.hippocampus.memory_to_latent(new_memory),
            "object_slots": visual["slots"],
            "identity": visual["identity"],
            "patch_attention": visual["patch_attention"],
            "action_logits": action_logits,
            "value": value,
            "turn_logit": self.basal_ganglia.turn_logit(new_memory),
            "affect": affect["affect"],
            "prosody": affect["prosody"],
            "drive_delta": drive["drive_delta"],
            "expected_progress": drive["expected_progress"],
        }
        if "mel_reconstruction" in acoustic:
            output["mel_reconstruction"] = acoustic["mel_reconstruction"]
            output["mel_mask"] = acoustic["mel_mask"]
        if decode_visual:
            output["visual_reconstruction"] = visual["reconstruction"]
            output["decoder_masks"] = visual["decoder_masks"]
            output["decoded_frames"] = visual["decoded_frames"]
        return output
