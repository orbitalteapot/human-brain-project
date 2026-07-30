"""The whole brain.

Wires the individual anatomical regions together into a single object-centric,
predictive learner with recurrent memory and policy heads. Each attribute is a
neural network standing in for one section of the human brain; ``encode`` is the
information-flow through the brain for a single perceptual moment.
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
    LanguageCortex,
    LanguageProductionCortex,
    MotorCortex,
    PrefrontalCortex,
    Thalamus,
    VisualCortex,
)


class Brain(nn.Module):
    """Object-centric predictive learner with recurrent memory and later policy heads."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # Sensory cortices.
        self.visual_cortex = VisualCortex(cfg)
        self.auditory_cortex = AuditoryCortex(cfg)
        self.language_cortex = LanguageCortex(cfg)
        self.language_production = LanguageProductionCortex(cfg)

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

        # Motor output: continuous control of limbs and voice.
        self.motor_cortex = MotorCortex(cfg)

        # Forward models and cross-modal binding.
        self.cerebellum = Cerebellum(cfg)
        self.association = AssociationCortex(cfg)

    def initial_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.hippocampus.initial_memory(batch_size, device)

    def language_logits(self, state: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Teacher-forced next-token logits for grounded text production."""
        return self.language_production(state, tokens)

    @torch.no_grad()
    def speak(self, state: torch.Tensor, max_len: int = 64, greedy: bool = True) -> torch.Tensor:
        """Autoregressively generate text from a cognitive state vector."""
        return self.language_production.generate(state, max_len=max_len, greedy=greedy)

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
        decode_visual: bool = True,
    ) -> Dict[str, torch.Tensor]:
        visual = self.visual_cortex(video, decode=decode_visual)
        video_latent = visual["latent"]
        audio_latent = self.auditory_cortex(audio)
        raw_text_latent = self.language_cortex(text)
        text_latent = raw_text_latent * language_gate
        sensor_latent = self.thalamus(sensors)
        brainstem_latent = self.brainstem(telemetry, drives, age_fraction)

        workspace_latent = self.prefrontal_cortex(
            [video_latent, audio_latent, text_latent, sensor_latent, brainstem_latent]
        )

        if memory is None:
            memory = self.hippocampus.initial_memory(video.shape[0], video.device)
        new_memory = self.hippocampus(workspace_latent, memory)

        action_logits, value = self.basal_ganglia(new_memory)
        output: Dict[str, torch.Tensor] = {
            "video": video_latent,
            "audio": audio_latent,
            "text": raw_text_latent,
            "workspace": workspace_latent,
            "memory": new_memory,
            "memory_latent": self.hippocampus.memory_to_latent(new_memory),
            "object_slots": visual["slots"],
            "patch_attention": visual["patch_attention"],
            "action_logits": action_logits,
            "value": value,
            "affect": self.amygdala(new_memory),
            "drive_delta": self.hypothalamus(new_memory),
            "motor": self.motor_cortex(new_memory),
        }
        if decode_visual:
            output["visual_reconstruction"] = visual["reconstruction"]
            output["decoder_masks"] = visual["decoder_masks"]
        return output
