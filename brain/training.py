"""Lifespan trainer: drives the brain through a developmental curriculum."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .brain import Brain
from .checkpoint import load_compatible
from .config import Config, write_config_sidecar
from .optim import build_optimizer
from .losses import (
    language_production_loss,
    masked_contrastive_loss,
    masked_reconstruction_loss,
    object_mask_regularization,
)


class LifespanTrainer:
    def __init__(self, model: Brain, cfg: Config, device: torch.device):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.optimizer, optimizer_name = build_optimizer(
            model.parameters(), cfg.learning_rate, cfg.weight_decay, cfg.use_8bit_optimizer
        )
        print(f"Optimizer: {optimizer_name}")
        self.developmental_seconds = 0.0
        self.media_exposure_seconds = 0.0
        self.steps = 0
        self.drives: Optional[torch.Tensor] = None

    def _telemetry(self, batch_size: int) -> torch.Tensor:
        telemetry = torch.zeros(batch_size, self.cfg.telemetry_dim, device=self.device)
        telemetry[:, 0] = time.time() % 86_400 / 86_400
        if self.device.type == "cuda":
            properties = torch.cuda.get_device_properties(self.device)
            total_memory = max(properties.total_memory, 1)
            telemetry[:, 1] = torch.cuda.memory_allocated(self.device) / total_memory
            telemetry[:, 2] = torch.cuda.memory_reserved(self.device) / total_memory
        return telemetry

    def _age_years(self) -> float:
        return self.developmental_seconds / (365.2425 * 24 * 3600)

    def _age_fraction(self, batch_size: int) -> torch.Tensor:
        fraction = min(
            self.developmental_seconds / self.cfg.target_experience_seconds, 1.0
        )
        return torch.full((batch_size, 1), fraction, device=self.device)

    def _speech_gate(self, batch_size: int) -> torch.Tensor:
        age = self._age_years()
        gate = (age - self.cfg.speech_grounding_start_years) / max(
            self.cfg.speech_grounding_ramp_years, 1e-8
        )
        gate = min(max(gate, 0.0), 1.0)
        return torch.full((batch_size, 1), gate, device=self.device)

    def pretrain_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.model.train()
        video = batch["video"].to(self.device, non_blocking=True)
        audio = batch["audio"].to(self.device, non_blocking=True)
        text = batch["text"].to(self.device, non_blocking=True)
        sensors = batch["sensors"].to(self.device, non_blocking=True)
        next_video = batch["next_video"].to(self.device, non_blocking=True)
        next_audio = batch["next_audio"].to(self.device, non_blocking=True)
        next_text = batch["next_text"].to(self.device, non_blocking=True)
        next_sensors = batch["next_sensors"].to(self.device, non_blocking=True)
        audio_present = batch["audio_present"].to(self.device, dtype=torch.bool)
        text_present = batch["text_present"].to(self.device, dtype=torch.bool)
        batch_size = video.shape[0]

        if self.drives is None or self.drives.shape[0] != batch_size:
            self.drives = torch.zeros(batch_size, self.cfg.drive_dim, device=self.device)
            self.drives[:, 1] = 0.5

        telemetry = self._telemetry(batch_size)
        age = self._age_fraction(batch_size)
        speech_gate = self._speech_gate(batch_size)
        initial_memory = self.model.initial_memory(batch_size, self.device)

        amp_enabled = self.device.type == "cuda"
        amp_dtype = (
            torch.bfloat16
            if amp_enabled and torch.cuda.is_bf16_supported()
            else torch.float16
        )
        with torch.autocast(
            device_type=self.device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            current = self.model.encode(
                video,
                audio,
                text,
                sensors,
                telemetry,
                self.drives,
                age,
                speech_gate,
                initial_memory,
                decode_visual=True,
            )
            with torch.no_grad():
                next_state = self.model.encode(
                    next_video,
                    next_audio,
                    next_text,
                    next_sensors,
                    telemetry,
                    self.drives,
                    age,
                    speech_gate,
                    current["memory"].detach(),
                    decode_visual=False,
                )

            predicted_next = self.model.cerebellum.predict_next_passive(current["memory"])
            world_loss = F.smooth_l1_loss(
                predicted_next, next_state["workspace"].detach()
            )

            # Direct learning target remains RGB pixels, not detector labels or teacher features.
            pixel_loss = F.smooth_l1_loss(current["visual_reconstruction"], video)

            slots = current["object_slots"]
            predicted_slots = self.model.cerebellum.predict_slots(slots[:, :-1])
            slot_dynamics_loss = F.smooth_l1_loss(
                predicted_slots, slots[:, 1:].detach()
            )

            audiovisual_loss = masked_contrastive_loss(
                self.model.association.video_projector(current["video"]),
                self.model.association.audio_projector(current["audio"]),
                audio_present,
                self.cfg.contrastive_temperature,
            )

            grounded_objects, _ = self.model.association.ground_text_to_objects(
                current["object_slots"], current["text"]
            )
            speech_loss = masked_contrastive_loss(
                self.model.association.object_projector(grounded_objects),
                self.model.association.text_projector(current["text"]),
                text_present,
                self.cfg.contrastive_temperature,
            )
            speech_weight = speech_gate[0, 0]

            # Broca's area: grounded next-token production, conditioned on memory.
            production_logits = self.model.language_logits(
                current["memory_latent"], text
            )
            production_loss = language_production_loss(
                production_logits, text, text_present
            )

            video_memory = F.smooth_l1_loss(
                self.model.hippocampus.reconstruct_video_latent(current["memory"]),
                current["video"].detach(),
            )
            audio_memory = masked_reconstruction_loss(
                self.model.hippocampus.reconstruct_audio(current["memory"]),
                current["audio"],
                audio_present,
            )
            text_memory = masked_reconstruction_loss(
                self.model.hippocampus.reconstruct_text(current["memory"]),
                current["text"],
                text_present,
            )
            memory_reconstruction = (video_memory + audio_memory + text_memory) / 3.0

            mask_entropy, slot_usage = object_mask_regularization(
                current["decoder_masks"]
            )

            loss = (
                self.cfg.world_loss_weight * world_loss
                + self.cfg.pixel_reconstruction_weight * pixel_loss
                + self.cfg.slot_dynamics_weight * slot_dynamics_loss
                + self.cfg.audiovisual_alignment_weight * audiovisual_loss
                + self.cfg.speech_grounding_weight * speech_weight * speech_loss
                + self.cfg.speech_production_weight * speech_weight * production_loss
                + self.cfg.memory_reconstruction_weight * memory_reconstruction
                + self.cfg.mask_entropy_weight * mask_entropy
                + self.cfg.slot_usage_weight * slot_usage
            )

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        self.drives = (
            self.drives + 0.01 * current["drive_delta"].detach()
        ).clamp(0.0, 1.0)
        self.media_exposure_seconds += float(batch["experience_seconds"].sum().item())
        self.developmental_seconds += self.cfg.developmental_seconds_per_step
        self.steps += 1

        return {
            "loss": float(loss.detach()),
            "world": float(world_loss.detach()),
            "pixels": float(pixel_loss.detach()),
            "slots": float(slot_dynamics_loss.detach()),
            "audio_visual": float(audiovisual_loss.detach()),
            "speech": float(speech_loss.detach()),
            "language": float(production_loss.detach()),
            "speech_gate": float(speech_weight.detach()),
            "age_years": self._age_years(),
            "media_hours": self.media_exposure_seconds / 3600.0,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_config_sidecar(self.cfg, path)
        torch.save(
            {
                "config": asdict(self.cfg),
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "developmental_seconds": self.developmental_seconds,
                "media_exposure_seconds": self.media_exposure_seconds,
                "steps": self.steps,
                "drives": self.drives.cpu() if self.drives is not None else None,
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                ),
            },
            path,
        )

    def load(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        loaded, skipped, missing = load_compatible(self.model, checkpoint["model"])
        if skipped or missing:
            print(
                f"Loaded {loaded} tensors; {len(skipped)} incompatible, "
                f"{len(missing)} newly initialized (architecture changed)."
            )
        try:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        except (ValueError, KeyError):
            print("Optimizer state incompatible with new architecture; starting fresh.")
        self.developmental_seconds = float(
            checkpoint.get("developmental_seconds", 0.0)
        )
        self.media_exposure_seconds = float(
            checkpoint.get("media_exposure_seconds", 0.0)
        )
        self.steps = int(checkpoint.get("steps", 0))
        self.drives = checkpoint.get("drives")
        if self.drives is not None:
            self.drives = self.drives.to(self.device)
        if checkpoint.get("cpu_rng") is not None:
            torch.set_rng_state(checkpoint["cpu_rng"].cpu().to(torch.uint8))
        if torch.cuda.is_available() and checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(
                [state.cpu().to(torch.uint8) for state in checkpoint["cuda_rng"]]
            )
