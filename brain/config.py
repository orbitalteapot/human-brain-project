from __future__ import annotations

import dataclasses
import json
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Union


@dataclass
class Config:
    # Raw visual stream. No pretrained detector, classifier, or visual backbone is used.
    image_size: int = 112
    patch_size: int = 8
    video_frames: int = 8
    visual_mask_ratio: float = 0.25
    num_object_slots: int = 12
    slot_iterations: int = 3

    # Audio and transcript streams.
    sample_rate: int = 16_000
    window_seconds: float = 2.0
    text_tokens: int = 256

    sensor_dim: int = 16
    telemetry_dim: int = 8
    drive_dim: int = 3
    # Brain scale. Sized to make full use of a ~16 GB GPU with 8-bit optimizer +
    # gradient checkpointing (see the memory-saving flags below).
    model_dim: int = 1152
    memory_dim: int = 1536
    action_dim: int = 8
    # Continuous limb + vocal actuators the motor cortex drives in the 3D world.
    motor_dim: int = 12
    # Depth of each cortical area (number of transformer blocks).
    transformer_layers: int = 18       # prefrontal / global workspace
    frame_encoder_layers: int = 12     # per-frame visual cortex
    temporal_encoder_layers: int = 6   # visual temporal integration
    text_encoder_layers: int = 8       # language cortex (comprehension)
    language_production_layers: int = 8  # Broca's area (text generation)
    transformer_heads: int = 16
    dropout: float = 0.1

    # Memory-saving levers that let the brain scale on a fixed-VRAM GPU.
    gradient_checkpointing: bool = True
    use_8bit_optimizer: bool = True

    learning_rate: float = 1.5e-4
    weight_decay: float = 0.05
    contrastive_temperature: float = 0.07

    world_loss_weight: float = 1.0
    pixel_reconstruction_weight: float = 1.0
    slot_dynamics_weight: float = 0.5
    audiovisual_alignment_weight: float = 0.15
    speech_grounding_weight: float = 0.20
    speech_production_weight: float = 0.20
    memory_reconstruction_weight: float = 0.10
    mask_entropy_weight: float = 0.01
    slot_usage_weight: float = 0.005

    # Speech is initially ignored by the cognitive workspace and introduced gradually.
    speech_grounding_start_years: float = 1.0
    speech_grounding_ramp_years: float = 2.0

    years: float = 18.0
    developmental_seconds_per_step: float = 3600.0

    def __post_init__(self) -> None:
        if self.image_size % self.patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        if self.model_dim % self.transformer_heads != 0:
            raise ValueError("model_dim must be divisible by transformer_heads")

    @property
    def audio_samples(self) -> int:
        return int(self.sample_rate * self.window_seconds)

    @property
    def patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def patch_count(self) -> int:
        return self.patches_per_side**2

    @property
    def patch_pixels(self) -> int:
        return 3 * self.patch_size * self.patch_size

    @property
    def target_experience_seconds(self) -> float:
        return self.years * 365.2425 * 24.0 * 3600.0


def _coerce(field_type: type, value: str):
    if field_type is bool:
        return str(value).strip().lower() in {"1", "true", "yes", "on"}
    if field_type is int:
        return int(value)
    if field_type is float:
        return float(value)
    return value


def apply_overrides(cfg: Config, pairs: Optional[Sequence[str]]) -> Config:
    """Return a copy of ``cfg`` with ``key=value`` overrides applied (typed by field)."""
    if not pairs:
        return cfg
    hints = typing.get_type_hints(Config)
    changes = {}
    for item in pairs:
        key, sep, raw = item.partition("=")
        key = key.strip()
        if not sep or key not in hints:
            raise SystemExit(f"Unknown or malformed config override: {item!r}")
        changes[key] = _coerce(hints[key], raw)
    return dataclasses.replace(cfg, **changes)


def _sidecar(checkpoint: Union[str, Path]) -> Path:
    return Path(str(checkpoint) + ".config.json")


def write_config_sidecar(cfg: Config, checkpoint: Union[str, Path]) -> None:
    """Persist the exact architecture next to a checkpoint for reproducible resumes."""
    _sidecar(checkpoint).write_text(json.dumps(dataclasses.asdict(cfg), indent=2))


def read_config_sidecar(checkpoint: Union[str, Path]) -> Optional[Config]:
    """Load a Config saved beside a checkpoint, ignoring unknown fields; None if absent."""
    path = _sidecar(checkpoint)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    fields = {f.name for f in dataclasses.fields(Config)}
    return Config(**{k: v for k, v in data.items() if k in fields})
