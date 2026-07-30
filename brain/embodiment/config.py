"""Tunable constants for the lightweight embodied world."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class WorldConfig:
    # Simulation cadence.
    world_seconds_per_step: float = 0.05
    max_episode_steps: int = 400

    # Body geometry (metres).
    torso_length: float = 0.5
    head_length: float = 0.25
    thigh_length: float = 0.45
    shin_length: float = 0.45
    upper_arm_length: float = 0.35
    fore_arm_length: float = 0.35
    hip_width: float = 0.18
    shoulder_width: float = 0.22

    joint_speed: float = 3.0          # rad/s at full actuation
    joint_limit: float = 1.6          # rad, symmetric
    stand_height: float = 0.9         # target hip height when upright
    fall_height: float = 0.35         # hip height below which the being has collapsed
    pitch_limit: float = 1.0          # rad lean before it is considered fallen

    # Crude physics gains (tuned for watchability, not realism).
    gravity: float = 9.8
    balance_gain: float = 6.0
    support_stiffness: float = 40.0
    support_damping: float = 6.0
    traction: float = 0.9
    drag: float = 1.5

    # Voice.
    voice_min_hz: float = 80.0
    voice_max_hz: float = 400.0

    # Reward shaping.
    forward_weight: float = 1.0
    upright_weight: float = 0.6
    alive_bonus: float = 0.05
    height_weight: float = 0.3
    energy_weight: float = 0.01
    imitation_weight: float = 0.8
    fall_penalty: float = 1.0
    curiosity_weight: float = 0.2

    # Landmarks the eye can see (x, y, z, radius, hex-colour).
    landmarks: List[tuple] = field(
        default_factory=lambda: [
            (6.0, 0.6, 0.0, 0.6, "#e0533a"),
            (10.0, 1.0, -2.0, 1.0, "#3a7be0"),
            (14.0, 0.8, 2.5, 0.8, "#4bcf7a"),
            (3.0, 0.4, 3.0, 0.4, "#d8b33a"),
        ]
    )

    # Teacher that periodically emits a target tone for vocal imitation.
    teacher_pos: tuple = (2.5, 1.2, -1.5, 0.5, "#c86be0")
    teacher_hz: float = 220.0
    teacher_period_steps: int = 120
    teacher_on_steps: int = 60
