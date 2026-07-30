"""Tunable constants for the lightweight embodied world."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class WorldConfig:
    # Simulation cadence.
    world_seconds_per_step: float = 0.05
    max_episode_steps: int = 400
    action_repeat: int = 4            # physics substeps per decision (bigger strides, faster learning)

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
    ankle_stiffness: float = 8.0      # passive uprightness so it stands by default
    support_stiffness: float = 40.0
    support_damping: float = 6.0
    traction: float = 0.9
    drag: float = 1.5

    # Voice.
    voice_min_hz: float = 80.0
    voice_max_hz: float = 400.0

    # Enclosure: a lit box the being lives in (metres). Floor at y=0, ceiling light.
    room_size: float = 50.0           # floor is room_size × room_size, centred at origin
    room_height: float = 6.0
    wall_margin: float = 1.0          # keep the body this far from the walls
    ambient_light: float = 0.35       # base brightness so nothing is fully black

    # Reward shaping — walking is the only real reward, so standing still scores ~0
    # and the being is pushed to move (balance is passive, not a task).
    forward_weight: float = 3.0
    upright_weight: float = 0.0
    alive_bonus: float = 0.0
    height_weight: float = 0.05
    energy_weight: float = 0.0005
    imitation_weight: float = 0.8
    fall_penalty: float = 1.0
    curiosity_weight: float = 0.2

    # A speaker on a wall that periodically emits a target tone for vocal imitation.
    teacher_pos: tuple = (0.0, 1.5, -24.0, 0.4, "#c86be0")
    teacher_hz: float = 220.0
    teacher_period_steps: int = 120
    teacher_on_steps: int = 60

