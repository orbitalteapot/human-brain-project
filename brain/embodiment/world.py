"""A deliberately lightweight 3D world the being lives in.

No physics engine: the body is a jointed kinematic figure integrated with crude,
watchable dynamics. It gives the brain a first-person eye image (visual cortex),
a synthesized audio window (auditory cortex), proprioception (thalamus), and it
consumes continuous motor commands (motor cortex) driving ten joints and a voice.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Dict, Tuple

import numpy as np

from ..config import Config
from .config import WorldConfig

# Motor layout: 10 joints + voice pitch + voice volume.
JOINT_NAMES = (
    "left_hip",
    "left_knee",
    "right_hip",
    "right_knee",
    "left_shoulder",
    "left_elbow",
    "right_shoulder",
    "right_elbow",
    "head_yaw",
    "head_pitch",
)
NUM_JOINTS = len(JOINT_NAMES)


def _hex(color: str) -> np.ndarray:
    color = color.lstrip("#")
    return np.array([int(color[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float32) / 255.0


class World:
    def __init__(self, cfg: Config, world: WorldConfig | None = None):
        self.cfg = cfg
        self.wc = world or WorldConfig()
        if cfg.motor_dim != NUM_JOINTS + 2:
            raise ValueError(
                f"Config.motor_dim must be {NUM_JOINTS + 2} for this body, got {cfg.motor_dim}"
            )
        self.height = cfg.image_size
        self.width = cfg.image_size
        self.focal = self.width * 0.6
        grid = np.indices((self.height, self.width), dtype=np.float32)
        self._rows = grid[0]
        self._cols = grid[1]
        self._eye_frames: Deque[np.ndarray] = deque(maxlen=cfg.video_frames)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng()
        self.step_index = 0
        self.torso_x = 0.0
        self.torso_y = self.wc.stand_height
        self.torso_vx = 0.0
        self.torso_vy = 0.0
        self.pitch = float(rng.normal(0.0, 0.02))
        self.pitch_vel = 0.0
        self.angles = rng.normal(0.0, 0.05, size=NUM_JOINTS).astype(np.float32)
        self.voice_freq = self.wc.voice_min_hz
        self.voice_vol = 0.0
        self._prev_rel_x = {"L": 0.0, "R": 0.0}
        frame = self._render_eye()
        self._eye_frames.clear()
        for _ in range(self.cfg.video_frames):
            self._eye_frames.append(frame)
        return self.observation()

    def _teacher_active(self) -> bool:
        phase = self.step_index % self.wc.teacher_period_steps
        return phase < self.wc.teacher_on_steps

    # ----------------------------------------------------------- kinematics
    def _limb(self, base: np.ndarray, hip_angle: float, knee_angle: float,
              upper: float, lower: float) -> Tuple[np.ndarray, np.ndarray]:
        t1 = self.pitch + hip_angle
        joint = base + upper * np.array([math.sin(t1), -math.cos(t1), 0.0])
        t2 = t1 + knee_angle
        tip = joint + lower * np.array([math.sin(t2), -math.cos(t2), 0.0])
        return joint, tip

    def _kinematics(self) -> Dict[str, object]:
        wc = self.wc
        hip = np.array([self.torso_x, self.torso_y, 0.0])
        torso_dir = np.array([math.sin(self.pitch), math.cos(self.pitch), 0.0])
        shoulder = hip + wc.torso_length * torso_dir
        head_pitch = self.angles[9]
        head_tip = shoulder + wc.head_length * np.array(
            [math.sin(self.pitch + head_pitch), math.cos(self.pitch + head_pitch), 0.0]
        )

        legs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for side, sign, hi, ki in (("L", 1.0, 0, 1), ("R", -1.0, 2, 3)):
            base = hip + np.array([0.0, 0.0, sign * wc.hip_width / 2])
            knee, foot = self._limb(base, self.angles[hi], self.angles[ki],
                                    wc.thigh_length, wc.shin_length)
            legs[side] = (base, knee, foot)

        arms: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for side, sign, si, ei in (("L", 1.0, 4, 5), ("R", -1.0, 6, 7)):
            base = shoulder + np.array([0.0, 0.0, sign * wc.shoulder_width / 2])
            elbow, hand = self._limb(base, self.angles[si], self.angles[ei],
                                    wc.upper_arm_length, wc.fore_arm_length)
            arms[side] = (base, elbow, hand)

        return {"hip": hip, "shoulder": shoulder, "head": head_tip, "legs": legs, "arms": arms}

    def _eye_pose(self, kin: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        shoulder = kin["shoulder"]
        eye = shoulder + np.array([0.12, 0.15, 0.0])
        elev = -(self.pitch + float(self.angles[9]))
        yaw = float(self.angles[8])
        forward = np.array([
            math.cos(elev) * math.cos(yaw),
            math.sin(elev),
            math.cos(elev) * math.sin(yaw),
        ])
        forward /= np.linalg.norm(forward) + 1e-8
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
        right /= np.linalg.norm(right) + 1e-8
        up = np.cross(right, forward)
        return eye, forward, right, up

    # -------------------------------------------------------------- senses
    def _scene_spheres(self) -> list:
        spheres = [(np.array(p[:3], dtype=np.float32), float(p[3]), _hex(p[4]))
                   for p in self.wc.landmarks]
        tp = self.wc.teacher_pos
        spheres.append((np.array(tp[:3], dtype=np.float32), float(tp[3]), _hex(tp[4])))
        return spheres

    def _render_eye(self) -> np.ndarray:
        kin = self._kinematics()
        eye, forward, right, up = self._eye_pose(kin)
        image = np.empty((self.height, self.width, 3), dtype=np.float32)

        # Sky above the horizon, ground below it.
        horizon = self.height / 2 + self.focal * forward[1]
        vertical = self._rows / max(self.height - 1, 1)
        sky = np.stack([0.45 + 0.25 * vertical, 0.6 + 0.2 * vertical,
                        0.85 - 0.1 * vertical], axis=-1)
        ground = np.stack([0.25 + 0.1 * vertical, 0.35 + 0.15 * vertical,
                           0.2 + 0.05 * vertical], axis=-1)
        below = (self._rows >= horizon)[..., None]
        image[:] = np.where(below, ground, sky)

        # Painter's algorithm: draw spheres far to near.
        drawables = []
        for center, radius, color in self._scene_spheres():
            rel = center - eye
            depth = float(np.dot(rel, forward))
            if depth <= 0.1:
                continue
            px = self.width / 2 + self.focal * float(np.dot(rel, right)) / depth
            py = self.height / 2 - self.focal * float(np.dot(rel, up)) / depth
            r_px = self.focal * radius / depth
            drawables.append((depth, px, py, r_px, color))
        for _depth, px, py, r_px, color in sorted(drawables, key=lambda d: -d[0]):
            if r_px < 0.5:
                continue
            mask = (self._cols - px) ** 2 + (self._rows - py) ** 2 <= r_px ** 2
            shade = float(np.clip(1.2 - _depth * 0.03, 0.35, 1.0))
            image[mask] = color * shade
        return np.clip(image, 0.0, 1.0)

    def _synth_audio(self) -> np.ndarray:
        samples = self.cfg.audio_samples
        t = np.arange(samples, dtype=np.float32) / self.cfg.sample_rate
        wave = np.zeros(samples, dtype=np.float32)
        if self.voice_vol > 1e-3:
            wave += self.voice_vol * np.sin(2 * math.pi * self.voice_freq * t)
        if self._teacher_active():
            distance = abs(self.wc.teacher_pos[0] - self.torso_x)
            attenuation = 1.0 / (1.0 + 0.3 * distance)
            wave += attenuation * np.sin(2 * math.pi * self.wc.teacher_hz * t)
        return np.clip(wave, -1.0, 1.0)

    def _sensors(self) -> np.ndarray:
        kin = self._kinematics()
        left_contact = float(kin["legs"]["L"][2][1] <= 0.03)
        right_contact = float(kin["legs"]["R"][2][1] <= 0.03)
        values = list(self.angles / self.wc.joint_limit)
        values += [
            self.pitch,
            (self.torso_y - self.wc.stand_height) / self.wc.stand_height,
            float(np.clip(self.torso_vx, -2.0, 2.0)),
            left_contact,
            right_contact,
            self.voice_vol,
        ]
        sensors = np.zeros(self.cfg.sensor_dim, dtype=np.float32)
        take = min(self.cfg.sensor_dim, len(values))
        sensors[:take] = np.array(values[:take], dtype=np.float32)
        return sensors

    def observation(self) -> Dict[str, np.ndarray]:
        video = np.stack(list(self._eye_frames), axis=0).transpose(0, 3, 1, 2)
        return {
            "video": video.astype(np.float32),
            "audio": self._synth_audio(),
            "sensors": self._sensors(),
        }

    # ----------------------------------------------------------------- step
    def step(self, motor: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, float]]:
        wc = self.wc
        dt = wc.world_seconds_per_step
        motor = np.clip(np.asarray(motor, dtype=np.float32), -1.0, 1.0)
        joint_cmd = motor[:NUM_JOINTS]
        self.angles = np.clip(
            self.angles + joint_cmd * wc.joint_speed * dt, -wc.joint_limit, wc.joint_limit
        )
        self.voice_freq = wc.voice_min_hz + (motor[10] * 0.5 + 0.5) * (
            wc.voice_max_hz - wc.voice_min_hz
        )
        self.voice_vol = float(np.clip(motor[11] * 0.5 + 0.5, 0.0, 1.0))

        kin = self._kinematics()
        contacts = {}
        stance_side, stance_y = None, math.inf
        for side in ("L", "R"):
            foot = kin["legs"][side][2]
            on_ground = foot[1] <= 0.03
            contacts[side] = on_ground
            if on_ground and foot[1] < stance_y:
                stance_side, stance_y = side, foot[1]

        # Locomotion via a no-slip stance foot: the planted foot stays put, so
        # cycling the legs translates the torso.
        forward_speed = 0.0
        stance_rel_x = 0.0
        for side in ("L", "R"):
            rel_x = float(kin["legs"][side][2][0] - self.torso_x)
            if side == stance_side:
                delta = rel_x - self._prev_rel_x[side]
                shift = delta * wc.traction
                self.torso_x -= shift
                forward_speed = -shift / dt
                stance_rel_x = rel_x
            self._prev_rel_x[side] = float(kin["legs"][side][2][0] - self.torso_x)
        self.torso_vx = 0.8 * self.torso_vx + 0.2 * forward_speed

        # Vertical support / falling.
        if stance_side is not None:
            self.torso_vy += (
                wc.support_stiffness * (wc.stand_height - self.torso_y)
                - wc.support_damping * self.torso_vy
            ) * dt
        else:
            self.torso_vy -= wc.gravity * dt
        self.torso_y = max(0.0, self.torso_y + self.torso_vy * dt)

        # Balance: gravity tips the torso; keeping the stance foot under the body
        # provides a restoring torque.
        self.pitch_vel += (
            wc.balance_gain * math.sin(self.pitch)
            - wc.balance_gain * 0.6 * stance_rel_x
        ) * dt
        self.pitch_vel *= 0.98
        self.pitch += self.pitch_vel * dt

        self._eye_frames.append(self._render_eye())
        self.step_index += 1

        fell = self.torso_y < wc.fall_height or abs(self.pitch) > wc.pitch_limit
        timeout = self.step_index >= wc.max_episode_steps
        done = fell or timeout

        upright = math.exp(-(self.pitch ** 2) / 0.2)
        reward = (
            wc.forward_weight * float(np.clip(self.torso_vx, -2.0, 2.0))
            + wc.upright_weight * upright
            + wc.alive_bonus
            - wc.height_weight * (self.torso_y - wc.stand_height) ** 2
            - wc.energy_weight * float(np.sum(motor ** 2))
        )
        imitation = 0.0
        if self._teacher_active() and self.voice_vol > 0.2:
            df = abs(self.voice_freq - wc.teacher_hz) / (wc.voice_max_hz - wc.voice_min_hz)
            imitation = wc.imitation_weight * math.exp(-3.0 * df) * self.voice_vol
            reward += imitation
        if fell:
            reward -= wc.fall_penalty

        info = {
            "vx": float(self.torso_vx),
            "pitch": float(self.pitch),
            "upright": float(upright),
            "torso_y": float(self.torso_y),
            "voice_freq": float(self.voice_freq),
            "voice_vol": float(self.voice_vol),
            "imitation": float(imitation),
            "teacher": float(self._teacher_active()),
            "fell": float(fell),
        }
        return self.observation(), float(reward), bool(done), info

    # ------------------------------------------------------------------ viz
    def state(self) -> Dict[str, object]:
        kin = self._kinematics()

        def seg(a: np.ndarray, b: np.ndarray, color: str) -> Dict[str, object]:
            return {"a": [round(float(v), 3) for v in a], "b": [round(float(v), 3) for v in b], "color": color}

        bones = [seg(kin["hip"], kin["shoulder"], "#d9d2c5"),
                 seg(kin["shoulder"], kin["head"], "#e8c8a0")]
        for side in ("L", "R"):
            base, knee, foot = kin["legs"][side]
            bones.append(seg(base, knee, "#b7a98f"))
            bones.append(seg(knee, foot, "#b7a98f"))
            sbase, elbow, hand = kin["arms"][side]
            bones.append(seg(sbase, elbow, "#c9bda3"))
            bones.append(seg(elbow, hand, "#c9bda3"))

        objects = [{"pos": list(p[:3]), "r": p[3], "color": p[4]} for p in self.wc.landmarks]
        sounds = []
        if self._teacher_active():
            tp = self.wc.teacher_pos
            sounds.append({"pos": list(tp[:3]), "freq": self.wc.teacher_hz, "amp": 1.0})
        if self.voice_vol > 0.05:
            eye = kin["shoulder"]
            sounds.append({"pos": [round(float(v), 3) for v in eye],
                           "freq": round(self.voice_freq, 1), "amp": round(self.voice_vol, 2)})

        eye, forward, _right, _up = self._eye_pose(kin)
        retina = self._eye_frames[-1]
        small = retina[::4, ::4]  # ~28x28 preview
        return {
            "bones": bones,
            "objects": objects,
            "sounds": sounds,
            "teacher": {"pos": list(self.wc.teacher_pos[:3]),
                        "color": self.wc.teacher_pos[4],
                        "active": self._teacher_active()},
            "camera": {"pos": [round(float(v), 3) for v in eye],
                       "dir": [round(float(v), 3) for v in forward]},
            "torso": {"x": round(self.torso_x, 3), "y": round(self.torso_y, 3),
                      "pitch": round(self.pitch, 3)},
            "eye": {"w": small.shape[1], "h": small.shape[0],
                    "px": (small * 255).astype(np.uint8).reshape(-1).tolist()},
        }
