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
        # Per-pixel camera-space ray offsets (constant); world dirs are built each frame.
        self._ray_u = (self._cols - self.width / 2) / self.focal
        self._ray_v = -(self._rows - self.height / 2) / self.focal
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
    def _body_spheres(self, kin: Dict[str, object], eye: np.ndarray) -> list:
        """Approximate the visible body as spheres along each bone (head excluded)."""
        skin = np.array([0.82, 0.63, 0.49], dtype=np.float32)
        cloth = np.array([0.24, 0.34, 0.55], dtype=np.float32)
        spheres: list = []

        def capsule(a: np.ndarray, b: np.ndarray, radius: float, color: np.ndarray, n: int) -> None:
            for i in range(n + 1):
                f = i / n
                spheres.append((a * (1.0 - f) + b * f, radius, color))

        capsule(kin["hip"], kin["shoulder"], 0.14, cloth, 5)  # torso
        for side in ("L", "R"):
            base, knee, foot = kin["legs"][side]
            capsule(base, knee, 0.09, cloth, 4)
            capsule(knee, foot, 0.07, cloth, 4)
            spheres.append((foot, 0.08, skin))
            sbase, elbow, hand = kin["arms"][side]
            capsule(sbase, elbow, 0.07, skin, 4)
            capsule(elbow, hand, 0.06, skin, 4)
            spheres.append((hand, 0.07, skin))

        # Drop anything hugging the camera (own neck/head) so it doesn't fill the view.
        return [(c.astype(np.float32), r, col) for c, r, col in spheres
                if np.linalg.norm(c - eye) > 0.32]

    def _raycast_room(self, eye: np.ndarray, d: np.ndarray):
        """Nearest hit on the enclosing box; returns (t, colour, inward-normal)."""
        wc = self.wc
        half = wc.room_size / 2.0
        inf = np.float32(1e9)
        ox, oy, oz = float(eye[0]), float(eye[1]), float(eye[2])
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]

        def axis_t(o, dd, lo, hi):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(dd > 0, (hi - o) / dd, (lo - o) / dd)
            return np.where(np.abs(dd) < 1e-8, inf, t)

        tx = axis_t(ox, dx, -half, half)
        ty = axis_t(oy, dy, 0.0, wc.room_height)
        tz = axis_t(oz, dz, -half, half)
        t = np.minimum(np.minimum(tx, ty), tz)

        face_x = (tx <= ty) & (tx <= tz)
        face_y = (ty < tx) & (ty <= tz)
        face_z = ~(face_x | face_y)

        normal = np.zeros(d.shape, dtype=np.float32)
        normal[..., 0] = np.where(face_x, -np.sign(dx), 0.0)
        normal[..., 1] = np.where(face_y, -np.sign(dy), 0.0)
        normal[..., 2] = np.where(face_z, -np.sign(dz), 0.0)

        color = np.empty(d.shape, dtype=np.float32)
        color[:] = np.array([0.66, 0.67, 0.72], dtype=np.float32)          # generic wall
        color[face_y & (dy < 0)] = np.array([0.46, 0.41, 0.35])            # floor
        color[face_y & (dy > 0)] = np.array([0.90, 0.90, 0.95])            # ceiling
        color[face_x & (dx > 0)] = np.array([0.74, 0.58, 0.54])            # +x wall
        color[face_x & (dx < 0)] = np.array([0.54, 0.68, 0.58])            # -x wall
        color[face_z & (dz > 0)] = np.array([0.56, 0.60, 0.74])            # +z wall
        color[face_z & (dz < 0)] = np.array([0.72, 0.66, 0.52])            # -z wall
        return t, color, normal

    def _raycast_body(self, eye: np.ndarray, d: np.ndarray, kin: Dict[str, object]):
        t_best = np.full(d.shape[:2], np.float32(1e9))
        color = np.zeros(d.shape, dtype=np.float32)
        normal = np.zeros(d.shape, dtype=np.float32)
        for center, radius, col in self._body_spheres(kin, eye):
            oc = eye - center
            b = (d * oc).sum(axis=-1)
            c = float(oc @ oc) - radius * radius
            disc = b * b - c
            sq = np.sqrt(np.maximum(disc, 0.0))
            t = -b - sq
            hit = (disc > 0.0) & (t > 0.05) & (t < t_best)
            if hit.any():
                t_best = np.where(hit, t, t_best)
                point = eye[None, None, :] + t[..., None] * d
                n = point - center[None, None, :]
                n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8)
                color = np.where(hit[..., None], col[None, None, :], color)
                normal = np.where(hit[..., None], n, normal)
        return t_best, color, normal

    def _render_eye(self) -> np.ndarray:
        kin = self._kinematics()
        eye, forward, right, up = self._eye_pose(kin)

        d = (
            forward[None, None, :]
            + self._ray_u[..., None] * right[None, None, :]
            + self._ray_v[..., None] * up[None, None, :]
        )
        d = d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-8)

        t_wall, wall_color, wall_normal = self._raycast_room(eye, d)
        t_body, body_color, body_normal = self._raycast_body(eye, d, kin)

        use_body = t_body < t_wall
        t = np.where(use_body, t_body, t_wall)
        base = np.where(use_body[..., None], body_color, wall_color)
        normal = np.where(use_body[..., None], body_normal, wall_normal)
        hit = eye[None, None, :] + t[..., None] * d

        # Diffuse lighting from a ceiling lamp + ambient fill.
        light = np.array([0.0, self.wc.room_height - 0.2, 0.0], dtype=np.float32)
        to_light = light[None, None, :] - hit
        dist = np.linalg.norm(to_light, axis=-1, keepdims=True) + 1e-8
        lambert = np.clip((normal * (to_light / dist)).sum(-1, keepdims=True), 0.0, 1.0)
        atten = 1.0 / (1.0 + 0.006 * dist * dist)
        intensity = self.wc.ambient_light + (1.0 - self.wc.ambient_light) * lambert * atten
        image = base * intensity

        # Floor grid lines for a sense of depth and motion.
        on_floor = hit[..., 1] < 0.05
        gx = np.abs(((hit[..., 0] + 0.5) % 1.0) - 0.5)
        gz = np.abs(((hit[..., 2] + 0.5) % 1.0) - 0.5)
        image[on_floor & ((gx < 0.025) | (gz < 0.025))] *= 0.55
        return np.clip(image, 0.0, 1.0).astype(np.float32)

    def _synth_audio(self) -> np.ndarray:
        samples = self.cfg.audio_samples
        t = np.arange(samples, dtype=np.float32) / self.cfg.sample_rate
        wave = np.zeros(samples, dtype=np.float32)
        if self.voice_vol > 1e-3:
            wave += self.voice_vol * np.sin(2 * math.pi * self.voice_freq * t)
        if self._teacher_active():
            tx, tz = self.wc.teacher_pos[0], self.wc.teacher_pos[2]
            distance = math.hypot(tx - self.torso_x, tz)
            attenuation = 1.0 / (1.0 + 0.15 * distance)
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
    def _physics(self, joint_cmd: np.ndarray, dt: float) -> None:
        """One physics substep: integrate joints, translate via the stance foot, hold upright."""
        wc = self.wc
        self.angles = np.clip(
            self.angles + joint_cmd * wc.joint_speed * dt, -wc.joint_limit, wc.joint_limit
        )
        kin = self._kinematics()
        stance_side, stance_y = None, math.inf
        for side in ("L", "R"):
            foot = kin["legs"][side][2]
            if foot[1] <= 0.03 and foot[1] < stance_y:
                stance_side, stance_y = side, foot[1]

        # No-slip stance foot: the planted foot stays put, so cycling the legs moves the torso.
        forward_speed = 0.0
        stance_rel_x = 0.0
        for side in ("L", "R"):
            rel_x = float(kin["legs"][side][2][0] - self.torso_x)
            if side == stance_side:
                shift = (rel_x - self._prev_rel_x[side]) * wc.traction
                self.torso_x -= shift
                forward_speed = -shift / dt
                stance_rel_x = rel_x
            self._prev_rel_x[side] = float(kin["legs"][side][2][0] - self.torso_x)
        self.torso_vx = 0.8 * self.torso_vx + 0.2 * forward_speed

        wall = wc.room_size / 2.0 - wc.wall_margin
        self.torso_x = float(np.clip(self.torso_x, -wall, wall))

        if stance_side is not None:
            self.torso_vy += (
                wc.support_stiffness * (wc.stand_height - self.torso_y)
                - wc.support_damping * self.torso_vy
            ) * dt
        else:
            self.torso_vy -= wc.gravity * dt
        self.torso_y = max(0.0, self.torso_y + self.torso_vy * dt)

        # Passive ankle stiffness holds it upright (no balance task); leg placement steers.
        self.pitch_vel += (
            wc.balance_gain * math.sin(self.pitch)
            - wc.ankle_stiffness * self.pitch
            - wc.balance_gain * 0.6 * stance_rel_x
        ) * dt
        self.pitch_vel *= 0.98
        self.pitch += self.pitch_vel * dt

    def step(self, motor: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, float]]:
        wc = self.wc
        dt = wc.world_seconds_per_step
        motor = np.clip(np.asarray(motor, dtype=np.float32), -1.0, 1.0)
        joint_cmd = motor[:NUM_JOINTS]
        self.voice_freq = wc.voice_min_hz + (motor[10] * 0.5 + 0.5) * (
            wc.voice_max_hz - wc.voice_min_hz
        )
        # Silence is the default; the being must actively drive the channel positive to speak.
        self.voice_vol = float(np.clip(motor[11], 0.0, 1.0))

        # Action repeat: hold the command over several substeps for bigger, learnable strides.
        for _ in range(max(1, wc.action_repeat)):
            self._physics(joint_cmd, dt)
        self._eye_frames.append(self._render_eye())
        self.step_index += 1

        # Only a real fall ends the episode; passive uprightness keeps it continuous.
        fell = self.torso_y < wc.fall_height or abs(self.pitch) > wc.pitch_limit
        done = fell

        # Walking-first reward: forward speed dominates; balance/energy are minor.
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

        objects = []
        sounds = []
        if self._teacher_active():
            tp = self.wc.teacher_pos
            sounds.append({"pos": [float(tp[0]), float(tp[1]), float(tp[2])],
                           "freq": float(self.wc.teacher_hz), "amp": 1.0})
        if self.voice_vol > 0.05:
            mouth = kin["shoulder"]
            sounds.append({"pos": [round(float(v), 3) for v in mouth],
                           "freq": round(float(self.voice_freq), 1),
                           "amp": round(float(self.voice_vol), 2)})

        eye, forward, _right, _up = self._eye_pose(kin)
        retina = self._eye_frames[-1]
        small = retina[::4, ::4]  # ~28x28 preview
        return {
            "room": {"size": float(self.wc.room_size), "height": float(self.wc.room_height)},
            "bones": bones,
            "objects": objects,
            "sounds": sounds,
            "teacher": {"pos": [float(v) for v in self.wc.teacher_pos[:3]],
                        "color": self.wc.teacher_pos[4],
                        "active": bool(self._teacher_active())},
            "camera": {"pos": [round(float(v), 3) for v in eye],
                       "dir": [round(float(v), 3) for v in forward]},
            "torso": {"x": round(float(self.torso_x), 3), "y": round(float(self.torso_y), 3),
                      "pitch": round(float(self.pitch), 3)},
            "eye": {"w": int(small.shape[1]), "h": int(small.shape[0]),
                    "px": (small * 255).astype(np.uint8).reshape(-1).tolist()},
        }
