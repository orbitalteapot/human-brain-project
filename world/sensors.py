"""A body's senses as a real robot has them: what each sensor is, and how it errs.

A body spec (``world/bodies/*.json``) may carry a ``sensors`` section; this file defines
that section, its defaults, and the models both worlds use to make every sense carry
the noise a real sensor would. Three sets of defaults:

* ``ideal`` — what both worlds did before (API 1-2): a perfect pinhole eye, exact
  depth, no reverberation, no battery, no motors. The default when nothing is chosen,
  so every earlier run, test and checkpoint behaves exactly as it did.
* ``current`` — the body the being has now (a 1.7 m humanoid with a square 90-degree
  eye), given the sensors a hobby robot of that shape would have: a consumer camera
  with an active-stereo depth module, two microphones, a small speaker, a battery.
* ``optimus_like`` — a humanoid like Tesla's Optimus: what Tesla has said, and
  estimates (marked) where it has said nothing. ``docs/senses.md`` cites both.

The models (pure numpy, deterministic per seed):

* ``CameraModel`` — lens distortion and vignetting, auto-exposure that lags, exposure
  time and analog gain (a dark room is a noisy, blurred one), motion blur when the head
  turns fast, photon and read noise, white balance that drifts and corrects slowly,
  gamma and 8-bit quantization. ``project`` maps a direction to the pixel it lands on,
  through the same lens.
* ``DepthModel`` — a depth image aligned with the colour frame: noise that grows with
  distance (linearly and quadratically for active sensors; with the square of distance
  for stereo), holes at depth edges, on dark, shiny (saturated, mirrors) and
  transparent (glass) surfaces, on textureless surfaces for passive stereo, random
  dropouts, and a minimum and maximum range. Encoded as uint16 millimetres, 0 = none.
* ``acoustics`` — reverberation from the room's size and absorption (Sabine), distance
  and wall attenuation, the detour through an open door (later and quieter), a home's
  noise floor and the robot's own motor and fan noise: ``heard_sound``.
* touch — impact force from speed, body part stiffness and moving mass (the
  ISO/TS 15066 body model), grip force from mass and friction, and the force at which
  contact turns from touch into pain, per body part.
* ``RobotBody`` — a battery that drains with walking, carrying and acting and charges at
  the charger; actuator temperatures that rise with exertion and fall with rest; faults
  (an overheated limb, a fall). ``feel`` maps them onto the interoceptive channels the
  brain already has: energy (battery), warmth (and pain when too hot), health.

The realistic world (Godot) reads the same numbers from ``world/realistic/data/
sensors.json``, written by ``python -m world.sensors --write-godot`` (a test checks it
is current) or sent in full with a join.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SPEC_VERSION = 1
SPEED_OF_SOUND = 343.0                 # m/s at 20 C
GRAVITY = 9.81
#: The realistic world's copy of the defaults (``--write-godot``).
GODOT_FILE = Path(__file__).resolve().parent / "realistic" / "data" / "sensors.json"
#: Depth on the wire: little-endian uint16 millimetres, row-major, top row first;
#: 0 means "no reading" (a hole, out of range). Aligned pixel for pixel with the view.
DEPTH_ENCODING = "uint16le_mm"


# ======================================================================== the spec ==
@dataclass
class CameraSpec:
    """One head camera. Angles in degrees, times in seconds. The view a being gets is
    square (``view_size``), cut from the middle of the sensor: its field of view is the
    sensor's narrower one (``square_fov``)."""

    width: int = 224
    height: int = 224
    hfov_deg: float = 90.0             # horizontal field of view of the whole sensor
    k1: float = 0.0                    # Brown-Conrady radial distortion (normalized coords)
    k2: float = 0.0
    vignetting: float = 0.0            # fall-off of light at the corners (0..1)
    fps: float = 5.0
    exposure_min_s: float = 1e-4
    exposure_max_s: float = 1.0 / 30.0
    exposure_ref_s: float = 0.01       # the exposure at which the world's render is "right"
    max_gain: float = 1.0              # analog gain beyond the longest exposure
    ae_target: float = 0.45            # mean sRGB level auto-exposure aims for
    ae_time_constant_s: float = 0.0    # 0: exposure is always right (no lag)
    full_well_e: float = 0.0           # electrons at saturation; 0: no photon noise
    read_noise_e: float = 0.0
    awb_time_constant_s: float = 0.0   # 0: no white balance model (colours as rendered)
    awb_drift: float = 0.0             # random walk of the residual balance, per sqrt(s)
    motion_blur: bool = False
    stereo_baseline_m: float = 0.0     # distance between two cameras (0: one camera)
    height_m: float = 1.6              # above the floor when standing (estimate for a body)

    @property
    def ideal(self) -> bool:
        """Whether the camera is a perfect pinhole: no distortion, vignetting, auto-exposure
        lag, noise, white balance model or motion blur."""
        return (self.k1 == 0.0 and self.k2 == 0.0 and self.vignetting == 0.0
                and self.ae_time_constant_s == 0.0 and self.full_well_e == 0.0
                and self.read_noise_e == 0.0 and self.awb_time_constant_s == 0.0
                and not self.motion_blur)

    @property
    def native_focal_px(self) -> float:
        """The sensor's focal length in its own pixels (stereo matching works at this)."""
        return (self.width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)

    @property
    def square_fov(self) -> float:
        """The field of view (radians) of the square view cut from the sensor."""
        half = math.radians(self.hfov_deg) / 2.0
        vertical = math.atan(math.tan(half) * self.height / max(self.width, 1))
        return 2.0 * min(half, vertical)


@dataclass
class DepthSpec:
    """A depth image aligned with the colour frame. ``mode``: ``none`` (no depth sense),
    ``ideal`` (exact, the old worlds' depth buffer), ``active`` (a projector: structured
    light, active stereo or time of flight) or ``stereo`` (estimated from two cameras,
    no projector: what a body with cameras only can have)."""

    mode: str = "ideal"
    min_m: float = 0.0
    max_m: float = 25.0
    sigma_m: float = 0.0               # noise standard deviation: sigma_m
    sigma_rel: float = 0.0             #   + sigma_rel * z
    sigma_quad: float = 0.0            #   + sigma_quad * z^2       (active sensors)
    disparity_sigma_px: float = 0.0    # stereo: matching noise, pixels (sigma = z^2 s / f b)
    edge_threshold: float = 0.0        # relative depth jump to a neighbour that is an edge
    edge_holes: float = 0.0            # chance an edge pixel has no reading
    dark_threshold: float = 0.0        # luminance below which readings start to fail
    dark_holes: float = 0.0            # chance at black
    shiny_holes: float = 0.0           # saturated highlights and mirrors
    transparent_holes: float = 0.0     # glass (otherwise it reads what is behind)
    texture_threshold: float = 0.0     # stereo: local contrast below which matching fails
    texture_holes: float = 0.0
    dropout: float = 0.0               # anywhere, at random

    def sigma(self, z: np.ndarray, focal_px: float = 0.0, baseline_m: float = 0.0) -> np.ndarray:
        """Noise standard deviation (metres) at depth ``z`` (metres)."""
        z = np.asarray(z, dtype=np.float64)
        s = self.sigma_m + self.sigma_rel * z + self.sigma_quad * z * z
        if self.mode == "stereo" and self.disparity_sigma_px > 0 and focal_px > 0 and baseline_m > 0:
            s = s + z * z * self.disparity_sigma_px / (focal_px * baseline_m)
        return s


@dataclass
class HearingSpec:
    """Microphones in the head, and the acoustics of a home. Levels in dB SPL (A)."""

    microphones: int = 1
    spacing_m: float = 0.0
    rate: int = 16000
    acoustics: bool = False            # False: sound arrives as sent (the old worlds)
    voice_db: float = 60.0             # conversational speech, 1 m (ANSI S3.5 "normal")
    noise_floor_db: float = 0.0        # a quiet home
    self_noise_db: float = 0.0         # the microphones' own noise (equivalent input)
    motor_noise_db: float = 0.0        # its actuators at a full walk, at its own ears
    fan_noise_db: float = 0.0          # cooling, when warm
    wall_loss_db: float = 35.0         # an interior partition
    door_loss_db: float = 20.0         # a closed interior door
    window_loss_db: float = 28.0       # a closed window
    absorption: float = 0.25           # mean absorption of a furnished room's surfaces
    room_height_m: float = 2.6
    outdoor_rt60_s: float = 0.05


@dataclass
class SpeakerSpec:
    """Its voice: where it comes from and how loud."""

    level_db: float = 60.0             # its speech at 1 m
    mouth_drop_m: float = 0.1          # below the eyes
    mic_distance_m: float = 0.0        # its own voice to its own microphones


@dataclass
class TouchSpec:
    """Contact, and when it hurts. Forces in newtons. ``pain_n``: per body part, the
    quasi-static force at which contact begins to hurt (ISO/TS 15066's body model, as
    commonly reproduced; a transient impact may reach ``transient_factor`` times it)."""

    enabled: bool = False              # False: bumps hurt as the old worlds made them hurt
    detect_n: float = 0.5              # the lightest contact it feels
    pain_n: Dict[str, float] = field(default_factory=lambda: {
        "head": 130.0, "face": 65.0, "torso": 140.0, "back": 210.0, "arm": 150.0,
        "right_hand": 140.0, "left_hand": 140.0, "legs": 220.0, "seat": 1500.0})
    stiffness_n_per_mm: Dict[str, float] = field(default_factory=lambda: {
        "head": 150.0, "face": 75.0, "torso": 25.0, "back": 35.0, "arm": 30.0,
        "right_hand": 75.0, "left_hand": 75.0, "legs": 50.0, "seat": 10.0})
    transient_factor: float = 2.0
    moving_mass_kg: float = 20.0       # the part of its mass that meets an obstacle
    body_mass_kg: float = 60.0
    grip_max_n: float = 100.0
    friction: float = 0.5
    grip_safety: float = 2.0           # how much harder than the minimum it grips


@dataclass
class BatterySpec:
    """Power. ``capacity_wh`` 0: no battery (the body eats, as before). A body file with a
    battery (``world/bodies``) gives the capacity and the draw itself (``RobotBody``)."""

    capacity_wh: float = 0.0
    voltage: float = 0.0
    idle_w: float = 0.0                # standing, thinking, sensing
    sleep_w: float = 0.0               # asleep (sensors and computer idling)
    walk_w: float = 0.0                # extra at a full walk (1.4 m/s)
    carry_w_per_kg: float = 0.0        # extra while holding, per kg
    act_w: float = 0.0                 # extra while an arm is doing something
    charge_w: float = 0.0
    taper_from: float = 0.8            # charging slows above this charge
    low: float = 0.2                   # "your battery is low"
    shutdown: float = 0.02             # below this it stops
    dock_m: float = 0.8                # how near the charger's centre it must stand


@dataclass
class ThermalPart:
    """One group of actuators as a first-order thermal mass."""

    heat_fraction: float = 0.25        # of the power it draws, the part that becomes heat
    resistance_k_per_w: float = 0.5    # to the air
    capacity_j_per_k: float = 1800.0


@dataclass
class ThermalSpec:
    """The actuators' heat: off (``enabled`` False) unless a set of sensors models it. Each
    part (``ThermalPart``) warms with its work and cools to the air, which is ``ambient_c`` at
    the world's warmth 0.5 and ``ambient_per_warmth_c`` more for each unit of it; past
    ``warm_c`` the body feels warm, past ``pain_c`` it hurts, and past ``fault_c`` the part
    overheats (a fault, its work derated) until it cools below ``recover_c``."""

    enabled: bool = False
    ambient_c: float = 22.0            # a comfortable room (the world's warmth 0.5)
    ambient_per_warmth_c: float = 40.0  # degrees per unit of the world's warmth scale
    parts: Dict[str, ThermalPart] = field(default_factory=dict)
    warm_c: float = 50.0               # felt as warm
    pain_c: float = 70.0               # hurts
    fault_c: float = 85.0              # the part overheats: a fault, derated
    recover_c: float = 60.0            # a fault clears below this


@dataclass
class SensorSpec:
    """A body's whole set of sensors (one of ``SPECS`` by its ``name``, or a sensors section
    built on one), and where each figure comes from."""

    name: str = "ideal"
    camera: CameraSpec = field(default_factory=CameraSpec)
    depth: DepthSpec = field(default_factory=DepthSpec)
    hearing: HearingSpec = field(default_factory=HearingSpec)
    speaker: SpeakerSpec = field(default_factory=SpeakerSpec)
    touch: TouchSpec = field(default_factory=TouchSpec)
    battery: BatterySpec = field(default_factory=BatterySpec)
    thermal: ThermalSpec = field(default_factory=ThermalSpec)
    #: Where each number comes from: ``said`` (the maker said it), ``estimate``, or a
    #: citation key in ``docs/senses.md``.
    sources: Dict[str, str] = field(default_factory=dict)

    @property
    def ideal(self) -> bool:
        """Whether these are the ideal senses (the set named ``ideal``): both worlds as they
        were before API 3."""
        return self.name == "ideal"

    def to_dict(self) -> Dict[str, object]:
        """The spec as plain data (a join's or a body file's ``sensors``)."""
        return asdict(self)

    @staticmethod
    def from_dict(data: Dict[str, object]) -> "SensorSpec":
        """A spec from plain data (``to_dict``): what is not given is the dataclasses'
        default, and what this version does not know is ignored."""
        return _build(SensorSpec, data)


def _build(cls, data):
    """A dataclass from a (partial) dict, nested dataclasses included; unknown keys are
    ignored, so a newer spec file loads in an older world."""
    if not isinstance(data, dict):
        return data
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        sample = f.default_factory() if f.default_factory is not MISSING else f.default
        if is_dataclass(sample) and isinstance(value, dict):
            kwargs[f.name] = _build(type(sample), value)
        elif f.name == "parts" and isinstance(value, dict):
            kwargs[f.name] = {k: _build(ThermalPart, v) if isinstance(v, dict) else v for k, v in value.items()}
        else:
            kwargs[f.name] = copy.deepcopy(value)
    return cls(**kwargs)


def _merge(base: Dict[str, object], over: Dict[str, object]) -> Dict[str, object]:
    out = copy.deepcopy(base)
    for key, value in (over or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


# ===================================================================== the defaults ==
IDEAL = SensorSpec()

CURRENT = SensorSpec(
    name="current",
    camera=CameraSpec(width=640, height=640, hfov_deg=90.0, k1=-0.05, k2=0.0, vignetting=0.15,
                      fps=30.0, exposure_min_s=1e-4, exposure_max_s=1.0 / 30.0, exposure_ref_s=0.01,
                      max_gain=8.0, ae_target=0.45, ae_time_constant_s=0.5, full_well_e=6000.0,
                      read_noise_e=4.0, awb_time_constant_s=1.5, awb_drift=0.01, motion_blur=True,
                      stereo_baseline_m=0.0, height_m=1.6),
    depth=DepthSpec(mode="active", min_m=0.2, max_m=10.0, sigma_m=0.001, sigma_rel=0.001,
                    sigma_quad=0.0025, edge_threshold=0.05, edge_holes=0.6, dark_threshold=0.06,
                    dark_holes=0.5, shiny_holes=0.6, transparent_holes=0.7, dropout=0.005),
    hearing=HearingSpec(microphones=2, spacing_m=0.15, rate=16000, acoustics=True, voice_db=60.0,
                        noise_floor_db=35.0, self_noise_db=30.0, motor_noise_db=55.0,
                        fan_noise_db=35.0),
    speaker=SpeakerSpec(level_db=62.0, mouth_drop_m=0.1, mic_distance_m=0.1),
    touch=TouchSpec(enabled=True, moving_mass_kg=15.0, body_mass_kg=45.0, grip_max_n=60.0),
    battery=BatterySpec(capacity_wh=1000.0, voltage=48.0, idle_w=60.0, sleep_w=20.0, walk_w=300.0,
                        carry_w_per_kg=8.0, act_w=60.0, charge_w=500.0),
    thermal=ThermalSpec(enabled=True, parts={
        "legs": ThermalPart(heat_fraction=0.25, resistance_k_per_w=0.6, capacity_j_per_k=1500.0),
        "arms": ThermalPart(heat_fraction=0.3, resistance_k_per_w=1.5, capacity_j_per_k=700.0),
        "battery": ThermalPart(heat_fraction=0.03, resistance_k_per_w=0.8, capacity_j_per_k=6000.0)}),
    sources={"all": "estimate: a hobby humanoid of the current body's size with a consumer "
                    "camera and an active-stereo depth module (RealSense D435-class)"},
)

OPTIMUS_LIKE = SensorSpec(
    name="optimus_like",
    # Tesla says Optimus sees with cameras, as its cars do (no lidar; AI Day 2022). The
    # cars' HW3 cameras are 1280x960 (onsemi AR0136, 3.75 um pixels); HW4 ~5 MP. The head
    # cameras' optics are not published: field of view, distortion and noise are estimates.
    camera=CameraSpec(width=1280, height=960, hfov_deg=100.0, k1=-0.22, k2=0.05, vignetting=0.3,
                      fps=36.0, exposure_min_s=5e-5, exposure_max_s=1.0 / 36.0, exposure_ref_s=0.008,
                      max_gain=16.0, ae_target=0.42, ae_time_constant_s=0.6, full_well_e=9000.0,
                      read_noise_e=3.0, awb_time_constant_s=2.0, awb_drift=0.015, motion_blur=True,
                      stereo_baseline_m=0.065, height_m=1.62),
    # No depth sensor has been shown; with two head cameras, depth is estimated (stereo).
    depth=DepthSpec(mode="stereo", min_m=0.25, max_m=12.0, sigma_m=0.002, disparity_sigma_px=0.15,
                    edge_threshold=0.04, edge_holes=0.7, dark_threshold=0.05, dark_holes=0.8,
                    shiny_holes=0.7, transparent_holes=0.3, texture_threshold=0.012,
                    texture_holes=0.4, dropout=0.01),
    hearing=HearingSpec(microphones=4, spacing_m=0.12, rate=16000, acoustics=True, voice_db=60.0,
                        noise_floor_db=35.0, self_noise_db=29.0, motor_noise_db=58.0,
                        fan_noise_db=40.0),
    speaker=SpeakerSpec(level_db=65.0, mouth_drop_m=0.12, mic_distance_m=0.08),
    # Gen 1: 73 kg; Gen 2: 10 kg lighter (Tesla). Hands: 11 DoF, tactile sensing on every
    # finger (Gen 2); grip force not published (estimate).
    touch=TouchSpec(enabled=True, moving_mass_kg=25.0, body_mass_kg=63.0, grip_max_n=150.0),
    # 2.3 kWh, 52 V pack in the torso; ~100 W sitting idle, ~500 W walking briskly (Tesla,
    # AI Day 2022). Charging power and the rest: estimates.
    battery=BatterySpec(capacity_wh=2300.0, voltage=52.0, idle_w=100.0, sleep_w=40.0, walk_w=400.0,
                        carry_w_per_kg=10.0, act_w=120.0, charge_w=1000.0),
    thermal=ThermalSpec(enabled=True, parts={
        "legs": ThermalPart(heat_fraction=0.2, resistance_k_per_w=0.5, capacity_j_per_k=2000.0),
        "arms": ThermalPart(heat_fraction=0.25, resistance_k_per_w=1.2, capacity_j_per_k=900.0),
        "battery": ThermalPart(heat_fraction=0.03, resistance_k_per_w=0.5, capacity_j_per_k=9000.0)}),
    sources={
        "camera.width,height": "said (Tesla vehicle HW3 cameras, 1280x960; Optimus uses the "
                               "cars' camera-first vision)",
        "camera.hfov_deg,k1,k2,vignetting,noise": "estimate",
        "camera.stereo_baseline_m": "estimate (two head cameras reported, unconfirmed)",
        "depth.mode": "estimate: no depth sensor shown; stereo from the head cameras",
        "hearing": "estimate (microphones and speaker exist; no specifications published)",
        "touch.body_mass_kg": "said (Gen 1 73 kg, Gen 2 10 kg lighter)",
        "touch.pain_n": "ISO/TS 15066 body-region limits, as commonly reproduced",
        "battery.capacity_wh,voltage,idle_w,walk": "said (AI Day 2022: 2.3 kWh, 52 V, "
                                                   "~100 W idle, ~500 W brisk walk)",
        "battery.charge_w": "estimate",
        "thermal": "estimate",
    },
)

SPECS: Dict[str, SensorSpec] = {"ideal": IDEAL, "current": CURRENT, "optimus_like": OPTIMUS_LIKE}


def sensor_spec(value=None) -> SensorSpec:
    """The sensors of ``value``: None (ideal), a name (``ideal``, ``current``,
    ``optimus_like``), a ``SensorSpec``, a sensors section (a dict, optionally with
    ``base``: the named defaults it changes), or a whole body spec with a ``sensors``
    section (its ``name`` or ``sensors.base`` chooses the defaults)."""
    if value is None or value == "":
        return copy.deepcopy(IDEAL)
    if isinstance(value, SensorSpec):
        return value
    if isinstance(value, str):
        if value not in SPECS:
            raise ValueError(f"unknown sensors {value!r}; one of {sorted(SPECS)}")
        return copy.deepcopy(SPECS[value])
    if isinstance(value, dict):
        section = value.get("sensors", value) if isinstance(value.get("sensors"), dict) else value
        base = section.get("base") or section.get("name") or value.get("name") or "ideal"
        if base not in SPECS:
            base = "ideal"
        merged = _merge(SPECS[base].to_dict(), {k: v for k, v in section.items() if k != "base"})
        merged["name"] = section.get("name") or value.get("name") or base
        return SensorSpec.from_dict(merged)
    raise TypeError(f"cannot read sensors from {type(value).__name__}")


# ======================================================================= the camera ==
def to_linear(srgb: np.ndarray) -> np.ndarray:
    """sRGB values (0..1) to linear light, by the plain 2.2 power."""
    return np.power(np.clip(srgb, 0.0, 1.0), 2.2)


def to_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear light (0..1) to sRGB values, by the plain 1/2.2 power."""
    return np.power(np.clip(linear, 0.0, 1.0), 1.0 / 2.2)


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec. 709 luma of an ``[..., 3]`` array (same scale as its input)."""
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def distort(xu, yu, k1: float, k2: float):
    """Brown-Conrady radial distortion of normalized pinhole coordinates."""
    r2 = xu * xu + yu * yu
    scale = 1.0 + k1 * r2 + k2 * r2 * r2
    return xu * scale, yu * scale


def undistort_radius(rd, k1: float, k2: float, iterations: int = 12):
    """The undistorted radius whose distorted radius is ``rd`` (Newton's method)."""
    rd = np.asarray(rd, dtype=np.float64)
    r = rd.copy()
    for _ in range(iterations):
        r2 = r * r
        f = r * (1.0 + k1 * r2 + k2 * r2 * r2) - rd
        df = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2
        r = r - f / np.where(np.abs(df) < 1e-6, 1e-6, df)
    return r


class Lens:
    """The square view's geometry: where each output pixel looks (through the lens), and
    the wider pinhole render that covers it."""

    def __init__(self, spec: CameraSpec, size: int):
        self.spec, self.size = spec, int(size)
        half = spec.square_fov / 2.0
        edge_u = math.tan(half)
        self.edge_d = float(distort(edge_u, 0.0, spec.k1, spec.k2)[0])   # distorted half-width
        self.focal = (self.size / 2.0) / self.edge_d                     # output pixels per unit
        corner_u = float(undistort_radius(math.sqrt(2.0) * self.edge_d, spec.k1, spec.k2)) / math.sqrt(2.0)
        self.render_extent = max(edge_u, corner_u)                       # pinhole half-width needed
        self.margin = self.render_extent / edge_u
        self.render_fov = 2.0 * math.atan(self.render_extent)
        rendered = int(math.ceil(self.size * self.margin))
        self.render_size = rendered + (rendered % 2)
        self.render_focal = (self.render_size / 2.0) / self.render_extent
        self._map = None

    @property
    def identity(self) -> bool:
        """Whether the lens changes nothing: no distortion, and the render is the view's own
        size."""
        return self.spec.k1 == 0.0 and self.spec.k2 == 0.0 and self.render_size == self.size

    def source(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each output pixel: the render's (column, row) it shows, and the distorted
        radius relative to the corner (for vignetting)."""
        if self._map is None:
            n = self.size
            centre = (np.arange(n) + 0.5 - n / 2.0) / self.focal
            xd, yd = np.meshgrid(centre, -centre)                        # y up
            rd = np.hypot(xd, yd)
            ru = undistort_radius(rd, self.spec.k1, self.spec.k2)
            scale = np.where(rd > 1e-12, ru / np.maximum(rd, 1e-12), 1.0)
            xu, yu = xd * scale, yd * scale
            cols = xu * self.render_focal + self.render_size / 2.0 - 0.5
            rows = -yu * self.render_focal + self.render_size / 2.0 - 0.5
            self._map = (cols, rows, rd / (math.sqrt(2.0) * self.edge_d))
        return self._map

    def project(self, bearing, elevation):
        """The output pixel (column, row; floats, may be outside) a direction lands on:
        ``bearing`` left positive, ``elevation`` up positive, both from the optical axis."""
        bearing = np.asarray(bearing, dtype=np.float64)
        elevation = np.asarray(elevation, dtype=np.float64)
        cos_b = np.cos(bearing)
        ok = cos_b > 1e-3
        xu = np.where(ok, -np.tan(bearing), np.nan)
        yu = np.where(ok, np.tan(elevation) / np.where(ok, cos_b, 1.0), np.nan)
        xd, yd = distort(xu, yu, self.spec.k1, self.spec.k2)
        return (xd * self.focal + self.size / 2.0 - 0.5, -yd * self.focal + self.size / 2.0 - 0.5)

    def warp(self, image: np.ndarray, nearest: bool = False) -> np.ndarray:
        """The render (``render_size`` square) as the lens shows it (``size`` square)."""
        if self.identity:
            return image
        cols, rows, _ = self.source()
        if nearest:
            c = np.clip(np.rint(cols).astype(int), 0, image.shape[1] - 1)
            r = np.clip(np.rint(rows).astype(int), 0, image.shape[0] - 1)
            return image[r, c]
        c0 = np.clip(np.floor(cols).astype(int), 0, image.shape[1] - 2)
        r0 = np.clip(np.floor(rows).astype(int), 0, image.shape[0] - 2)
        fc = np.clip(cols - c0, 0.0, 1.0)
        fr = np.clip(rows - r0, 0.0, 1.0)
        if image.ndim == 3:
            fc, fr = fc[..., None], fr[..., None]
        img = image.astype(np.float64)
        top = img[r0, c0] * (1 - fc) + img[r0, c0 + 1] * fc
        bottom = img[r0 + 1, c0] * (1 - fc) + img[r0 + 1, c0 + 1] * fc
        return top * (1 - fr) + bottom * fr


def _box_blur(image: np.ndarray, length: float, axis: int) -> np.ndarray:
    """A box blur ``length`` pixels long along ``axis`` (fractional lengths blend)."""
    n = int(math.floor(length))
    if length < 1.0:
        return image
    frac = length - n
    padded = np.concatenate([np.take(image, [0] * (n + 1), axis=axis), image,
                             np.take(image, [-1] * (n + 1), axis=axis)], axis=axis)
    cumulative = np.cumsum(padded, axis=axis, dtype=np.float64)
    size = image.shape[axis]
    lo = (n + 1) - (n // 2) - 1
    idx_hi = np.arange(size) + lo + n
    idx_lo = np.arange(size) + lo - 1
    total = np.take(cumulative, idx_hi, axis=axis) - np.take(cumulative, np.maximum(idx_lo, 0), axis=axis)
    out = total / n
    if frac > 0.0:
        out = out * (n / (n + frac)) + np.take(padded, np.arange(size) + lo + n + 1, axis=axis) * (frac / (n + frac))
    return out


class CameraModel:
    """One head camera over time: ``apply`` takes the world's render (``render_size``
    square, at ``render_fov``) and returns what the sensor delivers (``size`` square).
    It keeps its exposure and white balance from frame to frame, as a camera does."""

    def __init__(self, spec: CameraSpec, size: int, seed: int = 0):
        self.spec = spec
        self.lens = Lens(spec, size)
        self.rng = np.random.default_rng(seed)
        self.exposure = 1.0                 # exposure time x gain, relative to exposure_ref
        self.gains = np.ones(3)             # white balance per channel
        self.drift = np.zeros(3)            # its residual error (log), a random walk
        self.last = {"exposure_s": spec.exposure_ref_s, "gain": 1.0, "blur_px": 0.0}

    @property
    def ideal(self) -> bool:
        """Whether the camera is a perfect pinhole (``CameraSpec.ideal``): its frames are the
        render as it is."""
        return self.spec.ideal

    def exposure_split(self) -> Tuple[float, float]:
        """(exposure time s, analog gain) for the current exposure."""
        s = self.spec
        want = self.exposure * s.exposure_ref_s
        time = min(max(want, s.exposure_min_s), s.exposure_max_s)
        return time, max(want / time, 1.0)

    def apply(self, render: np.ndarray, dt: float = 0.2, yaw_rate: float = 0.0,
              pitch_rate: float = 0.0) -> np.ndarray:
        """``render``: ``[R, R, 3]`` uint8 sRGB as the world drew it. Returns uint8."""
        if self.ideal:
            return self.lens.warp(render).astype(np.uint8) if not self.lens.identity else render
        s = self.spec
        linear = to_linear(render.astype(np.float64) / 255.0)
        linear = self.lens.warp(linear)
        cols, rows, radius = self.lens.source()
        if s.vignetting > 0.0:
            linear = linear * (1.0 - s.vignetting * np.clip(radius, 0.0, 1.0) ** 2)[..., None]
        time, gain = self.exposure_split()
        if s.motion_blur:
            bx = abs(yaw_rate) * time * self.lens.focal
            by = abs(pitch_rate) * time * self.lens.focal
            linear = _box_blur(_box_blur(linear, bx, axis=1), by, axis=0)
            self.last["blur_px"] = float(max(bx, by))
        balance = self.gains * np.exp(self.drift)
        signal = np.clip(linear * self.exposure * balance, 0.0, None)
        if s.full_well_e > 0.0:
            electrons = np.clip(signal / gain, 0.0, 1.0) * s.full_well_e
            sigma = np.sqrt(electrons + s.read_noise_e ** 2) / s.full_well_e * gain
            signal = signal + self.rng.normal(0.0, 1.0, signal.shape) * sigma
        out = np.clip(to_srgb(np.clip(signal, 0.0, 1.0)) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        self._adapt(linear, out, dt)
        self.last.update(exposure_s=time, gain=gain)
        return out

    def _adapt(self, linear: np.ndarray, out: np.ndarray, dt: float) -> None:
        """Move the camera's adaptation on by ``dt`` seconds after a frame: auto-exposure
        steps the exposure towards the one that brings the frame's mean luminance (``out``) to
        ``ae_target``, within the exposure and gain the camera has; white balance steps its
        gains towards a grey world (each channel's mean to green's, ``linear``), its residual
        error drifting as a random walk."""
        s = self.spec
        if s.ae_time_constant_s > 0.0:
            mean = float(luminance(out.astype(np.float64) / 255.0).mean())
            step = 1.0 - math.exp(-dt / s.ae_time_constant_s)
            low = s.exposure_min_s / s.exposure_ref_s
            high = s.exposure_max_s / s.exposure_ref_s * s.max_gain
            self.exposure = float(min(max(self.exposure * (s.ae_target / max(mean, 1e-3)) ** step, low), high))
        if s.awb_time_constant_s > 0.0:
            means = linear.reshape(-1, 3).mean(axis=0) + 1e-6
            target = np.clip(means[1] / means, 0.5, 2.0)
            step = 1.0 - math.exp(-dt / s.awb_time_constant_s)
            self.gains = self.gains + (target - self.gains) * step
            if s.awb_drift > 0.0:
                self.drift = np.clip(self.drift + self.rng.normal(0.0, s.awb_drift * math.sqrt(dt), 3), -0.15, 0.15)
                self.drift[1] = 0.0                     # green is the reference: only red and blue drift


# ======================================================================== depth ==
class DepthModel:
    """Depth as the sensor reports it, aligned with the colour frame of a ``CameraModel``
    (the same lens). ``apply`` takes the world's exact z-depth (metres along the optical
    axis, ``inf`` where nothing is) at the render's resolution and returns the sensor's
    reading at the output size (metres, 0 = no reading)."""

    def __init__(self, spec: DepthSpec, camera: CameraSpec, size: int, seed: int = 0):
        self.spec, self.camera = spec, camera
        self.lens = Lens(camera, size)
        self.rng = np.random.default_rng(seed + 7919)

    def apply(self, depth: np.ndarray, colour: Optional[np.ndarray] = None,
              glass: Optional[np.ndarray] = None, mirror: Optional[np.ndarray] = None) -> np.ndarray:
        """``depth``: render-sized z-depth; ``colour``: the delivered (output-sized) RGB
        it is aligned with; ``glass``/``mirror``: render-sized masks of pixels whose ray
        crossed window glass / met a mirror."""
        s = self.spec
        z = self.lens.warp(np.asarray(depth, dtype=np.float64), nearest=True)
        glass = None if glass is None else self.lens.warp(np.asarray(glass, dtype=bool), nearest=True)
        mirror = None if mirror is None else self.lens.warp(np.asarray(mirror, dtype=bool), nearest=True)
        finite = np.isfinite(z)
        if s.mode == "none":
            return np.zeros(z.shape, dtype=np.float32)
        valid = finite & (z >= s.min_m) & (z <= s.max_m) & (z > 0)
        if s.mode == "ideal":
            return np.where(valid, z, 0.0).astype(np.float32)
        zf = np.where(finite, z, 0.0)
        sigma = s.sigma(zf, self.camera.native_focal_px, self.camera.stereo_baseline_m)
        noisy = zf + self.rng.normal(0.0, 1.0, z.shape) * sigma
        p_none = np.full(z.shape, 1.0 - s.dropout)
        if s.edge_threshold > 0.0 and s.edge_holes > 0.0:
            jump = np.zeros(z.shape)
            big = np.where(finite, z, 1e3)
            for axis in (0, 1):
                for shift in (1, -1):
                    other = np.roll(big, shift, axis=axis)
                    jump = np.maximum(jump, np.abs(big - other) / np.maximum(np.minimum(big, other), 1e-3))
            p_none *= np.where(jump > s.edge_threshold, 1.0 - s.edge_holes, 1.0)
        if colour is not None:
            lum = luminance(colour.astype(np.float64) / 255.0)
            if s.dark_threshold > 0.0 and s.dark_holes > 0.0:
                dark = np.clip(1.0 - lum / s.dark_threshold, 0.0, 1.0)
                p_none *= 1.0 - s.dark_holes * dark
            if s.shiny_holes > 0.0:
                p_none *= np.where(lum >= 0.97, 1.0 - s.shiny_holes, 1.0)
            if s.mode == "stereo" and s.texture_threshold > 0.0 and s.texture_holes > 0.0:
                contrast = _local_std(lum, 2)
                p_none *= np.where(contrast < s.texture_threshold, 1.0 - s.texture_holes, 1.0)
        if mirror is not None and s.shiny_holes > 0.0:
            p_none *= np.where(mirror, 1.0 - s.shiny_holes, 1.0)
        if glass is not None and s.transparent_holes > 0.0:
            p_none *= np.where(glass, 1.0 - s.transparent_holes, 1.0)
        hole = self.rng.random(z.shape) >= p_none
        out = np.where(valid & ~hole, np.round(noisy * 1000.0) / 1000.0, 0.0)
        out = np.where((out >= s.min_m) & (out <= s.max_m), out, 0.0)
        return out.astype(np.float32)


def _local_std(image: np.ndarray, radius: int) -> np.ndarray:
    """Standard deviation over a (2r+1)^2 window, edges replicated."""
    k = 2 * radius + 1
    padded = np.pad(image, radius, mode="edge")
    c1 = np.cumsum(np.cumsum(np.pad(padded, ((1, 0), (1, 0))), 0), 1)
    c2 = np.cumsum(np.cumsum(np.pad(padded * padded, ((1, 0), (1, 0))), 0), 1)
    h, w = image.shape

    def window(c):
        return c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]

    n = float(k * k)
    mean = window(c1) / n
    return np.sqrt(np.maximum(window(c2) / n - mean * mean, 0.0))


def encode_depth(metres: np.ndarray) -> bytes:
    """Depth on the wire: uint16 millimetres, little-endian, 0 = no reading."""
    mm = np.clip(np.rint(np.nan_to_num(np.asarray(metres, dtype=np.float64), nan=0.0, posinf=0.0) * 1000.0),
                 0, 65535)
    return mm.astype("<u2").tobytes()


def decode_depth(data: bytes, size: int) -> np.ndarray:
    """``[size, size]`` metres (float32), 0 where there is no reading."""
    mm = np.frombuffer(bytes(data), dtype="<u2")[: size * size]
    return (mm.astype(np.float32) / 1000.0).reshape(size, size)


def range_from_depth(z: float, bearing: float, elevation: float) -> float:
    """The straight-line distance to a point whose z-depth (along the optical axis) is
    ``z``, seen at ``bearing``/``elevation`` from the axis."""
    xu, yu = math.tan(bearing), math.tan(elevation) / max(math.cos(bearing), 1e-3)
    return float(z) * math.sqrt(1.0 + xu * xu + yu * yu)


def optics(spec: SensorSpec) -> Dict[str, float]:
    """The calibration an observation carries (``Observation.camera``): what a brain
    needs to find a direction's pixel, and the depth sensor's range."""
    c, d = spec.camera, spec.depth
    return {"fov": round(c.square_fov, 6), "k1": c.k1, "k2": c.k2, "baseline": c.stereo_baseline_m,
            "depth_min": d.min_m, "depth_max": d.max_m}


def lens_of(camera: Dict[str, float], size: int) -> Lens:
    """A ``Lens`` from an observation's ``camera`` calibration (empty: the old 90-degree
    pinhole eye)."""
    fov = float(camera.get("fov", math.radians(90.0))) if camera else math.radians(90.0)
    spec = CameraSpec(width=size, height=size, hfov_deg=math.degrees(fov),
                      k1=float(camera.get("k1", 0.0)) if camera else 0.0,
                      k2=float(camera.get("k2", 0.0)) if camera else 0.0)
    return Lens(spec, size)


# ===================================================================== acoustics ==
def db_gain(db: float) -> float:
    """Decibels to an amplitude ratio."""
    return 10.0 ** (db / 20.0)


def room_volume_surface(rect: Sequence[float], height: float) -> Tuple[float, float]:
    """The volume (m³) and the surface (m²: floor, ceiling and walls) of a box-shaped room of
    ``rect`` and ``height``, for Sabine's reverberation time."""
    x0, y0, x1, y1 = rect
    w, d = abs(x1 - x0), abs(y1 - y0)
    return w * d * height, 2.0 * (w * d + w * height + d * height)


def rt60(rect: Optional[Sequence[float]], spec: HearingSpec) -> float:
    """Sabine's reverberation time of a room (seconds); outdoors almost none."""
    if rect is None:
        return spec.outdoor_rt60_s
    volume, surface = room_volume_surface(rect, spec.room_height_m)
    return 0.161 * volume / max(surface * spec.absorption, 1e-6)


def critical_distance(rect: Optional[Sequence[float]], spec: HearingSpec) -> float:
    """Where the direct sound and the room's reverberation are equally loud (metres)."""
    if rect is None:
        return 1e6
    volume, _ = room_volume_surface(rect, spec.room_height_m)
    return 0.057 * math.sqrt(volume / max(rt60(rect, spec), 1e-6))


def transmission_db(kinds: Iterable[str], spec: HearingSpec) -> float:
    """What the partitions a straight path crosses take away (dB)."""
    loss = {"wall": spec.wall_loss_db, "door": spec.door_loss_db, "window": spec.window_loss_db,
            "fence": 1.0}
    return float(sum(loss.get(k, spec.wall_loss_db) for k in kinds))


@dataclass
class Arrival:
    """One way a sound reaches the ears: how long the path is and what it loses beyond
    spreading (dB)."""

    path_m: float
    loss_db: float = 0.0

    @property
    def gain(self) -> float:
        """Amplitude relative to the source heard at 1 m."""
        return db_gain(-self.loss_db) / max(self.path_m, 0.1)

    @property
    def delay_s(self) -> float:
        """How long the sound takes along this path (seconds)."""
        return self.path_m / SPEED_OF_SOUND


def arrivals(distance: float, through_db: float, detour_m: Optional[float] = None,
             detour_db: float = 6.0) -> List[Arrival]:
    """The direct path (through whatever partitions it crosses), and the detour through
    an open door when the direct path is blocked (diffraction costs ``detour_db``)."""
    out = [Arrival(max(distance, 0.05), through_db)]
    if detour_m is not None and through_db > 0.0:
        out.append(Arrival(max(detour_m, distance), detour_db))
    return out


#: An interior door's opening (m^2): what lets one room's sound into the next.
DOOR_AREA = 0.9 * 2.1


def coupling(through_db: float, door_open: bool, listener_rect: Optional[Sequence[float]],
             spec: HearingSpec) -> float:
    """How much of the source room's reverberant field reaches the listener's room
    (amplitude): all of it in the same room; through an open door, the door's area over
    the listener room's absorption area (``sqrt(S_door / A)``); else what the partition
    lets through."""
    if through_db <= 0.0:
        return 1.0
    if door_open and listener_rect is not None:
        _, surface = room_volume_surface(listener_rect, spec.room_height_m)
        return float(min(math.sqrt(DOOR_AREA / max(surface * spec.absorption, 1e-6)), 1.0))
    return db_gain(-through_db)


def heard_sound(signal: np.ndarray, rate: int, paths: Sequence[Arrival], spec: HearingSpec, *,
                room_rt60: float = 0.5, critical_m: float = 1.5, coupling: float = 1.0,
                self_noise_db: float = 0.0, seed: int = 0) -> np.ndarray:
    """``signal`` (float, a voice as heard 1 m from its speaker) as the head's microphones
    hear it: every arrival delayed and attenuated, the listener's room's reverberation
    after the first (``coupling``: the share of the source room's reverberant field that
    reaches this room, ``coupling()``), the home's noise floor and its own noise
    (microphones, motors, fan) underneath — levels relative to ``spec.voice_db`` at 1 m.
    Longer than ``signal`` by the latest arrival and the tail."""
    signal = np.asarray(signal, dtype=np.float64)
    if not spec.acoustics or not paths:
        return signal.copy()
    rng = np.random.default_rng(seed)
    # The room's reverberation follows the sound that brought the energy in: the direct
    # sound in its own room, the way round through the door from the next one.
    carrier = max(paths, key=lambda p: p.gain)
    tail_s = 1.5 * max(room_rt60, 0.0)
    length = len(signal) + int(math.ceil((max(p.delay_s for p in paths) + tail_s) * rate)) + 1
    out = np.zeros(length)
    for p in paths:
        start = int(round(p.delay_s * rate))
        out[start:start + len(signal)] += signal * p.gain
    if room_rt60 > 0.06 and critical_m < 1e5:
        # The reverberant field: as loud everywhere in the room as the direct sound is at
        # the critical distance; it arrives after the first sound and dies away.
        level = coupling / max(critical_m, 0.1)
        n = int(tail_s * rate)
        t = np.arange(n) / rate
        ir = rng.normal(0.0, 1.0, n) * np.exp(-6.91 * t / room_rt60)
        ir *= level / max(math.sqrt(float((ir * ir).sum())), 1e-12)
        pre = int(round((carrier.delay_s + 0.005) * rate))
        wet = _fft_convolve(signal, ir)
        out[pre:pre + len(wet)] += wet[: max(0, length - pre)]
    rms = float(np.sqrt(np.mean(signal * signal))) if len(signal) else 0.0
    if rms > 0.0:
        floor = [spec.noise_floor_db, spec.self_noise_db, self_noise_db]
        power = sum(10.0 ** ((db - spec.voice_db) / 10.0) for db in floor if db > 0.0)
        if power > 0.0:
            out += rng.normal(0.0, 1.0, length) * rms * math.sqrt(power)
    return out


def _fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = len(a) + len(b) - 1
    size = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(a, size) * np.fft.rfft(b, size), size)[:n]


def own_noise_db(spec: HearingSpec, speed: float, warm: bool, acting: bool = False) -> float:
    """The level (dB at its own ears) of its own motors and fan right now."""
    parts = []
    walk = min(max(speed, 0.0) / 1.4, 1.5)
    if spec.motor_noise_db > 0.0 and (walk > 0.02 or acting):
        parts.append(spec.motor_noise_db + 20.0 * math.log10(max(walk, 0.3 if acting else 0.05)))
    if spec.fan_noise_db > 0.0 and warm:
        parts.append(spec.fan_noise_db)
    if not parts:
        return 0.0
    return 10.0 * math.log10(sum(10.0 ** (p / 10.0) for p in parts))


def world_loudness(db: float, spec: HearingSpec) -> float:
    """A level in dB SPL on the worlds' loudness scale (1.0: a voice at its source,
    1/(1+d) at d metres; a voice at 1 m is 0.5)."""
    return 0.5 * db_gain(db - spec.voice_db)


# ========================================================================= touch ==
#: Rough masses (kg) of the house's things, for the force of holding them.
MASSES = {"cup": 0.3, "apple": 0.2, "bread": 0.5, "ball": 0.4, "book": 0.6, "lamp": 1.5,
          "box": 0.8, "buttons": 0.05, "basket": 1.0, "radio": 1.2, "board": 0.8, "eggs": 0.7,
          "potatoes": 1.5, "charger": 3.0}


def mass_of(kind: str, size: float = 0.1) -> float:
    """A thing's mass (kg): ``MASSES`` for the house's kinds, else from its size at about 300
    kg/m³, between 50 g and 10 kg."""
    if kind in MASSES:
        return MASSES[kind]
    return float(min(max(300.0 * max(size, 0.02) ** 3, 0.05), 10.0))


def grip_force(mass_kg: float, spec: TouchSpec) -> float:
    """The force its fingers hold ``mass_kg`` with: twice the least that friction needs
    (two opposing fingers), at most its strongest grip."""
    need = mass_kg * GRAVITY / (2.0 * max(spec.friction, 0.05))
    return float(min(need * spec.grip_safety, spec.grip_max_n))


def impact_force(speed: float, part: str, spec: TouchSpec, mass_kg: Optional[float] = None) -> float:
    """Peak force (N) of a collision at ``speed`` (m/s): ``v * sqrt(k * m)``, the
    spring model of ISO/TS 15066 (k: the part's stiffness, m: the moving mass)."""
    k = spec.stiffness_n_per_mm.get(part, 25.0) * 1000.0
    m = spec.moving_mass_kg if mass_kg is None else mass_kg
    return float(max(speed, 0.0) * math.sqrt(k * m))


def pain_of(force: float, part: str, spec: TouchSpec, transient: bool = True) -> float:
    """The pain (0..0.8) a contact of ``force`` newtons on ``part`` causes: none below the
    part's limit (``pain_n``; ``transient_factor`` times it for an impact), then growing
    with the logarithm of how far over it is."""
    limit = spec.pain_n.get(part, 140.0) * (spec.transient_factor if transient else 1.0)
    if force < limit:
        return 0.0
    return float(min(0.05 + 0.12 * math.log2(force / limit), 0.8))


def felt_as(force: float, part: str, spec: TouchSpec, transient: bool = True) -> str:
    """``none``, ``touch`` or ``pain``: what a contact of ``force`` is felt as."""
    if force < spec.detect_n:
        return "none"
    return "pain" if pain_of(force, part, spec, transient) > 0.0 else "touch"


# ======================================================================= the body ==
#: What a body is doing, for its battery's draw (``world.bodies.ACTIVITIES``).
ACTIVITIES = ("asleep", "lying", "sitting", "standing", "manipulating", "walking")


class RobotBody:
    """A battery, actuator temperatures and faults, moved on in world time, and what they
    are felt as. One per being; the world calls ``update`` every tick.

    ``body``: the body it is in (a ``world.bodies.BodySpec``). When that body has a
    battery, it is the battery: its capacity, and its draw by what the body is doing
    (``BodySpec.watts(activity, carrying)``, the activity from ``Skills.activity``) — one
    battery model for the body file, both worlds and the bridge. Without one, the senses'
    own figures (``BatterySpec``: idle, walking by speed, carrying, acting) are used."""

    def __init__(self, spec: SensorSpec, soc: float = 0.8, body=None):
        self.spec = spec
        self.body = body if body is not None and getattr(body, "battery", None) else None
        self.soc = float(soc) if self.capacity_wh > 0 else 1.0
        self.charging = False
        ambient = spec.thermal.ambient_c
        self.temperatures: Dict[str, float] = {k: ambient for k in spec.thermal.parts} \
            if spec.thermal.enabled else {}
        self.faults: List[str] = []
        self.power_w = 0.0
        self._said_low = False
        self._shut_down = False

    @property
    def capacity_wh(self) -> float:
        """The battery's capacity: the body's own when it has one, else the sensors'."""
        if self.body is not None:
            return float(self.body.battery_wh)
        return float(self.spec.battery.capacity_wh)

    @property
    def has_battery(self) -> bool:
        """Whether it has a battery (a capacity above 0)."""
        return self.capacity_wh > 0.0

    @property
    def hottest(self) -> Tuple[str, float]:
        """The hottest part and its temperature (°C); ``("", ambient)`` without a thermal
        model."""
        if not self.temperatures:
            return "", self.spec.thermal.ambient_c
        part = max(self.temperatures, key=self.temperatures.get)
        return part, self.temperatures[part]

    def warm(self) -> bool:
        """Whether its hottest part is warm enough to be felt (``warm_c``)."""
        return bool(self.temperatures) and self.hottest[1] >= self.spec.thermal.warm_c

    def power(self, speed: float, carrying_kg: float, acting: bool, asleep: bool,
              activity: Optional[str] = None) -> Dict[str, float]:
        """Watts drawn now, by where they go (legs, arms, the rest). With a body that has a
        battery, by what it is doing (its file's ``battery.watts``): walking's extra over
        standing goes to the legs, manipulating's and carrying's to the arms."""
        if self.body is not None:
            if activity not in ACTIVITIES:
                activity = ("asleep" if asleep else "walking" if speed > 0.05
                            else "manipulating" if acting else "standing")
            carry = self.body.watts(activity, carrying_kg) - self.body.watts(activity)
            total = self.body.watts(activity)
            base = min(total, self.body.watts("standing")) if activity in ("walking", "manipulating") else total
            extra = max(total - base, 0.0)
            return {"legs": extra if activity == "walking" else 0.0,
                    "arms": (extra if activity == "manipulating" else 0.0) + carry, "base": base}
        b = self.spec.battery
        walk = min(max(speed, 0.0) / 1.4, 1.5)
        legs = b.walk_w * walk
        arms = b.carry_w_per_kg * carrying_kg + (b.act_w if acting else 0.0)
        base = b.sleep_w if asleep else b.idle_w
        return {"legs": legs, "arms": arms, "base": base}

    def update(self, seconds: float, *, speed: float, carrying_kg: float = 0.0, acting: bool = False,
               asleep: bool = False, surroundings: float = 0.5, docked: bool = False,
               activity: Optional[str] = None, air_c: Optional[float] = None) -> List[str]:
        """Move the battery and the temperatures on by ``seconds``; returns what it
        noticed happen (events). ``activity``: what the body is doing (``ACTIVITIES``),
        for a body whose battery is its file's. ``air_c``: the air's temperature when the
        world knows it (a winter garden, world/seasons.py); else the warmth it feels
        (``surroundings``) stands for it."""
        events: List[str] = []
        b, th = self.spec.battery, self.spec.thermal
        draw = self.power(speed, carrying_kg, acting, asleep, activity)
        self.power_w = sum(draw.values())
        charge_w = 0.0
        if self.has_battery:
            was = self.charging
            self.charging = bool(docked) and self.soc < 1.0
            if self.charging:
                taper = 1.0 if self.soc < b.taper_from else max((1.0 - self.soc) / max(1.0 - b.taper_from, 1e-6), 0.05)
                charge_w = b.charge_w * taper
            if self.charging and not was:
                events.append("you are charging")
            delta = (charge_w - self.power_w) * seconds / 3600.0 / self.capacity_wh
            before = self.soc
            self.soc = min(max(self.soc + delta, 0.0), 1.0)
            if before < 1.0 <= self.soc and docked:
                self.charging = False
                events.append("your battery is full")
            if self.soc <= b.low and not self._said_low and not self.charging:
                self._said_low = True
                events.append("your battery is low")
            if self.soc > b.low + 0.05:
                self._said_low = False
        if self.temperatures:
            ambient = float(air_c) if air_c is not None else \
                th.ambient_c + (surroundings - 0.5) * th.ambient_per_warmth_c
            heat = {"legs": draw["legs"], "arms": draw["arms"], "battery": self.power_w + charge_w}
            for part, model in th.parts.items():
                t = self.temperatures[part]
                watts = heat.get(part, 0.0) * model.heat_fraction
                tau = model.resistance_k_per_w * model.capacity_j_per_k
                steady = ambient + watts * model.resistance_k_per_w
                t = steady + (t - steady) * math.exp(-seconds / max(tau, 1e-6))
                self.temperatures[part] = t
                fault = f"{part} overheated"
                if t >= th.fault_c and fault not in self.faults:
                    self.faults.append(fault)
                    events.append(f"your {part} overheated")
                elif t <= th.recover_c and fault in self.faults:
                    self.faults.remove(fault)
                    events.append(f"your {part} cooled down")
        return events

    def fault(self, what: str) -> None:
        """A fault from outside (a fall): it lowers health once (``feel``)."""
        self.faults.append(what)

    def derated(self, part: str) -> bool:
        """Whether ``part`` is overheated: its work is derated until it cools."""
        return f"{part} overheated" in self.faults

    def feel(self, energy: float, warmth: float, pain: float, health: float, seconds: float
             ) -> Dict[str, float]:
        """The interoceptive channels given the body's state: energy is the battery's
        charge (a body with a battery is hungry for power, not food), warmth rises with
        hot actuators, heat beyond ``pain_c`` hurts, an overheated part harms health
        while it lasts, and each fall harms it once."""
        th = self.spec.thermal
        out = {"energy": energy, "warmth": warmth, "pain": pain, "health": health}
        if self.has_battery:
            out["energy"] = self.soc
        if self.temperatures:
            _, hot = self.hottest
            over = (hot - th.warm_c) / max(th.pain_c - th.warm_c, 1e-6)
            out["warmth"] = min(max(warmth + 0.35 * min(max(over, 0.0), 1.25), 0.0), 1.0)
            if hot > th.pain_c:
                out["pain"] = max(pain, min(0.7 * (hot - th.pain_c) / max(th.fault_c - th.pain_c, 1e-6), 0.8))
        hours = seconds / 3600.0
        overheated = sum(1 for f in self.faults if f.endswith("overheated"))
        damage = 0.3 * overheated * hours
        for f in [f for f in self.faults if not f.endswith("overheated")]:
            damage += 0.05                                   # a fall, once
            self.faults.remove(f)
        out["health"] = min(max(health - damage, 0.0), 1.0)
        return out

    def body_fields(self) -> Dict[str, object]:
        """The API 3 ``Body`` fields this body reports."""
        return {"battery": round(self.soc, 4), "charging": self.charging,
                "temperatures": {k: round(v, 2) for k, v in self.temperatures.items()},
                "faults": [f for f in self.faults if f.endswith("overheated")]}

    def state(self) -> Dict[str, object]:
        """The battery's charge, whether it is charging, the temperatures and the faults, as
        plain data."""
        return {"soc": self.soc, "charging": self.charging, "temperatures": dict(self.temperatures),
                "faults": list(self.faults)}


# ================================================================ a real robot ==
#: A driver's link names (``world/robot/driver.py``'s ``Contact.link``) as the touch
#: model's body parts.
LINK_PARTS = (("right_hand", "right_hand"), ("left_hand", "left_hand"), ("hand", "right_hand"),
              ("finger", "right_hand"), ("wrist", "arm"), ("forearm", "arm"), ("elbow", "arm"),
              ("arm", "arm"), ("shoulder", "arm"), ("head", "head"), ("face", "face"),
              ("neck", "head"), ("back", "back"), ("foot", "legs"), ("leg", "legs"), ("knee", "legs"),
              ("thigh", "legs"), ("shin", "legs"), ("hip", "legs"), ("bumper", "torso"),
              ("chest", "torso"), ("torso", "torso"), ("pelvis", "seat"), ("seat", "seat"))


def part_of(link: str) -> str:
    """The touch model's body part for a robot's link name (``torso`` if unknown)."""
    name = str(link).lower()
    for key, part in LINK_PARTS:
        if key in name:
            return part
    return "torso"


class Feeling:
    """A real robot's readings felt exactly as the worlds feel them, for a bridge to a
    body (``world/robot/``): one per body, ``feel`` every tick.

    * ``energy`` is the battery's charge;
    * ``warmth`` is the room's warmth (from ``ambient_c`` if measured, else neutral)
      raised by hot actuators as ``RobotBody.feel`` raises it, and heat past ``pain_c``
      hurts;
    * a contact hurts by the touch model (``pain_of``: the part's ISO/TS 15066 limit;
      a ``bump`` is transient, anything else steady); a grip on what it holds never
      hurts unless it is crushed past the hand's limit; pain decays as the worlds' does
      (90 s time constant);
    * an overheated part costs health while it lasts, any other fault (a fall) once.

    ``rest`` is not here: it is the need to sleep, the brain's own time awake, as in the
    worlds — not a motor's heat.
    """

    def __init__(self, spec: SensorSpec):
        self.spec = spec
        self.pain = 0.0
        self.health = 1.0
        self._faults: set = set()

    def feel(self, *, battery: float = 1.0, temperatures: Optional[Dict[str, float]] = None,
             contacts: Sequence[Tuple[str, float, str]] = (), faults: Sequence[str] = (),
             ambient_c: Optional[float] = None, seconds: float = 0.2) -> Dict[str, float]:
        """``contacts``: ``(link or part, newtons, kind)``. Returns the five channels."""
        th, touch = self.spec.thermal, self.spec.touch
        warmth = 0.5
        if ambient_c is not None:
            warmth = 0.5 + (float(ambient_c) - th.ambient_c) / max(th.ambient_per_warmth_c, 1e-6)
        self.pain *= math.exp(-seconds / 90.0)
        for link, force, kind in contacts:
            self.pain = max(self.pain, pain_of(float(force), part_of(link), touch, transient=kind == "bump"))
        temps = dict(temperatures or {})
        if temps:
            hot = max(temps.values())
            over = (hot - th.warm_c) / max(th.pain_c - th.warm_c, 1e-6)
            warmth += 0.35 * min(max(over, 0.0), 1.25)
            if hot > th.pain_c:
                self.pain = max(self.pain, min(0.7 * (hot - th.pain_c) / max(th.fault_c - th.pain_c, 1e-6), 0.8))
        hours = seconds / 3600.0
        for fault in faults:
            if fault.endswith("overheated") or "overheat" in fault or "hot" in fault:
                self.health -= 0.3 * hours
            elif fault not in self._faults:
                self.health -= 0.05
        self._faults = set(faults)
        self.health = min(max(self.health, 0.0), 1.0)
        return {"energy": round(min(max(float(battery), 0.0), 1.0), 4),
                "warmth": round(min(max(warmth, 0.0), 1.0), 4), "pain": round(min(self.pain, 1.0), 4),
                "health": round(self.health, 4)}


def depth_for_view(metres: np.ndarray, size: int) -> bytes:
    """A depth frame aligned with the colour frame (any size, metres, 0/NaN: none) as the
    contract's ``Observation.depth`` at a square ``size`` view cut from its middle: the
    same crop and scaling as the colour view, each pixel the nearest reading in its cell
    (depth is never averaged across an edge)."""
    z = np.nan_to_num(np.asarray(metres, dtype=np.float64), nan=0.0, posinf=0.0)
    h, w = z.shape
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    z = z[top:top + side, left:left + side]
    starts = np.minimum(np.linspace(0, side, size + 1).astype(int)[:-1], side - 1)
    big = np.where(z > 0, z, np.inf)
    cells = np.minimum.reduceat(np.minimum.reduceat(big, starts, axis=0), starts, axis=1)
    return encode_depth(np.where(np.isfinite(cells), cells, 0.0))


# ==================================================================== the command ==
def godot_data() -> Dict[str, object]:
    """What the realistic world reads: every named spec, as plain data."""
    return {"version": SPEC_VERSION, "about": "Written by python -m world.sensors --write-godot "
            "from world/sensors.py; do not edit by hand.", "depth_encoding": DEPTH_ENCODING,
            "specs": {name: spec.to_dict() for name, spec in SPECS.items()}}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: print a set of sensors as JSON, or (``--write-godot``) write the
    realistic world's copy of the defaults."""
    import argparse

    parser = argparse.ArgumentParser(description="A body's sensors: show a spec, or write the "
                                                 "realistic world's copy of the defaults.")
    parser.add_argument("name", nargs="?", default="optimus_like", help=f"one of {sorted(SPECS)}")
    parser.add_argument("--write-godot", action="store_true", help=f"write {GODOT_FILE}")
    args = parser.parse_args(argv)
    if args.write_godot:
        GODOT_FILE.write_text(json.dumps(godot_data(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {GODOT_FILE}")
        return 0
    print(json.dumps(sensor_spec(args.name).to_dict(), indent=2))
    return 0


if __name__ == "__main__":                       # pragma: no cover
    raise SystemExit(main())
