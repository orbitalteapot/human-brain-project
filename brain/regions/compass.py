"""The inner compass: which way it faces, where it is, and the way back to a place it knows.

A fruit fly keeps its heading in a ring of neurons in its central complex (the ellipsoid body's
E-PG neurons): a bump of activity that its own turning moves round the ring (from the efference
copy and the body's sense of its turning, through the protocerebral bridge), and that what it sees
pins in place, through a mapping from the visual scene to the ring that is learned by experience
(Seelig & Jayaraman 2015; Green et al. 2017; Fisher et al. 2019; Kim et al. 2019). A mammal does the
same with its head-direction cells (the anterior thalamus, the postsubiculum and the retrosplenial
cortex: Taube 2007), integrates its path in the grid cells of the medial entorhinal cortex (Hafting
et al. 2005; McNaughton et al. 2006), and ties both to places through the hippocampus's place cells
(O'Keefe & Nadel 1978), where what it remembers happened is laid down. This region is that system,
held by the brain as ``entorhinal`` (``docs/brain-anatomy.md``, "The inner compass"):

* **the head-direction ring** (``RING`` units): a bump at the heading it believes, with a certainty
  (the bump's height). Each moment the bump is turned by its own last turn (the efference copy,
  ``world["efference"]``'s ``turn``) times a gain it has **learned** (``calibration``), and pinned by
  what it sees: the things in view, as a panorama of what they look like (``CHANNELS``: there, their
  colour, size, whether they glow) at their bearings from its body, matched against what it saw from
  the place it believes it is in (the place memories' views, below), at every heading of the ring;
* **path integration** in the grid cells: where it is relative to where it started, from its own
  moves: the body's sense of its speed (``world["body"]``'s ``speed``, proprioception) along the way
  its last move went (the efference copy's ``forward``, ``strafe``) times a stride it has **learned**,
  turned into the world's frame by the ring's heading. Read out as a grid code (``GRID_SCALES``
  modules, three axes 60 degrees apart): what the hippocampus and the workspace read of where it is;
* **the place memories** (the hippocampus's place cells, ``PLACES``): a place is laid where it finds
  itself far from every place it knows, at the position path integration gives it, and holds what it
  saw from there in the world's frame (its view); each moment the places near it are active, and
  their views pin the ring;
* **the goals**: where a need was relieved (it ate, it rested, it got warm: a need of ``HOMED`` fell),
  each remembered at the position it was at, one-shot as an episode is;
* **the way back** (entorhinal to motor cortex, vector navigation: Bush et al. 2015): while a need is
  pressing and it remembers where it was relieved, a push on the motor cortex's locomotion towards it
  (``compass_move``, added to the mean as the instincts' pushes are: a bias the learned policy can
  outvote), turning to the remembered place and walking when it faces it, until it is there.

**What it reads.** Only what its body senses and did: the efference copy, its proprioceptive speed
and the angle of its eyes in its head (``gaze``), the things it sees (bearing, nearness, colour,
size, whether they glow: never a word, never a kind or a name), and its needs. Never the world's
position or heading: no sense carries them (proprioception's ``senses.ALLOCENTRIC`` channels are
zero), and the brain fills those channels with what this region believes (``wiring.believed``), its
heading and position, for every region after it. No map is given: every place and every view is laid
down by living, in a frame of its own whose origin and north are where it started.

**How it learns** (``learn``, by day; ``night``, at night). Self-supervised, by predicting what it will
see after moving: from each thing's bearing and nearness a moment ago, its own turn and step (the
learned gain and stride), where that thing should be now; the error of that prediction against where
it is seen now teaches the gain and the stride (a damped Gauss-Newton step on the two numbers). Its
views learn what it sees from each place at the heading it believes (a running average, by the place's
activity), and a new place is laid once its gain and stride have learned from enough moments
(``CALIBRATED``). A newborn's gain and stride are zero: nothing about how far its body turns or steps
is given to it. One moment in ``HELD_EVERY`` is held out, not learned from. At night (``night``) the
day's calibration and the day's places and views are each **kept** where they predict the held-out
moments better than the nights' did (where things are seen after moving; what is seen from each place
at its heading), **let go** otherwise. The goals are kept as they are.

**Whose places.** The place memories and goals are one life's, laid in its own frame: the first being
of a batch (``LIFE``, the deployed life's only one) writes and reads them; any other being of a
practice batch keeps its heading and path integration only.

**A life that gains it** (``checkpoint.QUIET_FOR_A_LIFE``: ``joined`` is zero) computes what it did:
its token does not join the workspace until its first night keeps something it learned. A new brain's
token joins from birth. Lesions: ``silence`` switches all of it off, or ``"self_motion"`` (no turning
or stepping of the ring and the grid), ``"landmarks"`` (no pinning by what it sees) or ``"homing"`` (no
way back) alone.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..embodiment.senses import EFFERENCE, FEATURES, NEEDS, PROPRIOCEPTION, TYPES
from .neuromodulators import Float32Scales

#: Units of the head-direction ring (10 degrees each).
RING = 36
#: What a thing in view is to the panorama: that it is there, its colour, its size, that it glows.
CHANNELS: Tuple[str, ...] = ("presence", "red", "green", "blue", "size", "lit")
#: How sharply a thing sits in the panorama at its bearing (a von Mises concentration), and the
#: ring's bump.
SEEN_SHARPNESS, BUMP_SHARPNESS = 6.0, 4.0
#: The grid cells: each module's spacing (metres of the stride it learned), three axes 60 deg apart.
GRID_SCALES: Tuple[float, ...] = (1.2, 2.0, 3.4)
GRID_AXES = 3
#: The needs whose relief marks a goal (the body's ``NEEDS``), with the felt channels the
#: hypothalamus has for them (``Hypothalamus.needs_of``).
HOMED: Tuple[str, ...] = ("hunger", "fatigue", "cold")
FELT_HOMED: Tuple[str, ...] = ("energy", "rest", "warmth")
#: The carried state: the ring's vector (its heading, its height the certainty), the position, the
#: eyes' angle a moment ago and the homed needs a moment ago.
STATE: Tuple[str, ...] = ("ring_x", "ring_y", "x", "y", "gaze", *HOMED)
#: Place memories at most; a place's field (metres); a new place is laid where the nearest place is
#: less active than ``NEW_PLACE``; how fast a view learns what is seen from it.
PLACES, PLACE_FIELD, NEW_PLACE, VIEW_RATE = 64, 1.0, 0.3, 0.2
#: Moments of calibration before it lays places; the Gauss-Newton step's share, its damping and how
#: slowly its curvature forgets; the largest error a bearing (radians) and a nearness may count with
#: (a thing that moved by itself).
CALIBRATED, CALIBRATION_STEP, DAMPING, FORGET, BEARING_CLIP, NEARNESS_CLIP = 40, 1.0, 1e-2, 0.99, 0.6, 0.1
#: How much a nearness error weighs against a bearing error.
NEARNESS_WEIGHT = 10.0
#: How far what it sees pins the ring at most, the sighting below which it does not, how far from what
#: it believes a sighting may be (radians: when it is sure, and at most), and how many ring units away the
#: next best fit is looked for.
ANCHOR, ANCHOR_FLOOR, GATE, WIDEST, APART = 0.1, 0.25, math.pi / 8, math.pi / 3, 4
#: Things nearer than this (metres) do not pin it at all; twice as far, fully.
NEAREST = 2.5
#: How the certainty fades each moment, and with each radian it turns.
FADE, TURN_FADE = 0.9995, 0.02
#: A need that falls by this much in a moment was relieved there.
RELIEF = 0.003
#: The way back: its push on the raw locomotion (turning, walking), the need above which it acts, and
#: how near (metres) is there.
HOME_TURN, HOME_GO, PRESSING, ARRIVED = 1.2, 1.0, 0.2, 0.6
#: Every this many learned moments one is held out; held-out moments a change needs to be judged;
#: held-out moments kept (the newest).
HELD_EVERY, LEAST, HELD_KEPT = 4, 8, 1024
#: The row whose place memories and goals these are (the life's own; a practice batch's first).
LIFE = 0
#: Where the token's weights are drawn from: a generator of its own.
TOKEN_SEED = 0xC0A5
#: The parts a lesion can switch off.
PARTS: Tuple[str, ...] = ("self_motion", "landmarks", "homing")

_F = {name: index for index, name in enumerate(FEATURES)}
_P = {name: index for index, name in enumerate(PROPRIOCEPTION)}
_E = {name: index for index, name in enumerate(EFFERENCE)}
_S = {name: index for index, name in enumerate(STATE)}
#: The code its token is made from: the ring, the grid, the certainty, how much it is at a known place.
CODE = RING + 2 * GRID_AXES * len(GRID_SCALES) + 2


def _wrap(angle: torch.Tensor) -> torch.Tensor:
    """``angle`` (radians) into (-pi, pi]."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _angles(device) -> torch.Tensor:
    """The ring's units' angles ``[RING]``."""
    return torch.arange(RING, device=device, dtype=torch.float32) * (2.0 * math.pi / RING)


def rotate(panorama: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """``panorama`` ``[..., RING]`` turned by ``angle`` ``[...]`` radians (what was at bin ``j`` is at
    ``j + angle`` after), between the two whole-bin turns either side of it (a fraction of a bin is
    turned smoothly)."""
    panorama = panorama.float()
    bins = angle.float() / (2.0 * math.pi / RING)
    low = torch.floor(bins)
    part = (bins - low).unsqueeze(-1)
    index = (torch.arange(RING, device=panorama.device) - low.long().unsqueeze(-1)) % RING
    shape = torch.broadcast_shapes(panorama.shape, index.shape)
    panorama, index = panorama.expand(shape), index.expand(shape)
    return (1.0 - part) * panorama.gather(-1, index) + part * panorama.gather(-1, (index - 1) % RING)


_SHIFTS: Dict[str, torch.Tensor] = {}


def match(panorama: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
    """How well ``panorama`` ``[B, K, RING]`` (egocentric) fits ``view`` ``[B, K, RING]`` (the world's
    frame) at each heading of the ring: ``[B, RING]``, the circular correlation summed over channels
    (``out[h] = sum_j panorama[j] view[j + h]``)."""
    key = str(view.device)
    if key not in _SHIFTS:
        ring = torch.arange(RING, device=view.device)
        _SHIFTS[key] = (ring.unsqueeze(0) + ring.unsqueeze(1)) % RING           # [h, j] -> j + h
    shape = view.shape[:-1] + (RING, RING)
    shifted = view.float().unsqueeze(-2).expand(shape).gather(-1, _SHIFTS[key].expand(shape))   # [B, K, h, j]
    return (shifted * panorama.float().unsqueeze(-2)).sum(-1).sum(-2)


class Compass(Float32Scales, nn.Module):
    """The entorhinal cortex with its head-direction ring and the hippocampus's place memories (the
    module docstring): this moment's heading, position, grid code, the places it is at and the way
    back, from the efference copy, its proprioception and what it sees; its calibration, places and
    views learned by day and kept or let go at night; and its token for the workspace."""

    SCALES = ("calibration", "calibration_kept", "calibrated", "place_at", "place_view", "place_seen",
              "place_at_kept", "place_view_kept", "place_seen_kept", "goal_at", "goal_strength",
              "sight", "joined")

    def __init__(self, cfg):
        super().__init__()
        dim = int(cfg.model_dim)
        channels = len(CHANNELS)
        # The self-motion calibration (the ring's gain per unit of turning, the stride per unit of
        # sensed speed): the day's working values and the nights' kept ones. Zero at birth.
        self.register_buffer("calibration", torch.zeros(2))
        self.register_buffer("calibration_kept", torch.zeros(2))
        self.register_buffer("calibrated", torch.zeros(1))          # moments it calibrated from
        # The place memories (the hippocampus's place cells): where each is, its view, how much it was
        # visited (0: no place); the day's and the nights'.
        self.register_buffer("place_at", torch.zeros(PLACES, 2))
        self.register_buffer("place_view", torch.zeros(PLACES, channels, RING))
        self.register_buffer("place_seen", torch.zeros(PLACES))
        self.register_buffer("place_at_kept", torch.zeros(PLACES, 2))
        self.register_buffer("place_view_kept", torch.zeros(PLACES, channels, RING))
        self.register_buffer("place_seen_kept", torch.zeros(PLACES))
        # Where each homed need was relieved, and how surely.
        self.register_buffer("goal_at", torch.zeros(len(HOMED), 2))
        self.register_buffer("goal_strength", torch.zeros(len(HOMED)))
        # Which bearings from its eyes it sees things at (its field of view, learned): ``[RING]``.
        self.register_buffer("sight", torch.zeros(RING))
        # Whether its token joins the workspace: one in a new brain, zero for a life that gains it
        # (``checkpoint.QUIET_FOR_A_LIFE``) until a night keeps what it learned.
        self.register_buffer("joined", torch.ones(1))
        # Its token: the code into the workspace's width, drawn on a generator of its own so every other
        # region's draws are what they were.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(TOKEN_SEED)
            self.token = nn.Linear(CODE, dim)
            self.token_norm = nn.LayerNorm(dim)
            self.token_own = nn.Parameter(torch.randn(dim) * 0.02)
        #: Parts switched off for a while (a lesion, ``silence``): never saved.
        self.silenced: set = set()
        self._moments = 0
        #: The calibration's curvature so far (``_calibrate``): the day's, not saved.
        self._curvature = torch.zeros(2, 2)
        #: The held-out moments of the day (``learn``).
        self._held: List[Dict[str, torch.Tensor]] = []
        #: Moments the day learned from, and the last night's decision.
        self.written = 0
        self.last_night: Dict[str, object] = {}

    # ------------------------------------------------------------------ switching off
    @contextmanager
    def silence(self, *parts: str):
        """Switch ``parts`` (``PARTS``; none named: all of them) off inside the block (a lesion), each
        back as it was after it."""
        chosen = set(parts) or set(PARTS)
        unknown = chosen - set(PARTS)
        if unknown:
            raise ValueError(f"no part {sorted(unknown)} of the compass; they are {', '.join(PARTS)}")
        before = set(self.silenced)
        self.silenced |= chosen
        try:
            yield self
        finally:
            self.silenced = before

    # ------------------------------------------------------------------ a moment
    def fresh(self, world: Dict[str, torch.Tensor], felt: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The state a life starts from ``[B, len(STATE)]``: facing its own north with full certainty, at
        its own origin, its eyes and needs (``felt``: the hypothalamus's, as ``_needs``) as they are now
        (nothing turned, nothing relieved)."""
        body = world["body"].float()
        batch = body.shape[0]
        state = torch.zeros(batch, len(STATE), device=body.device)
        state[:, _S["ring_x"]] = 1.0
        state[:, _S["gaze"]] = self._gaze(body)
        state[:, _S["hunger"]:_S["hunger"] + len(HOMED)] = self._needs(world, felt)
        return state

    @staticmethod
    def _gaze(body: torch.Tensor) -> torch.Tensor:
        """The eyes' angle in the head ``[B]``, from proprioception."""
        return torch.atan2(body[:, _P["gaze_sin_yaw"]], body[:, _P["gaze_cos_yaw"]])

    @staticmethod
    def _needs(world: Dict[str, torch.Tensor], felt: Optional[torch.Tensor]) -> torch.Tensor:
        """The homed needs ``[B, len(HOMED)]`` in 0..1: the hypothalamus's (``felt``, ``Hypothalamus.needs_of``:
        energy, rest, warmth lacking) where given, else the body's own (``world["needs"]``), else none."""
        body = world["body"]
        if felt is not None:
            from .hypothalamus import NEEDS as FELT

            felt = felt.to(body.device).float()
            return torch.stack([felt[:, FELT.index(name)] for name in FELT_HOMED], dim=-1).clamp(0.0, 1.0)
        needs = world.get("needs")
        if needs is None:
            return torch.zeros(body.shape[0], len(HOMED), device=body.device)
        needs = needs.to(body.device).float()
        return torch.stack([needs[:, NEEDS.index(name)] for name in HOMED], dim=-1).clamp(0.0, 1.0)

    def _seen(self, world: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Each token as a thing it sees ``[B, T]`` (weight 0..1: a thing in view, not a reflection, not
        in its own hand) and what it looks like ``[B, T, len(CHANNELS)]``."""
        features = world["features"].float()
        batch, count = features.shape[:2]
        mask = world.get("mask")
        mask = torch.ones(batch, count, device=features.device) if mask is None else mask.to(features.device).float()
        types = world.get("types")
        thing = (torch.ones_like(mask) if types is None
                 else (types.to(features.device) == TYPES.index("thing")).float())
        weight = mask * thing * (1.0 - features[..., _F["reflection"]]) * (1.0 - features[..., _F["held_by_me"]])
        looks = torch.stack([torch.ones_like(weight), features[..., _F["red"]], features[..., _F["green"]],
                             features[..., _F["blue"]], features[..., _F["size"]], features[..., _F["lit"]]], dim=-1)
        return weight, looks

    @staticmethod
    def panorama(bearing: torch.Tensor, weight: torch.Tensor, looks: torch.Tensor) -> torch.Tensor:
        """What it sees as a panorama ``[B, len(CHANNELS), RING]``: each thing's looks at its bearing
        ``[B, T]`` from the body (radians), weighted ``[B, T]``, spread by ``SEEN_SHARPNESS``."""
        theta = _angles(bearing.device)
        spread = torch.exp(SEEN_SHARPNESS * (torch.cos(theta - bearing.unsqueeze(-1)) - 1.0))   # [B, T, R]
        return torch.bmm((weight.unsqueeze(-1) * looks).transpose(1, 2), spread)

    def forward(self, world: Optional[Dict[str, torch.Tensor]], needs: Optional[torch.Tensor] = None,
                carried: Optional[torch.Tensor] = None) -> Optional[Dict[str, object]]:
        """This moment from ``world`` (``senses.stack``'s tensors), the hypothalamus's ``needs`` (or the
        body's) and the state the last moment ``carried`` (``compass_state``; None: a life starts):
        ``compass_heading`` ``[B, 2]`` (cosine, sine of the heading it believes, in its own frame),
        ``compass_certainty`` ``[B]``, ``compass_position`` ``[B, 2]``, ``compass_ring`` ``[B, RING]``,
        ``compass_grid`` ``[B, 18]``, ``compass_here`` ``[B]`` (how much it is at a place it knows),
        ``compass_move`` ``[B, 5]`` (the way back's push on the raw locomotion), ``compass_code``
        ``[B, CODE]``, ``compass_state`` (to carry) and ``compass_evidence`` (what ``learn`` learns from).
        Nothing here learns or takes a gradient. None without a world that has a body."""
        if not isinstance(world, dict) or not all(k in world for k in ("features", "efference", "body")):
            return None
        with torch.no_grad():
            return self._moment(world, needs, carried)

    def _moment(self, world, felt, carried) -> Dict[str, object]:
        """``forward``'s work (no gradient)."""
        body, efference = world["body"].float(), world["efference"].float()
        device, batch = body.device, body.shape[0]
        if carried is None or carried.shape != (batch, len(STATE)):
            carried = self.fresh(world, felt)
        carried = carried.to(device).float()
        gain, stride = (float(v) for v in self.calibration)
        moving = "self_motion" not in self.silenced
        turn = efference[:, _E["turn"]]
        omega = gain * turn if moving else torch.zeros_like(turn)
        ring = torch.complex(carried[:, _S["ring_x"]], carried[:, _S["ring_y"]])
        ring = ring * torch.polar(torch.full_like(omega, FADE) * (1.0 - TURN_FADE * omega.abs()).clamp(min=0.5), omega)
        heading = torch.angle(ring)
        # The step: the sensed speed along the way the last move went, in its body's frame, then turned
        # into its own world frame by the heading it now has.
        ahead, aside = efference[:, _E["forward"]], efference[:, _E["strafe"]]
        size = torch.sqrt(ahead ** 2 + aside ** 2)
        unit = torch.where(size > 1e-6, 1.0 / size.clamp(min=1e-6), torch.zeros_like(size))
        speed = body[:, _P["speed"]]
        step = stride * speed * unit if moving else torch.zeros_like(speed)
        along, across = step * ahead, step * aside
        position = torch.stack([carried[:, _S["x"]] + torch.cos(heading) * along - torch.sin(heading) * across,
                                carried[:, _S["y"]] + torch.sin(heading) * along + torch.cos(heading) * across], -1)
        # What it sees, from its body (bearing from the eyes plus the eyes' angle).
        gaze = self._gaze(body)
        features = world["features"].float()
        weight, looks = self._seen(world)
        bearing = torch.atan2(features[..., _F["sin_bearing"]], features[..., _F["cos_bearing"]])
        # Only far things count, the farther the more: a near thing's bearing moves with every step (the
        # sun is the fly's; a room's far walls and what stands by them are a house's).
        distance_seen = 1.0 / features[..., _F["nearness"]].clamp(min=1e-3) - 1.0
        far = ((distance_seen - NEAREST) / NEAREST).clamp(0.0, 1.0)
        seen = self.panorama(bearing + gaze.unsqueeze(-1), weight * far, looks)
        # The places it is at (the life's own: ``LIFE``), and what it saw from them.
        own = torch.zeros(batch, device=device, dtype=position.dtype)
        own[LIFE] = 1.0
        used = (self.place_seen > 0).float()
        distance = torch.cdist(position, self.place_at.to(position)) if PLACES else position.new_zeros(batch, 0)
        active = torch.exp(-0.5 * (distance / PLACE_FIELD) ** 2) * used * own.unsqueeze(-1)   # [B, P]
        here = active.amax(-1) if PLACES else torch.zeros(batch, device=device, dtype=position.dtype)
        share = active / active.sum(-1, keepdim=True).clamp(min=1e-6)
        expected = torch.einsum("bp,pkr->bkr", share, self.place_view.to(share))
        # Pinned by what it sees: the heading at which what it sees fits what it saw from here best.
        seen_heading, strength = self._sighting(seen, expected)
        strength = strength * here
        theta = _angles(device)
        # Only a sighting near what it believes (within ``GATE``, up to ``WIDEST`` the less sure it is) pins
        # it: one far from it is likelier the other side of a room that looks alike all round (a door like
        # the door opposite) than a heading lost.
        gate = GATE + (WIDEST - GATE) * (1.0 - ring.abs().clamp(0.0, 1.0))
        near = (_wrap(seen_heading - torch.angle(ring)).abs() < gate).float()
        pin = torch.where(strength > ANCHOR_FLOOR, ANCHOR * strength, torch.zeros_like(strength)) * near
        if "landmarks" in self.silenced:
            pin = torch.zeros_like(pin)
        ring = ring + pin * (torch.polar(torch.ones_like(pin), seen_heading) - ring)
        if bool((ring.abs() > 1.0).any()):
            ring = ring / ring.abs().clamp(min=1.0)
        heading, certainty = torch.angle(ring), ring.abs()
        bump = certainty.unsqueeze(-1) * torch.exp(BUMP_SHARPNESS * (torch.cos(theta - heading.unsqueeze(-1)) - 1.0))
        grid = self.grid(position)
        # The way back: towards where each pressing need was relieved, the most pressing first.
        need = self._needs(world, felt)
        move = self._home(position, heading, certainty, need, own)
        code = torch.cat([bump, grid, certainty.unsqueeze(-1), here.unsqueeze(-1)], dim=-1)
        state = torch.cat([ring.real.unsqueeze(-1), ring.imag.unsqueeze(-1), position, gaze.unsqueeze(-1), need],
                          dim=-1)
        moved_from = carried
        evidence = {"turn": turn, "speed": speed, "ahead": ahead * unit, "aside": aside * unit,
                    "gaze_before": moved_from[:, _S["gaze"]], "gaze": gaze, "bearing": bearing,
                    "nearness": features[..., _F["nearness"]],
                    "bearing_before": torch.atan2(features[..., _F["sin_bearing"]] - features[..., _F["d_sin_bearing"]],
                                                  features[..., _F["cos_bearing"]] - features[..., _F["d_cos_bearing"]]),
                    "nearness_before": features[..., _F["nearness"]] - features[..., _F["d_nearness"]],
                    # How far above or below its eyes each thing is (from its distance and elevation now).
                    "rise": (1.0 / features[..., _F["nearness"]].clamp(min=1e-3) - 1.0)
                    * torch.sin(features[..., _F["elevation"]]),
                    "tracked": weight * (1.0 - features[..., _F["new"]]),
                    "seen": seen, "heading": heading, "position": position, "active": active,
                    "relieved": (moved_from[:, _S["hunger"]:_S["hunger"] + len(HOMED)] - need).clamp(min=0.0),
                    "own": own}
        return {"compass_heading": torch.stack([torch.cos(heading), torch.sin(heading)], -1),
                "compass_certainty": certainty, "compass_position": position, "compass_ring": bump,
                "compass_grid": grid, "compass_here": here, "compass_move": move, "compass_code": code,
                "compass_state": state, "compass_evidence": evidence}

    @staticmethod
    def _sighting(seen: torch.Tensor, expected: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The heading ``[B]`` at which ``seen`` (from its body) fits ``expected`` (the world's frame)
        best, refined between ring units, and how surely ``[B]`` in 0..1: how alike they are there (a
        cosine) times how much better than the best fit at least ``APART`` units away (a place that
        looks alike all round tells no heading)."""
        fit = match(seen, expected)                                                    # [B, RING]
        best = fit.argmax(-1)
        top = fit.gather(1, best.unsqueeze(-1)).squeeze(-1)
        ring = torch.arange(RING, device=fit.device)
        apart = ((ring.unsqueeze(0) - best.unsqueeze(-1)) % RING)
        apart = torch.minimum(apart, RING - apart) >= APART
        second = fit.masked_fill(~apart, -math.inf).amax(-1)
        scale = seen.flatten(1).norm(dim=-1) * expected.flatten(1).norm(dim=-1)
        alike = (top / scale.clamp(min=1e-6)).clamp(0.0, 1.0)
        distinct = ((top - second.clamp(min=0.0)) / top.clamp(min=1e-6)).clamp(0.0, 1.0)
        left = fit.gather(1, ((best - 1) % RING).unsqueeze(-1)).squeeze(-1)
        right = fit.gather(1, ((best + 1) % RING).unsqueeze(-1)).squeeze(-1)
        curve = (left - 2.0 * top + right)
        offset = torch.where(curve < -1e-9, 0.5 * (left - right) / curve.clamp(max=-1e-9), torch.zeros_like(top))
        heading = (best.float() + offset.clamp(-0.5, 0.5)) * (2.0 * math.pi / RING)
        return _wrap(heading), alike * distinct * (top > 0).float()

    @staticmethod
    def grid(position: torch.Tensor) -> torch.Tensor:
        """The grid cells' code of ``position`` ``[B, 2]``: for each module of ``GRID_SCALES`` and each of
        its three axes 60 degrees apart (each module turned a little from the last), the cosine and sine
        of the position's phase along it, ``[B, 2 * GRID_AXES * len(GRID_SCALES)]``."""
        angles = torch.tensor([axis * math.pi / 3.0 + index * 0.3 for index in range(len(GRID_SCALES))
                               for axis in range(GRID_AXES)], device=position.device, dtype=position.dtype)
        spacing = torch.tensor([s for s in GRID_SCALES for _ in range(GRID_AXES)], device=position.device,
                               dtype=position.dtype)
        along = position[:, :1] * torch.cos(angles) + position[:, 1:2] * torch.sin(angles)
        phase = 2.0 * math.pi * along / spacing
        return torch.stack([torch.cos(phase), torch.sin(phase)], dim=-1).flatten(1)

    def _home(self, position, heading, certainty, need, own) -> torch.Tensor:
        """The way back's push ``[B, 5]`` on the raw locomotion: towards the goal of the most pressing
        homed need it remembers (``goal_at``), by how pressing it is, how surely it remembers and how
        sure its heading is; turning towards it (the half-turn's sine, as the instincts turn), walking
        when it faces it; nothing once it is within ``ARRIVED`` or silenced."""
        from ..embodiment.senses import LOCOMOTION

        move = torch.zeros(position.shape[0], len(LOCOMOTION), device=position.device, dtype=position.dtype)
        if "homing" in self.silenced:
            return move
        strength = self.goal_strength.to(position)
        pull = (need - PRESSING).clamp(min=0.0) / (1.0 - PRESSING) * strength * own.unsqueeze(-1)   # [B, G]
        if not bool((pull > 0).any()):
            return move
        chosen = pull.argmax(-1)
        weight = pull.gather(1, chosen.unsqueeze(-1)).squeeze(-1) * certainty
        towards = self.goal_at.to(position)[chosen] - position                                         # [B, 2]
        far = towards.norm(dim=-1)
        angle = _wrap(torch.atan2(towards[:, 1], towards[:, 0]) - heading)
        weight = weight * (far > ARRIVED).float()
        move[:, LOCOMOTION.index("turn")] = weight * HOME_TURN * torch.tanh(2.0 * torch.sin(0.5 * angle))
        move[:, LOCOMOTION.index("forward")] = weight * HOME_GO * torch.cos(angle).clamp(min=0.0) * (far / 1.5).clamp(max=1.0)
        return move

    def readings(self, outputs: Dict[str, object], row: int = LIFE) -> Dict[str, object]:
        """What each of its parts reads at a moment (``outputs``: the moment's, its own ``forward``'s or
        the brain's), for being ``row``: the head-direction ring's heading (degrees, in its own frame) and
        certainty; path integration's position (``x``, ``y``: metres from where its life began, in its
        own frame); the place memories: how much it is at one it knows, how many it knows, how many goals
        it remembers; the way back's push on locomotion (its size); the self-motion calibration it
        learned (``gain``, ``stride``); the parts silenced. What the research record's ``state`` rows
        (``capture.RegionSampler``) and the mind page show. Empty without a moment of it."""
        tag = place_tag(outputs, row)
        if not tag:
            return {}
        move = outputs.get("compass_move")
        push = round(float(move[row].float().norm()), 4) if torch.is_tensor(move) and move.shape[0] > row else None
        return {"heading": tag["heading"], "heading_certainty": tag["heading_certainty"],
                "x": tag["position"][0], "y": tag["position"][1], "at_known_place": tag["at_known_place"],
                "places": int((self.place_seen > 0).sum()), "goals": int((self.goal_strength > 0).sum()),
                "way_back": push, "gain": round(float(self.calibration[0]), 4),
                "stride": round(float(self.calibration[1]), 4), "silenced": sorted(self.silenced)}

    def workspace_token(self, code: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Its token for the workspace ``[B, D]``: the code (``compass_code``) through ``token``, with
        its own embedding, normed."""
        return self.token_norm(self.token(code.to(self.token.weight.dtype)) + self.token_own).to(dtype)

    # ------------------------------------------------------------------ by day
    def predicted(self, evidence: Dict[str, torch.Tensor], gain: torch.Tensor, stride: torch.Tensor
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Where each thing it tracked should be seen now, from where it was a moment ago and its own turn
        and step at ``gain`` and ``stride`` ``[...]`` (broadcast over the batch): ``(bearing, nearness)``
        ``[..., B, T]``. The thing a moment ago, in its body's frame then (across the floor: ``rise``, its
        height above the eyes, stays); its body turned, then stepped along the way it went; the thing in
        its body's frame now; its bearing from its eyes now."""
        gain, stride = gain.reshape(-1, 1, 1), stride.reshape(-1, 1, 1)
        near = evidence["nearness_before"].clamp(1e-3, 0.999)
        rise = evidence["rise"]
        # Across the floor: a lamp overhead is as far as its height makes it, and stays as high.
        distance = torch.sqrt((1.0 / near - 1.0) ** 2 - rise ** 2).nan_to_num(0.0)
        before = evidence["bearing_before"] + evidence["gaze_before"].unsqueeze(-1)
        omega = (gain * evidence["turn"].reshape(1, -1, 1))
        x = distance * torch.cos(before - omega)
        y = distance * torch.sin(before - omega)
        step = stride * evidence["speed"].reshape(1, -1, 1)
        x = x - step * evidence["ahead"].reshape(1, -1, 1)
        y = y - step * evidence["aside"].reshape(1, -1, 1)
        bearing = torch.atan2(y, x) - evidence["gaze"].unsqueeze(-1)
        return bearing, 1.0 / (1.0 + torch.sqrt(x ** 2 + y ** 2 + rise ** 2))

    def residuals(self, evidence: Dict[str, torch.Tensor], gain: torch.Tensor, stride: torch.Tensor
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The prediction's errors ``[..., B, T, 2]`` (bearing; nearness, weighted by ``NEARNESS_WEIGHT``),
        each clipped (a thing that moved by itself counts little), and the things they count for ``[B, T]``."""
        bearing, near = self.predicted(evidence, gain, stride)
        wrong_bearing = _wrap(bearing - evidence["bearing"]).clamp(-BEARING_CLIP, BEARING_CLIP)
        wrong_near = (near - evidence["nearness"]).clamp(-NEARNESS_CLIP, NEARNESS_CLIP) * NEARNESS_WEIGHT
        return torch.stack([wrong_bearing, wrong_near], dim=-1), evidence["tracked"]

    def error(self, evidence: Dict[str, torch.Tensor], calibration: torch.Tensor) -> Tuple[float, float]:
        """The squared error of predicting where tracked things are seen after moving, at ``calibration``
        (gain, stride), summed over them, and how many there were."""
        wrong, counted = self.residuals(evidence, calibration[:1], calibration[1:])
        return float((wrong[0].pow(2).sum(-1) * counted).sum()), float(counted.sum())

    def learn(self, outputs: Dict[str, object]) -> int:
        """One lived moment, by day (``outputs``: the moment's, with ``compass_evidence``): the calibration
        learns from predicting where tracked things are seen after its own move (a damped Gauss-Newton
        step on gain and stride); the life's places learn what is seen from them at the heading it
        believes and a new place is laid where it knows none (once calibrated). One moment in
        ``HELD_EVERY`` is held out for the night instead. A need relieved marks its goal at every moment,
        one-shot, as an episode is laid down. Returns the rows learned from (0 when held out, or with no
        evidence)."""
        evidence = outputs.get("compass_evidence") if isinstance(outputs, dict) else None
        if not isinstance(evidence, dict):
            return 0
        evidence = {k: v.detach().float().cpu() for k, v in evidence.items()}
        with torch.no_grad():
            self._mark_goals(evidence)                # one-shot, as an episode is: never held out
        self._moments += 1
        if self._moments % HELD_EVERY == 0:
            self._held.append(evidence)
            del self._held[:-HELD_KEPT]
            return 0
        with torch.no_grad():
            self._calibrate(evidence)
            self._lay_places(evidence)
        self.written += 1
        return int(evidence["turn"].shape[0])

    def _calibrate(self, evidence: Dict[str, torch.Tensor]) -> None:
        """A recursive Gauss-Newton step on the calibration from this moment's tracked things: the
        moment's errors' derivatives (central differences) join a curvature that forgets slowly
        (``FORGET``), and the step is this moment's gradient through it, a share ``CALIBRATION_STEP``
        of the way (the first moments, with little curvature yet, step furthest)."""
        counted = evidence["tracked"]
        moved = (evidence["turn"].abs() + evidence["speed"]) > 1e-3
        if float(counted.sum()) < 1.0 or not bool(moved.any()):
            return
        values = self.calibration.detach().float().cpu()
        here, _ = self.residuals(evidence, values[:1], values[1:])
        jacobian = []
        for index in range(2):
            delta = torch.zeros(2)
            delta[index] = 1e-3
            up, _ = self.residuals(evidence, (values + delta)[:1], (values + delta)[1:])
            down, _ = self.residuals(evidence, (values - delta)[:1], (values - delta)[1:])
            jacobian.append(((up - down) / 2e-3)[0])
        weights = counted.unsqueeze(-1).expand_as(here[0]).reshape(-1)
        J = torch.stack([j.reshape(-1) for j in jacobian], dim=-1) * weights.sqrt().unsqueeze(-1)
        r = here[0].reshape(-1) * weights.sqrt()
        self._curvature = FORGET * self._curvature + J.T @ J
        step = torch.linalg.solve(self._curvature + DAMPING * torch.eye(2), J.T @ r)
        if torch.isfinite(step).all():
            self.calibration.copy_((values - CALIBRATION_STEP * step).to(self.calibration))
            self.calibrated += 1

    def _lay_places(self, evidence: Dict[str, torch.Tensor]) -> None:
        """The life's places (row ``LIFE``): what it sees, turned into its own world frame by its heading,
        learned by the places it is at (by their activity, ``VIEW_RATE``); a new place where it knows none
        nearby, once calibrated; and its field of view (``sight``) from where things are seen."""
        seen, heading = evidence["seen"][LIFE], evidence["heading"][LIFE]
        presence = seen[0]
        if float(presence.max()) > 0.0:
            # Its field of view: the bearings from its eyes it sees things at, learned.
            from_eyes = rotate(presence, -evidence["gaze"][LIFE]).clamp(min=0.0)
            self.sight.copy_(torch.maximum(0.999 * self.sight, (from_eyes / from_eyes.max()).to(self.sight)))
        if float(self.calibrated) < CALIBRATED:
            return
        position = evidence["position"][LIFE]
        active = evidence["active"][LIFE]
        if float(active.max() if active.numel() else 0.0) < NEW_PLACE:
            slot = int(torch.argmin(self.place_seen))
            self.place_at[slot] = position.to(self.place_at)
            self.place_view[slot] = 0.0
            self.place_seen[slot] = 1e-3
            active = active.clone()
            active[slot] = 1.0
        world = rotate(seen, heading)                                                    # [K, R]
        visible = rotate(self.sight.float().cpu(), evidence["gaze"][LIFE] + heading).clamp(0.0, 1.0)
        rate = (VIEW_RATE * active).reshape(-1, 1, 1) * visible.reshape(1, 1, -1)
        self.place_view.copy_((self.place_view.float().cpu() * (1.0 - rate) + rate * world.unsqueeze(0)).to(self.place_view))
        self.place_seen.copy_((self.place_seen.float().cpu() + active).to(self.place_seen))

    def _mark_goals(self, evidence: Dict[str, torch.Tensor]) -> None:
        """Where a homed need was relieved this moment (row ``LIFE``): its goal moves there (all the way
        the first time, half way after), and how surely it is remembered grows with the relief."""
        relieved = evidence["relieved"][LIFE]
        if float(self.calibrated) < CALIBRATED:
            return
        position = evidence["position"][LIFE]
        for index in range(len(HOMED)):
            amount = float(relieved[index])
            if amount <= RELIEF:
                continue
            share = 1.0 if float(self.goal_strength[index]) <= 0.0 else 0.5
            self.goal_at[index] = (self.goal_at[index].float().cpu() * (1 - share) + share * position).to(self.goal_at)
            self.goal_strength[index] = min(1.0, float(self.goal_strength[index]) + 20.0 * amount)

    # ------------------------------------------------------------------ at night
    def _view_error(self, at: torch.Tensor, view: torch.Tensor, seen_count: torch.Tensor) -> Tuple[float, int]:
        """How badly the places (``at``, ``view``, ``seen_count``) predict what the held-out moments saw
        from where they were, at their heading, within its field of view; and how many moments were at a
        place."""
        total, count = 0.0, 0
        used = (seen_count > 0).float()
        for held in self._held:
            position, heading, gaze = held["position"][LIFE], held["heading"][LIFE], held["gaze"][LIFE]
            active = torch.exp(-0.5 * ((position - at).norm(dim=-1) / PLACE_FIELD) ** 2) * used
            if float(active.max() if active.numel() else 0.0) < NEW_PLACE:
                continue
            share = active / active.sum()
            expected = rotate(torch.einsum("p,pkr->kr", share, view), -heading)
            visible = rotate(self.sight.float().cpu(), gaze).clamp(0.0, 1.0)
            total += float(((held["seen"][LIFE] - expected).pow(2) * visible).sum())
            count += 1
        return total, count

    @torch.no_grad()
    def night(self) -> Dict[str, object]:
        """The day judged on its held-out moments: the calibration is **kept** (it becomes the nights')
        where it predicts where tracked things are seen after moving better than the nights' did on at
        least ``LEAST`` of them, **let go** (back to the nights') otherwise; the places and their views
        likewise, on what was seen from them. Once something is kept its token joins the workspace
        (``joined``). A new day starts with nothing held out. Returns the decision with its numbers."""
        decision: Dict[str, Dict[str, object]] = {}
        moving = [h for h in self._held if float(h["tracked"].sum()) > 0
                  and bool(((h["turn"].abs() + h["speed"]) > 1e-3).any())]
        before = after = 0.0
        for held in moving:
            before += self.error(held, self.calibration_kept.float().cpu())[0]
            after += self.error(held, self.calibration.float().cpu())[0]
        changed = bool((self.calibration - self.calibration_kept).abs().max() > 1e-9)
        keep = changed and len(moving) >= LEAST and after < before
        if keep:
            self.calibration_kept.copy_(self.calibration)
        else:
            self.calibration.copy_(self.calibration_kept)
        decision["calibration"] = {"kept": keep, "held_out": len(moving), "error_before": round(before, 6),
                                   "error_after": round(after, 6),
                                   "gain": round(float(self.calibration[0]), 6),
                                   "stride": round(float(self.calibration[1]), 6)}
        old, old_count = self._view_error(self.place_at_kept.float().cpu(), self.place_view_kept.float().cpu(),
                                          self.place_seen_kept.float().cpu())
        new, new_count = self._view_error(self.place_at.float().cpu(), self.place_view.float().cpu(),
                                          self.place_seen.float().cpu())
        moved = bool((self.place_seen - self.place_seen_kept).abs().max() > 1e-9)
        # Per moment it was at a place: a day that laid places where the nights' knew none is judged on
        # the moments at them, where the nights' predicted nothing.
        keep_places = moved and new_count >= LEAST and new / new_count < (old / old_count if old_count else math.inf)
        for name in ("place_at", "place_view", "place_seen"):
            kept, working = getattr(self, name + "_kept"), getattr(self, name)
            (kept.copy_(working) if keep_places else working.copy_(kept))
        decision["places"] = {"kept": keep_places, "held_out": new_count,
                              "places": int((self.place_seen > 0).sum()),
                              "error_before": round(old / max(old_count, 1), 6),
                              "error_after": round(new / max(new_count, 1), 6)}
        if keep or keep_places:
            self.joined.fill_(1.0)
        self._held, self._moments, self.written = [], 0, 0
        moved_any = [k for k, d in decision.items() if d["kept"] or (k == "calibration" and changed)
                     or (k == "places" and moved)]
        summary = ("compass: nothing changed by day" if not moved_any else
                   "compass: " + ", ".join(f"{k} {'kept' if decision[k]['kept'] else 'let go'}" for k in moved_any))
        self.last_night = {"summary": summary, "kept": bool(keep or keep_places), "report": decision}
        return dict(self.last_night)


def compass_of(model) -> Optional[Compass]:
    """The compass of ``model`` (a ``Brain``: ``entorhinal``), or None."""
    return getattr(model, "entorhinal", None)


def place_tag(outputs: Dict[str, object], row: int = 0) -> Dict[str, object]:
    """What the hippocampus tags an episode with from the inner compass (``outputs``: a moment's), for
    being ``row``: the heading it believed (degrees, in its own frame), where it was (metres from where it
    started, by its own path integration), how sure its heading was and how much it was at a place it
    knows. Empty for a brain without a compass."""
    heading, position = outputs.get("compass_heading"), outputs.get("compass_position")
    if not torch.is_tensor(heading) or not torch.is_tensor(position) or heading.shape[0] <= row:
        return {}
    certainty, here = outputs.get("compass_certainty"), outputs.get("compass_here")
    return {"heading": round(math.degrees(math.atan2(float(heading[row, 1]), float(heading[row, 0]))), 2),
            "position": [round(float(v), 3) for v in position[row]],
            "heading_certainty": round(float(certainty[row]), 4) if torch.is_tensor(certainty) else None,
            "at_known_place": round(float(here[row]), 4) if torch.is_tensor(here) else None}
