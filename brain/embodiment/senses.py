"""What a body in a world takes in, as tensors: one moment of ``world/api.py``.

Everything here is measured from the ``Observation`` and nothing else — no id, no map,
nothing its body could not sense. An id is used only to *act* (the target of a verb)
and to line a thing up with itself one tick later (how it moved); it is never shown to
the brain, so it cannot recognise itself in a mirror by reading a string.

**A moment** becomes, per being:

* ``words``/``names``  ``[N, W]``  each token's kind and name as lexicon token ids — the
  same ids the words have when heard, so "cup" seen and "cup" heard meet in one
  embedding (``brain/embodiment/scene.py``);
* ``features``  ``[N, F]``  where it is from here (bearing as sine and cosine, elevation,
  nearness), its size, colour, state flags, whether it is a reflection, its marks, and
  how it moved since the last tick;
* ``types``  ``[N]``  thing / voice / sound / event; ``mask`` ``[N]`` real tokens;
* ``faces``  ``[N]``  a face turned towards it (``face_of``), read only by its instincts
  (``brain/regions/instincts.py``); a voice or sound that began this moment is ``new``, as a thing
  first seen is;
* ``body``  ``[P]``  proprioception: posture, speed, holding, touching, gaze, asleep, a mark
  felt. Its channels of which way it faces and where it stands in its world's frame
  (``ALLOCENTRIC``) are never filled from the world: no body senses its world's own position
  or heading. They are zero here, and the brain fills them with what its inner compass
  believes (``wiring.believed``: its own heading and path integration, in a frame of its own);
* ``efference``  ``[E]``  the action that led here (its own last action, as it sent it);
* ``interoception``  ``[5]``  energy, rest, warmth, pain, health
  (``brain/selfhood/interoception.py``'s world-body channels);
* ``needs``  ``[6]``  what the hypothalamus is driven by: hunger, fatigue, cold, heat,
  pain, injury — each 0 (satisfied) .. 1;
* ``build``  ``[len(bodies.DESCRIPTOR)]``  which body it is in: the body descriptor
  (``brain/embodiment/bodies.py``) — the human body unless its world says otherwise.

Heard speech goes into the text stream (``heard_text``) — "Ada: hello", each line by the
name its world gives the speaker, its own as anyone's — and each voice is also a token, so
where a voice came from is perceived. Nothing it hears says the voice is its own: neither the
text (it was marked "me: ...") nor the voice token (it carried an ``own`` flag; round eight).
What it has that no one else's voice brings is what it did: the efference copy of its own
speech (``speech_copy``, ``SpeechCopy``), what it said and when, aligned to the windows its ear
hears, which the cerebellum's forward model of its own voice turns into the sound it expects
and the hearing pathway compares with what it hears (``embodiment.wiring.discharge``).
A line recognised from a voice that the ASR host was unsure of (``Heard.source ==
"speech"``, ``confidence`` below ``world.api.UNSURE``) still reaches it, never dropped:
marked "Ada (unclear): ..." in the text, and its voice token only as loud as its loudness
times that confidence, so it weighs less than words it heard clearly.

**Depth** (API 3, the ``depth`` modality): with a depth image beside the view, each
thing's distance is read from it — the depth at the pixel the thing's direction lands on
through the camera's lens (``Observation.camera``), the nearest surface in a small window,
as a robot's perception has it — instead of the world's exact number (a thing whose
pixels are all holes keeps its last measured distance; a reflection keeps the world's,
which a depth sensor cannot measure). And ``depth`` ``[2, S, S]`` — nearness ``1/(1+z)``
and where there is a reading — goes to the scene cortex's depth encoder (``stack``).
Touch, the battery and actuator temperatures arrive already felt, on channels the brain
has: ``touching`` (proprioception), ``pain``, ``energy``, ``warmth``, ``health``
(``world/sensors.py``'s ``RobotBody.feel`` and its touch model).

**What it learns from** (training only, never an input): per thing, how it changed by
the next tick (``change``, ``change_mask``), the body's change (``body_change``), the
reward (``homeostasis``), and who caused a change (``Truth``, from a fake world's
ground truth — the embodied measures only).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from world.api import UNSURE, VERBS, Action, Body, Observation, Seen

#: Token types in the scene stream.
TYPES = ("thing", "voice", "sound", "event")
#: State keys read as flags (a world may say more; the rest is not perceived).
STATE_FLAGS = ("open", "lit", "on", "held", "waving", "sitting", "lying", "asleep",
               "covered", "moving", "pointing", "touching")
#: Feature layout of a token.
GEOMETRY = ("sin_bearing", "cos_bearing", "elevation", "nearness", "distance", "size",
            "red", "green", "blue", "reflection", "marked", "marks", "held_by_me",
            "loudness", "own")
MOTION = ("new", "d_sin_bearing", "d_cos_bearing", "d_nearness")
FEATURES = GEOMETRY + STATE_FLAGS + MOTION
#: What is predicted of a thing one tick later (``change``).
CHANGE = ("d_sin_bearing", "d_cos_bearing", "d_elevation", "d_nearness") + tuple(
    f"d_{flag}" for flag in STATE_FLAGS)
POSTURES = ("standing", "sitting", "lying", "fallen")
PROPRIOCEPTION = POSTURES + ("speed", "holding", "touching", "gaze_sin_yaw", "gaze_cos_yaw",
                             "gaze_pitch", "sin_heading", "cos_heading", "x", "y", "z",
                             "asleep", "mark_felt")
#: Proprioception's channels of which way it faces and where it is in a frame: never its world's
#: (``proprioception`` leaves them zero), only what its inner compass believes, in its own frame
#: (``wiring.believed``). Kept, so every brain's body token reads as many channels as it did.
ALLOCENTRIC = ("sin_heading", "cos_heading", "x", "y", "z")
#: How a position is given on those channels: tens of metres, clipped to ``PLACE_CLIP``.
PLACE_SCALE, PLACE_CLIP = 10.0, 3.0
LOCOMOTION = ("forward", "strafe", "turn", "look_yaw", "look_pitch")
#: Pointer options before the things: no target, and its own body.
POINTER_PREFIX = ("none", "self")
#: The efference copy: the action as sent, and — on the token the workspace perceives —
#: how much of what followed its last action it brought about (``forward.felt_agency``).
EFFERENCE = LOCOMOTION + tuple(f"verb_{v}" for v in VERBS) + POINTER_PREFIX + (
    "thing", "said", "agency")
INTEROCEPTION = ("energy", "rest", "warmth", "pain", "health")
NEEDS = ("hunger", "fatigue", "cold", "heat", "pain", "injury")
#: The efference copy of its speech, beside the action's (``speech_copy``): whether its ear's
#: window should hold some of what it said, how much of the window that is, and how far through
#: the line the window reaches.
SPEECH_TIMING = ("speaking", "share", "through")
#: Tokens of what it said that a window holds (``speech_copy``).
SPEECH_TOKENS = 32
#: Seconds its own voice takes a word at its own pace (the voices' tone stand-in's: a line lasts
#: 0.25 s a word at pace 1, ``world/voices.py``): the motor plan's timing, not the sound's.
WORD_SECONDS = 0.25
#: How long after it began a line it keeps its plan (ticks): longer than any ear's window.
SPEECH_KEPT = 75
#: How much each need weighs in the drive whose reduction rewards acting.
NEED_WEIGHTS = {"hunger": 1.0, "fatigue": 0.6, "cold": 0.5, "heat": 0.5, "pain": 1.0,
                "injury": 1.5}
#: The largest look (gaze change) an action asks for, radians per tick.
MAX_LOOK = 0.2


def needs(body: Body) -> Dict[str, float]:
    """The body's needs, each 0 (satisfied) .. 1: the drives that move it."""
    clamp = lambda v: min(max(float(v), 0.0), 1.0)          # noqa: E731
    return {
        "hunger": clamp(1.0 - body.energy),
        "fatigue": clamp(1.0 - body.rest),
        "cold": clamp((0.5 - body.warmth) * 2.0),
        "heat": clamp((body.warmth - 0.5) * 2.0),
        "pain": clamp(body.pain),
        "injury": clamp(1.0 - body.health),
    }


def drive(body: Body) -> float:
    """The total homeostatic drive: weighted, and convex, so a deep need weighs more."""
    return sum(NEED_WEIGHTS[k] * v * v for k, v in needs(body).items())


def interoception(body: Body) -> List[float]:
    """How the body is (``INTEROCEPTION``), each clipped to 0..1."""
    return [min(max(float(getattr(body, name)), 0.0), 1.0) for name in INTEROCEPTION]


def proprioception(body: Body) -> List[float]:
    """How its body is (``PROPRIOCEPTION``): posture, speed, holding, touching, the eyes' angle in
    the head, asleep and a mark felt. Which way it faces and where it stands in its world's frame
    (``ALLOCENTRIC``) are zero: its world knows them (``Body.position``, ``Body.heading``), its body
    does not sense them. The brain fills them with its inner compass's belief (``wiring.believed``)."""
    posture = [1.0 if body.posture == p else 0.0 for p in POSTURES]
    yaw, pitch = (tuple(body.gaze) + (0.0, 0.0))[:2]
    return posture + [
        min(float(body.speed), 3.0) / 3.0,
        1.0 if body.holding else 0.0,
        min(len(body.touching), 3) / 3.0,
        math.sin(yaw), math.cos(yaw), float(pitch),
        *[0.0] * len(ALLOCENTRIC),
        1.0 if body.asleep else 0.0,
        1.0 if body.marks else 0.0,
    ]


def efference(action: Optional[Action], target_kind: str = "none",
              agency: float = 0.0) -> List[float]:
    """The action as sent: what an efference copy carries. ``target_kind`` is
    ``none``/``self``/``thing`` (which pointer option the target was); ``agency`` is
    the felt agency of that action once its result is in (0 for the copy the cerebellum
    predicts from: before the fact there is nothing yet to feel)."""
    action = action or Action()
    look = (tuple(action.look) + (0.0, 0.0))[:2]
    verb = [1.0 if action.verb == v else 0.0 for v in VERBS]
    kind = [1.0 if target_kind == k else 0.0 for k in POINTER_PREFIX + ("thing",)]
    return [float(action.forward), float(action.strafe), float(action.turn),
            float(look[0]) / MAX_LOOK, float(look[1]) / MAX_LOOK, *verb, *kind,
            1.0 if action.say else 0.0, float(agency)]


def face_of(seen: Seen) -> float:
    """How much of a face turned towards it ``seen`` shows, 0..1: 1 where its view shows one
    (``Seen.face``, API 3); without a view, where the world says a body faces it (its ``facing``, the
    angle between where it faces and the line to the eye: a face is seen within 90 degrees), the
    cosine of that angle; 0 in a mirror, from behind, or for anything without a face."""
    if getattr(seen, "face", None):
        return 1.0
    facing = (seen.state or {}).get("facing") if isinstance(seen.state, dict) else None
    if seen.reflection or not isinstance(facing, (int, float)):
        return 0.0
    return max(math.cos(float(facing)), 0.0)


def _truthy(value) -> float:
    if isinstance(value, (int, float)):
        return 1.0 if value else 0.0
    return 1.0 if value not in (None, "", False, [], {}) else 0.0


def _flags(state: Dict[str, object]) -> List[float]:
    out = []
    for flag in STATE_FLAGS:
        if flag == "held":
            out.append(_truthy(state.get("held") or state.get("held_by")))
        else:
            out.append(_truthy(state.get(flag)))
    return out


def _geometry(seen: Seen, me: str) -> List[float]:
    holder = seen.state.get("held_by") if isinstance(seen.state, dict) else None
    return [
        math.sin(seen.bearing), math.cos(seen.bearing), float(seen.elevation),
        1.0 / (1.0 + max(float(seen.distance), 0.0)), min(float(seen.distance), 20.0) / 10.0,
        min(float(seen.size), 3.0) / 3.0,
        *[float(c) for c in (tuple(seen.color) + (0.5, 0.5, 0.5))[:3]],
        1.0 if seen.reflection else 0.0,
        1.0 if seen.marks else 0.0, min(len(seen.marks), 3) / 3.0,
        1.0 if holder is not None and holder == me else 0.0,
        0.0, 0.0,
    ]


@dataclass
class Token:
    """One scene token before it is a tensor."""

    type: str
    kind: str
    name: str = ""
    features: List[float] = field(default_factory=lambda: [0.0] * len(FEATURES))
    id: Optional[str] = None             # things only: what a verb can be aimed at
    #: A face turned towards it (``face_of``), 0..1: what the newborn's orienting turns to.
    face: float = 0.0


@dataclass(frozen=True)
class SpeechCopy:
    """The efference copy of a line it said: the words, how many ticks have passed since the tick
    its sound could begin (the observation after it sent them: ``elapsed`` 0), and how many ticks
    its own voice takes to say them by its plan (``ticks``). The plan, not the sound: when its
    voice is made, and so when the sound truly begins, is its world's (a cache answers at once, a
    synthesiser some moments later)."""

    text: str
    elapsed: int
    ticks: float


@dataclass
class Moment:
    """One observation, featurized for one being. ``ids[n]`` is token ``n``'s id (a
    thing) or None; pointer option ``2 + n`` aims at ``ids[n]``."""

    tokens: List[Token]
    body: List[float]
    efference: List[float]
    interoception: List[float]
    needs: Dict[str, float]
    drive: float
    heard_text: str
    observation: Observation
    build: Optional[List[float]] = None   # the body descriptor (None: the human body)
    #: The efference copy of its own speech (``SpeechCopy``): what it said last and how many ticks
    #: ago its sound could begin; None when it has said nothing lately.
    speech: Optional["SpeechCopy"] = None

    @property
    def ids(self) -> List[Optional[str]]:
        """Each token's thing id (None for a token that is not a thing)."""
        return [t.id for t in self.tokens]

    def option_of(self, target: Optional[str]) -> int:
        """The pointer option that aims at ``target`` (0 none, 1 self, 2+n a thing)."""
        if not target:
            return 0
        if target in ("self", self.observation.agent):
            return 1
        for index, token in enumerate(self.tokens):
            if token.id == target:
                return 2 + index
        return 0

    def target_of(self, option: int) -> Optional[str]:
        """The thing (or itself) pointer option ``option`` aims at; None for no target."""
        if option <= 0:
            return None
        if option == 1:
            return self.observation.agent
        index = option - 2
        if 0 <= index < len(self.tokens):
            return self.tokens[index].id
        return None


def depth_image(obs: Observation):
    """The observation's depth as a numpy ``[S, S]`` array in metres (0: no reading), or
    None when it carries none."""
    if obs.depth is None or not obs.depth_size:
        return None
    from world.sensors import decode_depth

    return decode_depth(obs.depth, int(obs.depth_size))


def measured_distance(seen: Seen, depth, lens, window: int = 2) -> Optional[float]:
    """How far ``seen`` is by the depth image: the nearest surface (a low percentile of
    the readings) in a small window around the pixel its direction lands on, turned from
    depth along the optical axis into straight-line distance. None when that window has
    no reading, or the direction is outside the view."""
    import numpy as np

    from world.sensors import range_from_depth

    col, row = lens.project(seen.bearing, seen.elevation)
    if not (np.isfinite(col) and np.isfinite(row)):
        return None
    size = depth.shape[0]
    c, r = int(round(float(col))), int(round(float(row)))
    if c < -window or r < -window or c >= size + window or r >= size + window:
        return None
    patch = depth[max(r - window, 0): r + window + 1, max(c - window, 0): c + window + 1]
    readings = patch[patch > 0]
    if readings.size == 0:
        return None
    z = float(np.percentile(readings, 25))
    return range_from_depth(z, seen.bearing, seen.elevation)


def depth_input(obs: Observation, size: int) -> torch.Tensor:
    """``[2, size, size]``: nearness ``1/(1+z)`` where there is a reading (0 where not), and
    where there is one — the depth image as the depth encoder reads it, pooled to ``size``
    (each cell the nearest reading in it: an obstacle is never averaged away). Zeros when
    the observation carries no depth."""
    out = torch.zeros(2, size, size)
    depth = depth_image(obs)
    if depth is None:
        return out
    import torch.nn.functional as F

    z = torch.from_numpy(depth.copy()).float().unsqueeze(0).unsqueeze(0)
    valid = (z > 0).float()
    near = torch.where(z > 0, 1.0 / (1.0 + z), torch.zeros_like(z))
    side = z.shape[-1]
    if side != size:
        near = F.adaptive_max_pool2d(near, size)
        valid = F.adaptive_max_pool2d(valid, size)
    out[0], out[1] = near[0, 0], valid[0, 0]
    return out


def unsure(heard) -> bool:
    """A line recognised from a voice (``source`` ``"speech"``) whose confidence is known
    and below ``UNSURE``. Typed lines, and lines whose confidence is not known, are not."""
    confidence = getattr(heard, "confidence", None)
    return getattr(heard, "source", "") == "speech" and confidence is not None and float(confidence) < UNSURE


#: Metres a body cannot go in one tick by itself (a run is about a third of one): farther, its world
#: moved it (``Perceiver._moved``).
MOVED = 1.0

#: The things whose last measured distance a ``Perceiver`` keeps (for a thing in view whose
#: depth cannot be read this moment): past this many the newest half. A world's ids are never
#: given twice (a robot's tracker names a thing anew when it is seen again after a while), so
#: every thing ever measured was kept for as long as it lived.
MEASURED_KEPT = 512


class Perceiver:
    """Featurizes one being's observations, remembering the last one so a thing's
    motion since the previous tick is perceived (and a new thing is marked new). With a
    depth image (API 3), things' distances are measured from it (``measured_distance``)."""

    def __init__(self, max_tokens: int = 16, use_depth: bool = True, build: Optional[List[float]] = None):
        self.max_tokens = max_tokens
        self.use_depth = use_depth
        self._last: Dict[str, Seen] = {}
        self._measured: Dict[str, float] = {}
        #: Which body it perceives from (``bodies.DESCRIPTOR``; None: the human body).
        #: ``Being.perceive`` keeps it to the being's body.
        self.build = build
        #: Its own voice's pace (its voice's ``pace``: 1 a word in ``WORD_SECONDS``).
        self.pace = 1.0
        #: The line it said last, with the tick its sound could begin (``SpeechCopy``).
        self._spoken: Optional[Tuple[str, int]] = None
        #: The sounds and voices it heard last moment (``_onsets``): one not among them is new.
        self._sounding: set = set()
        #: Where its body was last moment (``_moved``).
        self._at: Optional[Tuple[float, float]] = None
        #: Whether its world moved it this moment (``_moved``): put elsewhere, as a body feels being
        #: carried off. What its withdrawal reflex forgets its places by (``reflex.Withdrawal``).
        self.carried = False

    def reset(self) -> None:
        """Forget the last observation (a new room, a new episode): every thing is new again."""
        self._last = {}
        self._measured = {}
        self._spoken = None
        self._sounding = set()
        self._at = None

    def _measure(self, obs: Observation) -> List[Seen]:
        """``obs.seen`` with each thing's distance from the depth image, if there is one."""
        depth = depth_image(obs) if self.use_depth else None
        if depth is None:
            return list(obs.seen)
        from world.sensors import lens_of

        lens = lens_of(obs.camera, depth.shape[0])
        window = max(1, depth.shape[0] // 64)
        out = []
        for seen in obs.seen:
            if seen.reflection:
                out.append(seen)
                continue
            found = measured_distance(seen, depth, lens, window)
            if found is None:
                found = self._measured.get(seen.id)
            if found is None:
                out.append(seen)
                continue
            self._measured.pop(seen.id, None)                     # the newest last
            self._measured[seen.id] = found
            out.append(dataclasses.replace(seen, distance=round(found, 4)))
        if len(self._measured) > MEASURED_KEPT:
            self._measured = dict(list(self._measured.items())[-(MEASURED_KEPT // 2):])
        return out

    def moment(self, obs: Observation, last_action: Optional[Action] = None,
               last_target_kind: str = "none", agency: float = 0.0) -> Moment:
        """One observation as a ``Moment``: the things nearest first, with up to three voices,
        events and sounds each, at most ``max_tokens`` in all; its proprioception, the efference
        copy of its last action, its needs and drive, and what it heard as text. Remembers the
        things seen, for the next moment's motion."""
        me = obs.agent
        self._moved(obs)
        measured = self._measure(obs)
        voices = [Token("voice", "voice", h.speaker or "someone",
                        self._voice(h)) for h in obs.heard][:3]
        events = [Token("event", *self._event_words(e), features=self._event())
                  for e in obs.events][:3]
        sounds = [Token("sound", s.kind, "", self._sound(s)) for s in obs.sounds][:3]
        self._onsets(obs, voices, sounds)
        room = max(self.max_tokens - len(voices) - len(events) - len(sounds), 0)
        things = sorted(measured, key=lambda s: s.distance)[:room]
        tokens = [self._thing(s, me) for s in things] + voices + events + sounds
        self._last = {s.id: s for s in measured}
        # Each line by the name its world gives the speaker, its own as anyone's: nothing it hears
        # says a voice is its own (round eight).
        heard = " ".join((h.speaker or "someone") + (" (unclear)" if unsure(h) else "")
                         + ": " + h.text for h in obs.heard if h.text)
        return Moment(tokens=tokens[: self.max_tokens], body=proprioception(obs.body),
                      efference=efference(last_action, last_target_kind, agency),
                      interoception=interoception(obs.body), needs=needs(obs.body),
                      drive=drive(obs.body), heard_text=heard, observation=obs,
                      build=self.build, speech=self._speech(obs, last_action))

    def _speech(self, obs: Observation, last_action: Optional[Action]) -> Optional[SpeechCopy]:
        """The efference copy of its own speech this moment (``SpeechCopy``): a line in the action
        it last sent begins now (its sound can begin at this observation's tick), and is kept until
        ``SPEECH_KEPT`` ticks have passed. Asked twice of one observation, the same."""
        tick = int(getattr(obs, "tick", 0) or 0)
        said = getattr(last_action, "say", None) if last_action is not None else None
        if said and (self._spoken is None or self._spoken[1] != tick):
            self._spoken = (str(said), tick)
        if self._spoken is None:
            return None
        text, start = self._spoken
        elapsed = tick - start
        if elapsed < 0 or elapsed > SPEECH_KEPT:
            return None
        words = max(len(text.split()), 1)
        from world.api import TICK_SECONDS

        return SpeechCopy(text, elapsed, words * WORD_SECONDS * float(self.pace) / TICK_SECONDS)

    def _moved(self, obs: Observation) -> None:
        """A body its world moved (put somewhere else: farther in a tick than any body walks,
        ``MOVED`` metres) sees a new place: every thing in it is new, none moved by how far it was from
        the place it left. Without this a thing seen before the move and after it seemed to rush at it
        (its instincts' looming, ``regions/instincts.py``). Only how far it went in a tick is read
        (as a body feels being carried off), never where it is: the brain is given nothing of its
        world's frame."""
        self.carried = False
        position = tuple(obs.body.position)[:2] if obs.body is not None else ()
        if len(position) < 2:
            return
        here = (float(position[0]), float(position[1]))
        if self._at is not None and math.hypot(here[0] - self._at[0], here[1] - self._at[1]) > MOVED:
            self._last, self.carried = {}, True
        self._at = here

    def _onsets(self, obs: Observation, voices: List[Token], sounds: List[Token]) -> None:
        """Mark each voice and sound that began this moment as ``new`` (as a thing first seen is): a
        voice by its speaker, a sound by its kind, not heard the moment before. What its startle and its
        orienting turn to (``regions/instincts.py``): a sudden sound, not one that goes on."""
        heard = [("voice", h.speaker or "") for h in obs.heard][:len(voices)]
        made = [("sound", s.kind) for s in obs.sounds][:len(sounds)]
        index = FEATURES.index("new")
        for token, key in zip(voices + sounds, heard + made):
            token.features[index] = 0.0 if key in self._sounding else 1.0
        self._sounding = set(heard + made)

    # ------------------------------------------------------------------ tokens
    def _thing(self, seen: Seen, me: str) -> Token:
        features = _geometry(seen, me) + _flags(seen.state or {})
        before = self._last.get(seen.id)
        if before is None:
            features += [1.0, 0.0, 0.0, 0.0]
        else:
            features += [0.0, math.sin(seen.bearing) - math.sin(before.bearing),
                         math.cos(seen.bearing) - math.cos(before.bearing),
                         1.0 / (1.0 + seen.distance) - 1.0 / (1.0 + before.distance)]
        return Token("thing", seen.kind, seen.name or "", features, id=seen.id, face=face_of(seen))

    @staticmethod
    def _spatial(bearing: float, distance: float, loudness: float, own: bool) -> List[float]:
        features = [0.0] * len(FEATURES)
        features[GEOMETRY.index("sin_bearing")] = math.sin(bearing)
        features[GEOMETRY.index("cos_bearing")] = math.cos(bearing)
        features[GEOMETRY.index("nearness")] = 1.0 / (1.0 + max(distance, 0.0))
        features[GEOMETRY.index("distance")] = min(distance, 20.0) / 10.0
        features[GEOMETRY.index("loudness")] = min(float(loudness), 2.0) / 2.0
        features[GEOMETRY.index("own")] = 1.0 if own else 0.0
        return features

    def _voice(self, heard) -> List[float]:
        """A voice token: where it came from and how loud, never whose (its ``own`` feature is not
        set: that was a label its world gave it, not something it perceived; round eight)."""
        loudness = heard.loudness * heard.confidence if unsure(heard) else heard.loudness
        return self._spatial(heard.bearing, heard.distance, loudness, False)

    def _sound(self, sound) -> List[float]:
        return self._spatial(sound.bearing, sound.distance, sound.loudness, False)

    @staticmethod
    def _event() -> List[float]:
        features = [0.0] * len(FEATURES)
        features[GEOMETRY.index("own")] = 1.0         # what its own action brought about
        return features

    @staticmethod
    def _event_words(text: str) -> Tuple[str, str]:
        words = str(text).split(maxsplit=1)
        return (words[0] if words else "event"), (words[1] if len(words) > 1 else "")


# ------------------------------------------------------------------ learning signals
#: Per tick, a turn moves a bearing's sine by a few hundredths and a step moves a body a
#: fifth of a metre: the changes predicted are scaled up so a smooth-L1 regression sees
#: them at its unit scale (flags already change by 1).
GEOMETRY_SCALE = 10.0
BODY_SCALE = [1.0] * len(POSTURES) + [3.0, 1.0, 1.0, 10.0, 10.0, 10.0, 10.0, 10.0,
                                      30.0, 30.0, 30.0, 1.0, 1.0]


def change(moment: Moment, following: Observation) -> Tuple[List[List[float]], List[float]]:
    """How each thing token of ``moment`` changed by ``following`` (by id), and which
    could be measured (the thing still in view). Non-things are never measured."""
    later = {s.id: s for s in following.seen}
    rows, mask = [], []
    for token in moment.tokens:
        after = later.get(token.id) if token.id is not None else None
        if after is None:
            rows.append([0.0] * len(CHANGE))
            mask.append(0.0)
            continue
        f = token.features
        g = GEOMETRY
        flags_before = f[len(GEOMETRY): len(GEOMETRY) + len(STATE_FLAGS)]
        flags_after = _flags(after.state or {})
        rows.append([
            GEOMETRY_SCALE * (math.sin(after.bearing) - f[g.index("sin_bearing")]),
            GEOMETRY_SCALE * (math.cos(after.bearing) - f[g.index("cos_bearing")]),
            GEOMETRY_SCALE * (float(after.elevation) - f[g.index("elevation")]),
            GEOMETRY_SCALE * (1.0 / (1.0 + after.distance) - f[g.index("nearness")]),
            *[a - b for a, b in zip(flags_after, flags_before)],
        ])
        mask.append(1.0)
    return rows, mask


def body_change(moment: Moment, following: Observation) -> List[float]:
    """How its body changed from ``moment`` to ``following``: the difference of the two
    proprioceptions, scaled by ``BODY_SCALE``. Its world-frame channels (``ALLOCENTRIC``) are zero
    in both, so nothing of its world's position or heading is ever a target."""
    return [k * (a - b) for k, a, b in
            zip(BODY_SCALE, proprioception(following.body), moment.body)]


# ------------------------------------------------------------------ to tensors
def _words(tokenizer, text: str, width: int) -> torch.Tensor:
    return tokenizer.encode(str(text), max_tokens=width)


def stack(moments: Sequence[Moment], tokenizer, cfg) -> Dict[str, torch.Tensor]:
    """The brain's ``world`` input for one moment of ``B`` beings: ``[B, ...]``."""
    from .bodies import human_vector

    count, width = int(cfg.scene_objects), int(cfg.scene_word_tokens)
    batch = len(moments)
    pad = tokenizer.pad_id if hasattr(tokenizer, "pad_id") else 0
    words = torch.full((batch, count, width), pad, dtype=torch.long)
    names = torch.full((batch, count, width), pad, dtype=torch.long)
    features = torch.zeros(batch, count, len(FEATURES))
    faces = torch.zeros(batch, count)
    types = torch.zeros(batch, count, dtype=torch.long)
    mask = torch.zeros(batch, count, dtype=torch.bool)
    # Gathered, then written in one go per tensor (it was a write per token and field). A
    # word's tokens are the same every time it comes, so each is encoded once per call.
    encoded: Dict[str, torch.Tensor] = {}

    def coded(text) -> torch.Tensor:
        text = str(text)
        found = encoded.get(text)
        if found is None:
            found = encoded[text] = _words(tokenizer, text, width)
        return found

    word_rows: List[torch.Tensor] = []
    word_at: Tuple[List[int], List[int]] = ([], [])
    name_rows: List[torch.Tensor] = []
    name_at: Tuple[List[int], List[int]] = ([], [])
    feature_rows: List[List[float]] = []
    face_rows: List[float] = []
    kinds: List[int] = []
    at: Tuple[List[int], List[int]] = ([], [])
    for row, moment in enumerate(moments):
        for index, token in enumerate(moment.tokens[:count]):
            word_rows.append(coded(token.kind))
            word_at[0].append(row)
            word_at[1].append(index)
            if token.name:
                name_rows.append(coded(token.name))
                name_at[0].append(row)
                name_at[1].append(index)
            feature_rows.append(list(token.features[: len(FEATURES)]))
            face_rows.append(float(getattr(token, "face", 0.0) or 0.0))
            kinds.append(TYPES.index(token.type))
            at[0].append(row)
            at[1].append(index)
    if word_rows:
        words[word_at] = torch.stack(word_rows)
        features[at] = torch.tensor(feature_rows)
        faces[at] = torch.tensor(face_rows)
        types[at] = torch.tensor(kinds, dtype=torch.long)
        mask[at] = True
    if name_rows:
        names[name_at] = torch.stack(name_rows)
    out = {
        "words": words, "names": names, "features": features, "types": types, "mask": mask,
        "faces": faces,
        "body": torch.tensor([m.body for m in moments], dtype=torch.float32),
        "efference": torch.tensor([m.efference for m in moments], dtype=torch.float32),
        "interoception": torch.tensor([m.interoception for m in moments], dtype=torch.float32),
        "needs": torch.tensor([[m.needs[k] for k in NEEDS] for m in moments],
                              dtype=torch.float32),
        "build": torch.tensor([list(getattr(m, "build", None) or human_vector())
                               for m in moments], dtype=torch.float32),
    }
    out["speech"], out["speech_timing"] = speech_copy(moments, tokenizer, cfg)
    if "depth" in (getattr(cfg, "modalities", None) or ()):
        # API 3: the depth encoder's input (a brain made without depth gets no such key).
        side = int(getattr(cfg, "depth_size", 32))
        out["depth"] = torch.stack([depth_input(m.observation, side) for m in moments])
    return out


def speech_copy(moments: Sequence[Moment], tokenizer, cfg) -> Tuple[torch.Tensor, torch.Tensor]:
    """The efference copy of its own speech, aligned to the window its ear hears this moment:
    ``(words, timing)``. ``words`` ``[B, SPEECH_TOKENS]``: the part of what it said that the window
    should hold by its plan (the window holds the last ``audio_samples`` of sound, a tick's worth
    more each tick, the first tick of the line's sound at ``elapsed`` 0), as token ids, padding
    where none; ``timing`` ``[B, len(SPEECH_TIMING)]``: whether the window should hold any of it,
    how much of the window that is, and how far through the line the window reaches. Zeros (and
    padding) for a moment with nothing said lately (``Moment.speech`` None)."""
    from world.api import TICK_SECONDS

    pad = tokenizer.pad_id if hasattr(tokenizer, "pad_id") else 0
    batch = len(moments)
    words = torch.full((batch, SPEECH_TOKENS), pad, dtype=torch.long)
    timing = torch.zeros(batch, len(SPEECH_TIMING))
    window = max(float(cfg.audio_samples) / max(float(cfg.sample_rate), 1.0) / TICK_SECONDS, 1.0)
    for row, moment in enumerate(moments):
        copy = getattr(moment, "speech", None)
        if copy is None or not copy.text or copy.ticks <= 0:
            continue
        low = min(max(copy.elapsed + 1 - window, 0.0), copy.ticks)
        high = min(max(copy.elapsed + 1.0, 0.0), copy.ticks)
        if high <= low:
            continue
        size = len(copy.text)
        part = copy.text[int(size * low / copy.ticks): max(int(round(size * high / copy.ticks)), 1)]
        words[row] = _words(tokenizer, part, SPEECH_TOKENS)
        timing[row] = torch.tensor([1.0, (high - low) / window, high / copy.ticks])
    return words, timing


def frame_of(obs: Observation, cfg) -> Optional[torch.Tensor]:
    """One rendered view as ``[3, H, W]`` in [0, 1] at the brain's image size."""
    if obs.view is None or not obs.view_size:
        return None
    import torch.nn.functional as F

    side = int(obs.view_size)
    pixels = torch.frombuffer(bytearray(obs.view), dtype=torch.uint8)[: side * side * 3]
    image = pixels.reshape(side, side, 3).permute(2, 0, 1).float().div(255.0)
    if side != cfg.image_size:
        image = F.interpolate(image.unsqueeze(0), size=(cfg.image_size, cfg.image_size),
                              mode="bilinear", align_corners=False)[0]
    return image
