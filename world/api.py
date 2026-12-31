"""The contract between the world and the beings that live in it.

The world (``world/``) and the brain's body (``brain/embodiment/``) are built against
this file and nothing else, so either side can change its insides freely. Everything
here is plain data: it crosses a socket as JSON (``to_dict``/``from_dict``), and the
being's view, when there is one, as raw bytes beside it.

Units: metres, seconds, radians. Positions in an observation are **egocentric** — what
a body can know from where it stands: ``bearing`` 0 is straight ahead, positive to the
left; ``elevation`` positive up. Nothing in an observation tells a being anything its
body could not sense: no object behind a wall, no thought of another agent, no global
map. What it knows of the world beyond that it has to remember.

A being acts by setting an ``Action`` every tick; the world applies it, physics and
other agents move, and the next ``Observation`` says what that led to — including the
``events`` its own actions caused, which is what a sense of agency is learned from.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

API_VERSION = 3                    # 3: skills (go_to, stop; a body's skill, hands, load) and
                                   #    a robot's senses (depth, contacts, battery,
                                   #    temperatures); 2: activities. Each additive.
TICK_SECONDS = 0.2                 # a being decides five times a second of world time
#: The largest view (and depth beside it) and film frame a being may ask for, pixels a side.
#: The brain sees at most 448 px (``brain/config.py``: the presets that borrow vision) and the
#: largest eye any tool asks for is 512 px (``scripts/screenshots.py --eye-size``); twice that
#: is room enough, and a world refuses more (a 30,000 px view alone would be 2.7 GB a frame).
MAX_VIEW = 1024


def checked_size(value: object, what: str = "view") -> int:
    """A view's or a film frame's size as a world takes it: a whole number of pixels from 0
    to ``MAX_VIEW``. ValueError for anything else (more, less, a fraction, NaN, a word, a
    yes/no), whoever asks: a being over the socket or code beside the world."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) \
            or value != int(value):
        raise ValueError(f"{what} is a whole number of pixels, not {value!r}")
    if not 0 <= value <= MAX_VIEW:
        raise ValueError(f"{what} is at most {MAX_VIEW} pixels a side (asked {int(value)})")
    return int(value)

# What a being can do with its hands and body, besides moving and speaking.
VERBS: Tuple[str, ...] = (
    "none", "grab", "drop", "put", "open", "close", "eat", "drink", "sit", "lie", "stand",
    "sleep", "wake", "point", "wave", "touch",
    # API 2 — activities: watching a screen, reading a held book, playing (a ball, a game),
    # listening (music, a radio), cooking at the stove. Appended, so every earlier index
    # keeps its meaning.
    "watch", "read", "play", "listen", "cook",
    # API 3 — skills (docs/body.md): walk to a target (round furniture, through open
    # doors, stopping within reach of it) and stop what it is doing. Appended too. The
    # robot bridge (world/robot) maps go_to to its walk_to and stop to its stop.
    "go_to", "stop",
)

# Voices from a screen or a speaker, not from someone in the room: a being hears them and
# may follow them, but nobody is speaking to it, so they are never answered.
MEDIA_SPEAKERS = frozenset({"film"})

# Where a line's words came from (``Heard.source``): a person typed them, a person's voice
# was recognised by the ASR host (``world/asr_host.py``), the household's people said them,
# or the world made them (a film or the radio, a scripted line, another being).
HEARD_SOURCES: Tuple[str, ...] = ("typed", "speech", "household", "world")
# A recognised line below this confidence is one the recogniser was unsure of (clear
# speech should score about 0.6 to 0.9): the being hears it marked unclear
# (brain/embodiment/senses.py), and the visit client and the research report say so.
UNSURE = 0.5


@dataclass
class Seen:
    """One thing in view (line of sight, inside the field of view, lit enough)."""

    id: str                        # stable while it exists: lets it re-identify things
    kind: str                      # "cup", "apple", "door", "person", "mirror", ...
    name: str = ""                 # a person's name, if it has been told / can read it
    bearing: float = 0.0
    elevation: float = 0.0
    distance: float = 0.0
    size: float = 0.0              # metres, rough
    color: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    state: Dict[str, object] = field(default_factory=dict)   # open, lit, held_by, ...
    reflection: bool = False       # seen in a mirror, not directly
    marks: List[str] = field(default_factory=list)           # visible marks on a body
    # API 3, additive: where a person's face is in the view, ``[left, top, right, bottom]``
    # as fractions of the view's side (0..1, the box may reach past an edge), when the
    # face can be seen: the head in sight, turned towards the eye, not in a mirror, and the
    # being given a view. Empty otherwise (seen from behind, a thing, no view): there is no
    # face to look at then. The life crops the view there for its people memory
    # (``brain/memory/faces.py``); nothing else reads it.
    face: List[float] = field(default_factory=list)


#: The fields ``Seen`` takes, for reading what a newer world may send.
SEEN_FIELDS = frozenset(Seen.__dataclass_fields__)


@dataclass
class Heard:
    """One line of words heard: who said it (when the voice is known), what, and from where."""

    speaker: str                   # who, if the voice is known; "" if not
    text: str
    bearing: float = 0.0
    distance: float = 0.0
    loudness: float = 1.0
    own: bool = False              # its own voice, heard back
    delay: float = 0.0             # API 3: seconds the sound took to reach it (the path,
                                   # round through an open door when a wall is in the way)
    # Where the words came from (one of HEARD_SOURCES; "" when the world does not say) and,
    # for speech, how sure the recognition was, 0..1 (None when not known). Additive within
    # API 3: absent from the wire when unset, and a client that does not know them ignores
    # them, so a line recognised from a voice can be told from a typed one.
    source: str = ""
    confidence: Optional[float] = None


@dataclass
class Sound:
    """One sound heard that is not words, and from where."""

    kind: str                      # "footsteps", "door", "crash", "rain", "motors", ...
    bearing: float = 0.0
    distance: float = 0.0
    loudness: float = 1.0
    delay: float = 0.0             # API 3, as Heard.delay


@dataclass
class Contact:
    """API 3: something touching its body, as touch sensors and joint torques feel it.

    ``part``: ``right_hand``, ``left_hand``, ``arm``, ``torso``, ``back``, ``head``,
    ``face``, ``legs``, ``seat``. ``kind``: ``touch`` (it or someone touched),
    ``grip`` (holding something), ``bump`` (a collision), ``support`` (sitting, lying),
    ``press`` (pushed or squeezed). Forces in newtons: ``force`` the steady force,
    ``impact`` the peak of a collision this tick. Whether it hurts is in ``Body.pain``
    (``world/sensors.py``: a part's limit, ISO/TS 15066's body model).
    """

    part: str
    other: str = ""                # what touches it: a thing, furniture, a body's id, "wall"
    kind: str = "touch"
    force: float = 0.0
    impact: float = 0.0


@dataclass
class Body:
    """What it feels of itself: proprioception and interoception, in natural units."""

    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # its own, felt as such
    heading: float = 0.0
    gaze: Tuple[float, float] = (0.0, 0.0)                    # yaw, pitch relative to body
    posture: str = "standing"      # standing | sitting | lying | fallen
    speed: float = 0.0
    holding: Optional[str] = None  # id of what is in its hand
    touching: List[str] = field(default_factory=list)
    energy: float = 1.0            # 0 starving .. 1 fed
    rest: float = 1.0              # 0 exhausted .. 1 rested
    health: float = 1.0
    warmth: float = 0.5            # 0 cold .. 1 hot; 0.5 comfortable
    pain: float = 0.0              # 0 none .. 1 severe, decays
    asleep: bool = False
    marks: List[str] = field(default_factory=list)            # felt only by touch
    # API 3 — skills (docs/body.md). A skill takes time; while one runs the body is busy
    # (its own walking and turning are ignored), one more may wait, others are refused.
    hands: List[Optional[str]] = field(default_factory=list)  # what each hand holds, main hand first
    carrying: float = 0.0          # kg in its hands
    skill: str = ""                # the skill under way ("" when it is not doing one)
    skill_target: Optional[str] = None
    progress: float = 0.0          # 0..1 of the skill under way
    busy: bool = False
    queued: str = ""               # the verb waiting for the skill under way to end
    # API 3 — a robot body (``world/sensors.py``). A body without a battery reads full and
    # not charging, one without thermal sensing has no temperatures. What they are felt
    # as is already above: a low battery is low ``energy``, hot actuators raise
    # ``warmth`` (and ``pain`` when too hot), faults lower ``health``, hard contact is
    # ``pain``; every contact's id is also in ``touching``.
    battery: float = 1.0           # state of charge, 0 empty .. 1 full
    charging: bool = False
    temperatures: Dict[str, float] = field(default_factory=dict)   # degrees C by part
    faults: List[str] = field(default_factory=list)                # "arms overheated"
    contacts: List[Contact] = field(default_factory=list)


@dataclass
class Media:
    """What it takes in from an activity it is doing, and only while it is doing it.

    A screen it is watching (``watch`` a TV within view and range), a page of a book it
    holds and reads (``read``), music or a radio it listens to (``listen``). Egocentric
    like everything else: nothing here if it looks away, walks off or closes the book.
    The film's own frame, when there is one, travels as bytes beside the observation
    (like ``view``), at ``frame_size`` x ``frame_size`` RGB; its sound as ``Heard`` with
    speaker ``"film"`` (dialogue, from subtitles or the soundtrack) and ``Sound``s.
    """

    source: str                    # "screen" | "book" | "music" | "computer"
    title: str = ""                # what the owner's library calls it
    item: str = ""                 # library id of the film, book or track
    position: float = 0.0          # seconds into a film or track; page number in a book
    duration: float = 0.0          # seconds, or pages
    text: str = ""                 # the subtitle on screen now, or the page's text
    playing: bool = True
    frame: Optional[bytes] = None  # the film frame it is looking at, if a screen
    frame_size: int = 0
    shared_with: List[str] = field(default_factory=list)   # who is doing it with it
    # Its computer (``docs/computer.md``): while it sits at the study desk with the computer
    # open, ``Media(source="computer")`` is the screen it reads — a page it looked up, a
    # screenful (``position`` of ``duration``) at a time like a book's, at this address. An
    # empty ``item`` is the computer waiting for a look-up. Additive: absent elsewhere.
    url: str = ""


@dataclass
class Observation:
    """Everything a body senses after a tick, with all it heard and felt since its last
    observation (see the module): what it sees, hears and feels, its own body, and the bytes
    of its view when it has eyes."""

    agent: str
    tick: int
    clock: float                   # world time of day in hours, 0..24
    day: int
    seen: List[Seen] = field(default_factory=list)
    heard: List[Heard] = field(default_factory=list)
    sounds: List[Sound] = field(default_factory=list)
    body: Body = field(default_factory=Body)
    events: List[str] = field(default_factory=list)    # what happened to it this tick
    view: Optional[bytes] = None   # first-person RGB, view_size x view_size x 3, if rendering
    view_size: int = 0
    media: List[Media] = field(default_factory=list)   # API 2: activities it is doing
    # API 3: depth aligned pixel for pixel with the view, for a body that asked for it:
    # depth_size x depth_size little-endian uint16 millimetres along the optical axis,
    # 0 = no reading (a hole, too near or too far). Bytes travel beside the JSON after the
    # view. ``camera``: the eye's calibration (``world/sensors.py``'s ``optics``: square
    # field of view in radians, lens distortion k1 and k2, stereo baseline, depth range);
    # empty for the old 90-degree pinhole eye.
    depth: Optional[bytes] = None
    depth_size: int = 0
    camera: Dict[str, float] = field(default_factory=dict)
    # API 3: a safety layer between the brain and a robot body (``world/robot/``) refused
    # or clipped what was asked this tick: the body did not do what was sent. For learning
    # only (the efference loss masks the tick), never perceived; the worlds leave it False.
    limited: bool = False
    # A video call through the house's tablet (``world/video_call.py``) that it is on, or a ring it
    # began: ``{"state": "on"|"ringing", "with", "by": "owner"|"being", "began", "seconds"}``. For the
    # research record only (who, when, how long, who began it), never perceived: the brain does not
    # read it. Empty when there is none, and then left out of the JSON.
    call: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        """The observation as JSON-ready data. The bytes (view, depth, film frames) are left
        out: they travel beside it. Newer fields that are unset are left out too, so an older
        client is sent exactly what it always was."""
        data = asdict(self)
        data.pop("view", None)
        data.pop("depth", None)
        if not data.get("limited"):
            data.pop("limited", None)             # only a robot bridge ever sets it
        if not data.get("call"):
            data.pop("call", None)                # no call: the old protocol, exactly
        for seen in data.get("seen", []):
            if not seen.get("face"):
                seen.pop("face", None)            # no face in view: the old protocol, exactly
        for heard in data.get("heard", []):
            if not heard.get("source"):
                heard.pop("source", None)         # unset: the old protocol, exactly
            if heard.get("confidence") is None:
                heard.pop("confidence", None)
        for media in data.get("media", []):
            media.pop("frame", None)      # bytes travel beside the JSON, like the view
        return data

    @staticmethod
    def from_dict(data: Dict[str, object], view: Optional[bytes] = None,
                  depth: Optional[bytes] = None) -> "Observation":
        """An observation from its JSON (``to_dict``) and the bytes that came beside it.
        Fields this version does not know (a newer world's) are dropped; without depth bytes
        the depth size is 0."""
        data = dict(data)
        data.pop("depth", None)
        data["seen"] = [s if isinstance(s, Seen) else
                        Seen(**{**{k: v for k, v in s.items() if k in SEEN_FIELDS},
                                "color": tuple(s.get("color", (0.5, 0.5, 0.5)))})
                        for s in data.get("seen", [])]
        heard_fields = Heard.__dataclass_fields__                   # a newer world may say more
        data["heard"] = [h if isinstance(h, Heard) else Heard(**{k: v for k, v in h.items() if k in heard_fields})
                         for h in data.get("heard", [])]
        data["sounds"] = [Sound(**s) for s in data.get("sounds", [])]
        body = dict(data.get("body", {}))
        for name in ("position", "gaze"):
            if name in body:
                body[name] = tuple(body[name])
        known = Contact.__dataclass_fields__
        body["contacts"] = [c if isinstance(c, Contact) else Contact(**{k: v for k, v in c.items() if k in known})
                            for c in body.get("contacts", [])]
        data["body"] = Body(**body)
        data["media"] = [Media(**m) for m in data.get("media", [])]
        if depth is None:
            data["depth_size"] = 0
        return Observation(**data, view=view, depth=depth)


@dataclass
class Action:
    """One tick's intent. Every field is optional; the default is to stand still."""

    forward: float = 0.0           # -1 back .. 1 walk forward
    strafe: float = 0.0            # -1 right .. 1 left
    turn: float = 0.0              # -1 right .. 1 left, scaled by max turn rate
    look: Tuple[float, float] = (0.0, 0.0)   # change of gaze yaw, pitch (radians per tick)
    verb: str = "none"             # one of VERBS
    target: Optional[str] = None   # id of the thing the verb is for
    say: Optional[str] = None      # words spoken aloud this tick (heard by those near)
    item: Optional[str] = None     # API 3: which held thing put/drop/eat/drink use (two hands)
    # What its computer shows now (``docs/computer.md``): a page its look-up brought back
    # through the house's web gateway, ``{"title", "text", "url"}``. The world puts it on the
    # screen only while it sits at its open computer; the next observation's media carries
    # it. The world itself never reaches the internet. Additive: None everywhere else.
    page: Optional[Dict[str, str]] = None

    def to_dict(self) -> Dict[str, object]:
        """The action as JSON-ready data; ``page`` only when there is one."""
        data = asdict(self)
        if data.get("page") is None:
            data.pop("page", None)        # only a being at its computer ever sends one
        return data

    @staticmethod
    def from_dict(data: Dict[str, object]) -> "Action":
        """An action from its JSON (``to_dict``). Fields this version does not know (a newer
        being's: the API grows by addition) are dropped, as ``Observation.from_dict`` drops a
        newer world's."""
        data = {k: v for k, v in dict(data).items() if k in Action.__dataclass_fields__}
        if "look" in data:
            data["look"] = tuple(data["look"])
        return Action(**data)


class WorldClient:
    """What a being's body needs from a world — in-process or over the network.

    ``world.server`` serves this over a socket; ``world.World`` implements it in
    process. A fake for tests implements the same three methods.
    """

    def join(self, name: str, kind: str = "being") -> Observation:          # pragma: no cover
        """Put a body called ``name`` into the world as ``kind`` ("being" or "visitor");
        returns its first observation."""
        raise NotImplementedError

    def act(self, name: str, action: Action) -> Observation:                # pragma: no cover
        """Set this tick's action; returns the observation after the world stepped."""
        raise NotImplementedError

    def leave(self, name: str) -> None:                                      # pragma: no cover
        """Take ``name``'s body out of the world."""
        raise NotImplementedError
