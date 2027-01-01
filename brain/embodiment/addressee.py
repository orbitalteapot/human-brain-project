"""Whom a line is said to: the being answers the line most likely meant for it.

The being hears everyone in the house: its owner, a researcher on a visit, and the
household talking among themselves. Answering whoever spoke last let household chatter
win over a researcher's question. ``Addressee`` scores every line heard in a moment by
cues a listener has — its own senses and its own recent talk, never the world's truth —
and the being answers the best one, if that one is likely meant for it at all. Lines
between other people are heard and perceived (they reach it like any sound of the
house), not answered.

The cues, each a number times its weight (``Weights``; ``docs/research/household.md``):

==================  ==================================================================
``names_it``        the line calls it by its name — the name it has **learned** it is
                    called (``own_name``), never one handed to it: 1 as a vocative
                    ("Nova, ..." · "..., Nova?" · "hey Nova"), 0.5 when that name is
                    written elsewhere in the line as a name (capitalised). Before it has
                    learned a name, nothing names it.
``names_other``     the line calls someone else by a name it knows (a name it has heard
                    a speaker go by or seen on a face), and not it: 1 vocative, 0.5
                    named elsewhere. The speaker's own name does not count.
``facing``          the speaker, if it sees them, faces it: the cosine of how far they
                    are turned from it (1 facing it, 0 side-on, -1 back turned); 0 when
                    it does not see them.
``near``            1 within ``near`` metres, -1 at ``far`` and beyond, linear between.
``reply``           it spoke to this speaker within ``reply_seconds`` (1), or last said
                    something to no one in particular (0.5): the line likely answers it.
``reply_to_other``  someone else called this speaker by name within ``reply_seconds``
                    (earlier in the same moment included): the line likely answers them.
``engaged``         it is talking with someone else (it answered them, or they called it
                    by name, within ``reply_seconds``): 1 for anyone outside that
                    conversation.
``loud``            a voice raised for its distance (an exclamation: about 1), or muffled
                    by walls (below 0): ``loudness * (1 + distance) - 1``, clipped to
                    [-1, 1].
``recency``         0 for the first line of the moment, 1 for the last (one line: 1).
``owner``           the speaker is its owner.
``participant``     the speaker takes part in an open research session — a hook: the
                    life passes the names when it has a research record
                    (``Living._session_participants``); otherwise nobody is.
``alone``           the speaker is the only one else it perceives (no other person seen,
                    none heard this moment): a line then is likely said to it.
``aside``           the line is said to the room, by its non-verbal cues alone (never
                    its words): others are about (not ``alone``), and the speaker is
                    someone it is not talking with (no ``reply``, not a partner, its
                    name not said), neither its owner nor a participant nor face to
                    face with it (within 1.5 m and turned to it): 1. Its weight is more
                    than every other cue but its name can add, so such a line is
                    heard, not answered.
==================  ==================================================================

**Its name is learned by being called it**, from where words stand and how often, never from
what any word means (no list of greetings or words of address). No one tells it its name (the
household's record of what people call it, ``brain/embodiment/identity.py``, never reaches it).
A line it answered counts each word at its edges written as a name (``_edges``: a clause alone at
its start or end, the last word of its first clause, the first of its last: "Nova, come here",
"hey Nova, ...", "good morning, Nova!") that is no name it knows to be someone else's nor the
speaker's own as being called that (``called_it``); lines it heard and did not answer count the
same words as said elsewhere (``elsewhere``). Once one word has been heard so at least
``NAME_EVIDENCE`` times, more than half the times it was called anything, and more than twice as
often to it as elsewhere (a word everyone says at a line's start is no one's name), it is the name
it answers to (``own_name``); a new name people start to use takes over the same way. Kept across
restarts (``state``). A line calls a name it knows (``names_it``, ``names_other``) when the name
stands at the line's edges so.

Score = the sum of weight x cue. A line scoring below ``threshold`` is not for it. The
best line wins; ties go to the owner's line, then to the later line. Deterministic: no
chance anywhere, the same moment and history always give the same choice.

One person speaking to it as before is answered as before: a line with no cue against
it scores about 0, above the threshold. What is no longer answered: a line that calls
someone else by name, answers someone else, comes from someone far off with their back
turned to it, or cuts into a conversation it is having with someone else — unless that
person is close, faces it, or names it — and a remark said to the room by someone it is
not talking with. The household says such things as they go about their day; answering
each one began a conversation the being had not chosen (``docs/soak.md``, finding A).
It still starts talking whenever it likes (its own words are its action's, not this
choice), and a line said to it after that is a reply.
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Callable, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from world.api import MEDIA_SPEAKERS, TICK_SECONDS

_CLAUSES = re.compile(r"[,.!?;:\u2014\u2013]+|\s-\s")
#: How many times it must be called a word before it takes that word as its name.
NAME_EVIDENCE = 3
#: Within this many metres and turned to it, a speaker is face to face with it (``aside``).
FACE_TO_FACE = 1.5


@dataclass(frozen=True)
class Weights:
    """How much each cue counts (see the module's table), and the threshold below which a
    line is not answered. The owner's settings; ``docs/research/household.md``."""

    names_it: float = 4.0
    names_other: float = -4.0
    facing: float = 1.5
    near: float = 1.0
    reply: float = 2.0
    reply_to_other: float = -2.0
    engaged: float = -1.5
    loud: float = 0.5
    recency: float = 0.25
    owner: float = 1.0
    participant: float = 1.0
    alone: float = 0.5
    aside: float = -5.0
    threshold: float = -1.0

    def to_dict(self) -> Dict[str, float]:
        """The weights as a mapping: the form ``from_dict`` reads."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Dict[str, float]) -> "Weights":
        """Weights from a mapping (a settings file): the defaults, with these changed.
        Raises ValueError for a name that is not a weight."""
        names = set(cls.__dataclass_fields__)
        unknown = sorted(set(values) - names)
        if unknown:
            raise ValueError(f"not addressee weights: {', '.join(unknown)}; they are {', '.join(sorted(names))}")
        return cls(**{k: float(v) for k, v in values.items()})


@dataclass
class Scored:
    """One line heard in a moment, with its cues and score."""

    index: int
    speaker: str
    text: str
    cues: Dict[str, float]
    score: float
    chosen: bool = False

    def to_dict(self) -> Dict[str, object]:
        """The scored line as a mapping, numbers rounded (``explain``: for the record and the
        page)."""
        return {"speaker": self.speaker, "text": self.text, "score": round(self.score, 4),
                "cues": {k: round(v, 4) for k, v in self.cues.items()}, "chosen": self.chosen}


@dataclass
class Addressee:
    """Chooses which heard line to answer (``choose``), keeping the little it needs of the
    recent past: what it said and to whom, who called whom by name, the names it knows."""

    weights: Weights = field(default_factory=Weights)
    near: float = 1.5                      # metres: as near as it gets
    far: float = 6.0                       # metres: as far as it gets
    reply_seconds: float = 12.0            # how long a line still counts as a reply
    names: Set[str] = field(default_factory=set)       # names it knows (lowercase)
    last: List[Scored] = field(default_factory=list)  # the last moment's lines, scored
    _said: Deque[Tuple[int, Optional[str]]] = field(default_factory=lambda: deque(maxlen=32))
    _partners: Dict[str, int] = field(default_factory=dict)       # speaker -> last tick talking with it
    _called: Deque[Tuple[int, str, str]] = field(default_factory=lambda: deque(maxlen=64))
    called_it: Dict[str, int] = field(default_factory=dict)  # words it was called by, how often
    elsewhere: Dict[str, int] = field(default_factory=dict)  # the same words in lines it did not answer

    # ---------------------------------------------------------- its own name --
    @property
    def own_name(self) -> Optional[str]:
        """The name it has learned it is called (lowercase), or None: of the words it was called by
        more than twice as often as they were said in lines it did not answer (said to it, not to
        everyone), the one heard most, once heard so ``NAME_EVIDENCE`` times and more than half the
        times it was called any of them. Never handed to it."""
        specific = {w: c for w, c in self.called_it.items() if c > 2 * self.elsewhere.get(w, 0)}
        if not specific:
            return None
        word, count = max(specific.items(), key=lambda item: (item[1], item[0]))
        if count < NAME_EVIDENCE or 2 * count <= sum(specific.values()):
            return None
        return word

    def _was_called(self, text: str, speaker: str, counts: Optional[Dict[str, int]] = None) -> None:
        """A line it answered: each word at its edges (``_edges``) written as a name, that is no one
        else's name it knows and not the speaker's, counts as what it is called (``counts``: into
        ``called_it``, or ``elsewhere`` for a line it did not answer)."""
        counts = self.called_it if counts is None else counts
        mine = self.own_name
        for word in _edges(text):
            low = word.lower()
            if (not word[:1].isupper() or not word.replace("-", "").isalpha() or low == (speaker or "").lower()
                    or (low in self.names and low != mine)):
                continue
            counts[low] = counts.get(low, 0) + 1
            if len(counts) > 64:                          # keep the most heard
                keep = sorted(counts.items(), key=lambda item: -item[1])[:32]
                counts.clear()
                counts.update(keep)

    # ---------------------------------------------------------------- choosing --
    def choose(self, obs, lines: Optional[Sequence] = None, name: Optional[str] = None,
               owner: str = "", participants: Iterable[str] = ()):
        """The line of ``obs.heard`` (or ``lines``, a subset of it) to answer, or None
        when none is likely meant for it. ``name``: a name to answer to, for a test or a
        study that sets one; a life gives none, and it answers to the name it has learned
        it is called (``own_name``). ``owner``: its owner's name; ``participants``: the
        names of the people in an open research session. Call once per observation: it
        also remembers, and learns what it is called from the line it answers."""
        tick = int(getattr(obs, "tick", 0) or 0)
        heard = list(getattr(obs, "heard", []) or [])
        name = name or self.own_name
        self._learn_names(obs, name)
        self._own_lines(heard, tick)
        if lines is None:
            lines = [h for h in heard if h.text and not h.own and h.speaker not in MEDIA_SPEAKERS]
        lines = list(lines)
        within = max(1, int(round(self.reply_seconds / TICK_SECONDS)))
        participants = {p for p in participants if p}
        mine = (name or "").strip().lower()
        scored: List[Scored] = []
        for i, line in enumerate(lines):
            cues = self.cues(obs, line, i, lines, tick, within, mine, owner, participants)
            score = sum(getattr(self.weights, k) * v for k, v in cues.items())
            scored.append(Scored(i, line.speaker, line.text, cues, score))
        self.last = scored
        best = None
        for s in scored:
            if s.score < self.weights.threshold:
                continue
            key = (round(s.score, 9), owner != "" and s.speaker == owner, s.index)
            if best is None or key > best[0]:
                best = (key, s)
        # What this moment tells it about who talks to whom (after scoring: a moment's
        # lines are judged against the past, and each other's names, not themselves).
        for line in lines:
            called = self._vocatives(line.text, line.speaker)
            for who in called:
                self._called.append((tick, line.speaker, who))
            if mine and (mine in called or self._mentions(line.text, mine)):
                self._partners[line.speaker] = tick
        if best is None:
            for line in lines:                            # none for it: what is said elsewhere
                self._was_called(line.text, line.speaker, self.elsewhere)
            return None
        chosen = best[1]
        chosen.chosen = True
        self._partners[chosen.speaker] = tick
        self._said.append((tick, chosen.speaker))
        self._was_called(chosen.text, chosen.speaker)     # what it is called, learned by being called
        for line in lines:                                # and the same words said elsewhere
            if line is not lines[chosen.index]:
                self._was_called(line.text, line.speaker, self.elsewhere)
        return lines[chosen.index]

    def cues(self, obs, line, index: int, lines: Sequence, tick: int, within: int, mine: str,
             owner: str, participants: Set[str]) -> Dict[str, float]:
        """The cues of one line (see the module's table), each a plain number."""
        speaker = line.speaker or ""
        text = line.text or ""
        others = {n for n in self.names if n != mine and n != speaker.lower()}
        called = self._vocatives(text, speaker, extra=(mine,) if mine else ())
        names_it = names_other = 0.0
        if mine and mine in called:
            names_it = 1.0
        elif called & others:
            names_other = 1.0
        else:
            said_mine = bool(mine) and self._mentions(text, mine)
            names_it = 0.5 if said_mine else 0.0
            if not said_mine and any(self._mentions(text, n) for n in others):
                names_other = 0.5
        seen = _seen_of(line, getattr(obs, "seen", []) or [])
        facing = 0.0
        if seen is not None and isinstance(seen.state, dict) and "facing" in seen.state:
            try:
                facing = math.cos(float(seen.state["facing"]))
            except (TypeError, ValueError):
                facing = 0.0
        distance = float(line.distance or 0.0)
        span = max(self.far - self.near, 1e-6)
        near = max(-1.0, min(1.0, 1.0 - 2.0 * (distance - self.near) / span))
        reply = 0.0
        recent = [(t, to) for t, to in self._said if tick - t <= within]
        if recent:
            to = recent[-1][1]
            reply = 1.0 if to == speaker else (0.5 if to is None else 0.0)
        partners = {s for s, t in self._partners.items() if tick - t <= within}
        is_owner = bool(owner) and speaker == owner
        # Face to face (close, turned to it) a remark is said to it, whatever its words: a
        # visitor standing before it telling it something is talking to it, not to the room.
        face_to_face = facing > 0.7 and distance <= FACE_TO_FACE
        # Alone with the speaker: no one else it sees, none else heard this moment.
        around = {getattr(s, "name", "") for s in getattr(obs, "seen", []) or []
                  if getattr(s, "kind", "") == "person" and not getattr(s, "reflection", False)}
        around |= {h.speaker for h in lines if h.speaker}
        alone = 1.0 if not (around - {speaker}) else 0.0
        aside = 1.0 if (names_it == 0.0 and reply == 0.0 and speaker not in partners and not alone
                        and not is_owner and speaker not in participants and not face_to_face) else 0.0
        reply_to_other = 0.0
        low = speaker.lower()
        if low:
            for t, caller, who in self._called:
                if tick - t <= within and who == low and caller != speaker:
                    reply_to_other = 1.0
            for earlier in lines[:index]:
                if earlier.speaker != speaker and low in self._vocatives(earlier.text, earlier.speaker):
                    reply_to_other = 1.0
        engaged = 1.0 if partners and speaker not in partners else 0.0
        loud = max(-1.0, min(1.0, float(line.loudness or 0.0) * (1.0 + distance) - 1.0))
        recency = 1.0 if len(lines) == 1 else index / (len(lines) - 1)
        return {"names_it": names_it, "names_other": names_other, "facing": facing, "near": near,
                "reply": reply, "reply_to_other": reply_to_other, "engaged": engaged, "loud": loud,
                "recency": recency, "owner": 1.0 if is_owner else 0.0,
                "participant": 1.0 if speaker and speaker in participants else 0.0,
                "alone": alone, "aside": aside}

    def explain(self) -> List[Dict[str, object]]:
        """The last moment's lines with their cues and scores (for the record, the page)."""
        return [s.to_dict() for s in self.last]

    # --------------------------------------------------------------- keeping --
    def state(self) -> Dict[str, object]:
        """What to keep across a restart: the names it knows, and the words it was called by
        (from which its own name is learned). The rest is of the last few seconds, counted in
        ticks a new run starts again from."""
        return {"names": sorted(self.names), "called_it": dict(self.called_it), "elsewhere": dict(self.elsewhere)}

    def load_state(self, state: Optional[Dict[str, object]]) -> None:
        """Take back the names ``state`` kept (as many as ``_know`` would have learned) and the
        words it was called by."""
        state = state or {}
        self.called_it = {str(k): int(v) for k, v in (state.get("called_it") or {}).items()}
        self.elsewhere = {str(k): int(v) for k, v in (state.get("elsewhere") or {}).items()}
        mine = self.own_name or ""
        for name in state.get("names") or []:
            self._know(str(name), mine)

    # -------------------------------------------------------------- remembering --
    def _learn_names(self, obs, name: Optional[str]) -> None:
        """The names of others it meets: speakers it hears and people it sees (not a reflection,
        which may be itself), never the name it answers to."""
        mine = (name or "").strip().lower()
        if mine:
            self.names.discard(mine)
        for h in getattr(obs, "heard", []) or []:
            if h.speaker and not h.own and h.speaker not in MEDIA_SPEAKERS:
                self._know(h.speaker, mine)
        for s in getattr(obs, "seen", []) or []:
            if (getattr(s, "kind", "") == "person" and getattr(s, "name", "")
                    and not getattr(s, "reflection", False)):
                self._know(s.name, mine)

    def _know(self, who: str, mine: str) -> None:
        low = who.strip().lower()
        if low and low != mine and len(self.names) < 500:
            self.names.add(low)

    def _own_lines(self, heard: Sequence, tick: int) -> None:
        """Its own voice heard back: it said something. If it was not an answer it chose in
        the last few ticks, it was said to no one in particular."""
        if not any(h.own and h.text for h in heard):
            return
        if self._said and tick - self._said[-1][0] <= 5:
            return
        self._said.append((tick, None))

    # ------------------------------------------------------------------ names --
    def _vocatives(self, text: str, speaker: str = "", extra: Iterable[str] = ()) -> Set[str]:
        """The names (lowercase) a line calls out to: a name it knows at the line's edges
        (``_edges``: "Nova, ...", "hey Nova, ...", "..., Marit"), written as a name (capitalised) unless
        it is a clause of its own ("the owner" at a line's end calls no one)."""
        clauses = [c for c in (c.split() for c in _CLAUSES.split(text or "")) if c]
        alone = {c[0].lower() for c in clauses if len(c) == 1}
        edges = {word.lower() for word in _edges(text) if word[:1].isupper()} | alone
        known = set(self.names) | {e for e in extra if e}
        return {n for n in edges & known if n != (speaker or "").lower()}

    @staticmethod
    def _mentions(text: str, name: str) -> bool:
        """The name said somewhere in the line, written as a name (capitalised): "the
        owner" in "a question for the owner" is not Owner."""
        if not name:
            return False
        for match in re.finditer(r"(?<![\w'])" + re.escape(name) + r"(?![\w'])", text or "", re.IGNORECASE):
            if match.group(0)[:1].isupper():
                return True
        return False


def _edges(text: str) -> List[str]:
    """The words at a line's edges, where a name it is called by stands ("Nova, come here", "hey
    Nova, ...", "good morning, Nova!", "okay, Nova, come"): a clause of one word, the last word of its
    first clause and the first word of its last (clauses cut at punctuation). By position alone: no
    word's meaning is read."""
    clauses = [c.split() for c in _CLAUSES.split(text or "")]
    clauses = [c for c in clauses if c]
    if not clauses:
        return []
    words = [clauses[0][-1], clauses[-1][0]]
    words += [c[0] for c in clauses if len(c) == 1]
    return list(dict.fromkeys(w.strip("'\"()[]") for w in words if w.strip("'\"()[]")))


def _seen_of(line, seen: Sequence):
    """The person it sees speaking this line: by the name it knows them by, else the one
    in the voice's direction (within 0.35 rad and 1.2 m); None if it does not see them."""
    people = [s for s in seen if getattr(s, "kind", "") == "person" and not getattr(s, "reflection", False)]
    if line.speaker:
        named = [s for s in people if s.name == line.speaker]
        if named:
            return min(named, key=lambda s: s.distance)
    best, best_key = None, None
    for s in people:
        turn = abs((s.bearing - line.bearing + math.pi) % (2 * math.pi) - math.pi)
        gap = abs(s.distance - line.distance)
        if turn <= 0.35 and gap <= 1.2:
            key = turn + 0.3 * gap
            if best_key is None or key < best_key:
                best, best_key = s, key
    return best


def session_participants(record) -> Set[str]:
    """The names in the open research sessions of a life's record (a ``Capture`` or a
    ``ResearchRecord``; anything with ``open_sessions``), the household excepted; an
    empty set when there is none. The hook ``Living`` uses for the ``participant`` cue."""
    record = getattr(record, "record", record)
    sessions = getattr(record, "open_sessions", None) or {}
    names: Set[str] = set()
    try:
        for info in list(sessions.values()):
            for p in info.get("participants", []) or []:
                if isinstance(p, dict) and p.get("name") and p.get("role", "") != "household":
                    names.add(str(p["name"]))
    except (AttributeError, TypeError):
        return set()
    return names


ParticipantsHook = Callable[[], Iterable[str]]
