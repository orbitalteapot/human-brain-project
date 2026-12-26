"""People: who it has met, recognised again from the second meeting on, for good.

Recognising someone is *retrieval*, not training. The first time it meets a person it
keeps a record — what their voice sounds like, what they look like, the name once
told, what they said about themselves and who they are to others — and the next time
they appear it looks them up: nearest neighbour against every person's stored views,
with a threshold calibrated on the people it has actually met. Nothing waits for sleep;
the second meeting is recognised the moment it starts.

**Cues.** A person is matched on whatever this moment offers, each cue scored against
that person's stored *exemplars* (several views kept apart, not averaged: a voice tired
and rested, a face in two lights):

* ``voice`` — the sound of their speech (``brain/memory/voice.py``), from a microphone;
* ``speaker:<digest>`` — their **voice print**: a borrowed speaker-verification model's
  embedding of their speech, averaged over meetings, scored by cosine with thresholds
  per person and per number of people known (``brain/memory/voiceprint.py``). For
  anyone with a print it decides instead of the signature, which is kept beside it for
  when no machine serves the model;
* ``world`` — how their body looks in the world (``Seen``: colour, height, marks);
* ``face:<fingerprint>`` — their face as its own eyes saw it: the world says where a
  face turned towards it is in its view (``Seen.face``), and the life crops it there and
  asks the borrowed vision encoder on the feature hosts for its features
  (``brain/memory/faces.py``; ``<fingerprint>`` the encoder's weights', so two encoders'
  views are never compared). Enrolment takes the owner's from a photo or a camera;
* ``name`` — a name heard or told: the world names a speaker once introduced, and
  everyone knows a visitor (the owner) by name; a matching name is strong evidence, a
  different name strong evidence against;
* ``track`` — the world's opaque id for a body (``p1``, ``p2`` ...), stable while that
  body exists: the same id in the same run is the same person (following someone with
  your eyes), never a claim across runs.

Each similarity becomes evidence ``(s - threshold) / width`` (clipped), the evidence
adds across cues, and the best person with positive total is who this is — when only a
voice or a look decides, by a clear margin (``MARGIN``) over the next best, because a
wrong name is worse than "not sure who you are"; otherwise it is someone new, and a
record is made — one meeting is enough. A record made in doubt is folded into the right
one when the person says their name (``introduce``), if what it knows of them agrees.

**Who says who they are.** A name is a claim; what decides is what it perceives of them.
Voice (its signature and its print) and face are *biometric* cues; a look (colour,
height, marks: clothes change) is not; ``CONTRADICT`` is how far below a cue's threshold
(in evidence) a biometric cue says "not them".

* *A name the world gives* (the world's account of a body, the keyboard as its owner's
  channel) counts as ``NAME_EVIDENCE`` for the person of that name only when no biometric
  cue of the moment contradicts them: a name never outweighs a voice or a face that says
  someone else. Then it is not them; nor is a new record given their name: it is made
  nameless, holding the name as a claim (``Person.claims``: "says they are Alex", not
  confirmed), so their name still finds them and the claimant's views never join theirs.
  One exception: a face space in which it holds only views from before they were met
  (enrolment: a photo, a camera) does not contradict, because a world may draw them
  otherwise (in the house a visitor's face is their avatar's, drawn by their name); the
  first face seen of them in the life joins their views, and contradicts from then on.
* *A name said* ("I'm Alex": ``heard``, ``introduce``) folds a record into the one that
  already has the name only when the two agree: at least one cue they share, the
  biometric ones together for it (positive evidence), none against it. With no biometric
  cue to compare, a look that agrees is enough for anyone but its owner, who is confirmed
  by a voice or a face alone. Otherwise the speaker keeps their own record and the name
  as a claim, and nothing of theirs is added to the named person. Without anyone of that
  name, the name is theirs (a newcomer introducing themselves).
* *What is learned*: a view joins a person's exemplars, and is recorded for calibration,
  only when the match is sure, and never a biometric cue that contradicts them (a known
  person in a new coat whose voice agrees keeps the new look; a voice that says "not
  them" is never added to their print).

**Calibration**, per cue: every confirmed recognition (confirmed by a name or a track,
or by strong evidence) records how similar the new view was to that person's stored
views (genuine) and to everyone else's (impostor). The threshold is the one that
minimises misses plus three times false matches on those records — wrongly merging two
people is worse than meeting someone twice — blended with a prior until there are
enough. It changes with every meeting.

**What a person's record holds**: name and aliases, whether this is its person (the
owner, "the one who made me", enrolled before birth by ``scripts/enrol_owner.py``),
first met, last seen, meetings (a gap of ``MEETING_GAP`` seconds starts a new one),
utterances, facts they told it about themselves (verbatim, with when), relationships
("my sister Ingrid"), and a vector in the brain's own memory space — the hippocampal
summary of moments with them — which is what reaches the workspace as their token.

Errors are measured, not assumed (``brain/eval/memory.py``): hits after one meeting,
false matches against sound-alikes and strangers, wrongly merged and wrongly split
people.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import voice as voices
from .voiceprint import VoicePrints, is_print, leave_one_out            # voiceprint

MEETING_GAP = 600.0              # seconds unseen and unheard before a new meeting begins
#: Beside ``people.json``: how many ids it has given, written the moment one is given. The
#: lifelog names a person by their id from their first word, and the store is saved only at
#: night and on a clean stop; without this a crash in the day gave the ids of the people met
#: that day to the next people met, and their words to them (``load`` reads the larger).
ISSUED = "issued.json"
EXEMPLARS = 16                   # views kept per person per cue
NAME_EVIDENCE = 8.0
TRACK_EVIDENCE = 6.0
CLIP = 4.0
#: A biometric cue (voice, voice print, face) at or below this much evidence (widths under
#: its threshold) says this is not them: a name never outweighs it (see the module).
CONTRADICT = 2.0
#: With only voice or looks to go on, the best match must beat the next by this much
#: evidence, or it is "not sure who" — a wrong name is worse than asking.
MARGIN = 1.5
#: Per cue: prior threshold, width (similarity units per unit of evidence).
PRIORS: Dict[str, Tuple[float, float]] = {
    "voice": (0.40, 0.10),
    "world": (0.80, 0.08),
    "face": (0.75, 0.08),
}

RELATIONS = ("sister", "brother", "mother", "mum", "mom", "father", "dad", "son", "daughter",
             "wife", "husband", "partner", "girlfriend", "boyfriend", "friend", "boss",
             "grandmother", "grandma", "grandfather", "grandpa", "aunt", "uncle", "cousin",
             "neighbour", "neighbor", "colleague", "child", "baby", "cat", "dog")
NOT_NAMES = frozenset("""sorry fine good here back home not sure okay ok glad happy tired hungry
so just going the a an in on at very really still also only afraid busy ready done late
cold hot sad well alright right new old from with your yours""".split())
_NAME = r"([A-Z][a-zA-Z'\-]+)"
INTRODUCTIONS = re.compile(r"\b(?:i'm|i am|my name is|my name's|call me|this is|it's)\s+" + _NAME,
                           re.IGNORECASE)
RELATION_MINE = re.compile(r"\bmy\s+(" + "|".join(RELATIONS) + r")(?:'s name is|'s called|,)?\s+"
                           r"(?:is\s+(?:called\s+)?)?" + _NAME, re.IGNORECASE)
RELATION_THEIRS = re.compile(_NAME + r"\s+is\s+my\s+(" + "|".join(RELATIONS) + r")\b",
                             re.IGNORECASE)
FIRST_PERSON = re.compile(r"^\s*(?:i|i'm|i've|i'd|i'll|my|mine|we|we're|our)\b", re.IGNORECASE)


def space_of(cue: str) -> str:
    """The calibration family of a cue: ``face:<fingerprint>`` calibrates as ``face``."""
    return cue.split(":", 1)[0]


def biometric(cue: str) -> bool:
    """Whether ``cue`` is of the body itself (a voice, a voice print, a face), not of how they
    are dressed (``world``) or where they are (``track``)."""
    return cue == "voice" or is_print(cue) or space_of(cue) == "face"


def similarities(cue: str, query: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Similarity of ``query`` to each stored view of one cue."""
    if len(bank) == 0:
        return np.zeros(0, dtype=np.float32)
    if cue == "voice":
        return voices.similarities(query, bank)
    if cue == "world":
        # Colour channels in 0..1, height in metres/2, marks: a few percent apart is
        # the same look; a different shirt or a head shorter is not.
        difference = np.asarray(bank, np.float32) - np.asarray(query, np.float32)[None, :]
        return np.exp(-(difference * difference).sum(axis=1) / 0.02)
    query = np.asarray(query, np.float32)
    bank = np.asarray(bank, np.float32)
    norms = np.linalg.norm(bank, axis=1) * max(float(np.linalg.norm(query)), 1e-9)
    return (bank @ query) / np.maximum(norms, 1e-9)


def appearance(seen) -> np.ndarray:
    """How a body looks in the world, from a ``Seen``: its colour, height, marks."""
    color = list(getattr(seen, "color", (0.5, 0.5, 0.5)))[:3]
    size = float(getattr(seen, "size", 0.0) or 0.0)
    marks = 1.0 if getattr(seen, "marks", None) else 0.0
    return np.asarray(color + [size / 2.0, 0.1 * marks], dtype=np.float32)


def introduced_name(text: str) -> str:
    """The name a speaker gives for themselves in ``text`` ("I'm Marit"), or ""."""
    for match in INTRODUCTIONS.finditer(text):
        name = match.group(1).strip("'-")
        if name.lower() not in NOT_NAMES and name[:1].isupper():
            return name
    return ""


def relationships_in(text: str) -> List[Tuple[str, str]]:
    """``(relation, name)`` pairs the speaker states about themselves."""
    found = []
    for match in RELATION_MINE.finditer(text):
        if match.group(2)[:1].isupper() and match.group(2).lower() not in NOT_NAMES:
            found.append((match.group(1).lower(), match.group(2)))
    for match in RELATION_THEIRS.finditer(text):
        if match.group(1)[:1].isupper() and match.group(1).lower() not in NOT_NAMES:
            found.append((match.group(2).lower(), match.group(1)))
    return found


def self_statements(text: str) -> List[str]:
    """The sentences of ``text`` in which the speaker says something about themselves."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip() and FIRST_PERSON.match(s)
            and not s.strip().endswith("?")]


# ------------------------------------------------------------------ calibration
class Calibration:
    """A cue's same-person threshold, learned from the people it has met."""

    def __init__(self, prior: float, width: float, keep: int = 400):
        self.prior, self.width = float(prior), float(width)
        self.genuine: Deque[float] = deque(maxlen=keep)
        self.impostor: Deque[float] = deque(maxlen=keep)
        self._threshold: Optional[float] = None
        self.frozen = False                       # the no-update control

    def record(self, genuine: Sequence[float] = (), impostor: Sequence[float] = ()) -> None:
        """Add confirmed scores: genuine (a view against the same person's views) and impostor
        (against everyone else's). The threshold is fitted again when next read. Does nothing when
        frozen."""
        if self.frozen:
            return
        self.genuine.extend(float(g) for g in genuine)
        self.impostor.extend(float(i) for i in impostor)
        self._threshold = None

    @property
    def threshold(self) -> float:
        """The similarity at which this cue says "same person" (fitted lazily)."""
        if self._threshold is None:
            self._threshold = self._fit()
        return self._threshold

    def _fit(self) -> float:
        """The threshold from the recorded scores: the value that minimises misses plus three
        times false matches, blended with the prior by ``n / (n + 10)``, where ``n`` is the
        smaller of the two counts. The prior alone until each side has three."""
        g, i = np.asarray(self.genuine), np.asarray(self.impostor)
        n = min(len(g), len(i))
        if n < 3:
            return self.prior
        candidates = np.unique(np.concatenate([g, i, [self.prior]]))
        miss = (g[None, :] < candidates[:, None]).mean(axis=1)
        false = (i[None, :] >= candidates[:, None]).mean(axis=1)
        cost = miss + 3.0 * false                  # merging two people is the worse mistake
        best = candidates[np.flatnonzero(cost == cost.min())]
        fitted = float(best.mean())
        share = n / (n + 10.0)
        return share * fitted + (1.0 - share) * self.prior

    def evidence(self, similarity: float) -> float:
        """One similarity as evidence: how far above the threshold, in widths, clipped."""
        return float(np.clip((similarity - self.threshold) / self.width, -CLIP, CLIP))

    def state(self) -> Dict[str, object]:
        """What to save: the prior, the width, the recorded scores and whether frozen."""
        return {"prior": self.prior, "width": self.width, "genuine": list(self.genuine),
                "impostor": list(self.impostor), "frozen": self.frozen}

    @classmethod
    def from_state(cls, state: Dict[str, object]) -> "Calibration":
        """A calibration as ``state`` saved it."""
        made = cls(float(state["prior"]), float(state["width"]))
        made.genuine.extend(state.get("genuine", []))
        made.impostor.extend(state.get("impostor", []))
        made.frozen = bool(state.get("frozen", False))
        return made


# ------------------------------------------------------------------ a person
@dataclass
class Person:
    """One person it has met: their record (see the module docstring for what it holds). The views
    it knows them by are kept apart, in ``PeopleMemory.banks``."""

    pid: str
    name: str = ""
    aliases: List[str] = field(default_factory=list)
    owner: bool = False
    relation_to_me: str = ""
    first_met: float = 0.0
    last_seen: float = 0.0
    meetings: int = 0
    utterances: int = 0
    facts: List[Dict[str, object]] = field(default_factory=list)
    relationships: Dict[str, str] = field(default_factory=dict)
    tracks: List[str] = field(default_factory=list)
    places: List[str] = field(default_factory=list)
    #: Names they said they had (or the world called them) that belong to someone else and
    #: that nothing it perceived of them confirmed (see the module): "says they are Alex".
    claims: List[str] = field(default_factory=list)
    #: The face spaces it has seen their face in while living (not only at enrolment): only
    #: in these can a face contradict them.
    faces_met: List[str] = field(default_factory=list)
    meeting_started: float = 0.0
    previous_meeting: Tuple[float, float] = (0.0, 0.0)   # (start, end) of the one before

    def called(self, name: str) -> bool:
        """Whether ``name`` is this person's name or one of their aliases (any letter case)."""
        lowered = name.strip().lower()
        return bool(lowered) and (lowered == self.name.lower()
                                  or lowered in (a.lower() for a in self.aliases))

    @property
    def label(self) -> str:
        """Their name, or "someone I met (P0001)" before it is known."""
        return self.name or f"someone I met ({self.pid})"

    def familiarity(self) -> float:
        """How familiar, 0..1: grows with meetings and words exchanged. Its person is
        familiar from birth, the way a newborn knows its mother's voice."""
        grown = 1.0 - math.exp(-(self.meetings + 0.1 * self.utterances) / 4.0)
        return max(grown, 0.8) if self.owner else grown


@dataclass
class Recognition:
    """Who someone is, as far as it can tell: the person (None when it cannot say), the summed
    ``evidence``, whether the record was made just now, each cue's similarity, the next best
    person and how far ahead the best one was."""

    person: Optional[Person]
    evidence: float = 0.0
    new: bool = False
    cues: Dict[str, float] = field(default_factory=dict)        # cue -> similarity
    runner_up: Optional[str] = None
    margin: float = float("inf")

    @property
    def confidence(self) -> float:
        """The evidence as a probability, 0..1 (its logistic)."""
        return 1.0 / (1.0 + math.exp(-self.evidence))

    @property
    def familiarity(self) -> float:
        """How familiar the person is, 0..1 (0 for nobody)."""
        return self.person.familiarity() if self.person is not None else 0.0


# ------------------------------------------------------------------ the memory
class PeopleMemory:
    """Everyone it has met. See the module docstring."""

    def __init__(self, root: Optional[Union[str, Path]] = None):
        self.root = Path(root) if root is not None else None
        self.people: Dict[str, Person] = {}
        self.banks: Dict[str, Dict[str, np.ndarray]] = {}       # pid -> cue -> [n, d]
        self.vectors: Dict[str, np.ndarray] = {}                # pid -> model-space vector
        self.calibration: Dict[str, Calibration] = {
            space: Calibration(*prior) for space, prior in PRIORS.items()}
        self.created = 0
        self.margin = MARGIN
        self.prints = VoicePrints()          # >>> voiceprint: prints per model space <<<

    # ----------------------------------------------------------------- lookup
    def __len__(self) -> int:
        return len(self.people)

    def __iter__(self):
        return iter(self.people.values())

    @property
    def owner(self) -> Optional[Person]:
        """Its person, the owner, if one has been enrolled."""
        return next((p for p in self.people.values() if p.owner), None)

    def by_name(self, name: str) -> Optional[Person]:
        """The person called ``name``, or None."""
        return next((p for p in self.people.values() if p.called(name)), None)

    def by_track(self, track: str) -> Optional[Person]:
        """The person the world's body id ``track`` belongs to, or None."""
        return next((p for p in self.people.values() if track in p.tracks), None)

    def calibration_for(self, cue: str) -> Calibration:
        """The calibration of a cue's family, made from its prior on first use."""
        space = space_of(cue)
        if space not in self.calibration:
            self.calibration[space] = Calibration(*PRIORS.get(space, (0.75, 0.08)))
        return self.calibration[space]

    def _cue_scores(self, pid: str, cues: Dict[str, np.ndarray]) -> Dict[str, float]:
        """How similar this moment's cues are to ``pid``'s stored views: per cue, the best match
        among their exemplars. A voice print's score replaces the voice signature's for a person
        who has a print."""
        scores = {}
        bank = self.banks.get(pid, {})
        # >>> voiceprint: a print, where they have one, decides instead of the signature
        printed = any(is_print(c) and self.prints.has(c, pid) for c in cues)
        for cue, query in cues.items():
            if is_print(cue):
                score = self.prints.score(cue, pid, query) if query is not None else None
                if score is not None:
                    scores[cue] = score
                continue
            if cue == "voice" and printed:
                continue
            # <<< voiceprint
            stored = bank.get(cue)
            if query is not None and stored is not None and len(stored):
                scores[cue] = float(similarities(cue, query, stored).max())
        return scores

    def _evidence(self, pid: str, cue: str, score: float) -> float:
        """Evidence that ``pid`` is who this is, from one cue's similarity."""
        if is_print(cue):                                                 # voiceprint
            return self.prints.evidence(cue, pid, score)
        return self.calibration_for(cue).evidence(score)

    def contradicting(self, pid: str, evidence: Dict[str, float]) -> List[str]:
        """The biometric cues of ``evidence`` (cue -> evidence for ``pid``) that say this is not
        ``pid`` (at most ``-CONTRADICT``), but a face in a space where it holds only views of them
        from before they were met (see the module)."""
        person = self.people.get(pid)
        met = set(person.faces_met) if person is not None else set()
        return [c for c, e in evidence.items() if biometric(c) and e <= -CONTRADICT
                and (space_of(c) != "face" or c in met)]

    def agrees(self, pid: str, cues: Dict[str, np.ndarray]) -> bool:
        """Whether ``cues`` (views of someone) are ``pid``'s, by the rule a name said is held to
        (see the module): nothing biometric against them, and the biometric cues together for
        them; without one to compare, a look that agrees, for anyone but its owner."""
        scores = self._cue_scores(pid, cues)
        evidence = {c: self._evidence(pid, c, s) for c, s in scores.items()}
        if self.contradicting(pid, evidence):
            return False
        bodily = [e for c, e in evidence.items() if biometric(c)]
        if bodily:
            return sum(bodily) > 0.0
        person = self.people.get(pid)
        if person is not None and person.owner:
            return False
        return evidence.get("world", -1.0) > 0.0

    def identify(self, cues: Optional[Dict[str, np.ndarray]] = None, name: str = "",
                 track: str = "", exclude: Sequence[str] = ()) -> Recognition:
        """Who is this? The best-supported known person, or nobody (``person`` None)."""
        cues = {k: v for k, v in (cues or {}).items() if v is not None}
        ranked: List[Tuple[float, str, Dict[str, float]]] = []
        for pid, person in self.people.items():
            if pid in exclude:
                continue
            scores = self._cue_scores(pid, cues)
            evidence = {c: self._evidence(pid, c, s) for c, s in scores.items()}
            total = sum(evidence.values())
            if name:
                if person.called(name):
                    if not self.contradicting(pid, evidence):
                        total += NAME_EVIDENCE        # a voice or a face against it: a claim
                elif person.name:
                    total -= NAME_EVIDENCE
            if track:
                if track in person.tracks:
                    total += TRACK_EVIDENCE
                elif any(t.rsplit(":", 1)[0] == track.rsplit(":", 1)[0] for t in person.tracks):
                    total -= TRACK_EVIDENCE            # this run, a different body
            informative = bool(scores) or bool(name and person.name) or bool(track)
            if informative:
                ranked.append((total, pid, scores))
        ranked.sort(key=lambda r: -r[0])
        if not ranked or ranked[0][0] < 0.0:
            best_scores = ranked[0][2] if ranked else {}
            return Recognition(None, ranked[0][0] if ranked else 0.0, cues=best_scores,
                               runner_up=ranked[0][1] if ranked else None)
        total, pid, scores = ranked[0]
        margin = total - ranked[1][0] if len(ranked) > 1 else float("inf")
        if not (name or track) and margin < self.margin:
            # Only how they sound or look decides, and someone else fits nearly as well:
            # not sure who this is. Calling them by someone else's name would be worse.
            return Recognition(None, total, cues=scores, runner_up=pid, margin=margin)
        return Recognition(self.people[pid], total, cues=scores,
                           runner_up=ranked[1][1] if len(ranked) > 1 else None, margin=margin)

    # ----------------------------------------------------------------- meeting
    def perceive(self, cues: Optional[Dict[str, np.ndarray]] = None, name: str = "",
                 track: str = "", when: Optional[float] = None, place: str = "",
                 create: bool = True) -> Recognition:
        """Someone is here: recognise them, or meet them for the first time. Either way
        the record learns from this view (one-shot)."""
        when = time.time() if when is None else float(when)
        cues = {k: v for k, v in (cues or {}).items() if v is not None}
        found = self.identify(cues, name=name, track=track)
        if found.person is None:
            if not create or not (cues or name or track):
                return found
            # A name someone has, given with what says it is not them: a claim, not a name.
            claimed = self.by_name(name) if name else None
            person = self._new(when, "" if claimed is not None else name)
            if claimed is not None:
                person.claims = [name.strip()]
            if name:                    # >>> voiceprint: a new name is someone else <<<
                others = [p.pid for p in self.people.values() if p.name and p.pid != person.pid]
                for cue, query in cues.items():
                    if is_print(cue):
                        self.prints.newcomer(cue, query, others)
            self._learn(person, cues, track, when=when)
            self._seen(person, when, place)
            return Recognition(person, 0.0, new=True, cues=found.cues)
        person = found.person
        evidence = {c: self._evidence(person.pid, c, s) for c, s in found.cues.items()}
        against = set(self.contradicting(person.pid, evidence))
        confirmed = bool(name and person.called(name) and not against) \
            or bool(track and track in person.tracks) or (found.evidence >= 3.0 and found.margin >= 2.0)
        # Never a voice or a face that says it is not them, sure or not.
        cues = {c: q for c, q in cues.items() if c not in against}
        self._calibrate(person.pid, cues, confirmed)
        if name and not person.name:
            self.introduce(person.pid, name)
            person = self.people.get(person.pid) or self.by_name(name)
        # A view joins what it knows of them only when the match is sure: one mistaken
        # match must not make the next mistake easier.
        self._learn(person, cues if confirmed else {}, track, when=when)
        self._seen(person, when, place)
        found.person = person
        return found

    def _new(self, when: float, name: str = "") -> Person:
        """A new record with the next id, never one given before: with a folder, how many ids
        it has given is on disk before the id is used (``ISSUED``)."""
        self.created += 1
        pid = f"P{self.created:04d}"
        while pid in self.people:
            self.created += 1
            pid = f"P{self.created:04d}"
        self._issued()
        person = Person(pid=pid, name=name.strip(), first_met=when, last_seen=when,
                        meetings=0, meeting_started=when)
        self.people[pid] = person
        self.banks[pid] = {}
        return person

    def _issued(self) -> None:
        """Write how many ids it has given (``ISSUED``) to its folder, when it has one. A
        failure is said, and the record is made all the same: the next save keeps the count."""
        if self.root is None:
            return
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            _atomic(self.root / ISSUED, json.dumps({"created": self.created}).encode("utf-8"))
        except OSError as error:
            print(f"[people] how many ids it has given could not be kept ({error}); a crash "
                  f"before the next save could give one again")

    def _seen(self, person: Person, when: float, place: str = "") -> None:
        if person.meetings == 0 or when - person.last_seen > MEETING_GAP:
            if person.meetings:
                person.previous_meeting = (person.meeting_started, person.last_seen)
            person.meetings += 1
            person.meeting_started = when
        person.last_seen = max(person.last_seen, when)
        if place and (not person.places or person.places[-1] != place):
            person.places = (person.places + [place])[-8:]

    def _calibrate(self, pid: str, cues: Dict[str, np.ndarray], confirmed: bool) -> None:
        """After a confirmed recognition, record for each cue how close the view came to the
        person's own views (genuine) and to everyone else's (impostor); a voice print records into
        its own calibration. Nothing is recorded for an unconfirmed match."""
        if not confirmed:
            return
        for cue, query in cues.items():
            if is_print(cue):                                             # voiceprint
                self.prints.confirm(cue, pid, query)
                continue
            own = self.banks.get(pid, {}).get(cue)
            if own is None or not len(own):
                continue
            genuine = float(similarities(cue, query, own).max())
            impostor = [float(similarities(cue, query, bank[cue]).max())
                        for other, bank in self.banks.items()
                        if other != pid and cue in bank and len(bank[cue])]
            self.calibration_for(cue).record([genuine], impostor)

    def _learn(self, person: Person, cues: Dict[str, np.ndarray], track: str,
               when: Optional[float] = None, enrolment: bool = False) -> None:
        """Add this moment's views to the person's exemplars, one per cue: a view almost the same
        as one kept (similarity above 0.995) is skipped, and once ``EXEMPLARS`` are kept the most
        crowded one is replaced, so the views stay spread out. A voice print is added to their
        print instead. The world's body id is remembered, one per run, the last 16. Whether a
        view is sure enough to keep is the caller's to decide: ``perceive`` passes no cues
        unless the match is sure. A face learned while living (not at ``enrolment``) marks its
        space as met (``Person.faces_met``)."""
        bank = self.banks.setdefault(person.pid, {})
        for cue, query in cues.items():
            if not enrolment and space_of(cue) == "face" and cue not in person.faces_met:
                person.faces_met = person.faces_met + [cue]
            if is_print(cue):           # >>> voiceprint: into their print, by meeting <<<
                self.prints.add(cue, person.pid, query,
                                person.last_seen if when is None else float(when))
                continue
            query = np.asarray(query, dtype=np.float32).reshape(1, -1)
            stored = bank.get(cue)
            if stored is None or not len(stored):
                bank[cue] = query
                continue
            if stored.shape[1] != query.shape[1]:
                continue
            if float(similarities(cue, query[0], stored).max()) > 0.995:
                continue                                  # the same view again
            if len(stored) < EXEMPLARS:
                bank[cue] = np.concatenate([stored, query])
            else:                                         # keep the views spread out
                crowd = np.array([similarities(cue, row, np.delete(stored, i, 0)).max()
                                  for i, row in enumerate(stored)])
                stored = stored.copy()
                stored[int(crowd.argmax())] = query[0]
                bank[cue] = stored
        if track and track not in person.tracks:
            # One body per run: a new id in this run replaces the old one.
            run = track.rsplit(":", 1)[0]
            person.tracks = [t for t in person.tracks if t.rsplit(":", 1)[0] != run][-15:] + [track]

    # ----------------------------------------------------------------- what they say
    def introduce(self, pid: str, name: str) -> Person:
        """``pid`` says they are called ``name``. If someone already has that name and what it
        knows of the two agrees (``agrees``: the rule in the module), the two records were one
        person met twice before the name was known: they are merged. If it does not, the name
        is a claim of theirs (``Person.claims``), not their name, and nothing of theirs joins
        the named person. Returns the record that holds them now."""
        person = self.people[pid]
        name = name.strip()
        other = self.by_name(name)
        if other is not None and other.pid != pid:
            views = {c: b[-1] for c, b in self.banks.get(pid, {}).items()}
            views.update({c: t[pid].vector for c, t in self.prints.prints.items()  # voiceprint
                          if pid in t})
            if self.agrees(other.pid, views):
                return self.merge(other.pid, pid)
            if name not in person.claims:
                person.claims = (person.claims + [name])[-8:]
            return person
        if not person.name:
            person.name = name
        elif not person.called(name):
            person.aliases = (person.aliases + [name])[-8:]
        return person

    def merge(self, keep: str, into_keep: str) -> Person:
        """Fold record ``into_keep`` into ``keep``."""
        a, b = self.people[keep], self.people.pop(into_keep)
        a.aliases = list(dict.fromkeys(a.aliases + ([b.name] if b.name and not a.called(b.name) else []) + b.aliases))
        a.first_met = min(a.first_met, b.first_met)
        a.last_seen = max(a.last_seen, b.last_seen)
        a.meetings += b.meetings
        a.utterances += b.utterances
        a.facts = sorted(a.facts + b.facts, key=lambda f: f.get("t", 0.0))
        a.relationships.update(b.relationships)
        a.tracks = list(dict.fromkeys(a.tracks + b.tracks))[-16:]
        a.owner = a.owner or b.owner
        a.relation_to_me = a.relation_to_me or b.relation_to_me
        a.claims = [c for c in dict.fromkeys(a.claims + b.claims) if not a.called(c)][-8:]
        a.faces_met = list(dict.fromkeys(a.faces_met + b.faces_met))
        bank_b = self.banks.pop(into_keep, {})
        bank_a = self.banks.setdefault(keep, {})
        for cue, rows in bank_b.items():
            stored = bank_a.get(cue)
            bank_a[cue] = rows[-EXEMPLARS:] if stored is None else np.concatenate([stored, rows])[-EXEMPLARS:]
        self.prints.merge(keep, into_keep)                                # voiceprint
        if into_keep in self.vectors:
            vector = self.vectors.pop(into_keep)
            self.vectors[keep] = vector if keep not in self.vectors else 0.5 * (self.vectors[keep] + vector)
        return a

    def heard(self, pid: str, text: str, when: Optional[float] = None,
              row: Optional[int] = None) -> Dict[str, object]:
        """``pid`` said ``text``: keep what they told about themselves."""
        person = self.people.get(pid)
        if person is None:
            return {}
        when = time.time() if when is None else float(when)
        person.utterances += 1
        learned: Dict[str, object] = {}
        name = introduced_name(text)
        if name and not person.called(name):
            person = self.introduce(pid, name)
            learned["name" if person.called(name) else "claims"] = name
        for relation, other in relationships_in(text):
            person.relationships[relation] = other
            learned.setdefault("relationships", []).append((relation, other))
        for sentence in self_statements(text):
            fact = {"text": sentence, "t": when}
            if row is not None:
                fact["row"] = row
            person.facts = (person.facts + [fact])[-500:]
            learned.setdefault("facts", []).append(sentence)
        return learned

    def remember_vector(self, pid: str, vector: np.ndarray, rate: float = 0.2) -> None:
        """Blend a moment with them (a hippocampal summary) into their token."""
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        old = self.vectors.get(pid)
        if old is None or old.shape != vector.shape:
            self.vectors[pid] = vector
        else:
            self.vectors[pid] = (1.0 - rate) * old + rate * vector

    # ----------------------------------------------------------------- birth
    def enrol_owner(self, name: str, voice_samples: Sequence[Tuple[np.ndarray, int]] = (),
                    avatar: str = "", appearance_vector: Optional[np.ndarray] = None,
                    when: Optional[float] = None, chunk_seconds: float = 2.5,
                    embed=None, made_up: Sequence[Tuple[np.ndarray, int]] = (),
                    faces: Sequence[Tuple[str, np.ndarray]] = ()) -> Person:
        """Its person, known before it is born: their name, their voice from a sample
        (cut into utterance-length pieces, each kept as a view), their avatar's name in
        the world. Marked as the one who made it.

        ``embed(piece, rate) -> (cue, embedding) | None`` — the speaker model, as the
        enrolment reaches it (``VoiceListener.embed`` or ``voiceprint.embed_with``): each
        piece's embedding goes into their voice print, one sitting, and how far each
        piece lies from the rest sets how much a point of cosine is worth for them.
        ``made_up``: synthetic voices (``brain/eval/voices.made_up_voices``) whose
        scores against the new print set a floor under its threshold (``voiceprint``).
        ``faces``: ``(cue, embedding)`` views of their face (``faces.embed_with`` or a
        ``FaceListener``: a photo's or a camera's crop through the vision encoder), each
        kept as one view, as the life keeps the faces it sees."""
        return self.enrol(name, voice_samples, avatar=avatar, appearance_vector=appearance_vector,
                          when=when, chunk_seconds=chunk_seconds, embed=embed, made_up=made_up,
                          owner=True, faces=faces)

    def enrol(self, name: str, voice_samples: Sequence[Tuple[np.ndarray, int]] = (),
              avatar: str = "", appearance_vector: Optional[np.ndarray] = None,
              when: Optional[float] = None, chunk_seconds: float = 2.5, embed=None,
              made_up: Sequence[Tuple[np.ndarray, int]] = (), owner: bool = False,
              relation: str = "", faces: Sequence[Tuple[str, np.ndarray]] = ()) -> Person:
        """Someone known before they are met, as ``enrol_owner`` enrols its person: a
        researcher or a guest who consented (``brain/research/participants.py``), known
        by voice and name from their first visit. Not its person unless ``owner``;
        ``relation`` is what they are to it, if its owner decides to say (nothing by
        default: being told "a researcher" would be part of the experiment)."""
        when = time.time() if when is None else float(when)
        person = self.by_name(name) or (self.owner if owner else None)
        if person is None:
            person = self._new(when, name)
            person.last_seen = 0.0                    # known, and not yet met
        person.name = person.name or name.strip()
        if owner:
            person.owner = True
            person.relation_to_me = "the one who made me"
        elif relation:
            person.relation_to_me = relation
        if avatar and not person.called(avatar):
            person.aliases = (person.aliases + [avatar])[-8:]
        embedded: Dict[str, List[np.ndarray]] = {}                       # voiceprint
        for waveform, rate in voice_samples:
            audio = voices.resample(np.asarray(waveform, np.float32), int(rate))
            step = int(chunk_seconds * voices.RATE)
            pieces = [audio[i:i + step] for i in range(0, max(len(audio) - step // 2, 1), step)]
            for piece in pieces or [audio]:
                signature = voices.signature(piece, voices.RATE)
                if signature is not None:
                    self._learn(person, {"voice": signature}, "", enrolment=True)
                found = embed(piece, voices.RATE) if embed is not None else None  # voiceprint
                if found is not None:
                    embedded.setdefault(found[0], []).append(found[1])
        for cue, pieces_ in embedded.items():            # >>> voiceprint: one sitting
            for embedding in pieces_:
                self.prints.add(cue, person.pid, embedding, when)
            for score in leave_one_out(pieces_):
                self.prints.calibration_for(cue).record(person.pid, score, overall=False)
            floor = [self.prints.score(cue, person.pid, found[1]) for waveform, rate in made_up
                     for found in [embed(waveform, int(rate))] if found is not None and found[0] == cue]
            self.prints.calibration_for(cue).record_floor(person.pid, [f for f in floor if f is not None])
        # <<< voiceprint
        if appearance_vector is not None:
            self._learn(person, {"world": np.asarray(appearance_vector, np.float32)}, "", enrolment=True)
        for cue, embedding in faces:                                              # faces
            self._learn(person, {cue: np.asarray(embedding, np.float32)}, "", enrolment=True)
        if owner:
            for other in self.people.values():
                if other.pid != person.pid:
                    other.owner = False
        return person

    # ----------------------------------------------------------------- forgetting
    def forget(self, pid: str) -> Optional[Person]:
        """Forget someone, on their request (``brain/research/governance.py``): their
        record (name, aliases, facts, relationships, tracks, places), every stored view
        of their voice, look and face, their voice prints and the thresholds kept for
        them, and their token. Their id is never given to anyone else (``created`` only
        grows, and is on disk from the moment an id is given: ``ISSUED``). Returns the record
        removed, or None.

        What stays: similarity scores they contributed to the thresholds pooled over
        everyone (``Calibration`` genuine/impostor, ``PrintCalibration`` overall and
        others' impostor scores) — numbers, not views, and not traceable to them."""
        person = self.people.pop(pid, None)
        self.banks.pop(pid, None)
        self.vectors.pop(pid, None)
        self.prints.forget(pid)
        if self.root is not None:                 # their voice clips and face crops (clips.py)
            from .clips import Clips

            Clips(self.root).forget(pid)
        return person

    # ----------------------------------------------------------------- telling
    def describe(self, person: Person, now: Optional[float] = None) -> str:
        """A line about a person for the prompt: who they are, whether its owner, how often met,
        when last seen and their relationships."""
        now = time.time() if now is None else now
        parts = [person.label]
        if person.owner:
            parts.append("my person, the one who made me")
        if person.claims:
            parts.append("says they are " + " or ".join(person.claims) + " (not confirmed)")
        if person.meetings:
            parts.append(f"met {person.meetings} time{'s' if person.meetings != 1 else ''}")
        if person.last_seen:
            parts.append(f"last seen {ago(now - person.last_seen)}")
        if person.relationships:
            parts.append(", ".join(f"{r}: {n}" for r, n in sorted(person.relationships.items())))
        return "; ".join(parts)

    def summary(self) -> Dict[str, object]:
        """Counts and thresholds, for a status line."""
        return {
            "people": len(self.people),
            "named": sum(1 for p in self.people.values() if p.name),
            "owner": self.owner.name if self.owner else "",
            "thresholds": {k: round(c.threshold, 3) for k, c in self.calibration.items()},
            "calibrated_on": {k: [len(c.genuine), len(c.impostor)] for k, c in self.calibration.items()},
            "voice_prints": self.prints.summary(),                         # voiceprint
        }

    # ----------------------------------------------------------------- disk
    def save(self, root: Optional[Union[str, Path]] = None) -> None:
        """Write the store under ``root`` (its own root by default): the records and calibrations
        as ``people.json``, every stored view, print and memory vector as ``views.npz``, each
        replaced whole."""
        root = Path(root) if root is not None else self.root
        if root is None:
            return
        root.mkdir(parents=True, exist_ok=True)
        records = {"version": 1, "created": self.created,
                   "people": [asdict(p) for p in self.people.values()],
                   "calibration": {k: c.state() for k, c in self.calibration.items()},
                   "voice_prints": self.prints.state()}                    # voiceprint
        arrays = {f"{pid}/{cue}": rows for pid, bank in self.banks.items()
                  for cue, rows in bank.items()}
        arrays.update({k: v for k, v in self.prints.arrays().items()       # voiceprint
                       if k.split("/", 1)[0] in self.people})
        arrays.update({f"{pid}/vector:": v for pid, v in self.vectors.items()})
        _atomic(root / "people.json", json.dumps(records, indent=1).encode("utf-8"))
        temporary = root / "views.tmp.npz"
        np.savez(temporary, **{k.replace("/", "__"): v for k, v in arrays.items()})
        _settle(temporary, root / "views.npz")
        # >>> faces: where each kept face view was seen, and nothing of views it let go
        from .faces import Sightings, digest

        Sightings(root).compact([digest(row) for bank in self.banks.values() for cue, rows in bank.items()
                                 if space_of(cue) == "face" for row in rows])
        # <<< faces

    @classmethod
    def load(cls, root: Union[str, Path]) -> "PeopleMemory":
        """The store saved under ``root`` (empty when nothing is there). Views of a person with no
        record are skipped. The ids it gave since it was saved (``ISSUED``) are not given again."""
        root = Path(root)
        memory = cls(root)
        try:
            memory.created = int(json.loads((root / ISSUED).read_text(encoding="utf-8"))["created"])
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"[people] {root / ISSUED} could not be read ({error}); the records' own count is used")
        index = root / "people.json"
        if not index.exists():
            return memory
        records = json.loads(index.read_text())
        memory.created = max(memory.created, int(records.get("created", 0)))
        for record in records.get("people", []):
            record["previous_meeting"] = tuple(record.get("previous_meeting", (0.0, 0.0)))
            known = {f for f in Person.__dataclass_fields__}
            person = Person(**{k: v for k, v in record.items() if k in known})
            memory.people[person.pid] = person
            memory.banks[person.pid] = {}
        for space, state in records.get("calibration", {}).items():
            memory.calibration[space] = Calibration.from_state(state)
        memory.prints.load_state(records.get("voice_prints", {}))             # voiceprint
        views = root / "views.npz"
        if views.exists():
            with np.load(views) as arrays:
                for key in arrays.files:
                    pid, cue = key.split("__", 1)
                    if pid not in memory.people:
                        continue
                    if cue == "vector:":
                        memory.vectors[pid] = arrays[key]
                    elif memory.prints.takes(cue):                          # voiceprint
                        memory.prints.load_array(pid, cue, arrays[key])
                    else:
                        memory.banks[pid][cue] = arrays[key]
        return memory


def _atomic(path: Path, data: bytes) -> None:
    """``data`` as the file ``path``, whole or not at all, also across a power cut (``_settle``)."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    _settle(temporary, path)


def _settle(temporary: Path, path: Path) -> None:
    """The file just written at ``temporary`` put in place of ``path``: its bytes on disk first,
    then the rename, then the rename on disk too (its folder): a power cut leaves the old file
    or the new one, never one renamed whose bytes never reached the disk."""
    with open(temporary, "rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def ago(seconds: float) -> str:
    """A time span as people say it: "3 days ago", "1 hour ago", or "just now" under a minute."""
    seconds = max(0.0, float(seconds))
    for unit, size in (("year", 365.2425 * 86400), ("month", 30.44 * 86400), ("week", 7 * 86400),
                       ("day", 86400), ("hour", 3600), ("minute", 60)):
        if seconds >= size:
            count = int(seconds // size)
            return f"{count} {unit}{'s' if count != 1 else ''} ago"
    return "just now"
