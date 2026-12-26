"""Bonds: how it feels about each person, learned from its own experience of them.

Friendship above obedience (the owner's decision, ``docs/friendship.md``): it does things
for people because it likes them and cares how they feel, never because it was told to.
What it likes about whom is kept here, one ``Bond`` per person, and nothing here comes
from outside it: no sentiment model, no label. The signal is its own affect — how it
felt while someone was near or speaking — and what they did.

**A bond** holds:

* ``warmth`` (-1 .. 1): liking. It grows while time with someone feels better than its
  usual (its valence while they are near or talking, against its own running mean),
  from **comfort** (it was distressed, they came or spoke, and the distress eased), and
  from being **answered** when it speaks; it falls when time with them feels worse, when
  they **hurt** it (pain it felt that they caused) and when they **ignore** it.
* ``trust`` (0 .. 1): whether their words predicted what they then did. A promise
  heard ("I'll bring you an apple", "I'll be right back") is kept when the deed follows
  within ``PROMISE_SECONDS``, broken when it does not; trust is the kept share, pulled
  toward a prior (0.5; the owner's 0.75) by ``PRIOR`` pseudo-promises.
* ``familiarity`` (0 .. 1): time spent together (near or talking), ``1 - exp(-t / T)``
  with ``T = FAMILIAR_SECONDS`` (half an hour); it fades very slowly apart.
* ``hurt`` (0 .. 1): pain they caused, healing (forgiveness) with a half-life of
  ``HURT_HALF_LIFE`` (a week of its time).

**Closeness** = warmth x (0.5 + 0.5 familiarity) - 0.5 hurt, and **care** =
max(closeness, 0): how much their feelings matter to it (``empathy.py``: a friend's
distress feels bad to it, a stranger's barely yet — the owner's choice, "by closeness").
Someone who hurt it gets no negative care: it does not come to enjoy their distress.

**Starting points** (the owner's decision): its owner's bond starts warm — warmth 0.6,
trust prior 0.75, familiarity as of an hour together — like a child's attachment to the
person who raises it; everyone else starts neutral (warmth 0, trust 0.5, unfamiliar).
From there each grows or fades from how that person treats it. Without contact a bond
fades slowly: warmth toward neutral with a half-life of ``WARMTH_HALF_LIFE`` (60 days),
familiarity's time together with ``FAMILIAR_HALF_LIFE`` (180 days), hurt as above.

**Storage**: ``bonds.json`` in the people memory's folder (``<state dir>/memory/people``),
keyed by the people memory's ids, never by name; in a simulated life with no people
memory, by the name or id the world gives. Forgetting a person
(``brain/research/governance.py``) removes their bond.

These are functional bonds: numbers that change what it does. Whether it *feels* liking
is not something they, or any measure here, can establish.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

#: What a bond gives the brain, per person token (``empathy.SocialCortex``): whether it
#: knows them at all, then the bond's numbers (trust centred on 0).
BOND_FEATURES = ("known", "warmth", "trust", "familiarity", "hurt", "care")
BONDS_FILE = "bonds.json"

FAMILIAR_SECONDS = 1800.0
FAMILIAR_HALF_LIFE = 180 * 86400.0
WARMTH_HALF_LIFE = 60 * 86400.0
HURT_HALF_LIFE = 7 * 86400.0
#: Pseudo-promises a trust prior weighs as.
PRIOR = 2.0
#: Its owner's start.
OWNER_WARMTH, OWNER_TRUST, OWNER_TOGETHER = 0.6, 0.75, 3600.0
#: Warmth per second of contact per unit of valence above its usual.
TIME_RATE = 1.0e-3
COMFORT_GAIN = 0.25
ANSWERED_GAIN = 0.02
IGNORED_LOSS = 0.02
HURT_GAIN = 0.6
HURT_WARMTH = 0.3
#: Seconds over which its usual valence (the baseline time with someone is felt
#: against) is averaged.
BASELINE_SECONDS = 1800.0
#: Distress below this valence, and seconds within which easing it counts as comfort.
DISTRESS, COMFORT_SECONDS, RELIEF = -0.2, 60.0, 0.15
#: Ticks after it spoke within which an answer counts, and how near a person must be
#: (metres) to have heard and ignored it.
ANSWER_TICKS, IGNORE_METRES = 15, 4.0
PROMISE_SECONDS = 120.0
PROMISES = re.compile(r"\b(?:i'll|i will|i'm going to|i am going to|let me)\s+"
                      r"(?:go and\s+|just\s+)?(\w+)(?:\s+(?:you|it)\b)?(?:\s+(?:a|an|the|some|your)\b)?"
                      r"(?:\s+(\w+))?", re.IGNORECASE)
#: Words of a promise that are about coming back, being near, or bringing something.
RETURNING = ("back", "return", "come", "coming", "be")
BRINGING = ("bring", "get", "fetch", "give", "find", "make")


def _saturate(value: float, change: float, low: float = -1.0, high: float = 1.0) -> float:
    """Add ``change``, slowing as the value nears its bound (no cliff at the edge)."""
    if change >= 0:
        return min(high, value + change * (high - value) / (high - low) * 2.0)
    return max(low, value + change * (value - low) / (high - low) * 2.0)


@dataclass
class Bond:
    """How it feels about one person (see the module docstring)."""

    warmth: float = 0.0
    trust_prior: float = 0.5
    together: float = 0.0          # seconds of contact, fading slowly apart
    hurt: float = 0.0
    owner: bool = False
    first: float = 0.0             # when it met them (its clock)
    last: float = 0.0              # last contact
    decayed: float = 0.0           # when decay was last applied
    kept: float = 0.0
    broken: float = 0.0
    comforted: int = 0
    answered: int = 0
    ignored: int = 0
    hurt_events: int = 0
    asked: int = 0                 # requests they made of it (agency/requests.py)
    helped: int = 0
    later: int = 0
    declined: int = 0

    @property
    def trust(self) -> float:
        """The share of their promises kept, pulled toward ``trust_prior`` as if ``PRIOR`` promises had
        been kept at that rate."""
        return (self.trust_prior * PRIOR + self.kept) / (PRIOR + self.kept + self.broken)

    @property
    def familiarity(self) -> float:
        """``1 - exp(-together / FAMILIAR_SECONDS)``: how familiar they are, 0 to 1."""
        return 1.0 - math.exp(-max(self.together, 0.0) / FAMILIAR_SECONDS)

    @property
    def closeness(self) -> float:
        """Warmth, weighed by familiarity, less half the hurt they caused; clamped to -1 .. 1."""
        value = self.warmth * (0.5 + 0.5 * self.familiarity) - 0.5 * self.hurt
        return max(-1.0, min(1.0, value))

    @property
    def care(self) -> float:
        """How much their feelings matter to it: closeness, never below zero."""
        return max(self.closeness, 0.0)

    def features(self) -> List[float]:
        """``BOND_FEATURES``: known, warmth, trust (centred), familiarity, hurt, care."""
        return [1.0, float(self.warmth), 2.0 * self.trust - 1.0, float(self.familiarity),
                float(self.hurt), float(self.care)]

    def summary(self) -> Dict[str, float]:
        """The numbers a ``state`` row and the analysis read."""
        return {"warmth": round(self.warmth, 4), "trust": round(self.trust, 4),
                "familiarity": round(self.familiarity, 4), "hurt": round(self.hurt, 4),
                "care": round(self.care, 4)}


def owner_bond(now: float) -> Bond:
    """The bond its owner starts with at ``now``: warm, trusted, and as familiar as an hour together."""
    return Bond(warmth=OWNER_WARMTH, trust_prior=OWNER_TRUST, together=OWNER_TOGETHER,
                owner=True, first=now, last=now, decayed=now)


class Bonds:
    """Every bond it has, by person key (a people-memory id, or the world's name for
    someone in a simulated life). ``path``: where they are kept (``bonds.json``)."""

    def __init__(self, path: Optional[Union[str, Path]] = None,
                 clock: Callable[[], float] = time.time):
        self.path = Path(path) if path else None
        self.clock = clock
        self.bonds: Dict[str, Bond] = {}

    def __len__(self) -> int:
        return len(self.bonds)

    def __contains__(self, key: str) -> bool:
        return key in self.bonds

    def __iter__(self):
        return iter(self.bonds.items())

    def get(self, key: str) -> Optional[Bond]:
        """The bond kept under ``key``; None for someone it has not met (or an empty key)."""
        return self.bonds.get(key) if key else None

    def meet(self, key: str, owner: bool = False, now: Optional[float] = None) -> Bond:
        """Their bond, made at the first meeting: warm for its owner, neutral otherwise."""
        bond = self.bonds.get(key)
        now = self.clock() if now is None else float(now)
        if bond is None:
            bond = owner_bond(now) if owner else Bond(first=now, last=now, decayed=now)
            self.bonds[key] = bond
        elif owner and not bond.owner:
            # Enrolled as its owner after they had met: the warm start, never less than
            # what it already feels.
            start = owner_bond(now)
            bond.owner, bond.trust_prior = True, max(bond.trust_prior, start.trust_prior)
            bond.warmth = max(bond.warmth, start.warmth)
            bond.together = max(bond.together, start.together)
        return bond

    def enrol_owner(self, key: str, now: Optional[float] = None) -> Bond:
        """Make ``key`` its owner's bond: the warm start when new, never less than it already feels."""
        return self.meet(key, owner=True, now=now)

    def care(self, key: str) -> float:
        """How much ``key``'s feelings matter to it; 0 for someone it has not met."""
        bond = self.get(key)
        return bond.care if bond is not None else 0.0

    def features(self, key: str) -> List[float]:
        """``BOND_FEATURES`` for ``key``, as the brain reads them; all zero (``known`` included) for
        someone it has not met."""
        bond = self.get(key)
        return bond.features() if bond is not None else [0.0] * len(BOND_FEATURES)

    def forget(self, key: str) -> bool:
        """Forget their bond (a withdrawal, ``governance.forget_person``)."""
        return self.bonds.pop(key, None) is not None

    def decay(self, now: Optional[float] = None) -> None:
        """Bonds fade without contact: warmth toward neutral, hurt heals, time together
        is slowly forgotten. Applied for the time since each bond was last decayed."""
        now = self.clock() if now is None else float(now)
        for bond in self.bonds.values():
            elapsed = now - max(bond.decayed, bond.last)
            if elapsed <= 0:
                continue
            bond.decayed = now
            bond.warmth *= 0.5 ** (elapsed / WARMTH_HALF_LIFE)
            bond.hurt *= 0.5 ** (elapsed / HURT_HALF_LIFE)
            bond.together *= 0.5 ** (elapsed / FAMILIAR_HALF_LIFE)

    def snapshot(self, label: Callable[[str], str] = lambda key: key, limit: int = 12
                 ) -> Dict[str, Dict[str, float]]:
        """The closest and most familiar bonds' numbers, by ``label(key)`` (a name: the
        record seals it, ``record.MAY_NAME``)."""
        ranked = sorted(self.bonds.items(),
                        key=lambda item: (-item[1].owner, -abs(item[1].closeness), -item[1].together))
        return {label(key): bond.summary() for key, bond in ranked[:limit]}

    # ---------------------------------------------------------------- keeping
    def save(self, path: Optional[Union[str, Path]] = None) -> Optional[Path]:
        """Write every bond to ``path`` (or the path it was made with) as JSON that only the file's
        owner may read, through a temporary file so an interrupted save leaves the old one whole.
        Returns the path, or None when there is nowhere to save."""
        path = Path(path) if path else self.path
        if path is None:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "bonds": {key: asdict(bond) for key, bond in self.bonds.items()}}
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
        return path

    @classmethod
    def load(cls, path: Union[str, Path], clock: Callable[[], float] = time.time) -> "Bonds":
        """The bonds kept at ``path`` (none when it does not exist yet); fields this version does not know
        are ignored."""
        bonds = cls(path, clock=clock)
        path = Path(path)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            known = {f.name for f in fields(Bond)}
            for key, values in (data.get("bonds") or {}).items():
                bonds.bonds[str(key)] = Bond(**{k: v for k, v in values.items() if k in known})
        return bonds


def beside_people(people_root: Union[str, Path], clock: Callable[[], float] = time.time) -> Bonds:
    """The bonds kept beside a people memory (``<people root>/bonds.json``)."""
    return Bonds.load(Path(people_root) / BONDS_FILE, clock=clock)


# ------------------------------------------------------------------ learning them
def body_valence(body) -> float:
    """How its body feels, -1 .. 1, from its needs (``senses.drive``): comfortable 0.5,
    a deep need or pain toward -1. A stand-in for its affect where the self-loop's
    valence is not measured per being (an accelerated life)."""
    from ..embodiment.senses import drive

    return max(-1.0, min(1.0, 0.5 - 2.0 * drive(body)))


@dataclass
class Promise:
    """A promise heard: who made it, its verb and the thing it names, when it was made and by when it
    must be kept, since when they have been away, and which things of that kind were already near."""

    key: str
    verb: str
    thing: str
    made: float
    until: float
    absent_since: Optional[float] = None
    near_before: Tuple[str, ...] = ()      # things of that kind already near when promised


@dataclass
class Contact:
    """Who was with it in one moment, and how (one entry per person key)."""

    key: str
    label: str
    weight: float                  # 0 .. 1: how much they were with it
    distance: float = 99.0
    spoke: str = ""                # what they said this moment


def _speaker_ok(heard) -> bool:
    from world.api import MEDIA_SPEAKERS

    return bool(heard.text) and not heard.own and heard.speaker not in MEDIA_SPEAKERS


class Friendship:
    """Learns its bonds as it lives (``lived``, once a tick), from its own experience.

    ``resolve(name, track) -> (key, label)`` maps a person as the world shows them to a
    bond key and a display name (``live_in_world.py`` maps to the people memory's ids;
    by default the name, else the world's id). ``owner``: its owner's key (or a callable
    saying whether a key is its owner's)."""

    def __init__(self, bonds: Optional[Bonds] = None, owner: Union[str, Callable[[str], bool]] = "",
                 resolve: Optional[Callable[[str, str], Tuple[str, str]]] = None):
        self.bonds = bonds if bonds is not None else Bonds()
        self.owner = owner
        self.resolve = resolve or (lambda name, track: (name or track, name or track))
        self.labels: Dict[str, str] = {}
        self.baseline: Optional[float] = None
        self.distress: Optional[Tuple[float, float]] = None   # (since, lowest valence)
        self.spoke: Optional[Tuple[int, Optional[str]]] = None  # (tick, to whom)
        self.promises: List[Promise] = []
        self.present: Dict[str, float] = {}                    # key -> last seen/heard
        self.last_decay = None
        self.events: List[Dict[str, object]] = []             # what changed a bond, lately
        # Set by a life that measures more than the body: its felt valence now (the
        # self-loop's), and whom it is speaking to (the line it answers), by key.
        self.valence: Optional[Callable[[], Optional[float]]] = None
        self.addressing: Optional[str] = None
        # Its clock for bonds (contact, decay): the world's time by default (an
        # accelerated life lives faster than the wall); a life in real time sets the
        # wall clock, so that bonds kept on disk age across restarts.
        self.clock: Optional[Callable[[], float]] = None

    # ------------------------------------------------------------------ who
    def is_owner(self, key: str) -> bool:
        """Whether ``key`` is its owner's."""
        if callable(self.owner):
            return bool(self.owner(key))
        return bool(self.owner) and key == self.owner

    def key_of(self, name: str = "", track: str = "") -> Tuple[str, str]:
        """The bond key and the display name for a person the world shows as ``name`` (or ``track``); the
        name is remembered for ``label``."""
        key, label = self.resolve(name or "", track or "")
        if key:
            self.labels[key] = label or key
        return key, label

    def label(self, key: str) -> str:
        """The display name for ``key``, or the key itself when it has none."""
        return self.labels.get(key, key)

    def bond(self, key: str, now: float) -> Bond:
        """``key``'s bond, met now if they had not met (warm if they are its owner)."""
        return self.bonds.meet(key, owner=self.is_owner(key), now=now)

    def contacts(self, obs) -> Dict[str, Contact]:
        """Who is with it in ``obs``: people it sees (nearer counts more) and voices it
        hears (a voice counts as being with it)."""
        out: Dict[str, Contact] = {}
        for seen in getattr(obs, "seen", []) or []:
            if getattr(seen, "kind", "") != "person" or getattr(seen, "reflection", False):
                continue
            key, label = self.key_of(seen.name, seen.id)
            if not key:
                continue
            weight = 1.0 / (1.0 + max(float(seen.distance), 0.0))
            found = out.get(key)
            if found is None or weight > found.weight:
                out[key] = Contact(key, label, weight, float(seen.distance))
        for heard in getattr(obs, "heard", []) or []:
            if not _speaker_ok(heard) or not heard.speaker:
                continue
            key, label = self.key_of(heard.speaker, "")
            if not key:
                continue
            found = out.get(key) or Contact(key, label, 0.0, float(heard.distance))
            found.weight = max(found.weight, 0.6)
            found.spoke = (found.spoke + " " + heard.text).strip()
            out[key] = found
        return out

    # ------------------------------------------------------------------ living
    def lived(self, before, after, sent=None, valence: Optional[float] = None,
              to: Optional[str] = None, seconds: Optional[float] = None) -> List[Dict[str, object]]:
        """One tick: ``before`` and ``after`` its action (``Observation``s), ``sent`` the
        action, ``valence`` its own felt valence if measured (else its body's), ``to``
        whom it spoke if it knows (the line it answered). Returns what changed bonds."""
        from world.api import TICK_SECONDS

        dt = float(seconds) if seconds is not None else TICK_SECONDS
        now = (float(self.clock()) if self.clock is not None
               else float(after.day) * 86400.0 + float(after.tick) * TICK_SECONDS)
        if valence is None and self.valence is not None:
            valence = self.valence()
        felt = body_valence(after.body) if valence is None else max(-1.0, min(1.0, float(valence)))
        if to is None:
            to = self.addressing
        if self.baseline is None:
            self.baseline = felt
        changes: List[Dict[str, object]] = []
        if self.last_decay is None or now - self.last_decay >= 60.0:
            # Before this tick's contact: the time since each bond was last in contact (or
            # last decayed) is time apart, and a person here now was apart until now — a
            # life that resumes after a stop decays the stop for them too.
            self.bonds.decay(now)
            self.last_decay = now
        contacts = self.contacts(after)
        for key, contact in contacts.items():
            bond = self.bond(key, now)
            bond.together += dt * contact.weight
            bond.last = now
            self.present[key] = now
            delta = TIME_RATE * dt * contact.weight * (felt - self.baseline)
            bond.warmth = _saturate(bond.warmth, delta)
        self.baseline += (felt - self.baseline) * min(dt / BASELINE_SECONDS, 1.0)
        changes += self._comfort(felt, now, contacts)
        changes += self._answers(after, sent, to, contacts, now)
        changes += self._hurt(before, after, contacts, now)
        changes += self._promises(after, contacts, now)
        if changes:
            self.events = (self.events + changes)[-50:]
        return changes

    def _comfort(self, felt: float, now: float, contacts: Dict[str, Contact]) -> List[Dict[str, object]]:
        """Comfort: while it is distressed, note since when and how low; when the distress eases by at
        least ``RELIEF`` within a few minutes, warm toward whoever was close or speaking, by how much it
        eased."""
        if felt < DISTRESS:
            since, low = self.distress or (now, felt)
            self.distress = (since, min(low, felt))
            return []
        if self.distress is None:
            return []
        since, low = self.distress
        # Distress that began long ago and eases only now is credited to nobody here.
        if now - since > COMFORT_SECONDS * 4:
            self.distress = None
            return []
        relief = felt - low
        if relief < RELIEF:
            return []
        self.distress = None
        changes = []
        for key, contact in contacts.items():
            if contact.weight < 0.3 and not contact.spoke:
                continue
            bond = self.bond(key, now)
            bond.warmth = _saturate(bond.warmth, COMFORT_GAIN * relief * max(contact.weight, 0.5))
            bond.comforted += 1
            changes.append({"key": key, "what": "comforted", "relief": round(relief, 3)})
        return changes

    def _answers(self, after, sent, to, contacts, now) -> List[Dict[str, object]]:
        """Being answered or ignored. After it speaks, anyone who speaks within ``ANSWER_TICKS`` warms
        it a little; if nobody does, the person it spoke to (when near enough to have heard) cools it a
        little. Notes whom it speaks to this tick, the nearest person when it does not know."""
        changes = []
        tick = int(after.tick)
        spoke = bool(getattr(sent, "say", None))
        if self.spoke is not None:
            when, whom = self.spoke
            answered = [k for k, c in contacts.items() if c.spoke]
            if answered:
                for key in answered:
                    bond = self.bond(key, now)
                    bond.warmth = _saturate(bond.warmth, ANSWERED_GAIN)
                    bond.answered += 1
                    changes.append({"key": key, "what": "answered"})
                self.spoke = None
            elif tick - when > ANSWER_TICKS:
                if whom and whom in contacts and contacts[whom].distance <= IGNORE_METRES:
                    bond = self.bond(whom, now)
                    bond.warmth = _saturate(bond.warmth, -IGNORED_LOSS)
                    bond.ignored += 1
                    changes.append({"key": whom, "what": "ignored"})
                self.spoke = None
        if spoke:
            whom = to
            if whom is None:
                near = [c for c in contacts.values() if c.distance <= IGNORE_METRES]
                whom = min(near, key=lambda c: c.distance).key if near else None
            self.spoke = (tick, whom)
        return changes

    def _hurt(self, before, after, contacts, now) -> List[Dict[str, object]]:
        """Hurt: when its pain rose this tick, blame the person the world's events name, or else the
        nearest person within reach of a bump, push or hit; their hurt grows and its warmth toward them
        falls with the pain."""
        pain = float(getattr(after.body, "pain", 0.0)) - float(getattr(before.body, "pain", 0.0)) \
            if before is not None else 0.0
        if pain <= 0.05:
            return []
        events = " ".join(str(e) for e in getattr(after, "events", []) or []).lower()
        blamed = [k for k, c in contacts.items()
                  if c.label and c.label.lower() in events]
        if not blamed and any(w in events for w in ("bump", "push", "hit", "kick", "step")):
            near = [c for c in contacts.values() if c.distance <= 1.2]
            blamed = [min(near, key=lambda c: c.distance).key] if near else []
        changes = []
        for key in blamed:
            bond = self.bond(key, now)
            bond.hurt = min(1.0, bond.hurt + HURT_GAIN * pain)
            bond.warmth = _saturate(bond.warmth, -HURT_WARMTH * pain)
            bond.hurt_events += 1
            changes.append({"key": key, "what": "hurt", "pain": round(pain, 3)})
        return changes

    # ------------------------------------------------------------------ promises
    def _promises(self, after, contacts, now) -> List[Dict[str, object]]:
        """Hear new promises in what people said, then settle the old ones: a promise to come back is
        kept when they return after leaving, one to bring something when a new one of that thing is
        near or held, any other when they are near again; one past its time is broken (unless they
        never left). Up to 20 open promises are kept."""
        seen_now = [s for s in getattr(after, "seen", []) or [] if not s.reflection]
        for key, contact in contacts.items():
            for match in PROMISES.finditer(contact.spoke or ""):
                verb, thing = match.group(1).lower(), (match.group(2) or "").lower()
                if verb in RETURNING or verb in BRINGING or verb in ("help", "do", "show"):
                    near = tuple(s.id for s in seen_now if s.kind == thing and s.distance <= 1.5)
                    self.promises.append(Promise(key, verb, thing, now, now + PROMISE_SECONDS,
                                                 near_before=near))
        changes = []
        kept: List[Promise] = []
        holding = str(getattr(after.body, "holding", "") or "")
        for promise in self.promises:
            here = promise.key in contacts
            if not here and promise.absent_since is None:
                promise.absent_since = now
            done = False
            if promise.verb in RETURNING:
                done = here and promise.absent_since is not None
            elif promise.verb in BRINGING and promise.thing:
                for seen in seen_now:
                    if seen.kind == promise.thing and seen.id not in promise.near_before and (
                            seen.distance <= 1.5 or seen.id == holding):
                        state = seen.state or {}
                        held_by = str(state.get("held_by", "") or "")
                        if not held_by or held_by == getattr(after, "agent", ""):
                            done = True
            else:
                contact = contacts.get(promise.key)
                done = contact is not None and contact.distance <= 1.5
            bond = self.bonds.get(promise.key)
            moot = promise.verb in RETURNING and promise.absent_since is None
            if done and bond is not None:
                bond.kept += 1
                changes.append({"key": promise.key, "what": "kept", "promise": promise.verb})
            elif now > promise.until and moot:
                pass                       # they never left: nothing to come back from
            elif now > promise.until and bond is not None:
                bond.broken += 1
                changes.append({"key": promise.key, "what": "broken", "promise": promise.verb})
            else:
                kept.append(promise)
        self.promises = kept[-20:]
        return changes

    # ------------------------------------------------------------------ telling
    def snapshot(self, limit: int = 12) -> Dict[str, Dict[str, float]]:
        """The closest bonds' numbers by display name (``Bonds.snapshot``)."""
        return self.bonds.snapshot(self.label, limit)

    def forget(self, key: str) -> bool:
        """Forget everything about ``key``: its name, presence, open promises and bond."""
        self.labels.pop(key, None)
        self.present.pop(key, None)
        self.promises = [p for p in self.promises if p.key != key]
        return self.bonds.forget(key)


def friendship_of(being, owner: str = "") -> Friendship:
    """A being's ``Friendship`` (``life.Being``), made the first time it is asked for."""
    found = getattr(being, "friendship", None)
    if found is None:
        found = Friendship(owner=owner)
        being.friendship = found
    return found
