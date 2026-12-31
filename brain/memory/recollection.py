"""Life memory: what it lived, who it met, and finding any of it again.

The glue between the being and its long memory. One ``LifeMemory`` per being lives
beside its mind state (``<state dir>/memory/``: ``people/`` and ``lifelog/``) and is
fed from three places, each a one-line hook in the code that owns the moment:

* **conversation** — every turn heard and said (``Mind.turn``, ``session.respond``):
  ``heard`` works out who is speaking (people memory: a name the world gives, the
  voice when there is a microphone — its voice print from the speaker model on the
  feature hosts, or its signature when none serves it (``voiceprint.py``) — the keyboard
  as the owner's own channel in ``talk.py``), writes the words verbatim with who, when
  and where, keeps what they told about themselves, and recalls what bears on it;
  ``said`` writes its own words;
* **the world** — every observation (``observe``): where it is, who is here (each body
  recognised or met), where each thing is when that changes, what it heard, what its
  actions did, what it is watching or reading, how its body feels;
* **perception** — around ``Brain.encode`` (``workspace`` / ``perceived``): recognised
  people and recalled moments enter the workspace as memory tokens, and the moment's
  hippocampal summary is attached to the rows that were waiting for it.

**Recall is hybrid** (``recall``): by meaning (the lifelog's embedding), by exact words
and names, and by time, place and person parsed from the question — "what did Alex say
on Tuesday evening", "what did Tobias say about the ball", "where did I leave the cup" — so
a name or a rare word is never lost to a fuzzy match, and "on Tuesday" is a filter, not
a hope. What comes back is the rows themselves: the quote is exact.

Nothing here leaves the machine: files beside the checkpoint, numpy, the standard
library. ``tests/test_life_memory.py`` checks that with sockets forbidden.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .diary import house_stamp, house_wall
from .lifelog import STATEMENT_FORMS, LifeLog, content_words, words
from .faces import FaceListener                                               # faces
from .people import PeopleMemory, Person, Recognition, ago, appearance
from .voiceprint import VoiceListener                                         # voiceprint

if TYPE_CHECKING:
    import torch

#: Seconds between two clips (or crops) of one person kept (``clips.py``): a meeting's few, not
#: every utterance.
CLIP_EVERY = 600.0
#: What a landmark says about where it is (common knowledge any child picks up): the
#: being is never told its room; it knows it is in the kitchen because it sees a sink.
LANDMARKS = {
    "bed": "bedroom", "bedside": "bedroom", "wardrobe": "bedroom",
    "sofa": "living room", "hearth": "living room", "fire": "living room",
    "fireplace": "living room", "tv": "living room", "television": "living room",
    "counter": "kitchen", "sink": "kitchen", "stove": "kitchen", "fridge": "kitchen",
    "table": "kitchen", "desk": "study", "shelf": "study", "bookshelf": "study",
    "mirror": "hall", "front_door": "hall", "tree": "garden", "bench": "garden",
    "fence": "garden", "gate": "garden",
}
PLACES = sorted(set(LANDMARKS.values()), key=len, reverse=True)
#: Words that only shape a question; they are not what it is about.
QUESTION_WORDS = frozenset("""
remember recall say said tell told mention mentioned ask asked talk talked speak spoke
did does do what when where who whom which why how ever earlier before last time
know knew think thought please could would happen happened about anything something
""".split())
PARTS_OF_DAY = {"morning": (5, 12), "afternoon": (12, 17), "evening": (17, 22),
                "night": (22, 29)}
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
UNITS = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 7 * 86400,
         "month": 30.44 * 86400, "year": 365.2425 * 86400}
NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
           "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15,
           "twenty": 20, "thirty": 30}
SPEECH = r"(?:say|said|tell|told|mention|mentioned|ask|asked|talk|talked|speak|spoke)"
GONE = re.compile(r"\b(?:while i was (?:gone|away|out)|since i (?:left|was (?:here|last here|away))|"
                  r"since (?:my|our) last (?:visit|talk|conversation)|since last time|"
                  r"since we (?:last )?(?:spoke|talked)|when i was(?:n't| not) (?:here|there))\b",
                  re.IGNORECASE)
WHERE = re.compile(r"\bwhere(?:'s| is| are| was| were| did (?:i|you|we|they|\w+) "
                   r"(?:leave|put|see|last see|find|drop))\s+(?:the |my |a |your |our )?"
                   r"([a-z]+(?: [a-z]+){0,2})", re.IGNORECASE)
#: Questions made only of common words, by the statements that answer them
#: (``lifelog.STATEMENT_FORMS``): "Where am I from?", "Where are we?" and "What is this
#: place?" share no uncommon word with "You live here with us in Oslo, Norway.", and every
#: word of the first two is too common to be indexed. Their form is what they share.
QUESTION_FORMS: Dict[str, "re.Pattern[str]"] = {
    "home": re.compile(
        r"\bwhere\s+(?:do|did|does)\s+(?:i|we|you)\s+(?:live|come\s+from|grow\s+up)\b"
        r"|\bwhere\s+(?:am\s+i|are\s+(?:we|you)|is\s+(?:he|she))\s+from\b"
        r"|\bwhere\s+(?:am\s+i|are\s+we|is\s+(?:this|here))(?:\s+(?:now|right\s+now))?\s*(?:[?.!]|$)"
        r"|\bwhere\s+(?:was|were)\s+(?:i|we|you)\s+born\b"
        r"|\bwhere(?:'s|\s+is)\s+(?:my\s+|our\s+|your\s+)?home\b"
        r"|\bwhere\s+is\s+(?:this|our|my|your)\s+(?:house|home|place)\b"
        r"|\b(?:what|which)\s+(?:country|town|city|place)\s+(?:is\s+(?:this|it|here)|am\s+i\s+in"
        r"|are\s+(?:we|you)\s+in|do\s+(?:i|we|you)\s+live\s+in)\b"
        r"|\bwhat(?:'s|\s+is)\s+this\s+place\b|\bwhat\s+place\s+is\s+this\b"),
    "name": re.compile(
        r"\bwho\s+(?:am\s+i|are\s+you)\s*(?:[?.!]|$)|\bwhat(?:'s|\s+is)\s+(?:my|your)\s+name\b"
        r"|\bwhat\s+(?:am\s+i|are\s+you)\s+called\b|\bwhat\s+do\s+(?:people|they|you|we)\s+call\s+(?:me|you)\b"),
}
FORM_MATCH = 0.6                 # a statement of the form a question asks for
FORM_ROWS = 400                  # the newest statements of a form that are weighed
RELEVANT = 0.2                   # below this a row is not a memory of what was asked
FEEL_EVERY = 300.0               # seconds between rows of how it feels, at most
#: Seconds within which a line the world brought and the turn that answers it, or its own
#: words said by a turn and heard back from the world, are one line, kept once.
SAME_LINE = 30.0
#: Things whose last place it keeps, to write a row only when one moves: past this many the
#: newest half (a robot's tracker names a thing anew when it is seen again after a while, so
#: every thing it ever saw was kept for as long as it lived).
THINGS_KEPT = 512
#: What a turn puts before words the speech host was unsure of (``live_in_world.py``, so it
#: can ask again). Kept once, as the words heard, their row marked ``unclear``.
UNCLEAR = "(unclear) "
GONE_AFTER = 60.0                # seconds out of sight before someone has left
REPEAT_EVENT = 60.0              # the same event again within this is not a new row
#: Things it is doing (a film, a book, a page on its computer: each page its own) whose last
#: line it keeps, to write a row only when the line changes: past this many the newest half
#: are kept. Every page it ever read was kept, with its text, for as long as it lived.
MEDIA_KEPT = 512


@dataclass
class _Line:
    """A line kept lately, to keep it once when it comes in two ways (``SAME_LINE``): when, its
    words, whether the world brought it (an observation) rather than a turn, whether a turn
    has taken it as its own since, and, for a line heard, who said it and its row."""

    t: float
    text: str
    world: bool
    claimed: bool = False
    recognition: Optional[Recognition] = None
    row: Optional[int] = None


@dataclass
class Query:
    """What a question asks for, parsed."""

    text: str
    terms: List[str]
    t0: Optional[float] = None
    t1: Optional[float] = None
    who: Optional[str] = None             # a pid, or "me" for its own words
    mentioned: Tuple[str, ...] = ()       # pids named in it (a soft preference)
    place: str = ""
    thing: str = ""
    kinds: Tuple[str, ...] = ()
    since_visit: bool = False
    form: str = ""                        # a QUESTION_FORMS name: its statements answer it
    about: str = ""                       # whom it asks about: "me" (itself) or a pid


def question_form(text: str) -> str:
    """The form (``QUESTION_FORMS``) of a question, or ""."""
    lowered = str(text or "").lower().replace("\u2019", "'")
    return next((name for name, pattern in QUESTION_FORMS.items() if pattern.search(lowered)), "")


def _subject(text: str) -> str:
    """Whom a statement of a form is about, by the first person word of the sentence
    that states it: "you" (the one told), "we", "i" (the one telling), or "" (someone
    named, or no one)."""
    lowered = str(text or "").lower().replace("\u2019", "'")
    for sentence in re.split(r"(?<=[.!?])\s+", lowered):
        if sentence.rstrip().endswith("?") or not any(
                pattern.search(sentence) for pattern in STATEMENT_FORMS.values()):
            continue
        found = re.search(r"\b(you|your|yours|we|our|us|i|my|me)\b", sentence)
        word = found.group(1) if found else ""
        return {"your": "you", "yours": "you", "our": "we", "us": "we", "my": "i",
                "me": "i"}.get(word, word)
    return ""


def _about(row: Dict[str, object], about: str) -> float:
    """1 if a statement row is about ``about`` ("me": the being itself, or a pid), -1 if
    it is about someone else, 0 if it does not say. "You live in Oslo" heard is about it;
    "I live down the road" heard from Ingrid is about Ingrid; its own "I live here" is
    about it."""
    subject, kind = _subject(str(row.get("text", ""))), row.get("k")
    if not subject:
        return 0.0
    if kind in ("heard", "told"):
        if subject in ("you", "we"):
            target = {"me"} | ({str(row.get("who"))} if subject == "we" and row.get("who") else set())
        else:
            target = {str(row.get("who") or "")}
    elif kind == "said":
        target = {"me"} if subject in ("i", "we") else {str(row.get("to") or "")}
    else:
        return 0.0
    return 1.0 if about in target else -1.0


def _day_start(moment: dt.datetime) -> dt.datetime:
    return moment.replace(hour=0, minute=0, second=0, microsecond=0)


def parse_time(text: str, now: float) -> Tuple[Optional[float], Optional[float]]:
    """A time window from words like "yesterday evening", "on Tuesday", "3 hours ago",
    "last week", "this morning", "at 3pm" — on the house's clock (``diary.house_wall``: the
    clock its night and its diary keep, whatever zone this machine keeps), relative to ``now``."""
    lowered = text.lower()
    today = house_wall(now)
    midnight = _day_start(today)
    day: Optional[dt.datetime] = None
    t0 = t1 = None

    match = re.search(r"\b(\d+|" + "|".join(NUMBERS) + r")\s+(second|minute|hour|day|week|month|year)s?\s+ago\b",
                      lowered)
    if match:
        count = int(match.group(1)) if match.group(1).isdigit() else NUMBERS[match.group(1)]
        unit = UNITS[match.group(2)]
        target = now - count * unit
        if unit >= 86400:
            day = _day_start(house_wall(target))
            span = max(1, int(round(unit / 86400 * 0.5))) if unit > 86400 else 1
            t0 = house_stamp(day - dt.timedelta(days=span - 1 if span > 1 else 0))
            t1 = house_stamp(day + dt.timedelta(days=span))
        else:
            t0, t1 = target - 0.5 * unit * max(1, count) ** 0.5, target + 0.5 * unit * max(1, count) ** 0.5
            t1 = min(t1, now)
        return t0, t1
    if re.search(r"\byesterday\b", lowered):
        day = midnight - dt.timedelta(days=1)
    elif re.search(r"\b(today|this morning|this afternoon|this evening|tonight)\b", lowered):
        day = midnight
    elif re.search(r"\blast night\b", lowered):
        day = midnight - dt.timedelta(days=1)
        return house_stamp(day + dt.timedelta(hours=18)), house_stamp(midnight + dt.timedelta(hours=5))
    else:
        for index, name in enumerate(WEEKDAYS):
            if re.search(rf"\b{name}s?\b", lowered):
                back = (today.weekday() - index) % 7
                back = back or (7 if not re.search(rf"\b(this|today) {name}\b", lowered) else 0)
                day = midnight - dt.timedelta(days=back)
                break
    if day is None:
        if re.search(r"\blast week\b", lowered):
            monday = midnight - dt.timedelta(days=today.weekday() + 7)
            return house_stamp(monday), house_stamp(monday + dt.timedelta(days=7))
        if re.search(r"\bthis week\b", lowered):
            monday = midnight - dt.timedelta(days=today.weekday())
            return house_stamp(monday), now
        if re.search(r"\blast month\b", lowered):
            return now - 60 * 86400, now - 30 * 86400 + 86400
        if re.search(r"\blast year\b", lowered):
            return now - 2 * 365.2425 * 86400, now - 365.2425 * 86400 + 86400
    hour = re.search(r"\bat (\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", lowered)
    part = next((p for p in PARTS_OF_DAY if re.search(rf"\b{p}\b", lowered)), None)
    if day is None and (hour or part):
        day = midnight
    if day is None:
        return None, None
    if hour:
        h = int(hour.group(1)) % 24
        if hour.group(3) == "pm" and h < 12:
            h += 12
        centre = day + dt.timedelta(hours=h, minutes=int(hour.group(2) or 0))
        return house_stamp(centre - dt.timedelta(minutes=45)), house_stamp(centre + dt.timedelta(minutes=45))
    if part:
        a, b = PARTS_OF_DAY[part]
        return house_stamp(day + dt.timedelta(hours=a)), house_stamp(day + dt.timedelta(hours=b))
    return house_stamp(day), house_stamp(day + dt.timedelta(days=1))


def when_text(t: float, now: Optional[float] = None) -> str:
    """A row's time as people read it ("Mon 03 Mar 2025 14:05", on the house's clock), with how
    long ago when ``now`` is given."""
    moment = house_wall(t)
    label = moment.strftime("%a %d %b %Y %H:%M")
    return f"{label} ({ago((now or time.time()) - t)})" if now is not None else label


class EpisodeVectors:
    """Model-space vectors (the hippocampal summary of the moment) for the rows that
    have one — turns of conversation — so a recalled moment can enter the workspace
    the way a recalled episode does. Appended on disk, one file per vector width; the
    newest ``CACHE`` read or written are kept in memory too (a vector is
    ``model_dim`` floats: 10 KB on the Spark, and a life adds hundreds of thousands).
    The width is ``model_dim``, which no growth changes (``brain/growth/ops.py``: deeper,
    wider in the workspace's own feed-forward, more memory, sharper sight), so a grown brain
    reads every earlier moment's summary; only a brain made anew at another width starts
    a folder of its own.

    Which place in the files holds a row's vector is read from the rows file itself
    (``rows.i64``), not from a dict: rows are appended in the order the lifelog numbered
    them, so a row is found by bisection over the file, and a forgotten one (its id -1)
    is stepped over. A dict of every moment of the life cost ~100 B a moment in memory
    for as long as the process lived (``docs/soak.md``, finding B). Should the file ever
    hold rows out of order (nothing here writes them so), it is read into a dict as
    before."""

    CACHE = 4096
    CHUNK = 65_536            # rows read at once when stepping over forgotten ones

    def __init__(self, root: Path, dim: int):
        self.root = Path(root) / f"d{dim}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._vectors = self.root / "vectors.f16"
        self._rows = self.root / "rows.i64"
        for path in (self._vectors, self._rows):
            path.touch(exist_ok=True)
        count = min(self._rows.stat().st_size // 8, self._vectors.stat().st_size // (2 * dim))
        # A crash between the two appends of ``add`` leaves one file longer: both are cut
        # back to the moments both hold, so the next vector goes where its row says.
        for path, width in ((self._vectors, 2 * dim), (self._rows, 8)):
            if path.stat().st_size != count * width:
                os.truncate(path, count * width)
        self.count = count
        self._cache: Dict[int, np.ndarray] = {}
        self._map: Optional[np.ndarray] = None
        self._dict: Optional[Dict[int, int]] = None      # only for a file out of order
        self._last, self._known = self._scan()
        self.slot = _Slots(self)

    # ------------------------------------------------------------- the index
    def _scan(self) -> Tuple[int, int]:
        """The newest row and how many are not forgotten; a file whose rows are not in
        increasing order is read into ``_dict`` instead."""
        last, known = -1, 0
        with open(self._rows, "rb") as handle:
            for start in range(0, self.count, 1 << 20):
                block = np.fromfile(handle, dtype=np.int64, count=min(1 << 20, self.count - start))
                valid = block[block >= 0]
                if valid.size and (valid[0] <= last or np.any(np.diff(valid) <= 0)):
                    self._dict = {int(r): i for i, r in
                                  enumerate(np.fromfile(self._rows, dtype=np.int64, count=self.count))
                                  if r >= 0}
                    return (max(self._dict) if self._dict else -1), len(self._dict)
                if valid.size:
                    last = int(valid[-1])
                known += int(valid.size)
        return last, known

    def _rows_now(self) -> np.ndarray:
        if self._map is None or len(self._map) != self.count:
            self._map = np.memmap(self._rows, dtype=np.int64, mode="r", shape=(self.count,))
        return self._map

    def find(self, row: int) -> Optional[int]:
        """Where ``row``'s vector is in the files, or None."""
        row = int(row)
        if self._dict is not None:
            return self._dict.get(row)
        if row < 0 or row > self._last or self.count == 0:
            return None
        rows = self._rows_now()
        lo, hi = 0, self.count
        while lo < hi:
            mid = (lo + hi) // 2
            at = self._kept_from(rows, mid, hi)
            if at == hi:                      # only forgotten rows from mid on
                hi = mid
                continue
            value = int(rows[at])
            if value == row:
                return at
            if value < row:
                lo = at + 1
            else:
                hi = mid
        return None

    def _kept_from(self, rows: np.ndarray, at: int, end: int) -> int:
        """The first place at or after ``at`` (before ``end``) whose row is not forgotten;
        ``end`` if there is none."""
        while at < end:
            if rows[at] >= 0:
                return at
            stop = min(end, at + self.CHUNK)
            found = np.flatnonzero(np.asarray(rows[at:stop]) >= 0)
            if found.size:
                return at + int(found[0])
            at = stop
        return end

    # ------------------------------------------------------------- writing
    def add(self, row: int, vector: np.ndarray) -> None:
        """Keep the vector of lifelog row ``row``, appended to the files (the vector first, then
        its row id). A vector of the wrong width, or a row already kept, is ignored. A row that
        arrives out of order switches lookups to a dict from then on."""
        vector = np.asarray(vector, dtype=np.float16).reshape(-1)
        row = int(row)
        if vector.size != self.dim or row < 0 or (row <= self._last and self.find(row) is not None):
            return
        if self._dict is None and row <= self._last:
            # Out of order (a lifelog numbered again?): kept, and looked up by a dict from now.
            self._dict = {int(r): i for i, r in
                          enumerate(np.fromfile(self._rows, dtype=np.int64, count=self.count)) if r >= 0}
        with open(self._vectors, "ab") as handle:
            handle.write(vector.tobytes())
        with open(self._rows, "ab") as handle:
            handle.write(np.int64(row).tobytes())
        if self._dict is not None:
            self._dict[row] = self.count
        self.count += 1
        self._known += 1
        self._last = max(self._last, row)
        self._remember(row, vector.astype(np.float32))

    def _remember(self, row: int, vector: np.ndarray) -> None:
        """Into the cache, the oldest entry out when it is full."""
        self._cache.pop(row, None)
        while len(self._cache) >= self.CACHE:
            self._cache.pop(next(iter(self._cache)))
        self._cache[row] = vector

    def forget(self, rows: Sequence[int]) -> int:
        """Remove the vectors of these lifelog rows (forgetting a person on their
        request, ``brain/research/governance.py``): each one is zeroed where it lies and
        its row id becomes -1, in place, so the others stay where they are. Returns how
        many were removed."""
        found = {int(r): self.find(int(r)) for r in set(int(r) for r in rows)}
        found = {r: s for r, s in found.items() if s is not None}
        if not found:
            return 0
        slots = sorted(found.values())
        zero = np.zeros(self.dim, dtype=np.float16).tobytes()
        self._map = None
        with open(self._vectors, "r+b") as vectors, open(self._rows, "r+b") as ids:
            for slot in slots:
                vectors.seek(2 * self.dim * slot)
                vectors.write(zero)
                ids.seek(8 * slot)
                ids.write(np.int64(-1).tobytes())
            vectors.flush()
            ids.flush()
            os.fsync(vectors.fileno())
            os.fsync(ids.fileno())
        for row in found:
            self._cache.pop(row, None)
            if self._dict is not None:
                self._dict.pop(row, None)
        self._known -= len(slots)
        return len(slots)

    def get(self, row: int) -> Optional[np.ndarray]:
        """The vector of lifelog row ``row`` (float32), or None if it has none."""
        if row in self._cache:
            return self._cache[row]
        slot = self.find(row)
        if slot is None:
            return None
        with open(self._vectors, "rb") as handle:
            handle.seek(2 * self.dim * slot)
            vector = np.frombuffer(handle.read(2 * self.dim), dtype=np.float16).astype(np.float32)
        self._remember(row, vector)
        return vector


class _Slots:
    """``EpisodeVectors.slot``: row -> place, read from the rows file (``in``, ``get``,
    ``[]``, ``len``), as the dict it replaces was used."""

    def __init__(self, vectors: EpisodeVectors):
        self._vectors = vectors

    def __contains__(self, row) -> bool:
        try:
            return self._vectors.find(int(row)) is not None
        except (TypeError, ValueError):
            return False

    def get(self, row, default=None):
        """The place of ``row``'s vector, or ``default``."""
        found = self._vectors.find(int(row))
        return default if found is None else found

    def __getitem__(self, row) -> int:
        found = self._vectors.find(int(row))
        if found is None:
            raise KeyError(row)
        return found

    def __len__(self) -> int:
        return self._vectors._known

    def __iter__(self):
        vectors = self._vectors
        with open(vectors._rows, "rb") as handle:
            for start in range(0, vectors.count, 1 << 20):
                block = np.fromfile(handle, dtype=np.int64, count=min(1 << 20, vectors.count - start))
                yield from (int(r) for r in block if r >= 0)


class LifeMemory:
    """Its long memory: people and the lifelog, fed by hooks. See the module docstring."""

    def __init__(self, root: Union[str, Path], clock: Optional[Callable[[], float]] = None,
                 dim: int = 128, block: int = 65_536, lists: int = 1024, writable: bool = True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.clock = clock or time.time
        self.people = PeopleMemory.load(self.root / "people")
        self.log = LifeLog(self.root / "lifelog", dim=dim, block=block, lists=lists,
                           writable=writable)
        self.run = f"run{uuid.uuid4().hex[:12]}"       # a body's world id means something in this run only
        self.place = ""
        self.present: Dict[str, float] = {}
        self.speaker: Optional[Recognition] = None
        self.recalled: List[Dict[str, object]] = []
        self.query: Optional[Query] = None
        self.keyboard_is_owner = True            # talk.py: the person typing is its owner
        self.diary_prefix: Optional[Path] = None   # <checkpoint>: where its diary is kept
        self.paused = False
        self._pending: List[int] = []
        self._heard_recently: Deque[_Line] = deque(maxlen=64)
        self.last_heard_row: Optional[int] = None
        self._moments_since_recall = 0
        self._said_recently: Deque[_Line] = deque(maxlen=32)
        self._things: Dict[str, Tuple[str, str]] = {}
        self._media: Dict[str, str] = {}
        self._events: Dict[str, float] = {}
        self._felt: Tuple[float, str] = (float("-inf"), "")
        self._calibrated: Dict[Tuple[str, str], float] = {}
        self._episodes: Optional[EpisodeVectors] = None
        self.last_row: Optional[int] = None
        # >>> voiceprint: a voice heard becomes its print (the speaker model the brain's
        # feature source serves, attached by the session) and its signature
        self.voices = VoiceListener()
        # <<< voiceprint
        # >>> faces: a face it sees becomes a face cue, through the vision encoder the
        # brain's feature source serves (attached by the session, as the voices are)
        self.faces = FaceListener(clock=self.now)
        # <<< faces
        # >>> clips: who may have short clips of their voice and crops of their face kept as they are
        # (``clips.py``): the owner, whose decision it was; others by their consent, which the life
        # is told (``live_in_world.py`` sets this from the research record's consents)
        self.keeps: Callable[[Person, str], bool] = lambda person, kind: bool(person.owner)
        self._clipped: Dict[Tuple[str, str], float] = {}
        self._crops: Dict[str, Tuple[str, np.ndarray, np.ndarray]] = {}
        # <<< clips

    # ------------------------------------------------------------- the clock
    def now(self) -> float:
        """The time now, by its clock."""
        return float(self.clock())

    @property
    def writable(self) -> bool:
        """Whether rows can be written now: the lifelog is open for writing and not paused."""
        return self.log.writable and not self.paused

    def write(self, row: Dict[str, object]) -> Optional[int]:
        """Append one row to the lifelog and return its id (None when not writable). Empty fields
        are dropped, the time defaults to now, and the place it is in is added unless the row says
        where someone went."""
        if not self.writable:
            return None
        row = {k: v for k, v in row.items() if v not in (None, "", [], {})}
        row.setdefault("t", self.now())
        if self.place and "place" not in row and not row.get("gone"):
            row["place"] = self.place                 # where it was (not where they went)
        self.last_row = self.log.append(row)
        return self.last_row

    # ------------------------------------------------------------- conversation
    def heard(self, speaker: str, text: str, waveform: Optional[np.ndarray] = None,
              rate: int = 16_000, channel: str = "") -> Optional[Recognition]:
        """Someone said ``text`` to it (the turn that answers it: ``Mind.turn``, a session's
        ``respond``). Who (recognised or met), and the words, kept. A line the world brought a
        moment ago (``observe``) that no turn has taken yet is this one, kept already
        (``SAME_LINE``); anything else is kept, the same words said again included."""
        text = str(text or "").strip()
        unclear = text.startswith(UNCLEAR)
        if unclear:
            text = text[len(UNCLEAR):].strip()
        if not text or self.paused:
            return None
        now = self.now()
        for line in reversed(self._heard_recently):
            if line.world and not line.claimed and line.text == text and now - line.t < SAME_LINE:
                line.claimed = True                        # the world already kept it
                recognition = line.recognition
                self.speaker = recognition
                pid = recognition.person.pid if recognition.person is not None else ""
                self._recall_for(text, pid, exclude=(line.row,) if line.row is not None else ())
                return recognition
        name = "" if speaker in ("", "someone", "you", "being") else speaker
        cues: Dict[str, np.ndarray] = {}
        listened = waveform is not None and len(waveform) > rate // 2
        if listened:                    # >>> voiceprint: the print and the signature <<<
            cues = self.voices.cues(np.asarray(waveform, np.float32), rate)
        owner = self.people.owner
        if speaker in ("you", "") and not listened and self.keyboard_is_owner and owner is not None:
            name, channel = owner.name, channel or "keyboard"
        recognition = self.people.perceive(cues, name=name, when=now, place=self.place)
        if listened and self._sure(recognition, name):          # clips: their voice, by consent
            self._keep_clip(recognition.person, "voice_clips", (waveform, rate), now)
        return self._heard_from(recognition, text, now, channel=channel or ("voice" if listened else ""),
                                unclear=unclear)

    def _heard_from(self, recognition: Recognition, text: str, now: float, channel: str = "",
                    extra: Optional[Dict[str, object]] = None, world: bool = False,
                    unclear: bool = False) -> Recognition:
        """Keep an utterance from a recognised (or unknown) speaker: a ``heard`` row with who said
        it, the channel and who else was present; their record learns what they said; they become
        the current speaker; and what it remembers about the words is recalled. ``world``: the
        world brought it (``observe``), and the turn that answers it will bring it again.
        ``unclear``: the speech host was unsure of the words; the row says so, and nothing is
        learned from them about the speaker (a name or a fact misheard). Returns the
        recognition, its person refreshed from the people store."""
        person = recognition.person
        pid = person.pid if person is not None else ""
        if pid:
            self.present[pid] = now
        row = self.write({"t": now, "k": "heard", "who": pid,
                          "name": person.label if person is not None else "someone",
                          "text": text, "ch": channel, "unclear": True if unclear else None,
                          "with": sorted(p for p in self.present if p != pid), **(extra or {})})
        if row is not None:
            self._pending.append(row)
            self.last_heard_row = row
        if person is not None:
            if unclear:
                person.utterances += 1
            else:
                self.people.heard(person.pid, text, when=now, row=row)
            person = self.people.people.get(person.pid) or recognition.person
            recognition.person = person
        self.speaker = recognition
        self._heard_recently.append(_Line(now, text, world, recognition=recognition, row=row))
        self._recall_for(text, pid, exclude=(row,) if row is not None else ())
        return recognition

    def said(self, text: str, heard_back: bool = False) -> Optional[int]:
        """Its own words, kept exactly. Said by a turn (``on_said``), and heard back when it
        says them in a world (``heard_back``, from ``observe``): one line, kept once
        (``SAME_LINE``). Heard back, words said lately are not kept again; said by a turn, only
        words the world brought back a moment ago that no turn has taken are this line, so the
        same words said again are kept again."""
        text = str(text or "").strip()
        if not text or self.paused:
            return None
        now = self.now()
        for line in reversed(self._said_recently):
            if line.text != text or now - line.t >= SAME_LINE:
                continue
            if heard_back:
                return None
            if line.world and not line.claimed:
                line.claimed = True
                return None
        self._said_recently.append(_Line(now, text, heard_back))
        to = self.speaker.person.pid if self.speaker and self.speaker.person else ""
        row = self.write({"t": now, "k": "said", "who": "me", "name": "me", "to": to,
                          "text": text})
        if row is not None:
            self._pending.append(row)
        return row

    def told(self, question: str, answer: str, source: str) -> Optional[int]:
        """What an instrument told it when it asked (marked with where it came from)."""
        if not answer.strip() or self.paused:
            return None
        return self.write({"k": "told", "source": source, "name": source,
                           "q": question.strip()[:400], "text": answer.strip()})

    # ------------------------------------------------------------- the world
    def observe(self, obs) -> None:
        """One world observation (``world.api.Observation``): kept compactly, as
        changes — who arrived or left, where each thing went, what it heard and did."""
        if self.paused:
            return
        now = self.now()
        seen = list(getattr(obs, "seen", []) or [])
        near = [s for s in seen if not s.reflection and s.kind != "person"
                and (LANDMARKS.get(s.id) or LANDMARKS.get(s.kind)) and s.distance < 7.0]
        if near:
            nearest = min(near, key=lambda s: s.distance)
            place = LANDMARKS.get(nearest.id) or LANDMARKS.get(nearest.kind) or ""
            if place and place != self.place:
                self.place = place
                self.write({"t": now, "k": "place", "text": f"in the {place}"})     # data, not its words

        bodies: Dict[str, Recognition] = {}
        for item in seen:
            if item.kind != "person" or item.reflection:
                continue
            track = f"{self.run}:{item.id}"
            known = self.people.by_track(track)
            face = self._face_of(obs, item, track, now)                       # faces
            sharper = self._crops.pop(track, None)          # clips: a robot camera's crop of it
            if known is not None and now - self._calibrated.get((known.pid, "seen"), -1e9) < 5.0 \
                    and (not item.name or known.called(item.name)):
                recognition = Recognition(known, 6.0)          # following them with its eyes
                self.people._seen(known, now, self.place)
                if face:                  # faces: a new view of a face it is following
                    self.people._calibrate(known.pid, face, True)
                    self.people._learn(known, face, "", when=now)
            else:
                # A person who did not agree that their face may be recorded (the life marks
                # their body ``withheld``: brain/research/capture.py) is known by name alone:
                # neither their avatar's look nor a face view of theirs is kept.
                look = {} if "face" in getattr(item, "withheld", ()) else {"world": appearance(item)}
                recognition = self.people.perceive({**look, **face}, name=item.name,
                                                   track=track, when=now, place=self.place)
                if recognition.person is not None:
                    self._calibrated[(recognition.person.pid, "seen")] = now
            if recognition.person is None:
                continue
            bodies[item.id] = recognition
            if face and sharper is not None:
                self._keep_clip(recognition.person, "face_crops", sharper, now)          # clips
            pid = recognition.person.pid
            if pid not in self.present:
                self.write({"t": now, "k": "scene", "who": pid, "name": recognition.person.label,
                            "text": f"{recognition.person.label} was here"
                                    + (" (someone new)" if recognition.new else "")})
            self.present[pid] = now
        for pid, last in list(self.present.items()):
            if now - last > GONE_AFTER:
                person = self.people.people.get(pid)
                del self.present[pid]
                if person is not None:
                    self.write({"t": now, "k": "scene", "who": pid, "name": person.label,
                                "text": f"{person.label} left", "gone": True})

        for item in seen:
            state = item.state or {}
            where = ""
            if state.get("held_by"):
                holder = str(state["held_by"])
                recognised = bodies.get(holder)
                holder = recognised.person.label if recognised and recognised.person else (
                    "me" if holder == getattr(obs, "agent", "") else holder)
                where = f"held by {holder}"
            elif state.get("in"):
                where = f"in the {state['in']}"
            elif state.get("on"):
                where = f"on the {state['on']}"
            if not where or item.reflection:
                continue
            key = item.id
            if self._things.get(key) != (where, self.place):
                self._things.pop(key, None)                          # the newest last
                self._things[key] = (where, self.place)
                if len(self._things) > THINGS_KEPT:
                    self._things = dict(list(self._things.items())[-(THINGS_KEPT // 2):])
                self.write({"t": now, "k": "scene", "thing": item.kind, "tid": item.id,
                            "where": where, "text": f"the {item.kind} was {where}"})

        for heard in getattr(obs, "heard", []) or []:
            if not heard.text:
                continue
            if heard.own:
                self.said(heard.text, heard_back=True)
                continue
            if heard.speaker == "film":
                continue                                   # the screen's words: media rows
            speaking = [(abs(s.bearing - heard.bearing), sid) for sid, s in
                        ((s.id, s) for s in seen if s.kind == "person" and not s.reflection
                         and (s.state or {}).get("speaking"))]
            body = bodies.get(min(speaking)[1]) if speaking else None
            voice = self._voice_of(heard)            # voiceprint: when the world sends sound
            if body is not None and body.person is not None and (
                    not heard.speaker or body.person.called(heard.speaker) or not body.person.name):
                recognition = self.people.perceive(voice, name=heard.speaker, track=f"{self.run}:{min(speaking)[1]}",
                                                   when=now, place=self.place)
            elif heard.speaker or voice:
                recognition = self.people.perceive(voice, name=heard.speaker, when=now, place=self.place)
            else:
                recognition = Recognition(None)
            from ..embodiment.senses import unsure

            self._heard_from(recognition, heard.text, now, channel="world", world=True,
                             unclear=unsure(heard))
            if voice and self._sure(recognition, heard.speaker or ""):
                self._keep_clip(recognition.person, "voice_clips", self._sound_of(heard), now)   # clips

        for event in getattr(obs, "events", []) or []:
            event = str(event)
            if now - self._events.get(event, float("-inf")) >= REPEAT_EVENT:
                self.write({"t": now, "k": "event", "text": event})
            self._events[event] = now                  # bumping a wall for a minute is one row
            if len(self._events) > 512:
                self._events = dict(list(self._events.items())[-256:])

        for media in getattr(obs, "media", []) or []:
            key = f"{media.source}:{media.item or media.title}"
            line = media.text or ""
            if self._media.get(key) != line:
                first = key not in self._media
                self._media.pop(key, None)                 # the newest last
                self._media[key] = line
                if len(self._media) > MEDIA_KEPT:
                    self._media = dict(list(self._media.items())[-(MEDIA_KEPT // 2):])
                verb = {"screen": "watching", "book": "reading", "music": "listening to",
                        "computer": "reading"}.get(media.source, "with")
                title = media.title or ("the computer" if media.source == "computer" else "")
                self.write({"t": now, "k": "media", "title": media.title, "source": media.source,
                            **({"began": True} if first or not line else {}),     # data, not its words
                            "text": (f"{verb} {title}" if first or not line else line)})
                if first and line and media.source == "computer" and media.item:
                    # a page it looked up on its computer: its words, kept as it read them
                    self.write({"t": now, "k": "media", "title": media.title, "source": media.source,
                                "url": media.item, "text": line})

        body = getattr(obs, "body", None)
        if body is not None:
            felt = []
            for value, low, word in ((body.energy, 0.35, "hungry"), (body.rest, 0.3, "tired"),
                                     (body.health, 0.7, "unwell")):
                if value < low:
                    felt.append(word)
            if body.warmth < 0.3:
                felt.append("cold")
            elif body.warmth > 0.75:
                felt.append("hot")
            if body.pain > 0.3:
                felt.append("in pain")
            self._feel(", ".join(felt) or "comfortable", now)

    # >>> faces
    def _face_of(self, obs, item, track: str, now: float) -> Dict[str, np.ndarray]:
        """The face cue of a person in view whose face the world says it can see
        (``Seen.face``), cropped from this observation's view: once every
        ``faces.EVERY`` seconds per person at most; nothing without a face or a view."""
        box = getattr(item, "face", None)
        if not box or getattr(obs, "view", None) is None:
            return {}
        size = int(getattr(obs, "view_size", 0) or 0)
        full = getattr(obs, "full_view", None)
        cues = self.faces.cues(obs.view, box, size=size, key=track, now=now, full=full)
        if cues and full is not None:
            # A robot camera's sharper frame, which the day's archive does not keep: its crop, kept
            # (by consent, ``_keep_clip``) so the view can be made again through new eyes.
            from .faces import as_image, crop

            sharper = as_image(full)
            if sharper is not None and sharper.shape[0] > size:
                image = crop(sharper, box)
                if image is not None:
                    self._crops[track] = (next(iter(cues)), image, next(iter(cues.values())))
        root = getattr(self.people, "root", None)
        if cues and root is not None:
            # Where it was seen, so the view can be made again from the archived frame when its
            # eyes' encoder is upgraded (``faces.Sightings``, ``brain/growth/senses.py``).
            from .faces import Sightings

            try:
                for cue, vector in cues.items():
                    Sightings(root).add(now, box, size, cue, vector, full=full is not None)
            except OSError as error:
                print(f"[memory] a face's sighting was not kept ({error})")
        return cues
    # <<< faces

    # >>> clips
    @staticmethod
    def _sure(recognition: Recognition, name: str) -> bool:
        """Whether a voice is surely ``recognition``'s person: they said who they are (``name``), or
        it was recognised as surely as the people memory itself trusts (evidence 3, margin 2). A
        clip is filed under nobody else's name."""
        person = recognition.person
        if person is None or recognition.new:
            return False
        return bool(name and person.called(name)) or (recognition.evidence >= 3.0 and recognition.margin >= 2.0)

    def _keep_clip(self, person, kind: str, what, now: float) -> None:
        """Keep a clip of ``person``'s voice (``what``: samples and their rate) or a crop of their
        face (``what``: cue, crop, view), once every ``CLIP_EVERY`` seconds at most, only by consent
        (``keeps``) and never without a people memory on disk."""
        root = getattr(self.people, "root", None)
        if what is None or root is None or not self.keeps(person, kind) \
                or now - self._clipped.get((person.pid, kind), -1e18) < CLIP_EVERY:
            return
        from .clips import Clips
        from .faces import digest

        try:
            if kind == "voice_clips":
                if Clips(root).add_voice(person.pid, *what, when=now) is None:
                    return
            else:
                _, image, view = what
                Clips(root).add_face(person.pid, image, when=now, view=digest(view))
        except OSError as error:
            print(f"[memory] a clip was not kept ({error})")
            return
        self._clipped[(person.pid, kind)] = now

    def _sound_of(self, heard):
        """A ``Heard``'s own sound as float samples and their rate, or None."""
        audio = getattr(heard, "audio", None)
        if audio is None or not len(audio):
            return None
        if isinstance(audio, (bytes, bytearray, memoryview)):
            audio = np.frombuffer(bytes(audio), dtype=np.int16).astype(np.float32) / 32768.0
        return np.asarray(audio, np.float32), int(getattr(heard, "rate", 0) or 16_000)
    # <<< clips

    # >>> voiceprint
    def _voice_of(self, heard) -> Dict[str, np.ndarray]:
        """Voice cues from a world voice's own sound, when the world sends it (a
        ``Heard`` with ``audio``: float samples, or 16-bit PCM bytes, at ``rate``); the
        world's speech is text alone today, and then this is nothing."""
        audio = getattr(heard, "audio", None)
        if audio is None or not len(audio):
            return {}
        if isinstance(audio, (bytes, bytearray, memoryview)):
            audio = np.frombuffer(bytes(audio), dtype=np.int16).astype(np.float32) / 32768.0
        rate = int(getattr(heard, "rate", 0) or 16_000)
        return self.voices.cues(np.asarray(audio, np.float32), rate)
    # <<< voiceprint

    def _feel(self, words_: str, now: float) -> None:
        last_t, last = self._felt
        if words_ != last or now - last_t > FEEL_EVERY:
            if words_ != last or now - last_t > 6 * FEEL_EVERY:
                self.write({"t": now, "k": "feel", "text": f"felt {words_}"})     # data, not its words
            self._felt = (now, words_)

    # ------------------------------------------------------------- perception
    def workspace(self, session) -> Optional["torch.Tensor"]:
        """Memory tokens for this moment, ``[1, K, model_dim]``, or None: the person it
        is with (their vector, faded by how unfamiliar they are) and up to two recalled
        moments (their hippocampal summaries). The brain projects them as it projects a
        recalled episode (``Hippocampus.retrieval_project``)."""
        import torch

        dim = int(session.cfg.model_dim)
        tokens: List[np.ndarray] = []
        speaker = self.speaker.person if self.speaker is not None else None
        if speaker is not None:
            vector = self.people.vectors.get(speaker.pid)
            if vector is not None and vector.size < dim:            # from before it grew wider
                vector = np.pad(vector, (0, dim - vector.size))
            if vector is not None and vector.size == dim:
                tokens.append(vector * max(speaker.familiarity(), 0.05))
        episodes = self._episode_store(dim)
        recent = self._moments_since_recall < 3          # a reminder fades after a few moments
        for hit in (self.recalled[:2] if recent else []):
            vector = episodes.get(int(hit["id"])) if episodes is not None else None
            if vector is None:
                vector = self._narrower(int(hit["id"]), dim)          # from before it grew wider
            if vector is not None:
                tokens.append(vector)
        if not tokens:
            return None
        stacked = torch.from_numpy(np.stack(tokens).astype(np.float32)).unsqueeze(0)
        return stacked.to(session.device, session.cfg.torch_dtype)

    def perceived(self, session, outputs) -> None:
        """After a moment is perceived: its summary goes to the rows that waited for
        it and to the speaker's token; how it feels is kept now and then."""
        if self.paused:
            return
        self._moments_since_recall += 1
        if self._pending and outputs is not None and "memory" in outputs:
            import torch

            with torch.no_grad():
                summary = session.model.hippocampus.summarize(outputs["memory"][0])
            vector = summary.detach().float().cpu().numpy().reshape(-1)
            episodes = self._episode_store(vector.size)
            for row in self._pending:
                episodes.add(row, vector)
            speaker = self.speaker.person if self.speaker is not None else None
            if speaker is not None:
                self.people.remember_vector(speaker.pid, vector)
            self._pending.clear()
        observation = getattr(session, "self_observation", None)
        state = observation.get("state") if isinstance(observation, dict) else None
        if state is not None and getattr(session, "world_body", None) is None:
            valence = float(getattr(state, "valence", 0.0))
            mood = "good" if valence > 0.25 else ("bad" if valence < -0.25 else "calm")
            extra = [w for w, on in (("tired", getattr(state, "sleep_pressure", 0) > 0.7),
                                     ("curious", getattr(state, "learning_progress", 0) > 0.01))
                     if on]
            self._feel(", ".join([mood] + extra), self.now())

    def _narrower(self, row: int, dim: int) -> Optional[np.ndarray]:
        """A moment's summary kept at a narrower width (before the brain grew wider: one folder a
        width, ``EpisodeVectors``), zero-padded to ``dim``; None when there is none."""
        folder = self.root / "episodes"
        widths = sorted((int(p.name[1:]) for p in folder.glob("d*") if p.name[1:].isdigit()
                         and int(p.name[1:]) < dim), reverse=True) if folder.is_dir() else []
        for width in widths:
            vector = EpisodeVectors(folder, width).get(row)
            if vector is not None:
                return np.pad(vector, (0, dim - width))
        return None

    def _episode_store(self, dim: int) -> Optional[EpisodeVectors]:
        if self._episodes is None or self._episodes.dim != dim:
            self._episodes = EpisodeVectors(self.root / "episodes", dim)
        return self._episodes

    # ------------------------------------------------------------- recall
    def parse(self, text: str, asker: str = "") -> Query:
        """A question about the past, read into a ``Query``: the time it names, the people it
        mentions and whose words it asks about (theirs, the asker's, or its own), the place, the
        thing asked after ("where is the ..."), whether it asks what happened since the asker was
        last here, the statement form it asks about ("where is home"), and the words left to
        search for."""
        now = self.now()
        lowered = text.lower()
        t0, t1 = parse_time(text, now)
        query = Query(text=text, terms=[], t0=t0, t1=t1)
        mentioned = []
        for person in self.people:
            for name in [person.name] + list(person.aliases):
                if name and re.search(rf"\b{re.escape(name.lower())}\b", lowered):
                    mentioned.append(person.pid)
                    if re.search(rf"\b{re.escape(name.lower())}(?:'s)? {SPEECH}\b", lowered) or \
                            re.search(rf"\b(?:did|does|has) {re.escape(name.lower())} {SPEECH}\b", lowered):
                        query.who = person.pid
                    break
        query.mentioned = tuple(dict.fromkeys(mentioned))
        if query.who is None:
            if re.search(rf"\b(?:did|have|had) i {SPEECH}\b|\bi {SPEECH}\b|\bwhat i {SPEECH}\b",
                         lowered) and asker:
                query.who = asker
            elif re.search(rf"\b(?:did|have|had) you {SPEECH}\b|\byou {SPEECH}\b", lowered):
                query.who = "me"
        if query.who is not None:                 # what someone *said*: their words only
            query.kinds = ("said",) if query.who == "me" else ("heard",)
        elif re.search(rf"^\s*who (?:{SPEECH})\b", lowered):
            query.kinds = ("heard",)
        # "in the kitchen?" is a place; "in the garden shed" is a thing in a place's name.
        ends = r"(?:\s*[?.!,]|\s*$|\s+(?:on|at|this|that|yesterday|today|last|when|before|after|earlier)\b)"
        place = next((p for p in PLACES if re.search(rf"\bin the {p}{ends}", lowered)), "")
        query.place = place
        where = WHERE.search(text)
        if where:
            said = [w for w in where.group(1).lower().split() if w not in QUESTION_WORDS
                    and w not in ("yesterday", "today", "now", "last", "this", "on", "in", "at")]
            known = [w for w in said for form in (w, w.rstrip("s"))
                     if len(self.log.postings(f"thing:{form}"))]
            # A plural loses its "s" ("keys" -> "key"); a word whose "s" is its own keeps it.
            query.thing = (known[0] if known else (said[-1] if said else "")).rstrip("s") \
                if not (known and known[0] in ("glass", "news", "bus")) else known[0]
        query.since_visit = bool(GONE.search(text))
        query.form = question_form(text)
        if query.form:
            # "where is home", "where are we": a question of a form, not a thing to find;
            # about the asker when they ask in the first person, else about itself
            query.thing = ""
            mine = re.search(r"\b(?:i|my|me|am i)\b", lowered)
            query.about = asker if (asker and mine) else "me"
        skip = set(QUESTION_WORDS) | set(WEEKDAYS) | set(PARTS_OF_DAY) | {
            "yesterday", "today", "tonight", "ago", "week", "month", "year", "minutes", "hours",
            "days", "weeks", "months", "years", "minute", "hour", "day", "leave", "left", "put"}
        names = {w for pid in query.mentioned for w in words(self.people.people[pid].name)}
        if query.who and query.who != "me":
            names |= set(words(self.people.people[query.who].name))
        query.terms = [w for w in content_words(text) if w not in skip and w not in names
                       and not (place and w in place.split())]
        return query

    def recall(self, text: str, k: int = 5, asker: str = "", exclude: Sequence[int] = (),
               query: Optional[Query] = None, within: Optional[np.ndarray] = None,
               mode: str = "hybrid") -> List[Dict[str, object]]:
        """Rows that answer ``text``, best first, verbatim, each with who/when/where.

        ``within``: only these row ids (the battery's context-window control);
        ``mode="meaning"``: meaning alone, no words, names or times (its ablation)."""
        query = query or self.parse(text, asker)
        if mode == "meaning":
            query = Query(text=text, terms=content_words(text))
        log = self.log
        if not len(log):
            return []
        now = self.now()
        lo, hi = log.time_range(query.t0, query.t1)
        if hi <= lo:
            return []
        if query.thing and not query.terms[1:] and within is None:
            found = self.where_is(query.thing)
            if found:
                return found[:k]
        candidates = None if within is None else np.asarray(within, dtype=np.int64)
        filters = []
        if query.who:
            filters.append(f"who:{query.who.lower()}")
        if query.place:
            filters.append(f"place:{query.place}")
        if len(query.kinds) == 1:
            filters.append(f"k:{query.kinds[0]}")
        for term in filters:
            ids = log.postings(term)
            ids = ids[(ids >= lo) & (ids < hi)]
            narrowed = ids if candidates is None else np.intersect1d(candidates, ids)
            if not len(narrowed) and term.startswith("place:"):
                continue                          # a place that has nothing: not a filter
            candidates = narrowed
        if candidates is not None and not len(candidates):
            return []
        excluded = set(int(e) for e in exclude if e is not None)
        first_person = bool(asker) and mode != "meaning" and bool(
            re.search(r"\b(?:my|mine|me|i)\b", text.lower()))

        scores: Dict[int, float] = {}
        formed: set = set()                        # rows of the question's form
        if query.form and mode != "meaning":
            # The statements of the form it asks for ("You live here ...", "We live in
            # ..."), however common their words: the newest FORM_ROWS of them, those
            # about whom it asks first ("I live down the road" is Ingrid's home, not its).
            ids = log.postings(f"form:{query.form}")
            ids = ids[(ids >= lo) & (ids < hi)]
            if candidates is not None:
                ids = np.intersect1d(ids, candidates)
            formed = set(ids[-FORM_ROWS:].tolist())
            for row in formed:
                scores[row] = FORM_MATCH + 0.3 * _about(log.row(row), query.about)
        if query.terms:
            vector = log.embedder(" ".join(query.terms))
            for row, score in log.nearest(vector, 40, lo, hi, candidates=candidates):
                scores[row] = scores.get(row, 0.0) + 0.6 * max(score, 0.0)
            keyword = [] if mode == "meaning" else log.keyword(
                query.terms + [f"thing:{query.thing}"] if query.thing else query.terms,
                40, lo, hi, candidates=candidates)
            if keyword:
                top = max(s for _, s in keyword)
                for row, score in keyword:
                    scores[row] = scores.get(row, 0.0) + 0.4 * score / max(top, 1e-9) + 0.25
        elif not query.form:
            pool = candidates if candidates is not None else np.arange(max(lo, hi - 400), hi)
            for row in np.asarray(pool)[-400:].tolist():
                scores[row] = 0.5
        ranked = []
        for row, score in scores.items():
            if row in excluded or (query.terms and score < RELEVANT):
                continue
            ranked.append((row, score))
        ranked.sort(key=lambda item: (-item[1], -item[0]))
        hits = []
        for row_id, score in ranked[: max(4 * k, 20)]:
            row = log.row(row_id)
            kind = row.get("k", "")
            if kind == "said" and query.who != "me":
                score *= 0.3                         # its own words, unless asked for them
            if kind == "heard" and str(row.get("text", "")).rstrip().endswith("?") and query.terms:
                score *= 0.5                         # a question is rarely the answer
            if kind in ("place", "feel") and query.terms:
                score *= 0.3
            if query.mentioned and row.get("who") in query.mentioned:
                score += 0.1
            if first_person and row.get("who") == asker:
                score += 0.15                        # "my ..." from them is about them
            score += 0.02 * float(np.exp(-(now - float(row["t"])) / (30 * 86400.0)))
            row["score"] = round(float(score), 4)
            row["when"] = when_text(float(row["t"]))
            hits.append(row)
        hits.sort(key=lambda r: (-r["score"], -r["id"]))
        return hits[:k]

    def where_is(self, thing: str) -> List[Dict[str, object]]:
        """Where it last saw ``thing`` (its own observation), then what was said of it."""
        thing = thing.lower()
        rows = []
        for term in (f"thing:{thing}", f"thing:{thing}s"):
            ids = self.log.postings(term)
            if len(ids):
                row = self.log.row(int(ids[-1]))
                row["score"] = 1.0
                row["when"] = when_text(float(row["t"]))
                rows.append(row)
        spoken = self.log.postings(thing)
        for row_id in spoken[-3:][::-1].tolist():
            row = self.log.row(row_id)
            if row.get("k") in ("heard", "told"):
                row["score"] = 0.6
                row["when"] = when_text(float(row["t"]))
                rows.append(row)
        return rows

    def _recall_for(self, text: str, pid: str, exclude: Sequence[int] = ()) -> None:
        try:
            self.query = self.parse(text, pid)
            self.recalled = self.recall(text, k=3, asker=pid, exclude=exclude, query=self.query)
            self._moments_since_recall = 0
        except Exception as error:  # noqa: BLE001 — a failed recall must not cost the turn
            self.query, self.recalled = None, []
            print(f"[memory] recall failed: {type(error).__name__}: {error}")

    # ------------------------------------------------------------- telling
    def describe_row(self, row: Dict[str, object]) -> str:
        """One row as a line of recollection: when, where, and who said what (a model's answer
        marked as one)."""
        when = when_text(float(row["t"]))
        where = f", {row['place']}" if row.get("place") else ""
        kind = row.get("k")
        text = str(row.get("text", ""))
        if kind == "heard":
            unclear = " (it was not sure it heard right)" if row.get("unclear") else ""
            return f"[{when}{where}] {row.get('name', 'someone')} said: \"{text}\"{unclear}"
        if kind == "said":
            return f"[{when}{where}] it said: \"{text}\""
        if kind == "told":
            return f"[{when}] {row.get('source', 'a model')} told it, when it asked: \"{text}\""
        return f"[{when}{where}] {text}"

    def last_conversation(self, pid: str) -> List[Dict[str, object]]:
        """Their words from the meeting before this one (or the latest), verbatim."""
        person = self.people.people.get(pid)
        if person is None:
            return []
        start, end = person.previous_meeting
        if not end:
            return []
        lo, hi = self.log.time_range(start - 1.0, end + 1.0)
        ids = self.log.postings(f"who:{pid.lower()}")
        ids = ids[(ids >= lo) & (ids < hi)]
        rows = [r for r in self.log.rows(ids[-6:].tolist()) if r.get("k") == "heard"]
        return rows[-2:]

    def context_lines(self) -> List[str]:
        """What the Mind may tell its voice about who this is and what it remembers."""
        lines: List[str] = []
        now = self.now()
        recognition = self.speaker
        if recognition is not None and recognition.person is not None:
            person = recognition.person
            if recognition.new:
                claims = (f" (they say they are {' or '.join(person.claims)}: not confirmed, and "
                          f"not the one it knows by that name)") if person.claims else ""
                lines.append(f"Who it is talking to: someone it has just met for the first time"
                             f"{' (' + person.name + ')' if person.name else ''}{claims}.")
            else:
                line = f"Who it is talking to (its memory of people): this is {self.people.describe(person, now)}"
                earlier = self.last_conversation(person.pid)
                if earlier:
                    line += "; last time they said: " + " / ".join(
                        f"\"{r['text'][:160]}\"" for r in earlier)
                facts = [f["text"] for f in person.facts[-2:]]
                if facts:
                    line += "; they told it: " + " / ".join(f"\"{f[:120]}\"" for f in facts)
                lines.append(line + ".")
        if self.query is not None and self.query.since_visit and recognition and recognition.person:
            from .diary import since_last_visit

            visit = since_last_visit(self, recognition.person.pid, self.diary_prefix)
            lines.append("What happened since their last visit (from its lifelog): " + visit["summary"])
        if self.recalled:
            lines.append("What it remembers that bears on this (exact words from its memory, "
                         "with who, when and where):")
            lines.extend("  " + self.describe_row(row) for row in self.recalled[:3])
        return lines

    # ------------------------------------------------------------- upkeep
    def stats(self) -> Dict[str, object]:
        """Sizes of the lifelog and the people store, where it is and who is with it."""
        return {"lifelog": self.log.stats(), "people": self.people.summary(),
                "episode_vectors": self._episodes.count if self._episodes is not None else None,
                "place": self.place, "present": [self.people.people[p].label
                                                 for p in self.present if p in self.people.people]}

    def save(self) -> None:
        """Write the people store and flush the lifelog to the disk."""
        self.people.save(self.root / "people")
        self.log.flush(sync=True)

    def close(self) -> None:
        """Save (when writable), close the lifelog and let the root be opened again."""
        if self.log.writable:
            self.save()
        self.log.close()
        _OPEN.pop(str(self.root.resolve()), None)


#: One LifeMemory per directory per process: a second session on the same state shares
#: it, rather than finding its own lifelog locked.
_OPEN: Dict[str, LifeMemory] = {}


def beside(state_path: Union[str, Path], **options) -> LifeMemory:
    """The life memory that belongs with a mind state: ``<state dir>/memory``."""
    root = (Path(state_path).parent / "memory").resolve()
    memory = _OPEN.get(str(root))
    if memory is None or memory.log._reader is None:
        memory = LifeMemory(root, **options)
        _OPEN[str(root)] = memory
    return memory


# ------------------------------------------------------------------ hooks
def _of(session) -> Optional[LifeMemory]:
    life = getattr(session, "life", None)
    if life is None:
        return None
    # A battery that silenced episodic writes is a test, not life: not kept either.
    write = getattr(getattr(session, "episodic", None), "write", None)
    if write is not None and getattr(write, "__name__", "") == "<lambda>":
        return None
    return life


def on_heard(session, speaker: str, text: str) -> None:
    """Hook: a turn heard (``Mind.turn``, ``InteractionSession.respond``)."""
    life = _of(session)
    if life is None:
        return
    life.voices.attach(getattr(session, "model", None))     # voiceprint: its feature source
    waveform = None
    audio = getattr(session, "audio", None)
    if audio and getattr(session, "hears", False):
        waveform = np.concatenate(list(audio))
    life.heard(speaker, text, waveform=waveform,
               rate=int(getattr(session.cfg, "sample_rate", 16_000)))


def on_said(session, text: str) -> None:
    """Hook: its own words."""
    life = _of(session)
    if life is not None:
        life.said(text)


def on_told(session, question: str, answer: str, source: str) -> None:
    """Hook: what an instrument told it."""
    life = _of(session)
    if life is not None:
        life.told(question, answer, source)
