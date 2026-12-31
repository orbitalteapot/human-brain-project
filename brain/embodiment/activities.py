"""The brain's side of activities (contract API 2): a film, a book, music in its senses,
what it watched and read as memory it can answer from, and choosing what to do.

A world gives a body ``Observation.media`` while it does something (``world/api.py``):
the screen it watches (the film's frame at its eye size, the subtitle, where the film
is), the page of a book it reads, the music it hears. Its dialogue arrives as
``Heard(speaker="film")`` like any voice. This module is where that meets the brain:

**Senses** (``attend``, called by ``life.Being.perceive``). The film frame goes to vision
in place of the rendered view while a screen is in front of it — its eyes are on the
screen — through whatever reads ``Being.views`` (the grown visual cortex, or borrowed
vision). Each activity is also a scene token (kind ``film``/``book``/``music``, its title
as the name, read through the brain's own lexicon), so the workspace knows what it is
doing. Dialogue is already in the text stream (``film: ...``, from ``Heard``); a
subtitle it reads but did not hear is added as ``subtitle: ...``; a book's page arrives
a few words a tick (``page: ...``), as reading does — and so does a page on its computer's
screen (``Media(source="computer")``, ``docs/computer.md``): it reads it like a book.

**Memory** (``FilmDiary``, ``ReadingDiary``). What it watched is cut into scenes exactly
as ``brain/film`` cuts a film — visual discontinuity between the frames it saw and
silences between lines (``brain.perception.scenes.segment``) — and, when the brain's own
surprise is passed in, also where that spikes (an event boundary, ``memory/segmenter``).
Each scene keeps the dialogue said in it and who watched with it, and becomes a
``FilmMemory`` scene, so ``brain.film.ask.FilmQuestioner`` answers questions about it
("what happened after the lantern?", "who said the river has it?") with the film-QA
path's routing and citations. Every closed scene is also an episode handed to whatever
subscribed (``subscribe``) as it is made, and not kept here: nothing reads it back, and a
life that runs for months would hold every one (the lifelog keeps what it watched and read
from the observations themselves, ``brain/memory/recollection.py``). Pages read are kept the
same way, a page a scene (a screenful of a page it looked up on its computer too).

**A shared screen** (``world/screen_share.py``: the owner's own screen or tab, shared to the
television live; how YouTube is watched together, ``docs/films.md``) is watched as a film is
(``Media(source="screen", item="shared:<who>")``), with two differences. Its pictures are
never kept, even for the length of a viewing: to cut what it watched into scenes the diary keeps
only how much each picture changed from the one before (``FilmDiary._change``), and the frames
its eyes took in while one was in front of it are not put in the day-frames archive
(``shows_shared_screen``, ``life.Recorder``, ``docs/data.md``). And it is not changed for a
film: the chooser never puts a film on over someone's shared screen.

**A call through the house's tablet** (``world/video_call.py``, ``docs/calls.md``): while the
tablet is in view and near, the caller is ``Media(source="call", item="call:<who>")``, a thing of
kind "tablet" lit with their name, and their picture is what its eyes see when it faces them
(as a film's is). Nothing in it says what the tablet is for. Its frames during a call are never
archived (``private_view``), and its diaries keep nothing of it.

**Choosing** (``ActivityChooser``, called by ``life.Being.send``). Choosing to watch, read
or listen is the motor cortex's (verbs and targets like any other); *what* to watch is
filled in here when the choice is left open — ``watch tv`` on an idle television,
``listen`` to a radio that is off, ``read`` with no book named — from the library's menu
the screen shows and the books it sees, led by learning progress
(``brain/curiosity.py``): something never tried first, then what it is learning most
from; what it is bored with (progress gone, the error low) it moves on from. Every
choice is logged (``choices``).

**Reward** (``reward``, added to the body's in ``life.live_tick``): learning progress on
what it takes in from an activity, and a little for doing it with someone
(``shared_with``). The error whose fall is the progress is the novelty of each new
frame against what it expected (a running average) and the share of new words in what
is said or written; a brain that passes its own surprise uses that instead.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from world.api import TICK_SECONDS, Action, Media, Observation
from world.screen_share import is_shared
from world.video_call import is_call

#: Reward for learning progress on an activity, and per tick of doing it with someone.
CURIOSITY = 2.0
SOCIAL = 0.02
#: Words of a page read per tick (five ticks a second: a fast reader).
WORDS_PER_TICK = 4
#: What each source of media is to it (a scene token's kind, a learning stream's), and
#: the sources it reads a page of, a few words a tick: a book's, and its computer's screen.
KINDS = {"screen": "film", "book": "book", "music": "music", "computer": "computer", "call": "tablet"}
READ = ("book", "computer")
#: Ticks without the film in front of it before a viewing is closed into scenes.
CLOSE_TICKS = 25
#: Side of the thumbnails kept of what it watched (for cutting scenes, not for seeing).
THUMB = 16
#: The choices of what to watch, listen to or read kept (``ActivityChooser.choices``), the
#: newest: a choice can be made every tick (the motor cortex picks "read" by a shelf), and
#: every one its life made was kept in memory for as long as the process lived.
CHOICES_KEPT = 200
#: The words the chooser keeps a count of (``ActivityChooser.vocabulary``: how much of what it
#: hears and reads is new): every distinct word of every film, book and page was kept, and
#: saved, for as long as it lived. Past this many, the least met are let go (never one of
#: the moment's) down to three quarters of it; a word let go and met again is new again, as
#: rare words are.
VOCABULARY_KEPT = 20_000
_MENU_LINE = re.compile(r"^(.*) \[([^\]]+)\]$")

_SUBSCRIBERS: List[Callable[[Dict[str, object]], None]] = []


def subscribe(callback: Callable[[Dict[str, object]], None]) -> None:
    """Hand every episode an activity closes (a film scene, a page read) to ``callback``:
    ``{"kind", "item", "title", "start", "end", "text", "dialogue", "with", "day", "clock"}``."""
    if callback not in _SUBSCRIBERS:
        _SUBSCRIBERS.append(callback)


def unsubscribe(callback) -> None:
    """Stop handing episodes to ``callback`` (nothing if it was not subscribed)."""
    if callback in _SUBSCRIBERS:
        _SUBSCRIBERS.remove(callback)


def menu_items(text: str) -> List[Tuple[str, str]]:
    """``(id, title)`` per line of a menu an idle screen or radio shows."""
    out = []
    for line in str(text).splitlines():
        match = _MENU_LINE.match(line.strip())
        if match:
            out.append((match.group(2), match.group(1)))
    return out


def media_frame(media: Media, size: int) -> Optional[torch.Tensor]:
    """A screen's film frame as ``[3, size, size]`` in [0, 1] (None without one)."""
    if media.frame is None or not media.frame_size:
        return None
    side = int(media.frame_size)
    pixels = torch.frombuffer(bytearray(media.frame), dtype=torch.uint8)[: side * side * 3]
    if pixels.numel() < side * side * 3:
        return None
    image = pixels.reshape(side, side, 3).permute(2, 0, 1).float().div(255.0)
    if side != size:
        image = F.interpolate(image.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False)[0]
    return image


def shows_shared_screen(obs: Optional[Observation]) -> bool:
    """Whether a screen shared to the television (``world/screen_share.py``) is before its eyes
    now: watched (in its media), or a television in view that is showing one. The frames of such a
    tick are never archived (``life.Recorder``, ``day_frames``)."""
    if obs is None:
        return False
    if any(m.source == "screen" and is_shared(m.item) for m in obs.media):
        return True
    return any(isinstance(s.state, dict) and s.state.get("shared") for s in obs.seen)


def private_view(obs: Optional[Observation]) -> bool:
    """Whether the frames of this tick are never to be archived: a shared screen before its eyes
    (``shows_shared_screen``), a call through the tablet in view (``Media(source="call")``, or a
    tablet in view that has one on), or a call it is on at all (``Observation.call``: during a
    call every frame is archived black)."""
    if obs is None:
        return False
    if shows_shared_screen(obs) or (getattr(obs, "call", None) or {}).get("state") == "on":
        return True
    if any(m.source == "call" for m in obs.media):
        return True
    return any(isinstance(s.state, dict) and s.state.get("call") for s in obs.seen)


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z']+", str(text).lower())


def _clock(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


# ------------------------------------------------------------------- memory --
@dataclass
class Viewing:
    """One stretch of watching one film: what it saw and heard, by film time."""

    item: str
    title: str
    duration: float = 0.0
    thumbs: List[torch.Tensor] = field(default_factory=list)
    times: List[float] = field(default_factory=list)
    surprise: List[float] = field(default_factory=list)
    lines: List[Tuple[float, float, str]] = field(default_factory=list)
    company: Dict[str, int] = field(default_factory=dict)
    clock: Tuple[int, float] = (0, 0.0)          # world day and hour it began
    # A shared screen's pictures are not kept as thumbnails: only how much each changed from the
    # one before (``FilmDiary._change``); the one glance it compares with is let go at the next.
    glance: Optional[torch.Tensor] = None
    angle: float = 0.0


class FilmDiary:
    """What it watched, cut into scenes, as ``FilmMemory`` per film it can be asked about."""

    def __init__(self, min_seconds: float = 2.0, max_seconds: float = 90.0, percentile: float = 0.85,
                 describe: Optional[Callable[["Viewing", object], str]] = None):
        from brain.film.memory import FilmMemory  # noqa: F401  (fail early if the film stack is absent)

        self.min_seconds, self.max_seconds, self.percentile = min_seconds, max_seconds, percentile
        self.describe = describe
        self.films: Dict[str, object] = {}        # item -> FilmMemory
        self.titles: Dict[str, str] = {}
        self.order: List[str] = []                # most recently watched last
        self.current: Optional[Viewing] = None
        self._away = 0

    # ---------------------------------------------------------------- living --
    def observe(self, obs: Observation, surprise: Optional[float] = None) -> None:
        """Take in one observation: a frame and the film's time while a film is in front
        of it; the film's words it heard; and close the viewing once it has gone."""
        screen = next((m for m in obs.media if m.source == "screen" and m.item), None)
        viewing = self.current
        if screen is not None and (viewing is None or viewing.item != screen.item):
            self.finish()
            viewing = self.current = Viewing(screen.item, screen.title, screen.duration,
                                             clock=(obs.day, obs.clock))
        if viewing is None:
            return
        if screen is None:
            self._away += 1
            if self._away >= CLOSE_TICKS:
                self.finish()
            return
        self._away = 0
        viewing.duration = max(viewing.duration, screen.duration)
        for name in screen.shared_with:
            viewing.company[name] = viewing.company.get(name, 0) + 1
        heard = [h.text for h in obs.heard if h.speaker == "film" and h.text]
        for text in heard:
            self._line(viewing, screen.position, text)
        if screen.text and screen.text not in heard:
            self._line(viewing, screen.position, screen.text)
        if not screen.playing:
            return
        thumb = self._change(viewing, screen) if is_shared(screen.item) else self._thumb(screen)
        if thumb is not None and (not viewing.times or screen.position > viewing.times[-1] + 1e-6):
            viewing.thumbs.append(thumb)
            viewing.times.append(float(screen.position))
            viewing.surprise.append(float(surprise) if surprise is not None else float("nan"))

    @staticmethod
    def _line(viewing: Viewing, position: float, text: str) -> None:
        """A line said (heard) or shown (a subtitle) at ``position``: a new line, or the
        same one still on screen, which carries its end on."""
        for index in range(len(viewing.lines) - 1, max(len(viewing.lines) - 6, 0) - 1, -1):
            start, end, said = viewing.lines[index]
            if said == text:
                viewing.lines[index] = (start, max(end, float(position) + TICK_SECONDS), said)
                return
        viewing.lines.append((float(position), float(position) + TICK_SECONDS, text))

    @staticmethod
    def _thumb(screen: Media) -> Optional[torch.Tensor]:
        image = media_frame(screen, THUMB)
        return None if image is None else image.reshape(-1)

    @staticmethod
    def _change(viewing: Viewing, screen: Media) -> Optional[torch.Tensor]:
        """A shared screen's picture as only how much it changed: ``[cos a, sin a]`` with ``a``
        moved on by ``acos(1 - change)``, the change being the cosine distance from the picture
        before, so ``visual_novelty`` of these points is that change. The picture itself is let go."""
        import math

        image = media_frame(screen, THUMB)
        if image is None:
            return None
        flat = image.reshape(-1)
        before, viewing.glance = viewing.glance, flat
        if before is not None:
            change = 1.0 - float(F.cosine_similarity(before, flat, dim=0))
            viewing.angle += math.acos(max(-1.0, min(1.0, 1.0 - change)))
        return torch.tensor([math.cos(viewing.angle), math.sin(viewing.angle)])

    # --------------------------------------------------------------- closing --
    def finish(self) -> Optional[object]:
        """Close the current viewing into scenes of that film's memory."""
        viewing, self.current, self._away = self.current, None, 0
        if viewing is not None:
            viewing.glance = None
        if viewing is None or (not viewing.times and not viewing.lines):
            return None
        from brain.film.memory import FilmMemory, SceneRecord

        memory = self.films.get(viewing.item)
        if memory is None:
            memory = self.films[viewing.item] = FilmMemory(viewing.title, viewing.item, viewing.duration)
        self.titles[viewing.item] = viewing.title
        if viewing.item in self.order:
            self.order.remove(viewing.item)
        self.order.append(viewing.item)
        company = sorted(viewing.company, key=lambda n: -viewing.company[n])
        known = [(s.start, s.end) for s in memory.scenes]
        added = []
        for start, end, said in self._scenes(viewing):
            if any(start < b - 0.5 and end > a + 0.5 for a, b in known):
                continue                                  # seen before: it already remembers it
            record = SceneRecord(index=0, start=start, end=end, dialogue=said)
            record.summary = self._summary(viewing, record, company)
            record.characters = sorted({line.split(":", 1)[0].strip() for line in said.split(". ")
                                        if ":" in line and line.split(":", 1)[0].strip().istitle()})[:8]
            added.append(record)
        scenes = sorted(list(memory.scenes) + added, key=lambda s: s.start)
        rebuilt = FilmMemory(memory.title, memory.path, max(memory.duration, viewing.duration))
        for index, scene in enumerate(scenes):
            scene.index = index
            rebuilt.add(scene)
        self.films[viewing.item] = rebuilt
        for record in added:
            episode = {"kind": "film", "item": viewing.item, "title": viewing.title, "start": record.start,
                       "end": record.end, "text": record.summary, "dialogue": record.dialogue, "with": company,
                       "day": viewing.clock[0], "clock": viewing.clock[1]}
            for callback in list(_SUBSCRIBERS):
                callback(episode)
        return rebuilt

    def _scenes(self, viewing: Viewing) -> List[Tuple[float, float, str]]:
        """``(start, end, dialogue)`` per scene: ``brain/film``'s cut (frames and silences),
        then split again where the brain's own surprise spiked."""
        from brain.perception.scenes import dialogue_between, segment

        lines = sorted(viewing.lines)
        if len(viewing.times) < 2:
            start = min([line[0] for line in lines] + viewing.times)
            end = max([line[1] for line in lines] + viewing.times)
            return [(start, end, dialogue_between(lines, start, end + 1e-6))]
        features = torch.stack(viewing.thumbs)
        scenes = segment(features, viewing.times, percentile=self.percentile, min_seconds=self.min_seconds,
                         max_seconds=self.max_seconds, dialogue=lines, silence_gap=6.0)
        bounds = [(s.start, s.end) for s in scenes]
        surprise = torch.tensor(viewing.surprise)
        if not torch.isnan(surprise).all():
            surprise = torch.nan_to_num(surprise, nan=0.0)
            threshold = float(torch.quantile(surprise, self.percentile)) if surprise.numel() > 4 else float("inf")
            cuts = [viewing.times[i] for i in range(1, len(viewing.times))
                    if float(surprise[i]) > threshold and float(surprise[i]) >= float(surprise[i - 1])]
            split = []
            for start, end in bounds:
                pieces = [start] + [c for c in cuts if start + self.min_seconds <= c <= end - self.min_seconds] + [end]
                split += list(zip(pieces[:-1], pieces[1:]))
            bounds = split
        last = viewing.times[-1] + TICK_SECONDS
        out = []
        for index, (start, end) in enumerate(bounds):
            if index == len(bounds) - 1:
                end = max(end, last)
            out.append((float(start), float(end), dialogue_between(lines, start, end)))
        return out

    def _summary(self, viewing: Viewing, record, company: Sequence[str]) -> str:
        if self.describe is not None:
            return self.describe(viewing, record)
        said = record.dialogue or "nothing is said"
        together = f" (watched with {', '.join(company)})" if company else ""
        return f"{viewing.title}, {_clock(record.start)} to {_clock(record.end)}: {said}{together}"

    # -------------------------------------------------------------- recalling --
    def memory(self, which: Optional[str] = None):
        """The ``FilmMemory`` of a film by id or title words (the latest watched by default).
        A viewing still open is closed first, so what it just saw is in it."""
        if self.current is not None:
            self.finish()
        if not self.films:
            return None
        if which is None:
            return self.films[self.order[-1]]
        if which in self.films:
            return self.films[which]
        words = set(_words(which))
        scored = [(len(words & set(_words(self.titles.get(i, "")))), n, i) for n, i in enumerate(self.order)]
        best = max(scored)
        return self.films[best[2]] if best[0] > 0 else None

    def ask(self, core, question: str, film: Optional[str] = None, **kwargs):
        """Answer a question about a film it watched, through ``brain/film``'s QA path."""
        from brain.film.ask import FilmQuestioner

        memory = self.memory(film) if film is not None else (self.memory(question) or self.memory())
        if memory is None:
            raise LookupError("it has not watched any film yet")
        if memory.embeddings is None and memory.scenes and hasattr(core, "encode_text"):
            memory.set_embeddings(core.encode_text([s.summary or s.dialogue or " " for s in memory.scenes]))
        return FilmQuestioner(core, memory).ask(question, **kwargs)

    def recall(self, query: str, top_k: int = 4) -> List[str]:
        """The scenes that best match ``query`` (by words), as text for a conversation."""
        hits = []
        for item in self.order:
            for scene in self.films[item].search(query_text=query, top_k=top_k, neighbours=0):
                hits.append((len(set(_words(query)) & set(_words(scene.summary + " " + scene.dialogue))),
                             scene.as_context()))
        return [text for _, text in sorted(hits, key=lambda h: -h[0])[:top_k]]

    # ------------------------------------------------------------- persisting --
    def save(self, folder: Union[str, Path]) -> None:
        """Close the viewing under way, then write every film's memory and the index under
        ``folder``."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.finish()
        for item, memory in self.films.items():
            memory.save(folder / f"{item}.film.pt")
        _write_json(folder / "films.json", {"order": self.order, "titles": self.titles})

    def load(self, folder: Union[str, Path]) -> "FilmDiary":
        """Read back what ``save`` wrote under ``folder`` (films whose file is gone are left out).
        Returns itself."""
        from brain.film.memory import FilmMemory

        folder = Path(folder)
        index = folder / "films.json"
        if index.exists():
            data = json.loads(index.read_text())
            self.order, self.titles = list(data["order"]), dict(data["titles"])
            for item in self.order:
                path = folder / f"{item}.film.pt"
                if path.exists():
                    self.films[item] = FilmMemory.load(path)
            self.order = [i for i in self.order if i in self.films]
        return self


class ReadingDiary:
    """Pages read, a page a scene, as ``FilmMemory`` per book (the same QA path). Kept on
    disk beside the films (``save``, ``load``), so what it read is not lost on a restart."""

    def __init__(self):
        self.books: Dict[str, object] = {}
        self.titles: Dict[str, str] = {}
        self.order: List[str] = []
        self._last: Tuple[str, int] = ("", 0)

    def observe(self, obs: Observation) -> None:
        """Keep the page it is reading, once per page: a scene of that book's ``FilmMemory`` (the
        scenes kept in page order), and an episode handed to every subscriber."""
        from brain.film.memory import FilmMemory, SceneRecord

        page = next((m for m in obs.media if m.source in READ and m.item), None)
        if page is None or (page.item, int(page.position)) == self._last or not page.text:
            return
        self._last = (page.item, int(page.position))
        memory = self.books.get(page.item)
        if memory is None:
            memory = self.books[page.item] = FilmMemory(page.title, page.item, page.duration)
            self.titles[page.item] = page.title
        if page.item in self.order:
            self.order.remove(page.item)
        self.order.append(page.item)
        number = float(page.position)
        if any(s.start == number for s in memory.scenes):
            return
        first = " ".join(page.text.split()[:30])
        record = SceneRecord(index=len(memory.scenes), start=number, end=number,
                             summary=f"{page.title}, page {int(number)}: {first}", dialogue=page.text)
        scenes = sorted(list(memory.scenes) + [record], key=lambda s: s.start)
        rebuilt = FilmMemory(memory.title, memory.path, page.duration)
        for index, scene in enumerate(scenes):
            scene.index = index
            rebuilt.add(scene)
        self.books[page.item] = rebuilt
        episode = {"kind": page.source, "item": page.item, "title": page.title, "start": number, "end": number,
                   "text": record.summary, "dialogue": page.text, "with": list(page.shared_with),
                   "day": obs.day, "clock": obs.clock}
        for callback in list(_SUBSCRIBERS):
            callback(episode)

    # ------------------------------------------------------------- persisting --
    def save(self, folder: Union[str, Path]) -> None:
        """Write every book's memory and the index under ``folder``: a file a book, as the
        films are kept, and ``books.json`` (the order, the titles, and which file holds which
        book). A file is named by a hash of the book's id, because a page read on its computer
        is known by its address, which is no file name. The index is replaced whole."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        files: Dict[str, str] = {}
        for item, memory in self.books.items():
            files[item] = _book_file(item)
            memory.save(folder / files[item])
        _write_json(folder / "books.json", {"order": self.order, "titles": self.titles, "files": files})

    def load(self, folder: Union[str, Path]) -> "ReadingDiary":
        """Read back what ``save`` wrote under ``folder``; nothing there (a new life, which has
        read nothing yet) leaves it as it is. Books whose file is gone are left out. Returns
        itself."""
        from brain.film.memory import FilmMemory

        folder = Path(folder)
        index = folder / "books.json"
        if index.exists():
            data = json.loads(index.read_text())
            files = dict(data.get("files") or {})
            self.titles.update(dict(data.get("titles") or {}))
            for item in data.get("order") or []:
                path = folder / str(files.get(item) or _book_file(item))
                if path.exists():
                    self.books[item] = FilmMemory.load(path)
            self.order = [i for i in data.get("order") or [] if i in self.books]
        return self


def _book_file(item: str) -> str:
    """The file a book's memory is kept in: a hash of its id, safe on any file system."""
    return hashlib.sha256(str(item).encode("utf-8")).hexdigest()[:24] + ".book.pt"


def _write_json(path: Path, data: object) -> None:
    """``data`` as JSON at ``path``, through a temporary file renamed over it: a crash leaves
    the last whole file, never half of one."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


# ----------------------------------------------------------------- choosing --
class ActivityChooser:
    """What to watch, read or listen to, when the motor cortex left it open; and the
    learning progress (and company) that rewards doing it."""

    def __init__(self, seed: int = 0, bored_after: int = 40, floor: float = 2e-3):
        from brain.curiosity import Curiosity

        self.curiosity = Curiosity()
        self.rng = random.Random(seed)
        self.floor = floor
        self.bored_after = bored_after
        self.flat: Dict[str, int] = {}               # ticks of no progress on a stream
        self.menus: Dict[str, List[Tuple[str, str]]] = {"film": [], "music": []}
        self.choices: List[Tuple[int, str, str, str, str]] = []
        self.vocabulary: Dict[str, int] = {}
        self._expect: Dict[str, torch.Tensor] = {}

    def stream(self, kind: str, item: str) -> str:
        """The learning stream's name for one item of one kind (``kind:item``)."""
        return f"{kind}:{item}"

    def bored(self, kind: str, item: str) -> bool:
        """Whether it is bored with an item: ``bored_after`` ticks without progress on it, or
        nothing left to learn there (``Curiosity.bored_with``)."""
        name = self.stream(kind, item)
        return self.flat.get(name, 0) >= self.bored_after or self.curiosity.bored_with(name, self.floor)

    # --------------------------------------------------------------- learning --
    def error(self, media: Media, heard: Sequence[str]) -> float:
        """How unexpected this moment of the activity was: frame novelty against a running
        expectation, and the share of words in it never met before."""
        parts = []
        frame = media_frame(media, THUMB) if media.source == "screen" else None
        if frame is not None:
            flat = frame.reshape(-1)
            expected = self._expect.get(media.item)
            if expected is None:
                parts.append(0.0)
            else:
                # Over the picture only: a letterboxed film's bars (black in this frame and in what
                # it expected) are not part of it, and would dilute its novelty by their share.
                picture = (flat > 0) | (expected > 0)
                parts.append(float((flat - expected).abs()[picture].mean()) * 4.0 if picture.any() else 0.0)
            self._expect[media.item] = flat if expected is None else 0.7 * expected + 0.3 * flat
        words = _words(" ".join(list(heard) + ([media.text] if media.source in READ else [])))
        if words:
            new = sum(1 for w in words if w not in self.vocabulary)
            for w in words:
                self.vocabulary[w] = self.vocabulary.get(w, 0) + 1
            self._bound(words)
            parts.append(new / len(words))
        return sum(parts) / len(parts) if parts else 0.0

    def _bound(self, keep: Sequence[str] = ()) -> None:
        """At most ``VOCABULARY_KEPT`` words counted: past it, the least met but ``keep`` (the
        moment's words) are let go, down to three quarters of it."""
        if len(self.vocabulary) <= VOCABULARY_KEPT:
            return
        kept = set(keep)
        spare = sorted((w for w in self.vocabulary if w not in kept), key=lambda w: self.vocabulary[w])
        for word in spare[:len(self.vocabulary) - VOCABULARY_KEPT * 3 // 4]:
            del self.vocabulary[word]

    def reward(self, obs: Observation, surprise: Optional[float] = None) -> float:
        """This observation's reward from activities: learning progress on each item it is
        taking in, and company while doing it."""
        total = 0.0
        heard = [h.text for h in obs.heard if h.speaker == "film"]
        now = {m.item for m in obs.media}
        for item in [i for i in self._expect if (is_shared(i) or is_call(i)) and i not in now]:
            del self._expect[item]                # what it expected of a shared screen or a call goes with it
        for media in obs.media:
            if not media.item:
                kind = "film" if media.source == "screen" else media.source
                if kind in self.menus and media.text:
                    self.menus[kind] = menu_items(media.text)
                continue
            kind = KINDS.get(media.source, media.source)
            name = self.stream(kind, media.item)
            if media.source == "screen" and not media.playing:
                continue
            error = float(surprise) if surprise is not None else self.error(media, heard if kind == "film" else [])
            progress = self.curiosity.observe(name, error)
            self.flat[name] = 0 if progress > self.floor else self.flat.get(name, 0) + 1
            total += CURIOSITY * progress
            if media.shared_with:
                total += SOCIAL
        return total

    # --------------------------------------------------------------- choosing --
    def pick(self, kind: str, options: Sequence[Tuple[str, str]], exclude: Sequence[str] = ()) -> Optional[Tuple[str, str]]:
        """The option affording most learning: never tried first, then progress; not one it
        is bored with (unless all are)."""
        options = [o for o in options if o[0] not in exclude]
        if not options:
            return None
        fresh = [o for o in options if not self.bored(kind, o[0])] or list(options)
        names = [self.stream(kind, o[0]) for o in fresh]
        unseen = [o for o, n in zip(fresh, names) if n not in self.curiosity.streams]
        if unseen:
            return self.rng.choice(unseen)
        best = self.curiosity.best(names)
        return fresh[names.index(best)] if best in names else self.rng.choice(fresh)

    def fill(self, action: Action, obs: Optional[Observation]) -> Action:
        """Name what to watch, listen to or read when the action left it open."""
        if obs is None or action.verb not in ("watch", "listen", "read"):
            return action
        for media in obs.media:
            if not media.item and media.text:
                self.menus["film" if media.source == "screen" else media.source] = menu_items(media.text)
        if action.verb == "watch" and action.target in (None, "tv"):
            screen = next((m for m in obs.media if m.source == "screen"), None)
            if screen is not None and is_shared(screen.item):
                return action                    # someone's shared screen: watched with them, never changed
            if screen is not None and (not screen.item or self.bored("film", screen.item)):
                chosen = self.pick("film", self.menus["film"], exclude=[screen.item] if screen.item else [])
                if chosen is not None:
                    why = "bored with " + screen.title if screen.item else "the television was idle"
                    self._log(obs, "watch", chosen, why)
                    return replace(action, target=f"tv:{chosen[0]}")
        elif action.verb == "listen" and action.target in (None, "radio"):
            music = next((m for m in obs.media if m.source == "music"), None)
            if music is not None and not music.item:
                chosen = self.pick("music", self.menus["music"])
                if chosen is not None:
                    self._log(obs, "listen", chosen, "the radio was off")
                    return replace(action, target=f"radio:{chosen[0]}")
        elif action.verb == "read" and action.target is None and not obs.body.holding:
            books = [(s.id, str(s.state.get("title", ""))) for s in obs.seen
                     if s.kind == "book" and s.distance <= 1.6 and not s.reflection]
            chosen = self.pick("book", books)
            if chosen is not None:
                self._log(obs, "read", chosen, "a book within reach")
                return replace(action, target=chosen[0])
        return action

    def _log(self, obs: Observation, verb: str, chosen: Tuple[str, str], why: str) -> None:
        """Keep one choice: the tick, the verb, what was chosen (id and title) and why; the newest
        ``CHOICES_KEPT``."""
        self.choices.append((obs.tick, verb, chosen[0], chosen[1], why))
        del self.choices[:-CHOICES_KEPT]

    def state(self) -> Dict[str, object]:
        """What to save: curiosity, the ticks without progress, the last ``CHOICES_KEPT`` choices,
        the words met."""
        return {"curiosity": self.curiosity.state(), "flat": dict(self.flat), "choices": self.choices[-CHOICES_KEPT:],
                "vocabulary": dict(self.vocabulary)}

    def load_state(self, state: Dict[str, object]) -> None:
        """Take back what ``state`` saved."""
        self.curiosity.load_state(state.get("curiosity", {}))
        self.flat = dict(state.get("flat", {}))
        self.choices = [tuple(c) for c in state.get("choices", [])]
        self.vocabulary = dict(state.get("vocabulary", {}))
        self._bound()


# ---------------------------------------------------------------- one being --
class ActivityMind:
    """One being's activities: its reading eye, its diaries, its chooser."""

    def __init__(self, seed: int = 0, foveate: bool = True, words_per_tick: int = WORDS_PER_TICK):
        self.films = FilmDiary()
        self.books = ReadingDiary()
        self.chooser = ActivityChooser(seed)
        self.foveate = foveate
        self.words_per_tick = words_per_tick
        self._page: Tuple[str, int] = ("", 0)
        self._page_words: List[str] = []
        self._read = 0
        self._subtitle = ""

    def senses(self, obs: Observation) -> Tuple[str, List[Media]]:
        """(text to add to what it hears this tick, the media now)."""
        extra = []
        heard = {h.text for h in obs.heard if h.speaker == "film"}
        screen = next((m for m in obs.media if m.source == "screen" and m.item), None)
        if screen is not None and screen.text and screen.text != self._subtitle and screen.text not in heard:
            extra.append(f"subtitle: {screen.text}")
        self._subtitle = screen.text if screen is not None else ""
        page = next((m for m in obs.media if m.source in READ and m.item), None)
        if page is not None:
            key = (page.item, int(page.position))
            if key != self._page:
                self._page, self._page_words, self._read = key, page.text.split(), 0
            chunk = self._page_words[self._read:self._read + self.words_per_tick]
            self._read += len(chunk)
            if chunk:
                extra.append("page: " + " ".join(chunk))
        else:
            self._page = ("", 0)
        return " ".join(extra), list(obs.media)

    def observe(self, obs: Observation, surprise: Optional[float] = None) -> None:
        """Hand the observation to both diaries (``surprise``: the brain's, for cutting scenes)."""
        self.films.observe(obs, surprise)
        self.books.observe(obs)

    def save(self, folder: Union[str, Path]) -> None:
        """Write the films it watched, the books (and pages) it read and the chooser's state
        under ``folder``."""
        folder = Path(folder)
        self.films.save(folder / "films")
        self.books.save(folder / "books")
        _write_json(folder / "chooser.json", self.chooser.state())

    def load(self, folder: Union[str, Path]) -> "ActivityMind":
        """Read back what ``save`` wrote under ``folder``; a part that is not there (a new life)
        starts empty. Returns itself."""
        folder = Path(folder)
        self.films.load(folder / "films")
        self.books.load(folder / "books")
        if (folder / "chooser.json").exists():
            self.chooser.load_state(json.loads((folder / "chooser.json").read_text()))
        return self


def folder_beside(state_path: Union[str, Path]) -> Path:
    """Where a life keeps its ``ActivityMind`` (``save``, ``load``): ``<state dir>/memory/activities``,
    with the rest of its life memory (``brain.memory.recollection.beside``), so a fork copies
    it with that memory and forgetting a person sweeps it as it sweeps that folder."""
    return Path(state_path).parent / "memory" / "activities"


# ------------------------------------------------------- hooks for life.py --
def mind_of(being) -> ActivityMind:
    """The being's ``ActivityMind``, made and kept on it the first time it is needed."""
    found = getattr(being, "activity", None)
    if found is None:
        found = ActivityMind()
        being.activity = found
    return found


def attend(being, moment, cfg, frame: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """``Being.perceive``: what it takes in from an activity joins this moment — a token
    per activity, the words in the text stream, the film frame as what its eyes see —
    and its diaries take the observation in. Returns the frame for vision (a film's, or the
    picture of someone calling through the tablet in view)."""
    obs = moment.observation
    if not obs.media and getattr(being, "activity", None) is None:
        return frame
    mind = mind_of(being)
    extra, media = mind.senses(obs)
    if extra:
        moment.heard_text = f"{moment.heard_text} {extra}".strip()
    _tokens(moment, media, getattr(cfg, "scene_objects", 16))
    mind.observe(obs)
    if mind.foveate and cfg is not None and "vision" in getattr(cfg, "modalities", ()):
        screen = next((m for m in media if m.source in ("screen", "call") and m.frame is not None), None)
        if screen is not None:
            film = media_frame(screen, int(cfg.image_size))
            if film is not None:
                return film
    return frame


def _tokens(moment, media: Sequence[Media], room: int) -> None:
    """Add a scene token to ``moment`` for each activity under way: kind ``film``, ``book``,
    ``music`` or ``computer``, the title as its name, near, lit while playing, and how far
    through it is as the elevation. With the moment full (``room`` tokens), it takes the place
    of the last thing token, the farthest thing seen."""
    from .senses import FEATURES, GEOMETRY, STATE_FLAGS, Token

    for m in media:
        if not m.item:
            continue
        features = [0.0] * len(FEATURES)
        features[GEOMETRY.index("nearness")] = 1.0
        # Who it is doing this with is not written here. ``own`` means its own voice, or what
        # its own action did, on every other token, and a thing is never its own: company in
        # that slot read to the scene cortex as "my own voice". Company reaches it as the
        # people themselves (their tokens and voices) and as the reward for doing it together.
        features[len(GEOMETRY) + STATE_FLAGS.index("lit")] = 1.0 if m.playing else 0.0
        if m.duration:
            features[GEOMETRY.index("elevation")] = float(m.position) / float(m.duration)
        token = Token("thing", KINDS.get(m.source, m.source), m.title, features)
        if len(moment.tokens) < room:
            moment.tokens.append(token)
        else:
            things = [i for i, t in enumerate(moment.tokens) if t.type == "thing" and t.id is not None]
            if things:
                moment.tokens[things[-1]] = token


def choose(being, action: Action) -> Action:
    """``Being.send``: name what to watch, read or listen to when the action left it open."""
    if action.verb not in ("watch", "listen", "read"):
        return action
    return mind_of(being).chooser.fill(action, being.observation)


def reward(being, after: Observation, surprise: Optional[float] = None) -> float:
    """``life.live_tick``: learning progress on what it is taking in, and company."""
    if not after.media:
        return 0.0
    return mind_of(being).chooser.reward(after, surprise)
