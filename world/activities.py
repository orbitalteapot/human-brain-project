"""Activities in the reference world: the television, books, the radio, games, the stove.

API 2 of the contract (``world/api.py``): the verbs ``watch``, ``read``, ``play``,
``listen`` and ``cook``, and ``Observation.media`` — what a body takes in from an
activity while it is doing it. ``World`` owns one ``Activities`` and calls it at a few
fixed points (its verbs, each tick before sound travels, each observation); everything
here follows the same rules of sight, reach and hearing as the rest of the world.
``docs/world.md`` ("Activities") states the semantics the realistic world matches.

**The television** (``tv``, in the living room, its picture facing north). The owner's
films play on it (``world/library.py``). Anyone awake who has the screen in view (the
same field of view, line of sight and light as ``Seen``), within ``SCREEN_RANGE`` and in
front of it, takes in ``Media(source="screen")``: the title, where it is in the film,
the subtitle on screen now as ``text``, whether it is playing, and the film's frame at
its eye size as bytes beside the observation (``frame``/``frame_size``): the whole picture,
letterboxed in that square (``library.EYES_FIT``), not its middle cut out. It looks away,
it walks off: nothing. The film's dialogue is heard like speech from the screen (walls,
doors and distance attenuate it) as ``Heard(speaker="film")`` when each line begins;
its sound as ``Sound("film")``. ``shared_with`` names those watching with it: others
awake within ``SHARE_RANGE`` of it whose eyes are on the screen too ("someone" for a
name it does not know). With no film on, a television that has films to offer shows the
library: ``Media(source="screen", item="", text=<menu>)``, one ``Title [id]`` per line.

**Choosing.** ``watch`` with target ``tv`` watches what is on, resumes what is paused,
or — the television idle — puts on the next film not yet played on it; ``tv:<film id>``
(or a film's id alone) puts on that film. So a being alone chooses its own films: from
the menu, by id, or by letting the television pick. The radio the same way: ``listen``
``radio`` / ``radio:<track id>``. Every choice is in ``World.log`` (verb, target, "you
put on <title>") and in ``history``. People put films on too, on their routines.

**Books.** The study shelf holds the owner's books (things whose id is the library's),
beside the house's own *Notes on Clouds*. ``read`` a book it holds — or one within
reach, which it then takes — opens it at its bookmark: ``Media(source="book")`` with the
page's text, the page number and the page count, in every observation while it reads.
Pages turn by themselves at a steady pace (``WORDS_PER_MINUTE``), or at once when it
reads the same book again. Putting the book down or falling asleep stops reading; the
bookmark stays.

**The radio** (``radio``, on the kitchen counter; it can be carried). ``listen`` (or a
``touch``) turns it on, playing the owner's music track after track. Anyone awake who
hears it well enough to make out music (``WORDS_LOUDNESS``) takes in
``Media(source="music")``; everyone in earshot hears ``Sound("music")``.

**Games.** *Ball*: ``play`` with a person as target, holding the ball, throws it to them
(``THROW_SPEED``); a visitor facing the thrower with a free hand catches it, a being
catches it if it faces the thrower and ``play``-ed within ``READY_TICKS`` (hands held
out); anyone else lets it drop. ``play`` the ball on the floor kicks it.
*Hide-and-find*: ``play`` ``hide`` (or ``hide:<name>``) holding a thing starts a game
with the nearest other being or visitor as the seeker; when the hider puts the thing
down it is hidden, and the game records where the seeker last saw it, where it searched
first, and when it found it: a false-belief task that happens by itself, scored.
*Lantern Path* (the board on the study desk; original): one token, a path of 15 stones;
in turn each player moves it 1, 2 or 3 stones (``play`` ``board`` once per stone, or
``board:N``); landing on a stream (stone 5 or 10) sends it back two; landing exactly on
the lantern (15) wins; 40 moves without a winner is a draw.

**Its computer** (``computer``, on the study desk; ``docs/computer.md``). Sitting at the desk
(``sit`` ``desk``: its chair), ``open`` (or ``touch``) the computer turns it on for that
body alone; ``close`` turns it off, and standing up, leaving, falling asleep or leaving
the world closes it. While it is open its user takes in ``Media(source="computer")``: the
page on its screen, a screenful (``SCREEN_CHARS``) at a time with ``position`` and
``duration`` like a book's pages, turning at reading pace; ``item`` and ``url`` its
address; nothing on it yet, the screen waiting (``item`` empty). What the screen shows
comes from the being's own look-ups, which reach the internet only through the house's
web gateway (``world/web_gateway.py``), never through the world: its ``Action.page``
(``{"title", "text", "url"}``) is put on the screen of the computer it sits at, if that
one is open. Every page shown is in ``history`` and the snapshot (``computers``).

**A shared screen** (``world/screen_share.py``). The owner, or a visitor with their own join
token, can share their own screen or browser tab to the television, live (how YouTube is
watched together: ``docs/films.md``). While it is on, the television shows it in place of a
film (a film that was playing is paused, and is there again when the share ends): watchers
take in ``Media(source="screen", item="shared:<who>", title="Shared screen: <who>")`` with
``position`` the seconds since it began, ``duration`` 0 (it is live), no subtitle, and its
newest picture as the frame; its sound is heard as a film's (``Sound("film")``, and as sound in
the ears of the beings in earshot, ``World.audio``). The remote and ``watch tv:<film>`` are
refused while it is on ("<who> is sharing a screen"); ``watch tv`` watches it. It ends when
the sharer stops, leaves, or sends no picture for ``screen_share.IDLE_SECONDS``. Nothing of it
is kept: the history and snapshots say who shared and for how long.

**Cooking.** Ingredients (the eggs, the potatoes, any food) put on the stove and
``cook``-ed become, after ``COOK_SECONDS``, one ``meal`` that gives more energy than
they would raw: ``min(1, 0.1 + 1.4 x their sum)``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from .api import TICK_SECONDS, Heard, Media, Sound
from .geometry import wrap as _wrap
from .library import EYES_FIT
from .screen_share import Share, check_audio
from .video_call import TABLET, Calls

SCREEN_RANGE = 7.0          # metres from the screen a film can be watched from
SHARE_RANGE = 3.0           # others watching within this of a watcher are watching with it
FILM_VOLUME = 1.0           # a film's dialogue at the screen: as loud as a voice
FILM_SOUND = 0.3            # its music and effects
MUSIC_SOUND = 0.4           # the radio
MUSIC_AUDIBLE = 1.0         # the radio's music at its speaker, for "can make it out"
MENU_SIZE = 20
WORDS_PER_MINUTE = 220
MIN_PAGE_SECONDS = 8.0
THROW_SPEED = 5.0           # metres per second
THROW_RANGE = 10.0
CATCH_ANGLE = math.radians(50.0)
READY_TICKS = 10
COOK_SECONDS = 30.0
HIDE_TICKS = 3000           # ten minutes to find it
SEARCH_TICKS = 3            # this long within reach of a spot counts as searching it
BOARD_GOAL = 15
BOARD_STREAMS = {5: 3, 10: 8}
BOARD_STEPS = 3
BOARD_MOVES = 40
SHELF_BOOKS = 14
SCREEN_CHARS = 900          # what the computer's screen shows at once (a book's page)
SCREEN_WAITING = "Your computer. Look something up, or open a page."
PAGE_LIMITS = {"title": 300, "url": 2048, "text": 200_000}

NOTES_ON_CLOUDS = """Notes on Clouds

Clouds are made of water that has learned to float. Warm air rises, carries water up as
vapour that nobody can see, and cools as it climbs. When it is cool enough the vapour
gathers on specks of dust into droplets far smaller than a raindrop, so many of them
that together they are white. A cloud is not a thing so much as a place where this is
happening.

The low flat clouds that cover the whole sky on a grey morning are stratus. They are a
lid. Under them the light is even and shadows are faint, and a fine drizzle may fall
that is hardly rain at all.

The heaped clouds with flat bottoms and bright round tops are cumulus. Each one sits on
a column of rising warm air, and its flat base is the height at which that air became
cool enough. On a summer afternoon they grow. If one grows tall enough its top freezes,
spreads out like an anvil, and it becomes a storm.

The thin white streaks very high up are cirrus, made of ice. They move fast in winds
you cannot feel on the ground. Seeing cirrus thicken across the sky from the west is an
old sign that rain will come within a day.

To watch clouds well, lie on your back, choose one edge, and keep your eyes on it.
Within a minute it will have changed shape. Nothing in the sky stays as it is, and that
is most of what there is to learn about clouds."""

BUILTIN_BOOKS = {"book": NOTES_ON_CLOUDS}


def _noise(kind: str, x: float, y: float, loudness: float, source: str = ""):
    from .world import Noise
    return Noise(kind, x, y, loudness, source)


@dataclass
class Player:
    """A television or a radio: what it plays and where it is in it."""

    id: str
    kind: str                       # screen | radio
    item: str = ""
    title: str = ""
    position: float = 0.0
    duration: float = 0.0
    playing: bool = False
    volume: float = 1.0
    started_by: str = ""            # agent id
    played: List[str] = field(default_factory=list)

    def state(self, line: str = "") -> Dict[str, object]:
        """The player as the snapshots and the owner's view carry it, with ``line``, the
        subtitle on screen now."""
        return {"id": self.id, "kind": self.kind, "item": self.item, "title": self.title,
                "position": round(self.position, 3), "duration": round(self.duration, 3),
                "playing": self.playing, "volume": self.volume, "line": line, "started_by": self.started_by}


@dataclass
class Reading:
    """A book someone is reading: which, the page it is open at, and the seconds spent on that
    page."""

    book: str
    page: int
    seconds: float = 0.0


@dataclass
class Flight:
    """A ball in the air: who threw it to whom, from where to where, and the ticks the flight
    takes and has left."""

    thing: str
    thrower: str
    receiver: str
    start: Tuple[float, float, float]
    end: Tuple[float, float]
    ticks: int
    left: int


@dataclass
class Cooking:
    """Something cooking on a stove: who cooks it, the things put on, and the tick it is
    ready."""

    stove: str
    cook: str
    ingredients: List[str]
    ready: int


@dataclass
class HideAndFind:
    """A game of hide-and-find: who hides what from whom, and how it went (see ``score``)."""

    hider: str
    seeker: str
    thing: str
    started: int
    phase: str = "hiding"                 # hiding | seeking | found | over
    hidden: str = ""                      # where it was hidden (a spot id)
    hidden_words: str = ""
    hidden_tick: int = 0
    last_seen: str = ""                   # where the seeker last saw it while it was being hidden
    last_seen_words: str = ""
    saw_it_hidden: bool = False
    searched: List[str] = field(default_factory=list)
    first_search: str = ""
    found_tick: int = 0
    near: Dict[str, int] = field(default_factory=dict)

    def score(self) -> Dict[str, object]:
        """The game as scored: where it was hidden and where the seeker last saw it, whether
        it saw it hidden, where it searched first and everywhere it searched, whether and how
        fast it found it, and whether its first search was the false belief's (where it last
        saw the thing, which is not where it was hidden)."""
        seconds = round((self.found_tick - self.hidden_tick) * TICK_SECONDS, 1) if self.found_tick else None
        return {"hider": self.hider, "seeker": self.seeker, "thing": self.thing, "phase": self.phase,
                "hidden": self.hidden, "hidden_words": self.hidden_words, "last_seen": self.last_seen,
                "last_seen_words": self.last_seen_words, "saw_it_hidden": self.saw_it_hidden,
                "first_search": self.first_search, "searched": list(self.searched),
                "found": self.phase == "found", "seconds": seconds,
                "false_belief_search": bool(self.first_search and self.last_seen and self.first_search == self.last_seen
                                            and self.last_seen != self.hidden)}


@dataclass
class Computer:
    """The being's computer: whether it is open, for whom, and the page on its screen."""

    id: str
    on: bool = False
    user: str = ""                        # agent id of the one sitting at it
    title: str = ""
    url: str = ""
    screens: List[str] = field(default_factory=list)
    screen: int = 1
    seconds: float = 0.0
    digest: str = ""
    shown: int = 0                        # pages shown since it was opened

    def state(self) -> Dict[str, object]:
        """The computer as the snapshots carry it: open or not, for whom, the page, the screen
        shown and how many there are, its text while it is open, and the pages shown since it
        was opened."""
        text = self.screens[self.screen - 1] if 1 <= self.screen <= len(self.screens) else ""
        return {"on": self.on, "user": self.user, "title": self.title, "url": self.url,
                "screen": self.screen if self.screens else 0, "screens": len(self.screens),
                "text": text if self.on else "", "shown": self.shown}


def screens_of(text: str, size: int = SCREEN_CHARS) -> List[str]:
    """A page cut into screens of at most ``size`` characters at line breaks (a line
    longer than that at spaces), keeping its lines: what a screen shows at once."""
    lines: List[str] = []
    for line in str(text).replace("\r", "").split("\n"):
        line = line.rstrip()
        while len(line) > size:
            cut = line.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            lines.append(line[:cut])
            line = line[cut:].lstrip()
        lines.append(line)
    out: List[str] = []
    current: List[str] = []
    length = 0
    for line in lines:
        if current and length + len(line) + 1 > size:
            out.append("\n".join(current).strip("\n"))
            current, length = [], 0
        current.append(line)
        length += len(line) + 1
    if current:
        out.append("\n".join(current).strip("\n"))
    return [page for page in out if page.strip()] or [""]


@dataclass
class Board:
    """Lantern Path: one token, ``BOARD_GOAL`` stones, streams that send it back."""

    token: int = 0
    players: List[str] = field(default_factory=list)
    turn: int = 0
    steps: int = 0                        # stones moved this turn
    last_play: int = -10
    moves: int = 0
    winner: str = ""
    over: bool = False

    def state(self) -> Dict[str, object]:
        """The game as the snapshots carry it: the token's stone, the goal, the players, whose
        turn, the moves made, and the winner when it is over."""
        return {"token": self.token, "goal": BOARD_GOAL, "players": list(self.players), "turn": self.turn,
                "moves": self.moves, "winner": self.winner, "over": self.over}


class Activities:
    """The activities of one ``World`` (see the module's docstring)."""

    def __init__(self, world, library=None, frame_size: int = 224):
        self.world = world
        self.library = library
        self.frame_size = int(frame_size)
        self.frame_sizes: Dict[str, int] = {}
        self.screens: Dict[str, Player] = {f.id: Player(f.id, "screen") for f in world.furniture.values()
                                           if f.screen is not None}
        self.radios: Dict[str, Player] = {t.id: Player(t.id, "radio") for t in world.things.values()
                                          if t.kind == "radio"}
        self.reading: Dict[str, Reading] = {}
        self.bookmarks: Dict[Tuple[str, str], int] = {}
        self._pages: Dict[str, List[str]] = {}
        self.watching: Dict[str, str] = {}
        self.listening: Dict[str, str] = {}
        self.sightings: Dict[str, Dict[str, Tuple[str, str]]] = {}   # agent -> thing -> where it last saw it
        self.flights: List[Flight] = []
        self.ready: Dict[str, int] = {}
        self.rally: Dict[Tuple[str, str], int] = {}
        self.cooking: Dict[str, Cooking] = {}
        self.board = Board() if "board" in world.things else None
        self.computers: Dict[str, Computer] = {t.id: Computer(t.id) for t in world.things.values()
                                               if t.kind == "computer"}
        self.hide: Optional[HideAndFind] = None
        self.shares: Dict[str, Share] = {}                         # screen id -> a screen shared to it
        self.calls = Calls(world)                                  # the tablet's calls (world/video_call.py)
        self.games: Deque[Dict[str, object]] = deque(maxlen=200)
        self.history: Deque[Tuple[int, str, str, str, str]] = deque(maxlen=2000)
        self._frames: "OrderedDict[Tuple[str, float, int], bytes]" = OrderedDict()
        self._meals = 0
        if library is not None:
            self._shelve()

    # ------------------------------------------------------------- the library --
    def _shelve(self) -> None:
        """The owner's books, standing on the study shelf (the first ``SHELF_BOOKS``)."""
        from .world import Thing

        shelf = self.world.furniture.get("shelf")
        if shelf is None:
            return
        x0, y0, x1, y1, top = shelf.boxes[0]
        books = self.library.of_kind("book")[:SHELF_BOOKS]
        for index, item in enumerate(books):
            y = y0 + 0.15 + (index + 0.5) * (y1 - y0 - 0.3) / max(len(books), 1)
            hue = (int(item.id.split("-")[-1], 16) % 1000) / 1000.0 if "-" in item.id else 0.5
            color = (0.3 + 0.5 * hue, 0.25 + 0.3 * (1.0 - hue), 0.3)
            self.world.things[item.id] = Thing(item.id, "book", 0.5 * (x0 + x1), y, shelf.surface or top, 0.22,
                                               color, "shelf", title=item.title, home="shelf")

    def films(self) -> List[object]:
        """The owner's films (none without a library)."""
        return self.library.of_kind("film") if self.library is not None else []

    def tracks(self) -> List[object]:
        """The owner's music tracks (none without a library)."""
        return self.library.of_kind("music") if self.library is not None else []

    def menu(self, kind: str) -> str:
        """What an idle television (or a radio within reach) shows: one ``Title [id]`` a line."""
        items = self.films() if kind == "film" else self.tracks()
        if not items:
            return ""
        head = "Films" if kind == "film" else "Music"
        return f"{head}:\n" + "\n".join(f"{item.title} [{item.id}]" for item in items[:MENU_SIZE])

    def catalogue(self, kind: Optional[str] = None) -> List[Dict[str, object]]:
        """The library's catalogue (of ``kind``, when given); empty without a library."""
        return self.library.catalogue(kind) if self.library is not None else []

    def set_frame_size(self, agent, size: int) -> None:
        """The size of the film frames ``agent`` asked for (``Observation.media``'s
        ``frame_size``; 0 for none)."""
        self.frame_sizes[agent.id] = max(int(size), 0)

    def frame_size_of(self, agent) -> int:
        """The film frame size for ``agent``: what it asked for, else its view's size (or the
        default) for a being, and 0 for anyone else (people and visitors take in no frames)."""
        if agent.id in self.frame_sizes:
            return self.frame_sizes[agent.id]
        if agent.kind != "being":
            return 0
        return agent.view_size or self.frame_size

    def frame(self, item: str, position: float, size: int) -> Optional[bytes]:
        """The film's frame at ``position`` (shared between watchers of one size)."""
        if self.library is None or size <= 0:
            return None
        moment = round(round(position / TICK_SECONDS) * TICK_SECONDS, 3)
        key = (item, moment, size)
        found = self._frames.get(key)
        if found is None:
            try:
                found = self.library.frame(item, moment, size, EYES_FIT).tobytes()   # the whole picture
            except Exception:
                return None
            self._frames[key] = found
            while len(self._frames) > 24:
                self._frames.popitem(last=False)
        return found

    # --------------------------------------------------------------- players --
    def _log(self, who, what: str, item: str = "", title: str = "") -> None:
        name = who.name if hasattr(who, "name") else str(who or "")
        self.history.append((self.world.tick, name, what, item, title))

    def _next_item(self, player: Player):
        items = self.films() if player.kind == "screen" else self.tracks()
        if not items:
            return None
        if player.kind == "radio" and player.item:
            ids = [i.id for i in items]
            index = ids.index(player.item) if player.item in ids else -1
            return items[(index + 1) % len(items)]
        for item in items:
            if item.id not in player.played:
                return item
        return min(items, key=lambda i: player.played.index(i.id) if i.id in player.played else -1)

    def _start(self, player: Player, item, who=None) -> None:
        player.item, player.title = item.id, item.title
        player.duration = float(item.duration or 0.0)
        player.position, player.playing = 0.0, True
        player.started_by = getattr(who, "id", "") if who is not None else ""
        if item.id in player.played:
            player.played.remove(item.id)
        player.played.append(item.id)
        self._log(who, "play", item.id, item.title)

    def control(self, op: str, player: str = "tv", item: Optional[str] = None, seconds: Optional[float] = None,
                volume: Optional[float] = None, who=None) -> Dict[str, object]:
        """The remote: ``play`` [item], ``pause``, ``resume``, ``toggle``, ``seek`` (to
        ``seconds``), ``skip`` (by ``seconds``), ``stop``, ``next``, ``volume``. A moment or a
        volume that is not a finite number is refused (any visitor holds the remote, and a NaN
        kept here would reach every page and snapshot)."""
        p = self.screens.get(player) or self.radios.get(player)
        if p is None:
            return {"ok": False, "error": f"there is no {player} here"}
        share = self.shares.get(p.id)
        if share is not None and op != "volume":
            return {"ok": False, "error": f"{share.who} is sharing a screen on the television"}
        for name, value in (("seconds", seconds), ("volume", volume)):
            try:
                finite = value is None or math.isfinite(float(value))
            except (TypeError, ValueError):
                finite = False
            if not finite:
                return {"ok": False, "error": f"{name} must be a number"}
        if op == "play":
            if item:
                try:
                    chosen = self.library.get(item) if self.library is not None else None
                except KeyError:
                    chosen = None
                wanted = "film" if p.kind == "screen" else "music"
                if chosen is None or chosen.kind != wanted:
                    return {"ok": False, "error": f"there is no {wanted} called {item}"}
            else:
                chosen = self._next_item(p)
                if chosen is None:
                    return {"ok": False, "error": "there is nothing to play"}
            self._start(p, chosen, who)
        elif op in ("pause", "resume", "toggle"):
            if not p.item:
                return {"ok": False, "error": "nothing is playing"}
            p.playing = (op == "resume") or (op == "toggle" and not p.playing)
            if p.playing and p.duration and p.position >= p.duration:
                p.position = 0.0
            self._log(who, "resume" if p.playing else "pause", p.item, p.title)
        elif op in ("seek", "skip"):
            if not p.item:
                return {"ok": False, "error": "nothing is playing"}
            target = float(seconds or 0.0) + (p.position if op == "skip" else 0.0)
            p.position = min(max(target, 0.0), p.duration or max(target, 0.0))
            self._log(who, "seek", p.item, p.title)
        elif op == "stop":
            self._log(who, "stop", p.item, p.title)
            p.item, p.title, p.position, p.duration, p.playing, p.started_by = "", "", 0.0, 0.0, False, ""
        elif op == "next":
            chosen = self._next_item(p)
            if chosen is None:
                return {"ok": False, "error": "there is nothing to play"}
            self._start(p, chosen, who)
        elif op == "volume":
            p.volume = min(max(float(volume if volume is not None else 1.0), 0.0), 2.0)
        else:
            return {"ok": False, "error": f"unknown control {op}"}
        return {"ok": True, "state": self.player_state(p)}

    def player_state(self, p: Player) -> Dict[str, object]:
        """A player's state (``Player.state``), with the film's subtitle on screen now; a screen
        shared to it, while it is on (``shared_by``: who shares it)."""
        share = self.shares.get(p.id)
        if share is not None:
            return {**Player(p.id, p.kind, share.item, share.title, self._shared_seconds(share), 0.0, True,
                             p.volume).state(""), "shared_by": share.who}
        line = ""
        if p.kind == "screen" and p.item and self.library is not None:
            line = self.library.line_at(p.item, p.position)
        return p.state(line)

    def _point(self, p: Player) -> Tuple[float, float, float]:
        if p.kind == "screen":
            cx, cy = self.world.furniture[p.id].center
            return cx, cy, 0.85
        thing = self.world.things.get(p.id)
        if thing is None:
            return 0.0, 0.0, -100.0
        return self.world.thing_position(thing)

    # ------------------------------------------------------------- each tick --
    def tick(self) -> None:
        """Called by the world after every body's action, before sound travels."""
        world = self.world
        for p in list(self.screens.values()) + list(self.radios.values()):
            if p.kind == "radio" and p.id not in world.things:
                continue
            if not (p.item and p.playing) or p.id in self.shares:
                continue
            before = p.position
            p.position += TICK_SECONDS
            x, y, _ = self._point(p)
            if p.kind == "screen":
                world._noises.append(_noise("film", x, y, FILM_SOUND * p.volume, p.id))
                if self.library is not None:
                    for _start, _end, text in self.library.lines_between(p.item, before, p.position):
                        self._speak_film(x, y, text, p.volume)
            else:
                world._noises.append(_noise("music", x, y, MUSIC_SOUND * p.volume, p.id))
            if p.duration and p.position >= p.duration:
                if p.kind == "radio":
                    chosen = self._next_item(p)
                    if chosen is not None:
                        self._start(p, chosen, None)
                else:
                    p.position, p.playing = p.duration, False
                    self._log("", "ended", p.item, p.title)
        self._shares_on()
        self.calls.tick()
        self._read_on()
        self._computers_on()
        self._fly()
        self._cook_on()
        self._board_on()
        self._hide_on()
        for agent_id, until in list(self.ready.items()):
            if world.tick > until:
                del self.ready[agent_id]

    def _speak_film(self, x: float, y: float, text: str, volume: float) -> None:
        """A line of the film's dialogue said from the screen at (x, y): heard by everyone
        awake in earshot as ``Heard("film")`` when it is loud enough to understand, else as a
        voice; a shout (a line ending in "!") twice as loud. It can wake a sleeper."""
        from .world import SOUND_LOUDNESS, WAKE_LOUDNESS, WORDS_LOUDNESS, _r

        world = self.world
        loud = FILM_VOLUME * volume * (2.0 if text.endswith("!") else 1.0)    # a shout, as World._say
        for listener in world.agents.values():
            if not listener.present:
                continue
            level = world.loudness(x, y, listener.x, listener.y, loud)
            if level < SOUND_LOUDNESS:
                continue
            if listener.asleep:
                if level >= WAKE_LOUDNESS:
                    world._wake(listener, "you woke up: the television woke you")
                else:
                    continue
            distance = math.hypot(x - listener.x, y - listener.y)
            bearing = world._bearing(listener, x, y) if distance > 1e-6 else 0.0
            if level >= WORDS_LOUDNESS:
                listener.heard.append(Heard("film", text, _r(bearing), _r(distance), _r(level), source="world"))
            else:
                listener.sounds[("voice", "film")] = Sound("voice", _r(bearing), _r(distance), _r(level))

    # ---------------------------------------------------------------- media --
    def _sees_screen(self, agent, p: Player, seen) -> Optional[float]:
        """Distance to the screen if this body has it in view, in range and in front."""
        furn = self.world.furniture[p.id]
        entry = next((s for s in seen if s.id == p.id and not s.reflection), None)
        if entry is None or entry.distance > SCREEN_RANGE:
            return None
        cx, cy = furn.center
        nx, ny = furn.screen
        if (agent.x - cx) * nx + (agent.y - cy) * ny <= 0.0:
            return None
        return entry.distance

    def _eyes_on(self, other, p: Player) -> bool:
        """Whether another body is watching the screen (its head turned to it, in range,
        in front): what a watcher beside it can see of it."""
        if not other.present or other.asleep:
            return False
        cx, cy, _ = self._point(p)
        if math.hypot(cx - other.x, cy - other.y) > SCREEN_RANGE:
            return False
        nx, ny = self.world.furniture[p.id].screen
        if (other.x - cx) * nx + (other.y - cy) * ny <= 0.0:
            return False
        yaw = other.heading + other.gaze_yaw
        return abs(_wrap(math.atan2(cy - other.y, cx - other.x) - yaw)) <= math.radians(45.0)

    def _name(self, observer, other) -> str:
        return other.name if other.id in observer.known else "someone"

    def _audible(self, p: Player, agent) -> bool:
        from .world import WORDS_LOUDNESS

        x, y, _ = self._point(p)
        return self.world.loudness(x, y, agent.x, agent.y, MUSIC_AUDIBLE * p.volume) >= WORDS_LOUDNESS

    def media(self, agent, seen) -> List[Media]:
        """What ``agent`` takes in from activities now (``World.observe``)."""
        if agent.kind != "person":                      # where it last saw each thing (hide-and-find)
            sightings = self.sightings.setdefault(agent.id, {})
            for s in seen:
                if s.id in self.world.things and not s.reflection:
                    sightings[s.id] = self.where(self.world.things[s.id])
        if not agent.present or agent.asleep:
            self.watching.pop(agent.id, None)
            return []
        out: List[Media] = []
        world = self.world
        for p in self.screens.values():
            if self._sees_screen(agent, p, seen) is None:
                if self.watching.get(agent.id) == p.id:
                    del self.watching[agent.id]
                continue
            share = self.shares.get(p.id)
            if share is not None:                        # a screen shared to it: live, no words of its own
                size = self.frame_size_of(agent)
                frame = share.frame(size) if size > 0 else None
                out.append(Media("screen", share.title, share.item, self._shared_seconds(share), 0.0, "", True,
                                 frame, size if frame is not None else 0, self._watching_with(agent, p)))
            elif p.item:
                size = self.frame_size_of(agent)
                frame = self.frame(p.item, p.position, size) if size > 0 else None
                shared = self._watching_with(agent, p)
                line = self.library.line_at(p.item, p.position) if self.library is not None else ""
                out.append(Media("screen", p.title, p.item, round(p.position, 3), round(p.duration, 3), line,
                                 p.playing, frame, size if frame is not None else 0, shared))
            elif self.films():
                out.append(Media("screen", "", "", 0.0, 0.0, self.menu("film"), False))
        reading = self.reading.get(agent.id)
        if reading is not None:
            pages = self.pages(reading.book)
            thing = world.things.get(reading.book)
            title = thing.title if thing is not None else reading.book
            out.append(Media("book", title, reading.book, float(reading.page), float(len(pages)),
                             pages[reading.page - 1] if 1 <= reading.page <= len(pages) else "", True))
        for c in self.computers.values():                # its computer's screen, for its user
            if c.on and c.user == agent.id:
                if c.screens and (c.title or c.url):
                    out.append(Media("computer", c.title, c.url, float(c.screen), float(len(c.screens)),
                                     c.screens[c.screen - 1], True, url=c.url))
                else:
                    out.append(Media("computer", "", "", 0.0, 0.0, SCREEN_WAITING, True))
        for p in self.radios.values():
            thing = world.things.get(p.id)
            if thing is None:
                continue
            if p.item and p.playing:
                if not self._audible(p, agent):
                    continue
                shared = [self._name(agent, o) for o in world.agents.values()
                          if o is not agent and o.present and not o.asleep and self._audible(p, o)]
                out.append(Media("music", p.title, p.item, round(p.position, 3), round(p.duration, 3), "",
                                 True, None, 0, shared))
            elif self.tracks() and any(s.id == p.id for s in seen) and world._within_reach(agent, "thing", thing):
                out.append(Media("music", "", "", 0.0, 0.0, self.menu("music"), False))
        call = self.calls.media(agent, seen)              # a call on the tablet, in view (video_call.py)
        if call is not None:
            out.append(call)
        return out

    def _watching_with(self, agent, p: Player) -> List[str]:
        """Who watches the screen with ``agent``: others within ``SHARE_RANGE`` whose eyes are on it."""
        return [self._name(agent, o) for o in self.world.agents.values()
                if o is not agent and math.hypot(o.x - agent.x, o.y - agent.y) <= SHARE_RANGE and self._eyes_on(o, p)]

    # --------------------------------------------------------- a shared screen --
    def _shared_seconds(self, share: Share) -> float:
        return round((self.world.tick - share.started) * TICK_SECONDS, 3)

    def share_start(self, who: str, screen: str = "tv", rate: int = 16000) -> Dict[str, object]:
        """``who`` (admitted already: ``screen_share.admit``) begins sharing a screen to the
        television ``screen``: refused while someone else shares; a film playing there is paused.
        ``rate``: its sound's."""
        p = self.screens.get(screen)
        if p is None:
            return {"ok": False, "error": f"there is no {screen} here"}
        current = self.shares.get(screen)
        if current is not None and current.who != who:
            return {"ok": False, "error": f"{current.who} is sharing a screen on the television"}
        try:
            check_audio(b"", rate)
        except ValueError as error:
            return {"ok": False, "error": str(error)}
        if current is None and p.item and p.playing:
            p.playing = False
            self._log(who, "pause", p.item, p.title)
        share = self.shares[screen] = Share(who, screen, self.world.tick, rate)
        self._log(who, "share", share.item, share.title)
        return {"ok": True, "sharing": who, "item": share.item, "title": share.title}

    def _share_of(self, who: str) -> Optional[Share]:
        return next((s for s in self.shares.values() if s.who == who), None)

    def share_frame(self, who: str, data: bytes) -> Optional[str]:
        """A new picture of ``who``'s shared screen (``Share.take``); why it was refused, or None."""
        share = self._share_of(who)
        if share is None:
            return "you are not sharing a screen (start first)"
        try:
            share.take(data)
        except ValueError as error:
            return str(error)
        return None

    def share_audio(self, who: str, pcm: bytes) -> Optional[str]:
        """A piece of ``who``'s shared screen's sound: heard, as a film's sound is, by the beings
        in earshot of the television (``World.audio``, from where it stands, as loud as it is where
        each one is: distance and walls); a sleeper only when it is loud enough to wake it. Not
        kept. Why it was refused, or None."""
        from .world import AUDIO_KEEP, SOUND_LOUDNESS, WAKE_LOUDNESS, _r

        share = self._share_of(who)
        if share is None:
            return "you are not sharing a screen (start first)"
        try:
            pcm = check_audio(pcm, share.rate)
        except ValueError as error:
            return str(error)
        if not pcm:
            return None
        world, p = self.world, self.screens[share.screen]
        x, y, _ = self._point(p)
        share.sounds += 1
        for listener in world.agents.values():
            if not listener.present or listener.kind != "being":
                continue
            level = world.loudness(x, y, listener.x, listener.y, FILM_VOLUME * p.volume)
            if level < SOUND_LOUDNESS or (listener.asleep and level < WAKE_LOUDNESS):
                continue
            distance = math.hypot(x - listener.x, y - listener.y)
            bearing = world._bearing(listener, x, y) if distance > 1e-6 else 0.0
            heard = world.audio.setdefault(listener.name, [])
            heard.append(({"speaker": "film", "rate": share.rate, "loudness": _r(level), "bearing": _r(bearing),
                           "distance": _r(distance), "voice": False}, pcm))
            del heard[:-AUDIO_KEEP]
        return None

    def share_stop(self, who: str, why: str = "stopped") -> Optional[Dict[str, object]]:
        """``who``'s share ends (``why``: stopped, left, idle): the picture let go, the television
        back to what was on it (a film paused there stays paused). What it was, for the history
        and the sharer: who, for how many seconds, how many pictures. None when none was on."""
        share = self._share_of(who)
        if share is None:
            return None
        del self.shares[share.screen]
        seconds = self._shared_seconds(share)
        share.drop()
        for agent_id, screen in list(self.watching.items()):
            if screen == share.screen:
                agent = self.world.agents.get(agent_id)
                if agent is not None:
                    agent.events.append(f"{share.who} stopped sharing a screen")
        self._log(who, f"share ended ({why}, {seconds:g} s)", share.item, share.title)
        return {"by": share.who, "seconds": seconds, "frames": share.frames, "why": why}

    def _shares_on(self) -> None:
        """One tick of each screen shared: its sound (``Sound("film")``, as a film's), and a share
        whose picture has not come for ``IDLE_SECONDS`` ends."""
        for share in list(self.shares.values()):
            if share.idle():
                self.share_stop(share.who, "idle")
                continue
            p = self.screens[share.screen]
            x, y, _ = self._point(p)
            self.world._noises.append(_noise("film", x, y, FILM_SOUND * p.volume, p.id))

    # ------------------------------------------------------------- the world --
    def glows(self, furn) -> bool:
        """Whether a television's screen is lit: a film is on, a screen is shared to it, or it has
        films to offer (its menu)."""
        p = self.screens.get(furn.id)
        return p is not None and (bool(p.item) or furn.id in self.shares or bool(self.films()))

    def furniture_state(self, furn) -> Dict[str, object]:
        """A piece of furniture's activity state for ``Seen.state``: a television lit and
        playing (``shared`` while a screen is shared to it), a stove lit while it cooks."""
        if furn.id in self.screens:
            if furn.id in self.shares:
                return {"lit": True, "playing": True, "shared": True}
            return {"lit": self.glows(furn), "playing": self.screens[furn.id].playing}
        if furn.stove:
            return {"lit": furn.id in self.cooking}
        return {}

    def thing_state(self, thing) -> Dict[str, object]:
        """A thing's activity state for ``Seen.state``: a computer lit while it is open, a
        radio lit and playing, the board's token stone, the tablet lit while it rings or a call is
        on (``video_call.Calls.thing_state``)."""
        if thing.id in self.computers:
            return {"lit": self.computers[thing.id].on}
        if thing.id in self.radios:
            playing = self.radios[thing.id].playing
            return {"lit": playing, "playing": playing}
        if thing.kind == "board" and self.board is not None:
            return {"stones": self.board.token}
        if thing.kind == TABLET:
            return self.calls.thing_state(thing)
        return {}

    def forget(self, agent) -> None:
        """``agent`` left the world: what it was reading, watching and listening to, its frame
        size and sightings forgotten, and a computer it sat at closed."""
        for table in (self.reading, self.watching, self.listening, self.ready, self.frame_sizes, self.sightings):
            table.pop(agent.id, None)
        for c in self.computers.values():
            if c.on and c.user == agent.id:
                self._close(c, None)

    def snapshot(self) -> Dict[str, object]:
        """Everything going on, for the snapshots and the owner's view: the players, who
        reads, watches and cooks what, the board, the computers, the game of hide-and-find,
        the last games and choices, and how much the library holds."""
        return {
            "screens": {i: self.player_state(p) for i, p in self.screens.items()},
            "radios": {i: self.player_state(p) for i, p in self.radios.items()},
            "reading": {a: {"book": r.book, "page": r.page} for a, r in self.reading.items()},
            "watching": dict(self.watching),
            "cooking": {s: {"cook": c.cook, "ingredients": c.ingredients, "ready": c.ready}
                        for s, c in self.cooking.items()},
            "board": self.board.state() if self.board is not None else None,
            "computers": {i: c.state() for i, c in self.computers.items()},
            "hide": self.hide.score() if self.hide is not None else None,
            "games": list(self.games)[-10:],
            "history": [list(h) for h in list(self.history)[-20:]],
            "library": len(self.library.items) if self.library is not None else 0,
            # who shares a screen to which television, and for how long (never what is on it)
            "shares": {s.screen: {"by": s.who, "seconds": self._shared_seconds(s), "frames": s.frames}
                       for s in self.shares.values()},
            # the tablet: who rang, who is on a call, who began it and for how long (never what)
            "call": self.calls.snapshot(),
        }

    # ------------------------------------------------------- watch and listen --
    def _parse(self, target: Optional[str], players: Dict[str, Player]) -> Tuple[Optional[str], str]:
        """``tv`` / ``tv:<id>`` / ``<id>`` -> (player id or None, chosen item)."""
        if target and ":" in target:
            head, item = target.split(":", 1)
            return head, item
        if target and target not in players and self.library is not None and target in self.library.items:
            return None, target
        return target, ""

    def watch(self, agent, target: Optional[str]) -> None:
        """``watch`` ``target``: a screen it can see (``tv``, ``tv:<film id>`` or a film's id;
        with no target, a screen in view). A film named is put on; what is on is watched; what
        is paused resumes; an idle television puts on the next film not yet played on it. It
        then counts as watching that screen."""
        world = self.world
        screen_id, item = self._parse(target, self.screens)
        seen = world.perceive(agent)
        if screen_id is None:
            screen_id = next((i for i, p in self.screens.items() if self._sees_screen(agent, p, seen) is not None), None)
            if screen_id is None:
                world._event(agent, "there is no screen in front of you")
                return
        p = self.screens.get(screen_id)
        if p is None:
            kind, obj = world.resolve(agent, screen_id)
            world._event(agent, f"you cannot watch the {getattr(obj, 'kind', kind)}" if kind else "you reach for nothing")
            return
        if self._sees_screen(agent, p, seen) is None:
            world._event(agent, "you cannot see the television from here")
            return
        share = self.shares.get(p.id)
        if share is not None:                            # a screen shared to it: watched, not changed
            if item and item != share.item:
                world._event(agent, f"{share.who} is sharing a screen on the television")
                return
            world._event(agent, f"you are watching {share.title}")
        elif item:
            result = self.control("play", p.id, item=item, who=agent)
            if not result["ok"]:
                world._event(agent, str(result["error"]))
                return
            world._event(agent, f"you put on {p.title}")
        elif p.item and p.playing:
            world._event(agent, f"you are watching {p.title}")
        elif p.item and not (p.duration and p.position >= p.duration):
            self.control("resume", p.id, who=agent)
            world._event(agent, f"you pressed play: {p.title}")
        else:
            if not self.control("play", p.id, who=agent)["ok"]:
                world._event(agent, "there is nothing to watch")
                return
            world._event(agent, f"you put on {p.title}")
        self.watching[agent.id] = p.id

    def listen(self, agent, target: Optional[str]) -> None:
        """``listen`` to ``target``: a radio (``radio``, ``radio:<track id>``; with no target,
        the nearest radio). It is turned on when off or a track is named, which needs it
        within reach; a television with a film on is listened to as it is. It then counts as
        listening to that radio."""
        world = self.world
        radio_id, item = self._parse(target, self.radios)
        if radio_id is None:
            candidates = [p for p in self.radios.values() if p.id in world.things]
            if not candidates:
                world._event(agent, "there is nothing to listen to")
                return
            radio_id = min(candidates, key=lambda p: math.dist(self._point(p)[:2], (agent.x, agent.y))).id
        p = self.radios.get(radio_id)
        if p is None:
            kind, obj = world.resolve(agent, radio_id)
            if kind == "furniture" and obj.id in self.screens and self.screens[obj.id].item:
                world._event(agent, f"you are listening to {self.screens[obj.id].title}")
                return
            world._event(agent, f"you cannot listen to the {getattr(obj, 'kind', kind)}" if kind
                         else "you reach for nothing")
            return
        thing = world.things[p.id]
        if item or not (p.item and p.playing):
            if not world._within_reach(agent, "thing", thing):
                world._event(agent, "it is too far to reach")
                return
            result = self.control("play" if (item or not p.item) else "resume", p.id, item=item or None, who=agent)
            if not result["ok"]:
                world._event(agent, "the radio hisses: there is no music" if not self.tracks()
                             else str(result["error"]))
                return
            world._event(agent, f"you turned on the radio: {p.title}")
        else:
            world._event(agent, f"you are listening to {p.title}")
        self.listening[agent.id] = p.id

    # ---------------------------------------------------------------- books --
    def pages(self, book: str) -> List[str]:
        """A book's pages: the built-in book's, cut into pages here, or a library book's; none
        for a book it does not know. Cut once and kept."""
        if book not in self._pages:
            if book in BUILTIN_BOOKS:
                from .library import paginate
                self._pages[book] = paginate(BUILTIN_BOOKS[book], 900)
            elif self.library is not None and book in self.library.items:
                self._pages[book] = self.library.pages(book)
            else:
                self._pages[book] = []
        return self._pages[book]

    def read(self, agent, target: Optional[str]) -> None:
        """``read`` ``target`` (default: the book it holds): a book within reach is taken
        first, then opened at its bookmark (page 1 once finished); reading the same book again
        turns the page."""
        world = self.world
        if target is None:
            target = agent.holding if agent.holding and world.things[agent.holding].kind == "book" else None
        if target is None:
            world._event(agent, "you have no book to read")
            return
        kind, obj = world.resolve(agent, target)
        if kind != "thing" or obj.kind != "book":
            world._event(agent, f"you cannot read the {getattr(obj, 'kind', kind)}" if kind else "you reach for nothing")
            return
        current = self.reading.get(agent.id)
        if current is not None and current.book == obj.id and agent.holding == obj.id:
            self._turn(agent, current)
            return
        if agent.holding != obj.id:
            before = len(agent.events)
            world._do_grab(agent, obj.id)
            if agent.holding != obj.id:
                return                                       # the refusal is its event
            del agent.events[before:]
            world._event(agent, f"you took {obj.title or 'the book'}")
        pages = self.pages(obj.id)
        if not pages:
            world._event(agent, "its pages are blank")
            return
        page = self.bookmarks.get((agent.id, obj.id), 1)
        if page > len(pages):
            page = 1
        self.reading[agent.id] = Reading(obj.id, page)
        world._event(agent, f"you opened {obj.title or 'the book'} at page {page} of {len(pages)}")
        self._log(agent, "read", obj.id, obj.title)

    def _turn(self, agent, reading: Reading) -> None:
        """Turn ``reading``'s page, keeping the bookmark; after the last page the book is
        finished, its bookmark back to page 1, and reading stops."""
        pages = self.pages(reading.book)
        thing = self.world.things.get(reading.book)
        title = thing.title if thing is not None else ""
        reading.seconds = 0.0
        if reading.page >= len(pages):
            self.world._event(agent, f"you finished {title or 'the book'}")
            self.bookmarks[(agent.id, reading.book)] = 1
            del self.reading[agent.id]
            return
        reading.page += 1
        self.bookmarks[(agent.id, reading.book)] = reading.page
        self.world._event(agent, f"you turned the page: page {reading.page} of {len(pages)}")

    def _read_on(self) -> None:
        world = self.world
        for agent_id, reading in list(self.reading.items()):
            agent = world.agents.get(agent_id)
            if agent is None or not agent.present or agent.asleep or agent.holding != reading.book:
                self.reading.pop(agent_id, None)
                continue
            pages = self.pages(reading.book)
            text = pages[reading.page - 1] if 1 <= reading.page <= len(pages) else ""
            reading.seconds += TICK_SECONDS
            if reading.seconds >= max(MIN_PAGE_SECONDS, len(text.split()) / WORDS_PER_MINUTE * 60.0):
                self._turn(agent, reading)

    # ----------------------------------------------------------------- ball --
    def _facing(self, agent, x: float, y: float) -> float:
        return abs(_wrap(math.atan2(y - agent.y, x - agent.x) - agent.heading - agent.gaze_yaw))

    def play(self, agent, target: Optional[str]) -> None:
        """``play`` ``target``. The board (``board``, ``board:N``, ``board:new``) and
        hide-and-find (``hide``, ``hide:<name>``) are games of their own. Holding the ball:
        throw it to a body, or toss it up. The ball on the floor within reach: kick it. No
        target, a body, or itself: hold out its hands to catch (``READY_TICKS``)."""
        world = self.world
        if target and (target == "board" or target.startswith("board:")):
            self._board_play(agent, target)
            return
        if target and (target == "hide" or target.startswith("hide:")):
            self._hide_start(agent, target)
            return
        holding = world.things.get(agent.holding) if agent.holding else None
        kind, obj = world.resolve(agent, target) if target and target != "catch" else (None, None)
        if holding is not None:
            if holding.kind != "ball":
                world._event(agent, f"you cannot play with the {holding.kind}")
                return
            if kind == "agent" and obj is not agent:
                self._throw(agent, holding, obj)
                return
            world._event(agent, "you threw the ball up and caught it")
            world._noises.append(_noise("thud", agent.x, agent.y, 0.15))
            return
        if kind == "thing" and obj.kind == "ball":
            if obj.held_by or not world._within_reach(agent, "thing", obj):
                world._event(agent, f"{world._what(agent, obj.held_by)} is holding the ball" if obj.held_by
                             else "it is too far to reach")
                return
            self._kick(agent, obj)
            return
        if kind == "thing" and obj.kind == "board":
            self._board_play(agent, "board")
            return
        if kind in (None, "agent", "self"):
            self.ready[agent.id] = world.tick + READY_TICKS
            world._event(agent, "you held out your hands")
            return
        world._event(agent, f"you cannot play with the {getattr(obj, 'kind', kind)}")

    def _throw(self, agent, ball, receiver) -> None:
        """Throw the ball it holds to ``receiver``, within ``THROW_RANGE`` and with no wall
        between: a flight at ``THROW_SPEED`` from its hand to where the receiver stands now."""
        world = self.world
        distance = math.hypot(receiver.x - agent.x, receiver.y - agent.y)
        if distance > THROW_RANGE or world.blockers.crossings((agent.x, agent.y), (receiver.x, receiver.y)):
            world._event(agent, f"you cannot throw it to {world._what(agent, receiver.id)} from here")
            return
        hx, hy, hz = agent.hand()
        ball.held_by, ball.on = None, None
        ball.x, ball.y, ball.z = hx, hy, hz
        agent.holding = None
        ticks = max(1, int(math.ceil(distance / THROW_SPEED / TICK_SECONDS)))
        self.flights.append(Flight(ball.id, agent.id, receiver.id, (hx, hy, hz), (receiver.x, receiver.y), ticks, ticks))
        world._event(agent, f"you threw the ball to {world._what(agent, receiver.id)}")
        receiver.events.append(f"{world._what(receiver, agent.id)} threw you the ball")

    def _fly(self) -> None:
        """Move every ball in the air on by a tick, along an arc. At the end a receiver
        catches it when it is awake, standing or sitting, has a free hand and faces the
        thrower (a being only with its hands held out; a person never); else it bounces on
        past them to the floor. Catches in a row are counted, and the people who see it learn
        where the ball went."""
        world = self.world
        for flight in list(self.flights):
            ball = world.things.get(flight.thing)
            if ball is None or ball.held_by is not None or ball.on is not None:
                self.flights.remove(flight)
                continue
            flight.left -= 1
            k = 1.0 - flight.left / flight.ticks
            sx, sy, sz = flight.start
            ex, ey = flight.end
            ball.x, ball.y = sx + (ex - sx) * k, sy + (ey - sy) * k
            ball.z = max(0.1, sz + 1.2 * math.sin(math.pi * k) * min(1.0, flight.ticks / 5.0))
            if flight.left > 0:
                continue
            self.flights.remove(flight)
            receiver = world.agents.get(flight.receiver)
            thrower = world.agents.get(flight.thrower)
            pair = tuple(sorted((flight.thrower, flight.receiver)))
            catches = (receiver is not None and receiver.present and not receiver.asleep
                       and receiver.holding is None and receiver.posture in ("standing", "sitting")
                       and thrower is not None and self._facing(receiver, thrower.x, thrower.y) <= CATCH_ANGLE
                       and (receiver.kind == "visitor" or (receiver.kind == "being" and receiver.id in self.ready)))
            if catches:
                ball.held_by, ball.on = receiver.id, None
                receiver.holding = ball.id
                self.rally[pair] = self.rally.get(pair, 0) + 1
                count = self.rally[pair]
                receiver.events.append("you caught the ball" + (f": {count} catches in a row" if count > 1 else ""))
                thrower.events.append(f"{world._what(thrower, receiver.id)} caught the ball")
                self.games.append({"game": "ball", "tick": world.tick, "thrower": thrower.name,
                                   "receiver": receiver.name, "caught": True, "rally": count})
            else:
                x, y = (receiver.x, receiver.y) if receiver is not None else (ex, ey)
                if thrower is not None:
                    d = math.hypot(thrower.x - x, thrower.y - y) or 1.0
                    x, y = x + 0.4 * (x - thrower.x) / d, y + 0.4 * (y - thrower.y) / d
                if world.blockers.crossings((ex, ey), (x, y)):
                    x, y = ex, ey
                world._place_on_floor(ball, x, y)
                world._noises.append(_noise("thud", x, y, 0.45))
                self.rally[pair] = 0
                if receiver is not None:
                    receiver.events.append("the ball bounced past you")
                if thrower is not None and receiver is not None:
                    thrower.events.append(f"{world._what(thrower, receiver.id)} did not catch the ball")
                self.games.append({"game": "ball", "tick": world.tick, "thrower": thrower.name if thrower else "",
                                   "receiver": receiver.name if receiver else "", "caught": False, "rally": 0})
            if thrower is not None:
                for person in world.people.values():
                    person.witness(thrower, ball.id)

    def _kick(self, agent, ball) -> None:
        """Kick the ball where the body faces: it rolls up to 1.6 m, stopped by what it meets,
        and the people who see it learn where it went."""
        world = self.world
        x0, y0 = ball.x, ball.y
        dx, dy = math.cos(agent.heading), math.sin(agent.heading)
        x, y = x0, y0
        for _ in range(8):                                  # rolls up to 1.6 m, stopped by what it meets
            nx, ny = x + 0.2 * dx, y + 0.2 * dy
            if world.blockers.collides(nx, ny, 0.12) is not None:
                break
            x, y = nx, ny
        world._place_on_floor(ball, x, y)
        world._event(agent, "you kicked the ball")
        world._noises.append(_noise("thud", x0, y0, 0.3))
        for person in world.people.values():
            person.witness(agent, ball.id)

    # -------------------------------------------------------- hide and find --
    def where(self, thing) -> Tuple[str, str]:
        """(spot id, words) for where a thing is: a container, a piece of furniture, a
        holder, or the floor of a room."""
        world = self.world
        if thing.held_by:
            holder = world.agents.get(thing.held_by)
            return f"held:{thing.held_by}", f"held by {holder.name if holder else 'someone'}"
        if thing.on in world.things:
            return thing.on, f"in the {world.things[thing.on].kind}"
        if thing.on in world.furniture:
            return thing.on, f"on the {world.furniture[thing.on].kind}"
        zone = world.place.zone_at(thing.x, thing.y)
        return f"floor:{zone}", f"on the floor of the {zone}"

    def _spots(self):
        world = self.world
        spots = [(t.id, "thing", t) for t in world.things.values() if t.container]
        spots += [(f.id, "furniture", f) for f in world.furniture.values() if f.surface is not None]
        return spots

    def _hide_start(self, agent, target: str) -> None:
        """Start a game of hide-and-find with what it holds: the seeker named
        (``hide:<name>``), else the nearest other being or visitor. What the seeker last saw
        of the thing is where its belief starts. Refused while a game is on, with empty hands,
        or with nobody to play with."""
        world = self.world
        if self.hide is not None and self.hide.phase in ("hiding", "seeking"):
            world._event(agent, "a game of hide-and-find is already on")
            return
        if not agent.holding:
            world._event(agent, "you need something in your hand to hide")
            return
        seeker = None
        if ":" in target:
            name = target.split(":", 1)[1]
            seeker = world.agents.get(world.names.get(name, name))
        else:
            others = [a for a in world.agents.values() if a is not agent and a.present and a.kind in ("being", "visitor")]
            if others:
                seeker = min(others, key=lambda a: math.hypot(a.x - agent.x, a.y - agent.y))
        if seeker is None or seeker is agent:
            world._event(agent, "there is nobody to play with")
            return
        thing = world.things[agent.holding]
        game = HideAndFind(agent.id, seeker.id, thing.id, world.tick)
        game.last_seen, game.last_seen_words = self.sightings.get(seeker.id, {}).get(thing.id, ("", ""))
        self.hide = game
        self._seeker_looks(game)
        world._event(agent, f"you are hiding the {thing.kind} from {world._what(agent, seeker.id)}")
        seeker.events.append(f"{world._what(seeker, agent.id)} is hiding the {thing.kind} from you")
        self._log(agent, "hide", thing.id, thing.kind)

    def _seeker_looks(self, game: HideAndFind) -> bool:
        """Whether the seeker sees the thing now; while it is being hidden, remember where."""
        world = self.world
        seeker = world.agents.get(game.seeker)
        thing = world.things.get(game.thing)
        if seeker is None or thing is None or not seeker.present or seeker.asleep:
            return False
        if any(s.id == thing.id and not s.reflection for s in world.perceive(seeker)):
            if game.phase == "hiding":
                game.last_seen, game.last_seen_words = self.where(thing)
            return True
        return False

    def _hide_on(self) -> None:
        """One tick of the game of hide-and-find. While it is hidden the seeker watches; once
        it is put down it is hidden there (and whether the seeker saw that is noted); while it
        is sought, each spot the seeker stays within reach of for ``SEARCH_TICKS`` counts as
        searched, and it is found when the seeker holds it or sees it. Over after
        ``HIDE_TICKS``, or when the seeker takes it before it is hidden."""
        game = self.hide
        if game is None or game.phase not in ("hiding", "seeking"):
            return
        world = self.world
        hider, seeker = world.agents.get(game.hider), world.agents.get(game.seeker)
        thing = world.things.get(game.thing)
        if thing is None or seeker is None or world.tick - game.started > HIDE_TICKS:
            game.phase = "over"
            if seeker is not None and thing is not None:
                seeker.events.append(f"time is up: the {thing.kind} was {self.where(thing)[1]}")
            self.games.append({"game": "hide", "tick": world.tick, **game.score()})
            return
        if game.phase == "hiding":
            if thing.held_by == game.hider:
                if world.tick % 2 == 0:
                    self._seeker_looks(game)
                return
            if thing.held_by == game.seeker:
                game.phase = "over"
                return
            game.phase, game.hidden_tick = "seeking", world.tick
            game.hidden, game.hidden_words = self.where(thing)
            game.saw_it_hidden = self._seeker_looks(game)
            if game.saw_it_hidden:
                game.last_seen, game.last_seen_words = game.hidden, game.hidden_words
            if hider is not None:
                hider.events.append(f"you hid the {thing.kind} {game.hidden_words}")
            seeker.events.append(f"{world._what(seeker, game.hider)} hid the {thing.kind}: find it!")
            return
        for spot, kind, obj in self._spots():                 # where it searches
            if spot == game.thing:
                continue
            close = world._within_reach(seeker, kind, obj)
            game.near[spot] = game.near.get(spot, 0) + 1 if close else 0
            if game.near[spot] == SEARCH_TICKS and spot not in game.searched:
                game.searched.append(spot)
                game.first_search = game.first_search or spot
        found = thing.held_by == game.seeker or (world.tick % 2 == 0 and self._seeker_looks(game))
        if found:
            game.phase, game.found_tick = "found", world.tick
            if not game.first_search:
                game.first_search = game.hidden
            seeker.events.append(f"you found the {thing.kind}!")
            if hider is not None:
                hider.events.append(f"{world._what(hider, game.seeker)} found the {thing.kind}")
            self.games.append({"game": "hide", "tick": world.tick, **game.score()})

    def opened(self, agent, obj) -> None:
        """A container was opened (``World._open_close``): in a game, a search there."""
        game = self.hide
        if game is not None and game.phase == "seeking" and agent.id == game.seeker:
            if obj.id not in game.searched:
                game.searched.append(obj.id)
            game.first_search = game.first_search or obj.id

    # ------------------------------------------------------------ the board --
    def _board_play(self, agent, target: str) -> None:
        """Play the board within reach (``target``: ``board`` one stone, ``board:N`` N stones,
        ``board:new`` a new game). The first two to play are the players, and they take turns;
        a turn is up to ``BOARD_STEPS`` stones, ended by naming them, by the third stone, by
        reaching the lantern, or by a tick without a step (``_board_on``). A game over is set
        up anew."""
        world = self.world
        thing = world.things.get("board")
        if self.board is None or thing is None:
            world._event(agent, "there is no board here")
            return
        if not world._within_reach(agent, "thing", thing):
            world._event(agent, "it is too far to reach")
            return
        steps = None
        if ":" in target:
            word = target.split(":", 1)[1]
            if word == "new":
                self.board = Board()
                world._event(agent, "you set up a new game of Lantern Path")
                return
            try:
                steps = int(word)
            except ValueError:
                world._event(agent, "that is not a move")
                return
            if not 1 <= steps <= BOARD_STEPS:
                world._event(agent, f"a move is 1 to {BOARD_STEPS} stones")
                return
        board = self.board
        if board.over:
            self.board = board = Board()
            world._event(agent, "you set up a new game of Lantern Path")
        if agent.id not in board.players:
            if len(board.players) >= 2:
                names = " and ".join(world._what(agent, p) for p in board.players)
                world._event(agent, f"the game is between {names}")
                return
            if board.players and board.turn < len(board.players):
                world._event(agent, f"it is {world._what(agent, board.players[board.turn])}'s turn")
                return
            board.players.append(agent.id)
        if board.turn >= len(board.players):
            world._event(agent, "it is the other player's turn")       # waiting for a second player
            return
        if board.players[board.turn] != agent.id:
            world._event(agent, f"it is {world._what(agent, board.players[board.turn])}'s turn")
            return
        if steps is not None and board.steps:
            world._event(agent, "you have already moved this turn")
            return
        for _ in range(steps or 1):
            if board.token + 1 > BOARD_GOAL:
                world._event(agent, "the token cannot go past the lantern")
                break
            board.token += 1
            board.steps += 1
            world._event(agent, f"you moved the token to stone {board.token}")
        board.last_play = world.tick
        if steps is not None or board.steps >= BOARD_STEPS or board.token == BOARD_GOAL:
            self._end_turn(agent)

    def _end_turn(self, agent) -> None:
        """End ``agent``'s turn on the board: a stream sends the token back, the lantern
        reached wins, ``BOARD_MOVES`` moves without a winner is a draw, and otherwise the
        other player is told it is their turn."""
        world = self.world
        board = self.board
        if board.steps == 0:
            return
        board.steps = 0
        board.moves += 1
        if board.token in BOARD_STREAMS:
            board.token = BOARD_STREAMS[board.token]
            world._event(agent, f"the token fell in the stream: back to stone {board.token}")
        players = [world.agents[p] for p in board.players if p in world.agents]
        if board.token == BOARD_GOAL:
            board.over, board.winner = True, agent.name
            world._event(agent, "you lit the lantern: you won!")
            for other in players:
                if other is not agent:
                    other.events.append(f"{world._what(other, agent.id)} lit the lantern and won")
            self.games.append({"game": "board", "tick": world.tick, "winner": agent.name, "moves": board.moves})
            return
        if board.moves >= BOARD_MOVES:
            board.over = True
            for other in players:
                other.events.append("the game of Lantern Path is a draw")
            self.games.append({"game": "board", "tick": world.tick, "winner": "", "moves": board.moves})
            return
        board.turn = 1 - board.players.index(agent.id)        # with one player: whoever plays next
        if len(board.players) == 2:
            other = world.agents.get(board.players[board.turn])
            if other is not None:
                other.events.append(f"{world._what(other, agent.id)} moved the token to stone {board.token}: "
                                    "your turn")

    def _board_on(self) -> None:
        board = self.board
        if board is None or board.steps == 0 or board.over:
            return
        if self.world.tick - board.last_play >= 1:            # a tick without a step ends the turn
            mover = self.world.agents.get(board.players[board.turn]) if board.players else None
            if mover is not None:
                self._end_turn(mover)
            else:
                board.steps = 0

    # -------------------------------------------------------------- cooking --
    def cook(self, agent, target: Optional[str]) -> None:
        """``cook`` on the stove ``target`` (default: a stove within reach): what is on it
        that can be eaten or cooked starts cooking, ready in ``COOK_SECONDS``. Refused when it
        is already cooking or there is nothing on it."""
        world = self.world
        if target is None:
            stove = next((f for f in world.furniture.values()
                          if f.stove and world._within_reach(agent, "furniture", f)), None)
            if stove is None:
                world._event(agent, "there is no stove within reach")
                return
        else:
            kind, obj = world.resolve(agent, target)
            if kind != "furniture" or not obj.stove:
                world._event(agent, f"you cannot cook with the {getattr(obj, 'kind', kind)}" if kind
                             else "you reach for nothing")
                return
            stove = obj
            if not world._within_reach(agent, "furniture", stove):
                world._event(agent, "it is too far to reach")
                return
        if stove.id in self.cooking:
            world._event(agent, "something is already cooking")
            return
        food = [t for t in world.things.values() if t.on == stove.id and t.kind != "meal"
                and (t.food > 0 or t.ingredient > 0)]
        if not food:
            world._event(agent, "there is nothing on the stove to cook")
            return
        self.cooking[stove.id] = Cooking(stove.id, agent.id, [t.id for t in food],
                                         world.tick + int(round(COOK_SECONDS / TICK_SECONDS)))
        names = " and ".join(f"the {t.kind}" for t in food)
        world._event(agent, f"you started cooking {names}")
        self._log(agent, "cook", ",".join(t.id for t in food), names)

    def _cook_on(self) -> None:
        """One tick of every stove cooking: it sizzles, and when it is ready the ingredients
        still on it become one meal there (more energy than they would give raw), the cook is
        told if near, and the meal is logged."""
        from .world import Thing

        world = self.world
        for stove_id, cooking in list(self.cooking.items()):
            stove = world.furniture[stove_id]
            cx, cy = stove.center
            world._noises.append(_noise("sizzle", cx, cy, 0.2, stove_id))
            if world.tick < cooking.ready:
                continue
            del self.cooking[stove_id]
            energy, kinds = 0.0, []
            for thing_id in cooking.ingredients:
                thing = world.things.get(thing_id)
                if thing is None or thing.on != stove_id:
                    continue
                energy += max(thing.food, thing.ingredient)
                kinds.append(thing.kind)
                del world.things[thing_id]
            if not kinds:
                continue
            self._meals += 1
            meal_id = "meal" if "meal" not in world.things else f"meal{self._meals}"
            meal = Thing(meal_id, "meal", cx, cy, stove.surface or stove.top, 0.2, (0.85, 0.6, 0.3), stove_id,
                         food=round(min(1.0, 0.1 + 1.4 * energy), 4))
            world.things[meal_id] = meal
            world.put_on(meal, stove, (cx, cy))
            world._noises.append(_noise("ding", cx, cy, 0.5))
            cook = world.agents.get(cooking.cook)
            if cook is not None and math.hypot(cook.x - cx, cook.y - cy) < 6.0:
                cook.events.append("the meal is ready")
            self.games.append({"game": "cook", "tick": world.tick, "cook": cook.name if cook else "",
                               "ingredients": kinds, "food": meal.food})

    # ---------------------------------------------------------------- touch --
    def touch(self, agent, kind: str, obj) -> bool:
        """``touch`` on an activity's thing: the television's button, the radio's switch,
        the stove, the tablet (``video_call.Calls.touched``). True if it was one of them."""
        world = self.world
        if kind == "furniture" and obj.id in self.screens:
            p = self.screens[obj.id]
            if obj.id in self.shares:
                world._event(agent, f"the television shows {self.shares[obj.id].who}'s screen")
            elif p.item:
                self.control("toggle", p.id, who=agent)
                world._event(agent, f"you pressed the television's button: {'playing' if p.playing else 'paused'}")
            elif self.control("play", p.id, who=agent)["ok"]:
                world._event(agent, f"you turned on the television: {p.title}")
            else:
                world._event(agent, "the television shows nothing")
            return True
        if kind == "thing" and obj.id in self.radios:
            p = self.radios[obj.id]
            if p.item and p.playing:
                self.control("pause", p.id, who=agent)
                world._event(agent, "the radio turned off")
            elif self.control("resume" if p.item else "play", p.id, who=agent)["ok"]:
                world._event(agent, f"the radio turned on: {p.title}")
            else:
                world._event(agent, "the radio hisses: there is no music")
            return True
        if kind == "thing" and obj.id in self.computers:
            c = self.computers[obj.id]
            if c.on and c.user == agent.id:
                world._event(agent, "you touched the computer's keys")
            else:
                self.computer_open(agent, obj, True)
            return True
        if kind == "thing" and obj.kind == TABLET:
            self.calls.touched(agent)                  # it rings, if nothing is on (video_call.py)
            return True
        if kind == "furniture" and obj.stove:
            if obj.id in self.cooking:
                if agent.needs is not None:
                    agent.needs.hurt(0.4)
                world._event(agent, "you burned your hand on the stove")
            else:
                world._event(agent, "the stove is cold")
            return True
        return False

    # ------------------------------------------------------------ its computer --
    def is_computer(self, thing) -> bool:
        """Whether ``thing`` is a computer."""
        return getattr(thing, "id", None) in self.computers

    def computer_open(self, agent, thing, opening: bool) -> None:
        """``open``/``close`` (and ``touch``) on a computer: on for one body sitting at its
        desk, off again (``World._open_close``)."""
        world = self.world
        c = self.computers[thing.id]
        if world._refuse_reach(agent, "thing", thing):
            return
        user = world.agents.get(c.user) if c.user else None
        if not opening:
            if not c.on:
                world._event(agent, "the computer is already closed")
            elif user is not None and user is not agent:
                world._event(agent, f"{world._what(agent, user.id)} is using the computer")
            else:
                self._close(c, "you closed the computer")
            return
        if c.on and c.user == agent.id:
            world._event(agent, "the computer is already open")
            return
        if c.on and user is not None and user is not agent:
            world._event(agent, f"{world._what(agent, user.id)} is using the computer")
            return
        desk = world.furniture.get(thing.on) if thing.on else None
        if desk is None or agent.seat != desk.id or agent.posture != "sitting":
            where = f"at the {desk.kind}" if desk is not None else "at it"
            world._event(agent, f"sit {where} to use the computer")
            return
        c.on, c.user = True, agent.id
        c.title, c.url, c.screens, c.screen, c.seconds, c.digest, c.shown = "", "", [], 1, 0.0, "", 0
        world._event(agent, "you opened the computer: its screen lit up")
        world._noises.append(_noise("click", thing.x, thing.y, 0.1, thing.id))
        self._log(agent, "computer", thing.id, "open")

    def show(self, agent, page) -> bool:
        """``Action.page``: put a page its look-up brought back on the screen of the
        computer it sits at (True if shown). Anything but an open computer of its own, or
        a page that is not ``{"title", "text", "url"}`` text, is refused with an event."""
        world = self.world
        if not isinstance(page, dict):
            world._event(agent, "your computer cannot show that")
            return False
        values = {}
        for key, limit in PAGE_LIMITS.items():
            value = page.get(key, "")
            if value is None:
                value = ""
            if not isinstance(value, str):
                world._event(agent, "your computer cannot show that")
                return False
            values[key] = value[:limit]
        c = next((c for c in self.computers.values() if c.on and c.user == agent.id), None)
        if c is None:
            world._event(agent, "your computer is not open: sit at the desk and open it first")
            return False
        digest = hashlib.sha256(json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()
        if digest == c.digest:
            return True                                  # the same page again: it stays where it is
        c.title, c.url = " ".join(values["title"].split()), values["url"].strip()
        c.screens, c.screen, c.seconds, c.digest = screens_of(values["text"]), 1, 0.0, digest
        c.shown += 1
        world._event(agent, f"your computer shows {c.title or c.url or 'a page'}")
        self._log(agent, "computer", c.url, c.title)
        return True

    def _close(self, c: Computer, text: Optional[str]) -> None:
        agent = self.world.agents.get(c.user) if c.user else None
        if agent is not None and text:
            self.world._event(agent, text)
        if agent is not None:
            self._log(agent, "computer", c.id, "closed")
        c.on, c.user = False, ""
        c.title, c.url, c.screens, c.screen, c.seconds, c.digest = "", "", [], 1, 0.0, ""

    def _computers_on(self) -> None:
        """An open computer closes when its user leaves the desk (or the world, or falls
        asleep); its pages turn at reading pace, and stay on the last."""
        world = self.world
        for c in self.computers.values():
            if not c.on:
                continue
            thing = world.things.get(c.id)
            agent = world.agents.get(c.user)
            if thing is None or agent is None or not agent.present or agent.asleep \
                    or agent.seat != thing.on or agent.posture != "sitting":
                self._close(c, "the computer closed: you left the desk")
                continue
            if c.screens and c.screen < len(c.screens):
                c.seconds += TICK_SECONDS
                words = len(c.screens[c.screen - 1].split())
                if c.seconds >= max(MIN_PAGE_SECONDS, words / WORDS_PER_MINUTE * 60.0):
                    c.screen += 1
                    c.seconds = 0.0

    # --------------------------------------------------------------- people --
    def person_screen(self, agent, op: str) -> None:
        """A person's routine step: put a film on in the living room (``play``), or turn
        off the one they put on if no being or visitor is in the room (``stop``)."""
        world = self.world
        for p in self.screens.values():
            if p.id in self.shares:
                continue                                # someone shares a screen there: left as it is
            if op == "play" and not (p.item and p.playing):
                if self.control("play", p.id, who=agent)["ok"]:
                    world._say(agent, f"Let's put a film on: {p.title}.")
            elif op == "stop" and p.item and p.started_by == agent.id:
                zone = world.place.zone_at(*world.furniture[p.id].center)
                others = [a for a in world.agents.values() if a is not agent and a.present and not a.asleep
                          and a.kind in ("being", "visitor") and world.place.zone_at(a.x, a.y) == zone]
                if not others:
                    self.control("stop", p.id, who=agent)
