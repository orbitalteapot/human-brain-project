"""The large house's pastimes, with the being's own verbs: instruments that sound, and its
exploring, logged (``docs/houses.md``, "The large house").

* **The piano** (``piano``, the library's music corner) sounds a note when it is played or
  touched within reach: ``play`` / ``touch`` ``piano`` plays the next note of a C major scale,
  ``piano:<note>`` (``C4`` .. ``B5``) that note. The note is a sound in the world's audio, as
  the radio's music is: a ``piano`` noise at the piano, heard by everyone in earshot as
  ``Sound("piano")`` (walls and doors soften it), and the player is told which note.
* **The drum** (``drum``, the playroom) the same, louder: ``Sound("drum")``.
* **Toys and drawing.** ``play`` ``blocks`` within reach stacks a block on its tower (it
  topples at ``TOWER``, with a crash); ``play`` ``puzzle`` fits a piece (``PIECES`` make the
  picture; played again, it is taken apart); ``play`` ``cards`` draws a card for it and for
  everyone else within ``NEAR``, the highest winning; holding the ``crayons``, ``play`` or
  ``touch`` ``paper`` draws on it. What they are now is in ``Seen.state``: ``tower``,
  ``pieces``, ``marks``.
* **The garden.** Holding the watering can, ``touch`` a tap or the rain barrel (furniture
  that gives water) fills it, and ``touch`` a flower bed, the vegetable patch or a plant
  waters it (``WATERINGS`` from a full can). Holding the bird seed, ``touch`` the bird feeder
  fills it; it empties over ``FEEDER_DAYS`` days, and while it has seed birds come to it by
  day, heard as ``birdsong``. ``play`` ``swing`` swings (a creak), ``play`` ``sandbox`` builds
  a sand castle (a snowball when snow lies), ``play`` ``sledge`` rides it over the snow, and
  ``play`` the ``football`` on the lawn kicks it, as the ball is kicked. Under snow the
  sandbox's snow makes a snowman, a ball at a time (``SNOWMAN`` of them; it melts when the
  snow goes: ``Seen.state`` ``snowman``). The beds and the patch follow the year
  (``Seen.state`` ``season``: under snow, bare, growing, in flower, ripe; ``watered`` today or
  not) and grow when they are watered (``grow_days``): in the growing months (April to
  October, no snow) each day one was watered it grows ``GROW`` (``growth``, 0 to 1), and one
  left dry ``THIRSTY_DAYS`` days or more wilts (``wilting``), losing ``WILT`` a day. The
  vegetable patch's carrots (``CROP``) are picked when grown: picking them off the patch
  takes its growth back to nothing, and when it has grown again (watered over days) a new
  crop is on it (``carrots``: ``ready`` or ``growing``). The post comes each morning at
  ``POST_HOUR``: a letter taken out of the mailbox is back in it.
* **The library's bookcases** hold the owner's books past the study shelf's, ``CASE_BOOKS``
  to a case: read, carried and put back like any book.
* **Exploring.** The first time a being comes into a room, and every time it opens a
  container (a box with a lid, a cupboard, a drawer, the toy chest, the mailbox), the
  household's log notes it, as their other life events (``world.household_life``):
  ``explored`` (the room) and ``found`` (the container, ``what`` it is and the kinds of ``things`` in it). ``visited``
  says, per being, which rooms and containers it has been in.

The realistic world's ``scripts/pastimes.gd`` is this module's twin.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set

#: The piano's notes, in order (a played piano with no note named plays the next one).
NOTES = ("C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5", "D5", "E5", "F5", "G5", "A5", "B5")
#: How loud each instrument is at itself (a voice is 1.0).
LOUDNESS = {"piano": 0.6, "drum": 0.9}
TOWER = 8                   # blocks: the tower topples at this height
PIECES = 24                 # the puzzle's pieces
NEAR = 2.5                  # metres: who plays cards with it
MARKS = 40                  # a sheet of paper holds this many marks
WATERINGS = 3               # a full watering can waters this many beds
FEEDER_DAYS = 4             # a filled bird feeder is empty after this many days
POST_HOUR = 9.0             # the post comes
BIRDSONG_TICKS = 150        # birds at the feeder sing this often (30 s)
PLANTS = ("flower bed", "vegetable patch", "plant")
CASE_BOOKS = 12             # the owner's books on each of the library's bookcases
CARD_NAMES = ("ace", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "jack", "queen",
              "king")
SNOWMAN = 3                 # snowballs: a snowman made in the sandbox's snow
BEDS = ("flower bed", "vegetable patch")    # the garden's beds, which grow when watered
GROW = 0.25                 # a bed watered on a day grows this much (from nothing, grown in 4)
THIRSTY_DAYS = 2            # a bed not watered for this many days wilts
WILT = 0.1                  # and loses this much growth each day it stays dry
START_GROWTH = 1.0          # the garden is tended when the house begins
GROWING_MONTHS = (4, 5, 6, 7, 8, 9, 10)
CROP = "carrots"            # the vegetable patch's crop, picked when grown


def season_of(kind: str, month: int, snow: bool) -> str:
    """What a flower bed or the vegetable patch is in ``month`` (1-12): under snow, bare,
    growing, in flower, or (the patch) ripe."""
    if snow:
        return "under snow"
    if month in (11, 12, 1, 2, 3):
        return "bare"
    if kind == "vegetable patch":
        return "ripe" if month in (8, 9) else ("growing" if month in (4, 5, 6, 7) else "bare")
    return "in flower" if month in (5, 6, 7, 8) else "growing"


class Pastimes:
    """The pastimes of one ``World`` (see the module)."""

    def __init__(self, world):
        self.world = world
        self.next_note: Dict[str, int] = {}
        self.visited: Dict[str, Dict[str, Set[str]]] = {}
        self.played: List[Dict[str, object]] = []
        self.counts: Dict[str, int] = {}             # tower, pieces, marks, castles, by thing id
        self.can: Dict[str, int] = {}                # a watering can's waterings left
        self.watered: Dict[str, int] = {}            # a bed's last day watered
        self.feeder: Dict[str, float] = {}           # a bird feeder: the seconds it was filled at
        self.swinging: Dict[str, int] = {}           # a swing: the tick it swings until
        self.snowmen: Dict[str, int] = {}            # a sandbox: the snowballs of its snowman
        self.growth: Dict[str, float] = {}           # a bed: how grown, 0..1 (``START_GROWTH`` unset)
        self.crops: Dict[str, int] = {}              # a patch: the crops picked from it
        self.first_day: Optional[int] = None         # a bed never watered is dry from the first day ticked
        self.grew_day: Optional[int] = None          # the day the beds last grew (``grow_days``)
        self.post_day = 0
        self.last_at: Dict[str, tuple] = {}          # where each being was last tick
        self.shelve_more()

    def shelve_more(self) -> List[str]:
        """The owner's books past the study shelf's (``activities.SHELF_BOOKS``) on the
        library's bookcases, ``CASE_BOOKS`` to a case, as the study shelf holds its own; their
        ids."""
        from .activities import SHELF_BOOKS
        from .world import Thing

        world = self.world
        library = getattr(world.activities, "library", None) if world.activities is not None else None
        cases = [f for f in world.place.furniture if f.kind == "bookcase"]
        if library is None or not cases:
            return []
        books = library.of_kind("book")[SHELF_BOOKS:SHELF_BOOKS + CASE_BOOKS * len(cases)]
        placed = []
        for index, item in enumerate(books):
            case = cases[index // CASE_BOOKS]
            x0, y0, x1, y1, top = case.boxes[0]
            k = index % CASE_BOOKS
            along_y = (y1 - y0) >= (x1 - x0)
            share = 0.1 + 0.8 * (k + 0.5) / CASE_BOOKS
            x = 0.5 * (x0 + x1) if along_y else x0 + share * (x1 - x0)
            y = y0 + share * (y1 - y0) if along_y else 0.5 * (y0 + y1)
            hue = (int(item.id.split("-")[-1], 16) % 1000) / 1000.0 if "-" in item.id else 0.5
            if item.id not in world.things:
                world.things[item.id] = Thing(item.id, "book", x, y, case.surface or top, 0.22,
                                              (0.3 + 0.5 * hue, 0.25 + 0.3 * (1.0 - hue), 0.3), case.id,
                                              title=item.title, home=case.id)
            placed.append(item.id)
        return placed

    # ------------------------------------------------------------ instruments --
    def instrument(self, target: Optional[str]):
        """(furniture, note or "") for a target that names an instrument, else (None, "")."""
        if not target:
            return None, ""
        head, _, note = target.partition(":")
        furn = self.world.furniture.get(head)
        if furn is None or furn.kind not in LOUDNESS:
            return None, ""
        return furn, note

    def sound(self, agent, furn, note: str = "") -> bool:
        """Sound ``furn`` (an instrument) for ``agent`` within reach of it: its noise travels,
        the player is told what it played. False when it is too far."""
        world = self.world
        if world._refuse_reach(agent, "furniture", furn):
            return True
        if furn.kind == "piano":
            if note not in NOTES:
                index = self.next_note.get(furn.id, 0)
                note = NOTES[index % len(NOTES)]
                self.next_note[furn.id] = index + 1
            text = f"you played {note} on the piano"
        else:
            note = ""
            text = "you beat the drum: boom"
        from .world import Noise

        x, y = furn.center
        world._noises.append(Noise(furn.kind, x, y, LOUDNESS[furn.kind], furn.id))
        world._event(agent, text)
        self.played.append({"tick": world.tick, "by": agent.name, "instrument": furn.id, "note": note})
        del self.played[:-50]
        return True

    def play(self, agent, target: Optional[str]) -> bool:
        """``play`` on an instrument, a toy, the paper, the swing, the sandbox or the sledge;
        True when it was one of them."""
        furn, note = self.instrument(target)
        if furn is not None:
            return self.sound(agent, furn, note)
        kind, obj = self.world.resolve(agent, target) if target else (None, None)
        what = getattr(obj, "kind", "")
        if kind == "thing" and what == "football" and not obj.held_by and self.world.activities is not None:
            if not self.world._refuse_reach(agent, kind, obj):
                self.world.activities._kick(agent, obj)       # kicked as the ball is
            return True
        if kind == "thing" and what in ("blocks", "puzzle", "cards", "paper", "sledge"):
            if self.world._refuse_reach(agent, kind, obj):
                return True
            getattr(self, "_" + what)(agent, obj)
            return True
        if kind == "furniture" and what in ("swing", "sandbox"):
            if self.world._refuse_reach(agent, kind, obj):
                return True
            getattr(self, "_" + what)(agent, obj)
            return True
        return False

    def touch(self, agent, kind: str, obj) -> bool:
        """``touch`` on an instrument, the paper with a crayon in hand, a tap or a bed with the
        watering can, the bird feeder with the seed; True when it was one of them."""
        if kind == "furniture" and obj.kind in LOUDNESS:
            return self.sound(agent, obj)
        held = self.world.things.get(agent.holding) if agent.holding else None
        if held is None:
            return False
        if kind == "thing" and obj.kind == "paper" and held.kind == "crayons":
            self._paper(agent, obj)
            return True
        if held.kind == "watering can" and (kind == "furniture" and obj.drink):
            self.can[held.id] = WATERINGS
            self.world._event(agent, f"you filled the watering can at the {obj.kind}")
            self._noise("water", obj.center, 0.3, obj.id)
            return True
        if held.kind == "watering can" and obj.kind in PLANTS:
            if self.can.get(held.id, 0) <= 0:
                self.world._event(agent, "the watering can is empty")
                return True
            self.can[held.id] -= 1
            self.watered[obj.id] = self.world.day
            self.world._event(agent, f"you watered the {obj.kind}")
            self._noise("water", self._where(obj), 0.2, obj.id)
            return True
        if held.kind == "bird seed" and kind == "furniture" and obj.kind == "bird feeder":
            self.feeder[obj.id] = self.world.seconds
            self.world._event(agent, "you filled the bird feeder with seed")
            return True
        return False

    # ------------------------------------------------------------ toys --
    def _where(self, obj):
        return obj.center if hasattr(obj, "center") else (obj.x, obj.y)

    def _noise(self, kind: str, at, loudness: float, source: str) -> None:
        from .world import Noise

        self.world._noises.append(Noise(kind, at[0], at[1], loudness, source))

    def _count(self, thing_id: str, step: int) -> int:
        self.counts[thing_id] = self.counts.get(thing_id, 0) + step
        return self.counts[thing_id]

    def _blocks(self, agent, obj) -> None:
        """A block more on the tower; at ``TOWER`` it topples."""
        height = self._count(obj.id, 1)
        if height >= TOWER:
            self.counts[obj.id] = 0
            self.world._event(agent, "the tower of blocks fell down")
            self._noise("crash", self._where(obj), 0.5, obj.id)
            return
        self.world._event(agent, f"you put a block on the tower: {height} high")
        self._noise("click", self._where(obj), 0.1, obj.id)

    def _puzzle(self, agent, obj) -> None:
        """A piece fitted; the whole picture done, played again: taken apart."""
        pieces = self.counts.get(obj.id, 0)
        if pieces >= PIECES:
            self.counts[obj.id] = 0
            self.world._event(agent, "you took the puzzle apart")
            return
        pieces = self._count(obj.id, 1)
        if pieces == PIECES:
            self.world._event(agent, "you fitted the last piece: the puzzle is done, a red house by a lake")
        else:
            self.world._event(agent, f"you fitted a piece of the puzzle: {pieces} of {PIECES}")

    def _cards(self, agent, obj) -> None:
        """A card for it and for each other body within ``NEAR``; the highest wins."""
        world = self.world
        players = [agent] + sorted((a for a in world.agents.values() if a is not agent and a.present
                                    and not a.asleep and _distance(a, agent) <= NEAR), key=lambda a: a.id)
        turn = self._count(obj.id, 1)
        drawn = [(player, (turn * 7 + 5 * index + len(player.name)) % 13 + 1) for index, player in enumerate(players)]
        if len(drawn) == 1:
            world._event(agent, f"you laid out a card: the {CARD_NAMES[drawn[0][1] - 1]}")
            return
        best = max(value for _, value in drawn)
        for player, value in drawn:
            others = ", ".join(f"{world._what(player, p.id)} the {CARD_NAMES[v - 1]}" for p, v in drawn if p is not player)
            result = "you win" if value == best and sum(v == best for _, v in drawn) == 1 else (
                "a draw" if value == best else "you lose")
            world._event(player, f"you drew the {CARD_NAMES[value - 1]}, {others}: {result}")

    def _paper(self, agent, obj) -> None:
        """A mark drawn on the paper, with the crayons in hand."""
        held = self.world.things.get(agent.holding) if agent.holding else None
        if held is None or held.kind != "crayons":
            self.world._event(agent, "you need the crayons to draw")
            return
        marks = min(self._count(obj.id, 1), MARKS)
        self.counts[obj.id] = marks
        self.world._event(agent, f"you drew on the paper: {marks} mark{'s' if marks != 1 else ''}")

    def _sledge(self, agent, obj) -> None:
        if self.world.snow_cm() < 2.0:
            self.world._event(agent, "there is no snow for the sledge")
            return
        self.world._event(agent, "you rode the sledge across the snow")
        self._noise("swish", self._where(obj), 0.2, obj.id)

    def _swing(self, agent, obj) -> None:
        self.swinging[obj.id] = self.world.tick + 50
        self.world._event(agent, "you swung on the swing")
        self._noise("creak", obj.center, 0.25, obj.id)

    def _sandbox(self, agent, obj) -> None:
        """A sand castle built in the sandbox; under snow, a snowball more on its snowman."""
        if self.world.snow_cm() >= 2.0:
            balls = self.snowmen.get(obj.id, 0)
            if balls >= SNOWMAN:
                self.world._event(agent, "the snowman is finished")
                return
            self.snowmen[obj.id] = balls + 1
            self.world._event(agent, ("you made a snowball in the snow", "you put a snowball on the first one",
                                      "you put a head on it: you built a snowman")[balls])
            return
        castles = self._count(obj.id, 1)
        self.world._event(agent, f"you built a sand castle: {castles} in the sandbox")

    # --------------------------------------------------------- the garden --
    def _month(self) -> int:
        date = self.world.date
        return date.month if date is not None else 7

    def furniture_state(self, furn) -> Dict[str, object]:
        """``Seen.state`` of a bed or the patch (the season, watered today, how grown, wilting;
        the patch's carrots ready to pick or growing), the bird feeder (its seed, birds at it), the
        swing (swinging), the sandbox (its castles, its snowman's snowballs)."""
        world = self.world
        if furn.kind in BEDS:
            state = {"season": season_of(furn.kind, self._month(), world.snow_cm() >= 2.0),
                     "watered": self.watered.get(furn.id) == world.day,
                     "growth": round(self.growth.get(furn.id, START_GROWTH), 2), "wilting": self.wilting(furn.id)}
            if furn.kind == "vegetable patch":
                state["carrots"] = "ready" if self.crop_on(furn.id) is not None else "growing"
            return state
        if furn.kind in PLANTS:
            return {"season": season_of(furn.kind, self._month(), world.snow_cm() >= 2.0),
                    "watered": self.watered.get(furn.id) == world.day}
        if furn.kind == "bird feeder":
            seed = self.seed_left(furn.id)
            return {"seed": round(seed, 2), "birds": 2 if seed > 0 and world.sun() > 0.3 else 0}
        if furn.kind == "swing":
            return {"swinging": world.tick <= self.swinging.get(furn.id, -1)}
        if furn.kind == "sandbox":
            return {"castles": self.counts.get(furn.id, 0), "snowman": self.snowmen.get(furn.id, 0)}
        return {}

    # ------------------------------------------------------------- growing --
    def growing(self) -> bool:
        """Whether the beds grow (and wilt) now: in the growing months, with no snow lying."""
        return self._month() in GROWING_MONTHS and self.world.snow_cm() < 2.0

    def wilting(self, bed: str) -> bool:
        """Whether a bed is wilting: in the growing months, not watered for ``THIRSTY_DAYS`` days."""
        first = self.world.day if self.first_day is None else self.first_day
        return self.growing() and self.world.day - self.watered.get(bed, first) >= THIRSTY_DAYS

    def grow_days(self) -> None:
        """Each day that has ended since the beds last grew: in the growing months, a bed watered that
        day grows ``GROW``, one dry for ``THIRSTY_DAYS`` days or more loses ``WILT``; a patch grown
        again with no crop on it has a new one (``_new_crop``)."""
        world = self.world
        today = world.day
        if self.grew_day == today:
            return                                         # each tick but the first of a day: nothing
        if self.grew_day is None:
            self.grew_day = self.first_day = today
        if today - self.grew_day > 366:
            self.grew_day = today - 366                    # a jump of years: the last one's days
        while self.grew_day < today:
            day = self.grew_day
            self.grew_day += 1
            if not self.growing():
                continue
            for furn in world.place.furniture:
                if furn.kind not in BEDS:
                    continue
                grown = self.growth.get(furn.id, START_GROWTH)
                last = self.watered.get(furn.id, self.first_day)
                if last == day:
                    grown = min(1.0, grown + GROW)
                elif day - last >= THIRSTY_DAYS:
                    grown = max(0.0, grown - WILT)
                self.growth[furn.id] = round(grown, 3)
                if furn.kind == "vegetable patch" and grown >= 1.0 and self.crop_on(furn.id) is None:
                    self._new_crop(furn.id)

    def crop_on(self, patch: str):
        """The crop lying on a vegetable patch (its carrots), or None."""
        return next((t for t in self.world.things.values() if t.kind == CROP and t.on == patch and not t.held_by), None)

    def picked(self, agent, thing, was_on: Optional[str]) -> None:
        """``thing`` was picked up from where it lay (``was_on``): a crop off its patch is a harvest,
        and the patch grows again from nothing."""
        furn = self.world.furniture.get(was_on or "")
        if thing.kind == CROP and furn is not None and furn.kind == "vegetable patch":
            self.growth[furn.id] = 0.0
            self.crops[furn.id] = self.crops.get(furn.id, 0) + 1

    def _new_crop(self, patch: str) -> None:
        """A new crop on the patch, as the house's first one was (its spec), under a name of its own
        while the last one is still about."""
        import dataclasses

        from .world import Thing

        world = self.world
        spec = next((t for t in world.place.things if t.kind == CROP), None)
        if spec is None:
            return
        name, n = spec.id, 1
        while name in world.things:
            n += 1
            name = f"{spec.id}_{n}"
        world.things[name] = Thing.from_spec(dataclasses.replace(spec, id=name, on=patch), 0.0)
        world.move_thing(name, patch)

    def thing_state(self, thing) -> Dict[str, object]:
        """``Seen.state`` of the blocks (``tower``), the puzzle (``pieces``), the paper
        (``marks``), a watering can (``full``)."""
        key = {"blocks": "tower", "puzzle": "pieces", "paper": "marks"}.get(thing.kind)
        if key is not None:
            return {key: self.counts.get(thing.id, 0)}
        if thing.kind == "watering can":
            return {"full": self.can.get(thing.id, 0) > 0}
        return {}

    def seed_left(self, feeder: str) -> float:
        """How full a bird feeder is (1 just filled, 0 empty after ``FEEDER_DAYS``)."""
        filled = self.feeder.get(feeder)
        if filled is None:
            return 0.0
        return max(0.0, 1.0 - (self.world.seconds - filled) / (FEEDER_DAYS * 86400.0))

    def _garden(self) -> None:
        """The post each morning; birdsong at a filled feeder by day."""
        world = self.world
        if world.clock >= POST_HOUR and self.post_day != world.day:
            self.post_day = world.day
            letter = world.things.get("letter")
            if letter is not None and "mailbox" in world.furniture and letter.on != "mailbox" and not letter.held_by:
                world.move_thing("letter", "mailbox")
        if world.tick % BIRDSONG_TICKS == 0:
            for fid, _ in self.feeder.items():
                furn = world.furniture.get(fid)
                if furn is not None and self.seed_left(fid) > 0 and world.sun() > 0.3:
                    self._noise("birdsong", furn.center, 0.3, fid)

    # ------------------------------------------------------------- exploring --
    def _seen(self, agent) -> Dict[str, Set[str]]:
        return self.visited.setdefault(agent.name, {"rooms": set(), "containers": set()})

    def tick(self) -> None:
        """Each tick: a being's first time in a room is noted; the post and the birds; the beds grow
        each day (``grow_days``); a snowman melts when the snow is gone."""
        world = self.world
        self._garden()
        self.grow_days()
        if self.snowmen and world.snow_cm() < 2.0:
            self.snowmen.clear()
        for agent in world.agents.values():
            if agent.kind != "being" or not agent.present:
                continue
            where = (agent.x, agent.y)
            if self.last_at.get(agent.id) == where:
                continue                              # it has not moved
            self.last_at[agent.id] = where
            room = world.place.zone_at(agent.x, agent.y)
            rooms = self._seen(agent)["rooms"]
            if room != "away" and room not in rooms:
                rooms.add(room)
                self._note("explored", being=agent.name, room=room, rooms=len(rooms))

    def opened(self, agent, obj) -> None:
        """A being opened a container (a thing with a lid, or furniture that opens): what
        was in it is noted."""
        if agent.kind != "being":
            return
        world = self.world
        inside = sorted(t.kind for t in world.things.values() if t.on == obj.id and not t.held_by)
        containers = self._seen(agent)["containers"]
        first = obj.id not in containers
        containers.add(obj.id)
        where = obj.center if hasattr(obj, "center") else (obj.x, obj.y)
        self._note("found", being=agent.name, container=obj.id, what=obj.kind, things=inside, first=first,
                   room=world.place.zone_at(*where))

    def _note(self, event: str, **fields) -> None:
        from . import household_life

        household_life.note(self.world, event, **fields)

    def snapshot(self) -> Dict[str, object]:
        """What has been played lately, the toys' and the garden's state (the beds' growth, the
        crops picked, the snowmen), and where each being has been."""
        return {"played": list(self.played[-10:]), "counts": dict(self.counts), "watered": dict(self.watered),
                "growth": dict(self.growth), "crops": dict(self.crops), "snowmen": dict(self.snowmen),
                "feeders": {fid: round(self.seed_left(fid), 3) for fid in self.feeder},
                "visited": {name: {k: sorted(v) for k, v in seen.items()} for name, seen in self.visited.items()}}


def _distance(a, b) -> float:
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5
