"""The household's life with the young one: what it cannot know by itself, things told by
name, and time at the hall mirror (``docs/people.md``, "A life that asks of it").

The owner's decision: give it a life that *uses* its sense of itself, and never train it on
what the research battery checks. What the household does here is ordinary family life; the
words are the household file's (``world/household.json``, its ``life`` section), which both
worlds read (the realistic world's ``household_life.gd`` is this module's twin).

**What it cannot know alone, so that asking pays.** Three kinds of knowledge are someone
else's, and only theirs:

==============  ==========================================================================
dinner          what is planned for dinner and when: only the cook (Nora) knows; asked, the
                others say whom to ask ("Nora is cooking tonight. Ask Nora."). The answer
                helps it be in the kitchen when the meal is ready, and eat.
what happened   each of them sees one small thing a day in a room of theirs (Marit and Tobias
                the garden, Ingrid the kitchen, Nora the study): it is theirs to tell. Asked
                "What happened in the garden?", who was there says; the others say who was.
where           where someone put something while it was elsewhere: their beliefs answer, as
                they always did (``world/minds.py``); a put it could not see is logged.
==============  ==========================================================================

Its question reaches them as any line does, and they answer as they answer anything: the
templates from here (``answer``), or a model playing one of them from what its person knows
(``known``, in each perception the person-runner puts in its prompt). Every question it asks
one of them is logged with whether they knew (``asked``), so the household's log says how
often it asked the right person; how sure it was when it asked is in the research record
(``brain/research/asking.py``).

**Told by name.** Once a day each of them, near it (the same room, ``near`` metres), free (no
conversation going, nothing still to say, ``quiet_seconds`` since they last spoke with it,
greeted already) and in the household's ``normal`` mode, tells it something of their own
life, naming themselves ("I'm Ingrid, and here's my news: my niece sent me a postcard from
Bergen."). On a later day someone *else* asks who told it ("Someone told you about the
postcard. Who was it?"), takes its next line as its answer (within ``listen_seconds``),
and says who it was ("Yes! It was Ingrid.", "No, it was Ingrid.", or, with no answer, "It
was Ingrid. Never mind."). Children learn the sources of what they know this way. None of
it is the attribution test's: ``tests/test_household_life.py`` checks that no fact,
question or phrase shares a content word or a three-word run with the battery's items.

**The hall mirror.** On mirror days (``every`` days from day ``first``), once, between
``from`` and ``until``, Tobias, near it and free, calls it to the hall mirror ("Come and
look in the mirror with me!"), walks there, waits a little for it to come, waves at his
reflection, points into the mirror, makes faces (a gesture, ``face``, seen for two seconds:
his head, never his hands at his face), says it is there beside him if it came, and goes
back to what he was doing. He never marks it, never touches it, never covers the mirror and
never speaks of its face or anything on it: what the mirror mark test does and checks
(``protocols/mirror-mark.toml``, ``brain/eval/embodied.py``) stays the test's alone.

**Its log.** Every one of these is a household event, kept by the world beside the modes'
(the last ``KEEP``) and reported with the household's status as ``life`` (``summary``: the
counts, and the last 50 events), as the modes' events are: ``told``, ``asked_who`` (with
``right``: true, false, or null for no answer), ``asked`` (a question it put to one of
them: ``topic`` dinner, news, where or other; ``knew``), ``news``, ``put`` (something put
away where it could not see), ``mirror`` and ``mirror_end`` (whether it came). None of it
happens during a scenario, in any mode but ``normal``, or to a person whose model has a
goal under way. It is kept in the world's memory, as the people's beliefs are: a world
started anew starts it anew (they tell their things again from the first).
"""

from __future__ import annotations

import math
import re
from collections import deque
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import household_days
from .api import TICK_SECONDS

#: The topics of a question it asks one of them, as the log names them.
TOPICS = ("dinner", "news", "where", "other")
#: How close to the mirror's standing spot it counts as having come to play (metres).
AT_MIRROR = 3.0
#: How long a pulled face shows (ticks: two seconds).
FACE_TICKS = 10
#: The household event kinds this module writes.
EVENTS = ("told", "asked_who", "asked", "news", "put", "mirror", "mirror_end")
#: How many of them a world keeps (the status shows the last 50), as it keeps the modes'.
KEEP = 500


# ------------------------------------------------------------------ the file's section --
def section(world) -> Dict[str, Any]:
    """The household file's ``life`` section in this world (empty: none of this)."""
    return dict((getattr(world, "household", None) or {}).get("life") or {})


@lru_cache(maxsize=128)
def _pattern(text: str) -> "re.Pattern[str]":
    return re.compile(text)


def _match(patterns: Sequence[str], text: str) -> Optional["re.Match[str]"]:
    for pattern in patterns or ():
        found = _pattern(str(pattern)).search(str(text or ""))
        if found is not None:
            return found
    return None


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


class Life:
    """What the household's life with it holds in one world: what has been told, by whom
    and on which day (``told``, in order), the next fact each person has to tell, what each
    did today (``done``), today's happening each saw (``news``), who is waiting for its
    answer to "who was it?" (``awaiting``), the mirror play under way, its events (the last
    ``KEEP``) and the counts the status reports."""

    def __init__(self) -> None:
        self.told: List[Dict[str, Any]] = []
        self.next_fact: Dict[str, int] = {}
        self.done: Dict[Tuple[str, str], int] = {}
        self.news: Dict[str, Dict[str, Any]] = {}
        self.awaiting: Dict[str, Dict[str, Any]] = {}
        self.mirror: Optional[Dict[str, Any]] = None
        self.events: deque = deque(maxlen=KEEP)
        self.counts: Dict[str, int] = {"told": 0, "asked_who": 0, "right": 0, "wrong": 0, "silent": 0,
                                       "asked": 0, "asked_knew": 0, "news": 0, "put": 0,
                                       "mirror": 0, "mirror_came": 0}


def of(world) -> Life:
    """The world's ``Life`` (made on first use)."""
    life = getattr(world, "household_life", None)
    if life is None:
        life = Life()
        world.household_life = life
    return life


def note(world, kind: str, **fields: Any) -> Dict[str, Any]:
    """Keep a household event of ``kind`` (the last ``KEEP``) and return it."""
    entry = {"tick": world.tick, "clock": round(world.clock, 4), "day": world.day, "kind": kind, **fields}
    of(world).events.append(entry)
    return entry


def summary(world) -> Dict[str, Any]:
    """The household's life with it, for the status (``household_control.status``'s
    ``life``): its ``counts`` (things told, "who was it?" asked: right, wrong, silent; its
    questions to them and how many went to someone who knew; happenings seen; puts it could
    not see; mirror plays and how many it came to) and its last 50 ``events``."""
    life = getattr(world, "household_life", None) or Life()
    return {"counts": dict(life.counts), "events": list(life.events)[-50:]}


# ------------------------------------------------------------------------- who is near --
def being_near(person, metres: float):
    """The being nearest ``person``, awake and present in the same room within ``metres``
    (ties by id), or None."""
    world, me = person.world, person.agent
    if not me.present or me.asleep:
        return None
    room = world.place.zone_at(me.x, me.y)
    best = None
    for other in world.agents.values():
        if other.kind != "being" or not other.present or other.asleep:
            continue
        distance = math.hypot(other.x - me.x, other.y - me.y)
        if distance > metres or world.place.zone_at(other.x, other.y) != room:
            continue
        if best is None or (distance, other.id) < best[0]:
            best = ((distance, other.id), other)
    return best[1] if best is not None else None


def may_begin(person, being, quiet_seconds: float) -> bool:
    """Whether ``person`` may begin something with ``being`` now: their day as usual (no
    scenario, the ``normal`` mode, no goal of a model's under way), a person who talks,
    nothing of theirs still to be said, no answer of its awaited and no mirror play under
    way, no conversation going with anyone, not resting from one with it, a line left in
    this minute, greeted it today, and ``quiet_seconds`` since they last spoke with it."""
    world = person.world
    if person.scripted or person.mode != "normal" or person.goal is not None or not person.character.talks:
        return False
    if person.replies or person._thinking or person._awaiting or person._holding_back():
        return False
    life = getattr(world, "household_life", None)
    if life is not None and (person.agent.name in life.awaiting
                             or (life.mirror is not None and life.mirror["person"] == person.agent.name)):
        return False                                  # still waiting for its answer, or at the mirror
    talk = person.conversations
    if talk.budget_left(world.tick) <= 0 or talk.open or being.id in talk.resting:
        return False
    if person.greeted.get(being.id) != world.day:
        return False
    return world.tick - person.conversing.get(being.id, -10 ** 9) >= int(round(quiet_seconds / TICK_SECONDS))


def _begin(person, being, line: str) -> None:
    """Say ``line`` to ``being`` as a conversation they begin (as a greeting is)."""
    world = person.world
    person._queue(line, soon=True)
    person.conversations.opened(world.tick, being.id)
    person.conversing[being.id] = world.tick


# ------------------------------------------------------------------------- each tick --
def tick(person) -> None:
    """``person``'s part of the household's life this tick: an answer they waited for that
    never came; today's happening, seen the first time today they are in its room; then, at
    most one a tick and each once a day, the mirror play, "who was it?" about something told
    on an earlier day, and something of their own told."""
    world = person.world
    spec = section(world)
    if not spec or not person.agent.present:
        return
    life = of(world)
    name = person.agent.name
    waiting = life.awaiting.get(name)
    if waiting is not None and world.tick > waiting["until"]:
        _settle(person, waiting, None)
    _witness(person, life, spec)
    play = life.mirror
    if play is not None and play["person"] == name and not any(
            tuple(s[:2]) == ("life", "mirror_end") for s in person.plan):
        _mirror_end(person, life, interrupted=True)      # a scenario, a mode or their day took them
    if person.scripted or person.mode != "normal":
        return
    quiet = float(spec.get("quiet_seconds", 30.0))
    mirror = dict(spec.get("mirror") or {})
    if mirror.get("who") == name and _mirror_due(person, life, mirror):
        being = being_near(person, float(mirror.get("near", 6.0)))
        if being is not None and may_begin(person, being, quiet):
            _mirror_begin(person, life, mirror, being)
            return
    being = being_near(person, float(spec.get("near", 4.0)))
    if being is None or not may_begin(person, being, quiet):
        return
    if life.done.get((name, "ask")) != world.day and ask_who(person, being):
        return
    if life.done.get((name, "tell")) != world.day:
        tell(person, being)


# ---------------------------------------------------------------------- told by name --
def tell(person, being) -> bool:
    """Tell ``being`` the next thing of ``person``'s own life, naming themselves; logged
    (``told``). False when they have told everything they have."""
    world = person.world
    spec = dict(section(world).get("told") or {})
    life = of(world)
    name = person.agent.name
    facts = list(dict(spec.get("facts") or {}).get(name) or [])
    life.done[(name, "tell")] = world.day
    index = life.next_fact.get(name, 0)
    if index >= len(facts):
        return False
    topic, fact = str(facts[index][0]), str(facts[index][1])
    life.next_fact[name] = index + 1
    intro = str(spec.get("intro", "I'm {teller}, and here's my news:")).format(teller=name)
    _begin(person, being, f"{intro} {fact}")
    key = f"{name}:{index}"
    life.told.append({"fact": key, "teller": name, "topic": topic, "day": world.day, "tick": world.tick,
                      "to": being.name, "asked": False})
    life.counts["told"] += 1
    note(world, "told", person=name, to=being.name, fact=key, topic=topic)
    return True


def ask_who(person, being) -> bool:
    """Ask ``being`` who told it the oldest thing someone *else* told it on an earlier day
    that nobody has asked about yet, and wait ``listen_seconds`` for its answer. False when
    there is nothing to ask."""
    world = person.world
    spec = section(world)
    told = dict(spec.get("told") or {})
    life = of(world)
    name = person.agent.name
    life.done[(name, "ask")] = world.day
    due = [t for t in life.told
           if not t["asked"] and t["day"] < world.day and t["teller"] != name and t["to"] == being.name]
    if not due:
        return False
    fact = due[0]
    fact["asked"] = True
    _begin(person, being, str(told.get("ask", "Someone told you about {topic}. Who was it?")).format(topic=fact["topic"]))
    listen = int(round(float(spec.get("listen_seconds", 30.0)) / TICK_SECONDS))
    life.awaiting[name] = {"being": being.id, "to": being.name, "teller": fact["teller"], "topic": fact["topic"],
                           "fact": fact["fact"], "asked": world.tick, "until": world.tick + listen}
    return True


def listen(person, speaker, text: str) -> bool:
    """A line ``person`` heard: when it is the being's answer to the "who was it?" they are
    waiting on (its next line after the question was said), they take it as the answer and
    say who it was; True then (the line is not answered otherwise)."""
    life = getattr(person.world, "household_life", None)
    waiting = life.awaiting.get(person.agent.name) if life is not None else None
    if waiting is None or speaker.id != waiting["being"] or person.world.tick <= waiting["asked"] + 1:
        return False
    _settle(person, waiting, str(text or ""))
    return True


def _settle(person, waiting: Dict[str, Any], answer: Optional[str]) -> None:
    """Say who it was, after its answer (``answer``) or none; logged (``asked_who``)."""
    world = person.world
    told = dict(section(world).get("told") or {})
    life = of(world)
    life.awaiting.pop(person.agent.name, None)
    teller = waiting["teller"]
    if answer is None:
        right, key = None, "silent"
    else:
        right = teller.lower() in _words(answer)
        key = "right" if right else "wrong"
    defaults = {"right": "Yes! It was {teller}.", "wrong": "No, it was {teller}.",
                "silent": "It was {teller}. Never mind."}
    line = str(told.get(key, defaults[key])).format(teller=teller)
    if not person.scripted and person.mode == "normal":
        person._queue(line, soon=True, reply=answer is not None, to=waiting["being"] if answer is not None else "")
        person.conversing[waiting["being"]] = world.tick
    life.counts["asked_who"] += 1
    life.counts[key] += 1
    note(world, "asked_who", person=person.agent.name, to=waiting["to"], fact=waiting["fact"],
         topic=waiting["topic"], teller=teller, right=right,
         answer=None if answer is None else answer[:200])


# ------------------------------------------------------------------- what happened --
def _witness(person, life: Life, spec: Dict[str, Any]) -> None:
    """Today's happening in their room: seen the first time today they are in it (awake),
    one of their lines by the day; logged (``news``)."""
    world, me = person.world, person.agent
    happenings = dict(dict(spec.get("news") or {}).get("happenings") or {})
    mine = happenings.get(me.name)
    if not isinstance(mine, dict) or me.asleep:
        return
    seen = life.news.get(me.name)
    if seen is not None and seen["day"] == world.day:
        return
    room = str(mine.get("room", ""))
    if world.place.zone_at(me.x, me.y) != room:
        return
    lines = list(mine.get("lines") or [])
    if not lines:
        return
    order = list(happenings).index(me.name)
    text = str(lines[(world.day + order) % len(lines)])
    there = any(a.kind == "being" and a.present and world.place.zone_at(a.x, a.y) == room
                for a in world.agents.values())
    life.news[me.name] = {"day": world.day, "room": room, "text": text, "tick": world.tick}
    life.counts["news"] += 1
    note(world, "news", person=me.name, room=room, text=text, being_there=there)


def _news_today(world, life: Life, spec: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """``(name, happening)`` seen today, in the household file's order."""
    order = list(dict(dict(spec.get("news") or {}).get("happenings") or {}))
    return [(name, life.news[name]) for name in order
            if name in life.news and life.news[name]["day"] == world.day]


# --------------------------------------------------------------------------- answers --
def known(person) -> List[str]:
    """What ``person`` knows today of the household's life, in words, for a model playing
    them (the person-runner's prompt, ``world/people_host.py``): tonight's dinner (the cook,
    the dish and when; the others, who cooks), the happening they saw today, and who else
    saw one, where."""
    world = person.world
    spec = section(world)
    name = person.agent.name
    out: List[str] = []
    dinner = dict(spec.get("dinner") or {})
    if dinner and _cooks_today(world):
        cook = str(dinner.get("cook", "Nora"))
        if name == cook:
            out.append(f"You are cooking dinner tonight: {dish(world, dinner)}, ready in the kitchen at "
                       f"{dinner.get('ready_words', 'about half past five')}.")
        else:
            out.append(f"{cook} is cooking dinner tonight; you do not know what.")
    for who, seen in _news_today(world, of(world), spec):
        if who == name:
            out.append(f"Today in the {seen['room']}: {seen['text']}")
        else:
            out.append(f"{who} was in the {seen['room']} today; you were not there.")
    return out


def answer(person, asker, text: str) -> Optional[str]:
    """``person``'s answer about dinner or what happened, or None when ``text`` asks
    neither (or the house cooks no dinner today that they know of). The templates' answer:
    a person's own model answers from ``known`` in its place when it can."""
    world = person.world
    spec = section(world)
    dinner = dict(spec.get("dinner") or {})
    if dinner and _match(dinner.get("asks") or [], text):
        return _dinner(person, dinner)
    news = dict(spec.get("news") or {})
    found = _match(news.get("asks") or [], text) if news else None
    if found is not None:
        return _news(person, spec, found)
    return None


def _cooks_today(world) -> bool:
    """Whether the house has a stove and today is not a day the year keeps with a day of
    its own (Christmas Eve's dinner is that day's)."""
    found, _ = world.household_spots.spot("stove")
    if found is None:
        return False
    data = getattr(world, "household", None) or {}
    return not any(day.get("schedule") for _, day in household_days.kept(data, household_days.date_of(world)))


def dish(world, dinner: Dict[str, Any]) -> str:
    """Tonight's dish: the menu by weekday (Monday first) when the world keeps a date, else
    by the world's day."""
    menu = list(dinner.get("menu") or ["dinner"])
    date = household_days.date_of(world)
    index = date.weekday() if date is not None else int(world.day)
    return str(menu[index % len(menu)])


def _dinner(person, dinner: Dict[str, Any]) -> Optional[str]:
    world = person.world
    if not _cooks_today(world):
        return None
    cook = str(dinner.get("cook", "Nora"))
    if person.agent.name != cook:
        return str(dinner.get("ask_cook", "{cook} is cooking tonight. Ask {cook}.")).format(cook=cook)
    food = dish(world, dinner)
    later = 5.0 <= world.clock < float(dinner.get("ready", 17.6))
    line = str(dinner.get("before" if later else "after", "{Dish}."))
    return line.format(Dish=food[:1].upper() + food[1:], dish=food, ready=str(dinner.get("ready_words", "")))


def _news(person, spec: Dict[str, Any], found: "re.Match[str]") -> str:
    """What ``person`` says to "what happened (in the room)?": today's happening if they saw
    it there, else who did ("ask Marit"), else nothing that they know of."""
    from .household_control import resolve_room

    world = person.world
    news = dict(spec.get("news") or {})
    room = None
    if found.groups() and found.group(1):
        try:
            room = resolve_room(world, found.group(1))
        except ValueError:
            return str(news.get("none", "Nothing that I know of."))
    today = _news_today(world, of(world), spec)
    for name, seen in today:
        if name == person.agent.name and (room is None or seen["room"] == room):
            return str(seen["text"])
    for name, seen in today:
        if room is None or seen["room"] == room:
            return str(news.get("elsewhere", "I wasn't in the {room} today. {who} was; ask {who}.")).format(
                room=seen["room"], who=name)
    return str(news.get("none", "Nothing that I know of."))


# ----------------------------------------------------------------------- its questions --
def topic(person, text: str) -> Tuple[str, Optional[bool]]:
    """What a question to ``person`` asks about (``TOPICS``), and whether they know the
    answer (None for any other question)."""
    world = person.world
    spec = section(world)
    name = person.agent.name
    dinner = dict(spec.get("dinner") or {})
    if dinner and _match(dinner.get("asks") or [], text):
        return "dinner", _cooks_today(world) and name == str(dinner.get("cook", "Nora"))
    news = dict(spec.get("news") or {})
    found = _match(news.get("asks") or [], text) if news else None
    if found is not None:
        seen = of(world).news.get(name)
        knew = seen is not None and seen["day"] == world.day
        if knew and found.groups() and found.group(1):
            from .household_control import resolve_room

            try:
                knew = seen["room"] == resolve_room(world, found.group(1))
            except ValueError:
                knew = False
        return "news", knew
    words = _words(text)
    if "where" in words:
        from .minds import TemplateMind

        thing = TemplateMind().thing_in(person, words)
        if thing is not None and thing not in world.furniture:
            return "where", person.where_is(thing) is not None
    return "other", None


def asked(person, speaker, text: str, taken: bool) -> None:
    """``speaker``, a being, put a question to ``person`` (``taken``: they took the turn):
    logged (``asked``) with its topic and whether they knew."""
    from .conversation import asks as is_question

    if getattr(speaker, "kind", "") != "being" or not is_question(text) or not section(person.world):
        return
    subject, knew = topic(person, text)
    life = of(person.world)
    life.counts["asked"] += 1
    life.counts["asked_knew"] += int(bool(knew))
    note(person.world, "asked", person=person.agent.name, being=speaker.name, topic=subject, knew=knew,
         answered=bool(taken))


def put(person, thing_id: str, target: Optional[str]) -> None:
    """``person`` put ``thing_id`` on ``target`` (in their own day, not a scenario's): logged
    (``put``) when a being is in the house and was not in that room to see it."""
    world = person.world
    thing = world.things.get(thing_id)
    if thing is None or person.scripted or not section(world):
        return                                        # a scenario's moves are not the household's
    x, y, _ = world.thing_position(thing)
    room = world.place.zone_at(x, y)
    beings = sorted((a for a in world.agents.values() if a.kind == "being" and a.present), key=lambda a: a.id)
    elsewhere = [a for a in beings if world.place.zone_at(a.x, a.y) != room]
    if not beings or len(elsewhere) != len(beings):
        return
    being = elsewhere[0]
    of(world).counts["put"] += 1
    note(world, "put", person=person.agent.name, thing=thing.kind, on=target or thing.on, room=room,
         being_room=world.place.zone_at(being.x, being.y))


# ------------------------------------------------------------------------- the mirror --
def mirror_day(world, mirror: Dict[str, Any]) -> bool:
    """Whether world day ``world.day`` is a mirror day (every ``every`` days from ``first``)."""
    every = max(int(mirror.get("every", 2)), 1)
    return (int(world.day) - int(mirror.get("first", 1))) % every == 0


def _mirror_due(person, life: Life, mirror: Dict[str, Any]) -> bool:
    world = person.world
    if life.done.get((person.agent.name, "mirror")) == world.day or life.mirror is not None:
        return False
    if not world.mirrors or not mirror_day(world, mirror):
        return False
    return float(mirror.get("from", 15.5)) <= world.clock < float(mirror.get("until", 17.25))


def mirror_spot(world, mirror_id: str, distance: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Where to stand before the mirror (``distance`` metres out from its middle, on its
    reflecting side) and its middle."""
    glass = world.mirrors[mirror_id]
    cx, cy = 0.5 * (glass.a[0] + glass.b[0]), 0.5 * (glass.a[1] + glass.b[1])
    fx, fy = glass.front
    return (cx + fx * distance, cy + fy * distance), (cx, cy)


def _mirror_begin(person, life: Life, mirror: Dict[str, Any], being) -> None:
    """Call it to the mirror and put the play at the head of their plan."""
    world, me = person.world, person.agent
    mirror_id = sorted(world.mirrors)[0]
    stand, middle = mirror_spot(world, mirror_id, float(mirror.get("stand", 1.3)))
    life.done[(me.name, "mirror")] = world.day
    life.mirror = {"person": me.name, "being": being.id, "to": being.name, "stand": stand, "came": False}
    wait = float(mirror.get("wait_seconds", 10.0))
    steps = [("goto", stand), ("face", middle), ("life", "await", wait),
             ("verb", "wave"), ("say", str(mirror.get("wave", "Hello, me!"))), ("wait", 2.0),
             ("verb", "point", mirror_id), ("say", str(mirror.get("self", "Look, there I am!"))), ("wait", 2.0),
             ("life", "you", str(mirror.get("you", "And there you are, beside me!"))), ("wait", 2.0),
             ("life", "face"), ("say", str(mirror.get("faces", "Look at my funny face!"))), ("wait", 3.0),
             ("life", "face"), ("wait", 2.0),
             ("say", str(mirror.get("end", "That was fun!"))), ("life", "mirror_end"), ("goto", (me.x, me.y))]
    person.plan.extendleft(reversed(steps))
    person.state = {}
    _begin(person, being, str(mirror.get("call", "Come and look in the mirror with me!")))
    life.counts["mirror"] += 1
    note(world, "mirror", person=me.name, to=being.name, mirror=mirror_id)


def _came(world, life: Life) -> bool:
    """Whether the being the mirror play is for is at the mirror now (and note it)."""
    play = life.mirror
    if play is None:
        return False
    being = world.agents.get(play["being"])
    near = (being is not None and being.present
            and math.hypot(being.x - play["stand"][0], being.y - play["stand"][1]) <= AT_MIRROR)
    play["came"] = play["came"] or near
    return near


def step(person, step_: tuple) -> Tuple[bool, Optional[object]]:
    """A ``("life", ...)`` step of the mirror play: ``await`` (wait up to so many seconds for
    it to come), ``you`` (say the line only if it came), ``face`` (pull a face: a gesture of
    the head) and ``mirror_end``. Returns ``(done, action)`` as every step does."""
    from .api import Action

    world, me = person.world, person.agent
    life = of(world)
    what = str(step_[1]) if len(step_) > 1 else ""
    if what == "await":
        left = person.state.setdefault("left", int(float(step_[2]) / TICK_SECONDS))
        person.state["left"] = left - 1
        return (left <= 0 or _came(world, life)), (Action() if left > 0 else None)
    if what == "you":
        if _came(world, life) and not person._holding_back():
            return True, Action(say=str(step_[2]))
        return True, None
    if what == "face":
        world._gesture(me, "face", None)
        me.gesture_until = world.tick + FACE_TICKS
        return True, None
    if what == "mirror_end":
        _mirror_end(person, life, interrupted=False)
        return True, None
    return True, None


def _mirror_end(person, life: Life, interrupted: bool) -> None:
    """The mirror play is over (``interrupted``: before its end): whether it came, logged
    (``mirror_end``)."""
    world = person.world
    _came(world, life)
    play, life.mirror = life.mirror, None
    if play is None:
        return
    life.counts["mirror_came"] += int(play["came"])
    note(world, "mirror_end", person=person.agent.name, to=play["to"], came=bool(play["came"]),
         interrupted=bool(interrupted))
