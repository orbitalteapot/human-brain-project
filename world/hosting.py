"""The world's side of hosted people: goals checked and run, perceptions sent.

A person-runner (``world/people_host.py``) plays a person of the house with a small
model. The world stays in charge of everything physical: a model **chooses** a goal from
the household's menu (``goals`` in ``world/household.json``: go somewhere, pick up, put,
give, open, close, sit, cook, play, put a film on, read, sleep, talk to someone, look,
wave, wait, carry on with the routine); the world **checks** it (``expand_goal``: known
goal, every argument something that exists and, for people, someone this person can
see) and **runs** it with the person's own steps — the routines' path planner, doors,
fetching from where *they believe* a thing is, the physics. While no goal runs, or a
model is slow, the person follows their routine; the world never waits.

The protocol (the reference world's ``/ws`` and the realistic world's socket alike)::

    -> {"type": "host", "name": "Marit", "token": T, "every": 5}       the owner's admin token
    <- {"type": "hosted", "name", "id", "card", "goals", "nature", "host", "places", "tick_seconds"}
    <- {"type": "perception", "observation": {...}, "person": {...}}   every ``every`` ticks, and
                                                                       at once when spoken to
    -> {"type": "goal", "goal": {"do": "go", "to": "kitchen"}, "say": "..."}
    <- {"type": "goal", "ok": true, "goal": {...}, "steps": "..."}  |  {"type": "goal", "ok": false, "error"}
    -> {"type": "say", "text": "...", "reply_to": 3}
    <- {"type": "said", "ok": true, "text": "...", "guarded": null|"claim"|"revelation"}
    -> {"type": "release"}                    back to the routine (also when the connection drops)

``LocalLink`` is the same protocol in process (tests; a runner beside a ``World``).
"""

from __future__ import annotations

import math
import os
import secrets
import stat
from pathlib import Path
from queue import Empty, Queue
from typing import Dict, List, Optional, Tuple

from .api import TICK_SECONDS

HIDDEN_PLACES = ("gate", "away")               # leaving is the routine's, not a goal's


# ----------------------------------------------------------------------- goals --
def _norm(text) -> str:
    return " ".join(str(text).strip().lower().replace("_", " ").replace("-", " ").split())


def _visible(person) -> set:
    from .world import PERSON_FIELD_OF_VIEW, PERSON_VERTICAL_VIEW
    world, me = person.world, person.agent
    if not me.present or me.asleep:
        return set()
    return {s.id for s in world.perceive(me, PERSON_FIELD_OF_VIEW, PERSON_VERTICAL_VIEW, mirrors=False)}


def _place(world, raw) -> Optional[str]:
    """The place a goal names (``raw``, in any letter case, underscores or dashes for spaces):
    a room's first waypoint, one of a few everyday words ("lounge", "garden"), a waypoint by
    name (not the gate or away: leaving is the routine's), or a piece of furniture by id or
    kind. None when it names none of these."""
    name = _norm(raw)
    place = world.place
    for zone, waypoints in place.zone_waypoints.items():
        if name == _norm(zone) and waypoints:
            return waypoints[0]
    aliases = {"living": "living", "lounge": "living", "outside": "porch", "garden": "porch"}
    if name in aliases:
        return aliases[name]
    for waypoint in place.waypoints:
        if name == _norm(waypoint) and waypoint not in HIDDEN_PLACES:
            return waypoint
    for furn in world.furniture.values():
        if name in (_norm(furn.id), _norm(furn.kind)):
            return furn.id
    return None


def _thing(world, raw) -> Optional[str]:
    name = _norm(raw)
    for thing in world.things.values():
        if name == _norm(thing.id):
            return thing.id
    for thing in world.things.values():
        kind = _norm(thing.kind)
        if name in (kind, kind + "s") or (name.endswith("s") and name[:-1] == kind):
            return thing.id
    return None


def _agent(world, raw):
    name = _norm(raw)
    for agent in world.agents.values():
        if name in (_norm(agent.name), _norm(agent.id)) and agent.present:
            return agent
    return None


def resolve_arg(person, kind: str, raw) -> Tuple[Optional[object], Optional[str]]:
    """(value, None) or (None, why not) for one goal argument of a type."""
    world, me = person.world, person.agent
    if kind == "seconds":
        try:
            seconds = float(raw)
        except (TypeError, ValueError):
            return None, f"{raw!r} is not a number of seconds"
        if math.isnan(seconds):
            return None, "not a number of seconds"
        most = float(world.host_settings.get("goal_max_seconds", 600.0))
        return max(1.0, min(most, seconds)), None
    if kind == "place":
        found = _place(world, raw)
        return (found, None) if found else (None, f"there is no place called {raw!r} here")
    if kind == "thing":
        found = _thing(world, raw)
        return (found, None) if found else (None, f"there is no {raw!r} in the house")
    if kind == "holder":
        if _norm(raw) == "floor":
            return "floor", None
        for furn in world.furniture.values():
            if _norm(raw) in (_norm(furn.id), _norm(furn.kind)):
                if furn.surface is None and not furn.drink and not furn.stove and not furn.opens:
                    return None, f"you cannot put things on the {furn.kind}"
                return furn.id, None
        found = _thing(world, raw)
        if found and world.things[found].container:
            return found, None
        return None, f"you cannot put things on or in {raw!r}"
    if kind == "person":
        other = _agent(world, raw)
        if other is None:
            return None, f"{raw!r} is not here"
        if other is me:
            return None, "that is you"
        if other.id not in _visible(person):
            return None, f"you cannot see {other.name if other.id in me.known else 'them'} from here"
        return other.id, None
    if kind == "openable":
        name = _norm(raw).replace(" ", "_")
        if name in world.doors:
            return name, None
        if name + "_door" in world.doors:
            return name + "_door", None
        found = _thing(world, raw)
        if found and world.things[found].lid:
            return found, None
        for furn in world.furniture.values():            # the fridge
            if furn.opens and _norm(raw) in (_norm(furn.id), _norm(furn.kind)):
                return furn.id, None
        return None, f"{raw!r} is not a door or a box that opens"
    if kind == "seat":
        for furn in world.furniture.values():
            if _norm(raw) in (_norm(furn.id), _norm(furn.kind)) and (furn.seat or furn.bed):
                return furn.id, None
        return None, f"you cannot sit on {raw!r}"
    if kind == "target":
        other = _agent(world, raw)
        if other is not None and other is not me:
            return resolve_arg(person, "person", raw)
        found = _thing(world, raw)
        if found:
            if found in _visible(person):
                return found, None
            return None, f"you do not see the {world.things[found].kind} from here"
        found = _place(world, raw)
        return (found, None) if found else (None, f"nothing called {raw!r} here")
    return None, f"unknown argument type {kind!r}"


def expand_goal(person, goal: Dict[str, object]) -> Tuple[List[tuple], Optional[str]]:
    """A goal the model chose, as the person's own steps — or why it cannot be."""
    world = person.world
    menu = world.household.get("goals", {})
    do = str(goal.get("do", ""))
    spec = menu.get(do)
    if not isinstance(spec, dict):
        choices = ", ".join(k for k, v in menu.items() if isinstance(v, dict))
        return [], f"unknown goal {do!r}; one of: {choices}"
    values: Dict[str, object] = {}
    for arg, kind in dict(spec.get("args", {})).items():
        kind, _, default = str(kind).partition("=")
        raw = goal.get(arg)
        if raw is None or raw == "":
            if not default:
                return [], f"{do} needs {arg!r} (a {kind})"
            raw = default
        value, error = resolve_arg(person, kind, raw)
        if error:
            return [], f"{do}: {error}"
        values[arg] = value
    steps = []
    for raw_step in spec.get("steps", []):
        step = []
        for item in raw_step:
            if isinstance(item, str) and item.startswith("$"):
                item = values[item[1:]]
            elif isinstance(item, str) and item.startswith("@"):
                own = getattr(person.character, item[1:], None)
                if not own:
                    return [], f"{do}: {person.agent.name} has no {item[1:]} in this house"
                item = own
            step.append(item)
        steps.append(tuple(step))
    spots = getattr(world, "household_spots", None)
    if spots is not None:                              # an imported home: its own spots (or none)
        steps, missing = spots.adapt_steps(steps)
        lacking = [name for name in missing if not str(name).startswith(("$", "@"))]
        if lacking:
            return [], f"{do}: there is no {lacking[0]} in this house"
    return steps, None


# --------------------------------------------------------------- the channel --
def card_of(world, person) -> Dict[str, object]:
    """A person's card as their runner reads it: the role card with where they live said
    ("{where}": Oslo, Norway, from world/locale.json; ``world/household_days.py``)."""
    from .household_days import locale_of, role

    found = next((dict(card) for card in world.household.get("household", [])
                  if card.get("name") == person.agent.name), None)
    if found is None:
        c = person.character
        found = {"name": c.name, "description": c.description, "role": c.role, "schedule": c.schedule,
                 "small_talk": c.small_talk, "bed": c.bed, "mind": c.mind}
    found["role"] = role(found, locale_of(world))
    return found


class HostChannel:
    """One hosted person, the world's side: hello, perceptions when due, goal/say/release."""

    def __init__(self, world, name: str, every: Optional[int] = None):
        try:
            agent = world.agent(name)
        except KeyError:
            raise ValueError(f"no one called {name!r} lives in this world") from None
        if agent.kind != "person" or agent.controller is None:
            raise ValueError(f"{name} is not one of the people of the house")
        self.world = world
        self.person = agent.controller
        default = int(world.host_settings.get("perceive_every_ticks", 5))
        self.every = max(1, min(50, int(every or default)))
        self.last = -10**9
        self.person.host(True)

    def hello(self) -> Dict[str, object]:
        """The ``hosted`` message: who the person is (their card), the goals they may choose,
        the honesty rule, the host settings, the places, rooms and plans they may name, and
        the tick's length."""
        world, person = self.world, self.person
        nature = world.household.get("nature", {})
        places = sorted({z.name for z in world.place.zones} | {f.id for f in world.furniture.values()}
                        | {w for w in world.place.waypoints if w not in HIDDEN_PLACES})
        return {"type": "hosted", "name": person.agent.name, "id": person.agent.id,
                "card": card_of(world, person), "goals": world.household.get("goals", {}),
                "nature": {"deflection": world.nature.deflection, "rule": nature.get("rule", "")},
                "host": dict(world.host_settings), "places": places,
                "rooms": [{"name": z.name, "rect": list(z.rect)} for z in world.place.zones],
                "doings": {k: str(v.get("doing", "")) for k, v in world.household.get("plans", {}).items()
                           if isinstance(v, dict)},
                "tick_seconds": TICK_SECONDS, "world": "reference"}

    def due(self) -> bool:
        """Whether a perception is due: ``every`` ticks have passed since the last, or someone
        is speaking to them."""
        return self.world.tick - self.last >= self.every or bool(self.person.addressed)

    def perception(self) -> Dict[str, object]:
        """The person's perception now (``Person.perception``) as a message; the next is due
        ``every`` ticks from now."""
        self.last = self.world.tick
        return {"type": "perception", **self.person.perception()}

    def handle(self, message: Dict[str, object]) -> Optional[Dict[str, object]]:
        """Answer one message from the runner: a ``goal`` checked and run (its words said even
        when the goal is refused, unless the goal is to talk, which says them itself), a line
        to ``say`` through the honesty rule, or ``release``. Returns the reply."""
        kind = message.get("type")
        person = self.person
        if kind == "goal":
            goal = message.get("goal") or {}
            ok, said = person.host_goal(goal if isinstance(goal, dict) else {}, message.get("say"),
                                        message.get("reply_to"))
            reply = {"type": "goal", "ok": ok, "goal": goal}
            reply["steps" if ok else "error"] = said
            do = str(goal.get("do")) if isinstance(goal, dict) else ""
            if message.get("say") and (not ok or do != "talk"):    # words stand even if the goal cannot
                spoken, text, why = person.host_say(str(message["say"]), message.get("reply_to"))
                reply["said"] = {"ok": spoken, "text": text, "guarded": why}
            return reply
        if kind == "say":
            ok, text, why = person.host_say(str(message.get("text", "")), message.get("reply_to"))
            return {"type": "said", "ok": ok, ("text" if ok else "error"): text, "guarded": why}
        if kind == "release":
            self.release()
            return {"type": "released", "name": person.agent.name}
        return {"type": "error", "error": f"a host sends goal, say or release, not {kind!r}"}

    def release(self) -> None:
        """Give the person back to their routine."""
        self.person.host(False)


# --------------------------------------------------------------- in process --
class LocalLink:
    """The hosting protocol in process: a runner beside a ``World`` (tests, one PC).

    ``poll(name)`` returns what the world would have sent since the last poll (a
    perception when one is due, and the replies to what was sent); the world is stepped
    by whoever owns it, never by the runner."""

    def __init__(self, world):
        self.world = world
        self.channels: Dict[str, HostChannel] = {}
        self.inbox: Dict[str, Queue] = {}

    def open(self, name: str, every: Optional[int] = None) -> Dict[str, object]:
        """Host ``name`` (a ``HostChannel``) and return the ``hosted`` message. Raises
        ValueError for someone who is not one of the people of the house."""
        channel = HostChannel(self.world, name, every)
        self.channels[name] = channel
        self.inbox[name] = Queue()
        return channel.hello()

    def poll(self, name: str) -> List[Dict[str, object]]:
        """What the world sent ``name`` since the last poll: the replies to what was sent,
        then a perception when one is due."""
        out = []
        queue = self.inbox.get(name)
        while queue is not None:
            try:
                out.append(queue.get_nowait())
            except Empty:
                break
        channel = self.channels.get(name)
        if channel is not None and channel.due():
            out.append(channel.perception())
        return out

    def send(self, name: str, message: Dict[str, object]) -> None:
        """Send ``message`` from ``name``'s runner to the world; its reply waits for ``poll``.
        A ``release`` closes the channel."""
        channel = self.channels.get(name)
        if channel is None:
            return
        reply = channel.handle(message)
        if reply is not None:
            self.inbox[name].put(reply)
        if message.get("type") == "release":
            self.channels.pop(name, None)

    def close(self, name: Optional[str] = None) -> None:
        """Release ``name`` (default: everyone hosted) back to their routines."""
        for each in ([name] if name else list(self.channels)):
            channel = self.channels.pop(each, None)
            if channel is not None:
                channel.release()


# ------------------------------------------------------------ the owner's token --
def owner_token(path: os.PathLike, create: bool = True, shared: bool = False) -> str:
    """The admin token kept in the owner's token file (made, 0600, if there is none).

    The file must be a regular file of its own, not a link: a link would let whoever
    planted it choose the token (pointing it at a file they wrote) or have the token
    written over a file of theirs. A token file anyone else could read is made
    owner-only again before it is used.

    ``create=False`` reads a *copy* of a token (a researcher's research or join token, the
    life's copy of the world's being token) with the same checks, and never writes one:
    FileNotFoundError if there is no file, ValueError if it holds no token. ``shared=True``
    (with ``create=False``) also takes a file of another account that this one reads through
    its group, as long as everyone else cannot (the record's ``.token``, owned by
    ``hbp-record`` and read by the group ``hbp-research``: ``deploy/accounts.sh``); such a
    file is never changed."""
    path = Path(path).expanduser()
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if path.is_symlink():
        raise PermissionError(f"{path} is a symbolic link: the token file must be a file of its own")
    if path.exists():
        fd = os.open(path, os.O_RDONLY | nofollow)
        with os.fdopen(fd, "r") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise PermissionError(f"{path} is not a regular file")
            if hasattr(os, "getuid") and info.st_uid != os.getuid():
                if create or not shared:
                    raise PermissionError(f"{path} belongs to another user: not trusted as the token")
                if info.st_mode & 0o007:
                    raise PermissionError(f"{path} is readable by everyone: not trusted as the token")
            elif info.st_mode & 0o077:
                os.fchmod(handle.fileno(), 0o600)        # readable by others: owner-only again
            token = handle.read(4096).strip()
        if len(token) >= 32 or (token and not create):
            return token                                 # a copy is taken as it is: the server judges it
        if not create:
            raise ValueError(f"{path} holds no token")
    elif not create:
        raise FileNotFoundError(f"no token file at {path}")
    token = secrets.token_hex(24)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | nofollow, 0o600)
    with os.fdopen(fd, "w") as handle:
        try:
            os.fchmod(handle.fileno(), 0o600)
        except OSError:
            pass
        handle.write(token + "\n")
    return token
