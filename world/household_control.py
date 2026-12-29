"""Household modes: the owner's (or a protocol's) control over the people for an experiment.

Sessions with a visiting researcher should differ only in what the protocol changes, not
in who of the household happened to be chatting nearby. Four modes, for everyone or for
some of the people (``docs/research/household.md``):

=============  ======================================================================
``normal``     their day as usual (people who were away come back into the part of
               the day they would be in, walking in from the gate)
``quiet``      they stay and go on with their day but start no conversation: no
               greetings, none of their routine's lines, no film or radio put on, no
               small talk; they answer only the being when it speaks to them, and wait
               while a visitor near the being is speaking
``elsewhere``  they leave the session's room (``room``; by default the room the being
               is in) and keep out of it: steps that would take them in are skipped,
               nothing is fetched from there; they wait while a visitor near the being
               is speaking
``away``       they leave the house (waking, putting down what they hold, walking out
               of the gate) and stay out until the mode ends
=============  ======================================================================

``immediate`` puts them there at once instead of walking (out of the room, out of the
house, or back where their day has them). A scenario's script outranks a mode. What the
being perceives of a change is what it would notice: someone it is with leaving the room
(an event ``"Marit left the living room"``, ``"Marit left"`` at the gate, ``"Marit came into
the living room"`` when they are back), their steps and the door; it is never told the
mode. Every change, and every such move, is a **household event** kept by the world and
reported with its status, so the research record can store it.

The same message for both worlds (the reference world, ``world/server.py``, and the
realistic one, ``net_server.gd``), on any connection, with the world's admin token::

    -> {"type": "household_mode", "id": 7, "token": T, "mode": "elsewhere",
        "people": ["Marit", "Tobias"],        # or "all" / omitted: everyone
        "room": "living room",            # elsewhere only; default: the being's room
        "immediate": false, "by": "R03"}  # who asked (kept in the event)
    <- {"type": "household_mode", "id": 7, "ok": true, "event": {...}, "household": {...}}
    -> {"type": "household_mode", "id": 8, "token": T}           # no mode: the status only
    <- {"type": "household_mode", "id": 8, "ok": true, "household": {...}}
    <- {"type": "error", "id": 7, "error": "..."}                # no token, a bad request

``household`` is the status: ``{"mode": "quiet" | ... | "mixed", "people": {name: {mode,
room, since, present, zone, scripted}}, "events": [the last 50], "modes": [...], "life": {"counts",
"events": the household's life with it, world/household_life.py}}``. The
realistic world's admin ``hello`` and ``household`` replies carry it too, as
``household_modes``, and so does the reference world's ``/api/state``.

From Python (a protocol step, a test, the owner's shell), for either world::

    from world.household_control import set_household, household_status
    set_household("ws://worldpc:8800", "quiet", token=T)            # a world over its socket
    set_household(realistic_world, "elsewhere", room="living room")  # a RealisticWorld
    set_household(world, "away", people=["Tobias"])                     # an in-process World

A protocol step (``do = "household"`` in ``brain/research/protocol.py``) takes ``mode``, and
optionally ``people``, ``room``, ``immediate``: ``check_step`` checks one (the protocol's
checking calls it), ``run_step`` runs it and returns the row to record (``kind =
"household"``).
"""

from __future__ import annotations

import secrets
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

#: The modes, in the order of how much of the household they take away.
MODES = ("normal", "quiet", "elsewhere", "away")
#: The admin message's type, in both worlds.
MESSAGE = "household_mode"
#: How many household events a world keeps (status shows the last 50).
KEEP = 500
#: A protocol step's fields: (types, required, what it is) — as ``protocol.STEPS`` has them.
STEP_FIELDS: Dict[str, tuple] = {
    "mode": ((str,), True, f"one of {', '.join(MODES)}"),
    "people": ((list, str), False, "names of the household, or \"all\" (default)"),
    "room": ((str,), False, "elsewhere: the room they keep out of (default: the being's room)"),
    "immediate": ((bool,), False, "be there at once instead of walking (default false)"),
}


# ------------------------------------------------------------------ the world's side --
def _base(world):
    """An in-process world: the ``World`` itself (a wrapper such as ``Staged`` passes its
    attributes through, but the events must live on the world)."""
    inner = getattr(world, "__dict__", {}).get("world")
    return inner if inner is not None and hasattr(inner, "people") else world


def events(world) -> deque:
    """The world's household events (made on first use)."""
    world = _base(world)
    kept = getattr(world, "household_events", None)
    if kept is None:
        kept = deque(maxlen=KEEP)
        world.household_events = kept
    return kept


def rooms(world) -> List[str]:
    """The names of the house's rooms (its zones), in the place's order."""
    return [zone.name for zone in _base(world).place.zones]


def resolve_room(world, room: str) -> str:
    """A room by name ("living room", "Living_Room", "living"), or the room a waypoint or
    a piece of furniture is in."""
    world = _base(world)
    names = rooms(world)
    text = " ".join(str(room).replace("_", " ").replace("-", " ").lower().split())
    for name in names:
        if text == name or text == name.split()[0]:
            return name
    place = world.place
    key = str(room)
    if key in place.waypoints:
        return place.zone_at(*place.waypoints[key])
    if key in world.furniture:
        return place.zone_at(*world.furniture[key].center)
    raise ValueError(f"no room called {room!r}; the rooms are {names}")


def session_room(world) -> str:
    """The room the being is in (the first being present, by id): where a session is."""
    world = _base(world)
    beings = sorted((a for a in world.agents.values() if a.kind == "being" and a.present), key=lambda a: a.id)
    if not beings:
        raise ValueError("no being is in the house: name the room (\"room\")")
    return world.place.zone_at(beings[0].x, beings[0].y)


def _chosen(world, people) -> list:
    """The people a mode is for: everyone for ``None``, ``""`` or ``"all"``; else the people
    named (a list, or one string of comma-separated names), matched without regard to case,
    each once. Raises ValueError naming any who are not of the household."""
    everyone = list(world.people.values())
    if people in (None, "", "all", ["all"]):
        return everyone
    if isinstance(people, str):
        people = [p for p in (n.strip() for n in people.split(",")) if p]
    if not isinstance(people, (list, tuple)) or not people:
        raise ValueError("people is a list of the household's names, or \"all\"")
    by_name = {p.agent.name.lower(): p for p in everyone}
    out, unknown = [], []
    for name in people:
        person = by_name.get(str(name).strip().lower())
        if person is None:
            unknown.append(str(name))
        elif person not in out:
            out.append(person)
    if unknown:
        raise ValueError(f"not of the household: {', '.join(unknown)}; the household is "
                         f"{', '.join(p.agent.name for p in everyone)}")
    return out


def apply(world, mode: str, people: Union[None, str, Sequence[str]] = None, room: Optional[str] = None,
          immediate: bool = False, by: str = "") -> Dict[str, Any]:
    """Set the household's mode (for ``people``, default everyone) and record the change.
    Raises ValueError for a mode, person or room that is not one. Returns ``{"ok",
    "event", "household"}``."""
    world = _base(world)
    if mode not in MODES:
        raise ValueError(f"no household mode {mode!r}; one of {', '.join(MODES)}")
    chosen = _chosen(world, people)
    if mode == "elsewhere":
        room = resolve_room(world, room) if room else session_room(world)
    else:
        room = None
    for person in chosen:
        person.set_mode(mode, room, bool(immediate))
    event = {"tick": world.tick, "clock": round(world.clock, 4), "day": world.day, "kind": "mode",
             "mode": mode, "people": [p.agent.name for p in chosen], "room": room,
             "immediate": bool(immediate), "by": str(by or "")[:40]}
    events(world).append(event)
    return {"ok": True, "event": event, "household": status(world)}


def status(world) -> Dict[str, Any]:
    """Every person's mode now, the household's (one mode, or "mixed"), the last events."""
    world = _base(world)
    people = {p.agent.name: p.mode_state() for p in world.people.values()}
    modes = {state["mode"] for state in people.values()}
    from .household_life import summary

    return {"mode": modes.pop() if len(modes) == 1 else ("normal" if not modes else "mixed"),
            "people": people, "events": list(events(world))[-50:], "modes": list(MODES),
            "life": summary(world)}


def handle(world, message: Dict[str, Any]) -> Dict[str, Any]:
    """An admin message whose token was checked: set the mode, or (no ``mode``) report."""
    mode = message.get("mode")
    if mode in (None, ""):
        return {"ok": True, "household": status(world)}
    return apply(world, str(mode), message.get("people"), message.get("room") or None,
                 bool(message.get("immediate", False)), by=str(message.get("by") or ""))


def admin_reply(world, message: Dict[str, Any], token: str) -> Dict[str, Any]:
    """The reference world server's answer to a ``household_mode`` message: the admin
    token is required (as for hosting people and the scenarios)."""
    ident = message.get("id")
    if not token or not secrets.compare_digest(str(message.get("token") or "").encode(), str(token).encode()):
        return {"type": "error", "id": ident, "error": "this world wants an admin token"}
    try:
        return {"type": MESSAGE, "id": ident, **handle(world, message)}
    except (ValueError, KeyError, TypeError) as error:
        return {"type": "error", "id": ident, "error": str(error).strip("'\"")}


# ------------------------------------------------------------------ the caller's side --
def set_household(target, mode: Optional[str] = None, people: Union[None, str, Sequence[str]] = None,
                  room: Optional[str] = None, immediate: bool = False, token: Optional[str] = None,
                  by: str = "", timeout: float = 15.0) -> Dict[str, Any]:
    """Set the household's mode in a world, or (``mode=None``) read its status.

    ``target``: an in-process ``World`` (or a wrapper of one); a ``RealisticWorld`` (or
    anything with its admin ``_call``), which holds the admin token; or a world's address
    (``ws://worldpc:8800``, ``worldpc:8800``) with ``token`` (else the one
    ``realistic_client.admin_token_from`` finds). Returns ``{"ok", "event", "household"}``
    (``event`` only when a mode was set). Raises ValueError for a request the world refuses,
    PermissionError without the admin token."""
    payload: Dict[str, Any] = {}
    if mode is not None:
        payload = {"mode": mode, "people": list(people) if isinstance(people, (list, tuple)) else people,
                   "room": room, "immediate": bool(immediate), "by": by}
        payload = {k: v for k, v in payload.items() if v not in (None, "")}
    if hasattr(target, "people") and hasattr(target, "place"):
        return handle(target, payload)
    close = None
    if isinstance(target, str):
        from .realistic_client import RealisticWorld

        target = close = RealisticWorld(target, admin_token=token, timeout=timeout)
    call = getattr(target, "_call", None)
    if call is None:
        raise TypeError("set_household wants a World, a RealisticWorld or a world's address")
    from .realistic_client import WorldError

    try:
        reply = call(MESSAGE, **payload)
    except WorldError as error:
        text = str(error)
        raise (PermissionError if "token" in text else ValueError)(text) from error
    finally:
        if close is not None:
            close.close()
    return {k: v for k, v in reply.items() if k not in ("type", "id")}


def household_status(target, token: Optional[str] = None, timeout: float = 15.0) -> Dict[str, Any]:
    """The household's status (modes, the last events) in a world, as ``set_household``."""
    return set_household(target, None, token=token, timeout=timeout)["household"]


# ------------------------------------------------------------------ a protocol's step --
def check_step(args: Dict[str, Any], household: Iterable[str] = ()) -> List[str]:
    """What is wrong with a protocol step's arguments (``mode``, ``people``, ``room``,
    ``immediate``); empty when it can run. ``household``: the names it may name."""
    problems = []
    for key in args:
        if key not in STEP_FIELDS and key != "do":
            problems.append(f"household: unknown field {key!r}; it takes {', '.join(STEP_FIELDS)}")
    for key, (kinds, required, what) in STEP_FIELDS.items():
        if key not in args:
            if required:
                problems.append(f"household: '{key}' is required ({what})")
            continue
        if not isinstance(args[key], kinds) or isinstance(args[key], bool) and bool not in kinds:
            words = {str: "text", list: "a list", bool: "true or false"}
            problems.append(f"household: '{key}' must be {' or '.join(words.get(k, k.__name__) for k in kinds)}"
                            f" ({what}), not {args[key]!r}")
    if isinstance(args.get("mode"), str) and args["mode"] not in MODES:
        problems.append(f"household: no mode {args['mode']!r}; one of {', '.join(MODES)}")
    names = {n.lower() for n in household}
    people = args.get("people")
    listed = [people] if isinstance(people, str) and people != "all" else (people if isinstance(people, list) else [])
    if names:
        for name in listed:
            if str(name).lower() not in names:
                problems.append(f"household: {name!r} is not of the household")
    if args.get("room") and args.get("mode") != "elsewhere":
        problems.append("household: 'room' is for mode = \"elsewhere\"")
    return problems


def run_step(target, args: Dict[str, Any], token: Optional[str] = None, by: str = "") -> Dict[str, Any]:
    """Run a protocol's household step against a world; returns the row to record:
    ``{"kind": "household", "data": the event and the status after it}``."""
    reply = set_household(target, args["mode"], people=args.get("people"), room=args.get("room"),
                          immediate=bool(args.get("immediate", False)), token=token, by=by)
    return {"kind": "household", "data": {"event": reply.get("event"), "household": reply.get("household")}}
