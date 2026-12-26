"""Scenarios played live: in a world that is already running, with the being connected.

``world/scenarios.py`` builds a fresh house for each scenario and moves the being itself
(a watcher, or a policy it is given). A life is different: the being is whatever is
connected, it acts for itself, and the house is the one it lives in. This is the
reference world's equivalent of the realistic world's ``scripts/scenarios.gd`` (the same
staging and the same result), used by the world server's admin ``scenario`` message
(``world/server.py``) and by protocols run on a fork in process
(``brain/research/protocol.py``):

* ``start(world, name, options)`` stages the scenario in ``world``, in whatever house it is
  (the designed house, varied or not, or an imported home: ``world/stages.py`` lays the
  scenario out there, or says what the house lacks for it): the house reset
  (things back where it keeps them, doors as built, the mirror bare, marks gone, nobody
  home), the clock set to the scenario's hour (a real clock becomes simulated, unless
  ``keep_clock``), reflections hidden or shown as the scenario wants, then its own
  set-up. It returns a ``Runner``, or a dict with an error.
* ``Runner.update(world)`` once after every tick plays the beats: a beat ends when the
  people it scripted are done (or its time is up), then its settle time.
* ``Runner.record(world, being, obs, action)`` with what the being saw and did each tick
  feeds the scenario's measures.
* ``Runner.result`` is the result as plain data (as the realistic world sends it): name,
  conditions, probes (question, options, answer, kind, tick, note), the people's own
  answers, the truth, the measures, the transcript and the tick it finished; ``done``
  says whether it has.

``Staged`` wraps an in-process ``World`` so that each ``act`` also updates and records
the scenario running in it: the being lives as before, and the scenario plays around it.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Dict, List, Optional, Union

from .api import TICK_SECONDS, Action, Observation
from .scenarios import SCENARIOS, Scenario

#: The realistic world's extras, played like scenarios but with no script of their own
#: (``_extra``): an ordinary day, late evening, and nobody home.
EXTRAS = ("day", "empty", "night")


def names() -> List[str]:
    """Every scenario that can be played live, by name: the scenarios, then the extras."""
    return sorted(SCENARIOS) + list(EXTRAS)


def options_of(name: str) -> Dict[str, Any]:
    """The options a scenario takes, with their defaults (for validating a protocol)."""
    if name in EXTRAS:
        return {"keep_clock": False}
    kind = SCENARIOS[name]
    out: Dict[str, Any] = {"reveal_reflections": None, "keep_clock": False, "being": ""}
    for parameter in inspect.signature(kind.__init__).parameters.values():
        if parameter.name in ("self", "being", "seed", "eyes", "reveal_reflections", "options",
                              "library") or parameter.kind in (parameter.VAR_KEYWORD,
                                                               parameter.VAR_POSITIONAL):
            continue
        out[parameter.name] = parameter.default
    return out


# ------------------------------------------------------------------ staging
def reset(world) -> None:
    """The house as it is kept: things back in their places, doors as built, the mirror
    bare, the fire out and the lamps off, no marks, the look-alike gone, the people scripted
    to nothing and away. (The realistic world's ``reset``.) The scenario's set-up then lights
    the lamps of the rooms that are dark (``World.light_dark_rooms``)."""
    from .place import default_place
    from .world import Thing

    if "Lumen" in world.names:
        twin = world.agent("Lumen")
        world.people.pop(twin.id, None)
        world.leave("Lumen")
    world.restock()
    for spec in world.place.things:
        if spec.id not in world.things:
            world.things[spec.id] = Thing.from_spec(spec, world._support_z(spec.on))
        thing = world.things[spec.id]
        if thing.held_by and thing.held_by in world.agents:
            world.agents[thing.held_by].holding = None
        thing.held_by = None
        thing.open, thing.lit, thing.full = spec.open, spec.lit, False
    for spec in world.place.things:                       # onto furniture and the floor first
        if spec.id in world.things and spec.on not in world.things:
            world.move_thing(spec.id, spec.on, spec.at)
    for spec in world.place.things:                       # then into the containers
        if spec.id in world.things and spec.on in world.things:
            world.move_thing(spec.id, spec.on)
    built = {door.id: door for door in default_place().doors}
    for door in world.doors.values():
        original = built.get(door.id)
        world._set_door(door, bool(original.open) if original is not None else False)
        if original is not None and hasattr(door, "locked"):
            door.locked = original.locked
    for mirror in world.mirrors:
        world.cover_mirror(False, mirror)
    for light in getattr(world, "lights", {}).values():  # the rooms' lamps off
        world.set_light(light.id, False, quiet=True)
    spots = getattr(world, "household_spots", None)
    hearth = spots.spot("hearth")[0] if spots is not None else "hearth"
    if hearth in world.furniture:                         # an imported home's own, if it has one
        world.set_fire(False, hearth)
    for agent in world.agents.values():
        agent.marks.clear()
    for person in world.people.values():
        person.do([])
        person.agent.present = False
    activities = getattr(world, "activities", None)
    if activities is not None:
        for screen in activities.screens:
            if activities.screens[screen].item:
                activities.control("stop", screen)


def _hours(text: str) -> float:
    hours, minutes = (int(v) for v in text.split(":"))
    return hours + minutes / 60.0


def start(world, name: str, options: Optional[Dict[str, Any]] = None) -> Union["Runner", Dict[str, Any]]:
    """Stage scenario ``name`` in ``world`` (see the module's docstring). ``options``:
    the scenario's own (``mirror``, ``mark``, ``minutes``...), ``being`` (default: the
    first being in the world), ``reveal_reflections``, ``keep_clock``. An unknown name or
    a set-up that cannot be made returns ``{"ok": False, "error": ...}``."""
    options = dict(options or {})
    if name not in SCENARIOS and name not in EXTRAS:
        return {"ok": False, "error": f"unknown scenario {name}; one of {names()}"}
    being = str(options.pop("being", "") or "")
    if not being:
        being = next((a.name for a in world.agents.values() if a.kind == "being"), "") or "Ada"
    if being not in world.names:
        world.join(being)
    if world.clock_mode == "real" and not options.pop("keep_clock", False):
        world._seconds = world.seconds
        world.clock_mode = "sim"
    options.pop("keep_clock", None)
    reset(world)
    if name in EXTRAS:
        return _extra(world, name, being)
    kind = SCENARIOS[name]
    reveal = options.pop("reveal_reflections", None)
    try:
        scenario: Scenario = kind(being=being, seed=getattr(world, "seed", 0), eyes=getattr(world, "eyes", False),
                                  reveal_reflections=reveal, **options)
    except TypeError as error:
        return {"ok": False, "error": f"{name}: {error}"}
    world.reveal_reflections = scenario.reveal
    world.set_time(_hours(scenario.start_time()))
    world.transcript.clear()
    try:
        scenario.setup(world)
        world.light_dark_rooms()                  # a winter afternoon's scenario is seen too
        scenario.prepare(world)
    except (ValueError, KeyError) as error:
        return {"ok": False, "error": f"{name}: {error}"}
    world.observe(being)                          # nothing from set-up leaks into the run
    return Runner(world, scenario)


def _extra(world, name: str, being: str) -> Dict[str, Any]:
    """The realistic world's extras: the ordinary day, late evening, nobody home."""
    world.set_time({"day": 10.0, "night": 22.5, "empty": 10.0}[name])
    for person in world.people.values():
        if name != "empty":                       # back to their routines, where they are now
            person.scripted = False
            person.settle()
    return {"ok": True, "name": name, "done": True, "being": world.agent(being).id}


# ------------------------------------------------------------------ playing
class Runner:
    """One scenario playing live in ``world`` (see ``start``)."""

    def __init__(self, world, scenario: Scenario):
        self.scenario = scenario
        self.being = scenario.being
        self.beats = scenario.beats()
        self.index = -1
        self.ticks = 0
        self.phase = "run"
        self.settle_left = 0
        self.done = False
        self.started_tick = world.tick
        self.finished_tick: Optional[int] = None
        self.result: Dict[str, Any] = self._plain(world)

    def update(self, world) -> None:
        """Once after every tick of the world."""
        if self.done:
            return
        if self.index < 0:
            self._next(world)
            return
        self.ticks += 1
        beat = self.beats[self.index]
        if self.phase == "run":
            busy = beat.fixed or any(
                p.scripted and not p.idle and (p.agent.present or p.plan[0][0] == "arrive")
                for p in world.people.values())
            if self.ticks >= int(beat.seconds / TICK_SECONDS) or not busy:
                self.phase = "settle"
                self.settle_left = int(beat.settle / TICK_SECONDS)
        if self.phase == "settle":
            if self.settle_left <= 0:
                self._next(world)
            else:
                self.settle_left -= 1

    def _next(self, world) -> None:
        """Begin the next beat (its focus, its set-up); after the last, finish the scenario,
        note the tick, and the result is final."""
        self.index += 1
        self.ticks, self.phase = 0, "run"
        if self.index >= len(self.beats):
            self.scenario.finish(world)
            self.done = True
            self.finished_tick = world.tick
            self.result = self._plain(world)
            return
        beat = self.beats[self.index]
        self.scenario.focus = beat.focus
        beat.start(world)
        self.result = self._plain(world)

    def record(self, world, being: str, obs: Observation, action: Action) -> None:
        """What the being saw and did this tick (only the scenario's being counts)."""
        if being == self.being and not self.done and self.index >= 0:
            self.scenario.record(world, obs, action)

    def so_far(self) -> Dict[str, float]:
        """The scenario's counts as they stand (its ``m``), as numbers; empty for a scenario
        that keeps none."""
        counted = getattr(self.scenario, "m", None)
        return {k: float(v) for k, v in counted.items()} if isinstance(counted, dict) else {}

    def _plain(self, world) -> Dict[str, Any]:
        """The result as plain data (see the module): name, conditions, probes, the people's
        answers, the truth, the measures, the being's id, the beat now and the tick it
        started; once it is done, the transcript and the tick it finished too."""
        result = self.scenario.result
        out: Dict[str, Any] = {
            "name": self.scenario.name,
            "conditions": {**_jsonable(result.conditions), "reveal_reflections": self.scenario.reveal,
                           "seed": self.scenario.seed},
            "probes": [{"question": p.question, "options": list(p.options), "answer": p.answer,
                        "kind": p.kind, "tick": p.tick, "note": p.note} for p in result.probes],
            "answers": dict(result.answers),
            "truth": _jsonable(result.truth),
            "measures": dict(result.measures),
            "being": world.agent(self.being).id if self.being in world.names else "",
            "beat": self.beats[self.index].name if 0 <= self.index < len(self.beats) else "",
            "started_tick": self.started_tick,
        }
        if self.done:
            out["transcript"] = [list(line) for line in world.transcript]
            out["finished_tick"] = self.finished_tick
        return out


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


# ------------------------------------------------------------------ in process
class Staged:
    """An in-process ``World`` whose ``act`` also plays the scenario running in it.

    Everything else is the world's own (attributes and methods pass through), so a being
    living in it lives exactly as before; ``play(name, options)`` stages a scenario, and
    each ``act`` after it steps the world, updates the scenario, then observes — the
    order of the world server's tick — and records what the being saw and did."""

    def __init__(self, world):
        self.__dict__["world"] = world
        self.__dict__["runner"] = None

    def __getattr__(self, name):
        return getattr(self.__dict__["world"], name)

    def __setattr__(self, name, value):
        if name in ("world", "runner"):
            self.__dict__[name] = value
        else:
            setattr(self.__dict__["world"], name, value)

    def play(self, name: str, options: Optional[Dict[str, Any]] = None) -> Union[Runner, Dict[str, Any]]:
        """Stage scenario ``name`` (``start``) and, when it starts, play it in each ``act``
        from now on. Returns the ``Runner``, or what ``start`` returned instead (an error, or
        an extra, which is over as soon as it is staged)."""
        started = start(self.world, name, options)
        if isinstance(started, Runner):
            self.runner = started
        return started

    def act(self, name: str, action: Action) -> Observation:
        """The being's action, in the order of the world server's tick: set it, step the
        world, update the scenario playing, observe, and record what it saw and did."""
        world = self.world
        world.set_action(name, action)
        world.step()
        runner = self.runner
        if runner is not None and not runner.done:
            runner.update(world)
        obs = world.observe(name)
        if runner is not None:
            runner.record(world, name, obs, action)
        return obs


def ticks_for(seconds: float) -> int:
    """How many ticks ``seconds`` of world time take, rounded up."""
    return max(int(math.ceil(float(seconds) / TICK_SECONDS)), 0)
