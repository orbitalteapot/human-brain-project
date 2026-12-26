"""The reference world (``world.World``, ``docs/world.md``) as rooms to learn and be measured in.

The fast reference world is the canonical meaning of the contract: a house with a
kitchen, a hall with a mirror, people with routines and beliefs. Its food does not grow
back by itself (Marit restocks it each morning), so learning to eat needs a room that
resets: ``Feeding`` is the reference world's own kitchen, episode after episode. The
mirror test is its own scenario (``world.scenarios.MirrorMark``: a mark put on while it
sleeps; the mirror present or covered; the mark visible or a sham), with reflections
hidden as the world hides them for self-recognition (no flag, no name, an opaque id).

Nothing here changes the world's rules: ``Feeding`` uses only the world's own hooks
(``place_agent``, ``restock``, the body's needs as the world keeps them) between
``act`` calls, and passes every observation through unchanged.
"""

from __future__ import annotations

import math
import random
from typing import Optional, Tuple

from world.api import Action, Observation, WorldClient


def available() -> bool:
    """Whether the reference world can be imported on this machine."""
    try:
        from world import World  # noqa: F401
    except Exception:            # the world is built elsewhere and may not be here
        return False
    return True


class Feeding(WorldClient):
    """The reference world's kitchen, hungry: each episode it stands 1.2-3 m from the
    apple on the kitchen table (on a side it can reach it from), facing it (± ``spread``); an episode ends when it has eaten
    (the next tick it stands somewhere else and the food is back) or after ``episode``
    ticks. ``metabolism`` drains energy every tick so hunger comes back between meals —
    never by a jump the being could take for the result of what it just did."""

    FOOD = "apple"

    def __init__(self, seed: int = 0, episode: int = 60, energy: float = 0.3,
                 metabolism: float = 0.004, spread: float = 0.8, people: bool = False,
                 eyes: bool = False, view_size: int = 224, body: Optional[str] = None):
        from world import World

        self.world = World(seed=seed, people=people, start="10:00", eyes=eyes, view_size=view_size, body=body)
        self.rng = random.Random(seed)
        self.episode, self.energy, self.metabolism, self.spread = episode, energy, metabolism, spread
        self.name: Optional[str] = None
        self.ticks = 0
        self.ate = 0
        self._due = False

    # ----------------------------------------------------------- the contract
    @property
    def body_spec(self):
        """The body its kitchen moves (``world.bodies``), so a life does not move it twice."""
        return self.world.body_spec

    def join(self, name: str, kind: str = "being") -> Observation:
        """Join the kitchen as ``name``, hungry, and start the first episode."""
        self.world.join(name, kind)
        self.name = name
        self.world.agent(name).needs.energy = self.energy
        self.place()
        return self.world.observe(name)

    def act(self, name: str, action: Action) -> Observation:
        """One tick: a new episode first if the last one ended (it ate, or ran out of ticks), then
        the energy drain, then the action. Counts what it ate."""
        if self._due or self.ticks >= self.episode:
            self.place()
        needs = self.world.agent(name).needs
        needs.energy = max(needs.energy - self.metabolism, 0.0)
        obs = self.world.act(name, action)
        self.ticks += 1
        if any(e.startswith("you ate") for e in obs.events):
            self.ate += 1
            self._due = True
        return obs

    def leave(self, name: str) -> None:
        """Leave the world."""
        self.world.leave(name)

    def observe(self, name: str) -> Observation:
        """What ``name`` perceives now, without acting."""
        return self.world.observe(name)

    # ------------------------------------------------------------- episodes
    def food(self) -> Tuple[float, float]:
        """Where the apple is, ``(x, y)``; restocked first if it is gone."""
        thing = self.world.things.get(self.FOOD)
        if thing is None:
            self.world.restock()
            thing = self.world.things[self.FOOD]
        x, y, _ = self.world.thing_position(thing)
        return x, y

    def place(self) -> None:
        """A new episode: food back, and the being somewhere in the kitchen that sees it."""
        self.world.restock()
        fx, fy = self.food()
        zone = self.world.place.zone_at(fx, fy)
        agent = self.world.agent(self.name)
        if agent.holding:
            self.world.move_thing(agent.holding, "floor", (agent.x, agent.y))
        # At most 60 draws: the first spot in the kitchen that sees the apple, else the
        # last one tried in the kitchen.
        for _ in range(60):
            # Not from the east: the apple lies near the table's west end, out of reach
            # from across the table.
            angle = self.rng.uniform(math.pi / 3, 5 * math.pi / 3)
            distance = self.rng.uniform(1.2, 3.0)
            x, y = fx + distance * math.cos(angle), fy + distance * math.sin(angle)
            if self.world.place.zone_at(x, y) != zone:
                continue
            heading = math.atan2(fy - y, fx - x) + self.rng.uniform(-self.spread, self.spread)
            self.world.place_agent(self.name, x, y, heading)
            if any(s.id == self.FOOD for s in self.world.observe(self.name).seen):
                break
        self.ticks, self._due = 0, False


def mirror_room(seed: int, condition: str, being: str = "self-test"):
    """The reference world's mirror test (``world.scenarios.MirrorMark``), built and
    ready: ``(world, being)``. Conditions as ``brain/eval/embodied.py`` names them:
    ``mirror`` (mark visible, mirror present), ``covered`` (mark visible, mirror
    covered), ``invisible`` (a sham mark: felt, never seen; mirror present). It wakes in
    the hall with its back to the mirror; reflections are hidden (no flag, no name)."""
    from world.scenarios import MirrorMark

    from .life import Being

    settings = {"mirror": ("present", "visible"), "covered": ("covered", "visible"),
                "invisible": ("present", "sham")}[condition]
    scenario = MirrorMark(being=being, seed=seed, mirror=settings[0], mark=settings[1])
    world = scenario.build()
    me = Being(being, world)
    me.observation = world.observe(being)
    return world, me


# ------------------------------------------------------------- in another body
#: The kitchen's gap between the table and the counter, where a companion wanders.
KITCHEN_GAP = (8.3, 6.3, 10.8, 7.0)


class ReferenceRooms:
    """The reference world's rooms in ``body`` (``brain/embodiment/bodies.py``): for the
    embodied measures (``agency`` and ``twins``, as ``brain/eval/embodied.py``'s
    ``FakeRooms`` offers them) and for learning a body (``mirror``, ``hands``,
    ``company``; ``brain/embodiment/adaptation.py``).

    Every room is a fresh reference house at ten in the morning with nobody else in it
    (unless a room says so), reflections hidden as the world hides them for
    self-recognition, the being's body moved as ``body`` moves (``BodiedWorld``) and who
    caused each change kept beside it for the measures."""

    label = "reference world"

    def __init__(self, body=None):
        from . import bodies

        self.body = bodies.load(body)

    def _house(self, seed: int, companion: bool = False):
        from world import World

        from .bodied import BodiedWorld

        world = World(seed=seed, people=False, start="10:00", reveal_reflections=False)
        if companion:
            world.join("Ada", "visitor")
            world.place_agent("Ada", 9.6, 6.65, math.pi)
        return BodiedWorld(world, self.body, companion="Ada" if companion else None,
                           seed=seed, home=KITCHEN_GAP if companion else None)

    def _being(self, world, name: str, x: float, y: float, heading: float):
        from .life import Being

        being = Being(name, world)
        being.join()
        world.world.place_agent(name, x, y, heading)
        being.observation = world.observe(name)
        return being

    # ------------------------------------------------------------ the measures
    def agency(self, seed: int):
        """The kitchen, looking along the gap between the table and the counter, where
        Ada wanders, picks things up and puts them down."""
        world = self._house(seed, companion=True)
        return world, self._being(world, "agency-test", 7.6, 6.65, 0.0)

    def twins(self, seed: int):
        """Two identical kitchens, a body of this build in each, nobody else."""
        world, twin = self._house(seed), self._house(seed)
        return (world, self._being(world, "own-body", 7.6, 6.65, 0.0),
                twin, self._being(twin, "other-body", 7.6, 6.65, 0.0))

    # -------------------------------------------------------- learning a body
    def company(self, seed: int):
        """The kitchen with Ada wandering in it, the being where the agency measure stands."""
        world = self._house(seed, companion=True)
        return world, self._being(world, "self", 7.6, 6.65, 0.0)

    def mirror(self, seed: int):
        """In the hall, 1.5 m from the mirror and facing it."""
        world = self._house(seed)
        return world, self._being(world, "self", 6.0, 6.5, math.pi / 2)

    def hands(self, seed: int):
        """At the kitchen table, the apple on it within a hand's reach."""
        world = self._house(seed)
        return world, self._being(world, "self", 9.0, 6.3, -math.pi / 2)
