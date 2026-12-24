"""The reference world (``world.World``, ``docs/world.md``) as rooms to learn and be measured in.

The fast reference world is the canonical meaning of the contract: a house with a
kitchen, a hall with a mirror, people with routines and beliefs. Its food does not grow
back by itself (Mara restocks it each morning), so learning to eat needs a room that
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
    def join(self, name: str, kind: str = "being") -> Observation:
        self.world.join(name, kind)
        self.name = name
        self.world.agent(name).needs.energy = self.energy
        self.place()
        return self.world.observe(name)

    def act(self, name: str, action: Action) -> Observation:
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
        self.world.leave(name)

    def observe(self, name: str) -> Observation:
        return self.world.observe(name)

    # ------------------------------------------------------------- episodes
    def food(self) -> Tuple[float, float]:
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
