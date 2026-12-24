"""An original world for the being to live in: a body, a home, things, people, days.

``world/api.py`` is the contract with the brain; everything else here is the world.
``World`` is the fast reference world (in process); ``client.RemoteWorld`` reaches a
world served by ``python -m world.server`` over a socket. See ``docs/world.md``.
"""

from .api import (API_VERSION, TICK_SECONDS, VERBS, Action, Body, Contact, Heard, Observation, Seen, Sound,
                  WorldClient)


def __getattr__(name):
    # Imported lazily so ``import world.api`` stays as light as the contract itself.
    if name == "World":
        from .world import World
        return World
    if name == "RemoteWorld":
        from .client import RemoteWorld
        return RemoteWorld
    raise AttributeError(name)


__all__ = ["API_VERSION", "TICK_SECONDS", "VERBS", "Action", "Body", "Contact", "Heard", "Observation", "Seen",
           "Sound", "WorldClient", "World", "RemoteWorld"]
