"""The large house's pastimes, with the being's own verbs: instruments that sound, and its
exploring, logged (``docs/houses.md``, "The large house").

* **The piano** (``piano``, the library's music corner) sounds a note when it is played or
  touched within reach: ``play`` / ``touch`` ``piano`` plays the next note of a C major scale,
  ``piano:<note>`` (``C4`` .. ``B5``) that note. The note is a sound in the world's audio, as
  the radio's music is: a ``piano`` noise at the piano, heard by everyone in earshot as
  ``Sound("piano")`` (walls and doors soften it), and the player is told which note.
* **The drum** (``drum``, the playroom) the same, louder: ``Sound("drum")``.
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


class Pastimes:
    """The pastimes of one ``World`` (see the module)."""

    def __init__(self, world):
        self.world = world
        self.next_note: Dict[str, int] = {}
        self.visited: Dict[str, Dict[str, Set[str]]] = {}
        self.played: List[Dict[str, object]] = []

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
        """``play`` on an instrument; True when it was one."""
        furn, note = self.instrument(target)
        return furn is not None and self.sound(agent, furn, note)

    def touch(self, agent, kind: str, obj) -> bool:
        """``touch`` on an instrument; True when it was one."""
        if kind == "furniture" and obj.kind in LOUDNESS:
            return self.sound(agent, obj)
        return False

    # ------------------------------------------------------------- exploring --
    def _seen(self, agent) -> Dict[str, Set[str]]:
        return self.visited.setdefault(agent.name, {"rooms": set(), "containers": set()})

    def tick(self) -> None:
        """Each tick: a being's first time in a room is noted."""
        world = self.world
        for agent in world.agents.values():
            if agent.kind != "being" or not agent.present:
                continue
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
        """What has been played lately, and where each being has been."""
        return {"played": list(self.played[-10:]),
                "visited": {name: {k: sorted(v) for k, v in seen.items()} for name, seen in self.visited.items()}}
