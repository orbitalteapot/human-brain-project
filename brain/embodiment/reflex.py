"""The withdrawal reflex: what a body does about a knock before its brain has learned to.

A young motor cortex moves almost at random, and nothing else keeps it off a wall it has
just hit: it breaks contact, walks into the same place again, and is hurt each time. A body
that touches something hard draws back by itself (the spinal withdrawal reflex) and guards
what hurts. So here: when it is told it bumped into something, it steps back from it for a
few ticks; for ``KEEP`` seconds it does not walk on into where it was stopped; and it moves
more slowly while in pain. The knock and its pain are felt and remembered as before.

**Only what the body feels, from its own body** (never its world's position or heading, which no
body senses: ``docs/brain-anatomy.md``, "No built-in GPS"). Which way the knock came from, in its
body's frame: the bearing of what it touched where it sees it (the touch's ``Contact.other``, the
thing in view by that id: its bearing from the eyes plus the eyes' angle in the head), else the way
its own last move went (the action it sent: its efference copy). Where the place it was stopped is
now, relative to its body: from there, moved back by its own felt speed (``Body.speed``) along the
way each move it sent went, in its body's frame; once it has turned away from it by its own turning
(the turns it sent, ``TURNED_AWAY`` in all), it is free of it, as it is once ``KEEP`` seconds pass,
and once its world has put it elsewhere (``carried``: its perceiver felt it carried off).

The step back is shown to the brain as the caregiver's hand is, so it learns to do it; a
walk held back is credited to nobody.

**A bias, at the brainstem's strength** (``brain/regions/instincts.py``: its withdrawal). Each call
takes the reflex's ``strength`` now, its gain times how much of it is left at the body's age: of a
walk towards where it was knocked that share is taken away, the step back is that share of
``BACK_SPEED`` added to what the body was about to do, and pain slows it by that share of ``GUARD``.
At birth (1) it does what it always did; as the cortex takes over it fades, and the body's own
choice outvotes it; 0 (switched off) it does nothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

from world.api import TICK_SECONDS, Action, Observation

BACK_TICKS = 3        # how long it draws back
BACK_SPEED = 0.35     # how fast, of its full speed
KEEP = 30.0           # seconds a place it was stopped at is kept away from
AHEAD, ASIDE = 0.35, 0.7   # metres before and beside such a place where it is held back
GUARD = 0.5           # the share of its speed it gives up at a pain of 0.6 or more
#: How much turning it sent since a knock (the turn commands, summed with their signs: turning back
#: undoes it) frees it of where it was stopped: it faces elsewhere, and walks on.
TURNED_AWAY = 4.0
#: A thing it touched counts as where the knock came from only within this many metres of its eyes.
REACH = 2.0


@dataclass
class Stop:
    """A place it was stopped at, relative to its body (``Withdrawal``): ``ahead`` and ``aside``
    (metres, in its body's frame as it was when knocked: forward, left) from its body to the place,
    ``way`` the direction it was knocked from (radians in that frame), how much turning it has sent
    since (``turned``) and the tick it is forgotten at (``until``)."""

    way: float
    until: int
    ahead: float = 0.0
    aside: float = 0.0
    turned: float = 0.0


class Withdrawal:
    """One body's reflex: call it each tick with what it feels and what it is about to do."""

    def __init__(self) -> None:
        self.stops: List[Stop] = []
        self.back = 0
        self.away = 0.0                   # the direction (its body's frame) it was knocked from
        #: The direction (its body's frame) the last move it sent went, once it has moved.
        self._going: Optional[float] = None

    def __call__(self, obs: Observation, action: Action, strength: float = 1.0,
                 carried: bool = False) -> Tuple[Action, str]:
        """The action to send, and what the reflex did: "" nothing, "back" or "held". ``strength``: the
        reflex's now (the module docstring); 0 or less, the action as it was and nothing remembered.
        ``carried``: its world put it elsewhere this moment (``Perceiver.carried``, as a body feels
        being carried off): no place it was stopped at is near it any more."""
        if carried:
            self.stops, self.back = [], 0
        body = obs.body
        strength = max(float(strength), 0.0)
        if strength <= 0.0 or body.posture != "standing" or body.asleep or body.busy:
            self.back, self._going = 0, None
            return action, ""
        share = min(strength, 1.0)
        self._moved(body)
        if self._going is not None and any(e.startswith("you bumped into") for e in obs.events):
            self.away, self.back = self._knocked_from(obs, self._going), BACK_TICKS
            self.stops.append(Stop(self.away, obs.tick + int(KEEP / TICK_SECONDS)))
        self.stops = [s for s in self.stops if obs.tick < s.until <= obs.tick + int(KEEP / TICK_SECONDS)
                      and abs(s.turned) < TURNED_AWAY][-16:]
        pace = 1.0 - share * GUARD * min(max(float(body.pain), 0.0) / 0.6, 1.0)
        # The move it is about to make, in its body's frame: forward, and to its left.
        f, r = float(action.forward) * pace, float(action.strafe) * pace
        did = ""
        if self.back > 0:
            self.back -= 1
            wx, wy = math.cos(self.away), math.sin(self.away)
            toward = max(f * wx + r * wy, 0.0)
            f, r = f - share * (toward + BACK_SPEED) * wx, r - share * (toward + BACK_SPEED) * wy
            did = "back"
        else:
            for stop in self.stops:
                wx, wy = math.cos(stop.way), math.sin(stop.way)
                ahead = stop.ahead * wx + stop.aside * wy
                aside = abs(-stop.ahead * wy + stop.aside * wx)
                toward = f * wx + r * wy
                if -0.1 <= ahead < AHEAD and aside < ASIDE and toward > 0.0:
                    f, r, did = f - share * toward * wx, r - share * toward * wy, "held"
        if did or pace < 1.0:
            action = replace(action, forward=max(min(f, 1.0), -1.0), strafe=max(min(r, 1.0), -1.0))
        return self._sent(action), did

    def _moved(self, body) -> None:
        """Each place it was stopped at, moved relative to its body by the move it last sent: its felt
        speed (``Body.speed``) for a tick along the way that move went (its body's frame)."""
        if self._going is None:
            return
        step = max(float(body.speed), 0.0) * TICK_SECONDS
        dx, dy = step * math.cos(self._going), step * math.sin(self._going)
        for stop in self.stops:
            stop.ahead, stop.aside = stop.ahead - dx, stop.aside - dy

    def _knocked_from(self, obs: Observation, going: float) -> float:
        """The direction (its body's frame) the knock came from: the bearing of what it touched, where
        it sees it within ``REACH`` (the touch's ``other``, the thing in view by that id: its bearing
        from the eyes plus the eyes' angle in the head), else the way its last move went."""
        touched = {c.other for c in (obs.body.contacts or []) if c.kind == "bump" and c.other}
        yaw = float((tuple(obs.body.gaze) + (0.0,))[0])
        for seen in obs.seen:
            if seen.id in touched and not seen.reflection and float(seen.distance) <= REACH:
                return math.atan2(math.sin(seen.bearing + yaw), math.cos(seen.bearing + yaw))
        return going

    def _sent(self, action: Action) -> Action:
        """``action``, remembering which way (its body's frame) it sends the body, if it moves at all:
        the way a knock next tick came from; and the turning it sends, for each place it was stopped."""
        moving = math.hypot(action.forward, action.strafe) > 1e-3
        self._going = math.atan2(action.strafe, action.forward) if moving else self._going
        for stop in self.stops:
            stop.turned += float(action.turn)
        return action
