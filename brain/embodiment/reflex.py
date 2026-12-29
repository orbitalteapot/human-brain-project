"""The withdrawal reflex: what a body does about a knock before its brain has learned to.

A young motor cortex moves almost at random, and nothing else keeps it off a wall it has
just hit: it breaks contact, walks into the same place again, and is hurt each time. A body
that touches something hard draws back by itself (the spinal withdrawal reflex) and guards
what hurts. So here: when it is told it bumped into something, it steps back from it for a
few ticks; for ``KEEP`` seconds it does not walk on into where it was stopped; and it moves
more slowly while in pain. It uses only what the body feels (its own place and heading, what
it bumped into, its pain). The knock and its pain are felt and remembered as before.

The step back is shown to the brain as the caregiver's hand is, so it learns to do it; a
walk held back is credited to nobody.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import List, Optional, Tuple

from world.api import TICK_SECONDS, Action, Observation

BACK_TICKS = 3        # how long it draws back
BACK_SPEED = 0.35     # how fast, of its full speed
KEEP = 30.0           # seconds a place it was stopped at is kept away from
AHEAD, ASIDE = 0.35, 0.7   # metres before and beside such a place where it is held back
GUARD = 0.5           # the share of its speed it gives up at a pain of 0.6 or more


class Withdrawal:
    """One body's reflex: call it each tick with what it feels and what it is about to do."""

    def __init__(self) -> None:
        self.stops: List[Tuple[float, float, float, int]] = []   # x, y, direction, until tick
        self.back = 0
        self.way = 0.0                    # the direction (world) it was going when it was stopped
        self._going: Optional[float] = None

    def __call__(self, obs: Observation, action: Action) -> Tuple[Action, str]:
        """The action to send, and what the reflex did: "" nothing, "back" or "held"."""
        body = obs.body
        if body.posture != "standing" or body.asleep or body.busy:
            self.back, self._going = 0, None
            return action, ""
        x, y = float(body.position[0]), float(body.position[1])
        if self._going is not None and any(e.startswith("you bumped into") for e in obs.events):
            self.way, self.back = self._going, BACK_TICKS
            self.stops.append((x, y, self.way, obs.tick + int(KEEP / TICK_SECONDS)))
        self.stops = [s for s in self.stops if obs.tick < s[3] <= obs.tick + int(KEEP / TICK_SECONDS)][-16:]
        if self.back > 0:
            self.back -= 1
            away = self.way + math.pi - body.heading
            return self._sent(body, Action(forward=BACK_SPEED * math.cos(away), strafe=BACK_SPEED * math.sin(away),
                                           say=action.say, look=action.look)), "back"
        pace = 1.0 - GUARD * min(max(float(body.pain), 0.0) / 0.6, 1.0)
        c, s = math.cos(body.heading), math.sin(body.heading)
        f, r = float(action.forward) * pace, float(action.strafe) * pace
        dx, dy = c * f - s * r, s * f + c * r
        held = False
        for sx, sy, way, _ in self.stops:
            wx, wy = math.cos(way), math.sin(way)
            ahead = (sx - x) * wx + (sy - y) * wy
            aside = abs(-(sx - x) * wy + (sy - y) * wx)
            toward = dx * wx + dy * wy
            if -0.1 <= ahead < AHEAD and aside < ASIDE and toward > 0.0:
                dx, dy, held = dx - toward * wx, dy - toward * wy, True
        if held or pace < 1.0:
            action = replace(action, forward=c * dx + s * dy, strafe=-s * dx + c * dy)
        return self._sent(body, action), "held" if held else ""

    def _sent(self, body, action: Action) -> Action:
        moving = math.hypot(action.forward, action.strafe) > 1e-3
        self._going = body.heading + math.atan2(action.strafe, action.forward) if moving else self._going
        return action
