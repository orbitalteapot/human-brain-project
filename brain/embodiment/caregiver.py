"""A scripted caregiver: what a parent's hand does for a body that cannot yet act.

Early in life it guides: given what the being perceives (its own observation — nothing
more), it says what to do about its needs — go to food and eat when hungry, to bed and
sleep when tired (or when it is night), to the heater when cold — and otherwise to look
about and turn toward someone speaking. It never speaks for it: no word is put in its mouth
for it to imitate. The being imitates it
(``objective.py``) while the guidance lasts, and guidance fades with age (``life.py``).

It sees only the observation, so it can only guide toward what is in view; to find
something it is not seeing it turns and wanders, as the being would have to.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Optional

from world.api import TICK_SECONDS, Action, Observation, Seen

from .senses import MAX_LOOK, needs

REACH = 0.9
#: What it goes to for each need, by kind (the fake room's and the reference world's).
FOOD = ("apple", "bread")
BED = ("bed",)
WARMTH = ("heater", "hearth", "fire")


def across(seen: Seen) -> float:
    """How far away along the floor: a seen distance is from the eye, and a thing on a
    table half a metre off is a metre from eyes 1.6 m up."""
    return seen.distance * math.cos(seen.elevation)


def _nearest(obs: Observation, kinds) -> Optional[Seen]:
    kinds = (kinds,) if isinstance(kinds, str) else tuple(kinds)
    found = [s for s in obs.seen if s.kind in kinds and not s.reflection]
    return min(found, key=lambda s: s.distance) if found else None


def approach(seen: Seen, near: float = REACH) -> Action:
    """Turn toward ``seen`` and walk to it — attending to it all the way (the target is
    what it is going for, before there is anything to do with it)."""
    turn = max(min(seen.bearing * 2.5, 1.0), -1.0)
    forward = 0.0
    if across(seen) > near * 0.8:
        forward = 1.0 if abs(seen.bearing) < 0.35 else (0.3 if abs(seen.bearing) < 0.8 else 0.0)
        if across(seen) < near + 1.0:
            forward = min(forward, 0.5)          # slow down coming up to it: no running into it
    return Action(forward=forward, turn=turn, target=seen.id)


def ahead(obs: Observation) -> tuple:
    """A look that brings the gaze back toward straight ahead (half the way, at most
    ``MAX_LOOK`` a tick): going somewhere, it looks where it goes — and turning its body
    toward what it sees then also points its feet at it."""
    yaw, pitch = (tuple(obs.body.gaze) + (0.0, 0.0))[:2]
    clamp = lambda v: max(min(-0.5 * float(v), MAX_LOOK), -MAX_LOOK)   # noqa: E731
    return (clamp(yaw), clamp(pitch))


def guide(obs: Observation, night: bool = False, rng: Optional[random.Random] = None) -> Action:
    """The caregiver's action for this moment."""
    action = _guide(obs, night, rng)
    if action.verb == "none" and (action.forward or action.target) and action.look == (0.0, 0.0):
        action.look = ahead(obs)
    return action


def _guide(obs: Observation, night: bool = False, rng: Optional[random.Random] = None) -> Action:
    """The caregiver's choice before the gaze is settled (``guide`` adds that). Asleep, it lets
    the body sleep (by day it wakes it once rested, or to be fed when hunger is high). Awake, the
    most pressing need it can see an answer to wins: bed when tired or at night, food when hungry,
    warmth when cold; it walks there and, once close and facing it, does the verb. A need with
    nothing in view sends it searching. With nothing needed it stands up, turns to whoever speaks
    (saying nothing for it), or wanders and looks about (now and then waving at itself in a mirror)."""
    rng = rng or random
    body = obs.body
    need = needs(body)
    if body.asleep:
        # By day it is woken once rested — or to be fed, when hunger cannot wait.
        return Action(verb="wake") if not night and (body.rest > 0.95 or need["hunger"] > 0.6) \
            else Action()
    goals = []
    if night or need["fatigue"] > 0.7:
        goals.append((BED, "sleep", 1.2, need["fatigue"] + (1.0 if night else 0.0)))
    if need["hunger"] > 0.4:
        goals.append((FOOD, "eat", REACH, need["hunger"]))
    if need["cold"] > 0.3:
        goals.append((WARMTH, None, 1.4, need["cold"]))
    goals.sort(key=lambda g: -g[3])
    for kinds, verb, near, _ in goals:
        seen = _nearest(obs, kinds)
        if seen is None:
            continue
        action = approach(seen, near)
        if across(seen) <= near and abs(seen.bearing) < 0.7 and verb is not None:
            if verb == "sleep" and body.posture == "standing":
                verb = "lie"                     # into bed first; sleep comes lying down
            action.verb, action.target = verb, seen.id
            action.forward = 0.0
        return action
    if goals:                                    # what it needs is not in view: look for it
        return Action(forward=0.3, turn=0.8)
    if body.posture != "standing":
        return Action(verb="stand")
    for heard in obs.heard:
        if not heard.own and heard.speaker:
            # The hand turns it toward the voice; it never speaks for it (no word is put in its
            # mouth to imitate: what it says is its own speech's).
            return Action(turn=max(min(heard.bearing * 2.0, 1.0), -1.0), look=(0.0, 0.0))
    # Nothing needed: wander and look about, wave at whoever is in the mirror.
    reflection = next((s for s in obs.seen if s.reflection and s.kind == "being"), None)
    if reflection is not None and rng.random() < 0.1:
        return Action(verb="wave")
    return Action(forward=0.6 if rng.random() < 0.7 else 0.0,
                  turn=rng.uniform(-0.6, 0.6),
                  look=(rng.uniform(-MAX_LOOK, MAX_LOOK) * 0.5, 0.0))


class Hand:
    """The caregiver's hand on one body, over time. ``guide`` answers one moment and forgets it: it
    wanders at random and walks on into what it has just hit, and the being learns to walk like that.
    A hand that stays with one body goes somewhere instead: to something it can see, stops to look at
    it, then to something else; it opens the doors indoors and goes through. After a knock it turns aside and goes round, and it slows down and
    steers clear beside furniture. Needs, sleep and greetings are ``guide``'s, unchanged. It uses only
    what the body perceives."""

    LOOK = int(3.0 / TICK_SECONDS)        # how long it looks at what it came to
    TRY = int(20.0 / TICK_SECONDS)        # how long it tries to reach one thing
    TIRED_OF = int(90.0 / TICK_SECONDS)   # how long it leaves alone what it has been to, or could not reach
    TURN, ROUND = 4, 8                    # ticks: turning aside after a knock, then walking round
    AROUND = 16                           # ticks: once round, looking for something new
    OUTSIDE = ("front_door", "back_door") # it stays indoors

    def __init__(self) -> None:
        self.goal: Optional[str] = None
        self.since = 0
        self.looking = 0
        self.turned = 0
        self.through = 0
        self.lately: Dict[str, int] = {}
        self.aside = 0
        self.side = 1.0
        self.knocked = -10_000

    def __call__(self, obs: Observation, night: bool = False,
                 rng: Optional[random.Random] = None) -> Action:
        rng = rng or random
        body = obs.body
        if any(e.startswith("you bumped into") for e in obs.events) and body.posture == "standing":
            if obs.tick - self.knocked > int(10.0 / TICK_SECONDS):   # knocked again soon: keep to one side
                self.side = rng.choice((-1.0, 1.0))
            self.knocked, self.aside = obs.tick, self.TURN + self.ROUND
            self._leave(obs.tick)
            self.through = 0
        action = guide(obs, night, rng)
        if body.asleep or body.posture != "standing" or body.busy or action.verb not in ("none", "wave"):
            return action
        if self.aside > 0:
            self.aside -= 1
            turning = self.aside >= self.ROUND
            return self._clear(obs, Action(forward=0.0 if turning else 0.45, turn=self.side if turning else 0.0,
                                           look=ahead(obs)), None)
        if action.target or action.say or action.verb != "none":
            return self._clear(obs, action, action.target)
        need = needs(body)
        if night or need["fatigue"] > 0.7 or need["hunger"] > 0.4 or need["cold"] > 0.3:
            return self._clear(obs, action, None)            # looking for what it needs
        return self._clear(obs, self._wander(obs, rng), self.goal)

    def _leave(self, tick: int) -> None:
        if self.goal is not None:
            self.lately[self.goal] = tick
        self.goal, self.looking = None, 0

    def _wander(self, obs: Observation, rng) -> Action:
        """With nothing in view worth walking to: on through a doorway it is in, else a walk about
        the room, turning now and then and away from what it saw lately."""
        tick = obs.tick
        if self.through > 0:                                 # in a doorway: on, into the next room
            self.through -= 1
            return Action(forward=0.6, look=ahead(obs))
        self.lately = {k: t for k, t in self.lately.items() if 0 <= tick - t < self.TIRED_OF}
        seen = next((s for s in obs.seen if s.id == self.goal and not s.reflection), None)
        if self.goal is not None and (seen is None or tick - self.since > self.TRY):
            self._leave(tick)
            seen = None
        if seen is None:
            choices = [s for s in obs.seen if not s.reflection and s.id not in self.lately and across(s) > 0.3
                       and not (s.kind == "door" and s.id.startswith(self.OUTSIDE))]
            if not choices:                                  # nothing new here: look round, then at it all again
                self.turned += 1
                if self.turned > self.AROUND:
                    self.turned, self.lately = 0, {}
                return Action(turn=0.5 * self.side, look=ahead(obs))
            # A door leads somewhere new, so it is chosen more often than a thing.
            seen = rng.choices(choices, [4.0 if s.kind == "door" else 1.0 for s in choices])[0]
            self.goal, self.since, self.looking, self.turned = seen.id, tick, 0, 0
        door = seen.kind == "door"
        shut = door and seen.state.get("open") is False
        near = REACH if shut else (0.5 if door else max(1.0, 0.5 * float(seen.size) + 0.6))
        if across(seen) <= near and (not door or abs(seen.bearing) < 0.5):
            if shut:
                self.looking += 1
                if self.looking > 5:                         # it does not open: locked, or held
                    self._leave(tick)
                return Action(verb="open", target=seen.id, look=ahead(obs))
            if door:
                self._leave(tick)
                self.through = 6
                return Action(forward=0.6, target=seen.id, look=ahead(obs))
            self.looking += 1
            if self.looking > self.LOOK:
                self._leave(tick)
            return Action(turn=max(min(seen.bearing, 0.5), -0.5), target=seen.id, look=ahead(obs))
        action = approach(seen, near)
        action.forward *= 0.7
        action.look = ahead(obs)
        return action

    @staticmethod
    def _clear(obs: Observation, action: Action, target: Optional[str]) -> Action:
        """``action``, slower and steering away where something else stands close ahead."""
        if action.forward <= 0.0:
            return action
        way = [s for s in obs.seen if s.id != target and not s.reflection and s.size >= 0.4
               and across(s) - 0.5 * min(float(s.size), 1.6) < 0.7 and abs(s.bearing) < 0.7]
        if way:
            closest = min(way, key=across)
            action.forward = min(action.forward, 0.35)
            action.turn = max(min(action.turn - math.copysign(0.4, closest.bearing), 1.0), -1.0)
        return action
