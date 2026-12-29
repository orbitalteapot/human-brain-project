"""What a body is in the world: its parts that others can see, its marks, its needs.

The needs are the being's interoception. They move in natural units per hour of world
time, so a simulated day and a real one feel the same to the body:

=========  ===========================================================================
energy     falls 0.055/h awake (+0.05/h at a full walk), 0.025/h asleep; eating an
           apple +0.2, bread +0.3, water +0.02. Nothing is eaten above 0.97.
rest       falls 1/16 per h awake (+0.03/h at a full walk); rises asleep: 1/7 per h
           lying in a bed, 0.09/h lying elsewhere, 0.07/h asleep sitting. At 0 the
           body falls asleep where it is.
warmth     drifts (time constant 15 min) towards its surroundings: 0.5 indoors by day,
           0.42 at night, 0.5 in the garden by day, 0.18 at night, less in rain; a lit
           hearth adds up to +0.35 within 3 m; lying in a bed +0.12; walking +0.05.
pain       bumps 0.05 + 0.15 x speed/1.4, a fall +0.35, a burn +0.5; decays with a
           90 s time constant.
health     falls 0.2/h starving (energy 0), 0.1/h too cold (<0.2) or hot (>0.85),
           0.05/h in strong pain (>0.6); recovers 0.05/h when fed, warm and not hurting
           (twice that asleep). Below 0.1 the body faints. Nothing in this world dies.
=========  ===========================================================================

**What the needs do to the body** (both worlds, the house's own rules: ``pace`` and
``stumbling``, ``world.gd`` the same). A hungry body (energy below ``HUNGRY``) walks
slower, the hungrier the slower, down to half its speed at ``STARVED`` and below; an
exhausted one (rest below ``EXHAUSTED``) walks at half speed and, at rest 0, falls asleep
where it is. A tired one (rest below ``TIRED``) stumbles more: bumping into something it
falls at two thirds of the speed it otherwise would, twice as often. A meal relieves hunger
(eating gives its energy: bread 0.3, a cooked meal more), and food eaten is brought back
each morning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

#: Below this energy a body is hungry and walks slower, down to half speed at ``STARVED``.
HUNGRY = 0.3
STARVED = 0.05
#: Below this rest a body walks at half speed (and at 0 it falls asleep where it is).
EXHAUSTED = 0.1
#: Below this rest a body is tired and stumbles more (``stumbling``).
TIRED = 0.2
#: A tired body falls at this share of the speed it otherwise would, this many times as often.
TIRED_FALL_SPEED = 2.0 / 3.0
TIRED_FALL_CHANCE = 2.0

FRONT_PLACES = ("forehead", "cheek", "nose", "chin", "chest")
FACE_PLACES = ("forehead", "cheek", "nose", "chin")


@dataclass
class Mark:
    """Something on a body's skin: seen on the side it is on, felt only by touch there."""

    text: str = "red spot"
    place: str = "forehead"
    visible: bool = True           # a sham mark is felt but cannot be seen

    def describe(self) -> str:
        """The mark in words: "red spot on the forehead"."""
        return f"{self.text} on the {self.place}"

    @property
    def front(self) -> bool:
        """Whether it is on the front of the body (the face or the chest): where a mirror or
        someone facing it sees it."""
        return self.place in FRONT_PLACES


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if value < lo else hi if value > hi else value


@dataclass
class Needs:
    """The body's needs, each from 0 to 1, and how they move with time (see the module)."""

    energy: float = 0.8
    rest: float = 0.9
    health: float = 1.0
    warmth: float = 0.5
    pain: float = 0.0

    def update(self, seconds: float, *, asleep: bool, posture: str, in_bed: bool,
               speed: float, surroundings: float) -> List[str]:
        """Move every need on by ``seconds``; returns what the body noticed happening."""
        hours = seconds / 3600.0
        walk = min(max(speed, 0.0) / 1.4, 1.5)
        events: List[str] = []
        if asleep:
            self.energy -= 0.025 * hours
            if posture == "lying":
                self.rest += (1.0 / 7.0 if in_bed else 0.09) * hours
            else:
                self.rest += 0.07 * hours
        else:
            self.energy -= (0.055 + 0.05 * walk) * hours
            self.rest -= (1.0 / 16.0 + 0.03 * walk) * hours
        target = surroundings + (0.12 if (in_bed and posture == "lying") else 0.0) + 0.05 * walk
        self.warmth += (target - self.warmth) * min(seconds / 900.0, 1.0)
        self.pain *= math.exp(-seconds / 90.0)
        damage = 0.0
        if self.energy <= 0.0:
            damage += 0.2
        if self.warmth < 0.2 or self.warmth > 0.85:
            damage += 0.1
        if self.pain > 0.6:
            damage += 0.05
        if damage:
            self.health -= damage * hours
        elif self.energy > 0.3 and 0.3 < self.warmth < 0.75 and self.pain < 0.3:
            self.health += (0.1 if asleep else 0.05) * hours
        self.energy = _clamp(self.energy)
        self.rest = _clamp(self.rest)
        self.warmth = _clamp(self.warmth)
        self.pain = _clamp(self.pain)
        self.health = _clamp(self.health)
        return events

    def hurt(self, amount: float) -> None:
        """Add ``amount`` of pain (a bump, a fall, a burn), up to 1."""
        self.pain = _clamp(self.pain + amount)


def pace(needs: Optional["Needs"]) -> float:
    """How fast the body can walk for what it needs, from 0.5 to 1: half speed exhausted
    (rest below ``EXHAUSTED``); hungry (energy below ``HUNGRY``), slower the hungrier, to
    half at ``STARVED``."""
    if needs is None:
        return 1.0
    scale = 0.5 if needs.rest < EXHAUSTED else 1.0
    if needs.energy < HUNGRY:
        scale = min(scale, 0.5 + 0.5 * max(needs.energy - STARVED, 0.0) / (HUNGRY - STARVED))
    return scale


def stumbling(needs: Optional["Needs"], fall_speed: float, fall_chance: float) -> Tuple[float, float]:
    """The speed at or above which a bump may knock the body over, and how often it does: as
    its body has them, or, tired (rest below ``TIRED``), at ``TIRED_FALL_SPEED`` of that speed
    and ``TIRED_FALL_CHANCE`` times as often (at most always)."""
    if needs is None or needs.rest >= TIRED:
        return fall_speed, fall_chance
    return fall_speed * TIRED_FALL_SPEED, min(1.0, fall_chance * TIRED_FALL_CHANCE)
