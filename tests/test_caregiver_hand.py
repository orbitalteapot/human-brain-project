"""The caregiver's hand over time (brain/embodiment/caregiver.py's Hand): it goes round what it hits,
opens the doors indoors and sees more of the house than one that wanders at random."""

import random

from brain.embodiment import caregiver
from world.world import World


def _live(act, seed, ticks=1500):
    rng, world = random.Random(seed), World(seed=seed, start="09:00", eyes=False)
    obs = world.join("nova")
    knocks, cells, opened = 0, set(), False
    for _ in range(ticks):
        obs = world.act("nova", act(obs, rng=rng))
        knocks += any(e.startswith("you bumped into") for e in obs.events)
        opened |= "you opened the door" in obs.events
        cells.add((int(obs.body.position[0]), int(obs.body.position[1])))
    return knocks, len(cells), opened


def test_the_hand_goes_places_without_walking_into_walls():
    for seed in (1, 2):
        old, new = _live(caregiver.guide, seed), _live(caregiver.Hand(), seed)
        assert new[0] < old[0] / 4 and new[1] > old[1] and new[2]


def test_needs_come_first():
    world = World(seed=1, start="09:00", eyes=False)
    obs, plain = world.join("nova"), caregiver.guide
    obs.body.energy = 0.2
    hand = caregiver.Hand()(obs, rng=random.Random(0))
    assert (hand.target, hand.verb, hand.turn) == (None, "none", plain(obs, rng=random.Random(0)).turn)
