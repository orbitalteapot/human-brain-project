"""The withdrawal reflex (``brain/embodiment/reflex.py``): it draws back from a knock and
does not walk into the same place again, without keeping the body from going elsewhere."""

import math
import random

from brain.embodiment.reflex import BACK_TICKS, Withdrawal
from world.api import Action, Body, Observation
from world.world import World


def _obs(tick, x=0.0, events=(), **body):
    return Observation(agent="b", tick=tick, clock=9.0, day=1, events=list(events),
                       body=Body(position=(x, 0.0, 0.0), **body))


def test_it_draws_back_then_is_held_only_toward_the_place():
    reflex = Withdrawal()
    go = Action(forward=1.0)
    assert reflex(_obs(0), go) == (go, "")
    for tick in range(1, 1 + BACK_TICKS):
        sent, did = reflex(_obs(tick, events=["you bumped into the wall"] if tick == 1 else ()), go)
        assert did == "back" and sent.forward < 0 and abs(sent.strafe) < 1e-6
    sent, did = reflex(_obs(9), go)
    assert did == "held" and abs(sent.forward) < 1e-6
    sent, did = reflex(_obs(10), Action(strafe=0.5))
    assert did == "" and sent.strafe == 0.5
    assert reflex(_obs(10, x=-2.0), go)[1] == ""             # far from it: free
    assert reflex(_obs(400), go)[1] == ""                    # forgotten in time


def test_it_moves_more_slowly_in_pain_and_leaves_a_lying_body_alone():
    assert math.isclose(Withdrawal()(_obs(0, pain=0.6), Action(forward=1.0))[0].forward, 0.5)
    lying = Action(forward=1.0)
    assert Withdrawal()(_obs(0, posture="lying"), lying)[0] is lying


def _knocks(reflexive):
    rng, world, reflex, knocks = random.Random(1), World(seed=1, start="09:00", eyes=False), Withdrawal(), 0
    obs = world.join("b")
    for _ in range(1500):
        f, s, t = (math.tanh(rng.gauss(0, 0.6)) for _ in range(3))
        action = Action(forward=f, strafe=s, turn=t)
        obs = world.act("b", reflex(obs, action)[0] if reflexive else action)
        knocks += sum(e.startswith("you bumped") for e in obs.events)
    return knocks


def test_a_random_walker_is_knocked_far_less_often():
    assert _knocks(True) < 0.5 * _knocks(False)
