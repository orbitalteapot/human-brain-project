"""The withdrawal reflex (``brain/embodiment/reflex.py``): it draws back from a knock and
does not walk into the same place again, without keeping the body from going elsewhere."""

import copy
import math
import random

import pytest

from brain.embodiment.reflex import BACK_TICKS, TURNED_AWAY, Withdrawal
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
    held = copy.deepcopy(reflex)
    reflex(_obs(11), Action(forward=-1.0))                   # it walks back, and feels it
    reflex(_obs(12, speed=2.0), Action(forward=-1.0))
    assert reflex(_obs(13, speed=2.0), go)[1] == ""          # far from it: free
    for tick in range(11, 11 + math.ceil(TURNED_AWAY)):       # it turns away by its own turning
        held(_obs(tick), Action(turn=1.0))
    assert held(_obs(20), go)[1] == ""                       # and is free
    assert Withdrawal()(_obs(400), go)[1] == ""              # forgotten in time


def test_it_reads_nothing_of_where_its_world_says_it_is():
    """No built-in GPS: the same knocks and moves felt, with its world's own position and heading
    anything at all, tick by tick, and it does exactly the same."""
    rng = random.Random(3)
    moves = [Action(forward=rng.uniform(0.2, 1), strafe=rng.uniform(-0.3, 0.3), turn=rng.uniform(-0.2, 0.2))
             for _ in range(40)]

    def lived(scrambled):
        reflex, out = Withdrawal(), []
        for tick, action in enumerate(moves):
            where = dict(position=(rng.uniform(-50, 50), rng.uniform(-50, 50), 0.0),
                         heading=rng.uniform(-3, 3)) if scrambled else {}
            obs = Observation(agent="b", tick=tick, clock=9.0, day=1, body=Body(speed=0.1 * (tick % 3), **where),
                              events=["you bumped into the wall"] if tick % 9 == 4 else [])
            out.append(reflex(obs, action))
        return out
    assert lived(False) == lived(True)
    assert {did for _, did in lived(False)} >= {"back", "held"}


def test_it_draws_back_from_what_it_touched_where_it_sees_it():
    """A knock from a table it sees to its left front: it draws back away from the table, not
    along the way it was going (straight ahead)."""
    from world.api import Contact, Seen

    reflex = Withdrawal()
    reflex(_obs(0), Action(forward=1.0))
    table = Seen(id="table", kind="table", bearing=0.9, distance=1.1, size=1.2)
    knock = Observation(agent="b", tick=1, clock=9.0, day=1, events=["you bumped into the table"], seen=[table],
                        body=Body(gaze=(0.3, 0.0), contacts=[Contact("torso", "table", "bump", 0.0, 40.0)]))
    sent, did = reflex(knock, Action())
    assert did == "back" and sent.forward < 0 and sent.strafe < 0               # back and to its right
    assert math.atan2(-sent.strafe, -sent.forward) == pytest.approx(1.2, abs=1e-6)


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
