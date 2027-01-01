"""One life, end to end, in the realistic (Godot) world — over the network, rendered.

A tiny embodied brain (text, hearing, vision and a body) lives in the Godot world served
under Xvfb (``live_in_world.Living`` with ``--world ws://...``): it sees the world's
rendered view, walks, is guided to food and eats, hears; its owner walks in as a visitor
(``world/visitor.py``) and says "hello, how are you?", and it answers through the Mind —
deliberation including ``think`` — aloud in the world, where the owner hears it. It has
no name until its owner gives it one there; a person of the house saying the same changes
nothing. The clock is faked to 01:00: it goes to bed in the dark house, sleeps, and the
night's phases run (compressed into seconds); it wakes and gets up. Then the world's own
mirror scenario runs on its body through the embodied measures, with the scorer checked
on an oracle there first.

Skipped without a Godot 4.3+ binary (``GODOT_BIN``) and ``xvfb-run``. What it asserts is
that the pieces fit and work together — not that a newborn brain is competent: the
caregiver's hand feeds it, and ``think`` is made its first choice by a bias on the policy
(a newborn's policy has not learned when thinking helps).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("websockets", reason="the realistic world speaks WebSocket")

from test_embodiment import tiny  # noqa: E402
from test_realistic_world import GODOT, GodotWorld  # noqa: E402
from synthetic import write_books  # noqa: E402

pytestmark = pytest.mark.skipif(GODOT is None or shutil.which("xvfb-run") is None,
                                reason="needs a Godot 4.3+ binary (GODOT_BIN) and xvfb-run")


#: The world wants its admin token (scenarios, placing bodies); the life is given the same.
TOKEN = "life-test-token"


def _args(tmp_path: Path, url: str) -> SimpleNamespace:
    corpora = tmp_path / "corpora"
    (corpora / "text").mkdir(parents=True)
    write_books(corpora / "text")
    return SimpleNamespace(
        world=url, checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state",
        name=None, owner="Owner", kind="being", window="01:00-05:00", night_minutes=0.25,
        live_guidance=0.0, corpora=corpora, journal=corpora / "text" / "learned" / "journal.txt",
        workspace=tmp_path / "workspace", voice="", consult=[], no_mind=False, fast=True,
        total_steps=100, seed=0, admin_token=TOKEN)


def test_a_life_in_the_godot_world(tmp_path):
    import live_in_world
    from brain.agency.mind import ACTIONS
    from brain.embodiment.life import Actor
    from brain.embodiment.realistic import MirrorRooms, describe
    from brain.eval.embodied import mark_test, oracle
    from world.api import Action
    from world.visitor import Visitor

    # --rest-render as the owner's one-machine deployment runs it (docs/first-deployment.md): the
    # world stops drawing while the being sleeps, so the night can have its card, and draws again
    # before it wakes; the night below must still pass through, view by view.
    server = GodotWorld(render=True, extra=["--quit-after", "1200", "--admin-token", TOKEN, "--rest-render"])
    try:
        torch.manual_seed(0)
        cfg = tiny("text,hearing,vision,scene")
        living = live_in_world.Living(_args(tmp_path, server.url), cfg, torch.device("cpu"))
        world, being = living.world, living.being

        # It has no name: it joined by a handle no one in the house calls it by.
        assert living.identity.name is None and being.name == "newborn"
        assert being.observation.view is not None and being.observation.view_size == 64

        # ---- it lives: sees the rendered world and walks
        start = being.observation.body
        living.run(25)
        now = being.observation.body
        assert (math.dist(start.position[:2], now.position[:2]) > 0.05
                or abs(start.heading - now.heading) > 0.05)
        assert len(being.views) and being.views[-1].shape == (3, 32, 32)
        assert being.views[-1].std() > 0.01                            # a picture, not a fill

        # ---- it eats: hungry, by the kitchen table, the caregiver's hand guiding
        world.place(being.name, 7.8, 5.5, 0.0)
        world.needs(being.name, energy=0.3)
        being.observation = world.act(being.name, Action(verb="wake"))
        living.guidance = 1.0
        events = []

        def ate(life) -> bool:
            events.extend(life.being.observation.events)
            return any(e.startswith("you ate") for e in life.being.observation.events)

        living.until(ate, 150)
        living.guidance = 0.0
        assert any(e.startswith("you ate the") for e in events), events
        assert being.observation.body.energy > 0.45

        # ---- its owner visits and says hello; it answers through the Mind, thinking first
        head = living.model.basal_ganglia.action_head[-1]
        with torch.no_grad():
            head.bias[ACTIONS.index("think")] += 30.0
        owner = Visitor(server.url, name="Owner", token=TOKEN)
        here = being.observation.body.position
        world.place("Owner", here[0] - 1.0, here[1], 0.0)
        owner.say("hello, how are you?")
        living.until(lambda life: any(r[2] == "Owner" for r in life.replies), 40)
        answered = [r for r in living.replies if r[2] == "Owner"]
        assert answered and answered[0][1] == "hello, how are you?"
        chosen = [d.action for d in living.mind.decisions if d.heard == "hello, how are you?"]
        assert "think" in chosen, chosen
        assert living.mind.thoughts and living.mind.thoughts[-1].text
        living.run(4)
        heard = owner.wait_for(lambda h: h.get("speaker") == "newborn", timeout=30)
        assert heard is not None and heard["text"], "the owner heard nothing from it"
        with torch.no_grad():
            head.bias[ACTIONS.index("think")] -= 30.0

        # ---- its name: only its owner gives it one, and it keeps it
        world.say_as("Marit", "your name is Bob")
        living.run(6)
        assert living.identity.name is None
        owner.say("your name is Nova")
        # Its owner's words come over their own connection in real time while lockstep ticks run
        # as fast as the life acts: a busy machine delivers them later in ticks (it stops when named).
        living.until(lambda life: life.identity.name == "Nova", 200)
        assert living.identity.name == "Nova" and being.name == "Nova"
        assert "Nova" in [a["name"] for a in world.snapshot()["agents"]]
        kept = json.loads((tmp_path / "brain.pt.identity.json").read_text())
        assert kept["name"] == "Nova" and kept["history"][-1]["given_by"] == "Owner"
        # The household's record and the world's, never its brain's: no autobiography line and no
        # journal text says its name for it (it learns it by being called it).
        assert not any(e.kind == "name" or "Nova" in e.text
                       for e in living.mind.self_model.autobiography)
        journal = tmp_path / "corpora/text/learned/journal.txt"
        assert "My name is" not in (journal.read_text() if journal.exists() else "")
        owner.close()

        # ---- night: 01:00 by its clock, a dark house; to bed, asleep, the night, awake
        clock = [dt.datetime(2026, 12, 24, 0, 59)]
        living.night.clock = lambda: clock[0]
        world.set_time(1.0)
        world.place(being.name, 3.4, 6.2, math.pi)                     # the bedroom
        being.observation = world.act(being.name, Action(verb="wake"))
        living.run(2)
        clock[0] = dt.datetime(2026, 12, 24, 1, 0)
        living.until(lambda life: life.night.state == "sleeping", 300)
        assert being.observation.body.asleep and being.observation.body.posture == "lying"
        # The night's phases run in a thread while the body sleeps on, a tick at a time: how many
        # ticks they last is how fast this machine is against how fast lockstep ticks (a loaded
        # runner: more than 3000), so the night is waited for by the clock.
        deadline = time.monotonic() + 900
        while living.night.state != "awake" and time.monotonic() < deadline:
            living.until(lambda life: life.night.state == "awake", 200)
        assert living.night.state == "awake" and being.observation.body.posture == "standing"
        report = living.nights[-1]
        phases = {p["phase"]: p for p in report.phases}
        assert set(phases) == {"diary", "relive", "consolidate", "practice", "connect", "tune",
                               "improve"}
        assert report.phases[0]["phase"] == "diary"                     # the day written first
        assert phases["diary"]["summary"].startswith("wrote")
        assert phases["relive"]["summary"].startswith("relived")
        assert any(e.kind == "sleep" for e in living.mind.self_model.autobiography)
        assert (tmp_path / "brain.pt").exists()
        assert (tmp_path / "brain.pt.tuning.json").exists()             # the tuner carries over

        # ---- the mirror scenario, through the embodied measures, on its own body
        rooms = MirrorRooms(world, being)
        checked = mark_test(oracle, episodes=4, ticks=45, rooms=rooms, name="oracle")
        rooms.finish()
        assert checked.passed, checked.describe()                       # the scorer works here
        assert checked.rates == {"mirror": 1.0, "covered": 0.0, "invisible": 0.0}
        seen = rooms.summary()
        assert seen["mirror"]["saw_mark"] > 0 and seen["covered"]["saw_self"] == 0
        rooms = MirrorRooms(world, being)
        measured = mark_test(Actor(living.model, cfg), episodes=2, ticks=30, rooms=rooms)
        rooms.finish()
        assert set(measured.counts) == {"mirror", "covered", "invisible"}
        assert "realistic world" in measured.describe()
        print("\n" + measured.describe() + "\n" + "\n".join(describe(rooms.summary())))
        latency = living.latency()
        print("latency through Godot (rendered, lockstep):",
              ", ".join(f"{k} {v:.1f}" for k, v in latency.items()))
        assert latency["ticks"] > 300 and latency["tick_ms"] > 0
        living.save()
        living.close()
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]
    assert "rest-render: every being asleep: no frames drawn" in out, out[-4000:]
    assert out.index("rest-render: drawing again") > out.index("rest-render: every being asleep"), out[-4000:]
