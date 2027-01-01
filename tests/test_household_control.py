"""Household modes for experiments, and whom the being answers.

* ``world/household_control.py`` and the people of both worlds: ``normal``, ``quiet``,
  ``elsewhere`` and ``away``, per person or all, set with the world's admin message (the
  admin token required), each change an event the world reports and the being notices
  as it would (people leaving the room it is in);
* ``brain/embodiment/addressee.py``: a researcher's line naming the being beats later
  household chatter; a line between two people is not answered; a remark said to the
  room is not answered; the owner's line wins ties; one person speaking to it is
  answered as before.

Each mode is checked over a scripted minute (or a few) of the reference world, and
``quiet`` and ``elsewhere`` in the realistic world (Godot) too.
"""

from __future__ import annotations

import contextlib
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain.embodiment.addressee import Addressee, Weights, session_participants
from world.api import Action, Heard, Observation, Seen
from world.household_control import check_step, household_status, run_step, set_household
from world.world import World

MINUTE = 300                        # ticks of 0.2 s


# ------------------------------------------------------------------ the reference world --
def _house(start: str = "18:00", where: str = "kitchen", seed: int = 5) -> World:
    """The evening house (Marit and Tobias in the living room, Ingrid and Nora in the kitchen),
    and Ada, the being, in ``where``."""
    world = World(seed=seed, start=start)
    world.join("Ada")
    x, y = world.place.waypoints[where]
    world.place_agent("Ada", x + 0.6, y - 0.3, 3.14)
    return world


def _live(world: World, ticks: int, say=None):
    """Ada lives ``ticks`` (saying ``say[i]`` on tick i): what she heard from others,
    the events she felt, and where the people were each tick."""
    heard, events, zones = [], [], []
    for i in range(ticks):
        obs = world.act("Ada", Action(say=(say or {}).get(i)))
        heard += [(obs.tick, h.speaker, h.text) for h in obs.heard if not h.own]
        events += obs.events
        zones.append({p.agent.name: world.place.zone_at(p.agent.x, p.agent.y) if p.agent.present else "away"
                      for p in world.people.values()})
    return heard, events, zones


def test_normal_is_the_household_as_it_was():
    world = _house()
    heard, _, _ = _live(world, MINUTE)
    assert heard, "in the evening someone talks within a minute"
    assert household_status(world)["mode"] == "normal" and not household_status(world)["events"]


def test_quiet_they_stay_start_nothing_and_answer_only_the_being():
    world = _house()
    reply = set_household(world, "quiet", by="R03")
    assert reply["ok"] and reply["event"]["mode"] == "quiet" and reply["event"]["by"] == "R03"
    assert reply["event"]["people"] == ["Marit", "Tobias", "Ingrid", "Nora"]
    heard, _, zones = _live(world, MINUTE)
    assert heard == [], heard                                    # no greeting, no routine line
    assert zones[-1]["Nora"] == "kitchen" and zones[-1]["Marit"] == "living room"   # they stay
    assert not any(p.playing for p in world.activities.screens.values()), "nothing was put on"
    # A visitor's question to one of them goes unanswered; the being's is answered.
    world.join("Anna", "visitor")
    nora = world.agent("Nora")
    world.place_agent("Anna", nora.x + 1.0, nora.y, 3.14)
    world.say("Anna", "Nora, what are you cooking?")
    heard, _, _ = _live(world, 40)
    assert not [h for h in heard if "cooking" not in h[2]], heard
    world.place_agent("Ada", nora.x - 1.0, nora.y, 0.0)
    heard, _, _ = _live(world, 40, say={2: "Nora, where is the ball?"})
    answers = [text for _, who, text in heard if who in ("Nora", "")]
    assert answers and "ball" in answers[0], heard
    # Back to normal: they talk again.
    set_household(world, "normal")
    assert household_status(world)["mode"] == "normal"


def test_quiet_people_do_not_talk_over_a_visitor_speaking_to_the_being():
    world = _house()
    set_household(world, "quiet")
    nora = world.agent("Nora")
    world.place_agent("Ada", nora.x + 1.0, nora.y, 3.14)
    world.join("Anna", "visitor")
    world.place_agent("Anna", nora.x + 1.0, nora.y + 0.8, 3.14)
    lines = []
    for i in range(120):
        if i == 2:
            world.say("Anna", "Ada, now I will tell you a long story about the garden and the "
                              "apple trees, so please listen to me for a little while.")
        obs = world.act("Ada", Action(say="Nora, where is the ball?") if i == 0 else Action())
        lines += [(obs.tick, h.speaker or "?", h.text) for h in obs.heard if not h.own]
    anna = world.agent("Anna")
    story = next(t for t, who, text in lines if "long story" in text)
    answer = [t for t, who, text in lines if "ball" in text and who != "Anna"]
    assert answer, lines
    assert answer[0] > anna.speaking_until, "Nora waited until the visitor had finished"
    assert answer[0] > story


def test_elsewhere_they_leave_the_room_and_keep_out_of_it():
    world = _house()
    reply = set_household(world, "elsewhere")                    # the room: the being's
    assert reply["event"]["room"] == "kitchen"
    heard, events, zones = _live(world, 5 * MINUTE)
    out = next(i for i, z in enumerate(zones) if "kitchen" not in z.values())
    assert out < MINUTE, "out of the kitchen within a minute"
    assert not any("kitchen" in z.values() for z in zones[out:]), "nobody came back in"
    assert all(v != "away" for v in zones[-1].values()), "they are still at home"
    assert sum("left the kitchen" in e for e in events) == 2, events      # Ingrid and Nora
    moved = [e for e in household_status(world)["events"] if e["kind"] == "moved"]
    assert {e["person"] for e in moved if e["from"] == "kitchen"} == {"Ingrid", "Nora"}
    # Nora's dinner is cooked in the kitchen: her steps there were skipped, and a model
    # hosting her cannot send her in either.
    nora = world.person("Nora")
    nora.host(True)
    ok, why = nora.host_goal({"do": "go", "to": "kitchen"})
    assert not ok and "kitchen" in why
    nora.host(False)
    # Back to normal: someone comes back in, and the being notices.
    set_household(world, "normal")
    _, events, zones = _live(world, 5 * MINUTE)
    assert any("kitchen" in z.values() for z in zones)
    assert any("came into the kitchen" in e for e in events), events


def test_elsewhere_immediate_names_a_room_for_some_people_only():
    world = _house(where="living")
    reply = set_household(world, "elsewhere", people=["Marit"], room="living", immediate=True)
    assert reply["event"]["room"] == "living room" and reply["event"]["people"] == ["Marit"]
    assert world.place.zone_at(world.agent("Marit").x, world.agent("Marit").y) != "living room"
    obs = world.act("Ada", Action())
    assert any("left the living room" in e for e in obs.events), obs.events
    people = household_status(world)["people"]
    assert people["Marit"]["mode"] == "elsewhere" and people["Tobias"]["mode"] == "normal"
    assert household_status(world)["mode"] == "mixed"
    _, _, zones = _live(world, MINUTE)
    assert all(z["Marit"] != "living room" for z in zones) and zones[-1]["Tobias"] == "living room"


def test_away_they_walk_out_and_stay_out_until_normal():
    world = _house(start="17:20")
    set_household(world, "away")
    heard, events, zones = _live(world, 5 * MINUTE)
    gone = next(i for i, z in enumerate(zones) if all(v == "away" for v in z.values()))
    assert gone > 10, "they walked out, they did not vanish"
    assert not any(v != "away" for z in zones[gone:] for v in z.values()), "nobody came back"
    assert heard == [], heard
    assert any(e.endswith("left the kitchen") for e in events)
    # Nora's evening at home (17:30) begins without her while the household is away.
    world.run(15 * 60)
    assert not world.agent("Nora").present and world.person("Nora").routine == "nora_home"
    set_household(world, "normal")
    _, events, zones = _live(world, 5 * MINUTE)
    assert zones[-1]["Nora"] != "away" and zones[-1]["Ingrid"] != "away", zones[-1]
    assert world.person("Nora").mode == "normal"


def test_away_immediate_for_one_person():
    world = _house()
    reply = set_household(world, "away", people="Tobias", immediate=True)
    assert reply["event"]["people"] == ["Tobias"]
    assert not world.agent("Tobias").present and world.agent("Marit").present
    tobias = world.person("Tobias")
    tobias.host(True)
    assert tobias.host_goal({"do": "go", "to": "garden"})[0] is False
    tobias.host(False)
    set_household(world, "normal", people=["Tobias"], immediate=True)
    assert world.agent("Tobias").present


def test_bad_requests_are_refused():
    world = _house()
    with pytest.raises(ValueError, match="no household mode"):
        set_household(world, "silent")
    with pytest.raises(ValueError, match="not of the household"):
        set_household(world, "quiet", people=["Bob"])
    with pytest.raises(ValueError, match="no room"):
        set_household(world, "elsewhere", room="attic")
    empty = World(seed=1, start="18:00")
    with pytest.raises(ValueError, match="no being"):
        set_household(empty, "elsewhere")


def test_a_hosted_person_in_quiet_speaks_only_to_answer_the_being():
    world = _house()
    set_household(world, "quiet")
    nora = world.person("Nora")
    nora.host(True)
    ok, why, _ = nora.host_say("Shall we put a film on?")
    assert not ok and "quiet" in why
    ok, why = nora.host_goal({"do": "talk", "to": "Ingrid"})
    assert not ok and "quiet" in why
    nora.host(False)


def test_a_scenarios_script_outranks_the_mode():
    world = _house()
    set_household(world, "quiet")
    world.person("Nora").do([("say", "Look what I found!")])
    heard, _, _ = _live(world, 10)
    assert any("Look what I found!" in text for _, _, text in heard)


def test_a_protocol_step():
    assert check_step({"mode": "quiet"}) == []
    assert check_step({"mode": "elsewhere", "room": "living room", "people": ["Marit"]}, ["Marit", "Tobias"]) == []
    problems = check_step({"mode": "loud", "room": "kitchen", "people": ["Bob"], "extra": 1}, ["Marit"])
    assert len(problems) == 4, problems
    assert check_step({}) and check_step({"mode": "quiet", "immediate": "yes"})
    world = _house()
    row = run_step(world, {"mode": "away", "people": ["Tobias"], "immediate": True}, by="protocol")
    assert row["kind"] == "household" and row["data"]["event"]["people"] == ["Tobias"]
    assert row["data"]["household"]["people"]["Tobias"]["mode"] == "away"


# ---------------------------------------------------------------- over the socket --
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def serving(world, token):
    import uvicorn

    from world.server import create_app

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(world, "lockstep", 1.0, admin_token=token),
                                           host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("the server did not start")
        time.sleep(0.02)
    try:
        yield f"ws://127.0.0.1:{port}/ws"
    finally:
        server.should_exit = True
        thread.join(10)


def test_the_admin_message_wants_the_token():
    pytest.importorskip("websockets")
    token = "k" * 48
    world = _house()
    with serving(world, token) as url:
        with pytest.raises(PermissionError):
            set_household(url, "quiet", token="wrong")
        with pytest.raises(PermissionError):
            set_household(url, "quiet", token="")
        assert world.person("Marit").mode == "normal"
        reply = set_household(url, "quiet", people=["Marit", "Tobias"], token=token, by="R01")
        assert reply["ok"] and reply["event"]["people"] == ["Marit", "Tobias"]
        assert world.person("Marit").mode == "quiet" and world.person("Nora").mode == "normal"
        status = household_status(url, token=token)
        assert status["mode"] == "mixed" and status["events"][-1]["by"] == "R01"
        with pytest.raises(ValueError, match="no household mode"):
            set_household(url, "loud", token=token)
        import json
        import urllib.request

        local = urllib.request.build_opener(urllib.request.ProxyHandler({}))     # never a proxy
        state = json.loads(local.open(url.replace("ws://", "http://").replace("/ws", "/api/state"),
                                      timeout=10).read())
        assert state["household_modes"]["people"]["Marit"]["mode"] == "quiet"


# -------------------------------------------------------------------- addressee --
def _obs(tick, heard, seen=()):
    return Observation(agent="Nova", tick=tick, clock=10.0, day=1, seen=list(seen), heard=list(heard),
                       sounds=[], body=None, events=[])


def _person(name, bearing, distance, facing):
    return Seen(id=name, kind="person", name=name, bearing=bearing, distance=distance,
                state={"posture": "standing", "facing": facing})


def test_a_researchers_line_naming_it_beats_later_household_chatter():
    ears = Addressee()
    anna = Heard("Anna", "Nova, what colour is the cup?", 0.3, 1.0, 0.5)
    marit = Heard("Marit", "The tomatoes are coming along.", -1.2, 3.5, 0.22)
    seen = [_person("Anna", 0.3, 1.0, 0.1), _person("Marit", -1.2, 3.5, 2.8)]
    said = ears.choose(_obs(10, [anna, marit], seen), name="Nova", owner="Owner")
    assert said is anna
    scores = {s["speaker"]: s for s in ears.explain()}
    assert scores["Anna"]["chosen"] and scores["Anna"]["cues"]["names_it"] == 1.0
    # The chatter goes on in the next moments; it is heard, not answered.
    for tick in (11, 15, 30):
        assert ears.choose(_obs(tick, [Heard("Marit", "I like the house when it's quiet.", -1.2, 3.5, 0.22)], seen),
                           name="Nova", owner="Owner") is None
    # Anna goes on without its name: still answered (a reply to it).
    assert ears.choose(_obs(40, [Heard("Anna", "And the other one?", 0.3, 1.0, 0.5)], seen),
                       name="Nova", owner="Owner").speaker == "Anna"


def test_a_line_between_two_people_is_not_answered():
    ears = Addressee()
    seen = [_person("Marit", 1.0, 4.0, 2.6), _person("Tobias", 1.3, 4.5, 2.9)]
    ears.choose(_obs(1, [Heard("Tobias", "I found a beetle in the garden.", 1.3, 4.5, 0.18)], seen), name="Nova")
    assert ears.choose(_obs(5, [Heard("Marit", "Tobias, shall we play ball?", 1.0, 4.0, 0.2)], seen),
                       name="Nova") is None                       # calls Tobias
    assert ears.choose(_obs(9, [Heard("Tobias", "Yes! I'll get it.", 1.3, 4.5, 0.18)], seen),
                       name="Nova") is None                       # answers Marit
    # With no name said, a speaker far off with their back turned is not talking to it.
    assert ears.choose(_obs(200, [Heard("Marit", "Where did I put my gloves?", 1.0, 5.0, 0.17)],
                            [_person("Marit", 1.0, 5.0, 3.1)]), name="Nova") is None
    # "the owner" in a line is no one's name: the deflection answering it is for it.
    ears.names.add("owner")
    ears.choose(_obs(898, [Heard("Nova", "What are you?", own=True)]), name="Nova")
    deflection = Heard("Marit", "That's a question for the owner.", 0.0, 1.5, 0.4)
    assert ears.choose(_obs(900, [deflection]), name="Nova") is deflection


def test_the_owners_line_wins_ties_and_one_speaker_is_answered_as_before():
    ears = Addressee()
    owner = Heard("Owner", "what are you doing?", 0.0, 2.0, 0.33)
    guest = Heard("Guest", "what are you doing?", 0.0, 2.0, 0.33)
    assert ears.choose(_obs(1, [owner, guest]), owner="Owner") is owner
    equal = Addressee(Weights(owner=0.0, recency=0.0))            # an exact tie: still the owner's
    assert equal.choose(_obs(1, [owner, guest]), owner="Owner") is owner
    # One person speaking, as before: answered, whoever they are, named or not.
    for line in (Heard("Ada", "hello", 0.4, 3.0, 0.25), Heard("", "is anyone there?", 0.0, 6.0, 0.14),
                 Heard("Marit", "Good morning!", 0.0, 2.0, 0.66)):
        assert Addressee().choose(_obs(3, [line]), name=None, owner="Owner") is line
    # Deterministic: the same moments, the same choices.
    def run():
        ears = Addressee()
        return [getattr(ears.choose(_obs(t, lines), name="Nova", owner="Owner"), "text", None)
                for t, lines in ((1, [owner, guest]), (2, [Heard("Marit", "Tobias, come here", 0, 3, 0.25)]))]
    assert run() == run()


def test_a_remark_said_to_the_room_is_heard_not_answered():
    """The household says things to no one as they go about their day ("I'll be in the
    garden for a while."). Answering each began a conversation the being had not chosen
    (``docs/soak.md``, finding A). Such an aside is heard, not answered, when others are about
    and the speaker is across the room or turned away; face to face (close, turned to it), or
    alone with it, the same remark is said to it and answered. Its words decide nothing: a
    greeting or a question said to the room is an aside as any remark is, and the same line face
    to face is answered. So is the same remark once they are talking, its owner's, or a
    participant's."""
    marit = _person("Marit", 0.0, 1.0, 0.0)                         # close, and facing it
    across = _person("Marit", 0.4, 2.6, 0.0)                        # across the room, facing it
    turned = _person("Marit", 0.0, 1.0, 2.5)                        # close, turned away
    tobias = _person("Tobias", 1.3, 4.0, 2.9)                       # someone else about
    lines = ("I'll be in the garden for a while.", "This book is all about clouds.", "Dinner's on.",
             "Good morning! I brought fresh bread.", "Shall we have coffee and waffles?", "Come and sit down, everyone.")
    for line in lines:
        for seen, distance in ((across, 2.6), (turned, 1.0)):
            ears = Addressee()
            heard = Heard("Marit", line, seen.bearing, distance, 0.6)
            assert ears.choose(_obs(10, [heard], [seen, tobias]), name="Nova") is None, (line, seen.distance)
            assert ears.explain()[0]["cues"]["aside"] == 1.0
            ears = Addressee()                                      # alone with her: said to it
            assert ears.choose(_obs(10, [heard], [seen]), name="Nova") is heard, (line, seen.distance)
            assert ears.explain()[0]["cues"]["alone"] == 1.0 and ears.explain()[0]["cues"]["aside"] == 0.0
        ears = Addressee()                                          # face to face: said to it
        said = ears.choose(_obs(10, [Heard("Marit", line, 0.0, 1.0, 1.0)], [marit, tobias]), name="Nova")
        assert said is not None and said.text == line, line
        assert ears.explain()[0]["cues"]["aside"] == 0.0
    # Talking with her: her remark is part of it. After it speaks to no one, a reply too.
    ears = Addressee()
    ears.choose(_obs(10, [Heard("Marit", "Hello, Nova!", 0.0, 1.0, 1.0)], [marit, tobias]), name="Nova")
    assert ears.choose(_obs(20, [Heard("Marit", "That was a good lunch.", 0.0, 1.0, 1.0)], [marit, tobias]),
                       name="Nova") is not None
    assert ears.choose(_obs(400, [Heard("Marit", "That was a good lunch.", 0.0, 2.6, 0.6)], [across, tobias]),
                       name="Nova") is None                         # a minute later, across the room: an aside
    ears.choose(_obs(500, [Heard("Nova", "ball", own=True)]), name="Nova")
    assert ears.choose(_obs(510, [Heard("Marit", "I'll be in the garden for a while.", 0.0, 2.6, 0.6)],
                            [across, tobias]), name="Nova") is not None
    # Its owner's and a participant's remarks are for it, as before.
    for speaker, kwargs in (("Owner", {"owner": "Owner"}), ("Anna", {"participants": {"Anna"}})):
        line = Heard(speaker, "The snow came early this year.", 0.0, 2.0, 0.33)
        assert Addressee().choose(_obs(3, [line], [tobias]), name="Nova", **kwargs) is line


def test_no_word_list_chooses_whom_it_answers_or_what_its_name_is():
    """Nothing in the addressee reads a word's meaning: no list of greetings or words of address is
    left in it, and a word everyone says at the start of lines (not only to it) does not become its
    name, however often it is said to it; its name is the word said at a line's edge to it, not to
    others."""
    import brain.embodiment.addressee as module

    assert not hasattr(module, "_LEADS") and not hasattr(module, "_TO_SOMEONE")
    ears = Addressee()
    seen = [_person("Owner", 0.0, 1.0, 0.0)]
    for tick in range(0, 60, 10):                                  # "Okay" to it, and to others alike
        ears.choose(_obs(tick, [Heard("Owner", "Okay, Nova, come here.", 0.0, 1.0, 0.5)], seen), owner="Owner")
        ears.choose(_obs(tick + 5, [Heard("Marit", "Okay, Tobias, come here.", 1.0, 6.0, 0.1)],
                         seen + [_person("Marit", 1.0, 6.0, 3.0)]), owner="Owner")
    assert ears.own_name == "nova" and ears.called_it.get("okay", 0) <= 2 * ears.elsewhere.get("okay", 0)


def test_session_participants_come_from_the_open_sessions():
    record = SimpleNamespace(open_sessions={"s-1": {"participants": [
        {"name": "Anna", "role": "researcher"}, {"name": "Marit", "role": "household"}]}})
    assert session_participants(SimpleNamespace(record=record)) == {"Anna"}
    assert session_participants(None) == set()
    ears = Addressee()
    lines = [Heard("Anna", "what do you see?", 0.0, 2.5, 0.28), Heard("Ingrid", "what do you see?", 0.0, 2.5, 0.28)]
    assert ears.choose(_obs(1, lines), owner="Owner", participants={"Anna"}).speaker == "Anna"


def test_a_life_answers_the_line_said_to_it(tmp_path, monkeypatch):
    """In a life: a researcher's line naming it is answered over the household's chatter
    in the same moment, and a line from one of them to another is not answered."""
    import torch

    import live_in_world
    from brain.embodiment.fake_world import FakeWorld

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_embodiment import tiny

    script = {2: [Heard("Anna", "Kit, look at the cup.", 0.2, 1.0, 0.5),
                  Heard("Marit", "The tomatoes are coming along.", 2.0, 4.0, 0.2)],
              4: [Heard("Tobias", "I found a beetle.", 2.2, 4.5, 0.18)],
              60: [Heard("Marit", "Tobias, shall we play ball?", 2.0, 4.0, 0.2)]}

    class House(FakeWorld):
        n = 0

        def _with(self, obs):
            House.n += 1
            obs.heard = list(obs.heard) + script.get(House.n, [])
            return obs

        def act(self, name, action):
            return self._with(super().act(name, action))

        def observe(self, name):
            return self._with(super().observe(name))

    monkeypatch.setattr(live_in_world, "world_factory",
                        lambda spec, cfg, seed=0, realtime=False: (lambda i: House(seed=4, chatter=0.0)))
    args = SimpleNamespace(
        world="fake", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state",
        name="Kit", kind="being", window="01:00-05:00", corpora=tmp_path / "corpora",
        journal=tmp_path / "journal.txt", workspace=tmp_path / "workspace", voice="",
        consult=[], no_mind=False, fast=True, total_steps=100, seed=0, owner="Owner")
    living = live_in_world.Living(args, tiny("text,scene"), torch.device("cpu"))
    # Its name is never handed to it: it learns it by being called it. Here it already has been
    # (as often as it takes), so a line calling it Kit is one it knows is for it.
    from brain.embodiment.addressee import NAME_EVIDENCE

    living.addressee.called_it["kit"] = NAME_EVIDENCE
    assert living.addressee.own_name == "kit"
    living.run(ticks=64)
    answered = [speaker for _, _, speaker, _ in living.replies]
    assert "Anna" in answered and "Marit" not in answered, living.replies



def test_the_life_keeps_the_names_it_knows_and_the_words_it_met_across_a_restart(tmp_path):
    """Two more things the life held only in memory: the names its addressee has heard people
    go by (``names_other``), and the words its computer met, with how often (what it wonders
    about), with its last look-ups. Saved with the rest of its state, they are back after a
    restart from the same folders."""
    import live_in_world
    import torch
    from test_embodiment import tiny

    args = SimpleNamespace(
        world="fake", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state",
        name="Kit", kind="being", window="01:00-05:00", corpora=tmp_path / "corpora",
        journal=tmp_path / "journal.txt", workspace=tmp_path / "workspace", voice="",
        consult=[], no_mind=False, fast=True, total_steps=100, seed=0, owner="Owner")
    cfg = tiny("text,scene")
    living = live_in_world.Living(args, cfg, torch.device("cpu"))
    obs = Observation(agent="Kit", tick=1, clock=10.0, day=0,
                      heard=[Heard("Anna", "the quokka sleeps under the eucalyptus", 0.0, 1.0, 1.0)])
    living.addressee.choose(obs, name="Kit", owner="Owner")
    living.computer.observe(obs)
    assert "anna" in living.addressee.names and living.computer.vocabulary["quokka"] == 1
    living.save()
    living.close()

    again = live_in_world.Living(args, cfg, torch.device("cpu"))
    try:
        assert "anna" in again.addressee.names
        assert again.computer.vocabulary["quokka"] == 1 and "eucalyptus" in again.computer.wondering()
    finally:
        again.close()


# ------------------------------------------------------------- the realistic world --
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_realistic_world import GodotWorld, needs_godot  # noqa: E402


@pytest.fixture(scope="module")
def _evening():
    world = GodotWorld(extra=["--start", "18:00"])
    yield world
    out = world.output()
    world.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


@pytest.fixture
def godot_evening(_evening, request):
    yield _evening
    _evening.after(request.node)          # what the test connected closed; a fresh world after a failure


def _godot_in_kitchen(client):
    """The day as usual, and Ada in the kitchen beside Nora (who is cooking)."""

    client.scenario("day")
    set_household(client, "normal")
    client.join("Ada")
    nora = next(a for a in client.snapshot()["agents"] if a["name"] == "Nora")
    assert nora["zone"] == "kitchen"
    client.place("Ada", nora["x"] - 1.0, nora["y"], 0.0)
    return nora


def _godot_live(client, ticks, say=None, every=10):
    heard, events, zones = [], [], []
    for i in range(ticks):
        obs = client.act("Ada", Action(say=(say or {}).get(i)))
        heard += [(obs.tick, h.speaker, h.text) for h in obs.heard if not h.own]
        events += obs.events
        if i % every == 0:
            zones.append({p["name"]: p["zone"] for p in client.household()["people"]})
    return heard, events, zones


@needs_godot
def test_godot_quiet(godot_evening):
    client = godot_evening.client(timeout=60)
    _godot_in_kitchen(client)
    reply = set_household(client, "quiet", by="R03")
    assert reply["ok"] and reply["event"]["mode"] == "quiet" and reply["event"]["by"] == "R03"
    assert client.hello()["household_modes"]["mode"] == "quiet"
    assert {p["mode"] for p in client.household()["people"]} == {"quiet"}
    heard, _, zones = _godot_live(client, MINUTE)
    assert heard == [], heard
    assert zones[-1]["Nora"] == "kitchen" and zones[-1]["Marit"] == "living room"
    heard, _, _ = _godot_live(client, 40, say={2: "Nora, where is the ball?"})
    assert any("ball" in text for _, _, text in heard), heard
    set_household(client, "normal")
    client.leave("Ada")
    client.close()


@needs_godot
def test_godot_elsewhere(godot_evening):
    client = godot_evening.client(timeout=60)
    _godot_in_kitchen(client)
    with pytest.raises(PermissionError):
        set_household(godot_evening.url, "elsewhere", token="not the token")
    reply = set_household(godot_evening.url, "elsewhere", token=godot_evening.token)
    assert reply["event"]["room"] == "kitchen"
    heard, events, zones = _godot_live(client, 5 * MINUTE)
    out = next(i for i, z in enumerate(zones) if "kitchen" not in z.values())
    assert out * 10 < MINUTE, zones[:12]
    assert not any("kitchen" in z.values() for z in zones[out:]), "nobody came back in"
    assert all(v != "away" for v in zones[-1].values())
    assert sum("left the kitchen" in e for e in events) == 2, events
    status = household_status(client)
    assert status["mode"] == "elsewhere"
    assert {e["person"] for e in status["events"] if e["kind"] == "moved" and e["from"] == "kitchen"} == {"Ingrid", "Nora"}
    set_household(client, "normal")
    _, events, zones = _godot_live(client, 5 * MINUTE)
    assert any("kitchen" in z.values() for z in zones)
    assert any("came into the kitchen" in e for e in events), events
    client.leave("Ada")
    client.close()
