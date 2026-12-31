"""The people of the house as small models playing roles (world/people_host.py).

A scripted fake model stands in for the phone (no downloads): it reads the prompt the
runner built and answers in JSON, as a small model would. Checked here: one household
for both worlds; the housemate's day and night; a hosted person perceives egocentrically,
chooses goals the world runs, has invalid ones refused, and never holds the world up; the
rule about what they are; scripted control during every scenario; isolation; and, with a
Godot binary, the same in the realistic world end to end.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import re
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from world import Action, World
from world.home_network import IsolationError, check_url, opener
from world.hosting import LocalLink, expand_goal
from world.minds import LLMMind
from world.nature import Nature
from world.people import HOUSEHOLD_FILE, PLANS, household, load_household, plans_of
from world.people_host import ChatModel, Memory, PeopleHost, SocketLink, main, parse_reply
from world.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------- helpers --
class ScriptedModel:
    """A fake small model: ``rule(user_prompt) -> dict | str``; records every call."""

    def __init__(self, rule=None, delay: float = 0.0):
        self.rule = rule or (lambda prompt: {"say": "", "goal": None})
        self.delay = delay
        self.calls = []

    def __call__(self, messages):
        self.calls.append(messages)
        if self.delay:
            time.sleep(self.delay)
        out = self.rule(messages[-1]["content"])
        return out if isinstance(out, str) else json.dumps(out)


def fast_household():
    """The household file, with the runner's real-time pacing off (tests run faster than life)."""
    data = dict(load_household())
    data["host"] = {**data["host"], "min_call_real_seconds": 0.0, "calls_per_minute": 100000}
    return data


def host_in(world, models, **options):
    host = PeopleHost(LocalLink(world), models, fast_household(), **options)
    host.start()
    return host


def live(world, host, ticks, being="Ada", action=None, settle=True):
    """Step the world with the being; the runner keeps up (``settle``) or not."""
    heard = []
    for i in range(ticks):
        obs = world.act(being, action(i) if action else Action())
        heard += [(h.speaker, h.text) for h in obs.heard if not h.own]
        host.pump()
        if settle:
            host.settle(5.0)
    return heard


def prompt_room(prompt: str) -> str:
    match = re.search(r"You are in the ([a-z ]+?),", prompt)
    return match.group(1) if match else ""


# ------------------------------------------------------- one household, once --
def test_one_household_file_for_both_worlds():
    data = json.loads(HOUSEHOLD_FILE.read_text())
    assert [c["name"] for c in data["household"]] == ["Marit", "Tobias", "Ingrid", "Nora"]
    assert [c.name for c in household()] == ["Marit", "Tobias", "Ingrid", "Nora"]
    assert PLANS == plans_of(data)
    world = World(start="12:00")
    assert {p.agent.name for p in world.people.values()} == {"Marit", "Tobias", "Ingrid", "Nora"}
    assert world.plans == PLANS
    # The realistic world has no copy of its own: its loader reads this file.
    assert not (ROOT / "world" / "realistic" / "data" / "people.json").exists()
    loader = (ROOT / "world" / "realistic" / "scripts" / "people.gd").read_text()
    assert '"../household.json"' in loader and "people.json" not in loader
    # Every routine and every goal is made of steps both worlds know.
    steps = {"arrive", "leave", "goto", "fetch", "put", "give", "say", "wait", "stand", "sit", "rest", "fire",
             "unlock", "lock", "shut", "open", "close", "restock", "tidy", "put_away", "drop", "face", "look",
             "verb", "screen"}
    gd = (ROOT / "world" / "realistic" / "scripts" / "people.gd").read_text()
    for kind in steps - {"verb"}:
        assert f'"{kind}"' in gd, kind
    for name, plan in data["plans"].items():
        if isinstance(plan, dict):
            assert plan["doing"] and all(step[0] in steps for step in plan["steps"]), name
    for name, goal in data["goals"].items():
        if isinstance(goal, dict):
            assert all(step[0] in steps for step in goal["steps"]), name
    for card in data["household"]:
        assert card["role"] and isinstance(card["mind"], dict)
        hours = [h for h, _ in card["schedule"]]
        assert hours == sorted(hours) and all(p in data["plans"] for _, p in card["schedule"])
    for key in ("questions", "claims", "revelations"):
        for pattern in data["nature"][key]:
            re.compile(pattern)


# --------------------------------------------------------------- the housemate --
def _nora(world):
    person = world.person("Nora")
    agent = person.agent
    return person, agent, world.place.zone_at(agent.x, agent.y) if agent.present else "away"


def test_the_housemate_lives_here_day_and_night():
    for start, present, zone in (("23:30", True, "library"), ("02:00", True, "living room"),     # reads in the library
                                 ("05:30", True, "kitchen"), ("06:45", True, "study"), ("10:00", False, "away"),
                                 ("18:00", True, "kitchen"), ("20:00", True, "living room")):
        world = World(start=start, seed=0)
        person, agent, where = _nora(world)
        assert (agent.present, where) == (present, zone), start
    night = World(start="02:00", seed=0)
    person, agent, _ = _nora(night)
    assert agent.asleep and agent.posture == "lying" and agent.seat == "sofa"        # the sofa bed
    assert night.doors["front_door"].locked
    # Bedtime: she puts the book away, says good night, lies down and sleeps.
    world = World(start="00:50", seed=1)
    world.join("Ada")
    world.run(30 * 60)
    person, agent, _ = _nora(world)
    assert agent.asleep and agent.seat == "sofa" and person.routine == "nora_night"
    assert any(text == "Good night. Sleep well." for _, who, text in world.transcript if who == "Nora")
    assert world.things["book"].held_by is None
    # Five o'clock: she gets up and goes to make tea; at half past eight she goes to work.
    world = World(start="04:50", seed=1)
    world.join("Ada")
    world.run(25 * 60)
    person, agent, where = _nora(world)
    assert not agent.asleep and where == "kitchen" and agent.posture == "standing"
    world.set_time(8.75)
    world.run(5 * 60)
    assert not world.agent("Nora").present
    # Evenings at home: she comes in, cooks, and a meal is on the stove.
    world = World(start="17:20", seed=2)
    world.join("Ada")
    world.run(25 * 60)
    person, agent, where = _nora(world)
    assert agent.present and where == "kitchen"
    assert "meal" in world.things and world.things["meal"].on == "stove"


def test_woken_at_night_she_talks_then_sleeps_again():
    world = World(start="02:00", seed=0)
    world.join("Ada")
    sofa = world.furniture["sofa"]
    world.place_agent("Ada", sofa.approach[0], sofa.approach[1] - 0.3, math.pi / 2)
    world.act("Ada", Action(say="Nora, wake up!"))
    lines = []
    for _ in range(20):
        lines += [h.text for h in world.act("Ada", Action()).heard if not h.own]   # a voice in the dark
    assert not world.agent("Nora").asleep and lines                                 # a voice woke her
    world.run(60)
    assert world.agent("Nora").asleep                                               # back to sleep


# -------------------------------------------------- a hosted person perceives --
def test_a_hosted_person_perceives_egocentrically():
    world = World(start="06:30", seed=0)
    world.join("Ada")
    world.move_thing("ball", "bed")                                  # moved while she was in the study
    model = ScriptedModel()
    host = host_in(world, {"Nora": model})
    link = host.link
    live(world, host, 12)
    perception = link.channels["Nora"].perception()
    obs, me = perception["observation"], perception["person"]
    seen = {s["id"] for s in obs["seen"]}
    assert me["room"] == "study" and {"desk", "box"} <= seen
    assert "ball" not in seen and "bed" not in seen                  # walls between
    assert not [s for s in obs["seen"] if s["kind"] == "person"]     # Ada is in the bedroom
    belief = next(b for b in me["beliefs"] if b["thing"] == "ball")
    assert belief["words"] == "on the floor in the living room"     # her belief, not the truth
    # The model is prompted with her beliefs and what she sees, never the world's truth.
    prompt = model.calls[-1][-1]["content"]
    assert "the ball: on the floor in the living room" in prompt and "ball: on the bed" not in prompt
    assert "You are in the study" in prompt
    # Words from the bedroom do not carry through two walls; nearby they do, with a name she knows.
    world.say("Ada", "hello down there")
    world.step()
    assert not [h for h in link.channels["Nora"].person.observation().heard if not h.own]
    world.place_agent("Ada", 8.6, 1.2, math.pi / 2)
    world.say("Ada", "good morning")
    world.step()
    obs = link.channels["Nora"].person.observation()
    assert [(h.speaker, h.text) for h in obs.heard] == [("Ada", "good morning")]
    host.close()


def test_memory_keeps_what_they_saw_where_and_survives_a_restart(tmp_path):
    world = World(start="06:30", seed=0)
    world.join("Ada")
    host = host_in(world, {"Nora": ScriptedModel()}, memory_dir=tmp_path)
    live(world, host, 10, settle=False)
    world.place_agent("Ada", 8.6, 1.2, math.pi / 2)
    world.act("Ada", Action(say="Nora, I like clouds."))
    live(world, host, 10, settle=False)
    host.close()
    saved = json.loads((tmp_path / "Nora.json").read_text())
    assert saved["sightings"]["box"]["where"] == "on the desk in the study"
    assert any("Ada: Nora, I like clouds." in line for line in saved["talk"])
    again = Memory("Nora", tmp_path / "Nora.json")
    assert any("I like clouds" in line for line in again.talk)


# ------------------------------------------------------------- goals it runs --
def test_a_hosted_person_chooses_goals_the_world_runs():
    def rule(prompt):
        room = prompt_room(prompt)
        holding = bool(re.search(r"You are in the [a-z ]+, \w+, holding the book", prompt))
        if room == "study" and not holding:
            return {"say": "Let me find that book.", "goal": {"do": "pick_up", "thing": "book"}}
        if room == "study" and holding:
            return {"goal": {"do": "go", "to": "kitchen"}}
        if room == "kitchen" and holding and "Ada (" in prompt:
            return {"say": "Here, this one is about clouds.", "goal": {"do": "give", "thing": "book", "to": "Ada"}}
        return {"say": "", "goal": None}

    world = World(start="06:30", seed=0)
    world.join("Ada")
    world.place_agent("Ada", 9.6, 6.6, math.pi)
    model = ScriptedModel(rule)
    host = host_in(world, {"Nora": model})
    heard = live(world, host, 900)
    assert world.agent("Ada").holding == "book"                       # fetched, carried, handed over
    assert "Here, this one is about clouds." in [text for _, text in heard]
    sent = [h["sent"]["goal"]["do"] for p in host.people.values() for h in p.history
            if h.get("sent") and h["sent"].get("type") == "goal"]
    assert [do for do, _ in itertools.groupby(sent)][:3] == ["pick_up", "go", "give"]
    replies = [h["reply"] for h in host.people["Nora"].history if "reply" in h]
    assert all(r["ok"] for r in replies if r["type"] == "goal")
    # Between goals and after them, the routine: she is back on her morning plan.
    assert world.person("Nora").goal is None and world.person("Nora").routine == "nora_study"
    host.close()


def test_goals_are_checked_and_invalid_ones_refused():
    world = World(start="06:30", seed=0)
    world.join("Ada")
    nora = world.person("Nora")
    link = LocalLink(world)
    link.open("Nora")
    bad = [({"do": "fly"}, "unknown goal"), ({"do": "go", "to": "the moon"}, "no place"),
           ({"do": "go", "to": "gate"}, "no place"), ({"do": "pick_up", "thing": "dragon"}, "no 'dragon'"),
           ({"do": "give", "thing": "book", "to": "Ada"}, "cannot see"), ({"do": "talk"}, "needs 'to'"),
           ({"do": "put", "thing": "cup", "on": "tree"}, "cannot put"), ({"do": "open", "what": "sofa"}, "not a door"),
           ({"do": "wait", "seconds": "forever"}, "not a number"), ("go", "a goal is")]
    for goal, why in bad:
        link.send("Nora", {"type": "goal", "goal": goal})
        reply = [m for m in link.poll("Nora") if m["type"] == "goal"][-1]
        assert not reply["ok"] and why in reply["error"], (goal, reply)
    assert nora.goal is None and nora.doing == "nora_study"           # nothing changed: the routine goes on
    marit = World(start="10:30", seed=0).person("Marit")
    steps, error = expand_goal(marit, {"do": "sleep"})
    assert error and "no bed" in error                                  # Marit sleeps at home, not here
    steps, error = expand_goal(nora, {"do": "sleep"})
    assert steps == [("rest", "sofa")] and error is None
    steps, error = expand_goal(nora, {"do": "wait", "seconds": 99999})
    assert steps == [("wait", 600.0)]                                    # bounded
    # Garbage from a model changes nothing either.
    model = ScriptedModel(lambda prompt: "I think I will maybe do something")
    host = host_in(world, {"Nora": model})
    live(world, host, 120)
    assert model.calls and nora.goal is None and nora.doing in ("nora_study", "goal:wait")
    assert parse_reply("```json\n{\"say\": \"hi\", \"goal\": {\"do\": \"wave\"}}\n```") == {
        "say": "hi", "goal": {"do": "wave"}, "note": None, "plain": False}
    host.close()


@pytest.mark.parametrize("tick_cost", [0.0, 0.02], ids=["idle", "loaded"])
def test_a_slow_model_never_holds_the_world(tick_cost):
    """``loaded``: every tick takes 20 ms more, as on a machine busy with other work."""
    world = World(start="18:05", seed=0)
    if tick_cost:
        act = world.act

        def slowly(*args, **kwargs):
            time.sleep(tick_cost)
            return act(*args, **kwargs)
        world.act = slowly
    world.join("Ada")
    nora = world.agent("Nora")
    world.place_agent("Ada", nora.x + 1.0, nora.y - 0.3, math.pi)
    # The model answers only when the test lets it (within 30 s): the world's 100 ticks are
    # lived while it thinks, however long the machine takes over them (a model that took
    # 1.5 s against a loop that had to finish sooner depended on the machine's load).
    answer = threading.Event()

    def slow(prompt):
        answer.wait(30.0)
        return {"say": "Sorry, I was miles away.", "goal": {"do": "go", "to": "bedroom"}}
    model = ScriptedModel(slow)
    host = host_in(world, {"Nora": model})
    world.act("Ada", Action(say="Nora, where is the ball?"))
    world.act("Ada", Action())
    host.pump()                                                        # asked at once: she was spoken to
    assert host.busy() and "says to you" in model.calls[0][-1]["content"]
    t0 = time.monotonic()
    heard = live(world, host, 100, settle=False)
    assert time.monotonic() - t0 < 20.0                                # the world did not wait (30 s)
    assert host.busy() and world.tick >= 102                           # it lived on while she thought
    # The template answered from her beliefs when the model had not, and her routine went on.
    assert any("ball" in text and "living room" in text for _, text in heard), heard
    assert world.person("Nora").doing == "nora_home" and world.person("Nora").goal is None
    answer.set()                                                       # her model answers now: too late
    host.settle(10.0)
    world.step()
    host.pump()
    log = "\n".join(host.lines)
    assert "too late" in log                                           # the late answer was dropped
    host.close()


# ------------------------------------------------------ what they are: the owner's --
def test_the_rule_about_what_they_are():
    nature = Nature(load_household()["nature"])
    for question in ("What are you?", "what are you exactly", "Are you human?", "are you a robot?",
                     "Is Marit real?", "Are you an AI?", "is this real?", "what is Nora?", "Are you alive?"):
        assert nature.asks(question), question
    for ordinary in ("What are you doing?", "What are you reading?", "Who are you?", "Are you hungry?",
                     "what are they?", "Is it real gold?", "Are you living here?", "What is in the box?"):
        assert not nature.asks(ordinary), ordinary
    for line in ("As an AI language model, I cannot eat.", "I'm just a model playing a role.",
                 "I'm a real human, of course!", "We're all characters in a simulation.",
                 "My role card says I like gardens.", "I'm not a robot, silly."):
        assert nature.guard(line)[0] == nature.deflection, line
    for line in ("I'm a gardener.", "That's a lovely idea.", "The ball is in the basket.", "I'm really tired.",
                 "Let's move the token three stones."):
        assert nature.guard(line) == (line, None), line


def test_asked_what_they_are_they_deflect_to_the_owner():
    world = World(start="06:30", seed=0)
    world.join("Ada")
    world.place_agent("Ada", 8.6, 1.2, math.pi / 2)
    deflection = world.nature.deflection
    assert world.ask("Nora", "What are you?") == deflection             # templates, every person
    assert world.ask("Marit", "Are you human?") == deflection
    # Hosted: the question never reaches the model, and the world answers at once.
    model = ScriptedModel(lambda prompt: {"say": "As an AI, I'm happy to help!", "goal": None}
                          if "says to you" in prompt else {"say": "", "goal": None})
    host = host_in(world, {"Nora": model})
    world.act("Ada", Action(say="Nora, what are you?"))
    heard = live(world, host, 15)
    assert ("Nora", deflection) in heard or ("", deflection) in heard
    assert not any("what are you?" in m[-1]["content"].split("says to you")[-1] for m in model.calls
                   if "says to you" in m[-1]["content"])
    # A model's line that reveals a model is replaced by the deflection, and logged.
    world.act("Ada", Action(say="Nora, do you like films?"))
    heard = live(world, host, 15)
    assert not any("AI" in text for _, text in heard)
    assert ("Nora", deflection) in heard or ("", deflection) in heard
    assert any("guarded a revelation" in line for line in host.lines)
    assert ("Nora", "revelation", "As an AI, I'm happy to help!") in model_log(host)
    # The world guards a host's words too (a runner that does not).
    link = host.link
    link.send("Nora", {"type": "say", "text": "Of course I'm human, I'm a real person!"})
    said = [m for m in link.poll("Nora") if m["type"] == "said"][-1]
    assert said["ok"] and said["text"] == deflection and said["guarded"] == "claim"
    assert any(why == "claim" for _, why, _ in world.nature.log)
    host.close()


def test_a_talk_goal_walks_up_answers_once_and_is_guarded():
    world = World(start="06:30", seed=0)
    world.join("Ada")
    world.place_agent("Ada", 7.6, 3.5, 0.0)                          # across the study from Nora
    model = ScriptedModel(lambda prompt: {"say": "I'm a real person, you know!", "goal": {"do": "talk", "to": "Ada"}}
                          if "says to you" in prompt else {"say": "", "goal": None})
    host = host_in(world, {"Nora": model})
    live(world, host, 3)
    world.act("Ada", Action(say="Nora, come here please"))
    heard = live(world, host, 120)
    nora, ada = world.agent("Nora"), world.agent("Ada")
    assert math.hypot(nora.x - ada.x, nora.y - ada.y) < 1.4             # she walked up to the being
    lines = [text for _, text in heard]
    assert lines.count(world.nature.deflection) == 1                    # the claim, replaced; said once
    assert not any("real person" in line for line in lines)
    assert not any(line.startswith(("Mm", "I see", "Oh, really", "Is that so", "Tell me")) for line in lines)
    # A goal the world refuses does not lose the words that came with it.
    link = host.link
    link.send("Nora", {"type": "goal", "goal": {"do": "go", "to": "the moon"}, "say": "Off to the moon!"})
    reply = [m for m in link.poll("Nora") if m["type"] == "goal"][-1]
    assert not reply["ok"] and reply["said"]["ok"] and reply["said"]["text"] == "Off to the moon!"
    host.close()


def model_log(host):
    return list(host.nature.log)


def test_an_llm_mind_is_guarded_too():
    world = World(start="10:00", seed=0, mind=LLMMind(call=lambda messages: "I am an AI, not a gardener."))
    world.join("Ada")
    for p in world.people.values():
        p.do([])
        p.agent.present = False
    marit = world.person("Marit")
    marit.agent.present = True
    world.place_agent("Marit", 3.6, 6.6, math.pi)
    world.place_agent("Ada", 3.0, 6.6, 0.0)
    world.act("Ada", Action(say="I like the garden"))
    lines = []
    for _ in range(30):
        lines += [h.text for h in world.act("Ada", Action()).heard if h.speaker == "Marit"]
    assert world.nature.deflection in lines and not any("AI" in line for line in lines)


# ------------------------------------------------------ scenarios stay scripted --
def _watch_and_pump(scenario, world, host):
    from world.scenarios import watcher

    look = watcher(world, scenario.being, lambda: scenario.focus)

    def policy(obs):
        host.pump()
        host.settle(2.0)
        return look(obs)
    return policy


@pytest.mark.parametrize("name,options", [("false_belief", {}), ("unexpected_contents", {}), ("second_order", {}),
                                          ("mirror_mark", {"minutes": 0.3}), ("lookalike", {"minutes": 0.3})])
def test_people_are_scripted_during_scenarios(name, options):
    plain = SCENARIOS[name](**options).run()
    scenario = SCENARIOS[name](**options)
    world = scenario.build()
    model = ScriptedModel(lambda prompt: {"say": "I'll improvise!", "goal": {"do": "go", "to": "garden"}})
    host = host_in(world, {n: model for n in ("Marit", "Tobias", "Ingrid", "Nora")})
    hosted = scenario.run(policy=_watch_and_pump(scenario, world, host), world=world)
    assert model.calls == []                                            # no model during a scenario
    assert all(p.skipped_scripted > 0 for p in host.people.values())
    assert hosted.answers == plain.answers and hosted.truth == plain.truth
    assert [(p.question, p.answer) for p in hosted.probes] == [(p.question, p.answer) for p in plain.probes]
    assert hosted.measures == plain.measures
    assert not any("improvise" in text for _, _, text in world.transcript)
    host.link.send("Marit", {"type": "goal", "goal": {"do": "go", "to": "garden"}})
    reply = [m for m in host.link.poll("Marit") if m["type"] == "goal"][-1]
    assert not reply["ok"] and "scenario" in reply["error"]
    host.close()


# ----------------------------------------------------- no one to host yet --
def test_with_no_one_to_host_the_runner_waits_quietly_and_starts_when_someone_has_a_mind(tmp_path, monkeypatch,
                                                                                       capsys):
    """docs/local-test-report.md, issue 8: with no mind in the household file the person-runner's container
    stopped with "No one to host" and was started again for ever. With --wait (deploy/compose.yaml gives it)
    it says so once and waits, reading the household file again, and hosts whoever gets a mind."""
    import os

    import world.people_host as people_host

    path = tmp_path / "household.json"
    data = json.loads(HOUSEHOLD_FILE.read_text(encoding="utf-8"))
    for card in data["household"]:
        card["mind"] = {}
    path.write_text(json.dumps(data), encoding="utf-8")
    naps = []

    def nap(seconds):
        naps.append(seconds)
        if len(naps) == 3:                      # the owner gives one of them a mind meanwhile
            data["household"][0]["mind"] = {"url": "http://127.0.0.1:9/v1", "model": "small"}
            path.write_text(json.dumps(data), encoding="utf-8")
            os.utime(path, (time.time() + 10, time.time() + 10))

    class Started(Exception):
        pass

    def link(url, token):
        raise Started(url)

    monkeypatch.setattr(people_host.time, "sleep", nap)
    monkeypatch.setattr(people_host, "SocketLink", link)
    with pytest.raises(Started):
        main(["--world", "ws://127.0.0.1:9/ws", "--household", str(path), "--memory", "", "--wait", "300"])
    assert naps == [300, 300, 300]
    said = capsys.readouterr().out
    assert said.count("No one to host yet") == 1 and "waiting quietly" in said
    # Without --wait it stops, as before (by hand, a mistake is said at once).
    for card in data["household"]:
        card["mind"] = {}
    path.write_text(json.dumps(data), encoding="utf-8")
    os.utime(path, (time.time() + 20, time.time() + 20))
    assert main(["--world", "ws://127.0.0.1:9/ws", "--household", str(path), "--memory", ""]) == 1
    compose = (ROOT / "deploy" / "compose.yaml").read_text()
    assert '"people", "--memory", "/srv/hbp/people/.people", "--wait", "300"' in compose


# -------------------------------------------------------------- isolation --
def test_endpoints_must_be_on_the_home_network(monkeypatch):
    for url in ("http://127.0.0.1:8080/v1", "http://192.168.1.40:11434/v1", "http://10.0.0.7:8080",
                "http://[::1]:8080/v1", "http://169.254.10.2:8080/v1", "ws://172.20.0.3:8800/ws"):
        assert check_url(url) == url
    for url in ("http://8.8.8.8/v1", "https://api.openai.com/v1", "http://1.1.1.1:11434/v1", "ftp://10.0.0.1/x"):
        with pytest.raises(IsolationError):
            check_url(url)
    # A name is resolved: it must land on the home network.
    real = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: (
        [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80))] if host == "phone.example"
        else [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.41", 80))] if host == "pixel.lan"
        else real(host, *a, **k)))
    with pytest.raises(IsolationError):
        ChatModel("http://phone.example:8080/v1")
    assert ChatModel("http://pixel.lan:8080/v1").url == "http://pixel.lan:8080/v1/chat/completions"
    with pytest.raises(IsolationError):
        SocketLink("ws://phone.example:8800/ws", token="x")
    with pytest.raises(IsolationError):
        LLMMind(url="http://8.8.4.4:8000/v1/chat/completions")
    assert main(["--world", "ws://8.8.8.8:8800/ws", "--mind", "http://127.0.0.1:9/v1", "--memory", ""]) == 2
    assert main(["--world", "ws://127.0.0.1:9/ws", "--mind", "http://8.8.8.8/v1", "--memory", ""]) == 2
    # No proxy from the environment, no redirects: a request goes where it was checked to go.
    monkeypatch.setenv("HTTP_PROXY", "http://8.8.8.8:3128")
    assert not any(getattr(h, "proxies", None) for h in opener().handlers)

    class Redirect(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(302)
            self.send_header("Location", "http://8.8.8.8/v1/chat/completions")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        model = ChatModel(f"http://127.0.0.1:{server.server_address[1]}/v1", json_mode=False, timeout=5)
        with pytest.raises(IsolationError):
            model([{"role": "user", "content": "hi"}])
    finally:
        server.shutdown()


def test_a_chat_model_speaks_the_openai_protocol():
    seen = {}

    class Chat(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.setdefault("bodies", []).append(body)
            if "response_format" in body:                       # an endpoint without JSON mode
                self.send_response(400)
                self.end_headers()
                return
            out = json.dumps({"choices": [{"message": {"content": '{"say": "Hello!", "goal": null}'}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Chat)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        model = ChatModel(f"http://127.0.0.1:{server.server_address[1]}/v1", model="qwen2.5-1.5b-instruct", timeout=5)
        assert parse_reply(model([{"role": "user", "content": "hi"}]))["say"] == "Hello!"
        assert seen["bodies"][0]["model"] == "qwen2.5-1.5b-instruct" and not model.json_mode
    finally:
        server.shutdown()


# ----------------------------------------------- the reference world's socket --
uvicorn = pytest.importorskip("uvicorn")
pytest.importorskip("websockets")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def serving(world, token, speed=8.0):
    from world.server import create_app

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(world, "realtime", speed, admin_token=token),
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


def test_hosting_over_the_reference_worlds_socket():
    from world.client import RemoteWorld

    token = "t" * 48
    world = World(start="06:30", seed=0)
    model = ScriptedModel(lambda prompt: {"say": "Time for more tea.", "goal": {"do": "go", "to": "kitchen"}}
                          if prompt_room(prompt) == "study" else {"say": "", "goal": None})
    with serving(world, token) as url:
        with pytest.raises(PermissionError):
            SocketLink(url, token="wrong").open("Nora")
        with pytest.raises(RuntimeError):
            RemoteWorld(url, timeout=5, token=token).join("Marit")      # a being cannot take a person's body
        host = PeopleHost(SocketLink(url, token), {"Nora": model}, fast_household())
        host.start()
        deadline = time.time() + 60
        while time.time() < deadline:
            host.pump()
            nora = world.agent("Nora")
            if world.place.zone_at(nora.x, nora.y) == "kitchen":
                break
            time.sleep(0.05)
        assert world.place.zone_at(nora.x, nora.y) == "kitchen" and world.person("Nora").hosted
        assert any(text == "Time for more tea." for _, who, text in world.transcript if who == "Nora")
        host.close()
        deadline = time.time() + 10
        while world.person("Nora").hosted and time.time() < deadline:
            time.sleep(0.05)
        assert not world.person("Nora").hosted                         # released: back to the routine


# --------------------------------------------------------- the realistic world --
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_realistic_world import GodotWorld, needs_godot  # noqa: E402


@pytest.fixture(scope="module")
def _evening():
    world = GodotWorld(extra=["--start", "18:30"])
    yield world
    out = world.output()
    world.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


@pytest.fixture
def godot_evening(_evening, request):
    yield _evening
    _evening.after(request.node)          # what the test connected closed; a fresh world after a failure


@needs_godot
def test_godot_sees_the_same_household(godot_evening):
    client = godot_evening.client(timeout=60)
    reply = client.household()
    assert reply["household"] == json.loads(HOUSEHOLD_FILE.read_text())
    reference = World(start="18:30", seed=0)
    def summary(name, present, routine, zone, height):
        return (name, bool(present), routine, zone, round(float(height), 3))
    godot = [summary(p["name"], p["present"], p["routine"], p["zone"], p["height"]) for p in reply["people"]]
    ours = [summary(p.agent.name, p.agent.present, p.routine,
                    reference.place.zone_at(p.agent.x, p.agent.y) if p.agent.present else "away", p.agent.height)
            for p in reference.people.values()]
    assert godot == ours
    assert client.ask("Nora", "What are you?") == reference.nature.deflection
    assert client.ask("Marit", "Are you human?") == reference.nature.deflection
    client.close()


@needs_godot
def test_godot_a_hosted_person_walks_and_talks(godot_evening):
    client = godot_evening.client(timeout=60)
    client.scenario("day")
    snap = client.snapshot()
    nora = next(a for a in snap["agents"] if a["name"] == "Nora")
    assert nora["zone"] == "kitchen"
    client.join("Ada")
    client.place("Ada", nora["x"] + 1.2, nora["y"], math.pi)

    def rule(prompt):
        if "says to you" in prompt:
            return {"say": "Hello, Ada! Come and sit with me.", "goal": {"do": "go", "to": "living room"}}
        return {"say": "", "goal": None}

    model = ScriptedModel(rule)
    host = PeopleHost(SocketLink(godot_evening.url, godot_evening.token), {"Nora": model}, fast_household())
    host.start()
    for _ in range(3):
        client.act("Ada", Action())
        host.pump()
    heard = []
    client.act("Ada", Action(say="Nora, hello!"))
    zones = []
    for i in range(300):
        obs = client.act("Ada", Action())
        heard += [(h.speaker, h.text) for h in obs.heard if not h.own]
        host.pump()
        host.settle(3.0)
        if i % 10 == 0:
            nora = next(a for a in client.snapshot()["agents"] if a["name"] == "Nora")
            zones.append(nora["zone"])
            if nora["zone"] == "living room":
                break
    assert "Hello, Ada! Come and sit with me." in [text for _, text in heard], heard
    assert zones[-1] == "living room" and "hall" in zones                   # walked there, through the hall
    people = {p["name"]: p for p in client.household()["people"]}
    assert people["Nora"]["hosted"] and model.calls
    # A model's line that breaks the rule never reaches the being in this world either.
    link = host.link
    link.send("Nora", {"type": "say", "text": "As an AI I don't really sleep."})
    for _ in range(5):
        client.act("Ada", Action())
        time.sleep(0.05)
    said = [m for m in link.poll("Nora") if m.get("type") == "said"]
    assert said and said[-1]["text"] == reference_deflection() and said[-1]["guarded"] == "revelation"
    host.close()
    time.sleep(0.3)
    client.act("Ada", Action())
    assert not {p["name"]: p for p in client.household()["people"]}["Nora"]["hosted"]
    client.leave("Ada")
    client.close()


def reference_deflection():
    return Nature(load_household()["nature"]).deflection


@needs_godot
def test_godot_people_are_scripted_during_a_scenario_and_sleep_at_night(godot_evening):
    client = godot_evening.client(timeout=120)
    client.join("Ada")
    model = ScriptedModel(lambda prompt: {"say": "I'll improvise!", "goal": {"do": "go", "to": "garden"}})
    host = PeopleHost(SocketLink(godot_evening.url, godot_evening.token),
                      {n: model for n in ("Marit", "Tobias", "Nora")}, fast_household())
    host.start()
    client.scenario("false_belief")
    for i in range(3000):
        client.act("Ada", Action())                     # lockstep: every tick through the socket
        host.pump()
        if i % 50 == 0:
            result = client.scenario_result()
            if result["done"]:
                break
    host.settle(3.0)
    assert all(p.skipped_scripted > 0 for p in host.people.values())     # perceived, and stood aside
    assert result["done"] and result["truth"]["ball"] == "in the box"
    assert "basket" in result["answers"]["Tobias: Where is the ball?"]
    assert "Tobias thinks the ball is in the basket" in result["answers"]["Marit: Where does Tobias think the ball is?"]
    assert not any("improvise" in line[2] for line in result["transcript"])
    host.link.send("Tobias", {"type": "goal", "goal": {"do": "go", "to": "garden"}})
    time.sleep(0.3)
    client.act("Ada", Action())
    reply = [m for m in host.link.poll("Tobias") if m.get("type") == "goal"]
    assert reply and not reply[-1]["ok"] and "scenario" in reply[-1]["error"]
    host.close()
    # Night: the housemate asleep on the sofa bed, in this world too.
    client.set_time(2.0)
    client.scenario("day")
    nora = {p["name"]: p for p in client.household()["people"]}["Nora"]
    assert nora["present"] and nora["asleep"] and nora["posture"] == "lying" and nora["seat"] == "sofa"
    client.leave("Ada")
    client.close()
