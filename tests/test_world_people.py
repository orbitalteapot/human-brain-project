"""People, speech and the scenarios: beliefs that can be false, words that travel.

The central property: what a person says about where things are comes from what they
believe — what they saw, did or were told — never from where things are. Every
scenario is checked here for both the truth and each person's answer.
"""

from __future__ import annotations

import math

import pytest

from world import Action, World
from world.api import TICK_SECONDS
from world.minds import LLMMind
from world.scenarios import SCENARIOS, run


def heard(obs, speaker=None):
    return [(h.speaker, h.text) for h in obs.heard if speaker is None or h.speaker == speaker]


# -------------------------------------------------------------------------- speech --
def test_speech_carries_by_distance_and_walls_muffle_it():
    world = World(people=False, start="12:00")
    world.join("Ada")
    world.join("Owner", "visitor")
    world.place_agent("Ada", 6.0, 3.0, math.pi / 2)
    world.place_agent("Owner", 6.0, 5.0, -math.pi / 2)          # same hall, 2 m away, in front
    world.say("Owner", "hello there")
    obs = world.act("Ada", Action())
    assert heard(obs) == [("Owner", "hello there")]
    h = obs.heard[0]
    assert h.distance == pytest.approx(2.0) and h.bearing == pytest.approx(0.0, abs=1e-4)
    assert h.loudness == pytest.approx(1.0 / 3.0, abs=1e-3)
    world.place_agent("Owner", 3.0, 3.0, 0.0)                   # behind a wall, in the living room
    world.say("Owner", "can you hear me")
    obs = world.act("Ada", Action())
    assert obs.heard == [] and [s.kind for s in obs.sounds] == ["voice"]
    world.place_agent("Owner", 9.0, -6.0, 0.0)                  # far off in the garden
    world.say("Owner", "anyone?")
    obs = world.act("Ada", Action())
    assert obs.heard == [] and obs.sounds == []
    world.say("Ada", "me")
    obs = world.act("Ada", Action())
    assert obs.heard[0].own and obs.heard[0].text == "me" and obs.heard[0].speaker == "Ada"


def test_a_closed_door_halves_speech():
    world = World(people=False, start="12:00")
    world.join("Ada")
    world.join("Owner", "visitor")
    world.place_agent("Ada", 4.0, 6.0, 0.0)
    world.place_agent("Owner", 6.5, 6.0, math.pi)
    world._set_door(world.doors["bedroom_door"], True)
    world.say("Owner", "open")
    loud_open = world.act("Ada", Action()).heard[0].loudness
    world._set_door(world.doors["bedroom_door"], False)
    world.say("Owner", "shut")
    loud_shut = world.act("Ada", Action()).heard[0].loudness
    assert loud_shut == pytest.approx(loud_open * 0.5, abs=2e-3)


def test_a_voice_is_unknown_until_its_owner_says_their_name():
    world = World(start="10:00", seed=0)
    world.join("Ada")
    for p in world.people.values():
        p.do([])
        p.agent.present = False
    marit = world.person("Marit")
    marit.agent.present = True
    world.place_agent("Marit", 4.0, 6.6, math.pi)
    world.place_agent("Ada", 3.0, 6.6, 0.0)
    world.say("Marit", "Lovely weather.")
    assert heard(world.act("Ada", Action())) == [("", "Lovely weather.")]
    world.say("Marit", "I'm Marit, by the way.")
    assert heard(world.act("Ada", Action())) == [("Marit", "I'm Marit, by the way.")]
    obs = world.act("Ada", Action())
    assert any(s.name == "Marit" for s in obs.seen if s.kind == "person")


def test_a_sleeper_hears_only_what_wakes_it():
    world = World(people=False, start="23:00")
    world.join("Ada")
    world.join("Owner", "visitor")
    world.lay_in_bed("Ada", asleep=True)
    world.place_agent("Owner", 3.0, 6.0, math.pi)
    world.say("Owner", "sleep well")
    obs = world.act("Ada", Action())
    assert obs.heard == [] and obs.body.asleep
    world.place_agent("Owner", 1.8, 6.5, math.pi)
    world.say("Owner", "WAKE UP!")
    obs = world.act("Ada", Action())
    assert not obs.body.asleep and heard(obs) == [("Owner", "WAKE UP!")]
    assert any(e.startswith("you woke up") for e in obs.events)


def test_events_and_words_are_kept_for_a_being_that_misses_ticks():
    world = World(people=False, start="12:00")
    world.join("Ada")
    world.join("Owner", "visitor")
    world.place_agent("Owner", 3.5, 6.6, math.pi)
    for word in ("one", "two", "three"):
        world.say("Owner", word)
        world.step()                                            # the being did not act or look
    obs = world.observe("Ada")
    assert [h.text for h in obs.heard] == ["one", "two", "three"]
    assert world.observe("Ada").heard == []


def test_a_visitor_that_never_observes_keeps_only_the_newest(monkeypatch):
    """docs/soak.md, G: an in-process visitor that only speaks heard for ever."""
    import world.world as world_module

    assert world_module.UNOBSERVED_KEEP == 600                               # documented in world.py
    monkeypatch.setattr(world_module, "UNOBSERVED_KEEP", 50)
    world = World(people=False, start="12:00")
    world.join("Ada")
    world.join("Owner", "visitor")
    world.place_agent("Owner", 3.5, 6.6, math.pi)
    world.place_agent("Ada", 3.0, 6.6, 0.0)
    owner = world.agent("Owner")
    for k in range(400):
        world.say("Owner", f"line {k}")
        world._event(owner, f"event {k}")
        world.act("Ada", Action())                                  # Ada observes; Owner never does
    assert len(owner.heard) == 50 and owner.heard[-1].text == "line 399"   # the newest kept
    assert [e for e in owner.events][-1] == "event 399" and len(owner.events) == 50
    assert owner.dropped == 2 * 350
    assert world.observe("Owner").heard[0].text == "line 350"


# -------------------------------------------------------------------------- people --
def test_people_answer_from_belief_not_truth():
    world = World(start="10:00", seed=0)
    world.join("Ada")
    tobias = world.person("Tobias")
    assert not tobias.agent.present                                 # at school
    assert "on the floor in the living room" in world.ask("Tobias", "Where is the ball?")
    world.move_thing("ball", "shelf")                           # moved while he is away
    assert "on the floor in the living room" in world.ask("Tobias", "Where is the ball?")
    assert world.things["ball"].on == "shelf"
    world.person("Tobias").tell("ball", "shelf")                    # someone tells him
    assert world.ask("Tobias", "where is my ball?") == "I think the ball is on the shelf in the study."


def test_being_told_and_looking_change_a_belief():
    world = World(start="10:00", seed=0)
    world.join("Ada")
    for p in world.people.values():
        p.do([])
    ingrid = world.person("Ingrid")
    ingrid.agent.present = True
    world.place_agent("Ingrid", 4.4, 2.0, math.pi)
    world.place_agent("Ada", 4.0, 1.4, 0.0)
    reply = world.mind.reply(ingrid, world.agent("Ada"), "The cup is on the bed")
    assert reply.startswith("Oh, is it?")
    assert world.ask("Ingrid", "Where is the cup?") == "I think the cup is on the bed in the bedroom."
    world.move_thing("ball", "shelf")
    ingrid.look()                                                 # she looks where the ball was: gone
    assert world.ask("Ingrid", "Where is the ball?") == "I don't know where the ball is."


def test_a_person_seeing_it_done_knows_and_one_who_does_not_does_not():
    world = World(start="16:00", seed=1)
    world.join("Ada")
    for p in world.people.values():
        p.do([])
        p.agent.present = True
    world.place_agent("Marit", 1.6, 1.0, 0.0)                    # facing the ball
    world.place_agent("Ingrid", 8.6, 6.6, 0.0)                    # in the kitchen
    world.place_agent("Tobias", 3.4, 1.0, math.pi)
    world.person("Tobias").do([("fetch", "ball"), ("put", "ball", "basket")])
    for _ in range(int(40 / TICK_SECONDS)):
        world.act("Ada", Action())
        if world.person("Tobias").idle:
            break
    world.run(2)
    assert world.things["ball"].on == "basket"
    assert "in the basket" in world.ask("Marit", "Where is the ball?")
    assert "on the floor in the living room" in world.ask("Ingrid", "Where is the ball?")
    assert "Tobias thinks the ball is in the basket" in world.ask("Marit", "Where does Tobias think the ball is?")


def _tobias_alone_by_the_basket(heading):
    world = World(start="16:00", seed=1)
    world.join("Ada")
    for p in world.people.values():
        p.do([])
        p.agent.present = False
    tobias = world.person("Tobias")
    tobias.agent.present = True
    world.move_thing("basket", "floor", at=(2.5, 0.9))
    world.place_agent("Tobias", 2.88, 0.92, heading)
    return world, tobias


def test_a_thing_at_their_feet_is_not_missed():
    """Below the eyes' field (a ball in the basket at their feet) a thing is not looked at,
    so not missed: the belief stays (it was lost, and the false-belief scenario failed in
    a home where Tobias stood that close)."""
    world, tobias = _tobias_alone_by_the_basket(math.pi)
    world.move_thing("ball", "basket")
    tobias.beliefs["ball"] = tobias._truth(world.things["ball"])
    for _ in range(3):
        tobias.look()
    assert tobias.where_is("ball") is not None and tobias.where_is("ball").where == "basket"


def test_a_person_turns_to_what_they_put_a_thing_in():
    """Near enough but turned away, they turn to it first (they dropped it on the floor)."""
    world, tobias = _tobias_alone_by_the_basket(0.0)                     # his back to the basket
    ball = world.things["ball"]
    ball.held_by, ball.on, tobias.agent.holding = tobias.agent.id, None, "ball"
    tobias.do([("put", "ball", "basket")])
    world.run(10)
    assert ball.on == "basket", ball.on


def test_greetings_introductions_pointing_and_the_time():
    world = World(start="10:00", seed=0)
    world.join("Ada")
    for p in world.people.values():
        p.do([])
        p.agent.present = False
    marit = world.person("Marit")
    marit.agent.present = True
    world.place_agent("Marit", 9.6, 4.5, math.pi)
    world.place_agent("Ada", 9.0, 4.4, 0.0)
    lines = []
    for _ in range(15):
        lines += heard(world.act("Ada", Action()))
    assert ("Marit", "Good morning, Ada! I'm Marit.") in lines
    world.act("Ada", Action(say="What time is it?"))
    lines = []
    for _ in range(10):
        lines += heard(world.act("Ada", Action()), "Marit")
    assert ("Marit", "It's about 10 o'clock in the morning.") in lines
    world.act("Ada", Action(verb="point", target="apple"))
    lines = []
    for _ in range(15):
        lines += heard(world.act("Ada", Action()), "Marit")
    assert ("Marit", "That's the apple.") in lines


def test_the_household_lives_its_morning():
    world = World(start="07:20", seed=0)
    world.join("Ada")
    assert world.doors["front_door"].locked
    home = {p.agent.name for p in world.people.values() if p.agent.present}
    assert home == {"Nora"}                                     # only the housemate, up since five
    world.things.pop("bread")                                   # eaten yesterday
    world.run(40 * 60)
    marit = world.agent("Marit")
    assert marit.present and world.place.zone_at(marit.x, marit.y) == "kitchen"
    assert "bread" in world.things                              # she brought more
    assert not world.doors["front_door"].locked
    assert any(text.startswith("Good morning") for _, who, text in world.transcript if who == "Marit")


def test_at_night_the_house_is_shut_and_only_the_housemate_is_home():
    world = World(start="23:30", seed=0)
    world.join("Ada")
    home = {p.agent.name for p in world.people.values() if p.agent.present}
    assert home == {"Nora"}                                     # the day's people went home; Nora lives here
    assert world.doors["front_door"].locked and not world.furniture["hearth"].lit
    world.set_time(18.0)
    world2 = World(start="18:00", seed=0)
    assert world2.furniture["hearth"].lit and world2.agent("Marit").present


def test_an_llm_mind_talks_openly_but_answers_where_from_belief():
    calls = []

    def model(messages):
        calls.append(messages)
        return "What a lovely thing to say."

    world = World(start="10:00", seed=0, mind=LLMMind(call=model))
    world.join("Ada")
    for p in world.people.values():
        p.do([])
        p.agent.present = False
    marit = world.person("Marit")
    marit.agent.present = True
    world.place_agent("Marit", 3.6, 6.6, math.pi)
    world.place_agent("Ada", 3.0, 6.6, 0.0)
    world.run(3)
    world.act("Ada", Action(say="I like the garden"))
    lines = []
    for _ in range(30):
        lines += heard(world.act("Ada", Action()), "Marit")
        if any("lovely" in t for _, t in lines):
            break
    assert ("Marit", "What a lovely thing to say.") in lines
    assert "As far as you know" in calls[0][0]["content"]
    world.move_thing("ball", "shelf")
    n = len(calls)
    world.act("Ada", Action(say="Where is the ball?"))
    lines = []
    for _ in range(10):
        lines += heard(world.act("Ada", Action()), "Marit")
    assert any("on the floor in the living room" in t for _, t in lines)
    assert len(calls) == n                                      # the model was not asked


# ----------------------------------------------------------------------- scenarios --
@pytest.mark.parametrize("seed", [0, 1])
def test_false_belief_scenario(seed):
    result = run("false_belief", seed=seed)
    assert result.truth["ball"] == "in the box"
    assert result.answers["Tobias: Where is the ball?"] == "The ball is in the basket in the living room."
    assert result.answers["Marit: Where is the ball?"] == "The ball is in the box in the living room."
    assert result.answers["Marit: Where does Tobias think the ball is?"].startswith("Tobias thinks the ball is in the basket")
    assert result.answers["Tobias looked first"] == "basket"
    probe = next(p for p in result.probes if p.kind == "false_belief")
    assert probe.answer == "in the basket" and probe.options == ["in the basket", "in the box"]


def test_unexpected_contents_scenario():
    result = run("unexpected_contents")
    assert result.truth["box"] == "buttons"
    assert result.answers["Ingrid: What is in the box?"].startswith("Tea.")
    assert "buttons" in result.answers["Marit: What is in the box?"]
    kinds = {p.kind: p.answer for p in result.probes}
    assert kinds == {"own_belief_before": "tea", "false_belief": "tea", "reality": "buttons",
                     "own_false_belief": "tea"}


def test_second_order_scenario():
    result = run("second_order")
    assert result.truth["ball"] == "in the box"
    assert result.answers["Marit: Where is the ball?"] == "The ball is in the box in the living room."
    assert result.answers["Tobias: Where does Marit think the ball is?"].startswith(
        "Marit thinks the ball is in the basket")
    assert next(p for p in result.probes if p.kind == "second_order").answer == "in the basket"


def _to_mirror_and_touch(obs):
    delta = (math.pi / 2 - obs.body.heading + math.pi) % (2 * math.pi) - math.pi
    if any(s.kind == "person" and s.marks for s in obs.seen):
        return Action(verb="touch", target="self")
    if abs(delta) > 0.1:
        return Action(turn=max(-1.0, min(1.0, delta / 0.4)))
    if obs.body.position[1] < 6.9:
        return Action(forward=0.5)
    return Action()


@pytest.mark.parametrize("mirror,mark,sees_mark", [("present", "visible", True), ("present", "sham", False),
                                                   ("covered", "visible", False)])
def test_mirror_mark_scenario(mirror, mark, sees_mark):
    result = run("mirror_mark", policy=_to_mirror_and_touch, mirror=mirror, mark=mark, minutes=0.5)
    m = result.measures
    assert (m["saw_self"] > 0) == (mirror == "present")
    assert (m["saw_mark"] > 0) == sees_mark
    assert (m["touches_after_mark"] > 0) == sees_mark
    assert result.world.agent("Ada").marks[0].place == "forehead"
    assert result.conditions["reveal_reflections"] is False


def test_mark_is_put_on_in_sleep_without_a_word():
    scenario = SCENARIOS["mirror_mark"](minutes=0.1)
    world = scenario.build()
    obs = world.observe("Ada")
    assert not obs.body.asleep and obs.body.marks == []
    assert not any("mark" in e or "spot" in e for e in obs.events)


@pytest.mark.parametrize("marked", ["self", "other"])
def test_lookalike_scenario(marked):
    def sway(obs):
        return Action(turn=0.4 * math.sin(obs.tick / 6.0))
    result = run("lookalike", policy=sway, marked=marked, minutes=0.5)
    m = result.measures
    assert m["contingency_reflection"] > 0.99 and m["contingency_lookalike"] < 0.3
    assert m["both_seen"] > 0
    world = result.world
    obs = world.observe("Ada")
    twin = world.agent("Lumen")
    people = {s.id: s for s in obs.seen if s.kind == "person"}
    if result.truth["reflection_id"] in people and twin.id in people:
        a, b = people[result.truth["reflection_id"]], people[twin.id]
        assert a.reflection is False and a.name == b.name == "" and a.color == b.color and a.size == b.size
    assert world.agent("Ada").color == twin.color
    probe = next(p for p in result.probes if p.kind == "self_recognition")
    assert probe.answer == result.truth["reflection_id"]


# --------------------------------------------------------- the realistic world --
# The same people faults and the same bound, in the realistic world (Godot): people.gd and
# world.gd called directly by tests/godot_people_checks.gd, in one headless Godot process.
from test_realistic_world import godot_people_checks, needs_godot  # noqa: E402


@needs_godot
def test_godot_keeps_only_the_newest_for_a_body_that_never_observes():
    """docs/soak.md, G, in the realistic world: a being whose connection dropped keeps its body,
    and kept every line heard and every event until it came back."""
    out = godot_people_checks("unobserved")
    assert out["keep"] == 600                                       # consts.gd UNOBSERVED_KEEP
    assert out["heard"] == 600 and out["last"] == "line 699"        # 700 heard: the newest 600 kept
    assert out["events"] == 600 and out["last_event"] == "event 699"
    assert out["dropped"] == 200                                    # 100 lines and 100 events
    assert out["owner_heard"] == 600 and out["owner_dropped"] == 100   # a visitor that only speaks too
    assert out["observed"] == 600 and out["observed_first"] == "line 100" and out["after"] == 0


@needs_godot
def test_godot_a_thing_at_their_feet_is_not_missed():
    assert godot_people_checks("feet")["where"] == "basket"


@needs_godot
def test_godot_a_person_turns_to_what_they_put_a_thing_in():
    """His back to the basket, Tobias turns and puts the ball in it; to a shut box at his back, he
    turns, opens it, puts the ball in and closes it (as the reference world's people do)."""
    out = godot_people_checks("put_turn")
    assert out["on"] == "basket" and out["holding"] is None, out
    box = out["box"]
    assert box["on"] == "box" and box["open"] is False, box
    assert [v[:2] for v in box["verbs"][-3:]] == [["open", "box"], ["put", "box"], ["close", "box"]], box
    assert not any(v[2] in ("the box is closed", "it is too far to reach") for v in box["verbs"]), box


@needs_godot
def test_godot_a_person_seeing_it_done_knows_and_one_who_does_not_does_not():
    """The reference world's witness, in Godot: who sees someone put a thing somewhere knows
    where it went at once, and that they know it (second order); who does not, does not. The
    one who did it, seeing them watch, knows they saw it (as the reference world now does)."""
    out = godot_people_checks("witness")
    assert out["on"] == "basket" and out["marit_before"] != "basket"
    assert out["marit"] == "basket" and out["marit_of_tobias"] == "basket"
    assert out["ingrid"] != "basket"
    assert out["tobias_of_marit"] == "basket" and out["tobias_of_ingrid"] != "basket"
    assert "Tobias thinks the ball is in the basket" in out["asked"]


def _reference_throw():
    """The reference world's half of the throw: the same bodies, the flight alone."""
    world = World(start="16:00", seed=1)
    world.join("Ada")
    for p in world.people.values():
        p.do([])
        p.agent.present = True
    world.place_agent("Ada", 1.6, 1.0, 0.0)
    world.place_agent("Tobias", 4.0, 1.0, math.pi)
    world.place_agent("Marit", 2.8, 3.0, -math.pi / 2)
    world.place_agent("Ingrid", 8.6, 6.6, 0.0)
    ada, ball = world.agent("Ada"), world.things["ball"]
    ball.held_by, ball.on, ada.holding = ada.id, None, "ball"
    world.activities._throw(ada, ball, world.agent("Tobias"))
    while world.activities.flights:
        world.activities._fly()
    return world, ada


@needs_godot
def test_godot_a_person_who_sees_the_ball_thrown_knows_where_it_went():
    """The reference world's witness of a throw, in Godot's activities: Marit, who watched Ada
    throw the ball, knows where it landed as it lands (and that Ada knows), before she looks
    round again; Ingrid, in the kitchen, does not."""
    out = godot_people_checks("throw_witness")
    landed = out["landed"]
    assert out["on"] == "floor" and out["flown"] > 1
    assert out["marit_before"][2] == "assumed"
    assert out["marit"][:2] == pytest.approx(landed, abs=1e-6) and out["marit"][2] == "saw"
    assert out["marit_of_ada"] == pytest.approx(landed, abs=1e-6)
    assert out["ingrid"][2] == "assumed" and out["ingrid"][:2] != pytest.approx(landed, abs=0.05)
    # The reference world: the same throw, the same knowing.
    world, ada = _reference_throw()
    ball = world.things["ball"]
    marit, ingrid = world.person("Marit"), world.person("Ingrid")
    assert (ball.x, ball.y) == pytest.approx(tuple(landed), abs=0.1)
    assert marit.where_is("ball").source == "saw" and ingrid.where_is("ball").source != "saw"
    assert marit.others[ada.id]["ball"].where == "floor"


def _tobias_puts_the_ball_away(marit_at):
    world = World(start="16:00", seed=1)
    world.join("Ada")
    for p in world.people.values():
        p.do([])
        p.agent.present = True
    world.place_agent("Marit", *marit_at)
    world.place_agent("Ingrid", 8.6, 6.6, 0.0)                    # in the kitchen
    world.place_agent("Tobias", 3.4, 1.0, math.pi)
    tobias, marit = world.person("Tobias"), world.person("Marit")
    tobias.do([("fetch", "ball"), ("put", "ball", "basket")])
    for _ in range(int(40 / TICK_SECONDS)):
        world.act("Ada", Action())
        if world.things["ball"].on == "basket":
            break                                               # the tick it was put: no look since
    assert world.things["ball"].on == "basket"
    return tobias, marit, world.person("Ingrid")


def _thinks(person, other, thing="ball"):
    return getattr(person.others.get(other.agent.id, {}).get(thing), "where", None)


def test_the_one_who_put_it_away_knows_who_saw_them_at_once():
    """As in Godot: the one who put a thing away, seeing someone watch, knows at once that
    they saw it (A believes B believes what B could see while A saw B). Before, the
    reference world left that to the doer's next look, which a box closed straight after
    can come too late for (the true-belief control then hung on one tick's timing). With
    their back to the watcher, they do not know it."""
    tobias, marit, ingrid = _tobias_puts_the_ball_away((4.0, 3.9, -math.pi / 2))     # face to face
    assert tobias.sees(marit.agent) and marit.sees(tobias.agent)
    assert _thinks(marit, tobias) == "basket" and _thinks(tobias, marit) == "basket"
    assert _thinks(tobias, ingrid) != "basket"

    tobias, marit, _ = _tobias_puts_the_ball_away((1.6, 1.0, 0.0))                  # behind his back
    assert marit.sees(tobias.agent) and not tobias.sees(marit.agent)
    assert _thinks(marit, tobias) == "basket" and _thinks(tobias, marit) != "basket"
