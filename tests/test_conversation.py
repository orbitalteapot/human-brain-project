"""The household talks like people: turns, conversations that end, a bound a minute.

The soak (docs/soak.md, finding A) found the people answering every line the being said,
with nothing to end it (547 answers in ten minutes of world time from a ten-line script),
and greeting "Not" 1,490 times in a day ("i'm not sure" read as an introduction). Checked
here, in the reference world (``world/conversation.py``, ``world/people.py``,
``world/minds.py``):

* the soak's own reproduction is answered a handful of times, closed, and left there;
* one answer a turn; a conversation closes after a few answers and they rest from it;
* at most ``PER_MINUTE`` answers in any minute, however much the being says;
* the housemate, talked at all night, ends the conversation and sleeps again;
* names are read only from clear forms, with the false positives the soak found;
* a person's own model and a model hosting them are paced exactly like the templates,
  and what the model says is what is spoken.
"""

from __future__ import annotations

import math
import time

import pytest

from world import Action, World
from world.conversation import CLOSINGS, PER_MINUTE, Conversations, asks, wants_answer
from world.minds import LLMMind, TemplateMind, introduced_name

MINUTE = 300                                   # ticks of 0.2 s


def _closing(text: str) -> bool:
    return any(text.endswith(line) for line in CLOSINGS)


def _beside_mara(world: World, being: str = "Kit"):
    mara = world.person("Mara").agent
    world.place_agent(being, mara.x + 0.8, mara.y, math.pi)
    return mara


# ------------------------------------------------------------ the soak's finding A --
def test_the_soak_reproduction_is_answered_a_few_times_and_closed():
    """docs/soak.md, A, as written there: 547 answers, every one "Nice to meet you, Not."."""
    w = World(seed=0, start="10:00")
    w.join("Kit", "being")
    w.step(50)
    heard, pending = [], True
    for _ in range(3000):                                   # 10 minutes of world time
        _beside_mara(w)
        obs = w.act("Kit", Action(say="i'm not sure what you mean" if pending else None))
        new = [h.text for h in obs.heard if h.text and not h.own]
        heard += new
        pending = bool(new)
    assert "Nice to meet you, Not." not in heard
    assert len(heard) <= 2 * PER_MINUTE, heard
    assert any(_closing(line) for line in heard), heard   # she ended it herself
    mara = w.person("Mara")
    assert w.agent("Kit").id not in mara.conversing       # the conversation is over
    assert mara.doing == mara.routine                      # and her day went on


def test_one_answer_a_turn():
    world = World(seed=0, start="10:00")
    world.join("Kit")
    world.step(60)                                          # her greeting, if any, first
    _beside_mara(world)
    for _ in range(20):
        world.act("Kit", Action())
    lines = ["Mara, where is the ball?", "Mara, where is the cup?", "Mara, what time is it?"]
    heard = []
    for i in range(40):
        _beside_mara(world)
        obs = world.act("Kit", Action(say=lines[i] if i < len(lines) else None))
        heard += [h.text for h in obs.heard if not h.own]
    assert len(heard) == 1, heard                           # three lines in one turn: one answer
    assert "ball" in heard[0]                               # the turn's first line, answered


def test_at_most_a_few_answers_a_minute_however_much_is_said():
    world = World(seed=0, start="10:00")
    world.join("Kit")
    world.step(50)
    babble = ["ba ba", "where is the ball?", "Mara!", "i like trees", "hello", "what time is it?"]
    said = []
    for i in range(6 * MINUTE):
        _beside_mara(world)
        obs = world.act("Kit", Action(say=babble[i % len(babble)]))
        said += [obs.tick for h in obs.heard if h.text and not h.own]
    for start in said:                                      # any minute, wherever it starts
        assert sum(1 for t in said if start <= t < start + MINUTE) <= PER_MINUTE + 1   # + her greeting
    assert len(said) <= 6 * PER_MINUTE
    counts = world.person("Mara").conversations.counts
    assert counts["closed"] >= 1 and counts["resting"] > 0 and counts["same_turn"] > 0


def test_the_housemate_talked_at_all_night_ends_it_and_sleeps_again():
    world = World(start="02:00", seed=0)
    world.join("Ada")
    sofa = world.furniture["sofa"]
    world.place_agent("Ada", sofa.approach[0], sofa.approach[1] - 0.3, math.pi / 2)
    world.act("Ada", Action(say="Nell, wake up!"))
    for _ in range(10):
        world.act("Ada", Action())
    assert not world.agent("Nell").asleep
    world.place_agent("Ada", sofa.approach[0], sofa.approach[1] - 1.6, math.pi / 2)   # near, not loud
    asleep_at = None
    for i in range(4 * MINUTE):
        obs = world.act("Ada", Action(say="Nell, I like the stars." if i % 15 == 0 else None))
        if world.agent("Nell").asleep and asleep_at is None:
            asleep_at = obs.tick
    assert asleep_at is not None, "she closed the conversation and went back to sleep"


def test_a_conversation_closes_and_they_rest_from_it_then_talk_again():
    talk = Conversations(seed=1)
    tick, answers = 0, 0
    while True:
        tick += 10
        turn = talk.turn(tick, "kit", "where is the ball?")
        if turn == "close":
            break
        assert turn == "answer"
        answers += 1
        talk.said("kit")
    assert 4 <= answers <= 6
    talk.said("kit")
    assert talk.turn(tick + 50, "kit", "where is the cup?") is None          # resting
    assert talk.turn(tick + 60, "kit", "Mara, where is the cup?", named=True) == "answer"   # asked by name
    talk.said("kit")
    assert talk.turn(tick + 2000, "kit", "hello") == "answer"               # rested: a new one
    assert asks("Nell, where is it") and asks("is it raining?") and not asks("I like trees")
    assert wants_answer("Thank you!") and wants_answer("hello there") and not wants_answer("ba ba")


# ------------------------------------------------------------------------ names --
@pytest.mark.parametrize("line", [
    "i'm not sure what you mean", "I'm not sure", "I'm Not sure", "I'm fine", "I'm Fine, thanks",
    "I'm here", "I'm Here!", "I'm sorry", "I'm Sorry.", "I'm tired", "I'm Tired", "I'm back", "I'm Back!",
    "i'm kit", "I am going home", "call me later", "Call me Later", "call me maybe",
    "my name is not important", "my name is very long", "I'm so happy", "I'm the one", "I'm a bird",
    "I'm looking for the ball", "my name is going", "what's my name?", "I'm hungry",
])
def test_these_are_not_introductions(line):
    assert introduced_name(line) == "", line
    world = World(seed=0, start="10:00", people=True)
    world.join("Kit")
    mara = world.person("Mara")
    reply = TemplateMind().reply(mara, world.agent("Kit"), line) or ""
    assert not reply.startswith("Nice to meet you"), (line, reply)


@pytest.mark.parametrize("line,name", [
    ("My name is Kit", "Kit"), ("my name is kit", "Kit"), ("My name's Kit.", "Kit"), ("Call me Kit", "Kit"),
    ("I'm Kit.", "Kit"), ("Hello, I'm Kit!", "Kit"), ("I am Kit", "Kit"), ("Hi there. I'm Sterling.", "Sterling"),
])
def test_clear_introductions_are_read(line, name):
    assert introduced_name(line) == name


def test_an_echo_of_someones_name_is_not_their_introduction():
    world = World(seed=0, start="10:00")
    world.join("Kit")
    mara = world.person("Mara")
    kit = world.agent("Kit")
    assert TemplateMind().chat(mara, kit, "My name is Kit") == "Nice to meet you, Kit."
    assert not (TemplateMind().chat(mara, kit, "I'm Mara.") or "").startswith("Nice to meet you")


# ---------------------------------------------------------- models are paced too --
def test_a_persons_own_model_is_paced_like_the_templates_and_its_words_kept():
    calls = []

    def model(messages):
        calls.append(messages)
        return "What a lovely thing to say."

    world = World(start="10:00", seed=0, mind=LLMMind(call=model))
    world.join("Ada")
    for p in world.people.values():
        p.do([])
        p.agent.present = False
    mara = world.person("Mara")
    mara.agent.present = True
    world.place_agent("Mara", 3.6, 6.6, math.pi)
    world.place_agent("Ada", 3.0, 6.6, 0.0)
    heard = []
    for i in range(3 * MINUTE):
        obs = world.act("Ada", Action(say="I like the garden" if i % 3 == 0 else None))
        heard += [h.text for h in obs.heard if h.speaker == "Mara"]
        if i % 25 == 0:
            time.sleep(0.01)                               # the model's thread answers
    assert "What a lovely thing to say." in heard             # what the model said is spoken
    assert len(calls) <= 3 * PER_MINUTE, len(calls)            # 300 lines said: a few turns
    assert len(heard) <= 3 * PER_MINUTE + 1
    assert any(_closing(line) for line in heard)


def test_a_hosted_persons_model_gets_only_the_turns_and_its_own_lines_are_bounded():
    world = World(start="06:30", seed=0)
    world.join("Ada")
    nell = world.person("Nell")
    nell.host(True)
    world.place_agent("Ada", nell.agent.x + 0.8, nell.agent.y, math.pi)
    turns, spoken = [], []
    for i in range(2 * MINUTE):
        world.place_agent("Ada", nell.agent.x + 0.8, nell.agent.y, math.pi)
        obs = world.act("Ada", Action(say="Nell, do you like tea?" if i % 4 == 0 else None))
        spoken += [h.text for h in obs.heard if not h.own]
        for said in nell.addressed:
            if said["answered"] is None and said["id"] not in [t["id"] for t in turns]:
                turns.append(said)
                ok, line, _ = nell.host_say("I love tea, thank you.", reply_to=said["id"])
                assert ok and line == "I love tea, thank you."
        nell.addressed = []
    assert 1 <= len(turns) <= 2 * PER_MINUTE, len(turns)       # 150 lines: the model asked a few times
    assert "I love tea, thank you." in spoken                  # its words, not the template's
    assert any(_closing(line) for line in spoken)
    # Its own unasked lines are bounded the same way.
    later = World(start="06:30", seed=0)
    later.join("Ada")
    nell = later.person("Nell")
    nell.host(True)
    results = [nell.host_say(f"Line {k}.")[0] for k in range(PER_MINUTE + 3)]
    assert results == [True] * PER_MINUTE + [False] * 3
    assert "said enough" in nell.host_say("One more.")[1]
    nell.host(False)


def test_measures_are_not_conversations():
    world = World(seed=0, start="10:00")
    world.join("Kit")
    answers = [world.ask("Mara", "Where is the ball?") for _ in range(3 * PER_MINUTE)]
    assert all("ball" in a for a in answers)                   # World.ask is never paced
