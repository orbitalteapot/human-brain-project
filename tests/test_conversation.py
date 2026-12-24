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
  and what the model says is what is spoken;
* the realistic world (Godot: ``conversation.gd``, ``minds.gd``, ``people.gd``) does the same:
  both worlds run the one set of test vectors in ``tests/people_talk.json`` (the numbers,
  which lines are questions, the names read, the replies to a name given, and conversations
  step by step with their random draws given), and a being that talks at Mara over the
  realistic world's socket is answered a few times and the conversation closed.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import pytest

from world import Action, World
from world import conversation as pacing
from world.conversation import CLOSINGS, PER_MINUTE, TURN_SECONDS, Conversations, asks, wants_answer
from world.minds import NOT_NAMES, LLMMind, TemplateMind, introduced_name

MINUTE = 300                                   # ticks of 0.2 s
VECTORS_FILE = Path(__file__).with_name("people_talk.json")
VECTORS = json.loads(VECTORS_FILE.read_text())


class Drawn:
    """A random stream that gives a test vector's draws, by kind, in order (as
    ``tests/godot_people_checks.gd``'s does), so a sequence does not depend on the generator."""

    def __init__(self, draws):
        self.draws = {kind: list(values) for kind, values in draws.items()}

    def _next(self, kind):
        return self.draws[kind].pop(0)

    def randint(self, low, high):
        value = self._next("limit")
        assert low <= value <= high
        return value

    def random(self):
        return self._next("remark")

    def uniform(self, low, high):
        value = self._next("rest")
        assert low <= value <= high
        return value

    def choice(self, options):
        return options[self._next("closing")]

    def left(self):
        return {kind: len(values) for kind, values in self.draws.items() if values}


def play(sequence):
    """One person's conversations, step by step (``tests/people_talk.json``, "turns")."""
    talk = Conversations(seed=0)
    talk.rng = drawn = Drawn(sequence.get("draws", {}))
    got = []
    for step in sequence["steps"]:
        at = step["at"]
        if "turn" in step:
            got.append(talk.turn(at, step["turn"], step.get("text", ""), named=step.get("named", False),
                                 kind=step.get("kind", "line"), grace_seconds=step.get("grace", TURN_SECONDS)))
        elif "said" in step:
            got.append(talk.said(step["said"]))
        elif "opened" in step:
            got.append(talk.opened(at, step["opened"]))
        elif "spoke" in step:
            got.append(talk.spoke(at))
        elif "may_say" in step:
            got.append(talk.may_say(at))
        elif "budget" in step:
            got.append(talk.budget_left(at))
        elif "talking" in step:
            got.append(talk.talking_with(at, step["talking"]))
        elif "closing" in step:
            got.append(talk.closing())
    return {"got": got, "left": drawn.left()}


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
@pytest.mark.parametrize("line", [line for line, name in VECTORS["names"] if not name])
def test_these_are_not_introductions(line):
    assert introduced_name(line) == "", line
    world = World(seed=0, start="10:00", people=True)
    world.join("Kit")
    mara = world.person("Mara")
    reply = TemplateMind().reply(mara, world.agent("Kit"), line) or ""
    assert not reply.startswith("Nice to meet you"), (line, reply)


@pytest.mark.parametrize("line,name", [(line, name) for line, name in VECTORS["names"] if name])
def test_clear_introductions_are_read(line, name):
    assert introduced_name(line) == name


def test_an_echo_of_someones_name_is_not_their_introduction():
    world = World(seed=0, start="10:00")
    world.join("Kit")
    mara = world.person("Mara")
    kit = world.agent("Kit")
    for reply in VECTORS["replies"]:                        # the shared vectors (Godot runs them too)
        said = TemplateMind().chat(mara, kit, reply["text"]) or ""
        if reply["nice"]:
            assert said == reply["nice"], reply
        else:
            assert not said.startswith("Nice to meet you"), (reply, said)


# ------------------------------------------------------------ the shared vectors --
def test_the_reference_world_runs_the_shared_vectors():
    """``tests/people_talk.json``: the numbers, the questions, the names, and conversations
    step by step. The realistic world runs the same file (``test_the_godot_world_...``)."""
    constants = VECTORS["constants"]
    for name, value in constants.items():
        mine = getattr(pacing, name)
        assert (list(mine) if isinstance(mine, tuple) else mine) == value, name
    for line in VECTORS["lines"]:
        assert (asks(line["text"]), wants_answer(line["text"])) == (line["asks"], line["wants_answer"]), line
    for line, name in VECTORS["names"]:
        assert introduced_name(line) == name, line
    for sequence in VECTORS["turns"]:
        result = play(sequence)
        assert result["got"] == [step.get("expect") for step in sequence["steps"]], sequence["about"]
        assert result["left"] == {}, (sequence["about"], "every draw used")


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


# ------------------------------------------------------------ the realistic world --
from test_realistic_world import GODOT, PROJECT, GodotWorld, needs_godot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def godot_checks(*args, timeout=300):
    """``tests/godot_people_checks.gd`` with these arguments: its CHECKS, parsed."""
    done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script",
                           str(ROOT / "tests" / "godot_people_checks.gd"), "--", *map(str, args)],
                          capture_output=True, text=True, timeout=timeout)
    assert "SCRIPT ERROR" not in done.stdout + done.stderr, (done.stdout + done.stderr)[-4000:]
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, (done.stdout + done.stderr)[-4000:]
    return json.loads(line[len("CHECKS "):])


@needs_godot
def test_the_godot_world_runs_the_same_vectors():
    out = godot_checks("talk", VECTORS_FILE)
    assert out["constants"] == VECTORS["constants"]
    assert sorted(out["not_names"]) == sorted(NOT_NAMES)              # one list of words that are not names
    assert [[x["text"], x["asks"], x["wants_answer"]] for x in out["lines"]] == \
        [[x["text"], x["asks"], x["wants_answer"]] for x in VECTORS["lines"]]
    assert out["names"] == VECTORS["names"]
    for got, sequence in zip(out["turns"], VECTORS["turns"]):
        assert got["got"] == [step.get("expect") for step in sequence["steps"]], sequence["about"]
        assert got["left"] == {} and got["problems"] == [], (sequence["about"], got)
    for (text, said), reply in zip(out["replies"], VECTORS["replies"]):
        assert text == reply["text"]
        if reply["nice"]:
            assert said == reply["nice"], reply
        else:
            assert not said.startswith("Nice to meet you"), (reply, said)


def _beside(world, being: str, person: str) -> None:
    """Stand the being 0.8 m from the person, facing them (over the admin connection)."""
    them = next(a for a in world.snapshot()["agents"] if a["name"] == person)
    world.place(being, them["x"] + 0.8, them["y"], math.pi)


@needs_godot
def test_godot_people_talk_like_people_over_the_socket():
    """The soak's reproduction in the realistic world: a being saying "i'm not sure what you
    mean" to Mara whenever she speaks is answered a few times, never "Nice to meet you, Not.",
    and she closes the conversation herself; a being saying something every tick is answered at
    most six times a minute."""
    server = GodotWorld(extra=["--start", "10:00"])
    try:
        world = server.client(timeout=120)
        world.join("Kit")
        world.advance(10.0)
        heard, pending = [], True
        for i in range(1500):                                          # 5 minutes of world time
            if i % 25 == 0:
                _beside(world, "Kit", "Mara")
            obs = world.act("Kit", Action(say="i'm not sure what you mean" if pending else None))
            new = [h.text for h in obs.heard if h.text and not h.own and h.speaker == "Mara"]
            heard += new
            pending = bool(new)
        assert heard and "Nice to meet you, Not." not in heard, heard
        assert len(heard) <= 2 * PER_MINUTE, heard
        assert any(_closing(line) for line in heard), heard               # she ended it herself
        people = {p["name"]: p for p in world.household()["people"]}
        assert people["Mara"]["doing"] == people["Mara"]["routine"]       # and her day went on
        # Babble every tick: at most six answers in any minute.
        said = []
        for i in range(3 * MINUTE):
            if i % 25 == 0:
                _beside(world, "Kit", "Mara")
            obs = world.act("Kit", Action(say=["ba ba", "where is the ball?", "Mara!", "hello"][i % 4]))
            said += [obs.tick for h in obs.heard if h.text and not h.own and h.speaker == "Mara"]
        for start in said:
            assert sum(1 for t in said if start <= t < start + MINUTE) <= PER_MINUTE, said
        world.close()
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]
