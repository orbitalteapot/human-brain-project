"""Where a heard line came from, and how sure: ``Heard.source`` and ``Heard.confidence``.

A line recognised from a visitor's voice (``world/asr_host.py``) can be words nobody said.
Here: the contract carries the two fields without changing the old protocol (unset, they
are not on the wire; an old observation parses; a field a newer world adds is ignored);
the reference world says whose words each line is; and the being hears a recognised line
it was unsure of marked unclear and quieter, never dropped. The ASR host's side is in
``tests/test_asr_host.py``, the record's in ``test_research_capture.py`` and
``test_research_analysis.py``.
"""

from __future__ import annotations

import pytest

from brain.embodiment.senses import GEOMETRY, Perceiver, unsure
from world import World
from world.api import API_VERSION, HEARD_SOURCES, UNSURE, Action, Heard, Observation


def _obs(*heard: Heard) -> Observation:
    return Observation("Ada", 1, 9.0, 1, heard=list(heard))


# ------------------------------------------------------------------ the contract --
def test_the_fields_are_additive_and_absent_from_the_wire_when_unset():
    assert API_VERSION == 3 and HEARD_SOURCES == ("typed", "speech", "household", "world")
    plain = Heard("Anna", "hello", 0.3, 1.2, 0.8)
    assert (plain.source, plain.confidence) == ("", None)
    wire = _obs(plain, Heard("Anna", "is the kettle on?", source="speech", confidence=0.42),
                Heard("Mara", "tea?", source="household")).to_dict()["heard"]
    assert "source" not in wire[0] and "confidence" not in wire[0]            # the old protocol, exactly
    assert (wire[1]["source"], wire[1]["confidence"]) == ("speech", 0.42)
    assert wire[2]["source"] == "household" and "confidence" not in wire[2]
    back = Observation.from_dict(_obs(Heard("Anna", "hi", source="speech", confidence=0.9)).to_dict()).heard[0]
    assert (back.source, back.confidence) == ("speech", 0.9)
    # An old world's line parses with the defaults; a newer world's extra field is ignored.
    old = {"speaker": "Anna", "text": "hi", "bearing": 0.0, "distance": 1.0, "loudness": 1.0, "own": False}
    assert Observation.from_dict({"agent": "Ada", "tick": 1, "clock": 9.0, "day": 1, "heard": [old]}).heard[0] \
        == Heard("Anna", "hi", 0.0, 1.0, 1.0)
    newer = dict(old, source="speech", confidence=0.5, accent="northern")
    assert Observation.from_dict({"agent": "Ada", "tick": 1, "clock": 9.0, "day": 1, "heard": [newer]}).heard[0] \
        == Heard("Anna", "hi", 0.0, 1.0, 1.0, source="speech", confidence=0.5)


def test_the_reference_world_says_whose_words_each_line_is():
    """A visitor's line is typed (the realistic world brings recognised speech), the
    household's is the household's, a scripted one (``say``: scenarios, protocols) and a
    being's are the world's."""
    world = World(start="12:00")
    world.join("Ada")
    world.join("Anna", kind="visitor")
    world.join("Bo")
    person = next(a for a in world.agents.values() if a.kind == "person")
    for name in ("Ada", "Anna", "Bo", person.name):
        world.place_agent(name, 2.0, 2.0)
    world.set_action("Anna", Action(say="hello Ada"))
    world.set_action("Bo", Action(say="I am a being too"))
    world.say("Anna", "a protocol's line")
    world._say(person, "lunch is ready")                       # what a person's own action does
    world.step()
    heard = {h.text: h.source for h in world.observe("Ada").heard if not h.own}
    assert heard == {"hello Ada": "typed", "I am a being too": "world", "a protocol's line": "world",
                     "lunch is ready": "household"}
    assert all(h.confidence is None for h in world.observe("Ada").heard)


# ------------------------------------------------------------------ the being's hearing --
def test_a_line_it_was_unsure_of_reaches_it_marked_and_quieter():
    """Below ``UNSURE`` a recognised line is "(unclear)" in the text and its voice token
    as loud as loudness x confidence. Typed lines, sure speech and speech whose confidence
    is not known are heard as before. Nothing is dropped."""
    lines = [Heard("Anna", "hello", 0.0, 1.0, 0.8, source="typed"),
             Heard("Anna", "is the kettle on", 0.0, 1.0, 0.8, source="speech", confidence=0.9),
             Heard("Anna", "thank you for watching", 0.0, 1.0, 0.8, source="speech", confidence=0.2),
             Heard("Ben", "maybe", 0.0, 1.0, 0.8, source="speech")]
    assert [unsure(h) for h in lines] == [False, False, True, False]
    assert UNSURE == 0.5 and not unsure(Heard("Anna", "x", source="speech", confidence=UNSURE))
    moment = Perceiver().moment(_obs(*lines))
    assert moment.heard_text == ("Anna: hello Anna: is the kettle on Anna (unclear): thank you for watching "
                                 "Ben: maybe")
    loud = [t.features[GEOMETRY.index("loudness")] for t in moment.tokens if t.type == "voice"]
    assert loud == pytest.approx([0.4, 0.4, 0.4 * 0.2])                       # three voices: the token cap
    before = Perceiver().moment(_obs(Heard("Anna", "hello", 0.0, 1.0, 0.8)))
    assert before.heard_text == "Anna: hello"                                 # an old line: as ever
    assert before.tokens[0].features == Perceiver().moment(_obs(lines[0])).tokens[0].features
