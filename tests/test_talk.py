"""What inherited speech speaks from (``brain/agency/talk.py``): the moment, in words."""

from types import SimpleNamespace

from brain.agency import talk
from world.api import Body, Observation, Seen


def _obs(**body):
    return Observation(agent="nova", tick=1, clock=9.0, day=1, body=Body(**body),
                       seen=[Seen(id="a1", kind="apple", distance=2.0), Seen(id="p", kind="person", name="Marit", distance=1.0),
                             Seen(id="m", kind="lamp", distance=0.5, reflection=True)])


def test_the_situation_says_only_what_it_perceives():
    said = talk.situation(_obs(pain=0.5), "Nova")
    assert "sees Marit and an apple" in said and "feels hurt" in said and "lamp" not in said
    assert "feels well" in talk.situation(_obs())


def test_the_frame_ends_with_its_turn_and_holds_what_was_said():
    text = talk.frame("Nova is at home.", "Nova", "Hello\nthere", "Ada", [("Ada", "Hi", "Hi Ada!")])
    assert text.endswith("Ada: Hello there\nNova:") and "Nova: Hi Ada!" in text


def _session():
    return SimpleNamespace(tokenizer=SimpleNamespace(encode_ids=lambda t: [1]))


def test_an_answer_given_before_is_asked_again_without_the_talk():
    session, speech = _session(), SimpleNamespace(converses=True)
    answers = iter(["I like bread.", "I like bread.", "Paris."])
    assert talk.answer(session, speech, "What do you eat?", "Ada", lambda t: next(answers)) == "I like bread."
    assert talk.answer(session, speech, "The capital?", "Ada", lambda t: next(answers)) == "Paris."
    assert speech._opening is None and len(session._talk) == 1


def test_grown_speech_speaks_from_its_state_alone():
    session, speech = _session(), SimpleNamespace()
    assert talk.answer(session, speech, "Hi", "Ada", lambda talking: str(talking)) == "False"
    assert not hasattr(session, "_talk")
