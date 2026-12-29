"""What inherited speech speaks from (``brain/agency/talk.py``): the moment, in words."""

from types import SimpleNamespace

from brain.agency import talk
from world.api import Body, Heard, Observation, Seen


def _obs(**body):
    return Observation(agent="nova", tick=1, clock=9.0, day=1, body=Body(**body),
                       seen=[Seen(id="a1", kind="apple", distance=2.0), Seen(id="p", kind="person", name="Marit", distance=1.0),
                             Seen(id="m", kind="lamp", distance=0.5, reflection=True)])


def test_the_situation_says_only_what_it_perceives():
    said = talk.situation(_obs(pain=0.5))
    assert "sees Marit and an apple" in said and "feels hurt" in said and "lamp" not in said
    assert "feels well" in talk.situation(_obs())


def test_the_frame_ends_with_its_turn_and_holds_what_was_said():
    text = talk.frame("Child is at home.", "Hello\nthere", "Ada", [("Ada", "Hi", "Hi Ada!")])
    assert text.endswith("Ada: Hello there\nChild:") and "Child: Hi Ada!" in text


def test_the_frame_never_names_it_nor_puts_words_in_its_mouth():
    """Its given name never reaches what its speech is given (the world calls it Nova: the frame
    does not), and the only lines of its own there are ones it said: no example exchange."""
    obs = _obs()                                     # the world's name for it: "nova"
    where = talk.situation(obs)
    text = talk.frame(where, "Nova, good morning!", "Ada")
    assert "Nova, good morning!" in text                     # being called it: what was said
    assert text.count("Nova") == 1 and "nova" not in where.lower()
    assert "Good morning! It is nice to see you." not in text and "spoon" not in text
    lines = [line for line in text.splitlines() if line.startswith(f"{talk.NAMELESS}:")]
    assert lines == [f"{talk.NAMELESS}:"]                    # its turn, and nothing said for it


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


def test_its_own_remarks_wait_and_are_not_repeated():
    pace, obs = talk.Pace(), lambda tick, heard=(): Observation(agent="nova", tick=tick, clock=9.0, day=1, heard=list(heard))
    assert pace.may(obs(0)) and pace.remark("I see a cup.", 0) == "I see a cup."
    assert not pace.may(obs(50)) and pace.may(obs(100))
    assert pace.remark("i see a  cup.", 100) is None and pace.remark("I am warm.", 100)
    assert not pace.may(obs(210, [Heard(text="Hello", speaker="Ada")])) and not pace.may(obs(240)) and pace.may(obs(250))
