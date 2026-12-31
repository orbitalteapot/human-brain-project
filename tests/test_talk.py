"""What inherited speech speaks from (``brain/agency/talk.py``): the moment, in words."""

from types import SimpleNamespace

from brain.agency import talk
from world.api import Heard, Observation


def test_the_frame_ends_with_its_turn_and_holds_what_was_said():
    text = talk.frame("Hello\nthere", "Ada", [("Ada", "Hi", "Hi Ada!")])
    assert text.endswith("Ada: Hello there\nChild:") and "Child: Hi Ada!" in text


def test_the_frame_is_a_neutral_transcript_that_never_names_it_nor_puts_words_in_its_mouth():
    """Speaker labels and lines only: no narrator line about it, no instruction to its speech, no
    words for what it sees or feels (its state reaches its speech through the prefix), never its
    given name (the world calls it Nova: the frame does not), and the only lines of its own are ones
    it said: no example exchange."""
    text = talk.frame("Nova, good morning!", "Ada")
    assert text == "Ada: Nova, good morning!\nChild:"
    assert talk.frame() == "Child:"                                    # nobody spoke: its turn alone
    assert talk.frame(thought="a cup", thinking=False) == "(Child thinks: a cup)\nChild:"
    assert talk.frame("hi", "Ada", thinking=True) == "Ada: hi\n(Child thinks:"
    for words in ("small child", "learning about the world", "short, simple", "sees", "feels",
                  "says one short thing", "It is nice to see you", "spoon"):
        assert words not in talk.frame("hi", "Ada", [("Ada", "Hello", "hello")]), words
    assert not hasattr(talk, "situation")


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
