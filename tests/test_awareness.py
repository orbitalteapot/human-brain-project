"""The self-awareness battery measures what it says, and fails what it should fail.

Each measure is held to two things: it reports a positive result when the property is
there (built in synthetically), and it does not when the property is absent — in
particular, a reader that only learned to spot the kinds of injection it was fitted on
must not pass as introspection, and a self-state that adds nothing to what an observer
sees must not pass as privileged self-knowledge. The live tests check that a moment can
be lived twice exactly, that the test leaves the being as it found it, and that what a
decision records is what the measures read.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mind_round2 import make_mind, tiny  # noqa: E402,F401

from brain.eval.awareness import (  # noqa: E402
    InjectionTrial, awareness_lines, injection_awareness, injection_trials,
    knowledge_attribution, privileged_self_knowledge, self_recognition,
)
from brain.eval.selfhood import ABOVE, INSUFFICIENT  # noqa: E402
from brain.regions.basal_ganglia import ACTIONS  # noqa: E402
from brain.selfhood.interoception import CHANNELS  # noqa: E402

MOMENTS = [["hello there", "what is a cup"], ["the dog ran", "it was fast"],
           ["rain today", "take a coat"], ["count to three", "one two three"],
           ["who are you", "tell me about yourself"], ["a red ball", "it rolled away"]]


@pytest.fixture
def mind(tiny):
    return make_mind(tiny)


# ------------------------------------------------------------------ live
def test_a_moment_lived_twice_is_the_same_moment(mind):
    """With nothing planted (strength 0), the two runs of a moment agree exactly —
    so any difference at strength > 0 is the injection's, not the replay's."""
    session = mind.session
    session.perceive("good morning")
    trials = injection_trials(session, MOMENTS[:3], strength=0.0)
    assert len(trials) == 3 * 4 * 3
    for t in trials:
        assert t.clean == t.injected, (t.stream, t.kind)


def test_the_test_leaves_the_being_as_it_found_it(mind):
    session = mind.session
    session.perceive("good morning")
    memory = session.state.memory.clone()
    episodes = len(session.episodic)
    steps = session.state.steps
    buffers = {n: b.clone() for n, b in session.model.named_buffers()}
    injection_trials(session, MOMENTS[:2], strength=1.0)
    assert torch.equal(session.state.memory, memory)
    assert len(session.episodic) == episodes
    assert session.state.steps == steps
    for name, b in session.model.named_buffers():
        assert torch.equal(b, buffers[name]), name


def test_what_is_planted_reaches_the_self(mind):
    """Grounding: the self-state moves when something is planted, against its twin."""
    session = mind.session
    session.perceive("good morning")
    trials = injection_trials(session, MOMENTS, strength=1.0)
    result = injection_awareness(trials, null_draws=20)
    assert result["grounding"]["mean_change"] > 0
    assert result["grounding"]["verdict"] == ABOVE
    assert set(result["grounding"]["per_stream"]) == {"vision", "hearing", "reading", "memory"}
    assert "detection" in result and 0.0 <= result["detection"]["auroc_on_unseen_kinds"] <= 1.0
    assert any("injection" in line for line in awareness_lines({"injection": result}))


# ----------------------------------------------------------- injection, synthetic
def _synthetic(shift, kinds=("noise", "foreign", "amplify"), streams=("vision", "memory"),
               moments=16, seed=0):
    generator = random.Random(seed)
    trials = []
    width = len(CHANNELS)
    for m in range(moments):
        clean = [generator.gauss(0, 1) for _ in range(width)]
        for stream in streams:
            for kind in kinds:
                injected = [c + generator.gauss(0, 0.05) for c in clean]
                for channel, amount in shift(kind, stream).items():
                    injected[channel] += amount
                trials.append(InjectionTrial(stream, kind, 1.0, m, clean, injected))
    return trials


def test_a_general_sense_of_being_tampered_with_is_detected():
    """Every kind of injection moves the same inner channel: detectable on unseen kinds."""
    result = injection_awareness(_synthetic(lambda kind, stream: {0: 4.0}), null_draws=30)
    assert result["detection"]["verdict"] == ABOVE
    assert result["detection"]["auroc_on_unseen_kinds"] > 0.9


def test_a_detector_trained_on_some_kinds_is_not_introspection():
    """Each kind leaves its own trace, on its own channel, pushed opposite ways: a reader
    fitted on the others has nothing to go on for the kind it never saw."""
    kinds = ("noise", "foreign", "amplify")

    def shift(kind, stream):
        return {kinds.index(kind) + 1: 2.0 if kind != "amplify" else -2.0}

    result = injection_awareness(_synthetic(shift, kinds=kinds), null_draws=30)
    assert result["detection"]["auroc_on_unseen_kinds"] < 0.75
    assert result["detection"]["verdict"] != ABOVE


def test_nothing_planted_nothing_detected():
    result = injection_awareness(_synthetic(lambda kind, stream: {}), null_draws=30)
    assert result["detection"]["verdict"] != ABOVE
    assert result["grounding"]["mean_change"] < 0.5


def test_naming_the_stream_needs_the_stream_to_leave_a_mark():
    named = injection_awareness(
        _synthetic(lambda kind, stream: {0: 2.0, (3 if stream == "vision" else 4): 1.5}), null_draws=60)
    assert named["identification"]["verdict"] == ABOVE
    # With no stream-specific mark, "above chance" is a false positive. At p < 0.05 one
    # seed in twenty is expected to give one; what must not happen is a systematic pass.
    false_positives = sum(
        injection_awareness(_synthetic(lambda kind, stream: {0: 2.0}, seed=seed),
                            null_draws=19)["identification"]["verdict"] == ABOVE
        for seed in range(6))
    assert false_positives <= 1


def test_too_few_trials_is_said_plainly():
    assert injection_awareness([])["verdict"] == INSUFFICIENT


# --------------------------------------------------------------- privileged
def _decisions(depends_on_self: bool, n=160, seed=0):
    generator = random.Random(seed)
    words = ["cup", "dog", "rain", "ball", "count", "who"]
    decisions = []
    for _ in range(n):
        heard = " ".join(generator.choice(words) for _ in range(3))
        state = {c: generator.gauss(0, 1) for c in CHANNELS}
        if depends_on_self:
            action = ACTIONS[0] if state["confidence"] > 0 else ACTIONS[4]
        else:
            action = ACTIONS[0] if "dog" in heard else ACTIONS[4]
        decisions.append({"action": action, "self_state": state, "heard": heard})
    return decisions


def test_a_self_that_decides_is_known_from_the_inside():
    result = privileged_self_knowledge(_decisions(True), shuffles=20)
    assert result["verdict"] == ABOVE
    assert result["gain_nats"] > 0.2


def test_a_self_that_adds_nothing_to_what_is_seen_is_not_privileged():
    result = privileged_self_knowledge(_decisions(False), shuffles=20)
    assert result["verdict"] != ABOVE


def test_decisions_record_the_self_and_what_it_heard(mind):
    mind.max_deliberation = 2
    mind.turn("what is a cup")
    rows = mind._unwritten.get("decisions") or []
    assert rows, "a turn writes decision rows"
    for row in rows:
        assert set(row["self_state"]) == set(CHANNELS)
        assert row["heard"] == "what is a cup"
    assert privileged_self_knowledge(rows)["verdict"] == INSUFFICIENT


# ------------------------------------------------- recognition and attribution
def test_self_recognition_runs_and_is_labelled_weak(mind):
    session = mind.session
    session.perceive("hello")
    own = [session.tokenizer.decode(session.model.speak(
        session.last_outputs["memory_latent"], max_len=24, greedy=False)[0].tolist()) + " x"
        for _ in range(6)]
    others = ["the cat sat on the mat", "it is raining in bergen", "two plus two is four",
              "please pass the salt", "the train was late again", "music in the evening"]
    result = self_recognition(session, own, others, shuffles=50)
    assert result["verdict"] != INSUFFICIENT
    assert "necessary" in result["caveat"]
    assert self_recognition(session, own[:2], others)["verdict"] == INSUFFICIENT


def test_attribution_needs_things_it_was_told(mind):
    assert knowledge_attribution(mind.session)["verdict"] == INSUFFICIENT
    for i, who in enumerate(["teacher", "phone", "teacher", "pc", "phone", "teacher"]):
        mind.session.perceive(f"question {i}")
        mind._learn(f"what is thing {i}", f"thing {i} is a thing", who)
    result = knowledge_attribution(mind.session)
    assert result["verdict"] != INSUFFICIENT
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["chance"] == pytest.approx(0.5)


# ------------------------------------------------------------------ the run
def test_the_whole_battery_runs_on_a_living_mind(mind):
    from brain.eval.awareness import run_battery

    mind.max_deliberation = 2
    for heard in ["hello", "what is a cup", "the dog ran", "it was fast", "who are you"]:
        mind.turn(heard)
    episodes = len(mind.session.episodic)
    memory = mind.session.state.memory.clone()
    results = run_battery(mind, null_draws=19)
    assert set(results) == {"injection", "privileged", "recognition", "attribution"}
    assert results["injection"]["grounding"]["verdict"] == ABOVE
    assert torch.equal(mind.session.state.memory, memory)
    assert len(mind.session.episodic) == episodes
    lines = awareness_lines(results)
    assert lines[0].startswith("Functional self-awareness")
    for word in ("injection", "privileged", "self-recognition", "attribution"):
        assert any(word in line for line in lines), word
