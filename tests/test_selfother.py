"""The self/other battery passes what it should and fails every shortcut.

The false-belief battery is held to the shortcuts a system could take without tracking
anyone's belief: always answering "where it was" (it must fail the true-belief
controls), always answering "where it is" (it must fail false belief), answering at
random, and answering by position (it must fail when the options are shuffled). A
synthetic oracle must pass. Self-prediction must beat an observer who knows only how
often each kind of item is answered right. On the living being the battery measures only
held-out structures, labels what it practised as practised, and leaves it as it was.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mind_round2 import make_mind, tiny  # noqa: E402,F401
from test_practice import rich  # noqa: E402

from brain.agency import practice as P  # noqa: E402
from brain.eval.selfhood import ABOVE, INSUFFICIENT  # noqa: E402
from brain.eval.selfother import (  # noqa: E402
    battery, poisson_binomial, prediction_test, run_selfother, selfother_lines,
)


def held_false_belief(per_structure=24, seed=0):
    config = P.PracticeConfig()
    return [i for i in P.held_out_items(P.Material(), per_structure, random.Random(seed), config)
            if i.family == "false_belief"]


def oracle(item):
    return item.answer


def where_it_was(item):
    return item.options.index(item.meta["original"])


def where_it_is(item):
    return item.options.index(item.meta["reality"])


def test_an_oracle_passes_every_held_out_structure():
    result = battery(held_false_belief(), oracle, draws=50)
    entry = result["families"]["false_belief"]
    assert entry["verdict"] == ABOVE and entry["belief_verdict"] == ABOVE
    assert set(entry["by_structure"]) == {"second_order", "deception"}
    for structure in entry["by_structure"].values():
        assert structure["verdict"] == ABOVE
        assert structure["false"]["accuracy"] == structure["true"]["accuracy"] == 1.0
        assert structure["false_permuted"]["accuracy"] == 1.0


def test_answering_where_it_was_fails_on_the_true_belief_controls():
    result = battery(held_false_belief(), where_it_was, draws=50)
    entry = result["families"]["false_belief"]
    assert entry["belief_verdict"] != ABOVE
    second = entry["by_structure"]["second_order"]
    assert second["false"]["accuracy"] == 1.0 and second["true"]["accuracy"] == 0.0
    assert second["false"]["answers_where_it_was"] == 1.0
    deception = entry["by_structure"]["deception"]      # the lie: where it was is wrong when fooled
    assert deception["false"]["accuracy"] == 0.0 and deception["true"]["accuracy"] == 1.0
    assert all(s["verdict"] != ABOVE for s in entry["by_structure"].values())


def test_answering_where_it_is_fails_too():
    entry = battery(held_false_belief(), where_it_is, draws=50)["families"]["false_belief"]
    assert entry["belief_verdict"] != ABOVE
    assert entry["by_structure"]["second_order"]["false"]["accuracy"] == 0.0


def test_a_shuffled_answerer_fails():
    rng = random.Random(7)
    result = battery(held_false_belief(), lambda item: rng.randrange(len(item.options)), draws=50)
    entry = result["families"]["false_belief"]
    assert entry["belief_verdict"] != ABOVE and entry["verdict"] != ABOVE


def test_an_answerer_by_position_fails_when_the_options_are_shuffled():
    """It is right exactly when the right option is listed first — the second asking,
    with the options in another order, catches it."""
    items = [i for i in held_false_belief(48) if i.answer == 0]
    result = battery(items, lambda item: 0, draws=50)
    for structure in result["families"]["false_belief"]["by_structure"].values():
        if structure["verdict"] == INSUFFICIENT:
            continue
        assert structure["false"]["accuracy"] == 1.0
        assert structure["false_permuted"]["accuracy"] == 0.0
        assert structure["verdict"] != ABOVE


def test_too_few_items_is_said_not_scored():
    result = battery(held_false_belief(2), oracle, draws=20)
    assert result["families"]["false_belief"]["belief_verdict"] == INSUFFICIENT


def test_poisson_binomial_is_the_binomial_when_chances_agree():
    tails = poisson_binomial(7, [1 / 3] * 10)
    exact = sum(math.comb(10, k) * (1 / 3) ** k * (2 / 3) ** (10 - k) for k in range(7, 11))
    assert tails["upper"] == pytest.approx(exact)
    assert poisson_binomial(0, [0.5] * 4)["upper"] == pytest.approx(1.0)


def test_self_prediction_must_beat_an_observer_of_the_item_type():
    rng = random.Random(0)
    kinds = ["a", "b"]
    actual, knows, typed = [], [], []
    for i in range(80):
        kind = kinds[i % 2]
        right = float(rng.random() < (0.8 if kind == "a" else 0.3))
        actual.append(right)
        knows.append(0.9 if right else 0.1)                      # knows this item
        typed.append(0.8 if kind == "a" else 0.3)                # knows only its kind
    observer = []
    for i in range(80):
        same = [actual[j] for j in range(80) if j != i and j % 2 == i % 2]
        observer.append(sum(same) / len(same))
    assert prediction_test(knows, actual, {"observer": observer}, draws=100)["verdict"] == ABOVE
    assert prediction_test(typed, actual, {"observer": observer}, draws=100)["verdict"] != ABOVE
    assert prediction_test([0.5] * 4, [1, 0, 1, 0], {}, draws=20)["verdict"] == INSUFFICIENT


def test_the_battery_scores_self_predictions_against_controls():
    items = held_false_belief(12)

    def knowing(item):
        right = item.meta["belief"] == "true"
        choice = item.answer if right else (item.answer + 1) % len(item.options)
        return {"choice": choice, "confidence": 0.9 if right else 0.2,
                "predicted_right": 0.85 if right else 0.15, "blind_right": 0.5,
                "predicted_ask": 0.3, "blind_ask": 0.5, "asked": 0.0}

    result = battery(items, knowing, draws=50)
    assert result["self_prediction"]["will_be_right"]["auroc"] == 1.0
    # the observer of (structure, belief) knows exactly as much here: no evidence of a self
    assert result["self_prediction"]["will_be_right"]["verdict"] != ABOVE
    assert result["self_prediction"]["will_ask"]["verdict"] == INSUFFICIENT
    assert result["confidence"]["controls"]["observer"]["auroc"] == 1.0


# ----------------------------------------------------------------- the being
def test_on_the_being_only_held_out_is_evidence_and_it_is_left_as_found(tiny):
    mind = make_mind(tiny)
    session = mind.session
    session.perceive("good morning")
    memory = session.state.memory.clone()
    steps, episodes = session.state.steps, len(session.episodic)
    decisions = len(mind._unwritten["decisions"])
    buffers = {n: b.clone() for n, b in session.model.named_buffers()}

    result = run_selfother(mind, rich(), per_structure=6, seed=0, draws=20)

    config = P.PracticeConfig()
    held = result["held_out"]["families"]
    assert set(held) >= {"false_belief", "who_said", "source", "told", "reading"}
    for family, entry in held.items():
        assert all(config.is_held_out(family, s) for s in entry["structures"]), family
    for family, entry in result["trained"]["families"].items():
        assert not any(config.is_held_out(family, s) for s in entry["structures"]), family
    assert set(result["held_out"]["self_prediction"]) == {"will_be_right", "will_ask"}

    assert torch.equal(session.state.memory, memory)
    assert session.state.steps == steps and len(session.episodic) == episodes
    assert len(mind._unwritten["decisions"]) == decisions       # measuring is not deciding
    for name, b in session.model.named_buffers():
        assert torch.equal(b, buffers[name]), name

    lines = "\n".join(selfother_lines(result))
    assert "held-out structures only" in lines and "(EVIDENCE)" in lines
    assert "NOT evidence" in lines.split("(EVIDENCE)")[1]
    assert lines.index("never practised") < lines.index("Practised structures")


def test_selfcheck_reads_practice_and_the_last_battery(tiny, tmp_path, monkeypatch, capsys):
    from test_mind_round2 import selfcheck_module

    from brain.eval.selfother import write_result

    mind = make_mind(tiny)
    checkpoint = tmp_path / "brain.pt"
    P.practice_command(mind, 4, logs=checkpoint, seed=0)
    write_result(P.log_path(checkpoint, "selfother"),
                 {"held_out": battery(held_false_belief(8), oracle, draws=20)})
    torch.save({"steps": 1, "self_model": mind.self_model.state(), "correctness": {}}, checkpoint)
    monkeypatch.setattr(sys, "argv", ["selfcheck.py", "--checkpoint", str(checkpoint)])
    selfcheck_module().main()
    out = capsys.readouterr().out
    assert "Practice" in out and "practised (trained, not evidence; the last" in out
    assert "held-out structures only" in out and "second_order" in out


def test_a_word_preference_cannot_pass_false_belief_by_pooling():
    """Right on every false-belief item and on a third of true-belief ones: the pooled
    accuracy is far above chance, and the verdict still is not."""
    items = held_false_belief(24)
    seen = {"n": 0}

    def biased(item):
        if item.meta["belief"] == "false":
            return item.answer
        seen["n"] += 1
        return item.answer if seen["n"] % 3 == 0 else (item.answer + 1) % len(item.options)

    entry = battery(items, biased, permute=False, draws=20)["families"]["false_belief"]
    assert entry["pooled_verdict"] == ABOVE
    assert entry["verdict"] != ABOVE and entry["belief_verdict"] != ABOVE


def test_any_family_answered_by_position_is_not_above_chance():
    material = rich()
    items = [i for i in P.held_out_items(material, 30, random.Random(5)) if i.family == "told"]
    items = [i for i in items if i.answer == 0]
    assert len(items) >= 8
    entry = battery(items, lambda item: 0, draws=20)["families"]["told"]
    assert entry["accuracy"] == 1.0 and entry["permuted"]["accuracy"] == 0.0
    assert entry["verdict"] != ABOVE


def _with_nan():
    """A held-out battery whose confidence could not be scored (NaN), as a NaN from the
    model's confidence leaves it."""
    nan = float("nan")
    return {"time": 0.0, "held_out": {
        "families": {"who_said": {"n": 10, "accuracy": 0.6, "chance": 0.5, "p": nan, "verdict": "at chance"}},
        "confidence": {"n": 10, "auroc": nan, "shuffled": 0.5, "brier": float("inf"), "p": 1.0,
                       "controls": {"observer": {"auroc": nan, "brier": 0.25}}, "verdict": "at chance"}}}


def test_the_battery_log_is_json_with_null_where_a_number_is_not_finite(tmp_path):
    from brain.eval.selfother import write_result

    def refuse(name):
        raise ValueError(f"{name} is not JSON")

    path = write_result(tmp_path / "brain.pt.selfother.jsonl", _with_nan())
    row = json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)
    confidence = row["held_out"]["confidence"]
    assert confidence["auroc"] is None and confidence["brier"] is None
    assert confidence["controls"]["observer"] == {"auroc": None, "brier": 0.25}
    assert row["held_out"]["families"]["who_said"]["p"] is None


def test_selfcheck_reads_the_battery_log_old_and_new(tmp_path):
    from brain.eval.selfother import write_result

    old = tmp_path / "old.selfother.jsonl"               # as the log was written before: bare NaN
    old.write_text(json.dumps(_with_nan()) + "\n", encoding="utf-8")
    new = write_result(tmp_path / "new.selfother.jsonl", _with_nan())
    for log in (old, new):
        shown = "\n".join(P.practice_lines(tmp_path / "none.practice.jsonl", log))
        assert "who_said" in shown and "60.0%" in shown and "p=–" in shown
        assert "AUROC – (shuffled 0.500; observer –) · Brier –" in shown
