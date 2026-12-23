"""The measures of the deciding self must tell a working claim from a broken one.

Each measure in ``brain/eval/selfhood.py`` that scores the Mind's claims — affect has a
meaning, instruments are used when they help, it wants to improve, the self decides
when a model runs — is fed a log where the property holds and one where it does not,
and must give different verdicts. A measure that passes both is a measure of nothing.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import pytest
import torch

from brain.agency.mind import Decision, Instruments, Mind
from brain.brain import Brain
from brain.config import Config
from brain.eval.selfhood import (
    ABOVE,
    AT,
    BELOW,
    HOLDS,
    INSUFFICIENT,
    VIOLATED,
    InstrumentAudit,
    TurnAudit,
    affect_meaning,
    competence_snapshot,
    instrument_use,
    load_records,
    report,
    wanting_to_improve,
    who_decides,
)
from brain.interface import InteractionSession
from brain.selfhood import SelfModel
from brain.selfhood.interoception import InteroceptiveState
from brain.selfhood.system import SelfSystem

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------- affect
def _states(n=80, seed=0, anchored=True, sign=1.0):
    generator = random.Random(seed)
    states = []
    for _ in range(n):
        progress_minus_expected = generator.gauss(0.0, 0.05)
        surprise = generator.random()
        if anchored:
            valence = sign * math.tanh(progress_minus_expected / 0.1) + generator.gauss(0, 0.1)
            arousal = 1.0 / (1.0 + math.exp(-4.0 * (surprise - 0.5))) + generator.gauss(0, 0.05)
        else:
            valence, arousal = generator.uniform(-1, 1), generator.random()
        states.append(InteroceptiveState(
            valence=valence, arousal=arousal, surprise=surprise,
            progress_error=-progress_minus_expected,
        ))
    return states


def test_affect_that_means_what_the_anchor_says_is_above_chance():
    result = affect_meaning(_states(anchored=True))
    assert result["verdict"] == ABOVE
    for axis in ("valence", "arousal"):
        assert result[axis]["verdict"] == ABOVE
        assert result[axis]["correlation"] > result[axis]["control"] + 0.3


def test_affect_unrelated_to_its_appraisal_is_at_chance():
    result = affect_meaning(_states(anchored=False))
    assert result["verdict"] == AT
    assert result["valence"]["verdict"] == AT and result["arousal"]["verdict"] == AT


def test_valence_with_the_sign_inverted_is_below_chance():
    """The failure the anchor exists to prevent: the words for a state are backwards."""
    result = affect_meaning(_states(anchored=True, sign=-1.0))
    assert result["valence"]["verdict"] == BELOW
    assert result["arousal"]["verdict"] == ABOVE
    assert result["verdict"] == BELOW


def test_too_few_states_says_so():
    result = affect_meaning(_states(n=5))
    assert result["verdict"] == INSUFFICIENT
    assert "need" in result["valence"]["missing"]


def test_affect_is_read_from_the_states_a_saved_autobiography_kept():
    life = SelfModel()
    for state in _states(n=40):
        life.remember_self("confusion", "lost the thread", state=state)
    restored = SelfModel()
    restored.load_state(json.loads(json.dumps(life.state())))
    states = [episode.state for episode in restored.autobiography]
    assert isinstance(states[0], dict)
    assert affect_meaning(states)["verdict"] == ABOVE


def test_the_trained_self_system_passes_its_own_affect_measure():
    """The measure, on the real module: once the anchor is trained, the states it
    reports carry the meaning the anchor gives them."""
    torch.manual_seed(0)
    system = SelfSystem(model_dim=32, memory_dim=48).train()
    optimizer = torch.optim.Adam(system.parameters(), lr=3e-3)
    memory = torch.randn(8, 48)
    for _ in range(300):
        observation = system.observe(
            memory + 0.1 * torch.randn_like(memory), surprise=torch.rand(8),
            learning_progress=float(torch.rand(())) * 0.1,
            expected_progress=float(torch.rand(())) * 0.1,
        )
        loss, _ = system.losses(observation)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    system.eval()

    states = []
    with torch.no_grad():
        for _ in range(60):
            observation = system.observe(
                memory, surprise=torch.full((8,), float(torch.rand(()))),
                learning_progress=float(torch.rand(())) * 0.1,
                expected_progress=float(torch.rand(())) * 0.1,
            )
            states.append(observation["state"])
    result = affect_meaning(states)
    assert result["valence"]["verdict"] == ABOVE, result["valence"]
    assert result["arousal"]["verdict"] == ABOVE, result["arousal"]


# ------------------------------------------------------------ instruments
def _decisions(n=160, seed=0, works=True):
    generator = random.Random(seed)
    log = []
    for _ in range(n):
        confidence = generator.random()
        if works:
            consult = generator.random() < (0.6 if confidence < 0.5 else 0.1)
        else:
            consult = generator.random() < 0.3
        action = "consult" if consult else generator.choice(["attend", "replay", "ask"])
        gain = 0.0
        if action == "consult":
            gain = (0.08 if works else 0.0) + generator.gauss(0.0, 0.03)
        elif action == "replay":
            gain = generator.gauss(0.0, 0.03)
        log.append(Decision(action=action, probability=0.3, confidence_before=confidence,
                            confidence_after=confidence + gain))
    return log


def test_consulting_when_unsure_and_being_helped_is_above_chance():
    result = instrument_use(_decisions(works=True))
    assert result["when"]["verdict"] == ABOVE
    assert result["when"]["rate_when_unsure"] > result["when"]["rate_when_sure"]
    assert result["helps"]["verdict"] == ABOVE
    assert result["helps"]["gain"] > result["helps"]["control"]
    assert result["verdict"] == ABOVE


def test_consulting_at_random_to_no_effect_is_at_chance():
    result = instrument_use(_decisions(works=False))
    assert result["when"]["verdict"] == AT
    assert result["helps"]["verdict"] == AT
    assert result["verdict"] == AT


def test_instrument_use_reads_a_log_written_as_json(tmp_path):
    path = tmp_path / "decisions.jsonl"
    path.write_text("\n".join(json.dumps(dataclasses.asdict(d)) for d in _decisions()))
    assert instrument_use(load_records(path))["verdict"] == ABOVE
    # A sharper control than attend, which perceives nothing and so never moves.
    assert instrument_use(load_records(path), control="replay")["helps"]["verdict"] == ABOVE


def test_a_short_decision_log_is_not_enough():
    result = instrument_use(_decisions(n=8))
    assert result["when"]["verdict"] == INSUFFICIENT
    assert result["verdict"] == INSUFFICIENT


# ------------------------------------------------------------------ wanting
def _life(periods=12, seed=0, goal_rises=True, goal="grounded_production"):
    """Competence snapshots of a run in which ``goal`` is pursued throughout."""
    generator = random.Random(seed)
    life = SelfModel()
    snapshots = [competence_snapshot(life, goal="", timestamp=0.0)]
    accuracy = {goal: 0.2, "using_tools": 0.6, "writing_tools": 0.5}
    for period in range(periods):
        for domain, rate in accuracy.items():
            for _ in range(30):
                life.observe_outcome(domain, correct=float(generator.random() < rate),
                                     confidence=0.5)
        snapshots.append(competence_snapshot(life, goal=goal, timestamp=float(period + 1)))
        if goal_rises:
            accuracy[goal] = min(accuracy[goal] + 0.05, 0.95)
    return snapshots


def test_rising_where_it_is_trying_is_above_chance():
    result = wanting_to_improve(_life(goal_rises=True))
    assert result["verdict"] == ABOVE
    assert result["goal_gain"] > result["other_gain"]
    assert abs(result["control"]) < result["gap"]
    assert result["caveat"]                 # regression to the mean is not excluded


def test_no_more_rise_where_it_is_trying_is_at_chance_as_often_as_chance_allows():
    """A flat goal domain is called a rise about one run in twenty, which is what a
    5% test should do; a rising one is called a rise almost every time."""
    flat = [wanting_to_improve(_life(goal_rises=False, seed=seed), trials=500)["verdict"]
            for seed in range(40)]
    rising = [wanting_to_improve(_life(goal_rises=True, seed=seed), trials=500)["verdict"]
              for seed in range(40)]
    assert flat.count(ABOVE) <= 5 and flat.count(AT) >= 30, flat
    assert rising.count(ABOVE) >= 38, rising


def test_a_rise_the_ablated_run_shows_too_is_not_wanting():
    """If the goal domain rises as much with the drive switched off, being the weakest
    explains it and wanting does not."""
    with_drive = _life(goal_rises=True, seed=1)
    assert wanting_to_improve(with_drive)["verdict"] == ABOVE
    same = wanting_to_improve(with_drive, control_snapshots=_life(goal_rises=True, seed=2))
    assert same["verdict"] == AT and not same["caveat"]
    flat = wanting_to_improve(with_drive, control_snapshots=_life(goal_rises=False, seed=2))
    assert flat["verdict"] == ABOVE and flat["p_vs_control_run"] < 0.05


def test_without_snapshots_it_says_they_were_not_recorded():
    result = wanting_to_improve([])
    assert result["verdict"] == INSUFFICIENT
    assert "not recorded" in result["missing"] or "no competence snapshots" in result["missing"]


# -------------------------------------------------------------- who decides
def test_only_chosen_calls_holds_and_any_other_call_violates():
    chosen = [TurnAudit(actions=["attend", "consult"], calls=["consult"]),
              TurnAudit(actions=["use_tool"], calls=["use_tool"]),
              TurnAudit(actions=["ask"], calls=[])]
    result = who_decides(chosen)
    assert result["verdict"] == HOLDS and result["unlicensed_turn_fraction"] == 0.0

    worded = chosen + [TurnAudit(actions=["attend"], calls=[""])]
    result = who_decides(worded)
    assert result["verdict"] == VIOLATED
    assert result["unlicensed_turn_fraction"] == pytest.approx(0.25)
    assert result["by_context"] == {"wording the reply": 1}

    # Two calls on one consult decision: the second was not chosen.
    extra = who_decides([TurnAudit(actions=["consult"], calls=["consult", "consult"])])
    assert extra["verdict"] == VIOLATED

    assert who_decides([])["verdict"] == INSUFFICIENT


@pytest.fixture(scope="module")
def tiny() -> Config:
    return dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", episodic_capacity=200,
    )


class Model:
    """A deterministic borrowed model that counts what it is asked."""

    device = torch.device("cpu")

    class tokenizer:
        @staticmethod
        def encode(text):
            return [1, 2, 3]

        @staticmethod
        def decode(ids):
            return ""

    def __init__(self, reply="an answer"):
        self.reply = reply
        self.prompts = 0

    def generate_text(self, input_ids, max_new_tokens, **kwargs):
        self.prompts += 1
        return [self.reply]


def _mind(cfg, seed=0, **kwargs) -> Mind:
    torch.manual_seed(seed)
    session = InteractionSession(Brain(cfg).eval(), cfg, torch.device("cpu"), ear_backend="learned")
    return Mind(session, **kwargs)


def test_a_mind_with_only_consultants_runs_a_model_only_when_it_chose_to(tiny):
    consultant = Model("Paris.")
    mind = _mind(tiny, instruments=Instruments(consultants={"teacher": consultant}))
    with InstrumentAudit(mind) as audit:
        for _ in range(30):
            mind.turn("what is the capital of france?")
            if any(d.action == "consult" for d in mind.decisions):
                break
    consulted = sum(d.action == "consult" for d in mind.decisions)
    assert consulted > 0, "the policy never chose to consult; nothing was tested"
    result = who_decides(audit.turns)
    assert result["verdict"] == HOLDS
    assert result["licensed_calls"] == result["calls"] == consultant.prompts == consulted
    assert "generate_text" not in vars(consultant) and "turn" not in vars(mind)


def test_a_model_run_by_code_rather_than_chosen_is_caught(tiny):
    consultant = Model("Paris.")
    mind = _mind(tiny, instruments=Instruments(consultants={"teacher": consultant}))
    mind.session.perceive("hello")
    with InstrumentAudit(mind) as audit:
        mind._act("consult", "what is the capital of france?", [])
    result = who_decides(audit.turns)
    assert result["verdict"] == VIOLATED
    assert consultant.prompts == result["calls"] == 1


def test_every_call_a_voiced_mind_makes_unchosen_is_wording(tiny):
    """The voice words replies without being chosen. The audit counts every one of
    those calls as expression, and none of them may be a consultation the policy did
    not choose."""
    voice = Model("I think so.")
    mind = _mind(tiny, instruments=Instruments(voice=voice))
    with InstrumentAudit(mind) as audit:
        for _ in range(4):
            mind.turn("is the sky blue?")
    result = who_decides(audit.turns)
    assert result["calls"] + result["expression_calls"] == voice.prompts > 0
    assert result["expression_calls"] > 0
    assert result["unlicensed_calls"] == 0 and result["verdict"] == HOLDS


def test_a_model_call_the_mind_never_logged_fails_the_check(tiny):
    """The audit pairs calls with the Mind's log; a route around the log must only ever
    fail the check. A voice called directly, with no log entry, is knowledge — and no
    chosen action licensed it."""
    voice = Model("anything")
    mind = _mind(tiny, instruments=Instruments(voice=voice))
    with InstrumentAudit(mind) as audit:
        voice.generate_text(input_ids=None, max_new_tokens=1)
    result = who_decides(audit.turns)
    assert result["unlicensed_calls"] == 1 and result["verdict"] == VIOLATED


# ---------------------------------------------------------------- reporting
def test_report_prints_each_measure_beside_its_control():
    text = report({
        "affect_meaning": affect_meaning(_states()),
        "instrument_use": instrument_use(_decisions()),
        "wanting": wanting_to_improve(_life()),
        "who_decides": who_decides([TurnAudit(actions=["ask"], calls=["ask"])]),
    })
    assert "Affect meaning" in text and "shuffled" in text
    assert "Instruments" in text and "Wanting" in text
    assert "Who decides" in text and "VIOLATED" in text and "wording a question" in text


def _selfcheck():
    spec = importlib.util.spec_from_file_location("selfcheck", ROOT / "selfcheck.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_selfcheck_reports_what_it_has_and_names_what_it_lacks(tmp_path, monkeypatch, capsys):
    life = SelfModel()
    for state in _states(n=40):
        life.remember_self("confusion", "lost the thread", state=state)
    checkpoint = tmp_path / "brain.pt"
    torch.save({"steps": 10, "self_model": life.state(), "correctness": {}}, checkpoint)
    selfcheck = _selfcheck()

    monkeypatch.setattr(sys, "argv", ["selfcheck.py", "--checkpoint", str(checkpoint)])
    selfcheck.main()
    missing = capsys.readouterr().out
    assert "Affect meaning" in missing and "above chance" in missing
    assert "no decision log" in missing
    assert "no competence snapshots" in missing
    assert "no instrument audit" in missing

    def write(suffix, rows):
        path = checkpoint.with_suffix(checkpoint.suffix + suffix)
        path.write_text("\n".join(json.dumps(row) for row in rows))

    write(".decisions.jsonl", [dataclasses.asdict(d) for d in _decisions()])
    write(".competence.jsonl", _life())
    write(".instruments.jsonl", [dataclasses.asdict(TurnAudit(actions=["consult"], calls=["consult"]))
                                 for _ in range(3)])
    selfcheck.main()
    present = capsys.readouterr().out
    assert "no decision log" not in present and "consult chosen" in present
    assert "Wanting         goal domain" in present and "/period" in present
    assert "Who decides" in present and "holds" in present
