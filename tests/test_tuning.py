"""It tunes its own core — within bounds, measured, and undone when it harms.

A grown layer must change nothing until training moves it (the brain computes exactly
what it did), must join the optimizer and the slow target, and must come out cleanly
when the round that follows is not kept. The learning-rate scaling must not outlive the
round. The tuner must learn which plans help from what they did, ask for growth only
when ordinary tuning has stopped paying, and respect the owner's limits. A change to
its own code, written by its voice, must go through the gate and be on the instrument
record as its own act.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sleep import QUICK, TOLD, journal, tiny, trainer  # noqa: E402,F401

from brain.agency.tuning import GROWTH_PLANS, PLANS, Tuner, grow, identity_block, tune, ungrow  # noqa: E402


def _workspace_out(model, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(2, 7, model.cfg.model_dim)
    model.eval()
    with torch.no_grad():
        return model.prefrontal_cortex.workspace(x)


def test_a_grown_layer_changes_nothing_until_it_learns(trainer):
    model = trainer.model
    before = _workspace_out(model)
    layers = len(model.prefrontal_cortex.workspace.layers)
    params_before = sum(len(g["params"]) for g in trainer.optimizer.param_groups)
    growth = grow(trainer)
    assert len(model.prefrontal_cortex.workspace.layers) == layers + 1
    assert trainer.cfg.transformer_layers == layers + 1
    assert torch.equal(_workspace_out(model), before)          # exactly the same function
    added = sum(len(g["params"]) for g in trainer.optimizer.param_groups) - params_before
    assert added == len(growth.params) > 0
    target_layers = trainer.target["prefrontal_cortex"].workspace.layers
    assert len(target_layers) == layers + 1
    # It does learn: the zeroed projections receive gradient.
    model.train()
    out = model.prefrontal_cortex.workspace(torch.randn(2, 7, model.cfg.model_dim))
    out.pow(2).mean().backward()
    assert growth.block.attention.o_proj.weight.grad.abs().sum() > 0
    assert growth.block.ffn.down_proj.weight.grad.abs().sum() > 0
    ungrow(growth)
    assert len(model.prefrontal_cortex.workspace.layers) == layers
    assert len(target_layers) == layers
    assert sum(len(g["params"]) for g in trainer.optimizer.param_groups) == params_before
    assert trainer.cfg.transformer_layers == layers
    assert torch.equal(_workspace_out(model), before)


def test_identity_block_is_a_copy(trainer):
    template = trainer.model.prefrontal_cortex.workspace.layers[-1]
    block = identity_block(template)
    assert block is not template
    assert block.attention.q_proj.weight.data_ptr() != template.attention.q_proj.weight.data_ptr()
    assert template.attention.o_proj.weight.abs().sum() > 0


def test_a_kept_growth_stays_and_a_refused_one_is_taken_out(trainer, journal, text_dir):
    layers = len(trainer.model.prefrontal_cortex.workspace.layers)
    base = list(trainer.scheduler.base_lrs)

    def refused(trainer, *args, **options):
        return {"slept": True, "kept": False, "learned": 0.1, "forgetting": 0.5, "steps": 3}

    report = tune(trainer, "grow", journal, text_dir, run=refused)
    assert not report["grew"]
    assert len(trainer.model.prefrontal_cortex.workspace.layers) == layers
    assert trainer.scheduler.base_lrs == base

    report = tune(trainer, "grow", journal, text_dir, **QUICK)
    assert report["slept"]
    expected = layers + 1 if report["kept"] else layers
    assert len(trainer.model.prefrontal_cortex.workspace.layers) == expected
    assert trainer.scheduler.base_lrs == pytest.approx(base)


def test_the_learning_rate_is_scaled_for_the_round_only(trainer, journal, text_dir):
    base = list(trainer.scheduler.base_lrs)
    seen = {}

    def spy(trainer, *args, **options):
        seen["base"] = list(trainer.scheduler.base_lrs)
        seen["options"] = options
        return {"slept": True, "kept": True, "learned": 0.0, "forgetting": 0.0}

    tune(trainer, "intense", journal, text_dir, run=spy)
    assert seen["base"] == pytest.approx([b * PLANS["intense"].lr_scale for b in base])
    assert seen["options"]["max_steps"] == PLANS["intense"].steps
    assert trainer.scheduler.base_lrs == pytest.approx(base)


def test_a_real_round_is_measured_by_sleeps_guard(trainer, journal, text_dir):
    report = tune(trainer, "focused", journal, text_dir, **QUICK)
    assert report["plan"] == "focused" and report["slept"]
    for key in ("learned", "forgetting", "kept", "journal_loss_before", "corpus_loss_after"):
        assert key in report


# ------------------------------------------------------------------- tuner
def test_it_learns_which_plans_help():
    tuner = Tuner(seed=1)
    tried = []
    for _ in range(4):
        plan, why = tuner.choose()
        assert why == "not tried yet"
        tried.append(plan)
        tuner.credit(plan, {"kept": True, "learned": 0.5 if plan == "focused" else 0.01,
                            "forgetting": 0.0})
    assert set(tried) == set(PLANS) - set(GROWTH_PLANS)
    picks = [tuner.choose(temperature=0.2)[0] for _ in range(50)]
    assert picks.count("focused") > 40


def test_forgetting_costs_more_than_learning_earns():
    tuner = Tuner()
    fast = tuner.credit("intense", {"kept": True, "learned": 0.1, "forgetting": 0.02})
    slow = tuner.credit("gentle", {"kept": True, "learned": 0.05, "forgetting": 0.0})
    assert slow > fast
    undone = tuner.credit("steady", {"kept": False, "learned": 0.3, "forgetting": 0.2})
    assert undone <= 0


def test_it_asks_to_grow_only_when_practice_stops_paying(trainer):
    from brain.growth import measure

    tuner = Tuner()
    tuner.set_budget(measure(trainer))           # measured on this machine (test_growth_budget.py)
    assert tuner.can_grow(trainer.model, trainer.cfg)[0] is False
    for _ in range(3):
        tuner.credit("steady", {"kept": True, "learned": 0.001, "forgetting": 0.0})
    able, why = tuner.can_grow(trainer.model, trainer.cfg)
    assert able, why
    assert tuner.choose(trainer.model, trainer.cfg)[0] == "grow"
    # No count of layers is a ceiling: only the measured budget (an old tuner's max_layers is not one).
    tuner.max_layers = len(trainer.model.prefrontal_cortex.workspace.layers)
    assert tuner.can_grow(trainer.model, trainer.cfg)[0] is True
    tuner.budget, tuner.memory_budget_bytes = None, 1.0
    able, why = tuner.can_grow(trainer.model, trainer.cfg)
    assert not able and "budget" in why
    copy = Tuner()
    copy.load_state(tuner.state())
    # What it learned is carried; the budget is measured again where it is used.
    assert copy.records["steady"].tries == 3 and copy.memory_budget_bytes is None


# ------------------------------------------------------- changing its code
class Voice:
    """A text-native borrowed model (as an aux brain is) that answers from a script."""

    device = torch.device("cpu")

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def complete(self, prompt, max_new_tokens=200, **_):
        self.prompts.append(prompt)
        return self.answers.pop(0)


def _repo(tmp_path):
    repo = tmp_path / "self"
    (repo / "brain").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "brain" / "__init__.py").write_text("")
    (repo / "brain" / "habits.py").write_text('"""Small habits."""\n\nPATIENCE = 1\n')
    (repo / "tests" / "test_habits.py").write_text(
        "from brain.habits import PATIENCE\n\ndef test_patient():\n    assert PATIENCE >= 1\n")
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=O", "-c", "user.email=o@x", "commit", "-qm", "s"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    return repo


def test_its_voice_writes_a_change_that_goes_through_the_gate(tmp_path, monkeypatch):
    from test_mind_round2 import make_mind

    from brain.guard import containment
    from brain.agency.mind import Instruments
    from brain.guard.selfchange import SelfChange
    from brain.eval.selfhood import InstrumentAudit, who_decides
    from test_mind_round2 import tiny as tiny_fixture  # noqa: F401

    cfg = dataclasses.replace(
        __import__("brain.config", fromlist=["Config"]).Config(), model_dim=64, transformer_heads=4,
        memory_dim=96, transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1, narrative_layers=1,
        video_frames=2, num_object_slots=3, workspace_audio_tokens=4, workspace_text_tokens=4,
        workspace_memory_tokens=2, text_tokens=32, param_dtype="fp32", episodic_capacity=200)
    repo = _repo(tmp_path)
    diff = ("```diff\n--- a/brain/habits.py\n+++ b/brain/habits.py\n@@ -1,3 +1,3 @@\n"
            ' """Small habits."""\n \n-PATIENCE = 1\n+PATIENCE = 2\n```')
    voice = Voice(['{"files": ["brain/habits.py"]}', diff])
    mind = make_mind(cfg, instruments=Instruments(voice=voice))
    monkeypatch.setattr(containment, "available", lambda: (False, "test"))   # so it waits for the owner
    mind.selfchange = SelfChange(repo, mode="auto", record=tmp_path / "changes.jsonl")
    audit = InstrumentAudit(mind)
    said = mind.write_change("I give up on questions too quickly.")
    audit.detach()
    assert said.startswith("[change ") and "new" in said
    change = mind.last_change
    assert change.files == ["brain/habits.py"] and change.status == "new"
    assert "brain/habits.py" in voice.prompts[0] and "PATIENCE = 1" in voice.prompts[1]
    # Its own act, on the record, licensed by the decision to change and nothing else.
    decides = who_decides(audit.turns)
    assert decides["calls"] == 2 and decides["unlicensed_calls"] == 0
    rows = mind._unwritten["instruments"]
    assert rows[-1]["actions"] == ["change"]
    # The owner applies it.
    assert mind.selfchange.approve(change.id).status == "applied"
    assert "PATIENCE = 2" in (repo / "brain" / "habits.py").read_text()


def test_without_a_gate_or_a_reason_nothing_is_written(tmp_path):
    from test_mind_round2 import make_mind

    from brain.agency.mind import Instruments

    cfg = dataclasses.replace(
        __import__("brain.config", fromlist=["Config"]).Config(), model_dim=64, transformer_heads=4,
        memory_dim=96, transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1, narrative_layers=1,
        video_frames=2, num_object_slots=3, workspace_audio_tokens=4, workspace_text_tokens=4,
        workspace_memory_tokens=2, text_tokens=32, param_dtype="fp32", episodic_capacity=200)
    voice = Voice([])
    mind = make_mind(cfg, instruments=Instruments(voice=voice))
    assert "no gate" in mind.write_change("anything")
    from brain.guard.selfchange import SelfChange

    mind.selfchange = SelfChange(_repo(tmp_path), mode="propose", record=tmp_path / "c.jsonl")
    mind.goal = None
    assert "no reason" in mind.write_change("")
    assert voice.prompts == []
