"""The self decides; instruments serve; it wants to get better; its affect means something.

These pin the guarantees the owner asked for, each in a form that fails if it stops
being true: the policy — not a language model — chooses what happens; what it learns
about its instruments comes from what they actually did to it; tools it writes cannot
run until a person approves them; competence is only ever scored from something
checked; and valence has a fixed meaning rather than a sign chosen by initialization.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from brain.agency.mind import Instruments, Mind, _first_json, _safe_arithmetic
from brain.agency.tools import ToolBox
from brain.brain import Brain
from brain.checkpoint import LEGACY_ACTIONS, drop_mismatched_moments, load_compatible
from brain.config import Config
from brain.interface import InteractionSession
from brain.regions.basal_ganglia import ACTIONS
from brain.selfhood import SelfModel
from brain.selfhood.system import SelfSystem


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


class Voice:
    """A deterministic instrument, so the loop around it can be checked."""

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


def make_mind(cfg, tmp_path=None, seed=0, **kwargs) -> Mind:
    torch.manual_seed(seed)
    session = InteractionSession(Brain(cfg).eval(), cfg, torch.device("cpu"), ear_backend="learned")
    return Mind(session, journal=(tmp_path / "journal.txt") if tmp_path else None, **kwargs)


# --------------------------------------------------------------------- tools
def test_a_failing_tool_is_a_result_not_a_crash():
    box = ToolBox()
    box.add("divide", "divide", lambda a, b: a / b, a="float", b="float")
    assert box.call("divide", a=1, b=2).value == 0.5
    broken = box.call("divide", a=1, b=0)
    assert not broken.ok and "ZeroDivisionError" in broken.error
    assert not box.call("divide", a=1, c=2).ok
    assert not box.call("missing").ok


def test_a_tool_it_writes_cannot_run_until_a_person_approves_it(tmp_path):
    box = ToolBox(workspace=tmp_path)
    box.propose("double", "double a number", "def double(x):\n    return 2 * int(x)\n", x="int")
    refused = box.call("double", x=4)
    assert not refused.ok and "approved" in refused.error
    assert "double" in box.catalogue()                     # it is told it is waiting
    box.approve("double")
    assert box.call("double", x=4).value == 8
    saved = box.save_authored()
    assert saved and "Approved: True" in saved[0].read_text()


def test_broken_tools_are_refused_while_it_can_still_fix_them():
    box = ToolBox()
    with pytest.raises(ValueError, match="compile"):
        box.propose("bad", "broken", "def bad( :\n  pass")
    box.propose("empty", "defines nothing", "x = 1")
    with pytest.raises(ValueError, match="no callable"):
        box.approve("empty")
    assert "empty" in box.pending                          # still there to be fixed


def test_the_mind_has_no_way_to_approve_its_own_tools(tiny):
    mind = make_mind(tiny, instruments=Instruments(voice=Voice(
        '{"write_tool": {"name": "shout", "description": "upper", '
        '"source": "def shout(t):\\n    return t.upper()\\n", "parameters": {"t": "str"}}}'
    )))
    mind.session.perceive("hello")
    assert "waiting for your approval" in mind._use_tool("make a shouting tool")
    assert "shout" in mind.toolbox.pending and "shout" not in mind.toolbox.tools
    assert not mind.toolbox.call("shout", t="hi").ok


def test_the_calculator_is_only_a_calculator():
    assert _safe_arithmetic("6*7") == 42
    with pytest.raises(ValueError):
        _safe_arithmetic("__import__('os').system('true')")


def test_tool_calls_are_read_out_of_prose():
    assert _first_json('sure: {"tool": "calculate", "args": {"expression": "1+1"}} ok') == {
        "tool": "calculate", "args": {"expression": "1+1"}}
    assert _first_json("no json here") is None


# ------------------------------------------------------------ who is in charge
def test_the_callers_toolbox_and_self_are_the_ones_used(tiny):
    """Regression: an empty ToolBox and a newborn SelfModel are falsy, and `or` swapped
    in other objects — the caller's toolbox stayed empty and the caller saved a
    self-model the mind had never written to."""
    box, self_model = ToolBox(), SelfModel()
    assert len(box) == 0 and len(self_model) == 0
    session = InteractionSession(Brain(tiny).eval(), tiny, torch.device("cpu"), ear_backend="learned")
    mind = Mind(session, toolbox=box, self_model=self_model)
    assert mind.toolbox is box and mind.self_model is self_model
    assert "calculate" in box


def test_an_instrument_it_does_not_hold_is_never_chosen(tiny):
    mind = make_mind(tiny)                                 # no voice, no consultants
    mind.session.perceive("hello")
    for _ in range(20):
        choice = mind.decide()
        assert choice["probabilities"]["consult"] == 0.0
        assert choice["probabilities"]["use_tool"] == 0.0
        assert choice["action"] not in ("consult", "use_tool")


@pytest.mark.parametrize("helps", [True, False])
def test_it_learns_when_an_instrument_is_worth_picking_up(tiny, helps):
    """The self is master in the only sense that can be tested: whether it reaches for
    a model is learned from what reaching did to it, in both directions."""
    mind = make_mind(tiny, instruments=Instruments(voice=Voice()), policy_learning_rate=3e-3)
    mind.session.perceive("hello")
    before = mind.decide()["probabilities"]["consult"]
    for _ in range(60):
        for _ in range(8):
            choice = mind.decide()
            reward = (1.0 if helps else -1.0) if choice["action"] == "consult" else 0.0
            mind._log(choice, 0.5, 0.5, "", reward)
        mind.improve(minimum=8)
    after = mind.decide()["probabilities"]["consult"]
    assert (after > 2 * before) if helps else (after < before / 2), (before, after)


def test_a_turn_reports_what_it_chose_and_answers(tiny, tmp_path):
    mind = make_mind(tiny, tmp_path, instruments=Instruments(voice=Voice("I think so.")))
    result = mind.turn("is the sky blue?")
    assert result["reply"]
    assert all(step["action"] in ACTIONS for step in result["deliberation"])
    assert 0.0 <= result["confidence"] <= 1.0


def test_without_a_voice_it_still_answers_in_its_own_words(tiny):
    mind = make_mind(tiny)
    mind.explore = False
    result = mind.turn("hello")
    assert isinstance(result["reply"], str)


# ------------------------------------------------------------------- learning
def test_what_it_is_told_is_kept_as_told_and_reaches_the_corpus(tiny, tmp_path):
    mind = make_mind(tiny, tmp_path, instruments=Instruments(voice=Voice("Paris.")))
    mind.session.perceive("what is the capital of france")
    learned = []
    mind._act("consult", "what is the capital of france", learned)
    assert learned == ["Paris."]
    told = [e for e in mind.session.episodic.episodes if getattr(e, "source", "") == "told"]
    assert told and "Paris." in told[-1].text
    assert "Paris." in (tmp_path / "journal.txt").read_text()


def test_competence_is_only_scored_from_things_actually_checked(tiny):
    mind = make_mind(tiny, instruments=Instruments(voice=Voice(
        '{"tool": "calculate", "args": {"expression": "6*7"}}')))
    mind.explore = False
    for _ in range(3):
        mind.turn("what is six times seven?")
    domains = set(mind.self_model.competence)
    assert "conversation" not in domains                   # the old circular score
    assert "grounded_production" in domains                # what it heard, scored
    mind.session.perceive("calculate")
    mind._use_tool("calculate six times seven")
    assert mind.self_model.competence["using_tools"].attempts >= 1


def test_the_weakest_domain_becomes_what_it_works_on(tiny):
    mind = make_mind(tiny)
    for _ in range(25):
        mind.self_model.observe_outcome("using_tools", correct=0.9, confidence=0.5)
        mind.self_model.observe_outcome("grounded_production", correct=0.2, confidence=0.5)
    goal = mind.choose_goal()
    assert goal.domain == "grounded_production"
    assert mind.session.goal_stream == "competence:grounded_production"


def test_progress_on_its_goal_reaches_its_affect(tiny, monkeypatch):
    mind = make_mind(tiny)
    mind.session.goal_stream = "competence:grounded_production"
    monkeypatch.setattr(mind.session.curiosity, "progress",
                        lambda name: 0.3 if name == "competence:grounded_production" else 0.0)
    mind.session.perceive("hello")
    assert mind.state().learning_progress >= 0.3


# ------------------------------------------------------------------ feelings
def test_valence_means_better_or_worse_than_expected():
    """Without the anchor, valence is a readout whose sign nothing fixes, and every
    label attached to it rests on initialization. With it, progress beyond expectation
    reads as positive and a plateau after expecting progress as negative."""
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

    def read(progress, expected, surprise=0.5):
        with torch.no_grad():
            out = system.observe(memory, surprise=torch.full((8,), surprise),
                                 learning_progress=progress, expected_progress=expected)
        return float(out["affect"]["valence"].mean()), float(out["affect"]["arousal"].mean())

    assert read(0.10, 0.02)[0] > 0.2
    assert read(0.00, 0.08)[0] < -0.2
    assert read(0.05, 0.05, surprise=1.0)[1] > read(0.05, 0.05, surprise=0.0)[1] + 0.2


def test_what_counts_as_a_setback_is_not_recalibrated_by_talking():
    system = SelfSystem(model_dim=32, memory_dim=48).eval()
    before = float(system.rpe_scale)
    for _ in range(50):
        system.observe(torch.randn(2, 48), surprise=torch.rand(2),
                       learning_progress=0.5, expected_progress=0.0)
    assert float(system.rpe_scale) == before


# ------------------------------------------------------------ carrying forward
def test_a_five_action_self_is_carried_forward_not_retrained(tiny):
    brain = Brain(tiny)
    state = {k: v.clone() for k, v in brain.state_dict().items()}
    keep = [ACTIONS.index(a) for a in LEGACY_ACTIONS]
    for name in ("basal_ganglia.action_head.2.weight", "basal_ganglia.action_head.2.bias"):
        state[name] = torch.randn_like(state[name])[keep]
    table = "self_system.agency.action_embedding.weight"
    old_table = torch.randn(len(LEGACY_ACTIONS) + 1, state[table].shape[1])
    state[table] = old_table

    fresh = Brain(tiny)
    loaded, skipped, missing = load_compatible(fresh, state)
    assert not skipped and not missing
    head = fresh.basal_ganglia.action_head[2]
    for old, action in enumerate(LEGACY_ACTIONS):
        new = ACTIONS.index(action)
        assert torch.equal(head.weight[new], state["basal_ganglia.action_head.2.weight"][old])
    for action in ("consult", "use_tool"):
        assert float(head.weight[ACTIONS.index(action)].abs().sum()) == 0.0
    assert torch.equal(fresh.self_system.agency.action_embedding.weight[len(ACTIONS)],
                       old_table[len(LEGACY_ACTIONS)])


def test_optimizer_moments_for_a_reshaped_parameter_are_dropped():
    grown = torch.nn.Parameter(torch.zeros(7, 3))
    kept = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([grown, kept])
    optimizer.state[grown] = {"exp_avg": torch.zeros(5, 3), "exp_avg_sq": torch.zeros(5, 3)}
    optimizer.state[kept] = {"exp_avg": torch.zeros(2), "exp_avg_sq": torch.zeros(2)}
    assert drop_mismatched_moments(optimizer) == 1
    assert grown not in optimizer.state and kept in optimizer.state


def test_the_autonomous_loop_never_chooses_an_instrument_it_lacks():
    import inspect
    from brain.autonomy import loop
    source = inspect.getsource(loop.AutonomyLoop.decide) if hasattr(loop, "AutonomyLoop") else inspect.getsource(loop)
    assert 'ACTIONS.index("consult")] = 0.0' in source
    assert 'ACTIONS.index("use_tool")] = 0.0' in source


# ------------------------------------------------- training never credits instruments
def test_training_never_chooses_or_credits_an_instrument(tiny, video_file):
    """Training has no instruments. If consult were the argmax it used to be credited
    with the step's learning progress anyway — the self would come to prefer
    consulting from coincidence. Make it the overwhelming favourite and check that it
    is never chosen and its rows take exactly no gradient."""
    from torch.utils.data import DataLoader
    from brain.curriculum import Curriculum
    from brain.data import MediaWindowDataset
    from brain.training import LifespanTrainer

    cfg = dataclasses.replace(tiny, sequence_length=3, warmup_steps=2, lifetime_experience_hours=1.0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=20,
                              curriculum=Curriculum(cfg))
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    head = trainer.model.basal_ganglia.action_head[2]
    rows = [ACTIONS.index("consult"), ACTIONS.index("use_tool")]
    with torch.no_grad():
        head.bias[rows] = 50.0
    loader = DataLoader(MediaWindowDataset(video_file, cfg, sequence_length=3), batch_size=2)
    trainer.model.zero_grad(set_to_none=True)
    trainer.step("media", next(iter(loader)))
    assert head.weight.grad is not None
    assert float(head.weight.grad[rows].abs().sum()) == 0.0
    assert float(head.bias.grad[rows].abs().sum()) == 0.0
    assert float(head.weight.grad.abs().sum()) > 0.0          # the other actions still learn


# ------------------------------------------------------------- across sessions
def test_what_it_learned_while_talking_survives_the_session(tiny, tmp_path):
    mind = make_mind(tiny, instruments=Instruments(voice=Voice()), policy_learning_rate=3e-3)
    mind.session.perceive("hello")
    for _ in range(40):
        for _ in range(8):
            choice = mind.decide()
            mind._log(choice, 0.5, 0.5, "", 1.0 if choice["action"] == "consult" else 0.0)
        mind.improve(minimum=8)
    learned = mind.decide()["probabilities"]["consult"]
    path = mind.save(tmp_path / "brain.pt.mind.pt")

    later = make_mind(tiny, instruments=Instruments(voice=Voice()))     # fresh weights
    later.session.perceive("hello")
    assert later.load(path)["restored"] == "whole policy"
    assert len(later.decisions) == len(mind.decisions)
    later.session.state = mind.session.state
    later.session.last_outputs = mind.session.last_outputs
    assert abs(later.decide()["probabilities"]["consult"] - learned) < 1e-5


def test_a_newer_training_run_keeps_its_policy_but_not_the_instrument_rows(tiny, tmp_path):
    import os, time as _time
    mind = make_mind(tiny, instruments=Instruments(voice=Voice()))
    rows = [ACTIONS.index(a) for a in ("consult", "use_tool")]
    head = mind.brain.basal_ganglia.action_head[2]
    with torch.no_grad():
        head.bias[rows] = 3.0
        head.bias[ACTIONS.index("attend")] = -3.0
    path = mind.save(tmp_path / "brain.pt.mind.pt")
    checkpoint = tmp_path / "brain.pt"
    checkpoint.write_bytes(b"newer training checkpoint")
    future = _time.time() + 60
    os.utime(checkpoint, (future, future))

    later = make_mind(tiny, seed=5, instruments=Instruments(voice=Voice()))
    later_head = later.brain.basal_ganglia.action_head[2]
    attend_before = float(later_head.bias[ACTIONS.index("attend")])
    assert later.load(path, checkpoint=checkpoint)["restored"].startswith("instrument rows")
    assert torch.allclose(later_head.bias[rows], torch.full((2,), 3.0))
    assert float(later_head.bias[ACTIONS.index("attend")]) == attend_before


def test_every_consultation_was_chosen_by_the_self(tiny):
    mind = make_mind(tiny, instruments=Instruments(voice=Voice(
        '{"tool": "calculate", "args": {"expression": "2+2"}}')))
    for _ in range(12):
        mind.turn("what is two and two?")
    log = mind.instruments.log
    assert log, "the voice was never used"
    for entry in log:
        if entry["purpose"] == "consult":
            assert entry["action"] == "consult", entry
        if entry["purpose"] == "tool":
            assert entry["action"] == "use_tool", entry


def _choice(i: int):
    from brain.agency.mind import Decision

    return Decision("report", 1.0, 0.5, 0.5, reward=0.1, heard=f"line {i}")


def test_keeping_none_holds_none(tmp_path):
    """A count of 0 kept means none is held in memory. The trim used to be
    ``del items[:-keep]``, which at 0 deletes nothing, so every one was held for as long as
    the process lived. Every one is still counted, and what has a file is read back from it."""
    from brain.agency.logs import Recent
    from brain.agency.mind import Decisions

    recent = Recent(0)
    for i in range(300):
        recent.append(i)
    assert len(recent) == 300 and list(recent) == [] and recent._items == []

    nothing = Decisions(keep=0)
    for i in range(300):
        nothing.append(_choice(i))
    assert len(nothing) == 300 and nothing.in_memory == 0 and nothing.scores() == [] and list(nothing) == []

    home = Decisions(keep=50, hot=0)
    home.attach(tmp_path / "decisions.log")
    for i in range(300):
        home.append(_choice(i))
    assert home.in_memory == 0 and len(home.scores()) == 50
    assert [d.heard for d in home[-3:]] == ["line 297", "line 298", "line 299"]     # from the file

    again = Decisions(keep=50, hot=0)                                   # a restart
    again.attach(tmp_path / "decisions.log")
    assert again.in_memory == 0 and len(again) == 300 and again[-1].heard == "line 299"

    elsewhere = Decisions(keep=50, hot=0)                               # a Mind saved elsewhere
    for i in range(10):
        elsewhere.append(_choice(i))
    elsewhere.save_to(tmp_path / "other.log")
    assert elsewhere.in_memory == 0 and elsewhere[-1].heard == "line 9"
