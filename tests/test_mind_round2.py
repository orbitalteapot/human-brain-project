"""The self is master; borrowed models only express what it supplies.

Each test pins one guarantee of ``brain/agency/mind.py`` in a form that fails if the
guarantee stops holding:

* knowledge enters a turn only through a ``consult`` or ``use_tool`` the policy chose —
  checked with ``InstrumentAudit`` and ``who_decides`` over several voiced turns;
* the voice words replies from the self's own draft and this turn's findings, with no
  open dialogue to continue and nothing it could answer from on its own;
* the policy is kept in float32 inside a bf16 brain, so live updates move it;
* nothing a voice proposes as a tool call can crash a turn;
* the calculator cannot be made to run for ever;
* the logs ``write_logs`` appends are the ones ``selfcheck.py`` reads;
* ``want=False`` is a real ablation of the goal drive.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from brain.agency.mind import Instruments, Mind, _safe_arithmetic
from brain.agency.tools import ToolBox
from brain.brain import Brain
from brain.config import Config
from brain.eval.selfhood import (
    HOLDS,
    InstrumentAudit,
    instrument_use,
    load_records,
    wanting_to_improve,
    who_decides,
)
from brain.interface import InteractionSession
from brain.regions.basal_ganglia import ACTIONS

ROOT = Path(__file__).resolve().parents[1]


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
    """A deterministic borrowed model that keeps every prompt it was given."""

    device = torch.device("cpu")

    class _Tokenizer:
        def __init__(self, owner):
            self.owner = owner

        def encode(self, text):
            self.owner.prompts.append(text)
            return [1, 2, 3]

        def decode(self, ids):
            return ""

    def __init__(self, reply="an answer"):
        self.reply = reply
        self.prompts = []
        self.tokenizer = Voice._Tokenizer(self)

    def generate_text(self, input_ids, max_new_tokens, **kwargs):
        return [self.reply() if callable(self.reply) else self.reply]


def make_mind(cfg, seed=0, dtype=None, **kwargs) -> Mind:
    torch.manual_seed(seed)
    brain = Brain(cfg)
    if dtype is not None:
        brain = brain.to(dtype=dtype)
    session = InteractionSession(brain.eval(), cfg, torch.device("cpu"), ear_backend="learned")
    return Mind(session, **kwargs)


def script(mind: Mind, actions):
    """Make the policy's next choices these, keeping its real distribution and state."""
    original = mind.decide
    queue = list(actions)

    def decide():
        choice = original()
        if queue:
            action = queue.pop(0)
            choice.update(action=action, index=ACTIONS.index(action),
                          probability=choice["probabilities"][action])
        return choice

    mind.decide = decide


def favour(mind: Mind, **bias):
    head = mind.brain.basal_ganglia.action_head[2]
    with torch.no_grad():
        for action, value in bias.items():
            head.bias[ACTIONS.index(action)] = value


def selfcheck_module():
    spec = importlib.util.spec_from_file_location("selfcheck", ROOT / "selfcheck.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOOL_CALL = '{"tool": "calculate", "args": {"expression": "2+2"}}'


# ------------------------------------------------------------- who decides
def test_with_a_voice_no_knowledge_reaches_a_turn_unless_the_self_chose_it(tiny):
    """The voice runs on every turn — to word the reply — so the audit counts calls the
    policy did not choose. Paired with the Mind's own record of each call's purpose,
    none of those may be a knowledge call: every consultation and tool proposal ran
    under the consult or use_tool the policy chose, one call per choice."""
    voice = Voice(TOOL_CALL)
    mind = make_mind(tiny, seed=1, instruments=Instruments(voice=voice))
    favour(mind, consult=3.0, use_tool=3.0, ask=1.5, report=1.0)
    start = len(mind.instruments.log)
    with InstrumentAudit(mind) as audit:
        for _ in range(8):
            mind.turn("what is two and two?")

    entries = mind.instruments.log[start:]
    knowledge = sum(len(turn.calls) for turn in audit.turns)
    expression = sum(len(turn.expression) for turn in audit.turns)
    assert len(entries) == knowledge + expression == len(voice.prompts) > 0
    assert all(turn.label != "outside a turn" for turn in audit.turns)

    purposes = [entry["purpose"] for entry in entries]
    assert set(purposes) <= {"consult", "tool", "reply", "question"}
    assert knowledge == purposes.count("consult") + purposes.count("tool")
    assert expression == purposes.count("reply") + purposes.count("question")
    # Wording happens only after deliberation (the reply) or for a chosen ask.
    assert all(context in ("", "ask") for turn in audit.turns for context in turn.expression)

    result = who_decides(audit.turns)
    assert result["verdict"] == HOLDS, result
    assert result["unlicensed_calls"] == 0
    assert result["licensed_calls"] == knowledge > 0
    # Every route was exercised: consulting, a tool, wording a question and a reply.
    assert {"consult", "tool", "question", "reply"} <= set(purposes)

    # The Mind's own per-turn records say the same, in the shape selfcheck reads.
    own = who_decides(mind._unwritten["instruments"])
    assert own["verdict"] == HOLDS and own["unlicensed_calls"] == 0
    assert own["licensed_calls"] == result["licensed_calls"]


def test_a_consultation_made_while_wording_the_reply_would_be_caught(tiny):
    """The check above is not vacuous: knowledge fetched outside a chosen action is
    flagged by the Mind's own records."""
    mind = make_mind(tiny, instruments=Instruments(voice=Voice("Paris.")))
    script(mind, ["report"])
    original = mind._reply

    def leaky(learned, found=(), draft=None):
        mind.instruments.consult(mind._heard)    # knowledge, not chosen
        return original(learned, found, draft=draft)

    mind._reply = leaky
    mind.turn("what is the capital of france?")
    result = who_decides(mind._unwritten["instruments"])
    assert result["unlicensed_calls"] == 1 and result["verdict"] != HOLDS


# ------------------------------------------------------------ the voice's prompt
def test_the_voice_is_given_the_selfs_draft_and_no_dialogue_to_continue(tiny):
    voice = Voice("ANSWER-from-consulting")
    mind = make_mind(tiny, instruments=Instruments(voice=voice))
    mind._own_voice = lambda: "DRAFT-own-words-7f3"
    heard = "zebra quartz seventeen?"

    script(mind, ["consult", "report"])
    first = mind.turn(heard)
    reply_prompt = voice.prompts[-1]
    assert first["draft"] == "DRAFT-own-words-7f3"
    assert "DRAFT-own-words-7f3" in reply_prompt
    # What consulting brought reaches the brain (perceived); the voice renders only the brain's
    # own content: its draft, its thought, its measured state.
    assert "ANSWER-from-consulting" not in reply_prompt
    assert heard not in reply_prompt                         # nothing to answer on its own
    assert not re.search(r"(?im)^\s*you\s*:", reply_prompt)
    assert not re.search(r"(?i)\bit\s*:\s*$", reply_prompt.rstrip())
    assert "Add no facts" in reply_prompt
    assert f"{mind.confidence():.2f}" in reply_prompt or "confidence" in reply_prompt

    # The next turn did not consult, so the earlier answer is not handed to the voice.
    script(mind, ["report"])
    mind.turn("and then?")
    assert "ANSWER-from-consulting" not in voice.prompts[-1]
    assert "DRAFT-own-words-7f3" in voice.prompts[-1]


def test_the_voice_words_a_question_only_about_what_was_not_understood(tiny):
    voice = Voice("What do you mean by that?")
    mind = make_mind(tiny, instruments=Instruments(voice=voice))
    mind._own_voice = lambda: "DRAFT-q"
    script(mind, ["ask"])
    result = mind.turn("the flurble is out")
    assert result["reply"] == "What do you mean by that?"
    prompt = voice.prompts[-1]
    # The voice renders its own draft as a question; it is never given what was said to answer.
    assert "the flurble is out" not in prompt and "DRAFT-q" in prompt
    assert not re.search(r"(?im)^\s*you\s*:", prompt)
    assert mind.instruments.log[-1]["purpose"] == "question"
    assert mind.instruments.log[-1]["action"] == "ask"


def test_the_voice_never_speaks_when_the_brain_has_no_words_of_its_own(tiny):
    """The brain decides whether to speak: with no draft of its own the borrowed voice is not asked,
    and it says nothing (no reply, no question)."""
    voice = Voice("I'm not sure, can you say more?")
    mind = make_mind(tiny, instruments=Instruments(voice=voice))
    mind._own_voice = lambda: ""
    script(mind, ["report"])
    assert mind.turn("hello there")["reply"] == ""
    script(mind, ["ask"])
    assert mind.turn("the flurble is out")["reply"] == ""
    assert voice.prompts == []
    assert not any(row["purpose"] in ("reply", "question") for row in mind.instruments.log)


def test_what_the_voice_rendered_goes_back_into_the_brain(tiny, tmp_path):
    """A rendering is perceived as its own words and written into the journal its nights learn from,
    after what it answered, so its own inherited speech learns from it."""
    journal = tmp_path / "journal.txt"
    mind = make_mind(tiny, instruments=Instruments(voice=Voice("The cup is on the table.")),
                     journal=journal)
    mind._own_voice = lambda: "cup table"
    perceived = []
    original = mind.session.perceive

    def perceive(text="", *args, **kwargs):
        perceived.append(text)
        return original(text, *args, **kwargs)

    mind.session.perceive = perceive
    script(mind, ["report"])
    result = mind.turn("where is the cup?")
    assert result["reply"] == "The cup is on the table." and result["draft"] == "cup table"
    assert perceived[-1] == "The cup is on the table."                 # it hears itself
    assert journal.read_text() == "where is the cup?\nThe cup is on the table.\n\n"


def test_the_borrowed_voice_is_off_unless_the_life_is_given_one():
    """Every way a life starts leaves the borrowed voice off by default (its settings decide)."""
    import inspect

    import chat
    import live
    import live_in_world
    import night
    import talk
    from brain.agency.build import build_mind

    assert inspect.signature(build_mind).parameters["voice"].default == ""
    for module in (live_in_world, talk, chat, live, night):
        source = inspect.getsource(module)
        assert '"--voice", default=""' in source, module.__name__


# -------------------------------------------------------- fp32 policy master
def test_a_bf16_brain_with_an_fp32_policy_perceives_decides_and_learns(tiny, tmp_path):
    cfg = dataclasses.replace(tiny, param_dtype="bf16")
    mind = make_mind(cfg, dtype=torch.bfloat16, instruments=Instruments(voice=Voice()),
                     policy_learning_rate=1e-4)
    ganglia = mind.brain.basal_ganglia
    assert all(p.dtype == torch.float32 for p in ganglia.parameters())
    assert next(mind.brain.hippocampus.parameters()).dtype == torch.bfloat16

    outputs = mind.session.perceive("hello")                  # Brain.encode, bf16 memory
    assert outputs["memory"].dtype == torch.bfloat16
    assert outputs["action_logits"].dtype == torch.float32
    assert ganglia.policy(outputs["memory"])["probabilities"].dtype == torch.float32
    result = mind.turn("hello there")
    assert isinstance(result["reply"], str) and result["deliberation"]

    before = {k: v.detach().clone() for k, v in ganglia.named_parameters()}
    for index in range(8):
        choice = mind.decide()
        mind._log(choice, 0.5, 0.5, "", 1.0 if index % 2 else -1.0)
    terms = mind.improve(minimum=8)
    assert terms is not None and all(torch.isfinite(torch.tensor(v)) for v in terms.values())
    # Adam's first step moves every weight with a gradient by about the learning rate.
    # On bf16 weights most of those steps would round away; here they must not.
    weight = "action_head.0.weight"
    moved = (ganglia.state_dict()[weight] != before[weight]).float().mean()
    assert float(moved) > 0.9, float(moved)
    assert all(p.dtype == torch.float32 for p in ganglia.parameters())

    path = mind.save(tmp_path / "brain.pt.mind.pt")
    later = make_mind(cfg, seed=3, dtype=torch.bfloat16, instruments=Instruments(voice=Voice()))
    assert later.load(path)["restored"] == "whole policy"
    for name, value in later.brain.basal_ganglia.state_dict().items():
        assert value.dtype == torch.float32 and torch.equal(value, ganglia.state_dict()[name])


# ----------------------------------------------------- tools never crash a turn
@pytest.mark.parametrize("proposal", [
    '{"tool": "calculate", "args": "2+2"}',                         # args as a string
    '{"write_tool": "make me a shouting tool"}',                    # write_tool as a string
    '{"tool": 7, "args": {}}',                                      # name as an int
    '{"write_tool": {"name": 5, "description": "d", "source": "def f():\\n    pass"}}',
    '{"write_tool": {"name": "f", "description": "d", "source": "def f(a): pass", '
    '"parameters": ["a"]}}',                                        # parameters as a list
    '{"write_tool": {"name": "g", "description": "d", "source": "def g(a): pass", '
    '"parameters": {"a": 3}}}',                                     # a type that is not text
    '{"tool": "calculate", "args": {"name": "x"}}',                 # an argument called name
    '{"tool": "how_am_i", "args": {"x": 1}}',                       # arguments it does not take
    '{"tool": null}',
    '{"args": {}}',
    "[1, 2, 3]",
])
def test_a_malformed_tool_proposal_is_a_result_not_a_crash(tiny, tmp_path, proposal):
    mind = make_mind(tiny, instruments=Instruments(voice=Voice(proposal)),
                     toolbox=ToolBox(workspace=tmp_path))
    script(mind, ["use_tool", "report"])
    result = mind.turn("make a tool")
    assert result["deliberation"][0]["action"] == "use_tool"
    detail = mind.decisions[-1].detail
    assert detail.startswith("[") and ("failed" in detail or "no usable" in detail
                                       or "neither" in detail), detail


def test_a_tool_it_writes_may_have_a_parameter_called_name(tiny, tmp_path):
    proposal = json.dumps({"write_tool": {
        "name": "greet", "description": "greet someone",
        "source": "def greet(name):\n    return 'hello ' + name\n",
        "parameters": {"name": "str"}}})
    mind = make_mind(tiny, instruments=Instruments(voice=Voice(proposal)),
                     toolbox=ToolBox(workspace=tmp_path))
    script(mind, ["use_tool", "report"])
    mind.turn("make a greeting tool")
    assert "waiting for your approval" in mind.decisions[-1].detail
    assert mind.toolbox.pending["greet"].parameters == {"name": "str"}
    assert "greet" not in mind.toolbox.tools


def test_the_voice_is_told_what_a_tool_it_writes_will_get(tiny, tmp_path):
    voice = Voice(TOOL_CALL)
    mind = make_mind(tiny, instruments=Instruments(voice=voice),
                     toolbox=ToolBox(workspace=tmp_path))
    mind.session.perceive("hello")
    mind._act("use_tool", "add two and two", [], [])
    prompt = voice.prompts[-1]
    for told in ("JSON", "sandbox", "no network", "approve"):
        assert told in prompt, told


# --------------------------------------------------------------- calculator
_TOWER = """
import sys, time
sys.path.insert(0, sys.argv[1])
from brain.agency.mind import _safe_arithmetic
started = time.monotonic()
try:
    _safe_arithmetic("9**9**9**9")
    outcome = "returned"
except Exception as error:
    outcome = type(error).__name__
print(outcome, time.monotonic() - started)
"""


def test_a_power_tower_is_refused_within_a_second():
    # In a child first: big-integer power holds the GIL, so a calculator that tries it
    # cannot be timed out from inside this process — the test would hang, not fail.
    try:
        child = subprocess.run([sys.executable, "-c", _TOWER, str(ROOT)], capture_output=True,
                               text=True, timeout=60, cwd=ROOT)
    except subprocess.TimeoutExpired:
        pytest.fail("9**9**9**9 was still being computed after 60 s")
    outcome, seconds = child.stdout.split()[-2:]
    assert outcome == "ValueError" and float(seconds) < 1.0, child.stdout + child.stderr

    box = ToolBox(timeout=1.0)
    box.add("calculate", "arithmetic", _safe_arithmetic, expression="str")
    result = box.call("calculate", expression="9**9**9**9")
    assert not result.timed_out and not result.ok, result
    assert "ValueError" in result.error and result.seconds < 1.0
    started = time.monotonic()
    for expression in ("9**9**9**9", "10**100*10", "1e308*10", "(-8)**0.5", "2**1000"):
        with pytest.raises(ValueError):
            _safe_arithmetic(expression)
    assert time.monotonic() - started < 1.0


def test_the_calculator_does_arithmetic_and_nothing_else():
    assert _safe_arithmetic("6*7") == 42
    assert _safe_arithmetic(" (1 + 2) * -3 ") == -9
    assert _safe_arithmetic("7 // 2") == 3 and _safe_arithmetic("7 % 3") == 1
    assert _safe_arithmetic("2 ** 10") == 1024 and _safe_arithmetic("+1.5 / 3") == 0.5
    for expression in ("abs(3)", "[1]", "1 if 1 else 2", "True + 1", "a + 1",
                       "__import__('os')", "1 << 4", "", "1" * 300):
        with pytest.raises(ValueError):
            _safe_arithmetic(expression)
    with pytest.raises(ZeroDivisionError):
        _safe_arithmetic("1 / 0")


# --------------------------------------------------------------------- logs
def test_write_logs_writes_what_selfcheck_reads(tiny, tmp_path, monkeypatch, capsys):
    mind = make_mind(tiny, seed=2, instruments=Instruments(voice=Voice(TOOL_CALL)),
                     toolbox=ToolBox(workspace=tmp_path / "workspace"))
    favour(mind, consult=2.0, use_tool=2.0, report=2.0)
    turns, choices = 6, 0
    for _ in range(turns):
        choices += len(mind.turn("what is two and two?")["deliberation"])

    checkpoint = tmp_path / "brain.pt"
    paths = mind.write_logs(checkpoint)
    selfcheck = selfcheck_module()
    for kind, suffix in (("decisions", ".decisions.jsonl"), ("competence", ".competence.jsonl"),
                         ("instruments", ".instruments.jsonl")):
        assert paths[kind] == selfcheck.log_path(checkpoint, None, suffix)
        assert paths[kind].exists()

    decisions = load_records(paths["decisions"])
    assert len(decisions) == choices                        # report choices included
    assert any(row["action"] == "report" for row in decisions)
    for row in decisions:
        assert set(row["probabilities"]) == set(ACTIONS)
        assert abs(sum(row["probabilities"].values()) - 1.0) < 1e-3
        assert row["probabilities"][row["action"]] > 0.0
    assert "when" in instrument_use(decisions)

    competence = load_records(paths["competence"])
    assert len(competence) == turns
    assert all("goal" in row and "competence" in row for row in competence)
    assert "verdict" in wanting_to_improve(competence)

    audit = load_records(paths["instruments"])
    assert len(audit) == turns
    assert who_decides(audit)["verdict"] == HOLDS

    # Appending, once: nothing is written twice, and the next turn adds one of each.
    mind.write_logs(checkpoint)
    assert len(load_records(paths["competence"])) == turns
    mind.turn("again")
    mind.write_logs(checkpoint)
    assert len(load_records(paths["competence"])) == turns + 1
    assert len(load_records(paths["instruments"])) == turns + 1

    torch.save({"steps": 1, "self_model": mind.self_model.state(), "correctness": {}},
               checkpoint)
    monkeypatch.setattr(sys, "argv", ["selfcheck.py", "--checkpoint", str(checkpoint)])
    selfcheck.main()
    out = capsys.readouterr().out
    assert "no decision log" not in out and "no competence snapshots" not in out
    assert "no instrument audit" not in out
    assert "Who decides" in out and "holds" in out


# ------------------------------------------------------------------ wanting
def _weak_at_grounding(mind: Mind) -> None:
    for _ in range(25):
        mind.self_model.observe_outcome("using_tools", correct=0.9, confidence=0.5)
        mind.self_model.observe_outcome("grounded_production", correct=0.1, confidence=0.5)


def test_without_the_drive_the_goal_is_recorded_and_not_pursued(tiny, tmp_path):
    voice = Voice("fine")
    mind = make_mind(tiny, instruments=Instruments(voice=voice), want=False)
    _weak_at_grounding(mind)
    for _ in range(3):
        script(mind, ["attend", "report"])
        result = mind.turn("hello")
    assert mind.session.goal_stream is None
    assert mind.goal is not None and result["goal"]["domain"] == mind.goal.domain
    assert result["wanting"] is False
    assert "trying to get better at" not in voice.prompts[-1]
    for decision in mind.decisions:                         # no goal-progress term
        assert decision.reward == pytest.approx(
            decision.confidence_after - decision.confidence_before)
    paths = mind.write_logs(tmp_path / "control.pt")
    rows = load_records(paths["competence"])
    assert rows and all(row["goal"] == mind.goal.domain and row["wanting"] is False
                        for row in rows)

    wanting = make_mind(tiny, instruments=Instruments(voice=Voice("fine")))
    _weak_at_grounding(wanting)
    script(wanting, ["report"])
    wanting.turn("hello")
    assert wanting.session.goal_stream == f"competence:{wanting.goal.domain}"
    assert "trying to get better at" in wanting.instruments.voice.prompts[-1]


# ---------------------------------------------------------------- own voice
def test_its_own_voice_follows_the_session_settings(tiny):
    mind = make_mind(tiny)
    mind.session.perceive("hello")
    seen = []
    speak = mind.brain.speak

    def recording(*args, **kwargs):
        seen.append(kwargs)
        return speak(*args, **kwargs)

    mind.brain.speak = recording
    mind.session.configure(reply_max_bytes=7, sample_replies=False)
    first = mind._own_voice()
    assert seen[-1]["max_len"] == 7 and seen[-1]["greedy"] is True
    assert mind._own_voice() == first                 # greedy is deterministic
    mind.session.configure(reply_max_bytes=30, sample_replies=True)
    mind._own_voice()
    assert seen[-1]["max_len"] == 30 and seen[-1]["greedy"] is False
