"""Thinking: inner speech the self chooses, re-perceived before it acts or answers.

What ``brain/agency/thinking.py`` and the action ``think`` promise:

* the action space grew by one through the existing migration — a policy learned over
  the seven actions is carried forward by name, and ``think`` starts neutral (in the
  checkpoint, the Mind's own file and a connection formed from the choice);
* passive training masks it, as it masks the instruments;
* a thought is written by its own speech within a budget, is read back into the
  workspace (which it moves) before it answers, and what it says continues from it;
* it is its own act: no instrument is called, the audit finds no unlicensed knowledge,
  and it is logged as inner speech;
* in practice the reward includes whether the answer was right, so the policy learns
  to think when thinking raises accuracy;
* distilled reasoning asks the teacher (correcting its own thought) and is off without
  one; the dashboard and the trace show the thought.
"""

from __future__ import annotations

import dataclasses
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mind_round2 import Voice, make_mind, script  # noqa: E402

from brain.agency import practice as P  # noqa: E402
from brain.agency import thinking as T  # noqa: E402
from brain.agency.mind import Instruments  # noqa: E402
from brain.brain import Brain  # noqa: E402
from brain.checkpoint import INSTRUMENT_ACTIONS, load_compatible  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.eval.selfhood import HOLDS, InstrumentAudit, load_records, who_decides  # noqa: E402
from brain.regions.basal_ganglia import ACTIONS, LIVE_ONLY, mask_actions  # noqa: E402

TINY = dict(
    model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
    frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1,
    text_encoder_layers=1, language_production_layers=1, narrative_layers=1,
    video_frames=2, num_object_slots=3, workspace_audio_tokens=4, workspace_text_tokens=4,
    workspace_memory_tokens=2, text_tokens=32, param_dtype="fp32", episodic_capacity=200,
)
THINK = ACTIONS.index("think")


@pytest.fixture(scope="module")
def tiny() -> Config:
    return dataclasses.replace(Config(), **TINY)


def thinker(cfg, budget: int = 12, **kwargs):
    mind = make_mind(cfg, **kwargs)
    mind.think_config = T.ThinkConfig(budget=budget)
    return mind


# ------------------------------------------------------------ the action space
def test_think_is_appended_and_an_older_policy_is_carried_forward(tiny):
    assert ACTIONS[-1] == "think" and ACTIONS[:-1] == INSTRUMENT_ACTIONS
    brain = Brain(tiny)
    state = {k: v.clone() for k, v in brain.state_dict().items()}
    old = [ACTIONS.index(a) for a in INSTRUMENT_ACTIONS]
    head = "basal_ganglia.action_head.2"
    state[f"{head}.weight"] = torch.randn_like(state[f"{head}.weight"])[old]
    state[f"{head}.bias"] = torch.randn(len(old))
    table = "self_system.agency.action_embedding.weight"
    old_table = torch.randn(len(old) + 1, state[table].shape[1])
    state[table] = old_table

    fresh = Brain(tiny)
    loaded, skipped, missing = load_compatible(fresh, state)
    assert not skipped and not missing
    ganglia = fresh.basal_ganglia.action_head[2]
    for index, action in enumerate(INSTRUMENT_ACTIONS):
        assert torch.equal(ganglia.weight[ACTIONS.index(action)], state[f"{head}.weight"][index])
    # neutral: no state preference, the average prior, zero control
    assert float(ganglia.weight[THINK].abs().sum()) == 0.0
    assert float(ganglia.bias[THINK]) == pytest.approx(float(state[f"{head}.bias"].mean()))
    agency = fresh.self_system.agency.action_embedding.weight
    assert float(agency[THINK].abs().sum()) == 0.0
    assert torch.equal(agency[len(ACTIONS)], old_table[len(old)])       # null stays null


def test_a_connection_from_the_choice_reads_zero_from_think(tiny):
    from brain.checkpoint import migrate_action_space

    name = "connectome.pathways.choice->self.down.weight"
    old = torch.randn(8, len(INSTRUMENT_ACTIONS) + 1)             # [rank, logits + value]
    migrated, touched = migrate_action_space({name: old}, {name: torch.empty(8, len(ACTIONS) + 1)})
    grown = migrated[name]
    assert touched == [name] and grown.shape == (8, len(ACTIONS) + 1)
    assert torch.equal(grown[:, : len(INSTRUMENT_ACTIONS)], old[:, : len(INSTRUMENT_ACTIONS)])
    assert float(grown[:, THINK].abs().sum()) == 0.0
    assert torch.equal(grown[:, -1], old[:, -1])                   # the value column


def test_what_it_learned_while_talking_before_think_is_kept(tiny, tmp_path):
    mind = make_mind(tiny)
    mind.session.perceive("hello")
    path = mind.save(tmp_path / "brain.pt.mind.pt")
    payload = torch.load(path, weights_only=False)
    keep = [ACTIONS.index(a) for a in INSTRUMENT_ACTIONS]
    payload["actions"] = list(INSTRUMENT_ACTIONS)
    for key in ("action_head.2.weight", "action_head.2.bias"):
        payload["policy"][key] = payload["policy"][key][keep] + 1.0
    torch.save(payload, path)

    later = make_mind(tiny, seed=3)
    later.session.perceive("hello")
    assert later.load(path)["restored"] == "whole policy"
    head = later.brain.basal_ganglia.action_head[2]
    assert torch.equal(head.bias[keep], payload["policy"]["action_head.2.bias"])
    assert float(head.weight[THINK].abs().sum()) == 0.0


def test_passive_training_masks_think_like_the_instruments():
    logits = torch.zeros(2, len(ACTIONS))
    masked = mask_actions(logits)
    assert set(LIVE_ONLY) == {"consult", "use_tool", "think"}
    for action in LIVE_ONLY:
        assert float(masked[0, ACTIONS.index(action)]) == -1e4
    assert float(masked.softmax(-1)[0, THINK]) == 0.0


def test_training_never_chooses_or_credits_think(tiny, video_file):
    from torch.utils.data import DataLoader
    from brain.curriculum import Curriculum
    from brain.data import MediaWindowDataset
    from brain.training import LifespanTrainer

    cfg = dataclasses.replace(tiny, sequence_length=3, warmup_steps=2,
                              lifetime_experience_hours=1.0, negative_queue_size=64)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=20,
                              curriculum=Curriculum(cfg))
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    head = trainer.model.basal_ganglia.action_head[2]
    with torch.no_grad():
        head.bias[THINK] = 50.0
    loader = DataLoader(MediaWindowDataset(video_file, cfg, sequence_length=3), batch_size=2)
    trainer.model.zero_grad(set_to_none=True)
    trainer.step("media", next(iter(loader)))
    assert float(head.weight.grad[THINK].abs().sum()) == 0.0
    assert float(head.bias.grad[THINK].abs().sum()) == 0.0
    assert float(head.weight.grad.abs().sum()) > 0.0


# ------------------------------------------------------------------- the act
def test_a_thought_is_bounded_and_moves_the_workspace_before_it_answers(tiny):
    mind = thinker(tiny, budget=10)
    script(mind, ["think", "report"])
    seen = []
    original = mind.session.perceive

    def perceive(text=""):
        seen.append(text)
        return original(text)

    mind.session.perceive = perceive
    grounded = mind.self_model.competence.get("grounded_production")
    attempts = grounded.attempts if grounded else 0
    result = mind.turn("where did the ball go?")

    thought = mind.thought
    assert thought is not None and thought.where == "conversation"
    assert 0 < thought.tokens <= 10 and thought.text
    assert thought.change > 0.0                                   # perceiving it moved it
    assert seen[-1] == thought.text                               # the last thing perceived
    step = result["deliberation"][0]
    assert step["action"] == "think" and step["thought"] == thought.text[:400]
    # its thought is not scored as something heard
    assert mind.self_model.competence["grounded_production"].attempts == attempts + 1
    assert mind.decisions[0].action == "think" and mind.decisions[0].detail == thought.text[:200]
    assert result["draft"] == result["reply"]                     # spoken after thinking


def test_what_it_says_continues_from_its_own_thought(tiny, monkeypatch):
    mind = thinker(tiny, budget=8)
    mind.session.perceive("hello")
    thought = dataclasses.replace(
        T.think(mind.session, "hello", config=T.ThinkConfig(budget=8)), text="it is late")
    given = []
    real = T.continue_speech

    def spy(speech, state, context, ids, budget, **kwargs):
        given.append(list(ids))
        return real(speech, state, context, ids, budget, **kwargs)

    monkeypatch.setattr(T, "continue_speech", spy)
    said = T.speak_after(mind.session, thought, max_len=8)
    form = T.format_for(mind.session)
    expected = T._ids(mind.session.tokenizer, form.frame("hello") + "it is late" + form.close)
    assert isinstance(said, str) and given[-1] == expected[-len(given[-1]):]
    assert bytes(b - 1 for b in given[-1]).decode().endswith("(thinking) it is late\n")


def test_thinking_is_its_own_act_not_an_instrument(tiny, tmp_path):
    voice = Voice("fine")
    mind = thinker(tiny, instruments=Instruments(voice=voice,
                                                 consultants={"teacher": Voice("told")}))
    script(mind, ["think", "think", "report"])
    with InstrumentAudit(mind) as audit:
        mind.turn("what is two and two?")
    turn = audit.turns[-1]
    assert turn.actions == ["think", "think"] and turn.calls == []
    assert len(turn.expression) == 1                              # only the reply was worded
    assert who_decides(audit.turns)["verdict"] == HOLDS
    assert who_decides(audit.turns)["unlicensed_calls"] == 0
    assert all(entry["purpose"] == "reply" for entry in mind.instruments.log)
    paths = mind.write_logs(tmp_path / "brain.pt")
    rows = load_records(paths["thoughts"])
    assert len(rows) == 2 and all(r["kind"] == "inner speech" for r in rows)
    assert who_decides(load_records(paths["instruments"]))["verdict"] == HOLDS


def test_memory_keeps_a_thought_as_its_own(tiny):
    mind = thinker(tiny)
    written = []
    episodic = mind.session.episodic
    original = episodic.write
    episodic.write = lambda *a, **k: written.append(k) or original(*a, **k)
    with T.inner(mind.session):
        mind.session.episodic.write(torch.zeros(tiny.model_dim), text="a thought", source="live")
    assert written[-1]["source"] == "thought" and written[-1]["metadata"]["inner"] is True
    assert episodic.write is not original                          # the caller's own, restored
    del episodic.write


def test_it_can_think_in_the_world_with_only_a_session(tiny):
    mind = make_mind(tiny)
    thought = T.think(mind.session, "the door is closed and I am hungry",
                      config=T.ThinkConfig(budget=6), where="world")
    assert thought.where == "world" and thought.tokens <= 6


def test_the_format_is_the_donors_when_it_thinks_in_tags():
    class Tokenizer:
        def __init__(self, single):
            self.single = single

        def encode_ids(self, text):
            return [self.single[text]] if text in self.single else [1, 2, 3]

    qwen = T.ThinkingFormat.for_tokenizer(Tokenizer(
        {"<think>": 10, "</think>": 11, "<|im_start|>": 12, "<|im_end|>": 13}))
    assert qwen.name == "qwen-chat"
    assert qwen.frame("why?").endswith("<|im_start|>assistant\n<think>\n")
    assert "<|im_start|>user\nwhy?<|im_end|>" in qwen.frame("why?")
    assert qwen.stop_ids(Tokenizer({"</think>": 11, "<|im_end|>": 13})) == [11, 13]
    assert qwen.scored("q", "because", "Answer: ").endswith("because\n</think>\n\nAnswer: ")
    assert T.ThinkingFormat.for_tokenizer(Tokenizer({"<think>": 1, "</think>": 2})).name == "think-tags"
    assert T.ThinkingFormat.for_tokenizer(object()).name == "plain"


# ----------------------------------------------------------------- practice
def test_practice_scores_the_answer_after_the_thought(tiny):
    mind = make_mind(tiny)
    session = mind.session
    item = P.false_belief("location_change", random.Random(0))
    P.perceive_item(session, item)
    plain = P.answer(session, item)["probabilities"]
    thought = P.answer(session, item, thought="it was moved while she was away")["probabilities"]
    assert plain != thought


def test_practice_credits_think_with_whether_the_answer_was_right(tiny, monkeypatch):
    mind = thinker(tiny, want=False)
    script(mind, ["think", "report"] * 4)
    real = P.answer

    def answer(session, item, thought=""):
        result = real(session, item, thought=thought)
        result["correct"] = float(bool(thought))                  # thinking is what helps
        return result

    monkeypatch.setattr(P, "answer", answer)
    items = [P.false_belief("location_change", random.Random(i)) for i in range(4)]
    outcomes = P.practise(mind, items)
    assert all(o.actions == ["think"] and o.thought and o.correct == 1.0 for o in outcomes)
    for outcome, decision in zip(outcomes, mind.decisions):
        shift = decision.confidence_after - decision.confidence_before
        assert decision.action == "think"
        assert decision.reward == pytest.approx(shift + 1.0 - outcome.chance, abs=1e-6)


def test_the_policy_learns_to_think_when_thinking_raises_accuracy(tiny, monkeypatch):
    mind = thinker(tiny, budget=4, want=False, policy_learning_rate=2e-2)
    real = P.answer

    def answer(session, item, thought=""):
        result = real(session, item, thought=thought)
        result["correct"] = float(bool(thought))
        return result

    monkeypatch.setattr(P, "answer", answer)
    mind.max_deliberation = 1
    item = P.false_belief("location_change", random.Random(0))
    P.perceive_item(mind.session, item)
    before = mind.decide()["probabilities"]["think"]
    for round_ in range(12):
        P.practise(mind, [P.false_belief("location_change", random.Random(round_ * 8 + i))
                          for i in range(8)])
        mind.improve(minimum=4)
    P.perceive_item(mind.session, item)
    after = mind.decide()["probabilities"]["think"]
    assert after > before + 0.05, (before, after)


# ------------------------------------------------------- distilled reasoning
class _Teacher:
    ready = True

    def __init__(self):
        self.prompts = []
        owner = self

        class Tokenizer:
            def encode(self, text):
                owner.prompts.append(text)
                return [1, 2, 3]

        class Core:
            device = torch.device("cpu")

            def generate_text(self, input_ids, max_new_tokens, **kwargs):
                return ["<think>She did not see it move, so she looks where she left it."
                        "</think>The basket."]

        self.tokenizer, self.core = Tokenizer(), Core()


def test_distilled_reasoning_asks_the_teacher_and_corrects_its_own_thought(tiny):
    trainer = type("Trainer", (), {"cfg": tiny, "teacher": _Teacher()})()
    items = [P.false_belief("location_change", random.Random(i)) for i in range(3)]
    outcomes = [P.Outcome(family=i.family, structure=i.structure, held_out=False, correct=0.0,
                          confidence=0.5, chance=i.chance, chosen="", answer=i.correct,
                          question=i.heard(), prompt=i.prompt(),
                          thought="the cat ate it" if n == 0 else "")
                for n, i in enumerate(items)]
    texts = T.reasoning_texts(trainer, outcomes)
    assert len(texts) == 3
    for text, item in zip(texts, items):
        assert "She did not see it move" in text and "</think>" not in text.split("(thinking)")[0]
        assert text.endswith(f"Answer: {item.correct}\n")
    assert "Its own attempt at thinking was: the cat ate it" in trainer.teacher.prompts[0]
    assert "Its own attempt" not in trainer.teacher.prompts[1]
    said = []
    none = type("Trainer", (), {"cfg": tiny, "teacher": None})()
    assert T.reasoning_texts(none, outcomes, log=said.append) == []
    assert "no teacher" in said[0]


def test_extract_reasoning():
    assert T.extract_reasoning("<think>a, so b</think>b") == "a, so b"
    assert T.extract_reasoning("just an answer") == "just an answer"


# ---------------------------------------------------------------- showing it
def test_the_dashboard_shows_the_current_thought(tiny):
    from brain.interface.mindview import MindView

    mind = thinker(tiny)
    script(mind, ["think", "report"])
    mind.turn("hello there")
    view = MindView(session=mind.session, mind=mind)
    try:
        thinking = view.snapshot()["choosing"]["thinking"]
    finally:
        view.close()
    assert thinking["current"]["text"] == mind.thought.text
    assert thinking["thought_count"] == 1 and thinking["budget"] == 12
