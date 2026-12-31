"""Practice: checkable questions, answered by its own likelihood, learned from at night.

Each test pins one promise of ``brain/agency/practice.py``: every generated item has
exactly one right option and the false-belief stories mean what they say; held-out
structures never reach practice or the night's training; an answer is read off the
brain's own language likelihood; a session is recorded where the rest of the self is
(the correctness record, competence, the decision log, the instrument audit) and leaves
no episodes behind; and a practice night stays inside its minutes and is undone
completely when the forgetting guard says so.
"""

from __future__ import annotations

import dataclasses
import random
import re
import sys
import time
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mind_round2 import Voice, make_mind, script  # noqa: E402

from brain.agency import practice as P  # noqa: E402
from brain.agency.mind import Instruments  # noqa: E402
from brain.brain import Brain  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.eval.selfhood import HOLDS, load_records, who_decides  # noqa: E402
from brain.selfhood import CorrectnessLog  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402

TINY = dict(
    model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
    frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1,
    text_encoder_layers=1, language_production_layers=1, narrative_layers=1,
    video_frames=2, num_object_slots=3, workspace_audio_tokens=4, workspace_text_tokens=4,
    workspace_memory_tokens=2, text_tokens=32, param_dtype="fp32", episodic_capacity=200,
)


@pytest.fixture(scope="module")
def tiny() -> Config:
    return dataclasses.replace(Config(), **TINY)


@pytest.fixture(scope="module")
def sleepy() -> Config:
    """Wide enough (256 bytes) that a story, its question and its answer share a window,
    as they do at full size."""
    return dataclasses.replace(Config(), **{**TINY, "text_tokens": 256}, sequence_length=3,
                               negative_queue_size=64, warmup_steps=2,
                               lifetime_experience_hours=1.0, learning_rate=1e-3)


def rich() -> P.Material:
    """Material for every family and structure."""
    return P.Material(
        transcript=[("you", "hello there how are you today my old friend"),
                    ("being", "I am a small mind that is learning to read"),
                    ("you", "the sky is blue because the light scatters in the air"),
                    ("being", "thank you for telling me about the sky today"),
                    ("you", "Your name is Ada, little one."),
                    ("Marit", "You live in the blue house by the sea.")],
        episodes=[("Q: what is ice?\nA: Ice is frozen water below zero degrees.", "told", "open:Qwen/Qwen3.5-9B"),
                  ("Q: what is a cat?\nA: A cat is a small animal that hunts mice at night.", "told", "phone/llama"),
                  ("the old man walked slowly down the road to town", "reading", ""),
                  ("a red bar moves across the screen slowly", "films/day1.mp4", "")],
        journal=[("What is a zebra?", "A zebra is a striped wild horse."),
                 ("Why is the sky blue?", "Sunlight scatters off the air."),
                 ("What is rain?", "Rain is water falling from clouds.")],
        passages=["The old man walked slowly down the long road to the market town.",
                  "She opened the window and looked out at the rain falling on the garden.",
                  "Every morning the baker lit his oven before the sun came over the hills.",
                  "The children ran along the beach collecting shells and smooth grey stones."],
    )


# ------------------------------------------------------------------ items
def test_every_structure_makes_items_with_exactly_one_right_option():
    rng = random.Random(0)
    material = rich()
    for family, structures in P.STRUCTURES.items():
        if family == "self_prediction":
            continue
        for structure in structures:
            made = 0
            for _ in range(40):
                item = P.generate(family, structure, rng, material)
                if item is None:
                    continue
                made += 1
                assert (item.family, item.structure) == (family, structure)
                lowered = [o.lower() for o in item.options]
                assert len(set(lowered)) == len(lowered) >= 2, item.options
                assert 0 <= item.answer < len(item.options)
                assert sum(o == item.correct for o in item.options) == 1
                assert item.chance == pytest.approx(1.0 / len(item.options))
                assert item.text().endswith("Answer: " + item.correct + "\n")
                again = item.permuted(rng)
                assert again.correct == item.correct and again.options != item.options
            assert made > 0, f"{family}/{structure} made nothing from rich material"


def test_false_belief_answers_follow_who_saw():
    """The false- and true-belief versions differ by whether they saw — and so does the
    right answer. "Where it was" is right on exactly one of the two in every structure."""
    rng = random.Random(1)
    for structure in ("location_change", "unexpected_contents", "second_order", "deception"):
        for _ in range(20):
            fb = P.false_belief(structure, rng, belief="false")
            tb = P.false_belief(structure, rng, belief="true")
            fb_original = fb.correct == fb.meta["original"]
            tb_original = tb.correct == tb.meta["original"]
            assert fb_original != tb_original, structure
            assert any(word in fb.hint for word in ("not", "never")) and "not" not in tb.hint
            assert fb.meta["belief"] == "false" and tb.meta["belief"] == "true"
    location = P.false_belief("location_change", random.Random(3), belief="false")
    assert "the the" not in " ".join(location.context)


def test_material_without_an_utterance_makes_nothing_rather_than_guessing():
    rng = random.Random(0)
    empty = P.Material()
    for family in ("who_said", "source", "told", "reading"):
        for structure in P.STRUCTURES[family]:
            assert P.generate(family, structure, rng, empty) is None
    # "I do not know" is never practised as the only possible answer.
    assert P.generate("source", "unknown", rng, empty) is None
    items = P.practice_items(empty, 30, rng)
    assert items and {i.family for i in items} == {"false_belief"}


def test_what_it_lived_by_reading_a_book_is_read_not_seen():
    """A brain made with text alone lives by reading; its lived episodes carry the book's
    path. Saying it *saw* them would be a source error about its own senses."""
    material = P.Material(episodes=[("a passage of the book it lived", "corpora/text/book_a.txt", ""),
                                    ("a red bar moves across", "corpora/video/day1.mp4", ""),
                                    ("words from a film", "media", "")])
    kinds = {text: kind for text, kind, _ in material.statements()}
    assert kinds == {"a passage of the book it lived": "read", "a red bar moves across": "seen",
                     "words from a film": "seen"}


def test_ambiguous_quotes_are_never_asked():
    material = P.Material(transcript=[("you", "good morning to you"), ("being", "good morning to you")])
    assert material.utterances() == []


# --------------------------------------------------------------- held out
def test_held_out_structures_never_reach_practice():
    config = P.PracticeConfig()
    items = P.practice_items(rich(), 600, random.Random(2), config)
    assert len(items) == 600
    seen = {(i.family, i.structure) for i in items}
    for family, held in config.held_out.items():
        for structure in held:
            assert (family, structure) not in seen
    assert ("false_belief", "location_change") in seen and ("told", "question_to_answer") in seen

    narrower = P.PracticeConfig(held_out={**config.held_out, "false_belief": ("location_change",)})
    assert all(i.structure != "location_change"
               for i in P.practice_items(rich(), 200, random.Random(3), narrower))
    with pytest.raises(ValueError):
        P.PracticeConfig(held_out={"false_belief": ("no_such_story",)})


def test_the_held_out_battery_asks_only_held_out_structures():
    config = P.PracticeConfig()
    items = P.held_out_items(rich(), 6, random.Random(4), config)
    assert items
    assert all(config.is_held_out(i.family, i.structure) for i in items)
    beliefs = [i.meta["belief"] for i in items if i.family == "false_belief"]
    assert beliefs.count("false") == beliefs.count("true") == 2 * 6
    practised = P.held_out_items(rich(), 6, random.Random(4), config, held=False)
    assert practised and not any(config.is_held_out(i.family, i.structure) for i in practised)


def test_practising_a_held_out_item_is_refused(tiny):
    mind = make_mind(tiny)
    item = P.false_belief("second_order", random.Random(0))
    with pytest.raises(ValueError, match="held out"):
        P.practise(mind, [item])


# -------------------------------------------------------------- answering
def test_answering_reads_its_own_language_likelihood(tiny):
    mind = make_mind(tiny)
    session = mind.session
    session.perceive("which one?")
    item = P.Item("reading", "cloze", [], "Which?", ["abc", "zzzz", "qrs"], 1)
    head = mind.brain.language_production.head
    with torch.no_grad():
        head.bias[ord("z") + 1] += 12.0          # its language now strongly prefers "z"
    result = P.answer(session, item)
    assert result["choice"] == 1 and result["correct"] == 1.0
    assert sum(result["probabilities"]) == pytest.approx(1.0, abs=1e-4)
    assert 0.0 < result["confidence"] < 1.0
    assert result["memory"].shape == (tiny.memory_dim,) and result["evidence"].shape == (4,)
    with torch.no_grad():
        head.bias[ord("z") + 1] -= 24.0          # ...and now avoids it
    assert P.answer(session, item)["choice"] != 1
    scores = P.option_scores(session, "x", ["abc", "zz"], blind=True)
    assert scores.shape == (2,) and torch.isfinite(scores).all()
    predicted = P.predict_self(session, item)
    assert set(predicted) == {"will_be_right", "will_ask"}
    assert all(0.0 < v < 1.0 for v in predicted.values())


# --------------------------------------------------------------- practising
def test_a_session_is_recorded_where_the_self_is(tiny):
    mind = make_mind(tiny)
    session = mind.session
    session.perceive("good morning")
    episodes, turns = len(session.episodic), len(session.state.transcript)
    items = P.practice_items(rich(), 10, random.Random(5))
    log = CorrectnessLog()
    outcomes = P.practise(mind, items, correctness=log)

    assert len(outcomes) == len(log) == 10
    assert list(log.correct) == [o.correct for o in outcomes]
    assert list(log.confidence) == pytest.approx([o.confidence for o in outcomes])
    families = {f"practice:{o.family}" for o in outcomes}
    assert families <= set(mind.self_model.competence)
    assert mind.self_model.competence["practice:self_prediction"].attempts == 10
    assert sum(mind.self_model.competence[f].attempts for f in families) == 10
    # one audit row per item, each choice in the decision log, nothing left unaccounted
    assert len(mind._unwritten["instruments"]) == 10
    assert len(mind._unwritten["decisions"]) == sum(len(o.actions) for o in outcomes) + sum(
        1 for row in mind._unwritten["instruments"] if "report" in row["actions"])
    assert len(mind.decisions) == sum(len(o.actions) for o in outcomes)
    # practice is not an episode of its life, nor part of its conversation
    assert len(session.episodic) == episodes and len(session.state.transcript) == turns
    assert any(e.kind == "practice" for e in mind.self_model.autobiography)
    assert "write" not in session.episodic.__dict__ and "_feasible" not in mind.__dict__


def test_rewards_include_whether_the_answer_was_right(tiny):
    mind = make_mind(tiny, want=False)
    script(mind, ["attend", "attend", "report"] * 4)
    items = [P.false_belief("location_change", random.Random(i), belief="true") for i in range(4)]
    outcomes = P.practise(mind, items)
    for outcome, index in zip(outcomes, range(0, 8, 2)):
        for decision in mind.decisions[index:index + 2]:
            shift = decision.confidence_after - decision.confidence_before
            assert decision.reward == pytest.approx(shift + outcome.correct - outcome.chance, abs=1e-6)


def test_consulting_while_practising_is_licensed_and_judged(tiny, tmp_path):
    voice = Voice("in the basket")
    mind = make_mind(tiny, instruments=Instruments(consultants={"teacher": voice}))
    script(mind, ["consult", "report", "report", "report"])
    items = [P.false_belief("location_change", random.Random(i)) for i in range(3)]
    outcomes = P.practise(mind, items)
    assert outcomes[0].asked and outcomes[0].instrument == "teacher" and outcomes[0].actions == ["consult"]
    assert mind.instruments.log[0]["action"] == "consult"
    assert mind.advisors.standing("teacher", "practice:false_belief").asked == 1
    paths = mind.write_logs(str(tmp_path / "brain.pt"))
    assert who_decides(load_records(paths["instruments"]))["verdict"] == HOLDS


def test_a_command_writes_the_log_selfcheck_reads(tiny, tmp_path):
    mind = make_mind(tiny)
    lines = P.practice_command(mind, 6, logs=tmp_path / "brain.pt", seed=0)
    assert lines[0].startswith("Practice — 6 items")
    rows = load_records(tmp_path / "brain.pt.practice.jsonl")
    assert len(rows) == 6 and all(r["where"] == "live" and not r["held_out"] for r in rows)
    printed = "\n".join(P.practice_lines(tmp_path / "brain.pt.practice.jsonl"))
    assert "practised (trained, not evidence; the last" in printed and "false_belief" in printed

    log = CorrectnessLog()
    assert P.ingest_live(tmp_path / "brain.pt.practice.jsonl", log) == 6 and len(log) == 6
    assert P.ingest_live(tmp_path / "brain.pt.practice.jsonl", log) == 0     # never twice


# -------------------------------------------------------------------- night
def test_packing_keeps_every_item_inside_one_window(tiny):
    cfg = dataclasses.replace(tiny, text_tokens=64)
    texts = ["a" * 10 + "\n", "b" * 50 + "\n", "c" * 30 + "\n", "story\n" * 30 + "Q?\nAnswer: yes\n"]
    packed = P.pack(texts, cfg).encode()
    assert len(packed) % 64 == 0
    windows = [packed[i:i + 64] for i in range(0, len(packed), 64)]
    for marker in (b"a" * 10, b"b" * 50, b"c" * 30, b"Answer: yes"):
        assert sum(marker in w for w in windows) == 1


def test_practice_material_is_read_whole_under_a_subword_vocabulary(tiny, tmp_path, text_dir):
    """docs/local-test-report.md, issue 30: the material file is new, so sleep reads it only to its
    last blank line (a journal may be in the middle of a passage); under a subword vocabulary (an
    inherited language's) the items came one line after another with none, so practice and improve
    trained on nothing and said "nothing new in the journal since the last sleep"."""
    from brain.agency.sleep import passage_end, sleep
    from brain.core.tokenizer import BPETokenizer
    from brain.data.tokenizer import _CACHE
    from brain.selfhood import SelfModel

    path = tmp_path / "tokenizer.json"
    BPETokenizer.train(sorted(text_dir.glob("*.txt")), vocab_size=300, save_to=path)
    _CACHE.clear()
    subword = dataclasses.replace(tiny, tokenizer=f"bpe:{path}")
    texts = ["Sally put the ball in the basket.\nWhere is the ball?\nAnswer: in the basket\n",
             "Here is a box of sweets. It really holds pencils.\nWhat is in the box?\nAnswer: pencils"]
    for cfg in (tiny, subword):
        packed = P.pack(texts, cfg).encode()
        assert packed.endswith(b"\n\n") and passage_end(packed, 0, settled=False) == len(packed), cfg.tokenizer
    material = tmp_path / "practice.txt"
    material.write_text(P.pack(texts * 8, subword), encoding="utf-8")
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(subword), subword, torch.device("cpu"), total_steps=200,
                              curriculum=Curriculum(subword))
    learned = sleep(trainer, material, text_dir, None, SelfModel(), max_steps=1, since=0, eval_windows=2)
    assert learned["slept"] and learned["steps"] == 1, learned.get("reason")


@pytest.fixture
def night(sleepy, tmp_path):
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(sleepy), sleepy, torch.device("cpu"), total_steps=200,
                              curriculum=Curriculum(sleepy))
    corpus = tmp_path / "text"
    (corpus / "learned").mkdir(parents=True)
    (corpus / "book_a.txt").write_text("the quick brown fox jumps over the lazy dog. " * 400)
    (corpus / "book_b.txt").write_text("all happy families are alike. " * 400)
    journal = corpus / "learned" / "journal.txt"
    journal.write_text("".join(f"{q}\n{a}\n\n" for q, a in rich().journal))
    return trainer, journal, corpus


def test_a_practice_night_stays_inside_its_minutes_and_is_recorded(night, tmp_path, monkeypatch):
    trainer, journal, corpus = night
    from brain.agency import sleep as sleeping

    trained = {}
    original = sleeping.sleep

    def watching(trainer_, material, ordinary, *args, **kwargs):
        trained["text"] = Path(material).read_text()
        trained["corpus"] = sorted(p.name for p in Path(ordinary).rglob("*.txt"))
        return original(trainer_, material, ordinary, *args, **kwargs)

    monkeypatch.setattr(sleeping, "sleep", watching)
    minutes = 0.2
    started = time.monotonic()
    report = P.practice_night(trainer, journal, corpus, minutes=minutes, logs=tmp_path / "brain.pt",
                              config=P.PracticeConfig(items=30), eval_windows=8, seed=0)
    elapsed = time.monotonic() - started
    assert elapsed < minutes * 60 + 3.0, elapsed
    assert report["items"] > 0 and report["slept"]
    assert len(trainer.correctness) == report["items"]
    assert any(k.startswith("practice:") for k in trainer.self_model.competence)
    assert (tmp_path / "brain.pt.practice.jsonl").exists()
    assert (tmp_path / "brain.pt.decisions.jsonl").exists()
    # what it trained on: practised structures only, never the held-out question or stories
    assert P.SELF_QUESTIONS["will_be_right"] in trained["text"]
    assert P.SELF_QUESTIONS["will_ask"] not in trained["text"]
    assert "Will I" not in trained["text"] and "will I" not in trained["text"]   # data, never its own person
    assert "through the window" not in trained["text"] and "was in the" not in trained["text"]
    # the journal it practises "told" facts from is not also its measure of forgetting
    assert not any("journal" in name for name in trained["corpus"])
    assert "practice" in P.describe_night(report)


def test_a_practice_night_that_forgets_is_undone(night):
    trainer, journal, corpus = night
    weights = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    target = {k: v.clone() for k, v in trainer.target.state_dict().items()}
    steps = trainer.steps
    report = P.practice_night(trainer, journal, corpus, minutes=0.1, max_forgetting=float("-inf"),
                              config=P.PracticeConfig(items=12), eval_windows=8, seed=0)
    assert report["slept"] and not report["kept"]
    assert "undone" in P.describe_night(report)
    for name, tensor in trainer.model.state_dict().items():
        assert torch.equal(tensor, weights[name]), f"{name} was not restored"
    for name, tensor in trainer.target.state_dict().items():
        assert torch.equal(tensor, target[name]), f"target {name} was not restored"
    assert trainer.steps == steps
    assert len(trainer.correctness) == report["items"]      # what happened is still true


def test_a_practice_night_with_no_time_left_to_learn_says_so_and_keeps_to_its_time(night, monkeypatch):
    """Its time went on the session: learning (and sleep's measuring before and after,
    which takes as long as the brain is big) would only run past it. It is not begun, the
    session is undone with the rest, and the phase says what its time cut short."""
    trainer, journal, corpus = night
    from brain.agency import sleep as sleeping
    from brain.agency import thinking

    began = []
    real = sleeping.sleep
    monkeypatch.setattr(sleeping, "sleep", lambda *args, **kwargs: began.append(kwargs) or real(*args, **kwargs))
    # A teacher's reasoning that took the rest of its time (it has none here: slowed instead).
    monkeypatch.setattr(thinking, "reasoning_texts", lambda *args, **kwargs: time.sleep(1.5) or [])
    weights = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    phase = P.practice_phase(trainer, journal, corpus, config=P.PracticeConfig(items=30), eval_windows=8,
                             seed=0)
    started = time.monotonic()
    result = phase(2.0 / 60.0)
    assert time.monotonic() - started < 2.0 + 1.5
    report = result["report"]
    assert report["items"] > 0 and not began and not result["kept"]
    assert "no time was left to learn from it" in result["summary"]
    assert result["cut_short"] == f"it practised {report['items']} items and had no time left to learn from them"
    assert all(torch.equal(v, weights[k]) for k, v in trainer.model.state_dict().items())


def test_the_phase_reports_for_the_night(night):
    trainer, journal, corpus = night
    phase = P.practice_phase(trainer, journal, corpus, config=P.PracticeConfig(items=6),
                             eval_windows=8, seed=0, max_steps=4)
    # Minutes enough for six answers on a loaded machine: a conversational moment also
    # perceives itself as the world model's target (brain/interface/continuity.py).
    result = phase(0.2)
    assert set(result) >= {"summary", "kept", "report"}
    assert result["summary"].startswith("practised 6 items")
    assert all(isinstance(v, (int, float, str, bool)) for v in result["report"].values())


def test_metacognition_is_trained_against_correctness_and_guarded(night):
    trainer, _, _ = night
    rng = random.Random(0)
    outcomes = []
    for i in range(40):
        correct = float(i % 2)
        memory = torch.randn(trainer.cfg.memory_dim)
        evidence = torch.tensor([0.2, 0.3 + 0.6 * correct, 0.5 * correct, 0.1])
        outcomes.append(P.Outcome("false_belief", "location_change", False, correct, 0.5, 1 / 3,
                                  "x", "y", "q", memory=memory, evidence=evidence))
    rng.shuffle(outcomes)
    head = trainer.model.self_system.metacognition
    before = {k: v.clone() for k, v in head.state_dict().items()}
    report = P.train_metacognition(trainer, outcomes, steps=30)
    assert report["meta_steps"] == 30 and report["meta_checked_on"] == 10
    if report["meta_trained"]:
        assert report["meta_loss_after"] <= report["meta_loss_before"]
        assert any(not torch.equal(v, before[k]) for k, v in head.state_dict().items())
    else:
        assert all(torch.equal(v, before[k]) for k, v in head.state_dict().items())
    assert P.train_metacognition(trainer, outcomes[:5])["meta_trained"] is False


def test_what_it_asked_and_was_told_in_the_house_is_practised():
    """A question it asked the people it lives with, and their answer, is something it was
    told: practice can check it ("Where do you live?"), put to it as they would ask it. A
    question about whom it asked is not (their answer is about them)."""
    material = P.Material(
        transcript=[("Marit", "Good morning! I'm Marit. God jul!"),
                    ("being", "Where do I live?"),
                    ("Marit", "You live here with us in Oslo, Norway."),
                    ("being", "And where do you live?"),
                    ("Marit", "Just down the road, by the school."),
                    ("being", "thank you"),
                    ("Tobias", "Do you want to play ball?")],
        journal=[("What is a zebra?", "A zebra is a striped wild horse."),
                 ("What is rain?", "Rain is water falling from clouds.")])
    assert P.asked_and_told(material.transcript) == [("Where do you live?", "You live here with us in Oslo, Norway.")]
    assert ("Where do you live?", "You live here with us in Oslo, Norway.") in material.facts()
    rng = random.Random(0)
    items = [P.told("question_to_answer", rng, material) for _ in range(30)]
    asked = [i for i in items if i is not None and i.question == "Where do you live?"]
    assert asked and asked[0].correct == "You live here with us in Oslo, Norway."
    assert set(asked[0].options) - {asked[0].correct} <= {"A zebra is a striped wild horse.",
                                                           "Rain is water falling from clouds."}
    assert P._to_you("Was I born here?") == "Were you born here?"
    assert P._to_you("What is my name?") == "What is your name?"


def test_what_it_was_told_unasked_is_practised_with_who_said_it():
    """Lines told to it without its asking ("Your name is ...", "You live in ...",
    "Tobias is nine.") are what it was told too. Practice asks who said each, what each
    person told it about itself or someone it knows, and, where the statement's form
    says plainly what it answers, that question. Every answer is the statement as it
    was said, by the person who said it: nothing is made up. Questions, greetings,
    thanks, a name called out, an unknown speaker, and a line two people said are not
    statements to practise."""
    transcript = [("Owner", "Hello little one. Your name is Nova."), ("being", "nova"),
                  ("Marit", "Good morning, Nova! I'm Marit. God jul!"), ("being", "hello"),
                  ("Marit", "You live here with us in Oslo, Norway."), ("being", "oslo"),
                  ("Marit", "Tobias is nine."), ("Tobias", "I can kick the ball really far."),
                  ("being", "Where is the ball?"), ("Tobias", "The ball is in the garden."),
                  ("Ingrid", "Thank you, dear. See you tomorrow."), ("Nora", "Tobias, come and eat."),
                  ("Nora", "Do you want some soup?"), ("someone", "You are very small."),
                  ("Ingrid", "Your hands are cold."), ("Nora", "Your hands are cold.")]
    material = P.Material(transcript=transcript)
    statements = {(who, said, about) for who, said, about, _ in material.told_statements()}
    assert statements == {("Owner", "Your name is Nova.", "yourself"),
                          ("Marit", "You live here with us in Oslo, Norway.", "yourself"),
                          ("Marit", "Tobias is nine.", "Tobias")}
    facts = material.facts()
    for pair in (("What is your name?", "Your name is Nova."),
                 ("Where do you live?", "You live here with us in Oslo, Norway."),
                 ("How old is Tobias?", "Tobias is nine."),
                 ("Where is the ball?", "The ball is in the garden.")):          # asked, as before
        assert pair in facts
    said_by = {said: who for who, said, _ in statements}
    people = {"Owner", "Marit", "Tobias", "Ingrid", "Nora"}
    rng = random.Random(0)
    seen = set()
    for _ in range(60):
        who = P.told("who_told", rng, material)
        quote = who.question.split('"')[1]
        assert who.correct == said_by[quote] and set(who.options) <= people | {"me"}
        what = P.told("what_told", rng, material)
        teller, subject = re.match(r"What did (\w+) tell you about (\w+)\?", what.question).groups()
        assert said_by[what.correct] == teller
        assert set(what.options) <= set(said_by), "every option is a statement as it was said"
        for option in set(what.options) - {what.correct}:            # none is also a right answer
            assert said_by[option] != teller or subject not in option and not (
                subject == "yourself" and option.startswith(("You", "Your")))
        seen |= {(who.correct, quote), (teller, subject)}
    assert {("Owner", "Your name is Nova."), ("Marit", "Tobias is nine."), ("Marit", "yourself"),
            ("Marit", "Tobias"), ("Owner", "yourself")} <= seen
    items = P.practice_items(material, 200, random.Random(1))
    kinds = {(i.family, i.structure) for i in items}
    assert {("told", "who_told"), ("told", "what_told"), ("told", "question_to_answer")} <= kinds
    assert ("told", "answer_to_question") not in kinds                  # still only measured
    assert P.statement_question("You are two weeks old.", "yourself") == "How old are you?"
    assert P.statement_question("Your bed is in the bedroom.", "yourself") == ""


def test_a_quizmaster_rewords_but_is_never_the_self(tiny):
    """Optional, and part of the practice world: its calls are on its own record."""
    voice = Voice("What is the name for a striped wild horse?")
    quizmaster = P.Quizmaster(voice)
    material = rich()
    material.quizmaster = quizmaster
    rng = random.Random(0)
    items = [P.told("question_to_answer", rng, material) for _ in range(20)]
    assert any(i.question == "What is the name for a striped wild horse?" for i in items)
    assert all(i.correct in [P._sentence(a, 48) for _, a in material.facts()] for i in items)
    assert quizmaster.instruments.log and all(e["who"] == "quizmaster" for e in quizmaster.instruments.log)
    mind = make_mind(tiny)
    P.practise(mind, items[:3])
    assert mind.instruments.log == []
    silent = P.Quizmaster(Voice("not a question"))
    assert silent.reword("What is rain?") == "What is rain?"


# ---------------------------------------------------------------- text alone
def _text_only(base: Config) -> Config:
    """A brain made with text alone — the main intended setup (``brain/modalities.py``)."""
    if "modalities" not in {f.name for f in dataclasses.fields(Config)}:
        pytest.skip("this tree cannot make a brain without senses yet (brain/modalities.py)")
    return dataclasses.replace(base, modalities="text")


def test_a_brain_made_with_text_alone_practises_sleeps_on_it_and_is_measured(tiny, sleepy, tmp_path):
    from brain.eval.selfother import run_selfother

    cfg = _text_only(tiny)
    mind = make_mind(cfg)
    assert mind.brain.visual_cortex is None and mind.brain.auditory_cortex is None
    log = CorrectnessLog()
    outcomes = P.practise(mind, P.practice_items(rich(), 8, random.Random(0)), correctness=log)
    assert len(outcomes) == len(log) == 8
    assert all(0.0 < o.confidence < 1.0 for o in outcomes)
    result = run_selfother(mind, rich(), per_structure=2, seed=0, draws=5)
    assert {"false_belief", "told"} <= set(result["held_out"]["families"])

    wide = _text_only(sleepy)
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(wide), wide, torch.device("cpu"), total_steps=200,
                              curriculum=Curriculum(wide))
    corpus = tmp_path / "text"
    (corpus / "learned").mkdir(parents=True)
    (corpus / "book_a.txt").write_text("the quick brown fox jumps over the lazy dog. " * 400)
    (corpus / "book_b.txt").write_text("all happy families are alike. " * 400)
    journal = corpus / "learned" / "journal.txt"
    journal.write_text("".join(f"{q}\n{a}\n\n" for q, a in rich().journal))
    report = P.practice_night(trainer, journal, corpus, minutes=0.2, eval_windows=8, seed=0,
                              max_steps=4, config=P.PracticeConfig(items=8))
    assert report["items"] == 8 and report["slept"] and report["steps"] == 4
    assert len(trainer.correctness) == 8
