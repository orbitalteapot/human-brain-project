"""Sleep: what it was told reaches the weights, and is undone if it cost what it knew.

Each test pins one promise of ``brain/agency/sleep.py`` in a form that fails if the
promise stops being true: the journal's loss falls; a sleep that forgets is reversed
completely; the marker advances so the next sleep takes only new material; the
self-model remembers the numbers; told stays told; replay never trains on the slice
that measures forgetting; and the batches really interleave.
"""

from __future__ import annotations

import dataclasses
import shutil

import pytest
import torch

from brain.agency.sleep import (
    _key, _replay_stream, consolidated_offset, corpus_paths, describe,
    held_out_windows, journal_windows, marker_path, sleep, sleep_live,
)
from brain.brain import Brain
from brain.checkpoint import load_compatible
from brain.config import Config
from brain.curriculum import Curriculum
from brain.data.text import find_text
from brain.memory import EpisodicStore
from brain.selfhood import SelfModel
from brain.training import LifespanTrainer

TOLD = (
    "What is a zebra?\nA zebra is a wild horse of Africa with black and white "
    "stripes; no two zebras have the same pattern.\n\n"
    "Why is the sky blue?\nSunlight scatters off the air, and blue light scatters "
    "the most, so the sky looks blue.\n\n"
)
MORE = "What is ice?\nIce is water that has frozen solid below zero degrees.\n\n" * 3


@pytest.fixture(scope="module")
def tiny() -> Config:
    return dataclasses.replace(
        Config(),
        model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=3,
        negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
        learning_rate=1e-3, episodic_capacity=200,
    )


@pytest.fixture
def trainer(tiny) -> LifespanTrainer:
    torch.manual_seed(0)
    return LifespanTrainer(
        Brain(tiny), tiny, torch.device("cpu"), total_steps=200, curriculum=Curriculum(tiny)
    )


@pytest.fixture
def journal(tmp_path):
    path = tmp_path / "learned" / "journal.txt"
    path.parent.mkdir()
    path.write_text(TOLD, encoding="utf-8")
    return path


QUICK = dict(max_steps=6, eval_windows=8, batch_size=4)


# ----------------------------------------------------------------- learning
def test_sleeping_on_the_journal_lowers_its_loss(trainer, journal, text_dir):
    report = sleep(trainer, journal, text_dir, **QUICK)
    assert report["slept"] and report["kept"], report["reason"]
    assert report["steps"] == QUICK["max_steps"]
    assert report["journal_loss_after"] < report["journal_loss_before"]
    assert report["learned"] == pytest.approx(
        report["journal_loss_before"] - report["journal_loss_after"]
    )
    assert report["forgetting"] <= report["max_forgetting"]
    assert "Kept" in describe(report)


def test_the_batches_interleave_the_journal_with_replay(trainer, journal, text_dir, tiny):
    """A quarter of every batch is journal and the rest is the ordinary corpus. Without
    the replay rows this is fine-tuning on a few kilobytes, which is how forgetting is
    produced on purpose."""
    told = {_key(w) for w in journal_windows(TOLD, "", tiny, 1)}
    counts = []
    original = trainer.step

    def counting(source, batch):
        assert source == "text"
        counts.append(sum(_key(row) in told for row in batch["text"]))
        return original(source, batch)

    trainer.step = counting
    sleep(trainer, journal, text_dir, journal_share=0.25, **QUICK)
    assert counts == [1] * QUICK["max_steps"]


# ------------------------------------------------------------------- guard
def test_the_forgetting_guard_restores_everything(trainer, journal, text_dir):
    """Forced: no outcome can satisfy a threshold of minus infinity."""
    weights = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    target = {k: v.clone() for k, v in trainer.target.state_dict().items()}
    steps, lived = trainer.steps, trainer.curriculum.experience_seconds

    report = sleep(trainer, journal, text_dir, max_forgetting=float("-inf"), **QUICK)

    assert report["slept"] and not report["kept"]
    assert "rose" in report["reason"] and "Undone" in describe(report)
    for name, tensor in trainer.model.state_dict().items():
        assert torch.equal(tensor, weights[name]), f"{name} was not restored"
    for name, tensor in trainer.target.state_dict().items():
        assert torch.equal(tensor, target[name]), f"target {name} was not restored"
    assert trainer.steps == steps
    assert trainer.curriculum.experience_seconds == lived
    assert consolidated_offset(journal) == 0, "an undone sleep consolidated nothing"
    assert not marker_path(journal).exists()


def test_replay_never_trains_on_the_slice_that_measures_forgetting(tiny, text_dir, journal):
    paths = corpus_paths(text_dir, journal)
    held = held_out_windows(paths, tiny, 1, 16, seed=0)
    assert len(held) == 16
    # Spread across files, not the first windows of one: every 32-byte window of the
    # fox sentence holds a q, x or z, and the other book has none of them.
    texts = [bytes(int(t) - 1 for t in w.reshape(-1)).decode() for w in held]
    assert any(set("qxz") & set(t) for t in texts)
    assert any(not set("qxz") & set(t) for t in texts)
    excluded = {_key(w) for w in held}
    stream = _replay_stream(paths, tiny, 1, excluded, seed=1)
    for _ in range(300):
        assert _key(next(stream)) not in excluded


def test_the_journal_is_not_part_of_the_ordinary_corpus(tmp_path, text_dir):
    root = tmp_path / "text"
    shutil.copytree(text_dir, root)
    journal = root / "learned" / "journal.txt"
    journal.parent.mkdir()
    journal.write_text(TOLD)
    assert journal in find_text(root)
    assert journal not in corpus_paths(root, journal)
    assert len(corpus_paths(root, journal)) == 2


# ------------------------------------------------------------------ marker
def test_the_marker_advances_and_the_next_sleep_takes_only_new_material(
    trainer, journal, text_dir
):
    first = sleep(trainer, journal, text_dir, **QUICK)
    assert first["kept"]
    end = len(TOLD.encode("utf-8"))
    assert first["offset_before"] == 0 and first["offset_after"] == end
    assert consolidated_offset(journal) == end
    # Beside the journal, and invisible to the loaders, so training still reads it all.
    assert marker_path(journal).exists()
    assert marker_path(journal) not in find_text(journal.parent)
    assert journal.read_text() == TOLD, "the journal itself is never edited"

    again = sleep(trainer, journal, text_dir, **QUICK)
    assert not again["slept"] and "nothing new" in again["reason"]

    with journal.open("a", encoding="utf-8") as handle:
        handle.write(MORE)
    third = sleep(trainer, journal, text_dir, **QUICK)
    assert third["kept"]
    assert third["offset_before"] == end
    assert third["new_bytes"] == len(MORE.encode("utf-8"))
    assert consolidated_offset(journal) == end + len(MORE.encode("utf-8"))


def test_the_windows_cover_the_end_of_what_it_was_told(tiny):
    """The loader drops a trailing partial window. On the journal that would be the end
    of the newest answer, every time."""
    windows = journal_windows(MORE, TOLD, tiny, 1)
    flat = b"".join(bytes(int(t) - 1 for t in w.reshape(-1)) for w in windows)
    assert MORE.encode("utf-8") in flat
    assert journal_windows("short.\n", "", tiny, 1) == [], "less than a window waits"


# ------------------------------------------------------------------- the self
def test_the_self_model_remembers_the_sleep_and_its_numbers(trainer, journal, text_dir):
    life = SelfModel()
    kept = sleep(trainer, journal, text_dir, self_model=life, **QUICK)
    episode = life.recent(1)[0]
    assert episode.kind == "sleep"
    for value in ("journal_loss_before", "journal_loss_after",
                  "corpus_loss_before", "corpus_loss_after"):
        assert f"{kept[value]:.3f}" in episode.text
    assert episode.text.endswith("kept")

    with journal.open("a", encoding="utf-8") as handle:
        handle.write(MORE)
    sleep(trainer, journal, text_dir, self_model=life, max_forgetting=float("-inf"), **QUICK)
    assert len(life) == 2 and "undone" in life.recent(1)[0].text


def test_told_stays_told_and_replay_writes_no_episodes(trainer, journal, text_dir, tiny):
    store = EpisodicStore(tiny.model_dim, 16)
    told = store.write(torch.randn(tiny.model_dim), text=TOLD, source="told")
    seen = store.write(torch.randn(tiny.model_dim), text="a red bar", source="perceived")
    training_episodes = len(trainer.episodic)
    threshold = trainer._reading_threshold

    report = sleep(trainer, journal, text_dir, store, **QUICK)

    assert report["kept"] and report["told_episodes"] == 1
    assert told.source == "told" and "consolidated" in told.metadata
    assert "consolidated" not in seen.metadata
    assert len(trainer.episodic) == training_episodes, "replay is not new experience"
    assert trainer._reading_threshold == threshold


def test_a_sleep_needs_a_budget_and_an_ordinary_corpus(trainer, journal):
    with pytest.raises(ValueError, match="budget"):
        sleep(trainer, journal, journal.parent)
    with pytest.raises(ValueError, match="no ordinary text"):
        sleep(trainer, journal, journal.parent, max_steps=1)


# --------------------------------------------------------------- in context
def test_a_conversation_can_sleep_and_carry_on(trainer, tiny, tmp_path, text_dir):
    """``/sleep`` in talk.py: the live brain is trained, saved, and handed back awake;
    a checkpoint that has moved on since the conversation loaded it is not overwritten."""
    checkpoint = tmp_path / "brain.pt"
    trainer.save(checkpoint)
    corpora = tmp_path / "corpora"
    shutil.copytree(text_dir, corpora / "text")
    journal = corpora / "text" / "learned" / "journal.txt"
    journal.parent.mkdir()
    journal.write_text(TOLD)

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    brain = Brain(tiny)
    load_compatible(brain, payload["model"])
    brain.eval()
    before = brain.language_production.head.weight.detach().clone()
    life = SelfModel()

    report = sleep_live(brain, tiny, torch.device("cpu"), checkpoint, corpora, journal,
                        self_model=life, loaded_steps=payload["steps"], **QUICK)

    assert report["kept"] and report["saved"], report.get("reason")
    assert not brain.training, "handed back awake"
    assert not torch.equal(before, brain.language_production.head.weight)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["steps"] == report["checkpoint_steps"] == payload["steps"] + QUICK["max_steps"]
    assert life.recent(1)[0].kind == "sleep"

    stale = sleep_live(brain, tiny, torch.device("cpu"), checkpoint, corpora, journal,
                       self_model=life, loaded_steps=payload["steps"], **QUICK)
    assert not stale["slept"] and "moved on" in stale["reason"]


def test_the_command_line_sleeps_and_saves(trainer, tmp_path, text_dir):
    import sleep as command

    checkpoint = tmp_path / "brain.pt"
    trainer.save(checkpoint)
    corpora = tmp_path / "corpora"
    shutil.copytree(text_dir, corpora / "text")
    journal = corpora / "text" / "learned" / "journal.txt"
    journal.parent.mkdir()
    journal.write_text(TOLD)

    code = command.main([
        "--checkpoint", str(checkpoint), "--corpora", str(corpora),
        "--state", str(tmp_path / "mind.state"), "--device", "cpu",
        "--steps", "6", "--eval-windows", "8",
    ])
    assert code == 0
    assert torch.load(checkpoint, map_location="cpu", weights_only=False)["steps"] == 6
    assert consolidated_offset(journal) == len(TOLD.encode("utf-8"))
    life = SelfModel.load(checkpoint.with_suffix(".pt.self.json"))
    assert life.recent(1)[0].kind == "sleep"
