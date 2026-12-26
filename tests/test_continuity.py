"""A conversation assembles its moments the way training does, and feels them so.

Pinned here (``brain/interface/continuity.py``, ``brain/eval/drift.py``, ``docs/drift.md``):

* every moment hands ``encode`` what a training window gets: a narrative token (never
  absent), its own state (neutral at a first moment), affect's last gain, drives that
  start where a life starts and are regulated, telemetry and age on training's clock;
* the narrative is folded through each whole chunk of events exactly as the trainer's
  ``NarrativeCortex`` call folds it, over training's horizon (or every chunk, asked);
* it persists in ``MindState`` across a restart, and the restored conversation goes on
  exactly as the one that never stopped;
* a checkpoint without narrative state (or anything else a trainer saves), and a mind
  state saved before any of this, still load and talk;
* surprise is graded against what training grades it against;
* on a briefly trained tiny brain, every channel of the conversational self-state —
  ``disturbance`` included — sits within the clean training distribution.
"""

from __future__ import annotations

import copy
import dataclasses
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brain.brain import Brain  # noqa: E402
from brain.checkpoint import load_compatible  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.data import MediaWindowDataset  # noqa: E402
from brain.data.media import decode_media_windows  # noqa: E402
from brain.eval.drift import (  # noqa: E402
    compare, conversation_readings, drift_lines, training_readings)
from brain.interface import InteractionSession  # noqa: E402
from brain.interface.continuity import (  # noqa: E402
    INITIAL_DRIVES, Continuity, Life, perceived_target, telemetry_at)
from brain.memory import EpisodicStore, MindState, NarrativeCortex  # noqa: E402
from brain.selfhood import InteroceptiveState  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402


@pytest.fixture(scope="module")
def tiny() -> Config:
    return dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=3, episodic_capacity=2000,
        negative_queue_size=64, warmup_steps=5, lifetime_experience_hours=1.0,
    )


def spy(model):
    """Every keyword ``encode`` is called with, in order."""
    calls = []
    original = model.encode

    def recorded(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    model.encode = recorded
    return calls


def session_with(cfg, life=None, state=None, seed=0, model=None, **kwargs):
    if model is None:
        torch.manual_seed(seed)
        model = Brain(cfg).eval()
    return InteractionSession(model, cfg, torch.device("cpu"), state=state,
                              ear_backend="learned", life=life, **kwargs)


def narrative_of(cfg, seed=11):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return NarrativeCortex(cfg).eval()


# ------------------------------------------------------- what a moment gets
def test_every_moment_is_handed_what_a_training_window_is(tiny):
    session = session_with(tiny)
    calls = spy(session.model)
    with torch.no_grad():
        session.perceive("hello")
        first = session.self_observation
        session.perceive("a red cup")
    one, two = calls
    for moment in calls:                 # the token training always carries, never absent
        assert moment["narrative"] is not None and moment["narrative"].shape == (1, tiny.model_dim)
        assert moment["interoception"] is not None
    assert torch.equal(one["narrative"], torch.zeros(1, tiny.model_dim))
    assert torch.equal(one["interoception"], InteroceptiveState().to_tensor(1))
    assert torch.equal(two["interoception"], first["tensor"].detach().cpu())
    assert one["affect_gain"] is None                     # a stream's first window
    assert torch.allclose(two["affect_gain"], first["gain"])
    # Drives where a new life's start, then regulated as each training window is.
    assert one["drives"].tolist() == [list(INITIAL_DRIVES)]


def test_age_telemetry_and_drives_are_on_trainings_clock(tiny):
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(tiny))
    trainer.curriculum.experience_seconds = tiny.target_experience_seconds * 0.37
    life = Life(experience_seconds=trainer.curriculum.experience_seconds)
    continuity = Continuity(tiny, life)
    state = MindState()
    continuity.begin(state, trainer.model)
    age = continuity.age(state)
    assert age["fraction"] == pytest.approx(trainer.curriculum.age_fraction)
    assert age["years"] == pytest.approx(trainer.curriculum.age_years)
    assert torch.allclose(telemetry_at(tiny, age["years"], age["fraction"]), trainer._telemetry(1))
    assert torch.equal(state.drives, trainer._drives_for(1))     # a new life's drives

    session = session_with(tiny, life=life, model=trainer.model.eval())
    calls = spy(session.model)
    with torch.no_grad():
        out = session.perceive("hello")
    assert torch.allclose(calls[0]["telemetry"], trainer._telemetry(1))
    assert float(calls[0]["age_fraction"]) == pytest.approx(trainer.curriculum.age_fraction)
    regulated = (trainer._drives_for(1) + 0.01 * out["drive_delta"]).clamp(0.0, 1.0)
    assert torch.allclose(session.state.drives, regulated)
    assert session.self_observation["state"].age_fraction == pytest.approx(
        trainer.curriculum.age_fraction)


def test_surprise_is_graded_against_the_workspace_training_predicts(tiny):
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(tiny))
    trainer.model.eval()
    trainer.target.eval()
    torch.manual_seed(3)
    inputs = dict(
        video=torch.rand(2, tiny.video_frames, 3, tiny.image_size, tiny.image_size),
        audio=torch.randn(2, tiny.audio_samples) * 0.1,
        text=torch.randint(1, 200, (2, tiny.text_tokens)),
        sensors=torch.zeros(2, tiny.sensor_dim), telemetry=trainer._telemetry(2),
        drives=trainer._drives_for(2), age_fraction=torch.full((2, 1), 0.4),
        language_gate=torch.ones(2, 1))
    with torch.no_grad():
        expected = trainer._target_workspace(**inputs)
        assert torch.allclose(perceived_target(trainer.model, tiny, regions=trainer.target,
                                               **inputs), expected, atol=1e-6)
        # A trainer's copy, as training leaves it (training mode), is read in eval mode
        # and handed back as it was.
        trainer.target.train()
        assert torch.allclose(perceived_target(trainer.model, tiny, regions=trainer.target,
                                               **inputs), expected, atol=1e-6)
        assert trainer.target.training
        trainer.target.eval()
        # Without the EMA copy, the brain's own modules: the same function of them.
        trainer.target.update(trainer.model, momentum=0.0)
        own = perceived_target(trainer.model, tiny, **inputs)
        assert torch.allclose(own, trainer._target_workspace(**inputs), atol=1e-6)


def test_the_self_feels_the_last_chunks_surprise_as_training_does(tiny, monkeypatch):
    """Training gives every window of a step the last step's mean surprise over the
    predictions made inside it (``surprise[:, :-1].mean()``); so does a conversation,
    chunk by chunk, while the moment's own surprise segments and drives curiosity."""
    import brain.selfhood.system as system

    session = session_with(tiny)
    moments, perceived = [], []
    felt = Continuity.felt_surprise
    observe = system.SelfSystem.observe

    def own(self, state, surprise):
        moments.append(float(surprise))
        return felt(self, state, surprise)

    def seen(self, memory, *, surprise, **kwargs):
        perceived.append(float(surprise.float().mean()))
        return observe(self, memory, surprise=surprise, **kwargs)

    monkeypatch.setattr(Continuity, "felt_surprise", own)
    monkeypatch.setattr(system.SelfSystem, "observe", seen)
    with torch.no_grad():
        for word in ("one", "two", "three", "four", "five", "six", "seven"):
            session.perceive(word)
    assert perceived[:3] == [0.0, 0.0, 0.0]               # nothing whole yet: a life's start
    first = sum(moments[1:3]) / 2                         # predictions made inside chunk one
    second = sum(moments[4:6]) / 2
    assert perceived[3:6] == pytest.approx([first] * 3)
    assert perceived[6] == pytest.approx(second)
    assert len(set(moments[1:])) > 1                      # the moment's own varies


# ------------------------------------------------------------- the narrative
def test_the_narrative_is_folded_through_each_chunk_as_training_folds_it(tiny):
    cortex = narrative_of(tiny)
    session = session_with(tiny, life=Life(narrative=cortex))
    calls = spy(session.model)
    events = []
    with torch.no_grad():
        for word in ("one", "two", "three", "four", "five", "six", "seven"):
            out = session.perceive(word)
            events.append(session.model.hippocampus.summarize(out["memory"]))
        first = cortex(torch.stack(events[:3], dim=1))["state"]       # the trainer's call
        second = cortex(torch.stack(events[3:6], dim=1))["state"]     # a stream resumed once
    zero = torch.zeros(1, tiny.model_dim)
    for moment in calls[:3]:                  # the first chunk perceives a fresh stream's
        assert torch.equal(moment["narrative"], zero)
    for moment in calls[3:6]:                 # the next, the state after the first chunk
        assert torch.allclose(moment["narrative"], first, atol=1e-6)
    assert torch.allclose(calls[6]["narrative"], second, atol=1e-6)
    assert session.state.continuity["narrative_events"].shape[1] == 1   # the seventh, pending

    # Asked to fold every chunk since it began, it continues the one stream.
    unbounded = session_with(tiny, life=Life(narrative=cortex), model=session.model)
    unbounded.continuity.horizon = None
    with torch.no_grad():
        later = [unbounded.model.hippocampus.summarize(unbounded.perceive(w)["memory"])
                 for w in ("one", "two", "three", "four", "five", "six")]
        whole = cortex(torch.stack(later, dim=1))["state"]
    assert torch.allclose(unbounded.state.narrative, whole, atol=1e-6)


def test_the_narrative_and_the_rest_persist_across_a_restart(tiny, tmp_path):
    cortex = narrative_of(tiny)
    path = tmp_path / "mind.state"
    torch.manual_seed(0)
    model = Brain(tiny).eval()
    twin = copy.deepcopy(model)
    session = session_with(tiny, life=Life(narrative=cortex), model=model, state_path=path)
    with torch.no_grad():
        for word in ("one", "two", "three", "four"):
            session.perceive(word)
    session.save()
    saved = session.state

    restored_state = MindState.load(path)
    assert torch.equal(restored_state.narrative, saved.narrative.cpu())
    kept, then = restored_state.continuity, saved.continuity
    assert torch.equal(kept["narrative_events"], then["narrative_events"].cpu())
    assert torch.equal(kept["affect_gain"], then["affect_gain"].cpu())
    assert kept["surprises"] == then["surprises"] and kept["felt_surprise"] == then["felt_surprise"]
    assert torch.equal(restored_state.drives, saved.drives.cpu())
    assert kept["monitor"] == then["monitor"] and kept["monitor"]["steps"] == 4

    restored = session_with(tiny, life=Life(narrative=cortex), model=twin, state=restored_state)
    assert restored.model.self_system.monitor.state() == then["monitor"]
    with torch.no_grad():
        for word in ("five", "six", "seven"):
            session.perceive(word)
            restored.perceive(word)
    # The restored conversation goes on as the one that never stopped. (Only the
    # cerebellum's last prediction is not in the mind state — the session never kept
    # it — so the first surprise after a restart is 0 and the state differs ~1e-5.)
    assert torch.allclose(restored.state.narrative, session.state.narrative, atol=1e-5)
    assert torch.allclose(restored.state.memory, session.state.memory, atol=1e-4)
    assert torch.allclose(restored.state.drives, session.state.drives, atol=1e-5)


@pytest.mark.parametrize("rows, horizon", [(4, 0), (3, 1)])
def test_training_records_how_far_it_carried_a_narrative(tiny, video_file, tmp_path, rows,
                                                         horizon):
    """Two chunks a viewing (sequence_length 2): four rows a batch hold whole viewings
    and nothing is ever continued; three rows put a viewing's second chunk first in the
    next batch, which continues it — one chunk folded, never more. The checkpoint says
    so, and a conversation carries its narrative no further."""
    cfg = dataclasses.replace(tiny, sequence_length=2)
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(cfg))
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    media = iter(DataLoader(MediaWindowDataset(video_file, cfg, sequence_length=2),
                            batch_size=rows))
    for _ in range(3):
        trainer.step("media", next(media))
    assert trainer.narrative_horizon == horizon
    trainer.save(tmp_path / "brain.pt")
    payload = torch.load(tmp_path / "brain.pt", map_location="cpu", weights_only=False)
    assert payload["narrative_horizon"] == horizon
    life = Life.from_checkpoint(payload, cfg, torch.device("cpu"))
    assert Continuity(cfg, life).horizon == horizon
    assert Life.from_trainer(trainer).narrative_horizon == horizon

    session = session_with(cfg, life=life)
    with torch.no_grad():
        for word in ("one", "two", "three", "four", "five"):
            session.perceive(word)
    if horizon == 0:                         # it never perceived one carried: zeros, always
        assert session.state.narrative is None
    else:
        assert session.state.narrative is not None


# ------------------------------------------------------------ loading the old
def test_a_checkpoint_without_narrative_state_still_loads_and_talks(tiny):
    torch.manual_seed(0)
    old = Brain(tiny)
    for payload in ({"model": old.state_dict()}, old.state_dict(), {"model": old.state_dict(),
                                                                    "steps": 7}):
        life = Life.from_checkpoint(payload, tiny, torch.device("cpu"))
        assert life.narrative is None and life.monitor is None and life.drives is None
        model = Brain(tiny)
        load_compatible(model, payload.get("model", payload))
        session = session_with(tiny, life=life, model=model.eval())
        calls = spy(session.model)
        reply = session.respond("hello there")
        assert isinstance(reply["reply"], str) and reply["how_it_is"]
        assert torch.equal(calls[0]["narrative"], torch.zeros(1, tiny.model_dim))


def test_a_trainers_checkpoint_gives_the_conversation_its_life(tiny, tmp_path):
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(tiny))
    trainer.curriculum.experience_seconds = 1234.0
    trainer.drives = torch.tensor([[0.2, 0.6, 0.3]])
    trainer.model.self_system.monitor.steps = 99
    with torch.no_grad():
        for parameter in trainer.narrative.parameters():
            parameter.add_(0.01)
    trainer.save(tmp_path / "brain.pt")
    payload = torch.load(tmp_path / "brain.pt", map_location="cpu", weights_only=False)
    model = Brain(tiny)
    load_compatible(model, payload["model"])
    life = Life.from_checkpoint(payload, tiny, torch.device("cpu"), model=model)
    for name, tensor in trainer.narrative.state_dict().items():
        assert torch.equal(life.narrative.state_dict()[name], tensor), name
    assert life.narrative.cell.weight_hh.dtype == torch.float32
    assert life.experience_seconds == 1234.0
    assert torch.equal(life.drives, torch.tensor([[0.2, 0.6, 0.3]]))
    for name, tensor in trainer.target.state_dict().items():     # the world model's target
        assert torch.equal(life.target.state_dict()[name], tensor), name
    assert not life.target.training
    session = session_with(tiny, life=life, model=model.eval())
    assert session.model.self_system.monitor.steps == 99          # the life's scales
    assert torch.equal(session.state.drives, torch.tensor([[0.2, 0.6, 0.3]]))


# ------------------------------------------------- feeling it as in training
def test_on_a_briefly_trained_brain_conversation_feels_within_training(tiny, video_file,
                                                                        text_dir, tmp_path):
    """Trained briefly with introspection at its defaults, saved, loaded as talk.py loads
    it: every channel of the self-state, on the film's moments in conversation (a fresh
    stream each viewing, as training starts one), sits within the clean training
    distribution — ``disturbance`` included. Before the conversation carried the
    narrative, the life's age, drives and monitor, and graded surprise as trained, the
    age, drives and ``time_since_boundary`` channels read 0 where training reads 1."""
    from brain.data import TextCorpusDataset

    cfg = dataclasses.replace(tiny, learning_rate=1e-3)
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=48,
                              curriculum=Curriculum(cfg))
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    media = iter(DataLoader(MediaWindowDataset(video_file, cfg, sequence_length=3), batch_size=4))
    text = iter(DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=2), batch_size=4))
    for step in range(48):
        trainer.step("text" if step % 4 == 3 else "media", next(text if step % 4 == 3 else media))
    trainer.save(tmp_path / "brain.pt")

    replay = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=48,
                             curriculum=Curriculum(cfg))
    replay.load(tmp_path / "brain.pt")
    training = training_readings(replay, (next(media) for _ in range(8)))
    assert any(r.perturbed for r in training) and sum(not r.perturbed for r in training) >= 60

    payload = torch.load(tmp_path / "brain.pt", map_location="cpu", weights_only=False)
    model = Brain(cfg)
    load_compatible(model, payload["model"])
    session = InteractionSession(
        model.eval(), cfg, torch.device("cpu"), state=MindState(), ear_backend="learned",
        episodic=EpisodicStore.load(tmp_path / "brain.pt.episodes"),
        life=Life.from_checkpoint(payload, cfg, torch.device("cpu"), model=model))
    windows = list(decode_media_windows(video_file, cfg))[:3]       # the chunk training lives
    talk = conversation_readings(session, windows, viewings=6, fresh=True)
    table = compare(training, talk, tolerance=0.03)
    # Surprise is held to a looser bound, the one drift that remains by design: training
    # measures it with dropout and the senses' masks on the prediction and its target,
    # so a conversation's (none) runs lower than training's (docs/drift.md).
    outside = [name for name, row in table.items() if not row["within"] and name != "surprise"]
    assert not outside, "\n".join(drift_lines(table, f"outside training: {outside}"))
    surprise = table["surprise"]
    assert abs(surprise["talk_median"] - surprise["train_median"]) < 0.12, \
        "\n".join(drift_lines(table, "surprise has drifted further than dropout explains"))


def test_an_embodied_brains_surprise_is_graded_against_its_scene_as_training_predicts_it():
    """A brain with a body is trained to predict the next workspace with the scene's tokens in
    it (``LifespanTrainer._target_workspace``: ``embodied.target_tokens``); the life graded its
    surprise against a target without them, so its surprise (curiosity, event boundaries,
    arousal) was measured against a moment the world model never learned to predict."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from brain.embodiment.fake_world import FakeWorld
    from brain.embodiment.life import Being
    from brain.embodiment.senses import Perceiver, stack
    from brain.data.tokenizer import tokenizer_for
    from test_embodiment import tiny as embodied

    cfg = embodied("text,hearing,vision,scene", dropout=0.0)
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(cfg))
    trainer.model.eval()
    trainer.target.eval()
    being = Being("kit", FakeWorld(seed=1, render=True), perceiver=Perceiver(cfg.scene_objects))
    being.join()
    moments = [being.perceive(cfg)]
    world = stack(moments, tokenizer_for(cfg), cfg)
    torch.manual_seed(3)
    inputs = dict(
        video=being.video(cfg).unsqueeze(0), audio=torch.randn(1, cfg.audio_samples) * 0.1,
        text=torch.randint(1, 200, (1, cfg.text_tokens)), sensors=torch.zeros(1, cfg.sensor_dim),
        telemetry=trainer._telemetry(1), drives=trainer._drives_for(1),
        age_fraction=torch.full((1, 1), 0.4), language_gate=torch.ones(1, 1))
    with torch.no_grad():
        expected = trainer._target_workspace(**inputs, world=world)
        blind = trainer._target_workspace(**inputs)
        assert not torch.allclose(expected, blind), "the scene is part of what it predicts"
        assert torch.allclose(perceived_target(trainer.model, cfg, regions=trainer.target, world=world,
                                               **inputs), expected, atol=1e-6)
        # A conversation in a body (its session given the world) grades against the same: its
        # own modules standing in for the EMA copy, which equals them here.
        trainer.target.update(trainer.model, momentum=0.0)
        session = InteractionSession(trainer.model, cfg, torch.device("cpu"))
        carried = session.continuity.inputs(session.state, 1, torch.device("cpu"), cfg.torch_dtype)
        graded = session.continuity.target(trainer.model, carried, video=inputs["video"], audio=inputs["audio"],
                                           text=inputs["text"], sensors=inputs["sensors"],
                                           language_gate=inputs["language_gate"], world=world)
        own = trainer._target_workspace(**{**inputs, "telemetry": carried["telemetry"],
                                           "drives": carried["drives"], "age_fraction": carried["age_fraction"]},
                                        world=world)
        assert torch.allclose(graded, own, atol=1e-6)
