"""End to end: training on every corpus, a conversation that survives a restart,
and the interface that carries both.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
from torch.utils.data import DataLoader

from brain.brain import Brain
from brain.config import Config
from brain.curriculum import Curriculum
from brain.data import MediaWindowDataset, MixedCorpusSampler, SpeechCorpusDataset, TextCorpusDataset
from brain.interface import InteractionSession
from brain.memory import EpisodicStore, MindState
from brain.training import LifespanTrainer


def _owner(app, **options):
    """The life's page as its owner uses it: with the page token (brain/interface/server.py)."""
    from fastapi.testclient import TestClient

    from brain.interface.server import bearer

    return TestClient(app, headers=bearer(app), **options)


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
    )


@pytest.fixture
def trainer(tiny) -> LifespanTrainer:
    return LifespanTrainer(
        Brain(tiny), tiny, torch.device("cpu"), total_steps=50, curriculum=Curriculum(tiny)
    )


# ------------------------------------------------------------------ training
def test_media_step_reports_every_objective(trainer, tiny, video_file):
    loader = DataLoader(
        MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2
    )
    metrics = trainer.step("media", next(iter(loader)))
    for key in ("loss", "pixels", "audio_recon", "world", "slots", "audio_visual",
                "memory_recall", "workspace_std", "workspace_rank", "grad_norm"):
        assert key in metrics
        assert torch.isfinite(torch.tensor(metrics[key])), f"{key} is not finite"


def test_every_corpus_trains(trainer, tiny, video_file, text_dir, speech_dir):
    media = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    text = DataLoader(TextCorpusDataset(text_dir, tiny, sequence_length=2), batch_size=2)
    speech = DataLoader(
        SpeechCorpusDataset(speech_dir, tiny), batch_size=2,
        collate_fn=SpeechCorpusDataset.collate,
    )
    for source, loader in (("media", media), ("text", text), ("speech", speech)):
        metrics = trainer.step(source, next(iter(loader)))
        assert metrics["source"] == source
        assert torch.isfinite(torch.tensor(metrics["loss"]))


def test_there_is_no_training_step_for_speaking(trainer, speech_dir, tiny):
    """The corpora are the three the being can learn from. Asking it to train a voice
    must fail loudly rather than quietly finding some other handler."""
    speech = DataLoader(
        SpeechCorpusDataset(speech_dir, tiny), batch_size=2,
        collate_fn=SpeechCorpusDataset.collate,
    )
    with pytest.raises(ValueError, match="no training step"):
        trainer.step("voice", next(iter(speech)))


def test_weights_actually_move(trainer, tiny, text_dir):
    before = trainer.model.language_production.head.weight.detach().clone()
    loader = DataLoader(TextCorpusDataset(text_dir, tiny, sequence_length=2), batch_size=4)
    iterator = iter(loader)
    for _ in range(5):
        trainer.step("text", next(iterator))
    assert not torch.allclose(before, trainer.model.language_production.head.weight)


def test_the_ema_target_follows_but_lags(trainer, tiny, video_file):
    """If the target were the online network, a constant workspace would score perfectly."""
    online = trainer.model.prefrontal_cortex.norm.weight
    target = trainer.target["prefrontal_cortex"].norm.weight
    assert torch.allclose(online, target), "target starts as a copy"

    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    iterator = iter(loader)
    for _ in range(3):
        trainer.step("media", next(iterator))

    assert not torch.allclose(online, target, atol=1e-9), "the target must move"
    assert not target.requires_grad, "the target must never receive gradient"


def test_memory_is_carried_through_the_sequence(trainer, tiny, video_file):
    """Truncated BPTT is what turns the hippocampus into a memory rather than a
    projection of the present."""
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    metrics = trainer.step("media", next(iter(loader)))
    assert metrics["memory_recall"] > 0.0

    gru = trainer.model.hippocampus.memory_cell
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in gru.parameters()), \
        "gradient must reach the recurrence, or it can learn nothing across time"


def test_age_advances_on_every_kind_of_experience(trainer, tiny, video_file, text_dir):
    """Reading and listening are experience too.

    Only ``media_step`` used to report to the curriculum. Since film is 15-25% of the
    diet from the reading stage onward, that aged the being several times slower than
    the stage table was written for, and the hours it spent reading counted as
    nothing. Every corpus now converts to lived seconds.
    """
    media = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    trainer.step("media", next(iter(media)))
    after_media = trainer.curriculum.experience_seconds
    assert after_media > 0

    text = DataLoader(TextCorpusDataset(text_dir, tiny, sequence_length=2), batch_size=2)
    trainer.step("text", next(iter(text)))
    assert trainer.curriculum.experience_seconds > after_media


def test_experience_is_measured_in_comparable_units(tiny):
    """An hour of film and an hour of reading must age the being by the same hour."""
    from brain.training import BYTES_PER_WORD, WORDS_PER_MINUTE, experience_seconds

    # One hour of prose at the configured reading speed.
    bytes_per_hour = int(WORDS_PER_MINUTE * 60 * BYTES_PER_WORD)
    text = experience_seconds("text", {"text": torch.zeros(1, bytes_per_hour)}, tiny)
    assert text == pytest.approx(3600.0, rel=0.01)

    # One hour of audio, measured from its sample count.
    speech = experience_seconds(
        "speech", {"audio_length": torch.tensor([tiny.sample_rate * 3600])}, tiny
    )
    assert speech == pytest.approx(3600.0, rel=0.01)

    # An explicit duration always wins over anything inferred.
    explicit = experience_seconds(
        "media", {"experience_seconds": torch.tensor([12.0, 8.0])}, tiny
    )
    assert explicit == pytest.approx(20.0)


def test_episodes_are_written_at_surprising_moments(trainer, tiny, video_file):
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    iterator = iter(loader)
    for _ in range(3):
        trainer.step("media", next(iterator))
    assert len(trainer.episodic) > 0


def test_checkpoint_round_trip(trainer, tiny, tmp_path, video_file):
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    trainer.step("media", next(iter(loader)))

    path = tmp_path / "brain.pt"
    trainer.save(path)
    assert path.exists() and path.with_suffix(".pt.config.json").exists()

    revived = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=50)
    revived.load(path)
    assert revived.steps == trainer.steps
    assert revived.curriculum.experience_seconds == trainer.curriculum.experience_seconds
    assert torch.allclose(
        revived.model.prefrontal_cortex.norm.weight,
        trainer.model.prefrontal_cortex.norm.weight,
    )


def test_mixed_sampler_drives_the_trainer(trainer, tiny, video_file, text_dir, speech_dir):
    loaders = {
        "media": DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2),
        "text": DataLoader(TextCorpusDataset(text_dir, tiny, sequence_length=2), batch_size=2),
        "speech": DataLoader(
            SpeechCorpusDataset(speech_dir, tiny), batch_size=2,
            collate_fn=SpeechCorpusDataset.collate,
        ),
    }
    sampler = MixedCorpusSampler(loaders, trainer.curriculum.diet, seed=0)
    seen = set()
    for index, (source, batch) in enumerate(sampler):
        seen.add(source)
        assert torch.isfinite(torch.tensor(trainer.step(source, batch)["loss"]))
        if index >= 5:
            break
    assert seen, "the curriculum's diet must select something"


# ------------------------------------------------------------------- session
@pytest.fixture
def session(tiny, tmp_path) -> InteractionSession:
    return InteractionSession(
        Brain(tiny), tiny, torch.device("cpu"),
        state=MindState(), episodic=EpisodicStore(tiny.model_dim, 64),
        ear_backend="learned",
        state_path=tmp_path / "mind.state",
    )


def test_typing_gets_a_written_reply_and_nothing_audible(session):
    """The being answers in text. There is no path by which it can emit sound."""
    result = session.respond("hello, what do you see?")
    assert "reply" in result
    assert "audio" not in result and "sample_rate" not in result


def test_conversation_survives_a_shutdown(tiny, tmp_path):
    """The failure this fixes: every restart used to be amnesia."""
    path = tmp_path / "mind.state"
    model = Brain(tiny)

    first = InteractionSession(
        model, tiny, torch.device("cpu"), state=MindState(),
        episodic=EpisodicStore(tiny.model_dim, 64),
        ear_backend="learned", state_path=path,
    )
    first.respond("the sky is grey today")
    first.save()

    revived = InteractionSession(
        model, tiny, torch.device("cpu"),
        state=MindState.load(path), episodic=EpisodicStore(tiny.model_dim, 64),
        ear_backend="learned", state_path=path,
    )
    assert len(revived.state.transcript) == 2
    assert revived.state.transcript[0].text == "the sky is grey today"
    assert revived.state.memory is not None


def test_camera_and_microphone_reach_the_brain(session):
    import numpy as np

    for _ in range(session.cfg.video_frames):
        session.see(np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8))
    session.listen(np.random.randn(16000).astype(np.float32) * 0.1, 16000)

    outputs = session.perceive("what is that")
    assert outputs["workspace"].shape == (1, session.cfg.model_dim)
    assert session.transcribe()["backend"] == "learned"


def test_settings_switch_the_backends(session):
    settings = session.configure(sample_replies=False, reply_max_bytes=40)
    assert settings["sample_replies"] is False
    assert settings["reply_max_bytes"] == 40
    # There is no output backend to switch: the only peripheral is the ear.
    assert "voice_backend" not in settings and "speak_replies" not in settings


def test_memory_is_searchable_in_its_own_words(session):
    session.perceive("a red bar moves across")
    session.episodic.write(
        session.last_outputs["memory_latent"][0], text="a red bar moves across", salience=1.0
    )
    recalled = session.recall("what moved?")
    assert recalled and recalled[0]["text"] == "a red bar moves across"


# ----------------------------------------------------------------- interface
def test_app_serves_both_modes(session):
    pytest.importorskip("fastapi")

    from brain.interface import Broadcast, create_app

    client = _owner(create_app(session=session, mode="live"))
    assert client.get("/").status_code == 200
    assert client.get("/api/state").json()["mode"] == "live"
    assert "episodes" in client.get("/api/memory").json()

    dashboard = _owner(create_app(session=None, dashboard=Broadcast(), mode="training"))
    assert dashboard.get("/").status_code == 200


def test_websocket_carries_a_conversation(session):
    pytest.importorskip("fastapi")

    from brain.interface import create_app

    with _owner(create_app(session=session, mode="live")).websocket_connect("/live") as socket:
        socket.send_json({"type": "say", "text": "hello"})
        reply = socket.receive_json()
        assert reply["type"] == "reply" and reply["heard"] == "hello"

        socket.send_json({"type": "status"})
        assert socket.receive_json()["type"] == "status"


def test_dashboard_drops_stale_frames(tiny):
    """A slow browser must never back up the training loop behind it."""
    from brain.interface import Broadcast

    broadcast = Broadcast()
    for step in range(5):
        broadcast.publish({"metrics": {"steps": step}})
    assert broadcast.frame["metrics"]["steps"] == 4
    assert broadcast.version == 5


# ------------------------------------------------- watching a film as a film
def test_windows_arrive_in_order_within_a_chunk(tiny, video_file):
    """Shuffling would destroy the only temporal signal there is."""
    from brain.data.media import decode_media_windows

    starts = [w["start"] for w in decode_media_windows(video_file, tiny)]
    assert starts == sorted(starts)


def test_chunks_are_labelled_with_their_film_and_position(tiny, video_file):
    dataset = MediaWindowDataset(video_file, tiny, sequence_length=2, repeat=False)
    chunks = list(dataset)
    assert [int(c["chunk"]) for c in chunks] == list(range(len(chunks)))
    assert len({c["stream"] for c in chunks}) == 1, "one film is one stream"


def test_a_rewatch_is_a_new_stream(tiny, video_file):
    """Seeing a film again is a fresh viewing, not a continuation of the first."""
    dataset = MediaWindowDataset(video_file, tiny, sequence_length=2, repeat=True)
    iterator = iter(dataset)
    total = len(list(MediaWindowDataset(video_file, tiny, sequence_length=2, repeat=False)))
    streams = [next(iterator)["stream"] for _ in range(total + 1)]
    assert streams[0] == streams[total - 1]
    assert streams[total] != streams[0]


def test_memory_continues_across_chunks_of_one_film(trainer, tiny, video_file):
    """Context is the film, not the sixteen seconds a single chunk covers.

    The fixture is short, so it also exercises the wrap: the chunks of one viewing
    resume each other, and starting the film again does not.
    """
    per_viewing = len(
        list(MediaWindowDataset(video_file, tiny, sequence_length=2, repeat=False))
    )
    assert per_viewing >= 2, "the fixture must have enough chunks to continue across"

    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=2), batch_size=1)
    iterator = iter(loader)

    resumed = [trainer.step("media", next(iterator))["resumed"] for _ in range(per_viewing + 1)]
    assert resumed[0] == 0, "the opening chunk has nothing to continue from"
    assert all(r == 1 for r in resumed[1:per_viewing]), "chunks of one film must continue"
    assert resumed[per_viewing] == 0, "watching it again is a fresh viewing"


def test_a_different_film_does_not_inherit_the_wrong_memory(trainer, tiny, video_file):
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=2), batch_size=1)
    batch = next(iter(loader))
    trainer.step("media", batch)

    impostor = dict(batch)
    impostor["stream"] = ["a-completely-different-film"]
    assert trainer.step("media", impostor)["resumed"] == 0


def test_out_of_order_chunks_start_fresh(trainer, tiny, video_file):
    """Workers interleave; a chunk that is not the expected next one must not resume."""
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=2), batch_size=1)
    batch = next(iter(loader))
    trainer.step("media", batch)

    skipped = dict(batch)
    skipped["chunk"] = torch.tensor([99])
    assert trainer.step("media", skipped)["resumed"] == 0


def test_narrative_is_trained_not_merely_constructed(trainer, tiny, video_file):
    """It was previously built, saved, and loaded — but never advanced or scored."""
    before = trainer.narrative.predict[0].weight.detach().clone()
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=1)
    iterator = iter(loader)

    metrics = trainer.step("media", next(iterator))
    assert metrics["narrative"] > 0.0, "next-event prediction must contribute a loss"
    trainer.step("media", next(iterator))
    assert not torch.allclose(before, trainer.narrative.predict[0].weight)


def test_stream_table_does_not_grow_without_bound(trainer, tiny, video_file):
    """Long runs see thousands of films; the continuity table must stay finite."""
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=2), batch_size=1)
    batch = next(iter(loader))
    trainer.stream_limit = 4
    for index in range(12):
        variant = dict(batch)
        variant["stream"] = [f"film-{index}"]
        trainer.step("media", variant)
    assert len(trainer.streams) <= trainer.stream_limit


def test_what_happened_is_answerable_from_stored_text(trainer, tiny, video_file):
    """Episodes keep the words that accompanied them, so recall can quote the film."""
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=2), batch_size=1)
    iterator = iter(loader)
    for _ in range(3):
        trainer.step("media", next(iterator))

    assert len(trainer.episodic) > 0
    remembered = " ".join(e.text for e in trainer.episodic.recent(20))
    assert any(word in remembered for word in ("red bar", "blue stripe", "edge"))


@pytest.mark.parametrize("introspection_rate", [Config().introspection_rate, 0.0])
def test_no_parameter_is_dead(tiny, video_file, text_dir, speech_dir, introspection_rate):
    """Every parameter in the brain must receive gradient from some corpus.

    This is the test the project most needed and did not have. An audit of the
    previous design found ~45M parameters — the narrative GRU, the whole inquiry
    cortex, an action-conditioned world model with no caller, the affect and drive
    heads, the retrieval query — taking zero gradient from any objective while weight
    decay eroded them for the entire run. Every one of them was reachable, plausible,
    and documented as though it worked.

    Nothing catches that except measuring it. Run one step of every corpus, union the
    parameters that received gradient, and require the complement to be empty.

    At the default introspection rate and with introspection off: the introspective
    head learns from clean moments too, and the ``disturbance`` channel's input column
    — part of a tensor whose other columns would hide it — is checked on its own.
    """
    tiny = dataclasses.replace(tiny, introspection_rate=introspection_rate)
    trainer = LifespanTrainer(
        Brain(tiny), tiny, torch.device("cpu"), total_steps=50, curriculum=Curriculum(tiny)
    )
    trainer.curriculum.experience_seconds = tiny.target_experience_seconds * 0.9
    loaders = {
        "media": DataLoader(
            MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2
        ),
        "text": DataLoader(TextCorpusDataset(text_dir, tiny, sequence_length=2), batch_size=2),
        "speech": DataLoader(
            SpeechCorpusDataset(speech_dir, tiny), batch_size=2,
            collate_fn=SpeechCorpusDataset.collate,
        ),
    }

    # Several rounds, not one. Two pathways are legitimately silent on the very first
    # step and neither is dead: the zero-initialized top-down modulation passes no
    # gradient back to whatever feeds it until its own last layer moves off zero, and
    # episodic retrieval has nothing to retrieve until the first episodes are written.
    # Both come alive within a couple of steps. Asserting on one step would either fail
    # spuriously or force those pathways to be initialized in a way that destabilizes
    # the sensory cortices, which is the trade the zero-init exists to avoid.
    model = trainer.model
    # New connections (brain/regions/connectome.py) are no parameters at all until they
    # form — and one that has formed must learn. One into every target the brain has.
    from brain.connectome_training import form

    assert not list(model.connectome.parameters()), "a candidate is not a parameter"
    formed = form(trainer, ["reading->senses", "workspace->thalamus", "vision->hippocampus",
                            "hearing->cerebellum", "prediction->basal_ganglia",
                            "choice->hypothalamus", "reading->self", "drives->production"])
    assert {name.split("->")[1] for name in formed} == set(model.connectome.targets)
    # Every TRAINABLE parameter (grown senses: all of them; borrowed senses hold their
    # frozen encoders outside the brain — tests/test_borrowed_senses.py measures those).
    frozen = [name for name, p in model.named_parameters() if not p.requires_grad]
    assert not frozen, f"a grown brain has nothing frozen: {frozen[:5]}"
    reached = {name: False for name, p in model.named_parameters() if p.requires_grad}
    from brain.selfhood import InteroceptiveEncoder

    condition = model.self_system.encoder.projections["condition"][0].weight
    column = InteroceptiveEncoder.GROUPS["condition"].index("disturbance")
    felt = False
    for _ in range(3):
        for source, loader in loaders.items():
            model.zero_grad(set_to_none=True)
            trainer.step(source, next(iter(loader)))
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                    reached[name] = True
            if condition.grad is not None and float(condition.grad[:, column].abs().sum()) > 0:
                felt = True
    assert felt, "the disturbance channel's input column took no gradient"
    assert any(name.startswith("anterior_cingulate.introspection.") for name in reached)

    sizes = {name: p.numel() for name, p in model.named_parameters()}
    dead = sorted(
        ((sizes[n], n) for n, seen in reached.items() if not seen), reverse=True
    )
    assert not dead, (
        f"{len(dead)} dead tensors, {sum(k for k, _ in dead):,} parameters:\n"
        + "\n".join(f"  {k:>10,}  {n}" for k, n in dead[:20])
    )


def test_affect_reaches_perception_memory_and_action(trainer, tiny, video_file):
    """Affect's three outlets must each be on the loss path.

    A feeling that changes nothing is decoration, which is exactly what the amygdala
    was. Each outlet has a distinct consumer: gain modulates the next window's
    perception, salience weights the recall objective, temperature scales the policy.
    """
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    trainer.curriculum.experience_seconds = tiny.target_experience_seconds * 0.9
    iterator = iter(loader)
    # The gain outlet feeds top-down modulation, which is zero-initialized and so
    # passes nothing back until it has moved; a few steps is enough.
    for _ in range(3):
        trainer.model.zero_grad(set_to_none=True)
        trainer.step("media", next(iterator))

    affect = trainer.model.self_system.affect
    # The temperature is the locus coeruleus's (exploration is noradrenaline's), read from
    # the affect's felt state.
    for outlet, module in (("gain_head", affect.gain_head), ("salience_head", affect.salience_head),
                           ("temperature", trainer.model.locus_coeruleus.temperature)):
        assert any(
            p.grad is not None and float(p.grad.abs().sum()) > 0 for p in module.parameters()
        ), f"{outlet} is not connected to anything"


def test_curiosity_rewards_the_policy(trainer, tiny, video_file):
    """The loop the owner asked for: curiosity measures progress, the policy chooses."""
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    metrics = trainer.step("media", next(iter(loader)))
    assert "policy" in metrics and "curiosity_reward" in metrics
    assert trainer.curiosity.streams, "the curiosity centre must have observed something"

    ganglia = trainer.model.basal_ganglia
    assert any(
        p.grad is not None and float(p.grad.abs().sum()) > 0
        for p in ganglia.action_head.parameters()
    ), "the policy takes no gradient — action selection is still random"


def test_the_life_survives_a_restart(trainer, tiny, tmp_path, video_file):
    """Weights are what it learned; the self-model is what it *was*.

    A checkpoint carrying only weights makes every restart a competent amnesiac: it
    keeps everything it knows and loses its calibration history, which streams had
    been worth attending to, the running scales that make "surprising" mean anything,
    and how it was a moment ago. "Developing over time" is precisely this surviving.
    """
    from brain.selfhood import InteroceptiveState

    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    iterator = iter(loader)
    for _ in range(2):
        trainer.step("media", next(iterator))

    trainer.self_model.remember_self(
        "first", "first time with film", InteroceptiveState(confidence=0.4), age_years=0.2
    )
    trainer.self_model.observe_outcome("reading", correct=1.0, confidence=0.8)
    trainer.correctness.record(torch.tensor([0.9, 0.2]), torch.tensor([1.0, 0.0]))
    trainer.curiosity.observe("a-film", 0.5)
    trainer.curiosity.observe("a-film", 0.4)

    path = tmp_path / "brain.pt"
    trainer.save(path)
    assert path.with_suffix(".pt.self.json").exists(), (
        "the autobiography must also be written as JSON — it has to outlive an "
        "architecture change, and the checkpoint does not"
    )

    revived = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=50)
    revived.load(path)

    assert any(e.text == "first time with film" for e in revived.self_model.autobiography)
    assert revived.self_model.competence["reading"].attempts == 1
    assert revived.correctness.metrics()["n"] == 2
    assert "a-film" in revived.curiosity.streams
    assert revived.model.self_system.monitor.steps > 0, "the running scales must carry over"
    assert revived.self_model.sessions == 1, "a restart is a new session of one life"


def test_a_checkpoint_without_a_self_model_still_loads(trainer, tiny, tmp_path, video_file):
    """Checkpoints written before the self-system existed must not be rejected."""
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    trainer.step("media", next(iter(loader)))
    path = tmp_path / "old.pt"
    trainer.save(path)

    payload = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("self_model", "correctness", "curiosity", "narrator", "self_system"):
        payload.pop(key, None)
    torch.save(payload, path)
    path.with_suffix(".pt.self.json").unlink(missing_ok=True)

    revived = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=50)
    revived.load(path)          # must not raise
    assert len(revived.self_model) == 0


def test_calibration_is_actually_recorded(trainer, tiny, video_file):
    """Computing correctness for the loss and never storing it is a silent failure.

    The headline self-modelling measure — does confidence predict its own errors —
    is read from this running record. Without it, `selfcheck.py` reports "no record
    yet" forever on a run that is in fact producing labels every step, which reads
    like the being learning nothing about itself rather than like a missing line.
    """
    trainer.curriculum.experience_seconds = tiny.target_experience_seconds * 0.9
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    iterator = iter(loader)
    for _ in range(2):
        trainer.step("media", next(iterator))

    metrics = trainer.correctness.metrics()
    assert metrics["n"] > 0, "no (confidence, correct) pairs were recorded"
    assert 0.0 <= metrics["auroc"] <= 1.0
    assert trainer.self_model.competence["grounded_production"].attempts > 0


@pytest.mark.parametrize("param_dtype", ["fp32", "bf16"])
def test_a_step_runs_in_the_dtype_it_will_actually_train_in(param_dtype, video_file):
    """Every fixture in this suite used fp32. The default config is bf16.

    That gap hid two crashes that any real `python train.py corpora` would have hit on
    its first step: the audio front end's mel filterbank and window are registered
    buffers, so the trainer's blanket `.to(bfloat16)` cast them and broke the fp32
    intent the code documented; and the narrative cortex's GRU had its inputs forced to
    fp32 while its weights were cast to bf16, which fails outright inside the kernel.

    Both are now dtype-safe in both directions. This asserts it, in both dtypes, which
    is the only reason it will stay true.
    """
    tiny = dataclasses.replace(
        Config(),
        model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, sequence_length=3, negative_queue_size=64, warmup_steps=2,
        lifetime_experience_hours=1.0, episodic_capacity=256,
        param_dtype=param_dtype,
    )
    trainer = LifespanTrainer(
        Brain(tiny), tiny, torch.device("cpu"), total_steps=20, curriculum=Curriculum(tiny)
    )
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    metrics = trainer.step("media", next(iter(loader)))
    assert torch.isfinite(torch.tensor(metrics["loss"])), f"loss not finite in {param_dtype}"


@pytest.mark.parametrize("param_dtype", ["fp32", "bf16"])
def test_the_audio_front_end_survives_being_cast(param_dtype):
    """mel_basis and window are buffers. A blanket module cast takes them too."""
    from brain.audio import AudioFrontEnd, GriffinLim

    cfg = dataclasses.replace(Config(), param_dtype=param_dtype)
    dtype = cfg.torch_dtype
    front_end = AudioFrontEnd(cfg).to(dtype=dtype)
    waveform = torch.randn(2, cfg.audio_samples, dtype=dtype) * 0.1

    mel = front_end(waveform)
    assert mel.dtype == dtype, "the front end must answer in the dtype it was asked in"
    assert torch.isfinite(mel).all()

    rendered = GriffinLim(cfg, n_iter=2).to(dtype=dtype)(mel)
    assert torch.isfinite(rendered).all(), "the vocoder has the same buffers"
