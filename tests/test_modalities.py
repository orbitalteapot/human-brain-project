"""Optional senses: a brain made with text alone, text and hearing, or all three.

The owner's goal is self-awareness, which should not have to come through video; video
stays available as an option. These tests hold the rules (``brain/modalities.py``):

* a modality that is off is NOT BUILT — no region, no parameter, no EMA copy, no
  feature-host spec, no loader — and nothing in the core that only served it;
* in every configuration, every trainable parameter takes gradient from some step;
* training never waits for, decodes or reads what the brain cannot take in;
* the body says a sense it was made without is absent, not unavailable;
* a brain trained without vision can gain it — the core keeps every weight and its
  optimizer moments, the new sense is built fresh — and can lose it again;
* a conversation has no camera or microphone for an absent sense, and the live view
  draws its region as absent.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from brain import modalities
from brain.brain import TARGET_MODULES, Brain
from brain.config import (
    MODALITIES, PRESETS, Config, apply_overrides, apply_preset, read_config_sidecar,
    write_config_sidecar,
)
from brain.curriculum import Curriculum
from brain.data import (
    LivedReadingDataset, MediaWindowDataset, MixedCorpusSampler, SpeechCorpusDataset,
    TextCorpusDataset,
)
from brain.optim import adam_moments
from brain.training import LifespanTrainer

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ("text", "text,hearing", "text,hearing,vision")
#: Every combination of the senses, sight without hearing included.
EVERY = CONFIGS + ("text,vision",)


def tiny(made: str = "text,hearing,vision", **changes) -> Config:
    cfg = dataclasses.replace(
        Config(), modalities=made,
        model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=3,
        negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
    )
    return dataclasses.replace(cfg, **changes)


def trainer_for(cfg: Config, **kwargs) -> LifespanTrainer:
    torch.manual_seed(0)
    return LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50,
                           curriculum=Curriculum(cfg), **kwargs)


def loaders_for(cfg: Config, video_file, text_dir, speech_dir) -> dict:
    """The diet ``train.py`` builds for these modalities."""
    if modalities.senses(cfg):
        media = MediaWindowDataset(video_file, cfg, sequence_length=3,
                                   video=modalities.sees(cfg))
    else:
        media = LivedReadingDataset(text_dir, cfg, sequence_length=3)
    out = {"media": DataLoader(media, batch_size=2),
           "text": DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=2),
                              batch_size=2)}
    if modalities.hears(cfg):
        out["speech"] = DataLoader(SpeechCorpusDataset(speech_dir, cfg), batch_size=2,
                                   collate_fn=SpeechCorpusDataset.collate)
    return out


# ------------------------------------------------------------------- the config
def test_the_default_is_every_modality_and_text_is_never_optional():
    assert Config().modalities == MODALITIES == ("text", "hearing", "vision")
    assert tiny("vision,text").modalities == ("text", "vision")          # canonical order
    assert apply_overrides(Config(), ["modalities=text,hearing"]).modalities == ("text", "hearing")
    with pytest.raises(ValueError, match="include text"):
        Config(modalities=("hearing",))
    with pytest.raises(ValueError, match="unknown"):
        Config(modalities="text,smell")


def test_the_sidecar_and_the_command_line_carry_the_modalities(tmp_path):
    import argparse

    from brain.cli import common_arguments, load_config

    path = tmp_path / "brain.pt"
    write_config_sidecar(tiny("text,hearing"), path)
    assert read_config_sidecar(path).modalities == ("text", "hearing")
    parser = common_arguments(argparse.ArgumentParser(), "brain.pt")
    args = parser.parse_args(["--modalities", "text", "--set", "model_dim=64"])
    assert "modalities=text" in args.set and "model_dim=64" in args.set
    assert load_config(None, args.set).modalities == ("text",)
    with pytest.raises(SystemExit):
        parser.parse_args(["--modalities", "hearing"])


# ------------------------------------------------------------- nothing absent is built
@pytest.mark.parametrize("made", EVERY)
def test_a_sense_that_is_off_is_not_built(made):
    cfg = tiny(made)
    brain = Brain(cfg)
    names = [name for name, _ in brain.named_parameters()]
    sees, hears = modalities.sees(cfg), modalities.hears(cfg)
    assert (brain.visual_cortex is not None) == sees
    assert (brain.auditory_cortex is not None) == hears
    # Nothing in the core that only served an absent sense.
    vision_only = ("visual_cortex.", "hippocampus.reconstruct_video_latent.", "association.",
                   "cerebellum.slot_dynamics.")
    hearing_only = ("auditory_cortex.", "hippocampus.reconstruct_audio.",
                    "prefrontal_cortex.audio_pool.", "amygdala.affect.prosody_head.")
    assert any(n.startswith(vision_only) for n in names) == sees
    assert any(n.startswith(hearing_only) for n in names) == hears
    assert any(n.startswith("association.video_projector.") for n in names) == (sees and hears)
    # Vision's temporal integration is trained by audio-visual alignment alone.
    assert any(n.startswith("visual_cortex.temporal_") for n in names) == (sees and hears)
    assert any(n.startswith("amygdala.affect.gain_head.") for n in names) == (sees or hears)
    # ... and no EMA copy of it.
    trainer = trainer_for(cfg)
    copied = set(trainer.target.modules_)
    assert ("visual_cortex" in copied) == sees and ("auditory_cortex" in copied) == hears
    assert copied == {m for m in TARGET_MODULES if getattr(brain, m, None) is not None}
    assert cfg.workspace_tokens == (Config(**{**dataclasses.asdict(cfg),
                                              "modalities": MODALITIES}).workspace_tokens
                                    - (0 if sees else cfg.num_object_slots)
                                    - (0 if hears else cfg.workspace_audio_tokens))


def test_fewer_senses_is_a_smaller_brain():
    counts = {made: sum(p.numel() for p in Brain(tiny(made)).parameters()) for made in CONFIGS}
    assert counts["text"] < counts["text,hearing"] < counts["text,hearing,vision"]


def test_no_feature_host_spec_for_an_absent_sense():
    from brain.regions import frozen
    from brain.regions.sources import synthetic_features

    cfg = tiny("text,hearing", senses="pretrained", vision_encoder="stand-in:32",
               hearing_encoder="stand-in:32", image_size=56, vision_grid=4, borrowed_hearing_layers=1)
    assert set(frozen.specs_for(cfg)) == {"hearing"}
    assert set(synthetic_features(cfg, 1, 2)) == {"hearing"}
    assert frozen.specs_for(dataclasses.replace(cfg, modalities="text")) == {}
    brain = Brain(cfg)
    assert brain.visual_cortex is None and brain.auditory_cortex.borrowed
    assert hasattr(brain.thalamus, "hearing_gain") and not hasattr(brain.thalamus, "vision_gain")
    assert "Whisper only" in modalities.hosts_needed(cfg)
    assert "no DINOv2 host" in modalities.hosts_needed(cfg)


# ----------------------------------------------------- every parameter takes gradient
@pytest.mark.parametrize("made", EVERY)
def test_no_parameter_is_dead_in_any_configuration(made, video_file, text_dir, speech_dir):
    """The dead-parameter guarantee, in each configuration: every trainable parameter
    receives gradient from some corpus the brain is fed, and the media batches carry
    nothing for a sense it was made without."""
    cfg = tiny(made)
    trainer = trainer_for(cfg)
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    loaders = loaders_for(cfg, video_file, text_dir, speech_dir)
    model = trainer.model
    reached = {name: False for name, p in model.named_parameters() if p.requires_grad}
    assert len(reached) == len(list(model.parameters()))
    for _ in range(3):
        for source, loader in loaders.items():
            batch = next(iter(loader))
            if source == "media" and not modalities.sees(cfg):
                assert "video" not in batch or batch["video"].numel() == 0
            model.zero_grad(set_to_none=True)
            metrics = trainer.step(source, batch)
            assert all(v == v for v in metrics.values() if isinstance(v, float)), source
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                    reached[name] = True
    dead = sorted(name for name, seen in reached.items() if not seen)
    assert not dead, dead
    media = trainer.step("media", next(iter(loaders["media"])))
    assert ("pixels" in media) == modalities.sees(cfg)
    assert ("audio_recon" in media) == modalities.hears(cfg)


def test_no_parameter_is_dead_with_borrowed_hearing_alone(video_file, text_dir, speech_dir):
    """Borrowed senses without sight: the gain head's outlet is the thalamic gain on
    hearing alone, and no vision host is asked for anything."""
    from brain.regions import frozen
    from brain.regions.sources import LocalFeatures

    cfg = tiny("text,hearing", senses="pretrained", vision_encoder="stand-in:32",
               hearing_encoder="stand-in:32", image_size=56, vision_grid=4, borrowed_hearing_layers=1,
               cerebellum_layers=1)
    source = LocalFeatures(frozen.specs_for(cfg), "cpu")
    trainer = trainer_for(cfg, features=source)
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    loaders = loaders_for(cfg, video_file, text_dir, speech_dir)
    model = trainer.model
    reached = {name: False for name, p in model.named_parameters()}
    for _ in range(3):
        for kind, loader in loaders.items():
            model.zero_grad(set_to_none=True)
            trainer.step(kind, next(iter(loader)))
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                    reached[name] = True
    # Who is speaking (round eight) reaches hearing where the speaker model serves the window, a
    # life's raw sound or a conversation's; no corpus window has it, so these steps leave it
    # (``test_borrowed_senses.test_who_is_speaking_reaches_borrowed_hearing``).
    assert not [n for n, ok in reached.items() if not ok and not n.startswith("auditory_cortex.voice.")]
    assert set(source.encoders) == {"hearing"}
    assert trainer.senses_record()["encoders"].keys() == {"hearing"}


def test_no_parameter_is_dead_with_borrowed_sight_alone(video_file, text_dir, speech_dir):
    """Borrowed sight without hearing: no temporal integration over the frames (nothing
    trains it without audio-visual alignment), and every parameter learns."""
    from brain.regions import frozen
    from brain.regions.sources import LocalFeatures

    cfg = tiny("text,vision", senses="pretrained", vision_encoder="stand-in:32",
               hearing_encoder="stand-in:32", image_size=56, vision_grid=4, cerebellum_layers=1)
    trainer = trainer_for(cfg, features=LocalFeatures(frozen.specs_for(cfg), "cpu"))
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    model = trainer.model
    assert not model.visual_cortex.integrates
    assert not any(n.startswith(("visual_cortex.integrate.", "visual_cortex.cls_in."))
                   for n, _ in model.named_parameters())
    reached = {name: False for name, _ in model.named_parameters()}
    for _ in range(3):
        for kind, loader in loaders_for(cfg, video_file, text_dir, speech_dir).items():
            model.zero_grad(set_to_none=True)
            trainer.step(kind, next(iter(loader)))
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                    reached[name] = True
    assert not [n for n, ok in reached.items() if not ok]


def test_a_brain_without_hearing_has_no_speech_step(text_dir):
    trainer = trainer_for(tiny("text"))
    with pytest.raises(ValueError, match="without hearing"):
        trainer.step("speech", {"audio": torch.zeros(1, 100)})


# ------------------------------------------------------- what training reads
def test_without_sight_no_video_packet_is_decoded(video_file, monkeypatch):
    import av

    from brain.data.media import decode_media_windows

    opened = av.open
    kinds = []

    class Watched:
        def __init__(self, container):
            self._container = container

        def __getattr__(self, name):
            return getattr(self._container, name)

        def decode(self, *streams):
            kinds.extend(stream.type for stream in streams)
            return self._container.decode(*streams)

    monkeypatch.setattr(av, "open", lambda *a, **k: Watched(opened(*a, **k)))
    cfg = tiny("text,hearing")
    heard = list(decode_media_windows(video_file, cfg, video=False))
    assert kinds == ["audio"]
    kinds.clear()
    seen = list(decode_media_windows(video_file, cfg))
    assert set(kinds) == {"video", "audio"}
    assert len(heard) == len(seen) and all(w["video"].size == 0 for w in heard)
    for a, b in zip(heard, seen):
        assert a["text"] == b["text"] and a["audio_present"] == b["audio_present"]
        assert abs(a["audio"] - b["audio"]).max() < 1e-4


def test_with_text_alone_life_is_reading(text_dir):
    """A brain made with text alone lives by reading: media-shaped batches of a book in
    order, the trace carried from one chunk to the next, its age advancing by reading
    time — and the curriculum never waits for film or speech."""
    cfg = tiny("text")
    iterator = iter(LivedReadingDataset(text_dir, cfg, sequence_length=3))
    first, second = next(iterator), next(iterator)
    assert first["stream"] == second["stream"] and int(second["chunk"]) == int(first["chunk"]) + 1
    assert first["text"].shape == (3, cfg.text_tokens) and bool(first["text_present"].all())
    assert float(first["experience_seconds"]) > 0
    trainer = trainer_for(cfg)
    batch = next(iter(DataLoader(LivedReadingDataset(text_dir, cfg, sequence_length=3),
                                 batch_size=1)))
    trainer.step("media", batch)
    age = trainer.curriculum.experience_seconds
    assert age > 0
    follow = next(iter(DataLoader(LivedReadingDataset(text_dir, cfg, sequence_length=3),
                                  batch_size=1)))
    follow["chunk"] = batch["chunk"] + 1
    assert trainer.step("media", follow)["resumed"] == 1     # the book goes on
    # Its whole diet, from birth on, is what it can take in.
    curriculum = Curriculum(cfg)
    assert curriculum.diet() == {"media": 0.85}
    assert curriculum.gate("vision") == 0.0 and curriculum.gate("hearing") == 0.0
    sampler = MixedCorpusSampler(
        {"media": DataLoader(LivedReadingDataset(text_dir, cfg, sequence_length=3),
                             batch_size=1)}, curriculum.diet)
    source, _ = next(iter(sampler))
    assert source == "media"
    assert "speech" not in Curriculum(tiny("text,vision")).diet()
    assert Curriculum(tiny("text,hearing")).diet() == Curriculum(tiny()).diet()


def test_train_builds_only_the_loaders_for_what_it_takes_in(tmp_path, video_file, text_dir,
                                                            speech_dir):
    import shutil
    from types import SimpleNamespace

    sys.path.insert(0, str(ROOT))
    import train

    root = tmp_path / "corpora"
    (root / "video").mkdir(parents=True)
    shutil.copy(video_file, root / "video" / video_file.name)
    shutil.copytree(text_dir, root / "text")
    shutil.copytree(speech_dir, root / "speech")
    args = SimpleNamespace(batch_size=1, workers=0)
    whole = train.build_corpora(root, tiny(), args)
    assert set(whole) == {"media", "text", "speech"}
    assert whole["media"].dataset.video
    heard = train.build_corpora(root, tiny("text,hearing"), args)
    assert set(heard) == {"media", "text", "speech"} and not heard["media"].dataset.video
    read = train.build_corpora(root, tiny("text"), args)
    assert set(read) == {"media", "text"}
    assert isinstance(read["media"].dataset, LivedReadingDataset)


# ---------------------------------------------------------------- checkpoints
def _moments(trainer, name):
    parameter = dict(trainer.model.named_parameters())[name]
    return trainer.optimizer.state.get(parameter)


def _train(cfg, video_file, text_dir, steps=2):
    trainer = trainer_for(cfg)
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.5
    loader = (DataLoader(MediaWindowDataset(video_file, cfg, sequence_length=3,
                                            video=modalities.sees(cfg)), batch_size=2)
              if modalities.senses(cfg) else
              DataLoader(LivedReadingDataset(text_dir, cfg, sequence_length=3), batch_size=2))
    iterator = iter(loader)
    for _ in range(steps):
        trainer.step("media", next(iterator))
    return trainer, iterator


def _core_names(trainer):
    return [n for n, _ in trainer.model.named_parameters()
            if not n.startswith(("visual_cortex.", "auditory_cortex."))]


def test_a_brain_trained_without_vision_can_gain_it(tmp_path, video_file, text_dir, capsys):
    """The core keeps every weight and its optimizer moments; vision is built fresh and
    starts untrained, and the brain says so plainly."""
    heard = tiny("text,hearing")
    before, _ = _train(heard, video_file, text_dir)
    path = tmp_path / "brain.pt"
    assert before.save(path)["saved"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert not any(k.startswith("visual_cortex.") for k in payload["model"])
    assert not any(k.startswith("modules_.visual_cortex.") for k in payload["target"])
    capsys.readouterr()

    whole = tiny()
    after = trainer_for(whole)
    fresh = {n: p.detach().clone() for n, p in after.model.named_parameters()
             if n.startswith("visual_cortex.")}
    after.load(path)
    told = capsys.readouterr().out
    assert "GAINS vision" in told and "built fresh" in told and "kept exactly" in told
    old = dict(before.model.named_parameters())
    new = dict(after.model.named_parameters())
    from brain.eval.perturbation import streams_of
    from brain.modalities import STREAM_ROWS

    for name in _core_names(before):
        if name in STREAM_ROWS:
            # One row per stream: the rows it had are carried by name; vision's is new
            # with no say (zero weight), and this layer's optimizer statistics restart.
            was = ["nothing", *streams_of(heard)]
            now = ["nothing", *streams_of(whole)]
            for row, stream in enumerate(now):
                if stream in was:
                    assert torch.equal(new[name][row], old[name][was.index(stream)]), (name, stream)
                elif name.endswith("weight"):
                    assert torch.equal(new[name][row], torch.zeros_like(new[name][row]))
            continue
        assert torch.equal(old[name], new[name]), name
        mine, theirs = _moments(before, name), _moments(after, name)
        if mine:
            assert theirs is not None, f"{name} lost its optimizer moments"
            assert all(torch.equal(a, b) for a, b in zip(adam_moments(mine)[:2], adam_moments(theirs)[:2])), name
    assert sum(1 for n in _core_names(before) if _moments(before, n)) > 50
    for name, value in fresh.items():                 # vision: fresh, no moments yet
        assert torch.equal(new[name], value) and _moments(after, name) is None
    assert after.steps == before.steps
    # It sees now, and trains.
    batch = next(iter(DataLoader(MediaWindowDataset(video_file, whole, sequence_length=3),
                                 batch_size=2)))
    metrics = after.step("media", batch)
    assert "pixels" in metrics and metrics["loss"] == metrics["loss"]


def test_a_brain_can_lose_a_sense_and_keep_its_core(tmp_path, video_file, text_dir, capsys):
    whole = tiny()
    before, _ = _train(whole, video_file, text_dir)
    path = tmp_path / "brain.pt"
    before.save(path)
    capsys.readouterr()
    reading = tiny("text")
    after = trainer_for(reading)
    after.load(path)
    told = capsys.readouterr().out
    assert "LOSES hearing and vision" in told and "dropped" in told
    old, new = dict(before.model.named_parameters()), dict(after.model.named_parameters())
    from brain.eval.perturbation import streams_of
    from brain.modalities import STREAM_ROWS

    for name in new:
        if name in STREAM_ROWS:
            # The rows for the streams it kept are carried by name; the lost ones go.
            was, now = ["nothing", *streams_of(whole)], ["nothing", *streams_of(reading)]
            for row, stream in enumerate(now):
                assert torch.equal(new[name][row], old[name][was.index(stream)]), (name, stream)
            continue
        assert torch.equal(old[name], new[name]), name
        mine, theirs = _moments(before, name), _moments(after, name)
        if mine:
            assert torch.equal(adam_moments(mine)[0], adam_moments(theirs)[0]), name
    assert after.model.visual_cortex is None and after.model.auditory_cortex is None
    assert "visual_cortex" not in after.target
    batch = next(iter(DataLoader(LivedReadingDataset(text_dir, reading, sequence_length=3),
                                 batch_size=2)))
    assert after.step("media", batch)["loss"] == after.metrics["loss"]
    # And it is saved without them.
    after.save(path)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert not any(k.startswith(("visual_cortex.", "auditory_cortex.")) for k in saved["model"])


def test_the_config_says_when_a_living_brain_changes_its_modalities(tmp_path, capsys):
    from brain.cli import load_config

    path = tmp_path / "brain.pt"
    path.write_bytes(b"")
    write_config_sidecar(tiny("text,hearing"), path)
    cfg = load_config(path, ["modalities=text,hearing,vision"])
    assert cfg.modalities == MODALITIES
    assert "vision is new and starts untrained" in capsys.readouterr().out


# --------------------------------------------------------------- its body knows
def test_the_body_says_absent_not_unavailable():
    from brain.selfhood.body import Body

    body = Body(local={"cpu_cores": 4, "memory": {"total": 8 << 30}, "gpus": []})
    body.made_without(modalities.absent(tiny("text,hearing")))
    said = body.describe()
    assert "I do not see; I was made without sight." in said
    assert "unavailable" not in said
    # A report that sight is dark is not taken: there is nothing to wait for.
    assert body.sense("sight", False, "no host") is None
    assert body.senses() == {} and body.recent_events() == []
    assert body.absent() == ("sight",)
    assert body.view().snapshot()["absent"] == ["sight"]       # what the self reads
    # The body channels read the machines, not the senses: whole.
    assert body.channels() == {"parts_available": 1.0, "compute_available": 1.0}
    # Hearing, which it has, still reports as before.
    assert body.sense("hearing", False, "no host") is not None
    assert "My hearing is unavailable now" in body.describe()
    body.made_without(modalities.absent(tiny("text")))
    assert "I do not hear; I was made without hearing." in body.describe()


# ---------------------------------------------------------------- conversation
def _session(cfg, tmp_path):
    from brain.interface import InteractionSession
    from brain.memory import EpisodicStore, MindState

    torch.manual_seed(0)
    return InteractionSession(Brain(cfg), cfg, torch.device("cpu"), state=MindState(),
                              episodic=EpisodicStore(cfg.model_dim, 64),
                              ear_backend="learned", state_path=tmp_path / "mind.state")


@pytest.mark.parametrize("made", ("text", "text,hearing"))
def test_a_conversation_has_no_camera_or_microphone_for_an_absent_sense(made, tmp_path):
    import numpy as np

    cfg = tiny(made)
    session = _session(cfg, tmp_path)
    for _ in range(cfg.video_frames):
        session.see(np.random.randint(0, 255, (56, 56, 3), dtype=np.uint8))
    session.listen(np.random.randn(16000).astype(np.float32) * 0.1, 16000)
    assert len(session.frames) == 0                      # no camera: made without sight
    assert (len(session.audio) == 1) == modalities.hears(cfg)
    outputs = session.perceive("what is that")
    assert "object_slots" not in outputs and ("audio" in outputs) == modalities.hears(cfg)
    reply = session.respond("hello")
    assert isinstance(reply["reply"], str)
    heard = session.transcribe()
    if modalities.hears(cfg):
        assert heard["backend"] == "learned"
    else:
        assert session.ear is None and heard["absent"] == "made without hearing"
    assert session.summary()["modalities"] == list(cfg.modalities)
    assert session.recognize()["seen"] == []


def test_an_absent_sense_is_never_reported_dark(tmp_path):
    cfg = tiny("text,hearing", senses="pretrained", vision_encoder="stand-in:32",
               hearing_encoder="stand-in:32", image_size=56, vision_grid=4, borrowed_hearing_layers=1)
    session = _session(cfg, tmp_path)
    told = []
    session.senses_reporter = lambda word, usable, why: told.append((word, usable))
    outputs = session.perceive("hello")       # no feature source: hearing is unavailable
    assert outputs["unavailable"] == ("hearing",)
    assert told == [("hearing", False)]


def test_the_live_view_draws_absent_regions_as_absent(tmp_path):
    from brain.interface.mindview import MindView

    session = _session(tiny("text,hearing"), tmp_path)
    view = MindView(session=session)
    session.perceive("hello")
    snapshot = view.snapshot()
    absent = snapshot["map"]["absent"]
    assert set(absent) == {"visual_cortex", "association"}
    assert "made without sight" in absent["visual_cortex"]
    assert "visual_cortex" not in snapshot["activity"]
    assert "auditory_cortex" in snapshot["activity"]
    page = (ROOT / "brain/interface/static/mind.html").read_text()
    assert "map.absent" in page and '"absent"' in page


def test_think_runs_every_region_it_has(tmp_path):
    cfg = tiny("text")
    brain = Brain(cfg).eval()
    inputs = dict(video=None, audio=None, text=torch.randint(1, 200, (1, cfg.text_tokens)),
                  sensors=torch.zeros(1, cfg.sensor_dim),
                  telemetry=torch.zeros(1, cfg.telemetry_dim),
                  drives=torch.zeros(1, cfg.drive_dim), age_fraction=torch.zeros(1, 1),
                  language_gate=torch.ones(1, 1))
    outputs = brain.think(text_target=inputs["text"], **inputs)
    active = brain.active_regions(outputs)
    assert not active["visual_cortex"] and not active["auditory_cortex"]
    for region in ("language_cortex", "prefrontal_cortex", "hippocampus", "cerebellum",
                   "basal_ganglia", "insula", "anterior_cingulate", "self_cortex", "inquiry",
                   "language_production"):
        assert active[region], region
    with pytest.raises(RuntimeError, match="without hearing"):
        brain.hear(torch.zeros(1, 1000))


def test_the_awareness_battery_injects_only_into_streams_it_has(tmp_path):
    from brain.eval.awareness import injection_trials

    session = _session(tiny("text,hearing"), tmp_path)
    trials = injection_trials(session, [["hello", "the sky"]], kinds=("noise",))
    assert {t.stream for t in trials} == {"hearing", "reading", "memory"}


# ------------------------------------------------------ what it costs, reported
def test_memory_and_hosts_follow_the_modalities():
    from brain.hardware import training_memory

    base = apply_preset(Config(), "16gb")
    sizes = {}
    for made in CONFIGS:
        cfg = dataclasses.replace(base, modalities=made)
        sizes[made] = training_memory(cfg, PRESETS["16gb"]["batch_size"])
    whole, heard, read = (sizes[m] for m in reversed(CONFIGS))
    assert whole["compute_share"] == 1.0
    assert read["trainable"] < heard["trainable"] < whole["trainable"]
    assert read["total_gb"] < heard["total_gb"] < whole["total_gb"]
    assert read["compute_share"] < heard["compute_share"] < 1.0
    assert whole["encoders"] == ["hearing", "vision"] and heard["encoders"] == ["hearing"]
    assert read["encoders"] == [] and read["frozen_parameters"] == 0
    text = modalities.describe_run(dataclasses.replace(base, modalities="text"), 3)
    assert "B trainable" in text and "feature hosts: none" in text


def test_preflight_reports_what_is_not_needed(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import preflight

    report = preflight.Report()
    cfg = dataclasses.replace(apply_preset(Config(), "16gb"), modalities="text")
    preflight.check_senses(report, cfg, enrolled=0)
    preflight.check_corpora(report, tmp_path, cfg=cfg)
    preflight.check_decoding(report, False, cfg)
    rows = {item: (status, detail) for status, item, detail, _ in report.rows}
    assert "made without sight" in rows["modalities"][1]
    assert "no feature host is needed" in rows["frozen encoders"][1]
    assert "feature hosts" not in rows                       # nothing to enrol
    assert rows["corpus: video"][0] == preflight.OK and "not needed" in rows["corpus: video"][1]
    assert "not needed" in rows["corpus: speech"][1]
    assert "nothing to decode" in rows["media decode"][1]
    report = preflight.Report()
    preflight.check_preset(report, 0.0, "16gb", dataclasses.replace(cfg, modalities="text,hearing"))
    assert any("Whisper only" in detail and "B trainable" in detail
               for _, _, detail, _ in report.rows)


def test_the_pipeline_skips_the_stages_of_an_absent_sense(tmp_path):
    import subprocess

    def plan(*extra):
        return subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"), "--days", "10",
                               "--plan", "--checkpoints", str(tmp_path), *extra],
                              capture_output=True, text=True, cwd=ROOT).stdout

    whole, heard = plan(), plan("--modalities", "text,hearing")
    assert "skipped: made without sight" in heard and "skipped" not in whole
    assert "the sound only, no video is transcoded" in heard
    reading = plan("--modalities", "text")
    assert "skipped: made without hearing" in reading and "not read" in reading

    import importlib.util

    spec = importlib.util.spec_from_file_location("run_pipeline_modalities",
                                                  ROOT / "run_pipeline.py")
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    args = runner.build_parser().parse_args(
        ["--days", "10", "--checkpoints", str(tmp_path), "--modalities", "text,hearing"])
    pipeline = runner.Pipeline(args)
    assert pipeline.budget["vision"] == 0.0
    assert pipeline.budget["lifecycle"] == pytest.approx((0.30 + 0.21) * 240)
    assert pipeline.absent_reason("vision") == "made without sight"
    assert pipeline.absent_reason("hearing") is None
    assert "modalities=text,hearing" in pipeline.user_overrides()


def test_sound_only_transcoding_keeps_no_video(tmp_path, video_file):
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    sys.path.insert(0, str(ROOT / "scripts"))
    import transcode_life

    source = tmp_path / "life"
    source.mkdir()
    shutil.copy(video_file, source / video_file.name)
    shutil.copy(video_file.with_suffix(".transcript.jsonl"),
                source / video_file.with_suffix(".transcript.jsonl").name)
    out = tmp_path / "small"
    assert transcode_life.main([str(source), "--out", str(out), "--workers", "1",
                                "--modalities", "text,hearing"]) == 0
    made = out / video_file.name
    info = transcode_life.probe(made)
    assert info["width"] is None and info["rate"] == 16_000 and info["channels"] == 1
    assert made.with_suffix(".transcript.jsonl").exists()
    windows = list(MediaWindowDataset(out, tiny("text,hearing"), sequence_length=1,
                                      repeat=False, video=False))
    assert windows and any(bool(w["text_present"].any()) for w in windows)
    with pytest.raises(SystemExit, match="nothing to transcode"):
        transcode_life.main([str(source), "--out", str(out), "--modalities", "text"])


def test_the_probe_feeds_no_input_for_an_absent_sense():
    sys.path.insert(0, str(ROOT / "scripts"))
    import vram_probe

    batch = vram_probe.media_batch(tiny("text"), 1, 2, 257)
    assert "video" not in batch and "audio" not in batch
    assert not bool(batch["audio_present"].any())
    heard = vram_probe.media_batch(tiny("text,hearing"), 1, 2, 257)
    assert "video" not in heard and "audio" in heard


def test_a_split_run_places_only_the_senses_it_has():
    from brain.regionparallel.placement import plan_placement, region_costs
    from brain.selfhood.body import Body

    cfg = tiny("text,hearing", image_size=32)
    costs = region_costs(cfg, batch=2)
    assert set(costs) == {"auditory_cortex", "core"}
    assert sum(c.share for c in costs.values()) == pytest.approx(1.0)
    gib = 1 << 30
    machines = Body(local={"cpu_cores": 8, "memory": {"total": 64 * gib},
                           "gpus": [{"name": "a GPU", "memory": 24 * gib}]})
    plan = plan_placement(machines, cfg, batch=2, costs=costs)
    assert set(plan.placements) == {"auditory_cortex"}
