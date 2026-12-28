"""Borrowed senses: trainable cortex above frozen encoders that never run here.

``cfg.senses == "pretrained"``: DINOv2 and Whisper's encoder run on the feature hosts;
the coordinator trains slot attention, temporal integration and identity over their
features, a projector, a small transformer and a CTC head over Whisper's positions —
and the core. These tests hold the owner's rules:

* every trainable parameter takes gradient from some step, and the frozen encoders are
  frozen, outside the brain and outside its checkpoint (only spec + fingerprint);
* the affect gain head keeps an outlet with a gradient: the thalamic gain that replaced
  the modulation a frozen encoder cannot take;
* a grown checkpoint loads into borrowed senses keeping the whole core, says plainly
  that the senses were replaced, and never crashes;
* training never runs blind: with no feature host it pauses and says so, and resumes
  when a host joins — and this process builds no frozen encoder unless the owner said
  ``--encode-on-coordinator``;
* a conversation is told when a sense is unavailable instead of running the encoder;
* reading starts from the teacher's input embeddings and stays trainable.

Encoders are small randomly initialised ``transformers`` models built from configs
(``stand-in``), with the real code path; nothing is downloaded.
"""

from __future__ import annotations

import dataclasses
import ssl
import threading
import time

import pytest
import torch
from torch.utils.data import DataLoader

from brain.brain import Brain
from brain.config import PRESETS, Config, apply_preset
from brain.curriculum import Curriculum
from brain.data import MediaWindowDataset, SpeechCorpusDataset, TextCorpusDataset
from brain.regions import frozen
from brain.regions.sources import HostFeatures, LocalFeatures, synthetic_features
from brain.training import LifespanTrainer

WINDOWS = 3


def borrowed(**changes) -> Config:
    cfg = dataclasses.replace(
        Config(), senses="pretrained", vision_encoder="stand-in:32",
        hearing_encoder="stand-in:32", image_size=56, vision_grid=4,
        model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=2, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, borrowed_hearing_layers=1, cerebellum_layers=1,
        video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=WINDOWS,
        negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
    )
    return dataclasses.replace(cfg, **changes)


def local(cfg: Config) -> LocalFeatures:
    return LocalFeatures(frozen.specs_for(cfg), "cpu")


def trainer_for(cfg: Config, features=None, **kwargs) -> LifespanTrainer:
    torch.manual_seed(0)
    return LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50,
                           curriculum=Curriculum(cfg),
                           features=local(cfg) if features is None else features, **kwargs)


def media_loader(video_file, cfg, frames: bool = True):
    return DataLoader(MediaWindowDataset(video_file, cfg, sequence_length=WINDOWS,
                                         frames=frames), batch_size=2)


# ------------------------------------------------------------------ the contract
def test_borrowed_senses_hand_the_core_what_grown_senses_do():
    cfg = borrowed()
    grown = dataclasses.replace(cfg, senses="grown", image_size=32)
    brain, other = Brain(cfg).eval(), Brain(grown).eval()
    assert brain.visual_cortex.borrowed and brain.auditory_cortex.borrowed
    features = {name: {k: v[:, 0].float() for k, v in parts.items()}
                for name, parts in synthetic_features(cfg, 2, 1).items()}
    inputs = dict(text=torch.randint(1, 200, (2, cfg.text_tokens)),
                  sensors=torch.zeros(2, cfg.sensor_dim),
                  telemetry=torch.zeros(2, cfg.telemetry_dim),
                  drives=torch.zeros(2, cfg.drive_dim), age_fraction=torch.zeros(2, 1),
                  language_gate=torch.ones(2, 1))
    mine = brain.encode(video=None, audio=torch.randn(2, cfg.audio_samples) * 0.1,
                        features=features, **inputs)
    theirs = other.encode(video=torch.rand(2, 2, 3, 32, 32),
                          audio=torch.randn(2, cfg.audio_samples) * 0.1, **inputs)
    for key in ("video", "slots_last", "slots_mean", "slot_instability",
                "identity_summary", "audio", "workspace", "workspace_tokens", "memory"):
        assert mine[key].shape[:1] == theirs[key].shape[:1], key
        assert mine[key].shape[-1] == theirs[key].shape[-1], key
    assert mine["slots_last"].shape == theirs["slots_last"].shape
    assert mine["prosody"].shape == theirs["prosody"].shape      # measured from the mel
    # Nothing frozen is a part of the brain: every parameter it has is trainable.
    assert all(p.requires_grad for p in brain.parameters())
    assert not any("embeddings" in k or "encoder.layer" in k for k in brain.state_dict())


def test_no_trainable_parameter_is_dead_and_the_encoders_are_frozen(video_file, text_dir,
                                                                    speech_dir, tmp_path):
    cfg = borrowed()
    source = local(cfg)
    trainer = trainer_for(cfg, source)
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    loaders = {
        "media": media_loader(video_file, cfg),
        "text": DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=2), batch_size=2),
        "speech": DataLoader(SpeechCorpusDataset(speech_dir, cfg), batch_size=2,
                             collate_fn=SpeechCorpusDataset.collate),
    }
    model = trainer.model
    reached = {name: False for name, p in model.named_parameters() if p.requires_grad}
    assert len(reached) == len(list(model.parameters()))
    for _ in range(3):
        for kind, loader in loaders.items():
            model.zero_grad(set_to_none=True)
            metrics = trainer.step(kind, next(iter(loader)))
            assert all(v == v for v in metrics.values() if isinstance(v, float)), kind
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                    reached[name] = True
    # Who is speaking (round eight) reaches hearing where the speaker model serves the window: a
    # life's raw sound, a conversation's; no corpus window has it, so these steps leave it (it takes
    # gradient where it is given: ``test_who_is_speaking_reaches_borrowed_hearing``).
    dead = sorted(name for name, seen in reached.items()
                  if not seen and not name.startswith("auditory_cortex.voice."))
    assert not dead, dead
    assert {"features", "audio_recon", "identity"} <= set(trainer.step(
        "media", next(iter(loaders["media"]))))

    # The frozen encoders: built for this test only (the owner's flag), frozen, and in
    # no optimizer group, no state dict, no checkpoint.
    encoders = source.encoders
    assert set(encoders) == {"vision", "hearing"}
    optimized = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
    for encoder in encoders.values():
        for parameter in encoder.model.parameters():
            assert not parameter.requires_grad and parameter.grad is None
            assert id(parameter) not in optimized
    path = tmp_path / "brain.pt"
    assert trainer.save(path)["saved"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert set(payload["model"]) == set(model.state_dict())
    saved = sum(v.numel() for v in payload["model"].values())
    frozen_count = sum(e.parameters for e in encoders.values())
    assert saved < frozen_count + sum(p.numel() for p in model.parameters()) - 1000
    record = payload["senses"]
    assert record["mode"] == "pretrained"
    for name, encoder in encoders.items():
        assert record["encoders"][name]["spec"] == frozen.specs_for(cfg)[name]
        assert record["encoders"][name]["digest"] == encoder.digest()


def test_the_affect_gain_keeps_an_outlet_at_the_thalamus(video_file):
    """The gain head's outlet was the senses' modulation; a frozen encoder takes none,
    so it is the gain the thalamus puts on each sense's tokens — trained here."""
    cfg = borrowed()
    trainer = trainer_for(cfg)
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    iterator = iter(media_loader(video_file, cfg))
    for _ in range(3):
        trainer.model.zero_grad(set_to_none=True)
        trainer.step("media", next(iterator))
    for module in (trainer.model.self_system.affect.gain_head,
                   trainer.model.thalamus.vision_gain, trainer.model.thalamus.hearing_gain):
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for p in module.parameters())
    assert not hasattr(trainer.model.visual_cortex, "top_down")


def test_features_from_the_hosts_are_the_features_computed_here(video_file):
    """The trainer takes a batch's features as the hosts deliver them (fp16, [B, L, ...])
    and computes exactly what it computes from encoding the frames itself."""
    cfg = borrowed(dropout=0.0, audio_mask_ratio=0.0)
    batch = next(iter(media_loader(video_file, cfg)))
    source = local(cfg)
    given = dict(batch, features={k: {n: v.cpu() for n, v in p.items()}
                                  for k, p in source.media(batch).items()})
    losses = []
    for item in (dict(batch), given):
        trainer = trainer_for(cfg, source)
        torch.manual_seed(3)
        losses.append(trainer.step("media", item)["loss"])
    assert losses[0] == pytest.approx(losses[1], rel=1e-6)


# ---------------------------------------------------------------- checkpoints
def test_a_grown_checkpoint_keeps_its_core_when_the_senses_are_borrowed(video_file, tmp_path,
                                                                        capsys):
    cfg = borrowed()
    grown_cfg = dataclasses.replace(cfg, senses="grown", image_size=32)
    grown = trainer_for(grown_cfg, features=None)
    grown.step("media", next(iter(media_loader(video_file, grown_cfg))))
    path = tmp_path / "brain.pt"
    grown.save(path)
    saved = torch.load(path, map_location="cpu", weights_only=False)

    capsys.readouterr()
    revived = trainer_for(cfg)
    revived.load(path)                                    # must not raise
    said = capsys.readouterr().out
    assert "REPLACED" in said and "START UNTRAINED" in said and "workspace" in said

    state = revived.model.state_dict()
    core = [k for k in saved["model"] if not k.startswith(("visual_cortex.", "auditory_cortex."))]
    assert core
    for key in core:
        if key in state and state[key].shape == saved["model"][key].shape:
            assert torch.equal(state[key], saved["model"][key]), key
    assert any(k.startswith("prefrontal_cortex.") for k in core)
    assert any(k.startswith("insula.") for k in core)
    # The senses start untrained: no grown sense tensor reached them.
    for key in state:
        if key.startswith(("visual_cortex.", "auditory_cortex.")):
            assert key not in saved["model"], key
    # The core kept its Adam moments, matched by name.
    names = [n for group in revived._group_names for n in group]
    moments = revived.optimizer.state_dict()["state"]
    index = names.index("prefrontal_cortex.cls")
    assert index in moments
    assert revived.steps == grown.steps
    # And it trains.
    metrics = revived.step("media", next(iter(media_loader(video_file, cfg))))
    assert metrics["loss"] == metrics["loss"]


# ----------------------------------------------------- no encoder on the Spark
class _Server:
    def __init__(self):
        self._cond = threading.Condition()
        self.sessions = {}


def test_without_a_host_and_without_the_flag_nothing_frozen_is_built_here(video_file, tmp_path,
                                                                          monkeypatch):
    from brain.regionparallel.launch import add_feature_arguments, start_features

    import argparse

    from brain.regionparallel.server import DEFAULT_REGION_PORT

    monkeypatch.setenv("BRAIN_DEVICES", str(tmp_path / "devices.json"))
    parser = add_feature_arguments(argparse.ArgumentParser())
    assert parser.parse_args([]).encode_on_coordinator is False       # off by default
    cfg = borrowed()
    before = frozen.constructed()
    # A free port (0), never the feature port's default: whatever else holds 47476 (a
    # training run, another test run on the machine) must not fail this.
    source, server = start_features(parser.parse_args(["--feature-wait", "0", "--feature-port", "0"]), cfg,
                                    torch.device("cpu"), video_file, log=lambda _: None)
    try:
        assert server.address[1] not in (0, DEFAULT_REGION_PORT)
        assert isinstance(source, HostFeatures) and source.pool.local_device is None
        # A training run asks the hosts for the speaker model too (round eight: who is speaking,
        # for the raw sound of a life lived in a world).
        assert source.pool.missing() == ["vision", "hearing", "speaker"]
        trainer = trainer_for(cfg, source)
        assert trainer.model.feature_source is source
        assert frozen.constructed() == before
    finally:
        source.pool.stop()
        server.stop()

    here, none = start_features(parser.parse_args(["--encode-on-coordinator"]), cfg,
                                torch.device("cpu"), video_file, log=lambda _: None)
    assert isinstance(here, LocalFeatures) and none is None
    trainer = trainer_for(cfg, here)
    trainer.step("media", next(iter(media_loader(video_file, cfg))))
    assert frozen.constructed() == before + 2


@pytest.fixture
def hosts(tmp_path, video_file):
    if not getattr(ssl, "HAS_PSK", False):
        pytest.skip("TLS-PSK needs Python 3.13+")
    from test_feature_servers import Hosts

    made = Hosts(tmp_path, video_file)
    yield made
    made.close()


def test_training_pauses_with_no_feature_host_and_resumes_when_one_joins(hosts):
    from brain.regionparallel.features import FeaturePool

    cfg = borrowed()
    said = []
    pool = FeaturePool(hosts.server, frozen.specs_for(cfg), hosts.video, cfg,
                       log=said.append).start()
    try:
        source = HostFeatures(pool, log=said.append, pause_after=0.5)
        before = frozen.constructed()
        trainer = trainer_for(cfg, source)
        # The coordinator's loader decodes no pixels: the hosts read them.
        batch = next(iter(media_loader(hosts.video, cfg, frames=False)))
        assert batch["video"].numel() == 0
        done = {}
        step = threading.Thread(target=lambda: done.update(trainer.step("media", batch)),
                                daemon=True)
        step.start()
        time.sleep(3.0)
        assert step.is_alive() and not done, "a borrowed sense must never train blind"
        assert any("Training paused" in line and "no connected host serves" in line
                   for line in said)
        hosts.spawn("a")
        step.join(180)
        assert not step.is_alive() and done["loss"] == done["loss"]
        assert any("Training resumed" in line for line in said)
        assert frozen.constructed() == before, "the coordinator built a frozen encoder"
        # The fingerprints the hosts reported are what the checkpoint keeps.
        assert set(trainer.senses_record()["encoders"]) == {"vision", "hearing"}
        assert all(e["digest"] for e in trainer.senses_record()["encoders"].values())
        # Raw input (an utterance, a camera) goes to the host too.
        heard = source.encode("hearing", torch.randn(2, 40_000) * 0.1, long=True, wait=True)
        assert heard["frames"].shape[:2] == (2, 2 * frozen.frames_per_window(
            frozen.specs_for(cfg)["hearing"]))
        seen = source.encode("vision", torch.rand(1, cfg.video_frames, 3, 80, 96))
        assert seen["patches"].shape[:3] == (1, cfg.video_frames, 16)
        assert frozen.constructed() == before
    finally:
        pool.stop()


# ------------------------------------------------------------------ conversation
def test_a_conversation_is_told_when_a_sense_is_unavailable(tmp_path):
    from brain.interface import InteractionSession
    from brain.selfhood.body import Body

    cfg = borrowed()
    model = Brain(cfg)
    session = InteractionSession(model, cfg, torch.device("cpu"), ear_backend="learned")
    body = Body(local={"cpu_cores": 4})
    session.senses_reporter = body.sense

    # Camera frames go through the encoder the source names (here: this machine,
    # which only the owner's flag allows).
    model.feature_source = local(cfg)
    session.see((torch.rand(80, 96, 3) * 255).byte().numpy())
    outputs = session.perceive("hello")
    assert "unavailable" not in outputs and outputs["object_slots"].shape[-2] == 3
    assert body.senses() == {"sight": True, "hearing": True}
    assert not body.recent_events()        # usable from the start: nothing to say

    model.feature_source = None            # no host serves the encoders now
    outputs = session.perceive("are you there")
    assert outputs["unavailable"] == ("vision", "hearing")
    assert body.senses() == {"sight": False, "hearing": False}
    events = [e for e in body.recent_events() if e.kind == "unavailable"]
    assert {e.part for e in events} == {"sight", "hearing"}
    assert "My sight is unavailable" in body.describe()
    reply = session.respond("what do you see")
    assert isinstance(reply.get("reply", ""), str)

    model.feature_source = local(cfg)
    session.perceive("back")
    assert body.senses() == {"sight": True, "hearing": True}
    assert any(e.kind == "returned" and e.part == "sight" for e in body.recent_events())


# ---------------------------------------------------------------------- reading
def test_reading_starts_from_the_teachers_lexicon_and_stays_trainable(text_dir, tmp_path):
    from brain.core.tokenizer import BPETokenizer
    from brain.data.tokenizer import _CACHE
    from brain.regions.lexicon import teacher_embeddings, to_width

    path = tmp_path / "tokenizer.json"
    BPETokenizer.train(sorted(text_dir.glob("*.txt")), vocab_size=400, save_to=path)
    _CACHE.clear()
    cfg = borrowed(tokenizer=f"bpe:{path}", teacher=f"scratch:tiny:0:{path}")
    trainer = trainer_for(cfg)
    assert trainer.begin_life() == trainer.model.language_production.vocab_size
    lexicon = trainer.model.language_production.embedding.weight
    assert lexicon.requires_grad
    assert trainer.model.language_cortex.embedding.weight is lexicon
    assert trainer.model.language_production.head.weight is lexicon
    table, _ = teacher_embeddings(cfg)
    expected = to_width(table[: lexicon.shape[0]], cfg.model_dim)
    expected[trainer.model.language_production.pad_id] = 0.0
    assert torch.allclose(lexicon.detach(), expected, atol=1e-5)
    assert torch.equal(trainer.target["language_cortex"].embedding.weight, lexicon.detach())
    before = lexicon.detach().clone()
    batch = next(iter(DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=2),
                                 batch_size=2)))
    trainer.step("text", batch)
    assert not torch.equal(before, lexicon.detach()), "the rows are the being's own"

    # Without a teacher there is nothing to borrow: said, and the rows are random.
    _CACHE.clear()
    plain = trainer_for(dataclasses.replace(cfg, teacher=""))
    assert plain.begin_life() is None
    assert not torch.allclose(plain.model.language_production.embedding.weight, expected)
    _CACHE.clear()


# ------------------------------------------------------------------ the presets
def test_the_spark_grows_its_core_into_what_the_senses_gave_back():
    from brain.hardware import training_memory

    cfg = apply_preset(Config(), "spark")
    assert cfg.senses == "pretrained" and cfg.transformer_layers == 24
    memory = training_memory(cfg, PRESETS["spark"]["batch_size"])
    # With the self's cortex as deep as its workspace (docs/brain-anatomy.md): 24 more layers.
    assert 5.6e9 < memory["trainable"] < 6.3e9
    assert memory["encoders_gb"] == 0.0             # on the hosts, not here
    assert memory["frozen_parameters"] == 86_600_000 + 635_000_000
    assert memory["total_gb"] < 0.8 * 128
    grown = dataclasses.replace(cfg, senses="grown", image_size=112)
    with torch.device("meta"):
        core = sum(p.numel() for n, p in Brain(cfg).named_parameters()
                   if n.startswith("prefrontal_cortex."))
        old = sum(p.numel() for n, p in Brain(dataclasses.replace(
            grown, transformer_layers=7)).named_parameters()
            if n.startswith("prefrontal_cortex."))
    assert core > 3 * old
    for name in ("16gb", "24gb", "32gb"):
        small = apply_preset(Config(), name)
        assert small.senses == "pretrained"
        assert training_memory(small, PRESETS[name]["batch_size"])["total_gb"] < \
            0.9 * float(name[:-2])


def test_preflight_says_where_the_encoders_run():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import preflight

    cfg = apply_preset(Config(), "spark")
    for here, enrolled, expect in ((False, 0, "feature hosts only"),
                                   (True, 0, "this machine")):
        report = preflight.Report()
        preflight.check_senses(report, cfg, here, batch=10, enrolled=enrolled,
                               cached=lambda _: True)
        rows = {item: (status, detail) for status, item, detail, _ in report.rows}
        assert expect in rows["frozen encoders"][1]
        assert ("feature hosts" in rows) == (not here)
        assert "5.98B trainable" in rows["senses"][1]


def test_transcoding_offers_448p_and_224p_and_estimates_the_archive():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import transcode_life

    assert transcode_life.RESOLUTIONS[224] == 256 and transcode_life.RESOLUTIONS[448] == 512
    assert transcode_life.archive_estimate(128) == pytest.approx(14e12)
    assert 30e12 < transcode_life.archive_estimate(256) < 40e12
    assert 90e12 < transcode_life.archive_estimate(512) < 100e12
    for size in (224, 448):
        args = transcode_life.build_parser().parse_args(["in", "--out", "out", "--resolution", str(size)])
        assert args.resolution == size


def test_a_living_brain_may_change_the_kind_of_its_senses(tmp_path, capsys):
    """A grown brain's sidecar fixes its shape; ``--set senses=pretrained`` is the one
    change of kind it takes, and its frames are then read at the presets' 448 px."""
    from brain.cli import load_config
    from brain.config import write_config_sidecar

    grown = dataclasses.replace(borrowed(), senses="grown", image_size=32)
    path = tmp_path / "brain.pt"
    path.write_bytes(b"")
    write_config_sidecar(grown, path)
    cfg = load_config(path, ["senses=pretrained"])
    assert cfg.senses == "pretrained" and cfg.image_size == 448
    assert cfg.model_dim == grown.model_dim and cfg.transformer_layers == grown.transformer_layers
    assert "senses are replaced" in capsys.readouterr().out


# ------------------------------------------------------------------ sharper sight
@pytest.mark.parametrize("preset", ["16gb", "24gb", "32gb", "spark", "spark-donor", "spark-max"])
def test_the_presets_see_at_448_px_through_the_same_8x8_scene_grid(preset):
    """Sharper sight, the same brain: DINOv2 reads 448 px (32x32 patches) pooled 4x4, where
    224 px (16x16) was pooled 2x2 — the pool follows the image size, the grid does not."""
    from brain.config import apply_preset

    cfg = apply_preset(Config(), preset)
    at448 = frozen.specs_for(cfg)[frozen.VISION]
    at224 = frozen.specs_for(dataclasses.replace(cfg, image_size=224))[frozen.VISION]
    assert cfg.image_size == 448 and (at448["image_size"], at448["pool"]) == (448, 4)
    assert at224["pool"] == 2 and frozen.grid_side(at448) == frozen.grid_side(at224) == cfg.vision_grid == 8
    assert frozen.feature_bytes(at448, cfg) == frozen.feature_bytes(at224, cfg), "the same features in flight"
    finer = frozen.specs_for(dataclasses.replace(cfg, vision_grid=16))[frozen.VISION]
    assert (finer["pool"], frozen.grid_side(finer)) == (2, 16)


def test_a_grown_senses_preset_keeps_its_own_size():
    from brain.config import apply_preset

    for preset in ("6gb", "8gb", "12gb", "cpu"):
        cfg = apply_preset(Config(), preset)
        assert cfg.senses == "grown" and cfg.image_size == Config().image_size == 112


def test_the_grid_is_the_same_at_224_and_448_and_so_is_the_brain():
    """The stand-in's 7-pixel patches at 112 and 224 px stand for DINOv2's 14 at 224 and
    448: 16x16 and 32x32 patches, pooled 2x2 and 4x4, one 8x8 grid; the brains built at
    either size are the same, parameter for parameter, and take the same tokens."""
    small, sharp = borrowed(image_size=112, vision_grid=8), borrowed(image_size=224, vision_grid=8)
    specs = [frozen.specs_for(c)[frozen.VISION] for c in (small, sharp)]
    assert [s["pool"] for s in specs] == [2, 4] and [frozen.grid_side(s) for s in specs] == [8, 8]
    torch.manual_seed(0)
    one = {k: v.shape for k, v in Brain(small).state_dict().items()}
    torch.manual_seed(0)
    two = {k: v.shape for k, v in Brain(sharp).state_dict().items()}
    assert one == two
    for cfg in (small, sharp):
        source = LocalFeatures(frozen.specs_for(cfg), "cpu")
        seen = source.encode("vision", torch.rand(1, cfg.video_frames, 3, cfg.image_size, cfg.image_size))
        assert seen["patches"].shape == (1, cfg.video_frames, 64, 32)


def test_a_vision_encoders_fingerprint_holds_the_size_it_reads_at_and_its_pool():
    spec = frozen.stand_in_specs(image_size=112)[frozen.VISION]          # its table at 112 px
    at112 = frozen.build_encoder(spec)
    at224 = frozen.build_encoder(dict(spec, image_size=224, pool=4))
    pooled = frozen.build_encoder(dict(spec, pool=1))
    weights = [frozen._digest(e.model.float()) for e in (at112, at224, pooled)]
    assert weights[0] == weights[1] == weights[2], "the same weights"
    assert len({at112.digest(), at224.digest(), pooled.digest()}) == 3, "three functions"
    assert at224.describe().startswith("224 px, 32x32 patches (position table 16x16, interpolated)")
    assert at224(torch.rand(1, 1, 3, 224, 224))["patches"].shape == (1, 1, 64, 32)


def test_a_checkpoint_at_224_px_lets_its_sight_be_sharpened():
    """A life grown at 224 px, its owner choosing 448 (the same grid): the fingerprint it
    grew up with is another function's now, and is not held against the hosts."""
    from brain.training import sight_changes

    old = borrowed(image_size=112, vision_grid=8)
    record = {"mode": "pretrained", "encoders": {
        name: {"spec": spec, "digest": "grew-up-with"} for name, spec in frozen.specs_for(old).items()}}
    assert sight_changes(record, old) == {}
    notes = sight_changes(record, dataclasses.replace(old, image_size=224))
    assert list(notes) == ["vision"] and "the same; its sight is sharper" in notes["vision"]
    grown = sight_changes(record, dataclasses.replace(old, vision_grid=16, vision_grid_from=8))
    assert "grid grew" in grown["vision"]


def test_who_is_speaking_reaches_borrowed_hearing():
    """The frozen speaker model's embedding (WavLM Base+'s x-vector, ``frozen.voice_specs``) reached
    only the people memory's voice prints: no speaker embedding reached the brain's sound tokens
    (round eight). Borrowed hearing takes it now, into every token of what it hears, from zero (a
    brain from before hears what it did); given with the moment or asked of the source that serves
    it, and it takes gradient where it is given."""
    from brain.regions.frozen import SPEAKER, feature_width, voice_specs

    cfg = borrowed(speaker_encoder="stand-in:16")
    torch.manual_seed(0)
    model = Brain(cfg).eval()
    voice = model.auditory_cortex.voice
    width = feature_width(next(iter(voice_specs(cfg).values())))
    assert voice[0].in_features == width and voice[1].out_features == cfg.model_dim
    assert torch.count_nonzero(voice[1].weight) == 0 and torch.count_nonzero(voice[1].bias) == 0
    assert getattr(Brain(borrowed(speaker_encoder="")).auditory_cortex, "voice", None) is None
    hearing = {"frames": torch.randn(2, 25, 32)}
    who = torch.nn.functional.normalize(torch.randn(2, width), dim=-1)
    with torch.no_grad():
        plain = model.auditory_cortex(features=hearing, mask_input=False)
        same = model.auditory_cortex(features=hearing, mask_input=False, speaker=who)
        assert torch.equal(plain["latent"], same["latent"])               # zero at first: as it was
        voice[1].weight.normal_()
        heard = model.auditory_cortex(features=hearing, mask_input=False, speaker=who)
        other = model.auditory_cortex(features=hearing, mask_input=False, speaker=who.flip(0))
    assert float((heard["latent"] - other["latent"]).abs().max()) > 1e-4   # whose voice is perceived
    # Given with the moment, or asked of the source that serves the speaker model.
    assert torch.equal(model._speaker({"speaker": {"embedding": who}}, None), who)

    class Source:
        def available(self, modality):
            return modality == SPEAKER

        def encode(self, modality, raw, long=False):
            return {"embedding": who[: raw.shape[0]]}
    model.feature_source = Source()
    assert torch.equal(model._speaker({}, torch.zeros(2, 100)), who)
    model.train()
    out = model.auditory_cortex(features=hearing, mask_input=False, speaker=who)
    grads = torch.autograd.grad(out["latent"].pow(2).sum(), [voice[0].weight, voice[1].weight])
    assert all(float(g.abs().sum()) > 0 for g in grads)
