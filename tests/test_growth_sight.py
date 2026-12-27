"""Sharper sight as growth: borrowed vision's scene grid 8x8 to 16x16 (``brain/growth/ops.py``:
``sharpen``; ``brain/regions/borrowed.py``: ``grow_grid``).

* at the moment it grows the brain computes what it did — each fine token its parent, the
  gate shut — to float rounding, through the whole brain (the workspace's tokens, the
  slots, what it feels and says next): the features of the finer grid pooled are the
  coarse grid's, to their fp16 rounding;
* the optimizer, the slow copy, the config and the feature hosts follow, and undoing it
  puts every one back; a living brain at either grid takes features at the other;
* a checkpoint saved after it loads at its grid, its fingerprint the new function's, and
  trains; the continuity measures (``brain/eval/growth.py``) show no break;
* it refuses past the measured budget, where the sight is not borrowed, and twice;
* the owner asks for it (``python -m brain.growth grow --sight``; ``./hbp grow --sight``),
  only when the budget allows it, and a night takes it, recorded as growth in its
  autobiography and the record;
* across machines (``brain/regionparallel/lifecore.py``): the living brain takes the grown
  grid from the night's checkpoint before its weights, as it takes a deeper workspace.

The stand-in DINOv2 has 7-pixel patches: at 224 px its 32x32 patches are what DINOv2's
14-pixel ones are at 448, pooled 4x4 to 8x8 or 2x2 to 16x16.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_borrowed_senses import borrowed, local  # noqa: E402

from brain.brain import Brain  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.growth import measure, ops, owner  # noqa: E402
from brain.regions import frozen  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402


def sighted(**changes):
    return borrowed(image_size=224, vision_grid=8, dropout=0.0, audio_mask_ratio=0.0,
                    use_8bit_optimizer=False, **changes)


@pytest.fixture
def seer():
    cfg = sighted()
    torch.manual_seed(0)
    source = local(cfg)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50,
                              curriculum=Curriculum(cfg), features=source)
    trainer.model.feature_source = source
    return trainer


def frames(cfg, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(2, cfg.video_frames, 3, cfg.image_size, cfg.image_size, generator=g)


def encoded(model, cfg, video: torch.Tensor) -> dict:
    """The whole brain's moment on these frames (its features from its own source)."""
    g = torch.Generator().manual_seed(1)
    model.eval()
    with torch.no_grad():
        return model.encode(video=video, audio=torch.randn(2, cfg.audio_samples, generator=g) * 0.1,
                            text=torch.randint(1, 200, (2, cfg.text_tokens), generator=g),
                            sensors=torch.zeros(2, cfg.sensor_dim), telemetry=torch.zeros(2, cfg.telemetry_dim),
                            drives=torch.zeros(2, cfg.drive_dim), age_fraction=torch.zeros(2, 1),
                            language_gate=torch.ones(2, 1))


KEYS = ("slots_last", "slots_mean", "identity_summary", "video", "workspace", "memory")


def media_step(trainer, seed: int = 3) -> float:
    """A training step through borrowed vision (its features from the trainer's source)."""
    cfg = trainer.cfg
    g = torch.Generator().manual_seed(seed)
    video = torch.rand(2, cfg.sequence_length, cfg.video_frames, 3, cfg.image_size, cfg.image_size, generator=g)
    batch = {"video": video, "audio": torch.randn(2, cfg.sequence_length, cfg.audio_samples, generator=g) * 0.1,
             "text": torch.randint(1, 200, (2, cfg.sequence_length, cfg.text_tokens), generator=g),
             "sensors": torch.zeros(2, cfg.sequence_length, cfg.sensor_dim),
             "audio_present": torch.ones(2, cfg.sequence_length, dtype=torch.bool),
             "text_present": torch.ones(2, cfg.sequence_length, dtype=torch.bool),
             "experience_seconds": torch.tensor(float(2 * cfg.sequence_length * cfg.window_seconds))}
    batch["features"] = trainer.sense_features.media(batch)
    trainer.model.train()
    torch.manual_seed(seed)
    return float(trainer.step("media", batch)["loss"])


# ------------------------------------------------------------------ the same brain
def test_at_the_moment_it_grows_the_brain_computes_what_it_did(seer):
    cfg, video = seer.cfg, frames(seer.cfg)
    media_step(seer)                                   # moments exist, the slow copy has moved
    before = encoded(seer.model, cfg, video)
    coarse = seer.sense_features.encode("vision", video)["patches"]
    growth = ops.sharpen(seer)
    assert growth.kind == "sharpen" and (cfg.vision_grid, cfg.vision_grid_from) == (16, 8)
    fine = seer.sense_features.encode("vision", video)["patches"]
    assert fine.shape[2] == 256 and coarse.shape[2] == 64, "the hosts serve the finer grid now"
    pooled = seer.model.visual_cortex._pool(fine)
    assert torch.equal(pooled, coarse), "the finer grid pooled is the coarse grid's, bit for bit"
    after = encoded(seer.model, cfg, video)
    for key in KEYS:
        assert torch.allclose(before[key], after[key], atol=1e-5), key
    # Its own coarse features, after it grew, are seen exactly as before (no new sum at all).
    cls = seer.sense_features.encode("vision", video)["cls"]
    cortex = seer.model.visual_cortex.eval()
    grown = cortex(features={"patches": fine, "cls": cls}, decode=False)
    with growth.without():
        assert cortex.detail.abs().max() == 0
    same = cortex(features={"patches": pooled, "cls": cls}, decode=False)
    assert torch.allclose(grown["slots"], same["slots"], atol=1e-5)


def test_the_gate_opens_with_training_and_the_slow_copy_follows(seer):
    ops.sharpen(seer)
    gate = seer.model.visual_cortex.detail
    assert any(p is gate for p in seer.optimizer.param_groups[-1]["params"]), "in the optimizer"
    slow = seer.target["visual_cortex"].detail
    assert not slow.requires_grad and torch.equal(slow, torch.zeros_like(slow))
    media_step(seer)
    assert gate.abs().max() > 0, "it learns to see the finer detail"
    assert slow.abs().max() > 0, "the slow copy follows"
    assert seer.target["visual_cortex"].side == 16


def test_undoing_it_puts_everything_back(seer):
    cfg, video = seer.cfg, frames(seer.cfg)
    media_step(seer)
    before = encoded(seer.model, cfg, video)
    groups = [len(g["params"]) for g in seer.optimizer.param_groups]
    spec = dict(seer.sense_features.specs["vision"])
    growth = ops.sharpen(seer)
    growth.take_back()
    assert (cfg.vision_grid, cfg.vision_grid_from) == (8, 0)
    assert [len(g["params"]) for g in seer.optimizer.param_groups] == groups
    assert seer.sense_features.specs["vision"] == spec and not hasattr(seer.model.visual_cortex, "detail")
    after = encoded(seer.model, cfg, video)
    for key in KEYS:
        assert torch.equal(before[key], after[key]), key


def test_a_cortex_at_either_grid_takes_features_at_the_other(seer):
    """The living copy grows in the morning; the hosts serve the finer grid from the night's
    growth on. Each sees the other's features as it would its own."""
    cfg = seer.cfg
    video = frames(cfg)
    living = Brain(dataclasses.replace(cfg)).eval()
    living.load_state_dict(seer.model.state_dict())
    coarse = seer.sense_features.encode("vision", video)
    ops.sharpen(seer)
    fine = seer.sense_features.encode("vision", video)
    small = living.visual_cortex(features=fine, decode=False)
    exact = living.visual_cortex(features=coarse, decode=False)
    assert torch.equal(small["slots"], exact["slots"])
    big = seer.model.visual_cortex.eval()(features=coarse, decode=False)
    assert torch.equal(big["slots"], exact["slots"])


# ------------------------------------------------------------------ kept
def test_a_checkpoint_after_it_loads_at_its_grid_and_trains(seer, tmp_path):
    from brain.config import read_config_sidecar

    media_step(seer)
    ops.sharpen(seer)
    media_step(seer, seed=5)
    path = tmp_path / "sharper.pt"
    assert seer.save(path)["saved"]
    cfg = read_config_sidecar(path)
    assert (cfg.vision_grid, cfg.vision_grid_from) == (16, 8)
    record = torch.load(path, weights_only=False)["senses"]["encoders"]["vision"]
    assert record["spec"]["pool"] == 2 and frozen.grid_side(record["spec"]) == 16
    torch.manual_seed(1)
    source = local(cfg)
    again = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50,
                            curriculum=Curriculum(cfg), features=source)
    again.model.feature_source = source
    again.load(path)
    for (name, a), (_, b) in zip(sorted(seer.model.state_dict().items()),
                                 sorted(again.model.state_dict().items())):
        assert torch.equal(a, b), name
    digest = source.digests().get("vision") or source.encoder("vision").digest()
    assert record["digest"] in (None, digest), "the fingerprint it keeps is the finer grid's"
    loss = media_step(again, seed=6)
    assert loss == loss and loss < 1e3


def test_continuity_after_it_shows_no_break(seer, tmp_path):
    from brain.eval import growth as continuity
    from brain.memory import EpisodicStore

    media_step(seer)
    for i in range(5):
        seer.episodic.write(torch.randn(seer.cfg.model_dim), text=f"moment {i}", timestamp=float(i))
    seer.self_model.remember_self(kind="name", text="I was named Nova.")
    first = tmp_path / "before.pt"
    seer.save(first)
    before = torch.load(first, weights_only=False)
    cfg_before = dataclasses.replace(seer.cfg)
    probe = Brain(cfg_before)
    probe.load_state_dict(seer.model.state_dict())
    probe.feature_source = local(cfg_before)           # its hosts, serving the coarse grid
    store_before = EpisodicStore.load(first.with_suffix(".pt.episodes"))
    growth = ops.sharpen(seer)
    seer.self_model.remember_self(kind="growth", text=f"I grew: {growth.detail}.")
    second = tmp_path / "after.pt"
    seer.save(second)
    after = torch.load(second, weights_only=False)
    report = continuity.continuity(before, after, probe, seer.model, cfg_before, seer.cfg,
                                   store_before=store_before, store_after=seer.episodic)
    assert report.passed, continuity.lines(report)


# ------------------------------------------------------------------ refused
def test_it_refuses_past_the_budget_where_sight_is_not_borrowed_and_twice(seer):
    with pytest.raises(ops.Refused, match="does not fit"):
        ops.sharpen(seer, budget=measure(seer, cap_gb=1e-9))
    assert seer.cfg.vision_grid == 8 and not hasattr(seer.model.visual_cortex, "detail")
    assert "not borrowed" in ops.can_sharpen(dataclasses.replace(seer.cfg, senses="grown"))
    assert "fixes the vision pool" in ops.can_sharpen(dataclasses.replace(seer.cfg, vision_pool=4))
    at112 = dataclasses.replace(seer.cfg, image_size=112)       # 16x16 patches: grid 8 pool 2, 16 pool 1
    assert ops.can_sharpen(at112) is None
    ops.sharpen(seer)
    with pytest.raises(ops.Refused, match="grew once already"):
        ops.sharpen(seer)


def test_what_it_costs_is_four_times_the_tokens_and_features():
    from brain.config import Config, apply_preset
    from brain.hardware import GRID_16_FIT, grid_activation_bytes, scene_grid

    for preset in ("spark-donor", "spark-max"):
        cfg = apply_preset(Config(), preset)
        finer = dataclasses.replace(cfg, vision_grid=16, vision_grid_from=8)
        assert (scene_grid(cfg), scene_grid(finer)) == (8, 16)
        cost = ops.sight_cost(cfg, 64)
        width = frozen.feature_width(frozen.specs_for(cfg)["vision"])
        assert cost["parameters"] == cfg.model_dim
        assert cost["resident"] == pytest.approx(64 * 5 * 2 * cfg.video_frames * 192 * width)
        assert grid_activation_bytes(cfg, 64) == 0.0
        assert cost["activation"] == pytest.approx(grid_activation_bytes(finer, 64)) and cost["activation"] > 0
        assert all(GRID_16_FIT.values()), "measured, not left at zero"


# ------------------------------------------------------------------ the owner, the night
def test_the_owner_asks_for_sharper_sight_and_a_night_takes_it(seer, tmp_path, capsys):
    path = tmp_path / "life.pt"
    seer.save(path)
    budget = measure(seer)
    offer = owner.sight_offer(seer.cfg, budget)
    assert offer["able"] and (offer["grid"], offer["to"]) == (8, 16) and offer["gb"] > 0
    lines = owner.describe_plan(seer.cfg, budget, owner.shape_of(seer.cfg, budget), sight=offer)
    assert any(line.startswith("Sharper sight: its scene grid 8x8 -> 16x16") for line in lines)
    tight = measure(seer, cap_gb=1e-9)
    assert not owner.sight_offer(seer.cfg, tight)["able"], "offered only when the budget allows it"
    with pytest.raises(ops.Refused, match="not offered now"):
        owner.ask(path, seer.cfg, tight, memory_filling=False, sight=True)
    plan = owner.ask(path, seer.cfg, budget, memory_filling=False, sight=True)
    assert plan.target["grid"] == 16 and plan.status == "growing"
    recorded = []
    grown = owner.tonight(seer, path, stores=[seer.episodic], record=recorded.append, log=lambda *_: None)
    assert grown and grown[0].kind == "sharpen" and seer.cfg.vision_grid == 16
    assert recorded and recorded[0]["kind"] == "sharpen" and recorded[0]["by"] == "the owner"
    told = [e for e in seer.self_model.autobiography if getattr(e, "kind", "") == "growth"] \
        if hasattr(seer.self_model, "autobiography") else []
    if told:
        assert "its sight grew finer" in told[-1].text
    later = owner.OwnerPlan.load(owner.plan_path(path))
    assert later.done[0]["kind"] == "sharpen"


def test_the_growth_cli_shows_the_offer_and_asks_for_it(seer, tmp_path, capsys):
    from brain.growth import cli

    path = tmp_path / "life.pt"
    seer.save(path)
    assert cli.main(["grow", "--checkpoint", str(path), "--device", "cpu", "--plan", "--sight"]) == 0
    out = capsys.readouterr().out
    assert "Sharper sight: its scene grid 8x8 -> 16x16" in out and "nothing was changed" in out
    assert not owner.plan_path(path).exists()


# ------------------------------------------------------------------ across machines
def test_the_living_brain_takes_the_finer_grid_from_the_nights_checkpoint(seer, tmp_path):
    """With core shards the living brain takes the night's brain from its checkpoint
    (``lifecore.NightCore.living_takes``): its shape first — the grid among it — then
    every weight, and it then computes what the night's brain does."""
    from brain.regionparallel.lifecore import NightCore

    living = Brain(dataclasses.replace(seer.cfg)).eval()
    living.load_state_dict(seer.model.state_dict())
    living.feature_source = seer.sense_features
    ops.sharpen(seer)
    media_step(seer)
    path = tmp_path / "night.pt"
    assert seer.save(path)["saved"]
    grew = NightCore.living_takes(None, living, path, seer.cfg)
    assert "scene grid 16x16" in grew and living.visual_cortex.side == 16
    assert torch.equal(living.visual_cortex.detail, seer.model.visual_cortex.detail)
    video = frames(seer.cfg, seed=4)
    mine, theirs = encoded(living, seer.cfg, video), encoded(seer.model, seer.cfg, video)
    for key in KEYS:
        assert torch.allclose(mine[key], theirs[key], atol=1e-5), key
    # On one machine the morning's ``follow`` does the same.
    other = Brain(dataclasses.replace(seer.cfg, vision_grid=8, vision_grid_from=0)).eval()
    assert "scene grid 16x16" in ops.follow(other, seer.model, seer.cfg)


def test_which_spark_preset_can_afford_the_finer_grid():
    """The life's plan (``brain.hardware.life_plan``, the full vocabulary its teacher gives
    it): sight at 448 px costs the Spark nothing at the 8x8 grid (the day's frames wait on
    disk); a 16x16 grid fits ``spark-donor`` and not ``spark-max``."""
    from brain.config import Config, apply_overrides, apply_preset
    from brain.hardware import day_frames_gb, life_plan

    def plan(preset, *changes):
        cfg = apply_overrides(apply_preset(Config(), preset), ["tokenizer=hf:Qwen/Qwen3.5-27B", *changes])
        return life_plan(cfg)

    sharp, coarse = plan("spark-max"), plan("spark-max", "image_size=224")
    assert sharp["fits"] and abs(sharp["peak"][1] - coarse["peak"][1]) < 0.1
    assert day_frames_gb(apply_preset(Config(), "spark-max"), on_disk=False) == pytest.approx(12.04, abs=0.01)
    donor = plan("spark-donor", "vision_grid=16", "vision_grid_from=8")
    biggest = plan("spark-max", "vision_grid=16", "vision_grid_from=8")
    # (With the day learner counted, 3.4 GB in spark-donor's accelerated days: brain/day_learning.py.)
    assert donor["fits"] and donor["pipeline_fits"] and donor["margin_gb"] > 15
    assert not biggest["fits"] and biggest["peak"][0] in ("night", "infancy")
    assert biggest["phases"]["night"]["total"] > 128
