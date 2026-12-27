"""The presets against the machines they are for: counted on the meta device, nothing
downloaded (docs/hardware.md).

* every Spark preset's life fits the Spark's 128 GB with its headroom, by day and by night,
  on the optimizer state the code builds (and spark-donor without the 8-bit backend too);
* the card presets fit their cards; the two GPU PCs' plans fit theirs, and nothing
  borrowed runs on the Spark;
* what the plan is built from holds: the optimizer's bytes are the ones the code's optimizer
  keeps, the CPU meter counts what is alive, undo snapshots on disk restore exactly;
* fetching and ./hbp follow the plan: each GPU PC fetches and runs what its card serves.
"""

from __future__ import annotations

import dataclasses
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from brain import machines
from brain.config import PRESETS, Config, apply_preset
from brain.hardware import (
    DONOR_SHAPES, EIGHT_BIT_MOMENTS, TensorPeak, life_plan, optimizer_state_bytes, sized,
    training_memory,
)
from brain.teachers import choose_teacher, model_id

REPO = Path(__file__).resolve().parents[1]
SPARK = ("spark", "spark-donor", "spark-max")


def new_life(name: str, modalities: str = "text,hearing,vision,scene") -> Config:
    """The brain a new life with this preset makes (its teacher's vocabulary), with every
    sense and a body: the heaviest the life can be."""
    cfg = apply_preset(Config(), name)
    choice = choose_teacher(name, "auto")
    return dataclasses.replace(cfg, tokenizer=choice.tokenizer(), modalities=modalities)


@pytest.fixture(scope="module")
def plans():
    return {name: life_plan(new_life(name)) for name in SPARK}


# ------------------------------------------------------------------ the Spark
def test_the_spark_presets_count_what_their_notes_say(plans):
    # The self's cortex (docs/brain-anatomy.md): spark-donor's 16 layers more; spark-max's
    # 16 association layers shared evenly with it, so it grows less than spark-donor did.
    assert 4.9e9 < plans["spark-donor"]["trainable"] < 5.2e9
    assert 7.8e9 < plans["spark-max"]["trainable"] < 8.4e9
    assert plans["spark-max"]["trainable"] > 1.5 * plans["spark-donor"]["trainable"]
    assert plans["spark-max"]["model_dim"] == DONOR_SHAPES["4B"]["hidden"]


@pytest.mark.parametrize("name", SPARK)
def test_each_spark_preset_fits_the_spark_by_day_and_by_night(plans, name):
    plan = plans[name]
    assert plan["machine_gb"] == machines.SPARK_GB
    for phase, held in plan["phases"].items():
        parts = held["parts"]
        # The headroom is inside every phase, not on top of a full machine.
        for part, (gb, _) in machines.SPARK_HEADROOM.items():
            assert parts[part] == gb
        assert held["total"] <= machines.SPARK_GB, (name, phase, held["total"])
    assert plan["fits"] and plan["margin_gb"] >= 0.0
    assert plan["pipeline_fits"]


def test_the_night_holds_the_living_brain_beside_its_trainer(plans):
    plan = plans["spark-max"]
    night = plan["phases"]["night"]["parts"]
    weights = plan["trainable"] * 2 / 1e9
    assert night["living brain"] == pytest.approx(weights)
    assert night["training state"] > 3 * weights
    assert "gate container (limit)" in plan["phases"]["night, self-change"]["parts"]
    assert night["undo snapshots"] == 0.0                 # on disk where memory is unified
    held = life_plan(new_life("spark-max"), snapshots="memory")
    assert not held["fits"]       # two nested snapshots in memory would not fit beside it


def test_without_the_8bit_optimizer_spark_donor_still_fits_and_spark_max_does_not():
    assert life_plan(new_life("spark-donor"), eight_bit=False)["fits"]
    bare = life_plan(new_life("spark-max"), eight_bit=False)
    # Its night and its infancy (where the day learner learns as by day) are both past the Spark.
    assert not bare["fits"] and bare["peak"][0].startswith(("night", "infancy"))
    assert bare["phases"]["night"]["total"] > 128 and bare["phases"]["infancy"]["total"] > 128


def test_the_card_presets_fit_their_cards():
    for name in ("16gb", "24gb", "32gb"):
        cfg = apply_preset(Config(), name)
        assert training_memory(cfg, PRESETS[name]["batch_size"])["total_gb"] < 0.9 * float(name[:-2])


def test_nothing_borrowed_runs_on_the_spark():
    for name in SPARK:
        cfg = apply_preset(Config(), name)
        assert cfg.senses == "pretrained"                    # the encoders on the hosts
        assert choose_teacher(name, "auto").name.startswith("remote:")
    assert apply_preset(Config(), "spark-max").vision_encoder == machines.GPU_PCS["32gb"]["vision"]
    assert model_id(choose_teacher("spark-max", "auto").name) == machines.GPU_PCS["32gb"]["teacher"]


def test_a_donor_not_here_is_counted_by_its_recorded_shape():
    cfg = apply_preset(Config(), "spark-max")
    cfg = dataclasses.replace(cfg, tokenizer="hf:Qwen/Qwen3.5-27B", model_dim=2048)
    with sized(cfg) as (counted, notes):
        assert counted.model_dim == 2560 and counted.donor_shape
        assert any("its published shape" in note for note in notes)     # checked against config.json
    assert cfg.donor_shape == ""                     # the caller's config is not touched


# ------------------------------------------------------------------ the GPU PCs
@pytest.mark.parametrize("card", ("32gb", "16gb"))
def test_each_gpu_pc_holds_what_it_serves(card):
    fits, need, usable = machines.card_fits(card)
    assert fits, (card, need, usable)
    assert usable == pytest.approx(machines.GPU_PCS[card]["memory_gb"] * (1 - machines.CARD_HEADROOM))


def test_the_32gb_pc_takes_the_bigger_teacher_and_senses():
    plan = machines.GPU_PCS["32gb"]
    assert plan["hosts"] == ("features", "teacher")
    assert machines.TEACHERS[plan["teacher"]]["parameters"] > machines.TEACHERS["Qwen/Qwen3.5-9B"]["parameters"]
    assert machines.FROZEN[plan["vision"]]["parameters"] > machines.FROZEN["facebook/dinov2-base"]["parameters"]
    # The planner gives a card the largest teacher that fits beside what else it holds, with its
    # headroom: counted from the 27B's published shape (~20.6 GB in 4-bit with a request), even the
    # largest DINOv2 leaves it room; a card with less beside gets a smaller teacher.
    giant = dict(plan, vision="facebook/dinov2-giant")
    machines.GPU_PCS["_giant"] = giant
    machines.GPU_PCS["_small"] = dict(plan, memory_gb=24.0)
    try:
        assert machines.card_teacher("_giant") == "Qwen/Qwen3.5-27B" and machines.card_fits("_giant")[0]
        assert machines.card_teacher("_small") == "Qwen/Qwen3.5-9B" and machines.card_fits("_small")[0]
    finally:
        del machines.GPU_PCS["_giant"], machines.GPU_PCS["_small"]
    assert machines.teacher_args("32gb") == "--gpu --models Qwen/Qwen3.5-27B --cpu 0.5"


def test_the_16gb_pc_is_the_world_and_the_recogniser():
    plan = machines.GPU_PCS["16gb"]
    assert plan["hosts"] == ("asr",) and plan["world"]
    assert machines.asr_args("16gb") == "--model openai/whisper-large-v3"
    assert machines.card_for(16.0) == "16gb" and machines.card_for(31.8) == "32gb"


def test_the_senses_width_follows_the_larger_encoder():
    from brain.regions.frozen import feature_width, specs_for

    specs = specs_for(apply_preset(Config(), "spark-max"))
    assert feature_width(specs["vision"]) == machines.FROZEN["facebook/dinov2-large"]["width"]


# ------------------------------------------------------------------ what it is built from
def test_the_fallback_optimizer_keeps_moments_in_the_weights_dtype():
    from brain.optim import build_optimizer

    model = torch.nn.Linear(256, 256).to(torch.bfloat16)
    optimizer, name = build_optimizer(model.parameters(), 1e-3, 0.0, prefer_8bit=False)
    model(torch.randn(2, 256, dtype=torch.bfloat16)).float().sum().backward()
    optimizer.step()
    moments = sum(t.numel() * t.element_size() for state in optimizer.state.values()
                  for key, t in state.items() if key != "step")
    count = sum(p.numel() for p in model.parameters())
    assert moments / count == pytest.approx(4.0)
    assert optimizer_state_bytes(False, "bf16", 0.0) == pytest.approx(2 + 2 + 4)
    assert optimizer_state_bytes(True, "bf16", 0.0) == pytest.approx(4 + EIGHT_BIT_MOMENTS)


def test_the_cpu_meter_counts_what_is_alive():
    weight = torch.randn(512, 512, requires_grad=True)
    with TensorPeak() as meter:
        hidden = weight @ weight                         # 1 MiB, kept for the backward
        out = hidden.relu()                              # 1 MiB
        del hidden
        out.sum().backward()
    assert meter.forward >= 2 * 2 ** 20
    assert meter.peak >= meter.forward
    assert meter.forward < 3 * 2 ** 20


def test_an_undo_snapshot_on_disk_puts_back_exactly_and_leaves_nothing(tmp_path):
    from brain.agency.sleep import _Snapshot
    from test_embodiment import tiny, trainer_for

    trainer = trainer_for(tiny())
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    snapshot = _Snapshot(trainer, folder=tmp_path)
    assert snapshot.model is None and snapshot.file.exists()
    with torch.no_grad():
        for parameter in trainer.model.parameters():
            parameter.add_(1.0)
    snapshot.restore(trainer)
    after = trainer.model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    file = snapshot.file
    del snapshot
    assert not file.exists()


def test_snapshots_stay_in_memory_off_a_unified_machine(monkeypatch):
    from brain.agency import sleep

    monkeypatch.delenv(sleep.SNAPSHOT_DIR_ENV, raising=False)
    assert sleep.snapshot_folder(type("T", (), {"device": torch.device("cpu")})()) is None
    monkeypatch.setenv(sleep.SNAPSHOT_DIR_ENV, "/somewhere")
    assert sleep.snapshot_folder(object()) == Path("/somewhere")


# ------------------------------------------------------------------ fetching and ./hbp
def _script(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


def test_each_gpu_pc_fetches_what_its_card_serves():
    fetch = _script("fetch_models_sizing", REPO / "scripts" / "fetch_models.py")
    big = {name for name, _, _ in fetch.plan(["features", "teacher"], "spark-max")}
    assert big == {"facebook/dinov2-large", "openai/whisper-large-v3-turbo",
                   "microsoft/wavlm-base-plus-sv", "Qwen/Qwen3.5-27B"}
    small = fetch.plan(["asr"], "spark-max", asr="openai/whisper-large-v3")
    assert [name for name, _, _ in small] == ["openai/whisper-large-v3"]
    spark = {name: what for name, what, _ in fetch.plan("spark", "spark-max")}
    assert spark == {"Qwen/Qwen3.5-27B": "tokenizer", "Qwen/Qwen3.5-4B-Base": "whole"}


def test_hbp_gives_each_gpu_pc_its_hosts():
    hbp = _script("hbp_sizing", REPO / "hbp")
    cfg = hbp.defaults()
    cfg["nets"] = hbp.choose_nets([])
    cfg["variant"] = "gpu"
    cfg["roles"] = ["gpu"]
    cfg["gpu"].update(card="32gb", features_join="CODE", teacher_join="CODE")
    assert hbp.role_profiles(cfg) == ["features", "teacher"]           # no recogniser here
    env = hbp.compose_env(cfg, Path("/x"))
    assert "Qwen/Qwen3.5-27B" in env["HBP_TEACHER_ARGS"]
    cfg["roles"] = ["world", "gpu"]
    cfg["gpu"].update(card="16gb")
    assert hbp.role_profiles(cfg) == ["world", "gpu"]                  # the world and its ASR
    assert "--asr http://asr:8300/v1" in hbp.world_args(cfg)
    assert hbp.compose_env(cfg, Path("/x"))["HBP_ASR_ARGS"] == "--model openai/whisper-large-v3"
    cfg["gpu"].update(card="", hosts="")                              # as before: all three
    assert hbp.role_profiles(cfg) == ["world", "gpu", "features", "teacher"]


def _unified(monkeypatch, eight_bit: bool = True):
    from brain import hardware

    monkeypatch.setattr(hardware, "probe", lambda index=0: hardware.Machine(
        name="GB10", total_gb=128e9 / 2 ** 30, unified=True, cores=20))
    monkeypatch.setattr(hardware, "eight_bit_available",
                        lambda: (eight_bit, "bitsandbytes" if eight_bit else ""))


@pytest.mark.parametrize("eight_bit", (True, False))
def test_the_sparks_check_holds_it_to_the_plan(monkeypatch, eight_bit):
    sys.path.insert(0, str(REPO))
    import system_check
    from types import SimpleNamespace

    _unified(monkeypatch, eight_bit)
    monkeypatch.setattr(system_check, "machine_memory_gb", lambda: 128.0)
    cfg = system_check.plan_config(SimpleNamespace(plan="spark-max", set=["modalities=text,hearing,scene"]))
    assert cfg.tokenizer == "hf:Qwen/Qwen3.5-27B" and "vision" not in cfg.modalities
    checklist = system_check.Checklist()
    system_check.check_memory(checklist, cfg, 4, gate_gb=system_check._gigabytes("16g"))
    check = checklist.checks[-1]
    assert check.name == "memory budget" and "peak" in check.detail
    assert check.state == (system_check.OK if eight_bit else system_check.FAIL), check.detail


def test_preflight_shows_the_lifes_plan_and_no_card_preset_on_the_spark(monkeypatch, capsys):
    preflight = _script("preflight_sizing", REPO / "scripts" / "preflight.py")
    _unified(monkeypatch)
    report = preflight.Report()
    preflight.check_preset(report, 119.2, "spark-max", preflight.configured("spark-max", None))
    assert not [row for row in report.rows if row[1] == "preset" and "32gb" in row[2]]
    preflight.check_plan(report, preflight.planned("spark-max", None), "spark-max")
    rows = {row[1]: row for row in report.rows}
    assert rows["memory plan"][0] == preflight.OK and "night" in capsys.readouterr().out
    assert rows["without 8-bit"][0] == preflight.WARN
