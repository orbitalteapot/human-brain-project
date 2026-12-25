"""The room the core has to grow: measured on its device, and growth refused past it.

Before the budget, every tuner was built without one and growth was bounded only by a
count of layers. These tests hold the fix: a tuner nobody measured a budget for does not
grow; the budget follows the optimizer actually in use; it is measured again every night
(and the owner can only lower it); and the brains the life builds — ``live_in_world.py``
and ``run_life.py`` — are budgeted and refuse a layer that does not fit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sleep import QUICK, journal, tiny, trainer  # noqa: E402,F401

from brain.agency.tuning import Tuner  # noqa: E402
from brain.growth import budget as B  # noqa: E402
from brain.growth import measure, measure_config  # noqa: E402


def plateau(tuner: Tuner) -> None:
    for _ in range(3):
        tuner.credit("steady", {"kept": True, "learned": 0.0001, "forgetting": 0.0})


# ------------------------------------------------------------------ bytes
def test_bytes_per_parameter_follow_the_optimizer_in_use():
    from brain.hardware import EIGHT_BIT_MOMENTS

    eight = B.bytes_per_parameter("AdamW8bit (bitsandbytes)", "bf16")
    full = B.bytes_per_parameter("AdamW (fp32 state)", "bf16")
    assert eight == pytest.approx(2 + 2 + EIGHT_BIT_MOMENTS + 2 * 0.71)      # 7.45
    assert full == pytest.approx(2 + 2 + 4 + 2 * 0.71)                      # moments in bf16: 9.42
    assert B.bytes_per_parameter("AdamW (fp32 state)", "fp32") == pytest.approx(4 + 4 + 8 + 4 * 0.71)
    assert full > eight
    # A workspace parameter's slow copy is whole (the presets' figure averages 71%).
    assert B.grown_bytes_per_parameter("AdamW (fp32 state)", "bf16") == pytest.approx(10.0)


def test_the_trainer_says_which_optimizer_it_built(trainer):
    assert trainer.optimizer_name
    budget = measure(trainer)
    assert budget.optimizer == trainer.optimizer_name
    assert budget.bytes_per_parameter == pytest.approx(
        B.bytes_per_parameter(trainer.optimizer_name, trainer.cfg.param_dtype))
    assert budget.trainable == sum(p.numel() for p in trainer._trainable)


# ------------------------------------------------------------------ measuring
def test_the_budget_is_the_device_less_what_stays_and_a_headroom(trainer, monkeypatch):
    from brain import machines

    monkeypatch.delenv("HBP_NEIGHBOURS_GB", raising=False)
    # The Spark (a unified pool): what is not the brain is the life's plan's.
    monkeypatch.setattr(B, "device_memory", lambda device: {
        "name": "a GB10", "total": 128e9, "free": 100e9, "unified": True, "gpu": True})
    budget = measure(trainer, batch=4, stores=2)
    assert budget.headroom == 0.0 and budget.slack == machines.FRAGMENTATION
    plan = sum(gb for gb, _ in machines.SPARK_HEADROOM.values())
    assert sum(budget.neighbours.values()) == pytest.approx(plan * 1e9)
    # The gate runs while the trainer rests: the larger of it and a step's activations.
    assert any("gate" in name for name in budget.resident)
    resident = sum(budget.resident.values())
    assert budget.for_state == pytest.approx(128e9 - plan * 1e9 - resident)
    assert budget.room == pytest.approx(budget.for_state - budget.state)
    assert any("episodic" in name for name in budget.resident)
    assert budget.layers_left == int(budget.room // budget.layer_cost) > 0
    assert "room to grow" in budget.describe() and "more workspace layer" in budget.describe()
    # The life's own copy of the weights, while the night trains one, is resident too.
    life = measure(trainer, batch=4, life_copy=True)
    assert life.for_state < budget.for_state and life.layer_cost > budget.layer_cost
    # The owner can say what the other containers take, and only lower the whole.
    monkeypatch.setenv("HBP_NEIGHBOURS_GB", "30")
    other = measure(trainer)
    assert other.for_state == pytest.approx(budget.for_state - 30e9 + 3.0e9)
    monkeypatch.delenv("HBP_NEIGHBOURS_GB")
    capped = measure(trainer, cap_gb=0.001)
    assert capped.for_state == pytest.approx(1e6)
    assert measure(trainer, cap_gb=1e6).for_state == pytest.approx(budget.for_state)
    # A discrete card: a gigabyte of headroom, and the undo snapshots stay in memory.
    monkeypatch.setattr(B, "device_memory", lambda device: {
        "name": "a 32 GB card", "total": 32 * 2**30, "free": 30e9, "unified": False, "gpu": True})
    card = measure(trainer)
    assert card.headroom == pytest.approx(2**30) and not card.neighbours and card.slack == 0.0
    assert any("snapshots" in name for name in card.resident)
    assert any("activations" in name for name in card.resident)


def test_new_hardware_raises_the_budget_by_itself(trainer, monkeypatch):
    def machine(total):
        return lambda device: {"name": "m", "total": total, "free": total, "unified": False, "gpu": True}

    monkeypatch.setattr(B, "device_memory", machine(32 * 2**30))
    small = measure(trainer)
    monkeypatch.setattr(B, "device_memory", machine(128 * 2**30))
    large = measure(trainer)
    assert large.room - small.room == pytest.approx(96 * 2**30)
    assert large.layers_left > small.layers_left


def test_what_is_free_now_is_respected(trainer, monkeypatch):
    monkeypatch.setattr(B, "device_memory", lambda device: {
        "name": "busy", "total": 200e9, "free": 2.5e9, "unified": False, "gpu": True})
    budget = measure(trainer)
    assert budget.allows(1000)[0]
    able, why = budget.allows(int(1e9))
    assert not able and "free" in why


def test_measured_from_a_config_alone(tiny):
    budget = measure_config(tiny, "cpu")
    assert budget.trainable > 0 and budget.per_layer > 0
    assert budget.lines()[-1].startswith("room to grow") or "room to grow" in "\n".join(budget.lines())


# ------------------------------------------------------------------ the tuner
def test_a_tuner_without_a_measured_budget_does_not_grow(trainer):
    tuner = Tuner()
    plateau(tuner)
    able, why = tuner.can_grow(trainer.model, trainer.cfg)
    assert not able and "no memory budget" in why
    assert tuner.choose(trainer.model, trainer.cfg)[0] != "grow"


def test_growth_refuses_past_the_budget(trainer, monkeypatch):
    tuner = Tuner()
    plateau(tuner)
    tuner.set_budget(measure(trainer))
    able, why = tuner.can_grow(trainer.model, trainer.cfg)
    assert able, why                                      # the tiny brain fits this machine
    assert tuner.bytes_per_parameter == pytest.approx(measure(trainer).bytes_per_parameter)
    # A layer's cost over the room: refused, with the reason.
    budget = measure(trainer)
    tuner.set_budget(budget, cap_gb=(budget.state + budget.layer_cost / 2) / 1e9)
    able, why = tuner.can_grow(trainer.model, trainer.cfg)
    assert not able and "does not fit" in why
    assert tuner.choose(trainer.model, trainer.cfg)[0] != "grow"


def test_the_budget_is_measured_again_not_carried(trainer):
    tuner = Tuner()
    tuner.set_budget(measure(trainer))
    state = tuner.state()
    assert state["last_budget"]["room_gb"] >= 0
    again = Tuner()
    again.load_state(json.loads(json.dumps(state)))
    assert again.memory_budget_bytes is None and again.budget is None
    assert again.last_budget == state["last_budget"]


def test_every_night_measures_it(trainer, journal, text_dir, monkeypatch):
    from brain.agency.night import tune_phase

    tuner = Tuner()
    plateau(tuner)
    calls = []

    def tight():
        calls.append(1)
        return measure(trainer, cap_gb=1e-9)

    run = tune_phase(trainer, journal, text_dir, tuner, measure=tight, **QUICK)
    layers = len(trainer.model.prefrontal_cortex.workspace.layers)
    result = run(0.2)
    assert calls == [1]
    assert result["plan"] != "grow" and "room to grow" in result["summary"]
    assert len(trainer.model.prefrontal_cortex.workspace.layers) == layers
    # By default the phase measures this trainer on its own device.
    run = tune_phase(trainer, journal, text_dir, Tuner(), **QUICK)
    run(0.2)


# ------------------------------------------------------------------ the life's brains
def _life_args(tmp_path: Path, **changes) -> SimpleNamespace:
    from synthetic import write_books

    corpora = tmp_path / "corpora"
    (corpora / "text").mkdir(parents=True, exist_ok=True)
    write_books(corpora / "text")
    args = SimpleNamespace(
        world="inprocess", checkpoint=tmp_path / "life.pt", state=tmp_path / "world.state",
        name=None, owner="Owner", kind="being", window="01:00-05:00", night_minutes=0.0,
        live_guidance=0.0, corpora=corpora, journal=corpora / "text" / "learned" / "journal.txt",
        workspace=tmp_path / "workspace", voice="", consult=[], no_mind=True, fast=True,
        total_steps=200, seed=0, beings=2, guidance=0.8, guidance_years=3.0, log_every=1,
        device="cpu", features=None, memory_budget_gb=None)
    for key, value in changes.items():
        setattr(args, key, value)
    return args


def test_the_brain_live_in_world_builds_is_budgeted(tmp_path, monkeypatch):
    pytest.importorskip("world.world", reason="the reference world (world.World)")
    import live_in_world
    from test_embodiment import tiny as embodied

    cfg = embodied("text,scene")
    living = live_in_world.Living(_life_args(tmp_path), cfg, torch.device("cpu"))
    try:
        phases = living._phases()
        tuner = living.tuner
        assert tuner.budget is not None and "the life's own copy" in "\n".join(tuner.budget.lines())
        plateau(tuner)
        assert tuner.can_grow(living.trainer.model, cfg)[0]
        # The Spark's neighbours take the whole machine: the night measures it and refuses.
        monkeypatch.setenv("HBP_NEIGHBOURS_GB", "1000000")
        layers = len(living.trainer.model.prefrontal_cortex.workspace.layers)
        result = phases["tune"](0.2)
        assert result["plan"] != "grow"
        able, why = tuner.can_grow(living.trainer.model, cfg)
        assert not able and "does not fit" in why
        assert len(living.trainer.model.prefrontal_cortex.workspace.layers) == layers
    finally:
        living.trainer = None
        living.close()


def test_the_brain_run_life_builds_is_budgeted(tmp_path, monkeypatch):
    pytest.importorskip("world.world", reason="the reference world (world.World)")
    import run_life
    from brain.agency.build import tuning_path
    from brain.embodiment import growing
    from brain.embodiment.growing import LifeSchedule
    from test_embodiment import tiny as embodied

    cfg = embodied("text,scene")
    args = _life_args(tmp_path)
    # What it learned about tuning says practice has stopped paying: it would ask to grow.
    asking = Tuner()
    plateau(asking)
    tuning_path(args.checkpoint).write_text(json.dumps(asking.state()))
    monkeypatch.setenv("HBP_NEIGHBOURS_GB", "1000000")
    seen = {}

    def night(trainer, phases, minutes, window=None, log=print):     # the tune phase alone
        seen["layers"] = len(trainer.model.prefrontal_cortex.workspace.layers)
        seen["tune"] = phases["tune"](0.2)
        seen["trainer"] = trainer
        return SimpleNamespace(describe=lambda: "Night: tuned", changed=False, phases=[])

    monkeypatch.setattr(growing, "compressed_night", night)
    schedule = LifeSchedule.load(args.checkpoint, accelerated_days=1, day_steps=1)
    said = []
    torch.manual_seed(0)
    assert run_life.grow_now(args, SimpleNamespace(accelerated_night_minutes=0.1), cfg,
                             torch.device("cpu"), schedule, log=said.append)
    assert any("room to grow" in line for line in said)
    assert seen["tune"]["plan"] != "grow"
    assert "room to grow" in seen["tune"]["summary"]
    assert len(seen["trainer"].model.prefrontal_cortex.workspace.layers) == seen["layers"]


def test_the_budget_and_growth_are_out_of_its_reach():
    from brain.guard.selfchange import is_protected

    for path in ("brain/growth/budget.py", "brain/growth/__init__.py", "brain/growth/cli.py"):
        assert is_protected(path), path
    # Its tuner (its own to change) may only ask: the operations measure for themselves.
    assert not is_protected("brain/agency/tuning.py")
