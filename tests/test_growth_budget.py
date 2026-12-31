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
    # The slow target's share counted on the brain itself, not the 71% a grown brain averages.
    mirrored = sum(p.numel() for p in trainer.target.parameters())
    assert budget.bytes_per_parameter == pytest.approx(
        B.bytes_per_parameter(trainer.optimizer_name, trainer.cfg.param_dtype,
                              mirrored / sum(p.numel() for p in trainer._trainable)))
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
    # A discrete card: a gigabyte of headroom; the episodic stores and the undo snapshots are
    # in the host's memory (the stores are made on the CPU, sleep.py copies a snapshot off
    # the card), so they cost the card nothing and are said in the notes.
    monkeypatch.setattr(B, "device_memory", lambda device: {
        "name": "a 32 GB card", "total": 32 * 2**30, "free": 30e9, "unified": False, "gpu": True})
    card = measure(trainer)
    assert card.headroom == pytest.approx(2**30) and not card.neighbours and card.slack == 0.0
    assert not any("snapshots" in name or "episodic" in name for name in card.resident)
    assert any("activations" in name for name in card.resident)
    assert any("undo snapshots" in note and "host's memory" in note for note in card.notes)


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


# ------------------------------------------------------------------ across machines
def _spark(monkeypatch, total: float):
    """This machine as a GPU of ``total`` bytes, whatever it is (the budget reads only these)."""
    monkeypatch.setattr(B, "device_memory", lambda device: {
        "name": "spark", "total": total, "free": None, "unified": False, "gpu": True})


def _core(tiny, shards, monkeypatch, cap_gb=None, layers_here: float = 3.5):
    """The machines' budget with this Spark holding room for about ``layers_here`` more
    layers of the tiny brain (three layers deep), and ``shards`` beside it."""
    import dataclasses

    tiny = dataclasses.replace(tiny, transformer_layers=3)
    _spark(monkeypatch, 40e9)
    roomy = measure_config(tiny, "cpu")
    _spark(monkeypatch, 40e9 - roomy.room + layers_here * roomy.layer_cost)
    shape: dict = {}
    alone = measure_config(tiny, "cpu", shape=shape)
    return alone, B.core_budget(alone, shards, shape["layers"], shape["hidden"], shape["dim"], cap_gb=cap_gb)


def test_the_budget_grows_when_a_shard_is_enrolled_and_shrinks_when_it_is_offline(tiny, monkeypatch):
    """A core shard that answers counts its own memory; one that does not is listed and not
    counted, so the machines' budget is what is really there tonight."""
    card = {"total": 32e9, "gpu": True, "unified": False}
    alone, here = _core(tiny, [], monkeypatch)
    _, with_shard = _core(tiny, [B.StageRoom.of("pc32", card, alone.optimizer)], monkeypatch)
    _, offline = _core(tiny, [B.StageRoom.of("pc32", {"total": 0.0}, alone.optimizer, online=False,
                                             why="it did not answer now")], monkeypatch)
    assert with_shard.layers_left > here.layers_left == offline.layers_left
    assert here.layers_left == alone.layers_left == 3      # no shard: one machine's figure
    assert with_shard.for_state > here.for_state == offline.for_state
    assert with_shard.bounds()[0] == 0 and len(with_shard.bounds()) == 3      # cut across both
    assert len(offline.bounds()) == 2                                          # this Spark alone
    text = "\n".join(offline.lines())
    assert "pc32: not counted (it did not answer now)" in text
    # A layer, and units in every layer, are read where they go.
    assert with_shard.allows(with_shard.per_layer)[0]
    assert with_shard.allows_shape(("widen", 64))[0]


def test_a_brain_that_fits_no_machine_here_is_refused_and_said_why(tiny, monkeypatch):
    alone, core = _core(tiny, [], monkeypatch, cap_gb=1e-6)
    able, why = core.fits(core.layers, core.hidden)
    assert not able and "your limit" in why
    able, why = core.fits(core.layers + 10_000, core.hidden)
    assert not able and "do not fit" in why


def test_the_day_on_the_spark_bounds_the_weights(tiny, monkeypatch):
    """By day the living brain runs whole on the Spark: more weights than its day holds are
    refused across machines too (inference across them by day is not built)."""
    alone, core = _core(tiny, [B.StageRoom.of("spark2", {"total": 128e9, "gpu": True, "unified": True},
                                              "AdamW8bit")], monkeypatch)
    core.day_room, core.day_bytes_per_parameter = 1e6, 6.3
    able, why = core.fits(core.layers + 50, core.hidden)
    assert not able and "by day" in why and "not built" in why


def test_a_second_spark_keeps_its_own_system_and_a_card_its_context():
    spark = B.StageRoom.of("spark2", {"total": 128e9, "gpu": True, "unified": True}, "AdamW8bit")
    card = B.StageRoom.of("pc32", {"total": 32 * 2**30, "gpu": True, "unified": False}, "AdamW8bit")
    assert spark.headroom == pytest.approx(18e9)           # its system, runtime and page cache
    assert card.headroom == pytest.approx(2**30)            # the CUDA context and slack
    assert spark.bytes_per_parameter == pytest.approx(B.grown_bytes_per_parameter("AdamW8bit"))


# ------------------------------------------------------------------ a PC's card (issues 3 and 4)
def test_a_brain_resident_on_a_pcs_card_counts_every_part_placed_on_that_card(trainer, monkeypatch, tmp_path):
    """docs/local-test-report.md, issues 3 and 4, on a PC whose card holds the brain and parts beside
    it. The life's container mounts its settings, but a card with memory of its own is never budgeted
    as the Spark's pool (the Spark's 21 GB is not subtracted from it). What the parts placed on that
    card take there is added up from the plan with fit's own figures and said in its life.env
    (``HBP_NEIGHBOURS_GB``), in place of a fixed 3.9 GB for the senses alone: the night's budget leaves
    them their room, and nothing for parts placed elsewhere."""
    from brain import placement as P

    sign = tmp_path / "life.env"
    sign.write_text("LIFE_ARGS='--preset small-donor'\n")
    card = {"name": "GeForce RTX 5080 Laptop", "total": 17.1e9, "free": 16e9, "unified": False, "gpu": True}
    assert not B.on_the_spark(card, sign) and B.on_the_spark(dict(card, unified=True), sign)
    plan = {"version": 1, "brain": {"machine": "pc", "mode": "resident", "card": "0", "image": "gpu"},
            "roles": {"senses": {"machine": "pc", "card": "0", "image": "gpu"},
                      "world": {"machine": "pc", "card": "0", "image": "gpu"},
                      "asr": {"machine": "pc", "card": "0", "image": "gpu"},
                      "people": {"machine": "pc", "card": "cpu"}, "teacher": None,
                      "advisor": {"machine": "pc", "card": "cpu", "threads": 6}},
            "shards": [], "preset": "small-donor"}
    beside = P.card_neighbours(plan, {"pc"})
    assert sorted(beside) == ["the senses' frozen encoders (or, by night, the teacher in their place)",
                              "the speech recogniser", "the world (Godot, medium quality)"]
    assert sum(beside.values()) == pytest.approx((3.95 + 2.72 + 6.0) * 1e9, rel=0.01)   # fit's 3.9, 2.7, 6.0
    env = P.life_memory_env(plan, {"pc"})
    assert env == {"HBP_NEIGHBOURS_GB": f"{sum(beside.values()) / 1e9:.1f}"}
    overlay = P.cards_overlay(plan, {"pc"}, "gpu")["services"]["life"]["environment"]
    assert "HBP_NEIGHBOURS_GB" not in overlay           # life.env's, not a fixed figure that would win over it
    monkeypatch.setattr(B, "CONTAINER_SIGN", sign)
    monkeypatch.setattr(B, "device_memory", lambda device: dict(card))
    monkeypatch.delenv("HBP_NEIGHBOURS_GB", raising=False)
    alone = measure(trainer)
    monkeypatch.setenv("HBP_NEIGHBOURS_GB", env["HBP_NEIGHBOURS_GB"])
    shared = measure(trainer)
    assert alone.headroom < 2e9 and not any("os" in k or "page cache" in k for k in alone.neighbours)
    assert alone.for_state - shared.for_state == pytest.approx(float(env["HBP_NEIGHBOURS_GB"]) * 1e9)
    # Parts elsewhere take nothing of it; a teacher by night in the senses' place counts the larger.
    elsewhere = dict(plan, roles={k: (dict(v, card="cpu") if v else v) for k, v in plan["roles"].items()})
    assert P.card_neighbours(elsewhere, {"pc"}) == {} and P.life_memory_env(elsewhere, {"pc"}) == {}
    by_night = dict(plan, roles=dict(plan["roles"], teacher={"machine": "pc", "card": "0", "night_only": True}))
    nights = P.card_neighbours(by_night, {"pc"})
    assert "the teacher's host" not in nights
    assert nights["the senses' frozen encoders (or, by night, the teacher in their place)"] > beside[
        "the senses' frozen encoders (or, by night, the teacher in their place)"]
