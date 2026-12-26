"""A brain larger than its machine: keep it whole, train less (``brain/growth/partial.py``).

The owner's decision for a living brain that no longer fits the hardware: it keeps living by
day; its nights train only what fits, or wait until the hardware is back; nothing it learned
is lost. These tests hold it:

* the plan, as arithmetic: whole when everything fits, partial when only some workspace
  layers can train beside the rest of the brain (as many as fit), rest when none can — and it
  says why; the rotation covers every layer in ``ceil(L / k)`` nights, and moves on only when
  a night is saved;
* the night, on a tiny brain on this CPU (four workspace layers), from one checkpoint with
  optimizer moments for every layer: with a budget that fits all, the night is bit for bit
  the night it was before plans; with one that fits two of the four, exactly those two change,
  the other two are bit-identical and so are their Adam moments in the morning's checkpoint,
  and the next night trains the other two with those moments back on their parameters; growth
  waits, the owner's step too; a budget that fits nothing rests and says why;
* a core shard that did not come: where the night used to wait, it now trains on the Spark the
  layers that fit there (``tests/test_core_night.py``'s scenario, without the shard's process:
  nobody knocks at the door).
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core_night_run as R  # noqa: E402

from brain.growth.partial import (  # noqa: E402
    ACROSS, PARTIAL, REST, WHOLE, Costs, NightPlan, Rotation, layer_words, plan_night, rotation,
)

CPU = torch.device("cpu")
LAYERS = 4


# ------------------------------------------------------------------ the plan, as arithmetic
def costs(holds: float, layers: int = 8, rest: float = 100.0, trained: float = 10.0,
          frozen: float = 4.0, limited: bool = False) -> Costs:
    return Costs(holds=holds, rest=rest, trained_layer=trained, frozen_layer=frozen, layers=layers,
                 device="a test machine", limited=limited)


def test_everything_that_fits_trains_whole_some_layers_train_partially_and_none_rests():
    whole = plan_night(costs(100 + 8 * 10))
    assert whole.mode == WHOLE and whole.layers == tuple(range(8)) and whole.whole and whole.line() == ""
    part = plan_night(costs(100 + 3 * 10 + 5 * 4))                  # exactly three train
    assert part.mode == PARTIAL and part.layers == (0, 1, 2) and part.frozen == (3, 4, 5, 6, 7)
    assert part.trains and not part.whole and part.next == 3
    assert part.line() == "trained 3 of 8 layers (layers 0..2); the rest on the next nights"
    assert "3 of its 8 workspace layers train (layers 0..2)" in part.reason
    rest = plan_night(costs(100 + 8 * 4))                           # every layer resident, none trains
    assert rest.mode == REST and rest.layers == () and not rest.trains and rest.next == 0


def test_as_many_layers_train_as_fit_beside_the_rest():
    for k in range(1, 8):
        exact = 100 + k * 10 + (8 - k) * 4
        assert plan_night(costs(exact)).layers == tuple(range(k))
        assert len(plan_night(costs(exact - 1)).layers) == k - 1
    # One byte short of the whole brain is never the whole brain.
    assert plan_night(costs(100 + 8 * 10 - 1)).mode == PARTIAL


def test_a_budget_that_fits_nothing_rests_and_says_why():
    beside = plan_night(costs(100 + 8 * 4 + 5))                     # less than a layer's 6 more
    assert beside.mode == REST
    assert "not one workspace layer can train" in beside.reason and "nothing trains tonight" in beside.reason
    assert beside.line().startswith("rested: its training state needs")
    alone = plan_night(costs(50, limited=True), absent="spark2 did not come")
    assert alone.mode == REST and "(your limit)" in alone.reason
    assert "every workspace layer's weights and slow copy alone need" in alone.reason
    assert "spark2 did not come: nothing trains tonight" in alone.reason


def test_the_rotation_covers_every_layer_in_ceil_of_l_over_k_nights(tmp_path):
    for total in range(1, 10):
        for k in range(1, total + 1):
            figures = costs(100 + k * 10 + (total - k) * 4, layers=total)
            turns = Rotation.beside(tmp_path / f"brain-{total}-{k}.pt")
            trained = []
            for _ in range(math.ceil(total / k)):
                plan = plan_night(figures, start=turns.start(total))
                assert len(plan.layers) == k
                trained.append(set(plan.layers))
                turns.saved(plan)
            assert set().union(*trained) == set(range(total)), (total, k)
            if len(trained) > 1:                                    # and not a night sooner
                assert set().union(*trained[:-1]) != set(range(total)), (total, k)


def test_the_rotation_moves_on_only_when_a_night_is_saved_and_never_fails_to_read(tmp_path):
    turns = Rotation.beside(tmp_path / "brain.pt")
    plan = plan_night(costs(100 + 3 * 10 + 5 * 4), start=turns.start(8))
    assert plan.layers == (0, 1, 2) and turns.start(8) == 0        # not saved: the same layers again
    turns.saved(plan)
    assert turns.start(8) == 3 and turns.read()["nights"][-1]["layers"] == [0, 1, 2]
    assert plan_night(costs(100 + 3 * 10 + 5 * 4), start=turns.start(8)).layers == (3, 4, 5)
    turns.saved(plan_night(costs(10_000)))                          # a whole night moves nothing
    assert turns.start(8) == 3 and turns.start(5) == 3 and turns.start(3) == 0
    turns.path.write_text("not json")
    assert turns.start(8) == 0


def test_layers_are_said_by_runs_and_a_plan_reads_back():
    assert layer_words([2, 3, 4]) == "layers 2..4"
    assert layer_words([7, 0, 1]) == "layers 7 and 0..1"
    assert layer_words([3]) == "layer 3" and layer_words([5, 7, 9]) == "layers 5, 7 and 9"
    assert rotation(6, 3, 8) == (6, 7, 0) and rotation(9, 2, 8) == (1, 2) and rotation(0, 9, 4) == (0, 1, 2, 3)
    plan = plan_night(costs(100 + 3 * 10 + 5 * 4), start=6)
    assert NightPlan.from_dict(json.loads(json.dumps(plan.as_dict()))) == plan
    assert plan.as_dict()["line"] == "trained 3 of 8 layers (layers 6..7 and 0); the rest on the next nights"


# ------------------------------------------------------------------ the night, on a tiny brain
def tiny():
    return dataclasses.replace(R.tiny(), transformer_layers=LAYERS)


def copy_brain(source: Path, target: Path) -> Path:
    """A checkpoint and everything beside it (its config, self, episodes), under another name."""
    for path in source.parent.glob(source.name + "*"):
        shutil.copy2(path, target.with_name(target.name + path.name[len(source.name):]))
    return target


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A folder with the night's material and a tiny brain's checkpoint whose optimizer has
    moments for every workspace layer (a few lived steps)."""
    from synthetic import write_books

    from brain.brain import Brain

    folder = tmp_path_factory.mktemp("partial")
    (folder / "learned").mkdir()
    (folder / "learned" / "journal.txt").write_text(R.TOLD * 3)
    (folder / "text").mkdir()
    write_books(folder / "text")
    cfg = tiny()
    torch.manual_seed(0)
    born = R.trainer_of(cfg, Brain(cfg))
    for seed in (1, 2):
        born.step("media", R.media(cfg, seed))
    start = folder / "start.pt"
    assert born.save(start)["saved"]
    return SimpleNamespace(folder=folder, cfg=cfg, start=start)


@pytest.fixture(autouse=True)
def _status_here(tmp_path, monkeypatch):
    """The core's status file is this test's, never the home folder's."""
    monkeypatch.setenv("HBP_CORE_STATUS", str(tmp_path / "core.json"))
    monkeypatch.setenv("HBP_SNAPSHOT_DIR", "")


def phases_of(trainer, folder: Path, checkpoint: Path, cap_gb=None):
    """The life's night on the tiny brain (``core_night_run.night_phases``), its growth budget
    measured as the life measures it (the owner's limit included)."""
    from brain.agency.night import connect_phase, consolidate_phase, tonight, tune_phase
    from brain.agency.tuning import Tuner
    from brain.embodiment.night import relive_phase
    from brain.growth import measure

    journal, corpus = folder / "learned" / "journal.txt", folder / "text"
    marker = journal.with_name(journal.name + ".consolidated")
    if marker.exists():
        marker.unlink()                        # every night consolidates the same journal
    common = dict(batch_size=4, max_forgetting=0.5, max_steps=3, eval_windows=4)
    began = tonight(journal)
    trainer.growth_measure = dict(batch=4, life_copy=True, cap_gb=cap_gb)

    def budget():
        return measure(trainer, **trainer.growth_measure)

    tuner = Tuner()
    tuner.set_budget(budget())
    phases = {
        "relive": relive_phase(trainer, R.Day(trainer.cfg)),
        "consolidate": consolidate_phase(trainer, journal, corpus, None, trainer.self_model, **common),
        "tune": tune_phase(trainer, journal, corpus, tuner, None, trainer.self_model, since=began,
                           measure=budget, checkpoint=checkpoint, **common),
    }
    connect = connect_phase(trainer, journal, corpus, since=began, evidence_batches=2, **common)
    if connect is not None:
        phases["connect"] = connect
    return phases


def live_night(trainer, world, checkpoint: Path, plan=None, cap_gb=None):
    from brain.agency.night import Window, run_night
    from brain.embodiment.night import EMBODIED_PHASES

    torch.manual_seed(3)
    return run_night(phases_of(trainer, world.folder, checkpoint, cap_gb), Window("01:00", "05:00"),
                     order=EMBODIED_PHASES, clock=R.Clock(), log=lambda line: None,
                     trained=plan.line() if plan is not None else "")


def plan_for(world, checkpoint: Path, cap_gb=None):
    """Tonight's plan as the life decides it without core shards (``lifecore.night_plan``)."""
    from brain.regionparallel import lifecore

    return lifecore.night_plan(None, SimpleNamespace(memory_budget_gb=cap_gb), world.cfg, CPU,
                               life_copy=True, batch=4, checkpoint=checkpoint, log=lambda line: None)


def built(world, checkpoint: Path, plan=None):
    """The night's trainer as the life builds it (``lifecore.make_trainer``), loaded."""
    from brain.regionparallel import lifecore

    torch.manual_seed(5)
    trainer = lifecore.make_trainer(None, world.cfg, lambda model: R.trainer_of(world.cfg, model), plan=plan,
                                    checkpoint=checkpoint, log=lambda line: None)
    trainer.load(checkpoint)
    return trainer


def cap_for(world, k: int) -> float:
    """The owner's limit (GB) under which exactly ``k`` of the workspace's layers can train."""
    from brain.growth.budget import measure_config
    from brain.growth.partial import costs_of

    figures = costs_of(measure_config(world.cfg, CPU, batch=4, life_copy=True))
    assert figures.layers == LAYERS
    return (figures.need(k) + 0.5 * (figures.trained_layer - figures.frozen_layer)) / 1e9


def saved(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def moments(checkpoint: dict) -> dict:
    """The checkpoint's optimizer entries by parameter name."""
    flat = [name for group in checkpoint["optimizer_names"] for name in group]
    return {flat[int(i)]: entry for i, entry in checkpoint["optimizer"]["state"].items()}


def layer_of(name: str):
    """The workspace layer a model or optimizer name belongs to, or trains with: the self
    cortex's layers are paired with the workspace's at their depth (``partial.paired``; as deep
    here, one each). None outside them."""
    for head in ("prefrontal_cortex.workspace.layers.", "self_cortex.stack.layers."):
        if name.startswith(head):
            return int(name[len(head):].split(".")[0])
    return None


def same_entry(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(torch.equal(torch.as_tensor(a[k]), torch.as_tensor(b[k])) for k in a)


def changed_layers(before: dict, after: dict) -> set:
    return {layer_of(k) for k in before if layer_of(k) is not None and not torch.equal(before[k], after[k])}


def test_a_budget_that_fits_all_trains_exactly_as_before(world):
    # Today's path: a trainer of the whole brain, loaded, its night lived, saved.
    before = copy_brain(world.start, world.folder / "before.pt")
    torch.manual_seed(5)
    from brain.brain import Brain

    reference = R.trainer_of(world.cfg, Brain(world.cfg))
    reference.load(before)
    old = live_night(reference, world, before)
    assert reference.save(before)["saved"]
    # The planned path: the plan says the whole brain fits, and the night is the same night.
    now = copy_brain(world.start, world.folder / "now.pt")
    plan = plan_for(world, now)
    assert plan.mode == WHOLE and plan.layers == tuple(range(LAYERS)), plan.reason
    trainer = built(world, now, plan)
    assert getattr(trainer, "frozen", None) is None
    new = live_night(trainer, world, now, plan)
    assert trainer.save(now)["saved"]
    assert new.trained == "" and "trained" not in new.describe().split("\n")[-1]
    assert [p["summary"] for p in new.phases] == [p["summary"] for p in old.phases]
    a, b = saved(before), saved(now)
    for part in ("model", "target"):
        assert set(a[part]) == set(b[part])
        assert all(torch.equal(a[part][k], b[part][k]) for k in a[part]), part
    assert a["optimizer_names"] == b["optimizer_names"]
    mine, theirs = moments(a), moments(b)
    assert set(mine) == set(theirs) and all(same_entry(mine[n], theirs[n]) for n in mine)
    assert not (world.folder / "now.pt.rotation.json").exists()     # nothing to rotate


def test_a_budget_fitting_k_of_l_trains_exactly_those_layers_and_keeps_the_others_moments(world):
    from brain.growth import measure
    from brain.growth.owner import OwnerPlan, plan_path

    cap = cap_for(world, 2)
    checkpoint = copy_brain(world.start, world.folder / "partial.pt")
    R.ask_growth(checkpoint, world.cfg)                              # the owner asked to grow
    start = saved(checkpoint)
    plan = plan_for(world, checkpoint, cap)
    assert plan.mode == PARTIAL and plan.layers == (0, 1) and plan.frozen == (2, 3), plan.reason
    trainer = built(world, checkpoint, plan)
    frozen = trainer.frozen
    assert all(not p.requires_grad for i in (2, 3) for p in trainer.model.prefrontal_cortex.workspace.layers[i].parameters())
    assert all(not p.requires_grad for i in (2, 3) for p in trainer.model.self_cortex.stack.layers[i].parameters())
    assert all(p.requires_grad for i in (0, 1) for p in trainer.model.self_cortex.stack.layers[i].parameters())
    # Their moments stayed on disk: none in the optimizer, every one the checkpoint had held aside.
    names = {id(p): n for n, p in trainer.model.named_parameters()}
    assert all(layer_of(names.get(id(p), "")) not in (2, 3) for p in trainer.optimizer.state)
    held = {n for n in moments(start) if layer_of(n) in (2, 3)}
    assert held and set(frozen.moments) == held
    # The budget is the whole brain's: under the limit it has no room, so nothing grows.
    budget = measure(trainer, **dict(batch=4, life_copy=True, cap_gb=cap))
    assert budget.trainable == sum(p.numel() for p in trainer._trainable) + frozen.parameters
    assert budget.room == 0.0
    night = live_night(trainer, world, checkpoint, plan, cap)
    assert not night.abandoned and "trained 2 of 4 layers (layers 0..1); the rest on the next nights" in night.describe()
    tune = next(p for p in night.phases if p["phase"] == "tune")
    assert "growth waits: tonight trains 2 of 4 workspace layers (layers 0..1)" in tune["summary"]
    assert trainer.save(checkpoint)["saved"]
    after = saved(checkpoint)
    # Exactly those two layers changed; the frozen ones are bit-identical.
    assert changed_layers(start["model"], after["model"]) == {0, 1}
    assert after["config"]["transformer_layers"] == LAYERS              # nothing grew
    waited = OwnerPlan.load(plan_path(checkpoint)).waited
    assert waited and "tonight trains 2 of 4 workspace layers" in waited[-1]["why"]
    # Their slow copy kept following them, towards weights that did not move.
    def gap(state: dict, i: int) -> float:
        slow = state["target"][f"modules_.prefrontal_cortex.workspace.layers.{i}.ffn.down_proj.weight"]
        return float((slow - state["model"][f"prefrontal_cortex.workspace.layers.{i}.ffn.down_proj.weight"]).abs().max())

    assert all(gap(after, i) <= gap(start, i) for i in (2, 3))
    # Their Adam moments are the night's start's, bit for bit, in the morning's checkpoint; the
    # trained layers' moved on; the checkpoint is laid out as a whole night's.
    first, then = moments(start), moments(after)
    assert after["optimizer_names"] == start["optimizer_names"]
    for name in held:
        assert same_entry(first[name], then[name]), name
    assert any(not same_entry(first[n], then[n]) for n in first if layer_of(n) in (0, 1))
    assert Rotation.beside(checkpoint).start(LAYERS) == 2

    # The next night: the other two layers, their moments back on their parameters.
    plan = plan_for(world, checkpoint, cap)
    assert plan.layers == (2, 3) and plan.frozen == (0, 1)
    trainer = built(world, checkpoint, plan)
    names = {n: p for n, p in trainer.model.named_parameters()}
    for name in held:
        assert same_entry(trainer.optimizer.state[names[name]], first[name]), name
    live_night(trainer, world, checkpoint, plan, cap)
    assert trainer.save(checkpoint)["saved"]
    last = saved(checkpoint)
    assert changed_layers(after["model"], last["model"]) == {2, 3}
    later = moments(last)
    for name in (n for n in then if layer_of(n) in (0, 1)):
        assert same_entry(then[name], later[name]), name
    assert Rotation.beside(checkpoint).start(LAYERS) == 0             # every layer trained: round again


def test_a_budget_that_fits_nothing_rests_and_trains_nothing(world, tmp_path):
    from brain.agency.night import Window, run_night
    from brain.regionparallel import lifecore

    checkpoint = copy_brain(world.start, world.folder / "rests.pt")
    plan = plan_for(world, checkpoint, cap_gb=1e-6)
    assert plan.mode == REST and not plan.trains
    assert "nothing trains tonight" in plan.reason and "(your limit)" in plan.reason
    # The life builds no trainer: each training phase says why, and the night's line too.
    phases = lifecore.waiting(plan.reason)
    night = run_night(phases, Window("01:00", "05:00"), clock=R.Clock(), log=lambda line: None,
                      trained=plan.line())
    assert not night.changed and all(p["summary"].startswith("waits: ") for p in night.phases
                                      if p["phase"] in phases)
    assert f"  rested: {plan.reason}" in night.describe()
    status = lifecore.status_rows(tmp_path / "core.json")["night"]   # ./hbp status reads it
    assert status["decision"] == REST and status["trained"].startswith("rested: ")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_a_shard_that_did_not_come_now_trains_part_of_the_brain_on_the_spark(world, tmp_path):
    """``tests/test_core_night.py``'s night after a lost shard: the shard does not come and the
    Spark alone does not hold the whole brain. It used to wait; now it trains what fits."""
    from brain.distributed.devices import Registry
    from brain.regionparallel import lifecore

    registry = Registry(tmp_path / "devices.json")
    registry.add("core1")
    settings = lifecore.CoreSettings(shards=["core1"], link="127.0.0.1", networks=[], wait=1.0,
                                     port=free_port(), store_port=free_port(), allow_loopback=True,
                                     registry=tmp_path / "devices.json", status=tmp_path / "core.json",
                                     timeout=60.0)
    checkpoint = copy_brain(world.start, world.folder / "lost.pt")
    start = saved(checkpoint)
    core = lifecore.open_night(settings, world.cfg, CPU, life_copy=True, batch=4, cap_gb=cap_for(world, 3),
                               log=lambda line: None, checkpoint=checkpoint)
    try:
        assert core.decision == "partial" and core.partial and not core.waits and not core.across
        assert core.missing == ["core1"] and core.plan.mode == PARTIAL and core.plan.layers == (0, 1, 2)
        assert "core1 did not come: tonight 3 of its 4 workspace layers train (layers 0..2)" in core.why
        record = core.record()
        assert record["trained"] == "trained 3 of 4 layers (layers 0..2); the rest on the next nights"
        assert lifecore.status_rows(tmp_path / "core.json")["night"]["decision"] == "partial"
        assert lifecore.night_plan(core, SimpleNamespace(), world.cfg, CPU) is core.plan
        torch.manual_seed(5)
        trainer = core.trainer(lambda model: R.trainer_of(world.cfg, model))
        trainer.load(checkpoint)
        assert trainer.frozen.plan.frozen == (3,) and getattr(trainer, "core_pipeline", None) is None
        live_night(trainer, world, checkpoint, core.plan, cap_for(world, 3))
        assert trainer.save(checkpoint)["saved"]
    finally:
        core.close()
    after = saved(checkpoint)
    assert changed_layers(start["model"], after["model"]) == {0, 1, 2}
    first, then = moments(start), moments(after)
    held = [n for n in first if layer_of(n) == 3]
    assert held and all(same_entry(first[n], then[n]) for n in held)


def test_with_core_shards_part_of_the_brain_trains_only_when_even_they_cannot_hold_it(world):
    from brain.growth.budget import StageRoom, core_budget, measure_config

    # This Spark holds two of the four layers training beside the rest (the limit is its own).
    spark = measure_config(world.cfg, CPU, batch=4, life_copy=True, cap_gb=cap_for(world, 2))
    shape = (spark.layers, spark.hidden, world.cfg.model_dim)

    def shard(total: float, online: bool = True):
        return StageRoom.of("core1", {"total": total, "gpu": True, "unified": True}, spark.optimizer,
                            world.cfg.param_dtype, online=online, why="" if online else "did not come tonight")

    across = plan_night(core_budget(spark, [shard(64e9)], *shape))
    assert across.mode == ACROSS and across.layers == tuple(range(LAYERS)) and across.whole
    assert across.reason.startswith("across this Spark and core1: layers 0-")
    short = plan_night(core_budget(spark, [shard(1e6)], *shape))     # it came, and holds no layer
    assert short.mode == PARTIAL and short.layers == (0, 1) and "do not fit" in short.reason
    gone = plan_night(core_budget(spark, [shard(0.0, online=False)], *shape), start=3,
                      absent="core1 did not come")
    assert gone.mode == PARTIAL and gone.layers == (3, 0)
    assert "core1 did not come: tonight 2 of its 4 workspace layers train (layers 3 and 0)" in gone.reason


def test_hbp_status_says_what_the_last_night_trained(tmp_path, monkeypatch):
    """``./hbp status`` on the Spark reads the core's status file (``python -m
    brain.regionparallel status --json`` in the life's container): with core shards, the
    decision and the line; without, the last night once one could not train the whole brain."""
    from test_hbp import hbp

    plan = plan_night(costs(100 + 3 * 10 + 5 * 4), start=2)
    night = {"night": {"decision": "partial", "why": plan.reason, "plan": plan.as_dict(), "trained": plan.line(),
                       "stages": [], "shards": [], "missing": ["spark2"], "at": 1798000000.0}}
    cfg = hbp.defaults()
    cfg.update(roles=["spark"], variant="cpu")
    cfg["owner"].update(uid=1000, gid=1000)
    cfg["nets"] = hbp.choose_nets([])
    docker = hbp.Docker(dry=True)
    monkeypatch.setattr(docker, "output", lambda command, check=True: json.dumps(night))
    monkeypatch.setattr(hbp, "running", lambda cfg, home, docker, service: service == "life")
    text = "\n".join(hbp.core_status_lines(cfg, tmp_path, docker))
    assert "Last night (" in text and "trained 3 of 8 layers (layers 2..4); the rest on the next nights" in text
    assert "3 of its 8 workspace layers train" in text
    cfg["spark"].update(core_shards=["spark2"], core_link="192.168.100.0/24", core_iface="eth1",
                        core_address="192.168.100.11")
    text = "\n".join(hbp.core_status_lines(cfg, tmp_path, docker))
    assert "Core, last night: partial — its whole training state needs" in text
    assert "  trained 3 of 8 layers (layers 2..4); the rest on the next nights" in text
    assert "spark2             did not come" in text
    # A Spark whose nights never needed a plan says nothing new.
    cfg["spark"].update(core_shards=[], core_link="")
    monkeypatch.setattr(docker, "output", lambda command, check=True: json.dumps({}))
    assert hbp.core_status_lines(cfg, tmp_path, docker) == []
