"""Growing up without losing itself (docs/growing-up.md): the continuity of self.

Pinned here:

* the continuity battery (``brain/eval/continuity_of_self.py``) reads the being without
  changing it, and reads the same being the same way twice;
* its thresholds are measured on ordinary nights (none until three are), a function-preserving
  growth step passes them and a careless one is undone, as is a change of eyes whose face views
  were not made again; anything of its records lost fails whatever the thresholds;
* the owner's growth plan waits for measured nights, and a step that breaks continuity is
  undone, kept in the plan and said by ``status``;
* the battery, its script and its nights' record are out of the being's reach.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from brain.brain import Brain  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.eval import continuity_of_self as battery  # noqa: E402
from brain.growth import ops  # noqa: E402
from brain.memory import EpisodicStore  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402


@pytest.fixture
def life(tmp_path):
    """A tiny trainer with its episodes, the people it knows and a name."""
    import measure_continuity as measured

    cfg = measured.tiny()
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50,
                              curriculum=Curriculum(cfg))
    store = EpisodicStore(cfg.model_dim, cfg.episodic_capacity, identity_dim=cfg.identity_dim)
    measured.record_day(trainer, store, ["The cup is on the table.", "My name is Kit.",
                                         "It snowed in the garden.", "Bo came to visit."])
    memory = measured.people(0)
    trainer.self_model.remember_self(kind="name", text="My owner named me Kit.")

    def being():
        return battery.Being.of_trainer(trainer, episodic=store, people=memory, name="Kit")
    return trainer, store, memory, being, battery.NightLog.beside(tmp_path / "life.pt")


def ordinary_nights(trainer, being, log, nights=3, steps=2):
    """``nights`` ordinary nights of ``steps`` text steps each, measured at both ends."""
    from brain.data import TextCorpusDataset
    from synthetic import write_books
    from torch.utils.data import DataLoader

    folder = log.path.parent / "books"
    folder.mkdir(exist_ok=True)
    rows = iter(DataLoader(TextCorpusDataset(write_books(folder), trainer.cfg, sequence_length=2),
                           batch_size=2))
    for _ in range(nights):
        watch = battery.NightWatch(log, say=lambda line: None)
        watch.evening(being())
        for _ in range(steps):
            trainer.step("text", next(rows))
        watch.morning(being(), ordinary=True)


# ------------------------------------------------------------------ reading
def test_the_battery_reads_the_being_without_changing_it(life):
    trainer, store, memory, being, _ = life
    trainer.model.train()
    buffers = {n: b.clone() for n, b in trainer.model.named_buffers()}
    weights = {n: p.clone() for n, p in trainer.model.state_dict().items()}
    episodes, people = len(store), copy.deepcopy(memory.banks)
    rng = torch.get_rng_state()
    battery.take(being())
    assert trainer.model.training
    assert all(torch.equal(buffers[n], b) for n, b in trainer.model.named_buffers())
    assert all(torch.equal(weights[n], p) for n, p in trainer.model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())
    assert len(store) == episodes
    assert all(np.array_equal(people[pid][cue], memory.banks[pid][cue]) for pid in people for cue in people[pid])


def test_a_narrative_compared_with_itself_has_not_turned():
    """The story's change is one minus the cosine between the narrative before and after. Taken as
    ``a @ b / (|a| |b|)`` it rounds: for 111 of 200 random narratives compared with themselves it
    read 1e-16 or so, not 0, and the battery said a being read twice had changed. As half the
    squared distance of the unit vectors it is the same number and 0 for a narrative unchanged."""
    generator = np.random.default_rng(0)
    narratives = [generator.normal(size=64) for _ in range(200)]
    assert any(1.0 - float(v @ v / np.linalg.norm(v) ** 2) != 0.0 for v in narratives)
    assert all(battery._turned(v, v) == 0.0 for v in narratives)
    a, b = narratives[:2]
    assert abs(battery._turned(a, b) - (1.0 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))) < 1e-12
    assert battery._turned(np.zeros(4), np.ones(4)) == 1.0


def test_the_same_being_read_twice_has_not_changed_and_a_snapshot_reads_back(life):
    _, _, _, being, _ = life
    before = battery.take(being())
    again = battery.take(being(), reference=before)
    drift = battery.compare(before, again)
    assert not drift.lost
    assert all(v == 0.0 for v in drift.changes.values() if v is not None), drift.changes
    assert set(m for m, v in drift.changes.items() if v is not None) == set(battery.MEASURES)
    back = battery.Snapshot.from_json(json.loads(json.dumps(before.to_json())))
    assert battery.compare(back, again).changes == drift.changes
    assert before.name["name"] == "Kit" and before.recall["probed"] == 4


# ------------------------------------------------------------------ thresholds
def test_thresholds_wait_for_ordinary_nights_and_are_twice_the_most_one_changed(tmp_path):
    log = battery.NightLog.beside(tmp_path / "life.pt")
    assert log.thresholds() is None and "0 of the 3" in log.waiting()
    for value in (0.01, 0.03, 0.02):
        log.add({"kind": "night", "ordinary": True, "drift": {"changes": {"choices": value, "people": 0.0}}})
    log.add({"kind": "night", "ordinary": False, "drift": {"changes": {"choices": 9.0}}})
    found = log.thresholds()
    assert found["choices"] == pytest.approx(battery.MARGIN * 0.03)
    assert found["people"] == battery.FLOOR and found["recall"] == battery.FLOOR
    assert not log.waiting()


def test_function_preserving_growth_is_kept_and_a_careless_layer_is_undone(life):
    import measure_continuity as measured

    trainer, store, _, being, log = life
    with pytest.raises(RuntimeError):
        battery.guarded(lambda: ops.deepen(trainer), being, log)       # no nights measured yet
    ordinary_nights(trainer, being, log)
    layers = ops.layer_count(trainer.model)
    for step in (lambda: ops.deepen(trainer), lambda: ops.widen(trainer, fold=True),
                 lambda: ops.grow_memory(trainer, [store])):
        kept = battery.guarded(step, being, log, say=lambda line: None)
        assert kept.verdict.passed and not kept.undone, kept.verdict.words()
        assert all(v == pytest.approx(0.0, abs=1e-5) for v in kept.row["drift"]["changes"].values()
                   if v is not None), kept.row["drift"]
    assert ops.layer_count(trainer.model) == layers + 1
    careless = battery.guarded(lambda: measured.careless_layer(trainer), being, log, say=lambda line: None)
    assert careless.undone and not careless.verdict.passed and careless.verdict.broken
    assert ops.layer_count(trainer.model) == layers + 1
    rows = log.rows()
    assert [r["kind"] for r in rows].count("growth") == 4 and rows[-1].get("undone")


def test_new_eyes_whose_faces_were_not_made_again_break_continuity(life):
    import measure_continuity as measured

    trainer, _, memory, being, log = life
    ordinary_nights(trainer, being, log)
    changed = battery.guarded(lambda: measured.new_eyes(memory), being, log, kind="senses",
                              say=lambda line: None)
    assert changed.undone and changed.row["drift"]["changes"]["people"] == pytest.approx(1.0)


def test_anything_lost_fails_whatever_the_thresholds(life):
    _, store, memory, being, _ = life
    before = battery.take(being())
    gone = next(e for e in store.episodes if e is not None)
    store.forget(lambda e: e.index == gone.index)
    memory.people.pop(next(iter(memory.people)))
    after = battery.take(being(), reference=before)
    drift = battery.compare(before, after)
    verdict = battery.judge(drift, {m: 1e9 for m in battery.MEASURES})
    assert not verdict.passed and len(verdict.lost) == 2, verdict.lost


# ------------------------------------------------------------------ the owner's plan
def test_the_owners_step_waits_for_measured_nights_and_is_undone_when_it_breaks(life, monkeypatch):
    import measure_continuity as measured

    from brain.growth import owner

    trainer, _, _, being, log = life
    checkpoint = log.path.parent / "life.pt"
    target = owner.Shape(ops.layer_count(trainer.model) + 3, 0, int(trainer.cfg.episodic_capacity))
    owner.OwnerPlan(asked_at=0.0, start={"layers": 2, "hidden": 0, "capacity": 1},
                    target=dict(target.__dict__), per_night=1).save(owner.plan_path(checkpoint))
    rows = []
    grown = owner.tonight(trainer, checkpoint, continuity=being, measured=rows.append, log=lambda line: None)
    assert grown == [] and "ordinary nights" in owner.OwnerPlan.load(owner.plan_path(checkpoint)).waited[-1]["why"]
    ordinary_nights(trainer, being, log)
    grown = owner.tonight(trainer, checkpoint, continuity=being, measured=rows.append, log=lambda line: None)
    assert len(grown) == 1 and rows[-1]["passed"]
    layers = ops.layer_count(trainer.model)
    monkeypatch.setattr(ops, "deepen", lambda trainer, budget=None: measured.careless_layer(trainer))
    grown = owner.tonight(trainer, checkpoint, continuity=being, measured=rows.append, log=lambda line: None)
    assert grown == [] and ops.layer_count(trainer.model) == layers and rows[-1].get("undone")
    plan = owner.OwnerPlan.load(owner.plan_path(checkpoint))
    assert plan.undone and "undone to keep it itself" in owner.status(checkpoint)


# ------------------------------------------------------------------ out of reach
def test_the_battery_its_script_and_its_nights_are_out_of_its_reach():
    from brain.guard.selfchange import is_protected, protection_reason

    for path in ("brain/eval/continuity_of_self.py", "scripts/measure_continuity.py"):
        assert is_protected(path) and protection_reason(path) == "it is how it is measured", path
    assert is_protected("checkpoints/life.pt.continuity.jsonl")
    assert is_protected("brain/growth/owner.py")


def test_the_owner_sets_the_margin_and_twice_is_the_default(tmp_path, monkeypatch):
    log = battery.NightLog.beside(tmp_path / "life.pt")
    for value in (0.01, 0.03, 0.02):
        log.add({"kind": "night", "ordinary": True, "drift": {"changes": {"choices": value}}})
    assert battery.margin() == 2.0 and log.thresholds()["choices"] == pytest.approx(0.06)
    monkeypatch.setenv(battery.MARGIN_ENV, "3")
    assert log.thresholds()["choices"] == pytest.approx(0.09)
    monkeypatch.setenv(battery.MARGIN_ENV, "nonsense")
    assert battery.margin() == 2.0
