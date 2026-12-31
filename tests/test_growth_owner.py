"""Growth the owner asks for (``./hbp grow``): planned from the room measured now, reached
over the next nights in steps, never shrinking, keeping who it is, and told as growth.

* the plan is the largest shape the budget allows, at least the current one in every
  dimension, and ``--plan`` changes nothing;
* each night takes the next step before it tunes, function-preserving, checked against
  that night's budget (a step that no longer fits waits and says so); a round the guard
  undoes does not undo the owner's growth;
* each step is a ``growth`` episode in its autobiography and a row for the research
  record, and the continuity checks hold after it;
* nothing the being can change reaches the owner's plan, and ``./hbp grow`` runs it in
  the life's container with the image's code.
"""

from __future__ import annotations

import ast
import dataclasses
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sleep import journal, tiny  # noqa: E402,F401

from brain.agency.tuning import Tuner  # noqa: E402
from brain.brain import Brain  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.growth import cli, measure, owner  # noqa: E402
from brain.growth.budget import GB  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def grown_up(tiny, tmp_path):
    cfg = dataclasses.replace(tiny, transformer_layers=2, dropout=0.0)
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=200,
                              curriculum=Curriculum(cfg))
    path = tmp_path / "life.pt"
    trainer.save(path)
    return trainer, path


def roomy(trainer, layers: float = 3.4):
    """A budget with room for about ``layers`` more layers, whatever this machine has."""
    budget = measure(trainer)
    return dataclasses.replace(budget, cap=budget.state + layers * budget.layer_cost / owner.SPEND)


# ------------------------------------------------------------------ the plan
def test_the_plan_is_the_largest_that_fits_and_never_smaller(grown_up):
    trainer, _ = grown_up
    budget = roomy(trainer, 3.4)
    now = owner.shape_of(trainer.cfg, budget)
    target = owner.largest(trainer.cfg, budget, memory_filling=False)
    assert target.layers > now.layers and target.hidden >= now.hidden
    assert target.capacity == now.capacity
    added = target.parameters - now.parameters
    assert budget.cost(added) <= budget.room * owner.SPEND + 1
    steps = owner.steps_between(now, target)
    assert steps and set(steps) <= {"deepen", "widen"} and steps[0] == "deepen"
    # No room: no growth, and never smaller than it is.
    none = dataclasses.replace(budget, cap=budget.state)
    assert owner.largest(trainer.cfg, none) == now
    bigger = dataclasses.replace(now, layers=now.layers + 5)
    assert owner.largest(trainer.cfg, budget).at_least(bigger).layers == now.layers + 5
    # A filling memory is given a share of the room.
    filling = owner.largest(trainer.cfg, roomy(trainer, 30.0), memory_filling=True)
    assert filling.capacity > now.capacity


def test_plan_shows_and_changes_nothing_ask_writes_it(grown_up, capsys):
    trainer, path = grown_up
    assert cli.main(["grow", "--checkpoint", str(path), "--plan", "--device", "cpu", "--no-life"]) == 0
    shown = capsys.readouterr().out
    assert "Now:" in shown and "Target:" in shown and "room to grow" in shown
    assert not owner.plan_path(path).exists()
    assert cli.main(["grow", "--checkpoint", str(path), "--device", "cpu", "--no-life"]) == 0
    plan = owner.OwnerPlan.load(owner.plan_path(path))
    assert plan is not None and plan.target["layers"] >= plan.start["layers"]
    assert cli.main(["status", "--checkpoint", str(path)]) == 0


# ------------------------------------------------------------------ the nights
def test_the_nights_grow_it_in_steps_as_it_was_asked(grown_up, journal, text_dir):
    from brain.agency.night import tune_phase
    from brain.eval import growth as continuity

    trainer, path = grown_up
    budget = roomy(trainer, 3.4)
    cap_gb = budget.cap / GB                       # the machine's limit, measured each night
    plan = owner.ask(path, trainer.cfg, budget, memory_filling=False)
    target = owner.Shape(**plan.target)
    assert plan.status == "growing"
    rows = []

    def refused(trainer, *args, **options):     # the guard undoes every round's weights
        return {"slept": True, "kept": False, "learned": 0.0, "forgetting": 0.5, "steps": 1}

    shapes = []
    for _night in range(8):
        before_state = {"model": {k: v.clone() for k, v in trainer.model.state_dict().items()},
                        "target": {k: v.clone() for k, v in trainer.target.state_dict().items()},
                        "self_model": trainer.self_model.state()}
        probe = Brain(dataclasses.replace(trainer.cfg))
        probe.load_state_dict(trainer.model.state_dict())
        phase = tune_phase(trainer, journal, text_dir, Tuner(), self_model=trainer.self_model,
                           measure=lambda: measure(trainer, cap_gb=cap_gb), checkpoint=path,
                           record=rows.append,
                           run=refused)
        result = phase(0.1)
        now = owner._current(trainer)
        shapes.append((now.layers, now.hidden))
        if result.get("growth"):
            assert "as its owner asked" in result["summary"]
            # Kept whatever the round did, so the night saves it (it was lost before when
            # nothing else that night kept anything).
            assert result["kept"] is True
            after_state = {"model": trainer.model.state_dict(), "target": trainer.target.state_dict(),
                           "self_model": trainer.self_model.state()}
            report = continuity.continuity(before_state, after_state, probe, trainer.model,
                                           trainer.cfg, trainer.cfg)
            assert report.passed, continuity.lines(report)
        if owner.OwnerPlan.load(owner.plan_path(path)).status == "reached":
            break
    # One step a night, never shrinking, to the target exactly.
    assert all(b >= a for a, b in zip(shapes, shapes[1:]))
    assert shapes[-1] == (target.layers, target.hidden)
    done = owner.OwnerPlan.load(owner.plan_path(path))
    assert done.status == "reached" and len(done.done) == len(rows) == len(shapes)
    assert all(row["by"] == "the owner" for row in rows)
    told = [e for e in trainer.self_model.autobiography if e.kind == "growth"]
    assert len(told) == len(rows) and all("as the owner asked" in e.text for e in told)
    # Saved and loaded at its new size.
    trainer.save(path)
    from brain.config import read_config_sidecar

    cfg = read_config_sidecar(path)
    assert cfg.transformer_layers == target.layers
    again = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=200,
                            curriculum=Curriculum(cfg))
    again.load(path)
    assert owner._current(again).layers == target.layers


def test_a_step_that_no_longer_fits_waits_and_says_so(grown_up):
    trainer, path = grown_up
    owner.ask(path, trainer.cfg, roomy(trainer, 3.4), memory_filling=False)
    tight = dataclasses.replace(measure(trainer), cap=measure(trainer).state)
    layers = owner._current(trainer).layers
    said = []
    grown = owner.tonight(trainer, path, tight, log=said.append)
    assert grown == [] and owner._current(trainer).layers == layers
    assert any("waits" in line for line in said)
    plan = owner.OwnerPlan.load(owner.plan_path(path))
    assert plan.status == "growing" and plan.waited and "does not fit" in plan.waited[-1]["why"]
    assert "waited" in owner.status(path)


# ------------------------------------------------------------------ out of its reach
def _imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            yield ("." * node.level) + (node.module or "")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name


def test_nothing_it_may_change_reaches_the_owners_growth():
    from brain.guard.selfchange import is_protected

    for path in sorted((ROOT / "brain" / "agency").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        owners = [m for m in _imports(path) if m.endswith("growth.owner") or m.endswith("growth.cli")]
        if owners:
            assert is_protected(rel), f"{rel} (its own to change) imports {owners}"
        assert "regionparallel" not in text, rel
    assert is_protected("brain/growth/owner.py") and is_protected("brain/growth/ops.py")


def test_hbp_grow_runs_in_the_lifes_container_with_the_images_code(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_hbp import _run, hbp

    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "w",
         "--no-build", "--cpu", "--owner-uid", "1000")
    code, ran = _run(tmp_path, monkeypatch, "grow", "--plan")
    assert code == 0
    words = ran[-1]
    at = words.index("python")
    assert words[at:at + 4] == ["python", "-m", "brain.growth", "grow"] and "--plan" in words
    assert words[-2:] == ["--checkpoint", hbp.LIFE_CHECKPOINT]
    assert "/opt/hbp/code" in words                       # the image's code, not its clone
    _, ran = _run(tmp_path, monkeypatch, "grow", "--status")
    assert ran[-1][ran[-1].index("brain.growth") + 1] == "status"


# ------------------------------------------------------------------ across machines
def test_plan_counts_the_shards_that_answer_and_shows_the_cut(grown_up, capsys, monkeypatch):
    """``./hbp grow --plan`` with a core shard: one that answers the core door raises the
    target and the plan says how it is cut; one that does not is shown, not counted."""
    from brain.regionparallel import lifecore

    trainer, path = grown_up

    def answered(memory):
        def check(settings, seconds=0, megabytes=0, log=None):
            return [{"name": "pc32", "reachable": True, "authenticated": True, "memory": memory,
                     "gpu": True, "unified": False}] if memory else \
                [{"name": "pc32", "reachable": False, "authenticated": False, "detail": "it did not knock"}]
        return check

    words = ["grow", "--checkpoint", str(path), "--plan", "--device", "cpu", "--no-life",
             "--core-shard", "pc32", "--core-link", "192.168.100.0/24", "--core-address", "192.168.100.11",
             "--memory-budget-gb", "0.2"]
    monkeypatch.setattr(lifecore, "check_spark", answered(0))
    assert cli.main(words) == 0
    offline = capsys.readouterr().out
    monkeypatch.setattr(lifecore, "check_spark", answered(32e9))
    assert cli.main(words) == 0
    online = capsys.readouterr().out
    assert "Not counted (not reachable now): pc32" in offline and "it did not knock" in offline
    assert "Cut at the target:" in online and "on pc32" in online
    target = lambda text: int(text.split("Target: ")[1].split(" workspace layers")[0])  # noqa: E731
    assert target(online) >= target(offline)
    assert not owner.plan_path(path).exists()                  # --plan changes nothing
    # Or as the owner describes a machine not added yet: what adding it would give.
    assert cli.main(["grow", "--checkpoint", str(path), "--plan", "--device", "cpu", "--no-life",
                     "--shard-memory", "pc32=32:gpu", "--memory-budget-gb", "0.2"]) == 0
    assert "on pc32" in capsys.readouterr().out
