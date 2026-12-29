"""The brain grows where it is needed, and its regions grow too (``brain/growth/regions.py``,
``brain/growth/need.py``).

* every kind of place a region can grow — a stack of blocks, a hidden layer of its own, in a
  region the slow copy mirrors and in one it does not — grows deeper and wider keeping what the
  whole brain computes; the slow copy follows; the config records the shape, so the grown brain
  rebuilds from it and loads its weights strictly;
* a grown region is still that region: the lesion study's parts and owners find it whole;
* trial units are the growth's only parameters, silenced by its lesion, and undoing puts the
  brain back exactly;
* the needs: a part stuck far from where it began needs a layer, a saturated one units, a full
  store memory, a pathway due a pathway; the neediest that the night can grow and that fits is
  chosen, a sense the night's moments do not reach waits;
* the night's tune phase measures the needs, says them, grows a region where its need asks, and
  says when it is full and what would let it grow;
* no ceiling: neither a count of layers nor a widest width refuses growth, only the budget.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_embodiment import tiny as embodied  # noqa: E402
from test_sleep import QUICK, journal, tiny, trainer  # noqa: E402,F401

from brain.agency.tuning import PLANS, Tuner  # noqa: E402
from brain.brain import Brain  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.growth import need, ops, regions  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402

TOL = 1e-5


@pytest.fixture(scope="module")
def grown():
    """A tiny brain with senses and a body (every region there is), its sites grown deeper and
    wider at four kinds of place, with the brain before it beside it."""
    cfg = embodied("text,hearing,vision,scene", dropout=0.0, use_8bit_optimizer=False)
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50, curriculum=Curriculum(cfg))
    before = Brain(dataclasses.replace(cfg))
    before.load_state_dict(trainer.model.state_dict())
    paths = ("cerebellum.passive_world_model",      # a hidden layer, no slow copy
             "scene_cortex.features",               # a hidden layer the slow copy mirrors
             "visual_cortex.frame_encoder",         # a stack the slow copy mirrors
             "hippocampus.episode_encoder")         # a hidden layer, no slow copy
    growths = []
    for path in paths:
        site = regions.site_at(trainer.model, path)
        growths.append(regions.deepen_site(trainer, site))
        wider = regions.widen_site(trainer, regions.site_at(trainer.model, path), fold=False, seed=1)
        growths.append(wider)
    return trainer, before, paths, growths


def test_every_kind_of_place_grows_keeping_what_the_brain_computes(grown):
    from brain.eval.body_change import self_predictions

    trainer, before, paths, growths = grown
    for growth in growths:
        growth.settle()
    check = self_predictions(before, trainer.model, before.cfg, trainer.cfg, tolerance=TOL)
    assert check.passed, check.detail
    shapes = regions.shapes(trainer.cfg)
    assert set(paths) <= set(shapes)
    assert shapes["visual_cortex.frame_encoder"]["layers"] == 2
    assert shapes["cerebellum.passive_world_model"]["residual"] == 1
    assert shapes["cerebellum.passive_world_model"]["hidden"] > shapes["cerebellum.passive_world_model"]["born_hidden"]
    # The slow copy grew with what it mirrors, and follows it as before.
    online = trainer.model.scene_cortex.features
    copy_ = trainer.target["scene_cortex"].features
    assert [p.shape for p in online.parameters()] == [p.shape for p in copy_.parameters()]
    trainer.target.update(trainer.model)
    # The grown brain rebuilds from its config alone and takes every weight.
    again = Brain(trainer.cfg)
    again.load_state_dict(trainer.model.state_dict(), strict=True)
    assert regions.describe(trainer.cfg)


def test_a_grown_region_is_still_that_region_for_the_lesion_study(grown):
    from brain.eval.lesions import owners, parts_of

    trainer, _, paths, _ = grown
    parts = parts_of(trainer.model)
    owned = owners(trainer.model)
    for path in paths:
        region = path.split(".")[0]
        assert region in parts and parts[region].module is getattr(trainer.model, region)
        for module in trainer.model.get_submodule(path).modules():
            assert owned.get(id(module), region) == region, (path, type(module).__name__)


def test_trial_units_alone_are_trained_silenced_by_the_lesion_and_undone_exactly():
    cfg = embodied("text,scene", dropout=0.0, use_8bit_optimizer=False)
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50, curriculum=Curriculum(cfg))
    shapes_before = {k: v.shape for k, v in trainer.model.state_dict().items()}
    site = regions.site_at(trainer.model, "cerebellum.passive_world_model")
    growth = regions.widen_site(trainer, site, fold=False, seed=2)
    module = trainer.model.cerebellum.passive_world_model
    assert all(any(p is q for q in module[2].trial.parameters()) for p in growth.params)
    x = torch.randn(3, cfg.memory_dim)
    with torch.no_grad():
        for param in growth.params:            # as if trained: the trial now adds something
            param.add_(0.1)
        tried = module(x)
        with growth.without():
            silenced = module(x)
    assert not torch.allclose(tried, silenced)
    growth.take_back()
    assert {k: v.shape for k, v in trainer.model.state_dict().items()} == shapes_before
    assert regions.shapes(trainer.cfg) == {}
    deeper = regions.deepen_site(trainer, regions.site_at(trainer.model, "visual_cortex.frame_encoder")
                                 if trainer.model.visual_cortex is not None else
                                 regions.site_at(trainer.model, "cerebellum.passive_world_model"))
    deeper.take_back()
    assert {k: v.shape for k, v in trainer.model.state_dict().items()} == shapes_before
    assert regions.shapes(trainer.cfg) == {}


# ------------------------------------------------------------------ need
def test_a_stalled_part_needs_a_layer_and_a_learning_one_does_not():
    ledger = need.Ledger()
    for value in [4.0, 3.0, 2.5] + [2.4] * 16:
        ledger.observe("world", value)                     # the cerebellum's: stuck at 60%
    for value in [4.0, 0.4] + [0.3] * 16:
        ledger.observe("memory_recall", value)             # the hippocampus': mastered
    for step in range(18):
        ledger.observe("production", 4.0 - 0.15 * step)    # speech: still learning
    assert ledger.stalled("motor_cortex") is None
    ledger.observe("world", 2.4)
    stuck = ledger.stalled("cerebellum")
    assert stuck is not None and stuck > 0.5
    assert ledger.stalled("hippocampus") < 0.1
    assert ledger.stalled("language_production") < 0.05
    ledger.observe("no such objective", 1.0)
    assert set(ledger.streams) == {"world", "memory_recall", "production"}


def test_saturation_is_the_effective_rank_over_the_width():
    torch.manual_seed(0)
    low = torch.randn(400, 4) @ torch.randn(4, 64)         # rank 4 in 64 dimensions
    high = torch.randn(400, 64)
    assert 3.0 < need.effective_rank(low) < 4.5
    assert need.saturation(low) < 0.1 < 0.8 < need.saturation(high)
    assert need.saturation(torch.randn(100, 64)) is None    # too few rows to tell


def test_the_neediest_part_the_night_can_grow_is_chosen(trainer):
    from brain.growth import measure

    ledger = need.Ledger()
    for value in [3.0, 2.0] + [1.9] * 16:
        ledger.observe("world", value)
    seen = need.Measured(saturation={"prefrontal_cortex.workspace": 0.2}, reached=["cerebellum", "prefrontal_cortex"])

    class Store:
        capacity = 100

        def __len__(self):
            return 99

    found = need.needs(trainer.model, ledger, seen, stores=[Store()], plateaued=True)
    by_part = {n.part: n for n in found}
    assert by_part["cerebellum"].asks == "deepen" and by_part["cerebellum"].score > 0.5
    assert by_part["memory"].asks == "memory" and by_part["memory"].score > 0.8
    # A region the night's moments did not reach waits for the day.
    sensed = [n for n in found if n.part not in ("cerebellum", "prefrontal_cortex", "workspace", "memory",
                                                 "pathways", "self_cortex") and n.score > 0]
    assert all(n.waits for n in sensed)
    tuner = Tuner()
    tuner.set_budget(measure(trainer))
    for _ in range(3):
        tuner.credit("steady", {"kept": True, "learned": 0.001, "forgetting": 0.0})
    plan, why, chosen = tuner.choose_by_need(trainer.model, trainer.cfg, found, [Store()])
    assert chosen.part == found[0].part and plan == tuner.plan_for(found[0]), why
    region = need.Need("cerebellum", 0.9, "widen", why="saturated")
    assert tuner.plan_for(region) == "widen_region" and PLANS["widen_region"].grow == "widen_region"
    # Below the floor, or waiting, nothing is asked for; before practice stops paying only an urgent need.
    assert tuner.choose_by_need(trainer.model, trainer.cfg, [need.Need("cerebellum", 0.4, "deepen")]) is None
    assert tuner.choose_by_need(trainer.model, trainer.cfg,
                                [need.Need("visual_cortex", 0.9, "deepen", waits="closed")]) is None
    fresh = Tuner()
    fresh.set_budget(measure(trainer))
    assert fresh.choose_by_need(trainer.model, trainer.cfg, [need.Need("cerebellum", 0.6, "deepen")]) is None
    assert fresh.choose_by_need(trainer.model, trainer.cfg, [need.Need("cerebellum", 0.9, "deepen")])[0] == "grow_region"


def test_no_ceiling_but_the_budget(trainer):
    from brain.growth import measure

    tuner = Tuner()
    tuner.set_budget(measure(trainer))
    for _ in range(3):
        tuner.credit("steady", {"kept": True, "learned": 0.001, "forgetting": 0.0})
    tuner.max_layers = len(trainer.model.prefrontal_cortex.workspace.layers)   # an old tuner's ceiling
    assert tuner.can_grow(trainer.model, trainer.cfg)[0]
    restored = Tuner()
    restored.load_state({**tuner.state(), "max_layers": 1})
    assert restored.max_layers == 0
    assert not hasattr(ops, "MAX_WIDTH_RATIO")
    ffn = ops._swiglu(trainer.model.prefrontal_cortex.workspace.layers[-1])
    hidden = ffn.down_proj.in_features
    growth = ops.widen(trainer, units=4 * hidden)          # past the old 4x ceiling: fits the budget
    assert growth.after["ffn_hidden"] == 5 * hidden
    growth.take_back()


def test_the_night_grows_the_region_that_needs_it_and_says_so(trainer, journal, text_dir):
    from brain.agency.night import tune_phase
    from brain.growth import measure

    tuner = Tuner()
    for _ in range(3):
        tuner.credit("steady", {"kept": True, "learned": 0.001, "forgetting": 0.0})
    checkpoint = journal.parent / "life.pt"
    ledger = need.Ledger.beside(checkpoint)
    for value in [3.0, 2.0] + [1.9] * 16:
        ledger.observe("world", value)                     # the cerebellum is stuck
    ledger.save()
    rows = []
    run = tune_phase(trainer, journal, text_dir, tuner, checkpoint=checkpoint, measure=lambda: measure(trainer),
                     record=rows.append, **QUICK)
    result = run(0.3)
    assert "need:" in result["summary"] and any(r["part"] == "cerebellum" for r in result["need"])
    assert result["plan"] == "grow_region", result["summary"]
    assert "its cerebellum" in result["summary"]
    if any(g.kind == "deepen_region" and not g.undone for g in trainer.growths):
        assert rows and rows[-1]["need"]["part"] == "cerebellum"
    kept = json.loads(Path(str(checkpoint) + ".need.json").read_text())["streams"]
    assert kept["world"]["visits"] == 18 and "moments_world" in kept
    # With no room, it says it is full and what would let it grow; with room again, that goes.
    tight = Tuner()
    for _ in range(3):
        tight.credit("steady", {"kept": True, "learned": 0.001, "forgetting": 0.0})
    run = tune_phase(trainer, journal, text_dir, tight, checkpoint=checkpoint,
                     measure=lambda: measure(trainer, cap_gb=1e-9), **QUICK)
    result = run(0.3)
    assert "full:" in result["summary"] and need.read_full(checkpoint)["next"]
    assert need.full_lines(need.read_full(checkpoint))[1].startswith("next: about")
    need.clear_full(checkpoint)
    assert need.read_full(checkpoint) is None
