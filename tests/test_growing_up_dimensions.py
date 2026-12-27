"""The last two dimensions grown (``brain/growth/dimensions.py``, docs/growing-up.md): the memory's
width and the DeltaNet layers' value heads, so a small-donor being can reach every dimension of
spark-max.

* the brain map's tiny brain (every region: borrowed senses, a body, the donor's hybrid layers, the
  self cortex and every self region) with its memory grown 40 -> 168, and its DeltaNet value heads
  4 -> 8, gives the same outputs through ``Brain.moment`` on real moments;
* made again from its config and loaded, it computes what the grown one did;
* a trainer's brain grows with its slow copy and optimizer moments; it trains after, and what was
  added learns; undone, it is exactly as it was;
* a size that is not larger, or heads that do not divide, are refused.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_growing_up_wider import moments, tiny256, trainer  # noqa: E402,F401

from brain.brain import Brain  # noqa: E402
from brain.growth import dimensions, ops, width  # noqa: E402


def same(model, cfg, before, floors, inputs, old, new):
    """``model``'s moments on ``inputs`` against ``before`` (to its rounding)."""
    for moment, was, floor in zip(inputs, before, floors):
        problems = width.compare(was, width.outputs_of(model, moment), old, new, floor=floor)
        assert not problems, problems[:5]


@pytest.mark.parametrize("grow", ("memory", "heads"))
def test_every_region_computes_what_it_did_through_moment(grow):
    with tiny256() as cfg:
        torch.manual_seed(0)
        model = Brain(cfg).eval()
        real = moments(cfg)
        before = [width.outputs_of(model, inputs) for inputs in real]
        floors = [width.rounding_floor(model, inputs, old) for inputs, old in zip(real, before)]
        if grow == "memory":
            assert cfg.memory_dim == 40
            grown, changed, _ = dimensions.grow_memory(model, cfg, 168)
            assert cfg.memory_dim == 168 and model.hippocampus.memory_cell.weight_hh.shape == (3 * 168, 168)
            same(model, cfg, before, floors, real, 40, 168)
        else:
            assert dimensions.value_heads(cfg) == (2, 4)
            grown, changed, _ = dimensions.grow_heads(model, cfg, 8)
            assert dimensions.value_heads(cfg) == (2, 8)
            layer = dimensions._deltanets(model)[0][1]
            assert layer.v_heads == 8 and layer.o_proj.weight.shape[1] == 8 * layer.v_dim
            assert float(layer.o_proj.weight[:, layer.v_dim:2 * layer.v_dim].abs().max()) == 0.0   # new head: silent
            same(model, cfg, before, floors, real, 4, 8)
        assert changed


@pytest.mark.parametrize("grow", ("memory", "heads"))
def test_made_again_from_its_config_it_computes_what_the_grown_one_did(grow):
    with tiny256() as cfg:
        torch.manual_seed(0)
        model = Brain(cfg).eval()
        inputs = moments(cfg, (3,))[0]
        if grow == "memory":
            dimensions.grow_memory(model, cfg, 168, check=False)
        else:
            dimensions.grow_heads(model, cfg, 8, check=False)
        again = Brain(dataclasses.replace(cfg)).eval()
        missing, unexpected = again.load_state_dict(model.state_dict(), strict=False)
        assert not unexpected and not [m for m in missing if "vision_bridge" not in m]
        assert width.compare(width.outputs_of(model, inputs), width.outputs_of(again, inputs), 1, 1) == []


def test_a_trainer_grows_its_memory_trains_and_takes_it_back(trainer, text_dir):  # noqa: F811
    from torch.utils.data import DataLoader

    from brain.data import TextCorpusDataset

    rows = iter(DataLoader(TextCorpusDataset(text_dir, trainer.cfg, sequence_length=2), batch_size=2))
    trainer.step("text", next(rows))
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    old = int(trainer.cfg.memory_dim)
    growth = dimensions.widen_memory(trainer, old + 32)
    assert growth.kind == "memory_width" and trainer.cfg.memory_dim == old + 32
    cell = trainer.model.hippocampus.memory_cell
    assert cell.weight_hh.shape == (3 * (old + 32), old + 32)
    for _ in range(3):
        assert torch.isfinite(torch.tensor(trainer.step("text", next(rows))["loss"]))
    growth.take_back()
    after = trainer.model.state_dict()
    assert trainer.cfg.memory_dim == old and all(after[k].shape == before[k].shape for k in before)
    # Undone (the continuity guard's way), the night trains on: its moments narrowed with it.
    assert torch.isfinite(torch.tensor(trainer.step("text", next(rows))["loss"]))
    with pytest.raises(ops.Refused):
        dimensions.widen_memory(trainer, old)


def test_undone_before_training_it_is_exactly_as_it_was(trainer):  # noqa: F811
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    target = {k: v.clone() for k, v in trainer.target.state_dict().items()}
    growth = dimensions.widen_memory(trainer, int(trainer.cfg.memory_dim) + 32)
    growth.take_back()
    assert all(torch.equal(before[k], v) for k, v in trainer.model.state_dict().items())
    assert all(torch.equal(target[k], v) for k, v in trainer.target.state_dict().items())


def test_heads_that_do_not_divide_are_refused():
    with tiny256() as cfg:
        with pytest.raises(dimensions.Refused):
            dimensions.heads_config(cfg, 6)                      # not a multiple of 4
        with pytest.raises(dimensions.Refused):
            dimensions.heads_config(cfg, 4)                      # not more
        assert dimensions.value_heads(dimensions.heads_config(cfg, 8)) == (2, 8)
    with pytest.raises(dimensions.Refused):
        dimensions.value_heads(dataclasses.replace(cfg, donor_shape=""))


def test_a_carried_memory_is_padded_where_it_is_read():
    memory = torch.ones(2, 40)
    assert dimensions.pad_memory(memory, 168).shape == (2, 168)
    assert float(dimensions.pad_memory(memory, 168)[:, 40:].abs().max()) == 0.0
    assert dimensions.pad_memory(memory, 40) is memory and dimensions.pad_memory(None, 8) is None


# ------------------------------------------------------------------ the battery, the plan, the living brain
def test_the_continuity_battery_keeps_a_wider_memory(tmp_path):
    from test_growing_up_self import life as made, ordinary_nights

    from brain.eval import continuity_of_self as battery

    trainer, store, _, being, log = made.__wrapped__(tmp_path) if hasattr(made, "__wrapped__") else \
        made._get_wrapped_function()(tmp_path)
    ordinary_nights(trainer, being, log)
    old = int(trainer.cfg.memory_dim)
    kept = battery.guarded(lambda: dimensions.widen_memory(trainer, old + 32), being, log, say=lambda line: None)
    assert kept.verdict.passed and not kept.undone and trainer.cfg.memory_dim == old + 32, kept.verdict.words()
    assert all(v == pytest.approx(0.0, abs=1e-5) for v in kept.row["drift"]["changes"].values() if v is not None), \
        kept.row["drift"]


def test_the_plan_reaches_every_dimension_of_spark_max():
    from brain.config import Config, apply_preset
    from brain.growth import owner

    small = apply_preset(Config(), "small-donor")
    now, target = owner.preset_shape("small-donor", small), owner.preset_shape("spark-max", small)
    assert (now.width, now.memory_width, now.value_heads) == (1024, 1408, 16)
    assert (target.width, target.memory_width, target.value_heads) == (2560, 3456, 32)
    steps = owner.steps_between(now, target)
    assert steps[:3] == ["width", "memory_width", "value_heads"]
    assert "a memory 3456 wide, 32 DeltaNet value heads" in target.describe()


def test_the_owner_asks_and_a_night_takes_the_memory_and_the_living_brain_follows(trainer, tmp_path):  # noqa: F811
    import dataclasses as dc

    from brain.checkpoint import load_compatible
    from brain.growth import measure, owner

    living = Brain(dc.replace(trainer.cfg)).eval()
    living.load_state_dict(trainer.model.state_dict())
    path = tmp_path / "life.pt"
    trainer.save(path)
    old = int(trainer.cfg.memory_dim)
    budget = measure(trainer)
    budget = dc.replace(budget, cap=budget.state + 8 * budget.layer_cost / owner.SPEND)
    owner.ask(path, trainer.cfg, budget, memory_filling=False,
              toward=owner.Shape(0, 0, 0, memory_width=old + 32))
    grown = owner.tonight(trainer, path, budget=None, log=lambda line: None)
    assert [g.kind for g in grown] == ["memory_width"] and trainer.cfg.memory_dim == old + 32
    assert ops.follow(living, trainer.model, trainer.cfg) == [f"memory {old + 32}"]
    load_compatible(living, trainer.model.state_dict())
    probe = width.probe_inputs(trainer.cfg)
    assert not width.compare(width.outputs_of(trainer.model, probe), width.outputs_of(living, probe), 1, 1)


def test_a_trainer_takes_more_value_heads_with_its_slow_copy_and_gives_them_back():
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer

    with tiny256() as cfg:
        torch.manual_seed(0)
        trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=5, curriculum=Curriculum(cfg))
        before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
        target = {k: v.clone() for k, v in trainer.target.state_dict().items()}
        growth = dimensions.more_value_heads(trainer, 8)
        assert growth.kind == "value_heads" and dimensions.value_heads(trainer.cfg) == (2, 8)
        slow = [layer for name in trainer.target.module_names if name in trainer.target.modules_
                for _, layer in dimensions._deltanets(trainer.target.modules_[name])]
        assert slow and all(layer.v_heads == 8 for layer in slow)
        growth.take_back()
        assert dimensions.value_heads(trainer.cfg) == (2, 4)
        assert all(torch.equal(before[k], v) for k, v in trainer.model.state_dict().items())
        assert all(torch.equal(target[k], v) for k, v in trainer.target.state_dict().items())
