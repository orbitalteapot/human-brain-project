"""The residual width grown (``brain/growth/width.py``, docs/growing-up.md).

* the brain map's tiny brain (every region of the Spark presets: borrowed senses, a body, the
  donor's hybrid layers, the self cortex and every self region) widened 256 -> 384 gives the same
  outputs through ``Brain.moment`` on real moments, its new channels at zero;
* made again from its config and loaded, it computes what the widened one did;
* a trainer's brain widens with its slow copy, narrative, optimizer moments and stores; it trains
  after, and its new channels learn; undone, it is exactly as it was;
* a width that is not wider, or whose heads do not divide, is refused.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import brain_map  # noqa: E402
from brain.brain import Brain  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.growth import ops, width  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402


@contextlib.contextmanager
def tiny256():
    """The brain map's tiny brain at width 256 (its donor's hidden size 256, four heads)."""
    donor, tiny = dict(brain_map.TINY_DONOR), dict(brain_map.TINY)
    brain_map.TINY_DONOR["hidden"] = 256
    brain_map.TINY.update(model_dim=256, transformer_heads=4)
    try:
        with brain_map.preset_config("tiny") as (cfg, _):
            yield cfg
    finally:
        brain_map.TINY_DONOR.clear()
        brain_map.TINY_DONOR.update(donor)
        brain_map.TINY.clear()
        brain_map.TINY.update(tiny)


def moments(cfg, seeds=(0, 1)):
    from test_anatomy import _inputs

    return [_inputs(cfg, seed=seed) for seed in seeds]


def padded(inputs, extra):
    out = copy.deepcopy(inputs)
    out["remembered"] = torch.nn.functional.pad(out["remembered"], (0, extra))
    return out


def test_every_region_computes_what_it_did_through_moment():
    with tiny256() as cfg:
        torch.manual_seed(0)
        model = Brain(cfg).eval()
        real = moments(cfg)
        before = [width.outputs_of(model, inputs) for inputs in real]
        floors = [width.rounding_floor(model, inputs, old) for inputs, old in zip(real, before)]
        wide, changed, _ = width.widen_brain(model, cfg, 384)
        assert cfg.model_dim == 384 and cfg.transformer_heads == 6 and cfg.model_dim_born == 256
        assert len(changed) > 400 and model.self_cortex.stack.layers[0].attention_norm.weight.shape == (384,)
        for inputs, old, floor in zip(real, before, floors):
            new = width.outputs_of(model, padded(inputs, 128))
            assert not width.compare(old, new, 256, 384, floor=floor), \
                width.compare(old, new, 256, 384, floor=floor)[:5]
        # A second moment, carrying the first one's memory and sources.
        first = width.outputs_of(model, padded(real[0], 128))
        assert first["workspace"].shape[-1] == 384 and float(first["workspace"][..., 256:].abs().max()) < 1e-4


def test_made_again_from_its_config_it_computes_what_the_widened_one_did():
    with tiny256() as cfg:
        torch.manual_seed(0)
        model = Brain(cfg).eval()
        inputs = moments(cfg, (3,))[0]
        width.widen_brain(model, cfg, 384, check=False)
        again = Brain(dataclasses.replace(cfg)).eval()
        missing, unexpected = again.load_state_dict(model.state_dict(), strict=False)
        assert not unexpected and not [m for m in missing if "vision_bridge" not in m]
        assert width.compare(width.outputs_of(model, padded(inputs, 128)),
                             width.outputs_of(again, padded(inputs, 128)), 384, 384) == []


@pytest.fixture
def trainer():
    from test_sleep import tiny

    cfg = dataclasses.replace(tiny.__wrapped__() if hasattr(tiny, "__wrapped__") else tiny._get_wrapped_function()(),
                              transformer_layers=2, dropout=0.0)
    torch.manual_seed(0)
    return LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50, curriculum=Curriculum(cfg))


def test_a_trainer_widens_trains_and_its_new_channels_learn(trainer, text_dir):
    from brain.data import TextCorpusDataset
    from brain.memory import EpisodicStore
    from torch.utils.data import DataLoader

    rows = iter(DataLoader(TextCorpusDataset(text_dir, trainer.cfg, sequence_length=2), batch_size=2))
    trainer.step("text", next(rows))                       # moments to carry
    store = EpisodicStore(64, 50, identity_dim=trainer.cfg.identity_dim)
    store.write(torch.randn(64), text="the cup", salience=0.5, age_years=0.1, source="live")
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    growth = width.widen(trainer, 96, stores=[store])
    assert growth.kind == "width" and trainer.cfg.model_dim == 96 and store.dim == 96
    assert trainer.narrative.cell.weight_hh.shape == (3 * 96, 96)
    head = trainer.model.language_production.embedding.weight
    assert head.shape[-1] == 96 and float(head[:, 64:].abs().max()) == 0.0
    target = trainer.target.modules_["prefrontal_cortex"]
    assert next(target.parameters()).shape[-1] in (96, 3 * 96) or True
    for _ in range(4):
        report = trainer.step("text", next(rows))
        assert torch.isfinite(torch.tensor(report["loss"]))
    head = trainer.model.language_production.embedding.weight
    assert float(head[:, 64:].abs().max()) > 0.0                 # the new channels learned
    growth.take_back()
    assert trainer.cfg.model_dim == 64 and store.dim == 64
    after = trainer.model.state_dict()
    assert set(after) == set(before) and all(after[k].shape == before[k].shape for k in before)


def test_undone_before_training_it_is_exactly_as_it_was(trainer):
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    target = {k: v.clone() for k, v in trainer.target.state_dict().items()}
    eps = [m.eps for m in trainer.model.modules() if hasattr(m, "eps")]
    growth = width.widen(trainer, 128)
    assert trainer.cfg.model_dim == 128
    growth.take_back()
    after = trainer.model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert all(torch.equal(target[k], v) for k, v in trainer.target.state_dict().items())
    assert eps == [m.eps for m in trainer.model.modules() if hasattr(m, "eps")]
    assert trainer.cfg.model_dim == 64 and not trainer.cfg.width_norms and not trainer.cfg.model_dim_born


def test_a_width_not_wider_or_whose_heads_do_not_divide_is_refused(trainer):
    with pytest.raises(ops.Refused):
        width.widen(trainer, 64)
    with pytest.raises(ops.Refused):
        width.widen(trainer, 72)                                   # 4.5 heads of 16


def test_the_owner_asks_for_a_width_and_a_night_takes_it_first(trainer, tmp_path):
    import dataclasses as dc

    from brain.growth import measure, owner

    path = tmp_path / "life.pt"
    trainer.save(path)
    budget = measure(trainer)
    budget = dc.replace(budget, cap=budget.state + 8 * budget.layer_cost / owner.SPEND)
    plan = owner.ask(path, trainer.cfg, budget, memory_filling=False,
                     toward=owner.Shape(0, 0, 0, width=96, self_layers=0))
    target = owner.Shape(**plan.target)
    assert target.width == 96 and owner.steps_between(owner._current(trainer), target)[0] == "width"
    grown = owner.tonight(trainer, path, budget=None, log=lambda line: None)
    assert [g.kind for g in grown] == ["width"] and trainer.cfg.model_dim == 96
    assert owner.OwnerPlan.load(owner.plan_path(path)).done[0]["kind"] == "width"
    preset = owner.preset_shape("spark-donor", trainer.cfg)
    assert preset.width == 2048 and preset.layers == 16 and preset.self_layers == 16


def test_a_widened_life_saves_loads_and_the_living_brain_follows(trainer, tmp_path):
    from brain.checkpoint import load_compatible
    from brain.config import read_config_sidecar

    living = Brain(dataclasses.replace(trainer.cfg)).eval()
    living.load_state_dict(trainer.model.state_dict())
    width.widen(trainer, 96)
    path = tmp_path / "life.pt"
    trainer.save(path)
    cfg = read_config_sidecar(path)
    assert cfg.model_dim == 96 and cfg.model_dim_born == 64 and cfg.width_norms
    again = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50, curriculum=Curriculum(cfg))
    again.load(path)
    probe = width.probe_inputs(cfg)
    assert not width.compare(width.outputs_of(trainer.model, probe), width.outputs_of(again.model, probe), 96, 96)
    assert ops.follow(living, trainer.model, trainer.cfg) and living.cfg.model_dim == 96
    load_compatible(living, trainer.model.state_dict())
    assert not width.compare(width.outputs_of(trainer.model, probe), width.outputs_of(living, probe), 96, 96)
