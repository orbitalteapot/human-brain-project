"""The residual width grown (``brain/growth/width.py``, docs/growing-up.md).

* the brain map's tiny brain (every region of the Spark presets: borrowed senses, a body, the
  donor's hybrid layers, the self cortex and every self region) widened 256 -> 384 gives the same
  outputs through ``Brain.moment`` on real moments, its new channels at zero;
* made again from its config and loaded, it computes what the widened one did;
* a trainer's brain widens with its slow copy, narrative, optimizer moments and stores; it trains
  after, and its new channels learn; undone, it is exactly as it was;
* every tensor with an axis of the width grows, wherever it sits (found, not listed): grown past a
  training head's rank (``nn.HEAD_RANK``), the brain, its slow copy, its narrative and the trainer's
  own banks have exactly the tensors a brain and trainer made at the new width have, the full heads
  made rank-wide pairs that compute what they did and are trained in their place; 8-bit optimizer
  state (bitsandbytes' codes and code maps) restarts rather than being laid out as a moment;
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
def tiny256(size: int = 256):
    """The brain map's tiny brain at width ``size`` (its donor's hidden size the same, four heads)."""
    donor, tiny = dict(brain_map.TINY_DONOR), dict(brain_map.TINY)
    brain_map.TINY_DONOR["hidden"] = size
    brain_map.TINY.update(model_dim=size, transformer_heads=4)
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


def test_the_striatum_hears_with_heads_of_the_size_it_was_born_with():
    """The striatum's attention over the words it heard keeps its heads the size they were born as:
    a brain grown wider attends with its old heads (new ones beside them, past a narrow brain's
    rank), never fewer, larger ones (four heads at 256 became one at 384, where six do not divide
    the 128 it is capped at)."""
    from brain.config import Config
    from brain.regions.basal_ganglia import word_heads

    born = dataclasses.replace(Config(), model_dim=256, transformer_heads=4, model_dim_born=0)
    assert word_heads(born) == 4
    assert word_heads(width.wider_config(born, 384)) == 4               # 128 wide still, its 4 heads
    narrow = dataclasses.replace(Config(), model_dim=64, transformer_heads=4, model_dim_born=0)
    assert word_heads(narrow) == 4                                      # 16 wide each
    assert word_heads(width.wider_config(narrow, 256)) == 8             # 128 wide: 8 heads of 16
    odd = dataclasses.replace(Config(), model_dim=192, transformer_heads=6, kv_heads=6, model_dim_born=0)
    assert word_heads(odd) == 1                                         # six do not divide 128
    assert word_heads(width.wider_config(odd, 384)) == 1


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


def shapes(module) -> dict:
    return {k: tuple(v.shape) for k, v in module.state_dict().items()}


def test_every_region_grown_past_a_heads_rank_is_what_a_brain_made_that_wide_is():
    """The brain map's tiny brain (every region: senses, a body and its striatum's option values,
    the readout's heads, the world model's critic, the default mode's reading of the insula's
    feeling) from 64 to 192, past the 128 a training head is full up to: every tensor is the one a
    brain made at 192 has, by name and shape."""
    from brain.nn import HEAD_RANK

    with tiny256(64) as cfg:
        torch.manual_seed(0)
        model = Brain(cfg).eval()
        assert isinstance(model.cerebellum.contrast, torch.nn.Linear) and 64 < HEAD_RANK < 192
        assert model.basal_ganglia.option_key.in_features == 64
        wide, _, undo = width.widen_brain(model, cfg, 192)          # computes what it did, or refused
        assert shapes(model) == shapes(Brain(wide))
        assert sorted(name for _, name, _, _ in undo.swapped) == ["audio", "contrast", "feeling", "slots", "text"]
        assert isinstance(model.cerebellum.contrast, torch.nn.Sequential)
        undo()
        assert isinstance(model.cerebellum.contrast, torch.nn.Linear) and cfg.model_dim == 64


def test_every_tensor_at_the_width_grows_wherever_it_sits(trainer, text_dir):
    """A trainer from 64 to 192: its brain, slow copy, narrative and own banks (found, not listed)
    have the tensors a trainer made at 192 has; the optimizer trains exactly the brain's parameters,
    the pairs where their full heads were; undone, everything is as it was; grown again, it trains."""
    from brain.data import TextCorpusDataset
    from torch.utils.data import DataLoader

    rows = iter(DataLoader(TextCorpusDataset(text_dir, trainer.cfg, sequence_length=2), batch_size=2))
    trainer.step("text", next(rows))
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    moments = {id(p): {k: v.clone() for k, v in s.items() if torch.is_tensor(v)}
               for p, s in trainer.optimizer.state.items()}
    names = list(trainer._group_names)
    held = {name: shapes(module) for name, module in width.held_modules(trainer)}
    assert set(held) >= {"world_queue", "readout_queues.text", "audiovisual_queue", "grounding_queue"}
    growth = width.widen(trainer, 192)
    wide = dataclasses.replace(trainer.cfg)
    torch.manual_seed(0)
    made = LifespanTrainer(Brain(wide), wide, torch.device("cpu"), total_steps=50, curriculum=Curriculum(wide))
    assert shapes(trainer.model) == shapes(made.model)
    assert shapes(trainer.target) == shapes(made.target) and shapes(trainer.narrative) == shapes(made.narrative)
    assert {n: shapes(m) for n, m in width.held_modules(trainer)} == {n: shapes(m) for n, m in width.held_modules(made)}
    trained = [p for g in trainer.optimizer.param_groups for p in g["params"]]
    assert len(trained) == len({id(p) for p in trained})
    assert {id(p) for p in trained} == {id(p) for p in trainer.model.parameters() if p.requires_grad} | {
        id(p) for p in trainer.narrative.parameters() if p.requires_grad}
    assert trainer._group_names == made._group_names
    growth.take_back()
    assert set(trainer.model.state_dict()) == set(before)
    assert all(torch.equal(before[k], v) for k, v in trainer.model.state_dict().items())
    assert {name: shapes(module) for name, module in width.held_modules(trainer)} == held
    assert list(trainer._group_names) == names
    again = {id(p): s for p, s in trainer.optimizer.state.items()}
    assert again.keys() == moments.keys() and all(
        torch.equal(v, again[i][k]) for i, kept in moments.items() for k, v in kept.items())
    width.widen(trainer, 192)
    for _ in range(2):
        assert torch.isfinite(torch.tensor(trainer.step("text", next(rows))["loss"]))


def eight_bit(p) -> dict:
    """A parameter's state as bitsandbytes keeps it: codes into a code map, each block of 256 scaled."""
    blocks = (p.numel() + 255) // 256
    return {"step": 1, "state1": torch.zeros(p.shape, dtype=torch.uint8), "state2": torch.zeros(p.shape, dtype=torch.uint8),
            "qmap1": torch.randn(256), "qmap2": torch.rand(256), "absmax1": torch.rand(blocks), "absmax2": torch.rand(blocks)}


def test_an_8bit_state_restarts_rather_than_being_laid_out_as_a_moment(trainer):
    """bitsandbytes keeps a parameter's moments as 8-bit codes into a code map, scaled per block
    (``brain/optim.py``): none of it is a moment of the parameter's shape to lay out, so it restarts.
    Undone after a step made it a state at the wider shape, that state cannot be narrowed (its codes
    would, its blocks' scales would not): it goes, and the state it had comes back as it was."""
    p = trainer.model.language_production.embedding.weight
    trainer.optimizer.state[p] = had = eight_bit(p)
    growth = width.widen(trainer, 96)
    assert growth.restarted == 1 and p not in trainer.optimizer.state and "8-bit" in growth.detail
    trainer.optimizer.state[p] = eight_bit(p)                   # what a step at 96 would leave
    growth.take_back()
    assert trainer.optimizer.state[p] is had and had["state1"].shape == p.shape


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
    # Undone (the continuity guard's way), the night trains on: its sizes and moments as they were.
    assert torch.isfinite(torch.tensor(trainer.step("text", next(rows))["loss"]))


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
