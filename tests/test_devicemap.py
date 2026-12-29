"""The whole brain cut across a machine's cards (``brain/growth/stages.py``,
``brain/regionparallel/devicemap.py``), with CPU stand-ins for the cards.

No GPU here: every "card" is the CPU, and what is checked is where each module was put and every move
between cards. A test's mover counts each crossing and marks the tensor it gives with the card it went
to; ``Cards`` (a torch function mode) follows every tensor's card through every operation and fails
an operation given tensors of two cards (what a GPU would refuse), so the brain's glue is held to the
cards as it would be on real ones. Held here:

* every large stack is cut into layers and every region placed whole, the regions that share a
  parameter together, the regions on the life's card first; a part no card holds is refused with its
  name; the growing stacks stay on the life's machine; each card's share by its speed within its memory;
* the machines' budget counts the whole brain where the workspace's stages alone could not;
* a step across five stand-in cards is the one-card step in float64, to its last bits (a donor brain
  living in a world: its senses, its language's donor layers, every region), and nothing mixes cards;
* growth lands on a card and the cut moves whole layers with their slow copy and moments, the next
  step still the one-card step;
* a checkpoint stays one brain: saved across cards it loads on one, and one card's loads across them;
* by day the living brain runs across the cards a moment at a time, its words the same;
* the night on a machine's cards places the whole brain before its trainer exists.
"""

from __future__ import annotations

import collections
import copy
import dataclasses
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_leaves
from torch.utils.weak import WeakTensorKeyDictionary

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_embodiment import tiny  # noqa: E402

from brain.brain import Brain  # noqa: E402
from brain.growth import stages  # noqa: E402
from brain.regionparallel import devicemap  # noqa: E402

GB = 1e9
#: A tiny made-up donor of hybrid blocks (``tests/test_cpu_life.py``'s shape): six layers, three of
#: linear attention to one of full attention.
ARCH = {"shape": {"hidden": 64, "intermediate": 128, "heads": 4, "kv_heads": 2, "head_dim": 16, "rotary_dim": 4,
                  "rope_theta": 10000.0, "eps": 1e-6, "attention_bias": False, "linear_k_heads": 2,
                  "linear_v_heads": 4, "linear_k_dim": 8, "linear_v_dim": 8, "conv_kernel": 4},
        "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 2,
        "vocab_size": 256, "tie": True}


def donor_cfg():
    """A tiny brain with a body, whose language is a tiny donor's: reading's two hybrid layers, speech's
    six, the workspace's and the self cortex's two; plain AdamW, no dropout."""
    from brain.regions import donor

    cfg = dataclasses.replace(tiny("text,scene"), language_init="donor:tiny-test-donor", transformer_layers=2,
                              text_encoder_layers=2, use_8bit_optimizer=False, dropout=0.0,
                              visual_mask_ratio=0.0, audio_mask_ratio=0.0)
    cfg.donor_shape = donor.record(cfg, ARCH)
    return cfg


@pytest.fixture
def float64(monkeypatch):
    """This test in float64, every part of the brain (``tests/core_night_run.py``'s ``exact``), put back after."""
    from torch import nn

    from brain import config
    from brain.selfhood import introspection, system

    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    monkeypatch.setitem(config.PARAM_DTYPES, "fp32", torch.float64)
    narrow = torch.Tensor.float

    def at_least_float32(self, memory_format=torch.preserve_format):
        return self if self.dtype == torch.float64 else narrow(self, memory_format=memory_format)

    monkeypatch.setattr(torch.Tensor, "float", at_least_float32)
    for pinned in (introspection.RunningStandardiser, system.SelfSystem):
        monkeypatch.setattr(pinned, "_apply", nn.Module._apply)
    yield
    torch.set_default_dtype(before)


class Cards(TorchFunctionMode):
    """Each tensor's card, as the placement put it and as every operation carries it: an operation given
    tensors of two cards is a fault (a GPU refuses it). The ``_foreach`` operations are checked item by
    item (torch groups their lists by device); a tensor made from nothing (``zeros``) has no card yet."""

    def __init__(self):
        super().__init__()
        self.labels = WeakTensorKeyDictionary()
        self.faults: list = []
        self.ops = 0

    def mark(self, placement) -> "Cards":
        """Every parameter and buffer of the placement's brains marked with its module's card."""
        for root, _ in placement._roots():
            for module in root.modules():
                label = module.__dict__.get("_hbp_label", placement.home)
                for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
                    self.labels[tensor] = label
        return self

    def mover(self, tensor, device, source, destination):
        """A move between cards: an alias of the tensor (autograd follows it), marked with where it went."""
        out = tensor.view_as(tensor)
        self.labels[out] = destination
        return out

    def _cards(self, values) -> set:
        found = set()
        for leaf in tree_leaves(values):
            if isinstance(leaf, torch.Tensor):
                card = self.labels.get(leaf)
                if card is not None:
                    found.add(card)
        return found

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        self.ops += 1
        name = getattr(func, "__name__", str(func))
        if name.startswith("_foreach"):
            lists = [a for a in args if isinstance(a, (list, tuple))]
            for items in zip(*lists):
                if len(self._cards(items)) > 1:
                    self._fault(name, self._cards(items))
            found = set()
        else:
            found = self._cards((args, kwargs))
            if len(found) > 1:
                self._fault(name, found)
        out = func(*args, **kwargs)
        if len(found) == 1:
            card = next(iter(found))
            for leaf in tree_leaves(out):
                if isinstance(leaf, torch.Tensor) and leaf not in self.labels:
                    self.labels[leaf] = card
        return out

    def _fault(self, name, found) -> None:
        where = [f for f in traceback.extract_stack(limit=14)[:-2] if "/brain/" in f.filename]
        self.faults.append((name, tuple(sorted(found)),
                            f"{where[-1].filename.split('/brain/')[-1]}:{where[-1].lineno}" if where else "?"))


def stand_in(labels) -> dict:
    """Every label's card is this CPU."""
    return {label: torch.device("cpu") for label in labels}


def five_cards(cfg, model):
    """The donor brain's map on five stand-in cards of a fifth of it each (its parameters at 4 bytes), by
    the planner, its regions on the first cards and its stacks spread."""
    units = stages.inventory(model, cfg)
    total = stages.parameters(units) * 4.0
    rooms = [stages.Room(f"card{i}", capacity=0.3 * total, speed=1.0, machine="pc") for i in range(5)]
    plan = stages.place(units, rooms, lambda unit, position: unit.params * 4.0)
    assert plan.fits, plan.why
    return stages.device_map(plan, ["cpu"] * 5, [r.label for r in rooms]), plan


def trainer_for(cfg, model):
    """A trainer of ``model`` as the tests make one."""
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer

    return LifespanTrainer(model, cfg, torch.device("cpu"), total_steps=50, curriculum=Curriculum(cfg))


def pair(cfg, devmap=None, mover=None):
    """The same brain twice: one trainer on one card (the reference), one placed by ``devmap`` before its
    trainer is made."""
    torch.manual_seed(0)
    reference = trainer_for(cfg, Brain(cfg))
    torch.manual_seed(0)
    model = Brain(cfg)
    placement = devicemap.place(model, devmap, mover=mover, devices=stand_in(devmap.devices))
    split = trainer_for(cfg, model)
    placement.adopt(split)
    return reference, split, placement


def whole(trainer) -> dict:
    """Weights and slow copy, by name."""
    return {**trainer.model.state_dict(), **{f"target.{k}": v for k, v in trainer.target.state_dict().items()}}


def moments(trainer) -> dict:
    """The first Adam moment of every parameter, by name."""
    from brain.optim import adam_moments

    names = {id(p): n for n, p in trainer.model.named_parameters()}
    return {names[id(p)]: adam_moments(s)[0] for p, s in trainer.optimizer.state.items() if id(p) in names}


def largest(a: dict, b: dict) -> float:
    """The largest difference between two dicts of tensors (inf when their names differ)."""
    if set(a) != set(b):
        return float("inf")
    return max((float((a[k].double() - b[k].double()).abs().max()) for k in a if a[k].numel()), default=0.0)


def lived(trainer, seed: int):
    """A stretch of life in two fake worlds and the trainer's step on it: the step's loss."""
    from brain.embodiment.fake_world import FakeWorld
    from brain.embodiment.life import Life

    torch.manual_seed(seed)
    life = Life(trainer, [FakeWorld(seed=0, render=True), FakeWorld(seed=1, render=True)], guidance=0.5)
    batch = life.rollout(length=4)
    torch.manual_seed(seed + 1)
    return float(trainer.step("world", batch)["loss"])


# ------------------------------------------------------------------ the map
def test_every_large_stack_is_cut_and_every_region_placed_whole():
    cfg = donor_cfg()
    torch.manual_seed(0)
    model = Brain(cfg)
    units = stages.inventory(model, cfg)
    layers = [u for u in units if u.kind == "layer"]
    parts = [u for u in units if u.kind == "part"]
    # Every stack in layers, the growing ones first; every region a part.
    assert [u.stack for u in layers][:4] == ["prefrontal_cortex"] * 2 + ["self_cortex"] * 2
    assert {u.stack for u in layers} >= {"language_cortex", "language_production"}
    assert sum(1 for u in layers if u.stack == "language_production") == 6
    assert {p.name for p in parts} >= {"hippocampus", "amygdala", "cerebellum", "language_production"}
    assert stages.parameters(units) == sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Regions that share a parameter are one part (reading's lexicon is speech's with a teacher's vocabulary).
    model.language_cortex.embedding = model.language_production.embedding
    shared = stages.inventory(model, cfg)
    assert "language_cortex+language_production" in {u.name for u in shared}

    rooms = [stages.Room(f"card{i}", capacity=0.3 * stages.parameters(units) * 4, speed=1.0) for i in range(5)]
    plan = stages.place(units, rooms, lambda u, i: u.params * 4.0)
    assert plan.fits and len(plan.used) >= 4
    # The regions on the life's card first (those that stay on its machine before the others), the largest
    # moved off it first.
    home = [u for u in parts if plan.where[u.name] == 0 and not u.home]
    away = [u for u in parts if plan.where[u.name] != 0 and not u.home]
    assert home and away and max(u.params for u in home) <= min(u.params for u in away)
    # Each stack's layers on one contiguous run of cards, in order.
    for stack in {u.stack for u in layers}:
        cards = [plan.where[u.name] for u in layers if u.stack == stack]
        assert cards == sorted(cards)
    # Nothing over a card's room; the map names every layer and every part off the life's card.
    assert all(h <= r.capacity for h, r in zip(plan.held, rooms))
    devmap = stages.device_map(plan, ["cpu"] * 5, [r.label for r in rooms])
    assert all(devmap.label(u.paths[0]) == f"card{plan.where[u.name]}" for u in units if u.kind == "layer")
    assert devmap.stacks["language_production.blocks"] == 6

    # A part larger than every card is refused, named; the sum of the cards is not enough when it is not.
    tight = [stages.Room(f"card{i}", capacity=max(u.params for u in parts) * 2.0, speed=1.0) for i in range(40)]
    refused = stages.place(units, tight, lambda u, i: u.params * 4.0)
    assert not refused.fits and "is placed whole" in refused.why and "no" in refused.why
    small = [stages.Room(f"card{i}", capacity=0.1 * stages.parameters(units) * 4, speed=1.0) for i in range(5)]
    short = stages.place(units, small, lambda u, i: u.params * 4.0)
    assert not short.fits

    # Each card's share by its speed: a card three times as fast holds more of the layers.
    roomy = [stages.Room("a", capacity=10 * GB, speed=3.0), stages.Room("b", capacity=10 * GB, speed=1.0)]
    fast = stages.place(layers, roomy, lambda u, i: u.params * 4.0)
    assert fast.layers_on(0) > fast.layers_on(1) >= 1

    # Across machines the growing stacks and the regions the life reaches directly (or that hold a stack)
    # stay on the life's machine.
    here = sum(u.params for u in units if u.home or u.stack in stages.GROWING) * 4.0
    apart = [stages.Room("here", capacity=1.1 * here, speed=1.0, machine="spark"),
             stages.Room("there", capacity=10 * GB, speed=1.0, machine="spark2", link="10gbe")]
    split = stages.place(units, apart, lambda u, i: u.params * 4.0)
    assert split.fits and split.used == [0, 1]
    assert all(split.where[u.name] == 0 for u in units if u.home or u.stack in stages.GROWING)
    assert any(split.where[u.name] == 1 for u in units if u.kind == "part")       # a region on the other machine
    assert {u.name for u in units if u.home} >= {"cerebellum", "basal_ganglia", "language_production",
                                                  "prefrontal_cortex"}
    assert not next(u for u in units if u.name == "hippocampus").home
    assert "10gbe" in split.crossings()
    # Where the life's machine is full the brain as it is still trains across them, its growing stacks
    # further; a shape it grows to keeps them on the life's machine (where they grow), so it does not.
    apart[0].capacity = (sum(u.params for u in units if u.home)
                         + 0.5 * sum(u.params for u in units if u.stack in stages.GROWING)) * 4.0
    assert not stages.place(units, apart, lambda u, i: u.params * 4.0).fits
    spilled = stages.place(units, apart, lambda u, i: u.params * 4.0, growing_near=False)
    assert spilled.fits and any(spilled.where[u.name] == 1 for u in units if u.stack in stages.GROWING)
    assert all(spilled.where[u.name] == 0 for u in units if u.home)


def test_the_budget_counts_the_whole_brain_where_the_workspace_alone_could_not():
    from brain.growth import owner
    from brain.growth.budget import Budget, CoreBudget, StageRoom
    from brain.growth.partial import ACROSS, plan_night

    # A brain of 4.8B parameters: 0.8B of workspace in 8 layers, 4B of language and regions besides.
    units = [stages.Unit(f"region{i}", "part", [f"region{i}"], 100_000_000) for i in range(16)]
    units += [stages.Unit(f"language_production.blocks.layers.{i}", "layer",
                          [f"language_production.blocks.layers.{i}"], 100_000_000, stack="language_production",
                          index=i, tokens=32) for i in range(24)]
    units += [stages.Unit(f"prefrontal_cortex.workspace.layers.{i}", "layer",
                          [f"prefrontal_cortex.workspace.layers.{i}"], 100_000_000, 100_000_000,
                          stack="prefrontal_cortex", index=i, tokens=32) for i in range(8)]
    head = Budget(device="card 0", total=32 * GB, headroom=1 * GB, neighbours={}, resident={},
                  optimizer="AdamW8bit", bytes_per_parameter=8.0, grown_bytes_per_parameter=8.0,
                  copy_bytes_per_parameter=2.0, trainable=4_800_000_000, per_layer=100_000_000,
                  layer_activation=0.0, unit_parameters=1, unit_activation=0.0, episode_bytes=1.0, layers=8,
                  hidden=1024)
    rooms = [StageRoom(name=f"card {i}", total=32 * GB, headroom=1 * GB, bytes_per_parameter=10.0, gpu=True,
                       speed=1.0) for i in range(1, 8)]
    workspace_only = CoreBudget(spark=head, shards=rooms, layers=8, hidden=1024, dim=256)
    able, why = workspace_only.fits(8, 1024)
    assert not able and "beside the rest of the brain" in why
    whole = stages.brain_budget(head, rooms, units, None, layers=8, hidden=1024, dim=256, windows=0,
                                head_speed=1.0)
    assert whole.fits(8, 1024)[0]
    plan = plan_night(whole)
    assert plan.mode == ACROSS and "card" in plan.reason
    assert whole.room > 0 and whole.layers_left > 0
    from brain.config import Config

    grown = owner.largest(dataclasses.replace(Config(), model_dim=256, workspace_ffn_hidden=1024, transformer_layers=8),
                          whole, memory_filling=False)
    assert grown.layers > 8 and grown.parameters > 4_800_000_000
    # Bounded by the sum of the cards only: more cards, a larger brain.
    more = stages.brain_budget(head, rooms + rooms, units, None, layers=8, hidden=1024, dim=256, windows=0)
    assert more.layers_left > whole.layers_left


# ------------------------------------------------------------------ a step
def test_a_step_across_cards_computes_what_one_card_does(float64):
    cfg = donor_cfg()
    torch.manual_seed(0)
    devmap, plan = five_cards(cfg, Brain(cfg))
    cards = Cards()
    reference, split, placement = pair(cfg, devmap, cards.mover)
    # Every parameter on its card, the brain's and its slow copy's.
    where = placement.where(split.model)
    for unit in plan.units:
        label = f"card{plan.where[unit.name]}"
        for path in unit.paths:
            if path in ("narrative",):
                continue
            assert all(v == label for k, v in where.items() if k.startswith(path + ".")
                       and devmap.label(k.rsplit(".", 1)[0]) == label), path
    # The slow copy's parts where the weights they copy are.
    target = {k[len("modules_."):]: v for k, v in placement.where(split.target).items()}
    assert target and all(label == where[name] for name, label in target.items())
    assert len(set(target.values())) > 1 and len(set(where.values())) == 5
    cards.mark(placement)
    ours = None
    theirs = lived(reference, 3)
    with cards:
        ours = lived(split, 3)
    # The same step: a move between cards is a node of the graph, which may sum a gradient's parts in
    # another order (as the pipeline's micro-batches do): float64's last bits, no more.
    assert abs(ours - theirs) <= 1e-12 * abs(theirs)
    assert largest(whole(reference), whole(split)) < 1e-12          # weights and slow copy
    assert largest(moments(reference), moments(split)) < 1e-12
    assert not cards.faults, collections.Counter(cards.faults).most_common(5)
    crossed = placement.crossed()
    assert crossed["tensors"] > 0 and all(a != b for a, b in (p.split("->") for p in crossed["pairs"]))


# ------------------------------------------------------------------ growth
def test_growth_lands_on_a_card_and_the_cut_moves_whole_layers(float64):
    from brain.growth import ops

    cfg = donor_cfg()
    torch.manual_seed(0)
    devmap, plan = five_cards(cfg, Brain(cfg))
    reference, split, placement = pair(cfg, devmap)
    for trainer in (reference, split):
        lived(trainer, 3)
        ops.deepen(trainer)                                      # a workspace layer, a copy of its last
        ops.widen(trainer, units=64)
        ops.deepen(trainer, part="self")
    last = split.model.prefrontal_cortex.workspace.layers
    assert len(last) == 3
    assert last[2].__dict__["_hbp_label"] == last[1].__dict__["_hbp_label"]   # on the card of the layer before
    target = split.target["prefrontal_cortex"].workspace.layers
    assert target[2].__dict__["_hbp_label"] == last[2].__dict__["_hbp_label"]
    # The cut made again: the grown layer and the ones after it move, whole, slow copy and moments with them.
    moved = stages.DeviceMap(home=devmap.home, devices=dict(devmap.devices), assign=dict(devmap.assign),
                             stacks=dict(devmap.stacks))
    for index in range(3):
        moved.assign[f"prefrontal_cortex.workspace.layers.{index}"] = "card4"
    placement.replan = lambda trainer: moved
    ops.recut(split, log=lambda _: None)
    assert {layer.__dict__["_hbp_label"] for layer in last} == {"card4"}
    assert {layer.__dict__["_hbp_label"] for layer in target} == {"card4"}
    assert largest(whole(reference), whole(split)) < 1e-12
    assert largest(moments(reference), moments(split)) < 1e-12
    ours, theirs = lived(split, 5), lived(reference, 5)
    assert abs(ours - theirs) <= 1e-12 * abs(theirs)
    assert largest(whole(reference), whole(split)) < 1e-12


# ------------------------------------------------------------------ one brain
def test_a_checkpoint_stays_one_brain(float64, tmp_path):
    cfg = donor_cfg()
    torch.manual_seed(0)
    devmap, _ = five_cards(cfg, Brain(cfg))
    reference, split, placement = pair(cfg, devmap)
    lived(split, 3)
    lived(reference, 3)
    path = tmp_path / "life.pt"
    assert split.save(path)["saved"]
    torch.manual_seed(1)
    alone = trainer_for(cfg, Brain(cfg))
    alone.load(path)
    assert largest(whole(split), whole(alone)) == 0.0
    assert largest(moments(split), moments(alone)) == 0.0
    # One card's checkpoint, loaded by a brain across the cards: mapped, by name, each part on its card.
    one = tmp_path / "one.pt"
    assert reference.save(one)["saved"]
    torch.manual_seed(2)
    model = Brain(cfg)
    placed = devicemap.place(model, devmap, devices=stand_in(devmap.devices))
    again = trainer_for(cfg, model)
    placed.adopt(again)
    again.load(one)
    assert largest(whole(reference), whole(again)) == 0.0
    assert largest(moments(reference), moments(again)) == 0.0
    assert len(set(placed.where(again.model).values())) == 5


# ------------------------------------------------------------------ by day
def test_by_day_the_living_brain_runs_across_cards(float64):
    from brain.growth import cards as spanning

    cfg = donor_cfg()
    torch.manual_seed(0)
    whole_brain = Brain(cfg)
    units = stages.inventory(whole_brain, cfg)
    need = stages.parameters(units) * 4 * 2 * 1.05
    # Four cards that hold a third of the day each, beside a moment's working memory on the first.
    import brain.hardware as hardware

    found = [spanning.card("pc", i, "GeForce RTX 5090", (need / 3 + (hardware.INFERENCE_GB * GB if i == 0 else 0))
                           / 0.9, (12, 0)) for i in range(4)]
    devmap = devicemap.day_map(dataclasses.replace(cfg, param_dtype="fp32"), found, units, log=lambda _: None)
    assert devmap is not None and len(set(devmap.assign.values())) >= 2
    cards = Cards()
    living, placement = devicemap.living(cfg, "cpu", devmap, log=lambda _: None,
                                         devices=stand_in(devmap.devices), mover=cards.mover)
    living.load_state_dict(whole_brain.state_dict())
    # Its weights stay on their cards whatever .to() is asked, and a copy is placed as it is.
    living.to(dtype=torch.float64)
    copied = copy.deepcopy(living)
    assert devicemap.placement_of(SimpleNamespace(device_map=placement)) is placement
    assert copied.hippocampus.__dict__["_hbp_label"] == living.hippocampus.__dict__["_hbp_label"]
    cards.mark(placement)
    whole_brain.eval()
    living.eval()
    state = torch.randn(2, cfg.model_dim, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        theirs = whole_brain.speak(state, max_len=6, greedy=True)
        before = placement.crossed()["tensors"]
        with cards:
            ours = living.speak(state, max_len=6, greedy=True)
    assert torch.equal(ours, theirs)
    assert placement.crossed()["tensors"] > before
    assert not cards.faults, collections.Counter(cards.faults).most_common(5)
    # And what fit counts of it: across the cards, a fraction of a millisecond a moment over PCIe.
    rooms = stages.day_rooms(found)
    told = stages.day_across(units, rooms, cfg, weights=4.0)
    assert told["how"] == "across" and 0 < told["added_ms"] < 1.0
    wifi = [found[0]] + [dataclasses.replace(c, link="wifi") for c in found[1:]]
    assert stages.day_across(units, stages.day_rooms(wifi), cfg, weights=4.0)["how"] == "refused"


# ------------------------------------------------------------------ the night
def test_the_night_on_a_machines_cards_places_the_whole_brain(tmp_path, monkeypatch):
    from brain.growth import cards as spanning
    from brain.regionparallel import cards as local
    from brain.regionparallel import lifecore

    monkeypatch.setenv("HBP_CORE_STATUS", str(tmp_path / "core.json"))
    from brain.growth.budget import measure_config, planned_memory

    cfg = donor_cfg()
    # The life's card holds a few of the brain's parts and not the whole of it (what stays resident there
    # beside its training state is a tiny brain's: found by trying); three more cards hold the rest.
    card = None
    for megabytes in range(1000, 8000, 5):
        tried = planned_memory("card 0", megabytes * 2**20, gpu=True, unified=False)
        alone = measure_config(cfg, memory=tried, life_copy=True, optimizer="AdamW (fp32 state)")
        if 0.2 * alone.state < alone.for_state < 0.5 * alone.state:
            card = tried
            break
    assert card is not None
    assert local.open_cards_night(cfg, "cpu", [], log=lambda _: None, memory=card,
                                  mode="map").decision in ("partial", "wait")       # alone it does not train whole
    found = [spanning.card("this machine", 0, "GeForce RTX 5090", card["total"], (12, 0))] + [
        spanning.card("this machine", i, "GeForce RTX 5090", 4 * 2**30, (12, 0)) for i in range(1, 4)]
    night = local.open_cards_night(cfg, "cpu", found, log=lambda _: None, mode="map", memory=card)
    assert night.decision == "cards" and night.devmap is not None, night.why
    assert len(set(night.devmap.assign.values())) >= 2
    assert local.how(SimpleNamespace(brain_cards="auto")) == "map"
    assert local.how(SimpleNamespace(brain_cards="stages")) == "stages"
    night.devmap.devices = {label: "cpu" for label in night.devmap.devices}
    made = lifecore.make_trainer(night, cfg, lambda model: trainer_for(cfg, model))
    placement = devicemap.placement_of(made)
    assert placement is not None and placement.replan is not None
    assert len(set(placement.where(made.model).values())) >= 2
    assert night.record()["map"]


def test_a_night_across_machines_cuts_the_whole_brain_where_the_workspace_alone_could_not(tmp_path, monkeypatch):
    """Two core shards come; this machine's card cannot hold the rest of the brain beside a workspace layer,
    so the workspace's stages do not train it: the whole brain's map does (``decision: map``), its regions
    that the life reaches directly here, other stacks' layers on the shards (``rank:N``)."""
    from brain.growth.budget import StageRoom, core_budget, measure_config, planned_memory
    from brain.regionparallel import corelink, lifecore, pipeline

    monkeypatch.setenv("HBP_CORE_STATUS", str(tmp_path / "core.json"))
    cfg = donor_cfg()
    came = [SimpleNamespace(name=f"core{i}", memory=4 * 2**30, free=4 * 2**30, gpu=True, unified=False, link="")
            for i in (1, 2)]
    units = stages.inventory_of(cfg)
    card = None
    for megabytes in range(1000, 8000, 2):
        # A card of this machine that holds the regions that stay here and not the rest of the brain beside a
        # workspace layer (a tiny brain's: found by trying).
        tried = planned_memory("card 0", megabytes * 2**20, gpu=True, unified=False)
        alone = measure_config(cfg, memory=tried, life_copy=True, optimizer="AdamW (fp32 state)")
        rooms = [StageRoom.of(c.name, {"total": c.memory, "free": c.free, "gpu": True, "unified": False},
                              alone.optimizer, cfg.param_dtype) for c in came]
        for room in rooms:
            room.machine = room.name
        stages_only = core_budget(alone, rooms, alone.layers, alone.hidden, cfg.model_dim)
        whole = stages.brain_budget(alone, rooms, units, cfg, layers=alone.layers, hidden=alone.hidden,
                                    dim=cfg.model_dim, windows=4 * cfg.sequence_length, home_machine="this Spark")
        if whole.fits(alone.layers, alone.hidden)[0] and not stages_only.fits(alone.layers, alone.hidden)[0]:
            card = tried
            break
    assert card is not None
    assigned = {}

    class Door:
        """A core door the shards came to (no network here)."""

        def __init__(self, *args, **kwargs):
            self.host, self.port, self.link = "127.0.0.1", 0, "127.0.0.1"

        def open(self):
            return self

        def admit(self, wait, partial=False):
            return list(came)

        def missing(self):
            return []

        def assign(self, backend, only=None):
            assigned["only"] = list(only or [])
            return "127.0.0.1:0", b"token"

        def close(self):
            pass

    monkeypatch.setattr(corelink, "CoreDoor", Door)
    monkeypatch.setattr(corelink, "init", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "CorePipeline", lambda **kwargs: SimpleNamespace(spool=None, **kwargs))
    settings = lifecore.CoreSettings(shards=["core1", "core2"], link="127.0.0.1", networks=[], allow_loopback=True,
                                     registry=tmp_path / "devices.json", status=tmp_path / "core.json")
    night = lifecore.open_night(settings, cfg, "cpu", life_copy=True, batch=4, log=lambda _: None, memory=card)
    assert night.decision == "map" and night.across, night.why
    devmap = night.devmap
    ranks = {label: devmap.remote(label) for label in devmap.devices}
    assert ranks["this Spark"] is None and {r for r in ranks.values() if r} <= {1, 2}
    assert assigned["only"] and set(assigned["only"]) <= {"core1", "core2"}
    # The regions the life reaches directly stay here; layers of other stacks went to the shards.
    for region in ("cerebellum", "basal_ganglia", "language_production", "prefrontal_cortex"):
        assert devmap.remote(devmap.label(region)) is None
    away = [path for path, label in devmap.assign.items() if devmap.remote(label)]
    assert any(".layers." in path for path in away)
