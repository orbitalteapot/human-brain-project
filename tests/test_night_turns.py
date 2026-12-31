"""A brain always trains at night on the machine it lives on (``brain/growth/partial.py``,
``brain/growth/frozen.py``):

* where not one workspace layer fits beside its whole language, the language's stacks of layers
  take turns too (a workspace layer and a language layer in turn while they fit), in a rotation of
  their own that the morning moves on; it rests only when not one layer fits;
* such a night freezes tonight's other language layers on the trainer (no gradients, no moments on
  the device) and trains tonight's, exactly;
* where nothing fits at the night's rows a step, it is planned at fewer, and says so;
* every preset's night trains on the machine it was sized for: a card preset on its card alone,
  a Spark preset on the owner's Spark beside its GPU PCs, small-donor on the owner's PC, cpu on a
  CPU.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core_night_run as R  # noqa: E402

from brain.config import PRESETS  # noqa: E402
from brain.growth.partial import PARTIAL, REST, Costs, NightPlan, Rotation, plan_night  # noqa: E402

GiB = 2**30


def costs(holds: float, language: int = 6) -> Costs:
    """Eight workspace layers (10 training, 4 frozen) and ``language`` language layers (8 and 3)
    beside a rest of 100 that holds them."""
    return Costs(holds=holds, rest=100.0, trained_layer=10.0, frozen_layer=4.0, layers=8,
                 device="a test machine", language=language, language_trained=8.0, language_frozen=3.0)


# ------------------------------------------------------------------ the arithmetic
def test_where_no_workspace_layer_fits_beside_its_language_the_language_takes_turns_too():
    # Beside the whole language (100 + 8 x 4 = 132), nothing fits in 120: before, it rested.
    assert costs(120).trainable_layers() == 0
    assert plan_night(costs(120, language=0)).mode == REST
    # With its language's layers taking turns (52 always, every layer frozen: 102), 18 more fit:
    # a workspace layer (6), a language layer (5), a workspace layer (6); the next does not.
    assert costs(120).turns() == (2, 1)
    plan = plan_night(costs(120), start=5, language_start=5)
    assert plan.mode == PARTIAL and plan.layers == (5, 6) and plan.language == (5,)
    assert plan.language_total == 6 and plan.language_frozen == (0, 1, 2, 3, 4) and plan.frozen == (0, 1, 2, 3, 4, 7)
    assert plan.next == 7 and plan.language_next == 0
    assert "its language's layers take turns too" in plan.reason
    assert plan.line() == ("trained 2 of 8 layers (layers 5..6) and 1 of its 6 language layers; "
                           "the rest on the next nights")
    assert NightPlan.from_dict(plan.as_dict()) == plan
    # One workspace layer fits beside the whole language, but with its language taking turns too
    # three of each train (102 + 3 x 6 + 3 x 5 = 135): every layer has trained in three nights, not
    # eight (docs/local-test-report.md, issue 5).
    roomier = plan_night(costs(132 + 6))
    assert roomier.mode == PARTIAL and roomier.layers == (0, 1, 2) and roomier.language == (0, 1, 2)
    # Where seven workspace layers fit beside the whole language, the language trains whole.
    whole_language = plan_night(costs(132 + 7 * 6))
    assert whole_language.layers == tuple(range(7)) and whole_language.language_total == 0
    # Not one layer even with every layer frozen: it rests, and says why.
    assert plan_night(costs(101)).mode == REST


def test_the_language_rotation_moves_on_only_when_a_night_is_saved(tmp_path):
    checkpoint = tmp_path / "life.pt"
    rotation = Rotation.beside(checkpoint)
    assert rotation.language_next() == 0
    plan = plan_night(costs(120), start=rotation.start(8), language_start=rotation.language_next())
    rotation.saved(plan, when=1.0)
    assert rotation.start(8) == 2 and rotation.language_next() == 1
    assert rotation.read()["nights"][-1]["language"] == [0]
    tomorrow = plan_night(costs(120), start=rotation.start(8), language_start=rotation.language_next())
    assert tomorrow.layers == (2, 3) and tomorrow.language == (1,)


# ------------------------------------------------------------------ on a trainer
def test_such_a_night_freezes_the_other_language_layers_and_trains_tonights():
    from brain.brain import Brain
    from brain.growth.budget import language_layers
    from brain.growth.frozen import freeze

    cfg = dataclasses.replace(R.tiny(), transformer_layers=4, text_encoder_layers=4)   # reading: a stack
    torch.manual_seed(0)
    trainer = R.trainer_of(cfg, Brain(cfg))
    spoken = language_layers(trainer.model)
    assert len(spoken) >= 4
    plan = NightPlan(PARTIAL, (0, 1), 4, "a test", language=(1, 2), language_total=len(spoken))
    held = freeze(trainer, plan)
    assert held is not None and "language layers" in held.describe()
    frozen = [i for i in range(len(spoken)) if i not in (1, 2)]
    assert all(not p.requires_grad for i in frozen for p in spoken[i].parameters())
    assert all(p.requires_grad for i in (1, 2) for p in spoken[i].parameters())
    trained = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
    assert not any(id(p) in trained for i in frozen for p in spoken[i].parameters())
    before = [[p.detach().clone() for p in layer.parameters()] for layer in spoken]
    for seed in (1, 2):
        trainer.step("media", R.media(cfg, seed))
    moved = [any(not torch.equal(a, b) for a, b in zip(was, layer.parameters()))
             for was, layer in zip(before, spoken)]
    assert not any(moved[i] for i in frozen) and moved[1] and moved[2]
    with pytest.raises(ValueError, match="language layers"):
        trainer.frozen = None
        freeze(trainer, dataclasses.replace(plan, language_total=len(spoken) + 1))


def test_a_night_that_does_not_fit_its_rows_trains_at_fewer():
    from brain.growth import fit
    from brain.growth.budget import planned_memory
    from brain.growth.frozen import fewer_rows, plan_tonight

    assert fewer_rows(4) == [4, 2, 1] and fewer_rows(1) == [1]
    card = planned_memory("6gb", 6 * GiB, gpu=True, unified=False, neighbours={})
    plan = plan_tonight(fit.new_life("6gb"), "cpu", memory=card, optimizer=fit._optimizer("8bit"))
    assert plan.trains and plan.rows == 1 and "(at 1 row a step: 4 do not fit)" in plan.reason


# ------------------------------------------------------------------ every preset on its own machine
#: The machine each preset is sized for (brain/config.py PRESETS' notes, docs/hardware.md): a card
#: preset's card holding the brain alone; the owner's Spark beside its two GPU PCs; small-donor's PC
#: (its brain in RAM, the 1080 computing its heaviest layers, the 1070 the world's); a CPU.
SPARK_SET = ("spark", "gpu-pc-32=gpu:32gb", "gpu-pc-16=gpu:16gb")
OWNER_PC = ("owner=cpu:128gb+1080+1070:12x2.7avx", "laptop=2060")


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_every_presets_night_trains_on_its_own_machine(preset):
    from brain.growth import fit
    from brain.growth.budget import planned_memory
    from brain.growth.frozen import plan_tonight

    cfg = fit.new_life(preset)
    if preset[0].isdigit() or preset == "cpu":
        memory = (planned_memory(preset, float(preset[:-2]) * GiB, gpu=True, unified=False, neighbours={})
                  if preset != "cpu" else planned_memory("cpu", 16 * GiB, gpu=False, unified=False, neighbours={}))
        plan = plan_tonight(cfg, "cpu", memory=memory, optimizer=fit._optimizer("8bit"))
        assert plan.trains, plan.reason
        return
    machines = [fit.parse_spec(s) for s in (SPARK_SET if preset.startswith("spark") else OWNER_PC)]
    placement = fit.place(machines)
    request = fit.request(machines, placement)
    where = fit._where(request)
    core = fit.Machine.from_dict(request["core"])
    row = fit._count(cfg, preset, core, [], where["roles"], "8bit", True,
                     **{k: v for k, v in where.items() if k != "roles"})
    assert row["lives"] and row["night"]["mode"] != REST, row["night"]["reason"]


def test_a_card_with_more_room_never_trains_less():
    """docs/local-test-report.md, issue 5: small-donor resident on the owner's RTX 5080 (17.1 GB as
    its driver reports it). With nothing beside the brain the night trained 1 of its 12 workspace
    layers; with 1.5 GB taken beside it, 4 of 12 and 5 of its 28 language layers, because the
    language took turns only where no workspace layer fitted otherwise. Now every layer trains
    within the fewest nights: more room trains at least as many of each, and across the whole range
    of what is taken beside it the night never trains less for more room."""
    from brain.config import Config
    from brain.growth.budget import GB, measure_config, planned_memory
    from brain.growth.partial import trained

    cfg = dataclasses.replace(Config(), **PRESETS["small-donor"]["config"])

    def night(beside: float):
        memory = planned_memory("GeForce RTX 5080 Laptop", 17.1e9, gpu=True, unified=False,
                                neighbours={"the parts beside it": beside * GB} if beside else {})
        return plan_night(measure_config(cfg, memory=memory, life_copy=True, optimizer="AdamW8bit (bitsandbytes)",
                                         batch=4))

    alone, beside = night(0.0), night(1.5)
    assert alone.mode == beside.mode == PARTIAL
    assert alone.total == beside.total == 12 and alone.language_total == beside.language_total == 28
    assert len(alone.layers) >= max(len(beside.layers), 4) and len(alone.language) >= max(len(beside.language), 5)
    assert trained(alone) > trained(beside)
    nights = [night(taken / 4) for taken in range(0, 17)]           # 0 to 4 GB taken beside it
    assert all(trained(a) >= trained(b) for a, b in zip(nights, nights[1:]))


# ------------------------------------------------------------------ little memory
def test_where_nothing_else_fits_it_trains_the_smallest_useful_part_in_turns():
    """A PC with little memory (docs/local-test-report.md: "must work on any PC, even one with little
    memory"): where not one layer can train beside the rest of the brain training, even with every
    other layer frozen, the night no longer rests for ever. The rest of the brain is frozen too
    (its weights and slow copy only), and the layers that fit train, in turns, as the report says."""
    from brain.growth.partial import trained

    # 52 of the rest train always (every layer frozen: 102); frozen too, it is 20 (70 in all).
    small = Costs(holds=85.0, rest=100.0, trained_layer=10.0, frozen_layer=4.0, layers=8, device="a small PC",
                  language=6, language_trained=8.0, language_frozen=3.0, core_frozen=20.0)
    assert small.best() == (0, 0) and small.best(core_trains=False) == (1, 1)      # 70 + 6 + 5 = 81
    assert plan_night(small).mode == REST          # asked for only once fewer rows a step did not help
    plan = plan_night(small, start=3, language_start=4, smallest=True)
    assert plan.mode == PARTIAL and plan.core_frozen and plan.layers == (3,) and plan.language == (4,)
    assert "only the smallest useful part trains" in plan.reason and "frozen too" in plan.line()
    assert NightPlan.from_dict(plan.as_dict()) == plan
    assert -1.0 < trained(plan) < trained(plan_night(dataclasses.replace(small, holds=120.0)))
    assert plan_night(dataclasses.replace(small, holds=74.0), smallest=True).mode == REST   # not even one layer
    assert plan_night(dataclasses.replace(small, core_frozen=0.0), smallest=True).mode == REST   # not known


def test_a_brain_on_a_small_card_trains_something_every_night():
    """The 6gb preset on a 4 GB card (a PC of 16 GB with a small card): it rested every night."""
    from brain.growth import fit
    from brain.growth.budget import planned_memory
    from brain.growth.frozen import plan_tonight

    from brain.config import Config

    cfg = dataclasses.replace(Config(), **PRESETS["6gb"]["config"])
    card = planned_memory("a 4 GB card", 4 * GiB, gpu=True, unified=False, neighbours={})
    plan = plan_tonight(cfg, "cpu", memory=card, optimizer=fit._optimizer("8bit"))
    assert plan.trains and plan.core_frozen and plan.rows == 1, plan.reason
    assert "only the smallest useful part trains" in plan.reason
    # Where fewer rows a step let the rest of the brain train, that comes first (a 6 GB card).
    roomier = planned_memory("a 6 GB card", 6 * GiB, gpu=True, unified=False, neighbours={})
    assert not plan_tonight(cfg, "cpu", memory=roomier, optimizer=fit._optimizer("8bit")).core_frozen


def test_the_smallest_part_freezes_the_rest_of_the_brain_and_trains_tonights_layers(tmp_path):
    """On the night's trainer: only tonight's layers (and the self cortex's paired with them) train;
    every other parameter is frozen and out of the optimizer. The day relived trains them; a text
    phase that reads through none of them (a brain whose speech grew from nothing: its blocks are
    not a stack that takes turns) learns nothing, says so, and leaves the journal for a later night."""
    from brain.agency.sleep import consolidated_offset, sleep
    from brain.brain import Brain
    from brain.growth.budget import language_layers, self_cortex_layers, workspace_of
    from brain.growth.frozen import freeze
    from brain.growth.partial import paired
    from brain.selfhood import SelfModel

    cfg = dataclasses.replace(R.tiny(), transformer_layers=4, text_encoder_layers=4)   # reading: a stack
    torch.manual_seed(0)
    trainer = R.trainer_of(cfg, Brain(cfg))
    spoken = language_layers(trainer.model)
    plan = NightPlan(PARTIAL, (1,), 4, "a test", language=(2,), language_total=len(spoken), core_frozen=True)
    held = freeze(trainer, plan)
    assert held is not None and "the rest of the brain frozen too" in held.describe()
    selves = self_cortex_layers(trainer.model)
    tonight = [*workspace_of(trainer.model).layers[1].parameters(), *spoken[2].parameters(),
               *(p for j in paired(1, 4, len(selves)) for p in selves[j].parameters())]
    training = [p for p in trainer.model.parameters() if p.requires_grad]
    assert {id(p) for p in training} == {id(p) for p in tonight if p.requires_grad}
    in_optimizer = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
    assert {id(p) for p in training} <= in_optimizer
    assert not any(id(p) in in_optimizer for p in trainer.model.parameters() if not p.requires_grad)
    before = {name: p.detach().clone() for name, p in trainer.model.named_parameters()}
    for seed in (1, 2):
        trainer.step("media", R.media(cfg, seed))
    moved = {name for name, p in trainer.model.named_parameters() if not torch.equal(before[name], p)}
    assert moved and moved <= {name for name, p in trainer.model.named_parameters()
                               if id(p) in {id(q) for q in tonight}}
    corpus = tmp_path / "text"
    (corpus / "learned").mkdir(parents=True)
    (corpus / "book.txt").write_text("the quick brown fox jumps over the lazy dog. " * 200)
    journal = corpus / "learned" / "journal.txt"
    journal.write_text("Where is the cup?\nOn the kitchen table.\n\n" * 8)
    report = sleep(trainer, journal, corpus, None, SelfModel(), max_steps=2, eval_windows=2, max_forgetting=1e9)
    assert not report["kept"] and report["reason"] == "nothing that trains tonight is on its reading path"
    assert consolidated_offset(journal) == 0
