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
    # A workspace layer beside the whole language: the language trains whole, as before.
    before = plan_night(costs(132 + 6))
    assert before.mode == PARTIAL and before.layers == (0,) and before.language_total == 0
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
