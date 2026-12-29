"""The brain across every card it has (``brain/growth/cards.py``, ``brain/regionparallel/cards.py``).

* the cut gives each card layers by its speed, never past what its memory holds: a 5090 beside a
  1080 carries more of them, equal cards equal shares; the machines' budget cuts so when it knows
  the cards' speeds, and as before when it does not;
* by day the living brain stays whole in bf16 while it fits its first card, then in 8-bit, then runs
  across the stages a moment at a time, its crossings counted, refused over Wi-Fi or past the live
  senses' deadline; at night rows in flight make the stages work at once, slower links cost more;
* ``./hbp fit`` describes a machine of several cards at home as well as rented (``gpu:5090*8``,
  ``cpu:256gb+5090*8``), a Tesla P40, and counts a brain across every card, a machine's own first;
* a machine's own card holds a stage of the brain in a process of its own (here a CPU and gloo): the
  workspace computes what it computed on one, and is cut again by the budget's balanced cut;
* the night on a machine's own cards decides across them, as with core shards;
* the whole brain is cut across the cards (``brain/growth/stages.py``): ``spark-max`` on eight 5090s,
  which the workspace's stages alone could not train, trains and grows, and its day runs across two.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sleep import tiny  # noqa: E402,F401

from brain.growth import cards  # noqa: E402
from brain.growth import fit  # noqa: E402

GB = 1e9


# ------------------------------------------------------------------ the cut
def test_the_cut_follows_each_cards_speed_within_its_memory():
    # A 5090 (209 bf16 TFLOPS) beside a 1080-class card a fifth as fast: the fast one carries more.
    bounds = cards.balanced_bounds(12, [12, 12], [209.0, 40.0])
    assert bounds == [0, 10, 12]
    times = cards.stage_times(bounds, [209.0, 40.0])
    best = min(max(k / 209.0, (12 - k) / 40.0) for k in range(1, 12))
    assert max(times) <= best + 1e-12                         # no cut leaves a stage waiting less
    assert cards.balanced_bounds(12, [12, 12, 12], [1.0, 1.0, 1.0]) == [0, 4, 8, 12]
    # Memory caps it: the fast card holds only 6.
    assert cards.balanced_bounds(12, [6, 12], [209.0, 40.0]) == [0, 6, 12]
    assert cards.balanced_bounds(12, [5, 5], [1.0, 1.0]) is None          # does not fit
    assert cards.balanced_bounds(4, [0, 9], [1.0, 1.0]) is None           # every stage keeps one
    assert cards.balanced_bounds(6, [6, 6], [0.0, 0.0]) == [0, 3, 6]      # speeds not known: even


def test_the_machines_budget_cuts_by_speed_when_it_knows_it():
    from brain.growth.budget import Budget, CoreBudget, StageRoom

    spark = Budget(device="card 0", total=80 * GB, headroom=1 * GB, neighbours={}, resident={},
                   optimizer="AdamW8bit", bytes_per_parameter=7.4, grown_bytes_per_parameter=8.0,
                   copy_bytes_per_parameter=0.0, trainable=200_000_000, per_layer=10_000_000,
                   layer_activation=0.0, unit_parameters=1, unit_activation=0.0, episode_bytes=1.0, layers=8)
    rooms = [StageRoom(name="card 1", total=80 * GB, headroom=1 * GB, bytes_per_parameter=8.0, gpu=True)]
    plain = CoreBudget(spark=spark, shards=rooms, layers=8, hidden=1024, dim=256)
    before = plain.bounds()
    fast = CoreBudget(spark=spark, shards=[dataclasses.replace(rooms[0], speed=900.0)], layers=8, hidden=1024,
                      dim=256, head_speed=100.0)
    assert fast.bounds() == [0, 1, 8]                         # the faster card carries the most
    assert plain.bounds() == before                           # without speeds, as before
    assert fast.layers_left > 512                             # no count of layers ends the room


# ------------------------------------------------------------------ the day and the night
def test_by_day_whole_then_eight_bit_then_across_and_refused_past_its_tick():
    cfg = SimpleNamespace(model_dim=2560, workspace_tokens=76)
    near = [cards.card("pc", i, "GeForce RTX 5090", 32 * 2**30, (12, 0), "pcie") for i in range(4)]
    whole = cards.day_plan(4_000_000_000, 20 * GB, 28 * GB, cfg, near, 0.05)
    assert whole["how"] == "whole"
    eight = cards.day_plan(8_000_000_000, 34 * GB, 28 * GB, cfg, near, 0.05)
    assert eight["how"] == "whole-8bit"
    across = cards.day_plan(20_000_000_000, 82 * GB, 28 * GB, cfg, near, 0.05)
    assert across["how"] == "across" and 0 < across["added_ms"] < 1.0           # PCIe: well under a ms
    far = [near[0]] + [cards.card(f"pc{i}", 0, "GeForce RTX 5090", 32 * 2**30, (12, 0), "1gbe") for i in range(3)]
    lan = cards.day_plan(20_000_000_000, 82 * GB, 28 * GB, cfg, far, 0.05)
    assert lan["how"] == "across" and lan["added_ms"] > 10 * across["added_ms"]
    wifi = [near[0]] + [cards.card(f"pc{i}", 0, "GeForce RTX 5090", 32 * 2**30, (12, 0), "wifi") for i in range(3)]
    assert cards.day_plan(20_000_000_000, 82 * GB, 28 * GB, cfg, wifi, 0.05)["how"] == "refused"
    many = [near[0]] + [cards.card(f"pc{i}", 0, "GeForce GTX 1080", 2**30, (6, 1), "1gbe") for i in range(60)]
    assert "deadline" in cards.day_plan(20_000_000_000, 82 * GB, 28 * GB, cfg, many, 0.05)["words"]


def test_at_night_rows_in_flight_keep_every_card_busy_and_slow_links_cost():
    cfg = SimpleNamespace(model_dim=2560, workspace_tokens=76)
    four = [cards.card("pc", i, "GeForce RTX 5090", 32 * 2**30, (12, 0), "pcie") for i in range(4)]
    one = cards.night_estimate(1.0, [0, 12], 0.0, four[:1], cfg)
    spread = cards.night_estimate(1.0, [0, 3, 6, 9, 12], 0.0, four, cfg)
    assert one["windows"] < spread["windows"] and 1.0 < spread["speedup"] < 4.0
    assert spread["bubble"] == pytest.approx(7 / 4)
    apart = [four[0]] + [dataclasses.replace(c, link="1gbe") for c in four[1:]]
    slow = cards.night_estimate(1.0, [0, 3, 6, 9, 12], 0.0, apart, cfg)
    assert slow["crossing_s"] > 10 * spread["crossing_s"] and slow["windows"] < spread["windows"]


# ------------------------------------------------------------------ ./hbp fit
def test_fit_describes_many_cards_at_home_and_counts_pascal_honestly():
    eight = fit.parse_spec("gpu:5090*8")
    assert len(eight.cards) == 8 and eight.kind == "gpu"
    server = fit.parse_spec("server=cpu:256gb+5090*8:32x3.0avx2")
    assert len(server.cards) == 8 and server.memory == 256 * 2**30 and server.cpu["cores"] == 32
    p40 = fit.parse_spec("cpu:128gb+p40*4")
    assert [c.name for c in p40.cards] == ["Tesla P40"] * 4 and p40.cards[0].capability == (6, 1)
    with pytest.raises(ValueError):
        fit.parse_spec("gpu:5090*99")
    old = cards.card("pc", 0, "GeForce GTX 1080", 8 * 2**30, (6, 1))
    assert old.precision == "fp32" and not old.trains and "Ampere" in old.why
    assert cards.card("pc", 0, "Tesla P40", 24 * 2**30, (6, 1)).tflops == pytest.approx(11.8)
    # Every card of the machines, a machine's own first and together, then the next over the core link.
    listed = [fit.parse_spec(f"pc{i}=cpu:64gb+5090*2") for i in range(3)]
    placement = fit.place(listed)
    span = fit.span_cards(listed, placement, "10gbe")
    machines = [c["machine"] for c in span]
    assert machines[0] == placement.core and len(span) == 6
    assert machines == sorted(machines, key=machines.index)                   # contiguous a machine
    assert [c["link"] for c in span].count("10gbe") == 2 and span[1]["link"] == "pcie"


def test_a_machines_own_card_holds_a_stage_of_the_brain(tiny):
    """A real second process (gloo, on this CPU) serves the workspace's later layers, as a card would."""
    from brain.brain import Brain
    from brain.curriculum import Curriculum
    from brain.growth.budget import Budget, CoreBudget, StageRoom
    from brain.regionparallel.cards import LocalStages
    from brain.training import LifespanTrainer

    pytest.importorskip("torch.distributed")
    cfg = dataclasses.replace(tiny, transformer_layers=3, dropout=0.0, use_8bit_optimizer=False)
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=20, curriculum=Curriculum(cfg))
    torch.manual_seed(1)
    x = torch.randn(2, 5, cfg.model_dim)
    trainer.model.eval()
    with torch.no_grad():
        alone = trainer.model.prefrontal_cortex.workspace(x)
    stages = LocalStages(["cpu"], backend="gloo", timeout=180.0, log=lambda _: None)
    pipe = None
    stages.start()
    try:
        pipe = stages.pipeline()
        pipe.install(trainer, [0, 1, 3])
        with torch.no_grad():
            across = trainer.model.prefrontal_cortex.workspace(x)
        assert torch.allclose(across, alone, atol=1e-5, rtol=0)
        # The budget's cut by speed, after it: the head card three times as fast keeps two layers.
        head = Budget(device="card 0", total=80 * GB, headroom=0.0, neighbours={}, resident={}, optimizer="AdamW",
                      bytes_per_parameter=8.0, grown_bytes_per_parameter=8.0, copy_bytes_per_parameter=0.0,
                      trainable=1_000_000, per_layer=1_000, layer_activation=0.0, unit_parameters=1,
                      unit_activation=0.0, episode_bytes=1.0, layers=3)
        budget = CoreBudget(spark=head, shards=[StageRoom(name="card 1", total=80 * GB, headroom=0.0,
                                                          bytes_per_parameter=8.0, gpu=True, speed=1.0)],
                            layers=3, hidden=256, dim=cfg.model_dim, head_speed=3.0)
        from brain.growth import ops

        budget.now = lambda _trainer: budget
        assert ops.recut(trainer, log=lambda _: None, budget=budget) == [0, 2, 3]
        with torch.no_grad():
            again = trainer.model.prefrontal_cortex.workspace(x)
        assert torch.allclose(again, alone, atol=1e-5, rtol=0)
    finally:
        stages.close(pipe)
    assert not stages.processes


def test_the_night_on_a_machines_cards_decides_across_them(tiny, tmp_path, monkeypatch):
    from brain.regionparallel import cards as local
    from brain.regionparallel import lifecore

    monkeypatch.setenv("HBP_CORE_STATUS", str(tmp_path / "core.json"))
    found = [cards.card("this machine", i, "GeForce RTX 5090", 32 * 2**30, (12, 0)) for i in range(2)]
    started = []

    class Stages:
        def __init__(self, devices, log=print):
            self.devices = devices

        def start(self):
            started.append(self.devices)

        def pipeline(self, micro_batches=2):
            return SimpleNamespace(spool=None, close=lambda: None)

        def close(self, pipe=None):
            started.append("closed")

    cfg = dataclasses.replace(tiny, transformer_layers=3)
    night = local.open_cards_night(cfg, "cpu", found, start=Stages, log=lambda _: None)
    assert night.across and night.decision == "pipeline" and started == [["cuda:1"]]
    assert night.budget.head_speed > 0 and night.bounds[-1] == 3
    night.close()
    assert started[-1] == "closed" and night.pipe is None
    # Off, or a brain held in RAM, or one card: as before (no cards night).
    assert not local.wanted(SimpleNamespace(brain_cards="off"))
    assert not local.wanted(SimpleNamespace(compute="offload:cuda:0"))
    assert lifecore.cards_night(SimpleNamespace(), cfg, "cpu", found=found[:1]) is None


def test_the_core_link_check_counts_a_days_moment_too():
    from brain.regionparallel import lifecore

    assert lifecore.moment_ms(10.0) == pytest.approx(2 * 76 * 2560 * 2 * 8 / 10e9 * 1e3, rel=1e-9)
    assert lifecore.moment_ms(1.0) > 6.0 > lifecore.moment_ms(10.0) * 9
    assert "a moment by day across it ~6.2 ms" in lifecore.link_verdict(1.0)


# ------------------------------------------------------------------ the whole brain across the cards
def test_the_whole_brain_is_cut_across_the_cards_and_nothing_caps_it_on_the_first():
    """``spark-max`` on eight RTX 5090s: its rest (the donor's language, its regions: 7.3B) never fit
    the first 32 GB card, so with the workspace's stages alone it did not train. Cut whole
    (``brain/growth/stages.py``) it trains across them, every region on a card of its own machine,
    and grows past three times its size; the day runs across two cards a fraction of a millisecond
    slower; only the sum of the cards and the largest region against one card bound it."""
    from brain.growth import owner, stages
    from brain.growth.budget import NIGHT_BATCH, core_budget, measure_config, planned_memory

    cfg = fit.new_life("spark-max")
    found = [cards.card("server", i, "GeForce RTX 5090", 32 * 2**30, (12, 0), "pcie" if i else "") for i in range(8)]
    memory = planned_memory("card 0", 32 * 2**30, gpu=True, unified=False)
    alone = measure_config(cfg, memory=memory, life_copy=True, optimizer="AdamW8bit (bitsandbytes)")
    rooms = cards.rooms(found, alone.optimizer, cfg.param_dtype)
    old = core_budget(alone, rooms, alone.layers, alone.hidden, cfg.model_dim)
    able, why = old.fits(alone.layers, alone.hidden)
    assert not able and "beside the rest of the brain" in why
    units = stages.inventory_of(cfg)
    assert stages.parameters(units) == alone.trainable
    whole = stages.brain_budget(alone, rooms, units, cfg, layers=alone.layers, hidden=alone.hidden,
                                dim=cfg.model_dim, windows=NIGHT_BATCH * cfg.sequence_length,
                                head_speed=found[0].tflops, home_machine="server")
    assert whole.fits(alone.layers, alone.hidden)[0]
    plan = whole.plan_at()
    assert len(plan.used) == 8
    # Speech's 32 donor layers spread over the cards; the regions all on the machine's cards, whole.
    speech = {plan.where[u.name] for u in units if u.stack == "language_production"}
    assert len(speech) >= 3
    assert all(h <= r.capacity for h, r in zip(plan.held, plan.rooms))
    grown = owner.largest(cfg, whole, memory_filling=False)
    assert grown.parameters > 2.0 * alone.trainable
    entry = stages.span_whole(cfg, found, whole, preset="spark-max")
    assert entry["fits"] and entry["whole_brain"] and entry["grown"]["b"] > 16.0
    assert entry["bound"]["part_gb"] < entry["bound"]["card_gb"] < entry["bound"]["total_gb"]
    assert entry["day"]["how"] in ("whole-8bit", "across")
    lines = cards.span_lines(entry)
    assert "every stack cut in layers and every region whole on a card" in lines[0]
    assert any("what still bounds it" in line for line in lines)
    # By day in bf16, across the machine's cards: two cards, well under a millisecond over PCIe.
    day = stages.day_across(units, stages.day_rooms(found), cfg)
    assert day["how"] == "across" and day["cards"] == 2 and 0 < day["added_ms"] < 1.0
