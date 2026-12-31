"""Day learning (brain/day_learning.py): two small parts learn by day, bounded, and each night keeps or drops it.

* **It learns from the moment's own errors**: the step's losses for a moment are the moment's
  ``prediction_error`` and dopamine's error as ``Brain.moment`` reports them.
* **Nothing else changes by day**: after the steps every parameter outside the two groups is
  what it was.
* **Guarded**: the delta never passes its bound; gradients are clipped; a step on NaN or Inf is
  not taken; the night keeps a delta that lowered the held-out error and drops one that did not
  (the night's weights back, exactly); it survives a restart through ``load_payload``, a fold
  that no checkpoint saved included; ``off`` lets a kept delta go.
* **The offload's copies follow it**: day groups computed on the CPU stand-in card take the
  day's updates (their stamps move), and compute what the plain brain does.
* **Paced**: a stage that does not fit what a tick has to spare waits; a tick never takes longer
  than ``speed.tick_allowance``; speed counts the step, and the owner's PC stays real time.
* **Where it lives**: the live session and the practice life learn by day; the life saves it,
  takes it back after a restart, freezes it in a ``learn: false`` session or a protocol's, and
  keeps or drops it at the start of the night with a row; a protocol's ``day_learning`` is read.
"""

from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brain import offload  # noqa: E402
from brain.brain import Brain  # noqa: E402
from brain.checkpoint import load_payload  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.day_learning import DayLearner, DaySettings, sidecar  # noqa: E402
from brain.growth import speed  # noqa: E402


def _cfg(**changes) -> Config:
    """A tiny embodied brain that sees, hears and reads (the anatomy tests' life)."""
    cfg = dataclasses.replace(
        Config(), modalities="text,hearing,vision,scene", model_dim=64, transformer_heads=4,
        memory_dim=96, transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1, narrative_layers=1,
        video_frames=2, num_object_slots=3, image_size=32, patch_size=8, workspace_audio_tokens=4,
        workspace_text_tokens=4, workspace_memory_tokens=2, text_tokens=32, param_dtype="fp32",
        sequence_length=2, scene_objects=8, negative_queue_size=64, warmup_steps=2,
        lifetime_experience_hours=1.0, cerebellum_layers=1)
    return dataclasses.replace(cfg, **changes)


def _brain(cfg=None, seed=0) -> Brain:
    torch.manual_seed(seed)
    return Brain(cfg or _cfg()).eval()


def _live(brain, cfg, moments: int, day=None, seed: int = 0):
    """``moments`` moments of the live session in the fake room, as live_in_world.py ticks it; the
    outputs of each."""
    from brain.embodiment.fake_world import FakeWorld
    from brain.embodiment.life import Being, decide, stack
    from brain.embodiment.senses import INTEROCEPTION
    from brain.interface.session import InteractionSession
    from brain.selfhood import empathy

    session = InteractionSession(brain, cfg, torch.device("cpu"), ear_backend="learned")
    session.day = day
    being = Being("kit", FakeWorld(seed=seed, render=True, chatter=0.5))
    being.join()
    outs = []
    for _ in range(moments):
        moment = being.perceive(cfg)
        world = stack([moment], session.tokenizer, cfg)
        world.update(empathy.stack([moment], [being], session.tokenizer, cfg))
        session.world = world
        session.world_body = dict(zip(INTEROCEPTION, moment.interoception))
        if being.views:
            session.see((being.views[-1].permute(1, 2, 0).clamp(0, 1) * 255).byte().numpy())
        outs.append(session.perceive(moment.heard_text or "hello there"))
        actions, _ = decide(brain, session.last_outputs, [moment], session.tokenizer, greedy=True)
        being.send(actions[0], "nothing")
    return outs


def _groups(brain):
    return {id(p) for params in brain.day_learning_groups().values() for p in params}


def _rows(brain, count: int, shift: float, seed: int):
    """Rows a predictor learns from: inputs, and targets its night weights predict plus ``shift``
    (a constant the day can learn); for the critic, a progress ``shift`` above its value."""
    generator = torch.Generator().manual_seed(seed)
    memory = brain.cfg.memory_dim
    with torch.no_grad():
        x = torch.randn(count, memory, generator=generator)
        y = brain.cerebellum.predict_next_passive(x) + shift
        c = torch.randn(count, memory, generator=generator)
        r = brain.basal_ganglia.critic_value(c) + shift
    return list(zip(x, y)), list(zip(c, r))


def _fed(day, predictions, values, held_predictions=(), held_values=()):
    for row in predictions:
        day.predictions.append(row)
    for row in values:
        day.values.append(row)
    for row in held_predictions:
        day.held["cerebellum"].add(row)
    for row in held_values:
        day.held["critic"].add(row)


def _trained(brain, steps=12, shift=0.5, lr=3e-3, limit=0.2, held_shift=None, held=32, seed=0):
    """A day learner that learned ``steps`` steps on rows shifted by ``shift``, with ``held``
    held-out rows shifted by ``held_shift`` (``shift`` when None)."""
    # Every row's target from the night's weights, before the day changes them.
    lived = [_rows(brain, 32, shift, seed + step) for step in range(steps)]
    held_rows, held_values = _rows(brain, held, shift if held_shift is None else held_shift, seed + 1000)
    day = DayLearner(brain, DaySettings(lr=lr, limit=limit, buffer=32, least=8), log=lambda line: None)
    for rows, values in lived:
        day.predictions.clear()
        day.values.clear()
        _fed(day, rows, values)
        day.step()
    _fed(day, (), (), held_rows, held_values)
    return day


# ------------------------------------------------------------------ what it learns from
def test_the_step_learns_from_the_moments_own_errors():
    cfg = _cfg()
    brain = _brain(cfg)
    day = DayLearner(brain, DaySettings(every=10 ** 6, held_every=0), log=lambda line: None)
    outs = _live(brain, cfg, 3, day=day)
    last = outs[-1]
    assert "prediction_error" in last and "dopamine_rpe" in last
    prediction, value = day.predictions[-1], day.values[-1]
    losses = day.losses((prediction[0][None], prediction[1][None]), (value[0][None], value[1][None]))
    # The cerebellum's error is the moment's own, graded against what it perceived.
    assert torch.allclose(losses["cerebellum"], last["prediction_error"].float().mean(), rtol=1e-5, atol=1e-7)
    # The critic's is dopamine's error, regressed as the night regresses its value.
    expected = F.smooth_l1_loss(last["value"].float(), (last["value"] + last["dopamine_rpe"]).float())
    assert torch.allclose(losses["critic"], expected, rtol=1e-5, atol=1e-7)
    assert day.steps == 0 and len(day.predictions) == 2 and len(day.values) == 3


def test_nothing_but_the_two_groups_changes_by_day():
    cfg = _cfg()
    brain = _brain(cfg)
    before = {n: p.detach().clone() for n, p in brain.named_parameters()}
    day = DayLearner(brain, DaySettings(every=2, lr=1e-3), log=lambda line: None)
    _live(brain, cfg, 9, day=day)
    assert day.steps >= 3
    mine = _groups(brain)
    for name, param in brain.named_parameters():
        if id(param) in mine:
            continue
        assert torch.equal(param, before[name]), name
    moved = [n for n, p in brain.named_parameters() if id(p) in mine and not torch.equal(p, before[n])]
    assert any(n.startswith("cerebellum.") for n in moved) and any(n.startswith("basal_ganglia.value") for n in moved)


# ------------------------------------------------------------------ guarded
def test_the_delta_stays_within_its_bound_and_gradients_are_clipped():
    brain = _brain()
    day = DayLearner(brain, DaySettings(lr=5e-2, limit=0.01, clip=0.5), log=lambda line: None)
    anchor = {n: p.detach().clone() for n, p in brain.named_parameters()}
    for step in range(6):
        rows, values = _rows(brain, 16, 3.0, step)
        _fed(day, rows, values)
        day._gradients()
        for grads in day._grads.values():
            assert float(torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))) <= 0.5 + 1e-5
        day._update()
    assert day.bounded > 0
    for name, size in day.size().items():
        assert size <= 0.01 + 1e-6, name
    # The weights are the night's plus the delta, and the delta's norm is what size says.
    for name, group in day.groups.items():
        change = torch.linalg.vector_norm(torch.stack([
            (p.detach() - anchor[n]).norm() for p, n in zip(group.params, group.names)]))
        assert float(change) == pytest.approx(day.size()[name] * group.reference, rel=1e-4)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_step_on_nan_or_inf_is_not_taken(bad):
    brain = _brain()
    day = DayLearner(brain, DaySettings(lr=1e-2), log=lambda line: None)
    before = {n: p.detach().clone() for n, p in brain.named_parameters()}
    rows, values = _rows(brain, 8, 0.5, 0)
    rows[3] = (rows[3][0], torch.full_like(rows[3][1], bad))
    _fed(day, rows, values)
    day.step()
    assert day.reverted == 1 and day.steps == 0
    for name, param in brain.named_parameters():
        assert torch.equal(param, before[name]), name


def test_the_night_keeps_a_delta_that_helped():
    brain = _brain()
    day = _trained(brain)
    learned = {n: p.detach().clone() for n, p in brain.named_parameters()}
    decision = day.night()
    report = decision["report"]
    assert decision["kept"] and set(report["kept"]) == {"cerebellum", "critic"} and not report["dropped"]
    for name in ("cerebellum", "critic"):
        numbers = report["errors"][name]
        assert numbers["with"] < numbers["without"] and numbers["moments"] == 32
    night = report["errors"]["cerebellum"]                         # as the night trains its world model too
    assert night["night_with"] < night["night_without"]
    for name, param in brain.named_parameters():                    # folded: the weights stay
        assert torch.equal(param, learned[name]), name
    assert all(size == 0.0 for size in day.size().values())         # a new day, from these weights
    assert "kept" in decision["summary"] and day.steps == 0


def test_the_night_drops_a_delta_that_did_not_help_and_the_nights_weights_come_back():
    brain = _brain()
    night = {n: p.detach().clone() for n, p in brain.named_parameters()}
    day = _trained(brain, held_shift=-0.5)              # what was held out went the other way
    assert any(not torch.equal(p, night[n]) for n, p in brain.named_parameters())
    decision = day.night()
    assert not decision["kept"] and set(decision["report"]["dropped"]) == {"cerebellum", "critic"}
    assert decision["report"]["why"]["cerebellum"] == "it did not lower the held-out error"
    for name, param in brain.named_parameters():
        assert torch.equal(param, night[name]), name


def test_too_few_held_out_moments_drop_it():
    brain = _brain()
    night = {n: p.detach().clone() for n, p in brain.named_parameters()}
    day = _trained(brain, held=4)                       # least is 8
    decision = day.night()
    assert not decision["kept"] and "too few held-out moments" in decision["report"]["why"]["critic"]
    for name, param in brain.named_parameters():
        assert torch.equal(param, night[name]), name


def test_a_night_that_does_not_come_leaves_it_bounded():
    brain = _brain()
    day = DayLearner(brain, DaySettings(lr=5e-2, limit=0.02), log=lambda line: None)
    for step in range(30):                              # days without a night between them
        rows, values = _rows(brain, 16, 2.0, step)
        _fed(day, rows, values)
        day.step()
    assert all(size <= 0.02 + 1e-6 for size in day.size().values())


# ------------------------------------------------------------------ beside the checkpoint
def test_it_survives_a_restart_through_load_payload(tmp_path):
    brain = _brain()
    night = {k: v.clone() for k, v in brain.state_dict().items()}
    day = _trained(brain)
    learned = {n: p.detach().clone() for n, p in brain.named_parameters()}
    path = sidecar(tmp_path / "life.pt")
    assert day.save(path) == path and path.name == "life.pt.day.pt"
    state = load_payload(path)                           # weights only, the checkpoint's allow-list
    assert state["format"] == "day-learning" and set(state["groups"]) == {"cerebellum", "critic"}
    assert len(state["held"]["cerebellum"]["rows"]) == 2

    again = _brain(seed=1)
    again.load_state_dict(night)                          # the checkpoint's weights, as a restart loads them
    other = DayLearner(again, log=lambda line: None)
    said = other.restore(path)
    assert said.count("today's applied") == 2
    for name, param in again.named_parameters():
        assert torch.allclose(param, learned[name], atol=1e-6), name
    assert other.size() == pytest.approx(day.size(), rel=1e-5)
    assert len(other.held["critic"].rows) == 32
    assert other.night()["kept"]                          # and the night after the restart checks it


def test_weights_that_already_carry_it_keep_it_and_others_let_it_go(tmp_path):
    brain = _brain()
    night = {k: v.clone() for k, v in brain.state_dict().items()}
    day = _trained(brain)
    path = day.save(sidecar(tmp_path / "life.pt"))
    live = {k: v.clone() for k, v in brain.state_dict().items()}

    carried = _brain(seed=2)
    carried.load_state_dict(live)                         # a Mind's policy file held it as it was
    learner = DayLearner(carried, log=lambda line: None)
    assert learner.restore(path).count("already in its weights") == 2
    assert learner.size() == pytest.approx(day.size(), rel=1e-5)
    learner.held["cerebellum"].rows.clear()               # nothing held out: it is dropped
    learner.held["critic"].rows.clear()
    learner.night()
    for name, param in carried.named_parameters():
        assert torch.allclose(param, night[name], atol=1e-6), name

    changed = _brain(seed=3)                              # a night saved other weights since
    learner = DayLearner(changed, log=lambda line: None)
    assert learner.restore(path).count("let go") == 2
    assert all(size == 0.0 for size in learner.size().values())


def test_a_fold_no_checkpoint_saved_comes_back_after_a_restart(tmp_path):
    brain = _brain()
    night = {k: v.clone() for k, v in brain.state_dict().items()}
    day = _trained(brain)
    assert day.night()["kept"]
    folded = {n: p.detach().clone() for n, p in brain.named_parameters()}
    path = day.save(sidecar(tmp_path / "life.pt"))       # the night saved nothing: it is kept beside it
    assert path is not None and set(load_payload(path)["folded"]) == {"cerebellum", "critic"}

    again = _brain(seed=1)
    again.load_state_dict(night)
    learner = DayLearner(again, log=lambda line: None)
    assert learner.restore(path).count("no checkpoint holds, applied") == 2
    for name, param in again.named_parameters():
        assert torch.allclose(param, folded[name], atol=1e-6), name
    learner.morning(saved=True)                            # a night saved it: nothing is kept beside it
    assert learner.save(path) is None and not path.exists()


def test_off_lets_a_kept_delta_go_and_frozen_keeps_it_learning_nothing(tmp_path):
    brain = _brain()
    night = {k: v.clone() for k, v in brain.state_dict().items()}
    path = _trained(brain).save(sidecar(tmp_path / "life.pt"))

    frozen = _brain(seed=1)
    frozen.load_state_dict(night)
    learner = DayLearner(frozen, mode="frozen", log=lambda line: None)
    assert "applied" in learner.restore(path) and learner.frozen and not learner.learning
    rows, values = _rows(frozen, 8, 0.5, 0)
    learner.observe({"memory": rows[0][0][None], "perceived": rows[0][1][None]})
    assert not learner.predictions and not learner.due and learner.step() == {}

    off = _brain(seed=1)
    off.load_state_dict(night)
    learner = DayLearner(off, mode="off", log=lambda line: None)
    assert "let go" in learner.restore(path) and not path.exists()
    with pytest.raises(ValueError):
        DayLearner(off, mode="sometimes")


def test_freezing_holds_it_still_until_every_reason_is_gone():
    rows_seen = []
    brain = _brain()
    day = DayLearner(brain, DaySettings(every=1), record=rows_seen.append, log=lambda line: None)
    day.freeze("research", "a research session asked not to be learned from")
    day.freeze("protocol")
    assert day.frozen and [r["event"] for r in rows_seen] == ["frozen", "frozen"]
    day.thaw("research")
    assert day.frozen
    day.thaw("protocol")
    assert day.learning and rows_seen[-1]["event"] == "thawed"


def test_its_rows_say_the_steps_the_losses_and_the_deltas_size():
    rows_seen = []
    brain = _brain()
    day = DayLearner(brain, DaySettings(lr=1e-3, record_every=2), record=rows_seen.append, log=lambda line: None)
    for step in range(4):
        rows, values = _rows(brain, 8, 0.5, step)
        _fed(day, rows, values)
        day.step()
    assert [r["steps"] for r in rows_seen] == [2, 4]
    row = rows_seen[-1]
    assert row["event"] == "steps" and set(row["losses"]) == {"cerebellum", "critic"}
    assert set(row["delta"]) == {"cerebellum", "critic"} and row["delta"]["cerebellum"] > 0
    assert row["limit"] == day.settings.limit and row["reverted"] == 0


def test_the_drift_it_may_add_between_nights_is_said():
    brain = _brain()
    day = _trained(brain)
    allowance = day.drift_allowance()
    assert allowance["on"] and allowance["limit"] == day.settings.limit
    assert set(allowance["size"]) == {"cerebellum", "critic"}
    assert 0 < allowance["share"] < 1
    assert DayLearner(brain, mode="off", log=lambda line: None).drift_allowance()["limit"] == 0.0


# ------------------------------------------------------------------ the offload's copies
def test_the_offloads_copies_on_the_stand_in_card_take_the_days_updates(monkeypatch):
    cfg = _cfg()
    plain = _brain(cfg)
    moved = _brain(cfg)
    moved.load_state_dict(plain.state_dict())

    def units(model):
        """The day groups' layers among the units: computed on the card, kept resident there."""
        return [model.cerebellum.forward_model[0], model.cerebellum.passive_world_model,
                model.basal_ganglia.value_head]

    monkeypatch.setattr(offload, "units_of", units)
    card = offload.Offload("cpu", stream_dtype=None).attach(moved)
    assert card.resident_bytes > 0 and len(card.units) == 3
    memory = torch.randn(4, cfg.memory_dim, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.equal(moved.cerebellum.predict_next_passive(memory), plain.cerebellum.predict_next_passive(memory))
    fetched = card.fetched_bytes
    head = moved.cerebellum.passive_world_model[0].weight
    stamp = offload._stamp(head)
    days = [DayLearner(m, DaySettings(lr=1e-2), log=lambda line: None) for m in (plain, moved)]
    for step in range(3):
        rows, values = _rows(plain, 8, 0.5, step)
        for day in days:
            _fed(day, rows, values)
            day.step()
    assert offload._stamp(head) != stamp                 # its version moved: the card's copy is stale
    for (name, a), b in zip(plain.named_parameters(), moved.parameters()):
        assert torch.allclose(a, b, atol=1e-6), name     # the gradients came home through the card
    with torch.no_grad():
        ours = moved.cerebellum.predict_next_passive(memory)
        theirs = plain.cerebellum.predict_next_passive(memory)
        assert torch.allclose(ours, theirs, atol=1e-5)
        assert torch.allclose(moved.basal_ganglia.critic_value(memory), plain.basal_ganglia.critic_value(memory),
                              atol=1e-6)
    assert card.fetched_bytes > fetched                  # copied to the card again, after the step
    card.detach()


# ------------------------------------------------------------------ paced
def test_a_stage_that_does_not_fit_waits_for_a_tick_with_room():
    brain = _brain()
    day = DayLearner(brain, DaySettings(every=1), log=lambda line: None)
    rows, values = _rows(brain, 8, 0.5, 0)
    _fed(day, rows, values)
    day.since = 1
    day.times["grad"].append(1.0)                        # it took a second here last time
    assert day.work(0.5) == 0 and day.deferred == 1 and day.steps == 0
    assert day.work(None) == 2 and day.steps == 1


def test_the_world_in_lockstep_never_waits_longer_than_speed_allows():
    import live_in_world

    brain = _brain()
    day = DayLearner(brain, DaySettings(every=1), log=lambda line: None)
    day.ticks.extend([0.10] * 10)                        # its usual tick
    day.times["grad"].append(0.05)
    day.times["update"].append(0.05)
    life = SimpleNamespace(day=day, args=SimpleNamespace(fast=False))
    rows, values = _rows(brain, 8, 0.5, 0)
    _fed(day, rows, values)
    day.since = 1
    # A tick that already took 0.3 s: the allowance (0.2 s) is spent, nothing runs.
    live_in_world.Living._day_work(life, time.perf_counter() - 0.3)
    assert day.deferred == 1 and day.steps == 0
    # A usual tick: both stages fit what it has to spare.
    began = time.perf_counter() - 0.05
    live_in_world.Living._day_work(life, began)
    assert day.steps == 1
    assert time.perf_counter() - began <= speed.tick_allowance(0.10, 0.05) + 0.05
    assert speed.tick_allowance(0.166, 0.015) == speed.TICK_SECONDS
    assert speed.tick_allowance(1.62, 0.015) == pytest.approx(1.635)


def test_speed_counts_the_day_step_and_the_owners_pc_stays_real_time():
    from brain.config import PRESETS

    fields = {f.name for f in dataclasses.fields(Config)}
    cfg = dataclasses.replace(Config(), **{k: v for k, v in PRESETS["small-donor"]["config"].items() if k in fields})
    assert speed.day_parameters(cfg) == pytest.approx(19.79e6, rel=1e-3)
    pc = {"cores": 12, "ghz": 2.7, "flops_per_cycle": 32}
    card = {"tflops": 8.9, "memory": 8e9}
    offloaded = speed.estimate_for("small-donor", cfg, "offload", pc, card)
    assert offloaded.day_every == 8 and offloaded.day_step > 0 and offloaded.real_time
    assert offloaded.moment + offloaded.day_stage <= speed.TICK_SECONDS and offloaded.tick == speed.TICK_SECONDS
    alone = speed.estimate_for("small-donor", cfg, "cpu", pc, None)
    assert alone.tick == pytest.approx(alone.moment + alone.day_stage)
    assert alone.as_dict()["day_per_moment"] == pytest.approx(alone.day_step / 8, abs=1e-4)
    assert any("day learning: a step every 8 moments" in line for line in speed.summary_lines([offloaded]))
    bigger = dataclasses.replace(cfg, memory_dim=cfg.memory_dim * 2)
    assert speed.day_cost(bigger)["step"] > 3 * speed.day_cost(cfg)["step"]


def test_the_day_step_is_timed_here_and_leaves_the_brain_as_it_was():
    cfg = _cfg()
    brain = _brain(cfg)
    before = {n: p.detach().clone() for n, p in brain.named_parameters()}
    timed = speed.time_day_step(cfg, repeats=1, model=brain)
    assert timed["grad"] > 0 and timed["update"] > 0 and timed["every"] == 8
    for name, param in brain.named_parameters():
        assert torch.equal(param, before[name]), name
    alone = speed.time_day_step(cfg, repeats=1)
    assert alone["params"] == pytest.approx(speed.day_parameters(cfg))


# ------------------------------------------------------------------ where it lives
def test_the_practice_life_learns_by_day_within_its_stretches():
    from brain.curriculum import Curriculum
    from brain.embodiment.fake_world import FakeWorld
    from brain.embodiment.life import Life
    from brain.training import LifespanTrainer

    cfg = _cfg()
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50, curriculum=Curriculum(cfg))
    day = DayLearner(trainer.model, DaySettings(every=1), log=lambda line: None)
    life = Life(trainer, [FakeWorld(seed=0, render=True), FakeWorld(seed=1, render=True)], guidance=0.5, day=day)
    batch = life.rollout(length=4)
    assert day.steps >= 1 and len(day.predictions) == 2 * 3      # two beings, three moments paired
    delta = {name: [d.clone() for d in group.delta] for name, group in day.groups.items()}
    trainer.step("world", batch)                                  # the trainer's step: the night's weights move
    with torch.no_grad():
        for name, group in day.groups.items():
            day._adopt(group)
            for kept, now in zip(delta[name], group.delta):
                assert torch.equal(kept, now)                     # the day's delta is still the day's
            for param, anchor, change in zip(group.params, group.anchor, group.delta):
                assert torch.allclose(param, anchor + change, atol=1e-6)


class _Silent(torch.optim.Optimizer):
    """An optimizer that writes its weights without a word to autograd (as an 8-bit or a fused one
    does): their version never moves."""

    def __init__(self, params, lr=1e-2):
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for param in group["params"]:
                param.data.add_(group["lr"])


def test_a_change_no_version_shows_is_adopted_all_the_same():
    brain = _brain()
    day = _trained(brain, steps=3)
    delta = {name: [d.clone() for d in group.delta] for name, group in day.groups.items()}
    params = [p for group in day.groups.values() for p in group.params]
    versions = [p._version for p in params]
    _Silent(params).step()                                         # an optimizer: its step hook sees it
    assert [p._version for p in params] == versions
    assert len(day._touched) == len(params)
    params[0].data.mul_(1.01)                                      # a write no hook sees: the values do
    with torch.no_grad():
        for group in day.groups.values():
            day._adopt(group)
    for name, group in day.groups.items():
        for kept, now in zip(delta[name], group.delta):
            assert torch.equal(kept, now)                          # the day's delta is still the day's
        for param, anchor, change in zip(group.params, group.anchor, group.delta):
            assert torch.allclose(param, anchor + change, atol=1e-6)
    assert not day._touched
    # Dropped, the day's delta goes and what the others changed stays.
    expected = [(p.detach() - d).clone() for group in day.groups.values() for p, d in zip(group.params, group.delta)]
    day.held["cerebellum"].rows.clear()
    day.held["critic"].rows.clear()
    assert not day.night()["kept"]
    for param, wanted in zip(params, expected):
        assert torch.allclose(param, wanted, atol=1e-6)


def _living(tmp_path, *extra):
    import live_in_world

    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer
    from test_embodiment import tiny

    cfg = tiny("text,scene")
    checkpoint = tmp_path / "checkpoints" / "life.pt"
    if not checkpoint.exists():
        checkpoint.parent.mkdir(parents=True)
        torch.manual_seed(0)
        LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=10,
                        curriculum=Curriculum(cfg)).save(checkpoint)
    argv = ["--world", "fake", "--checkpoint", str(checkpoint), "--state", str(tmp_path / "world.state"),
            "--journal", str(tmp_path / "journal.txt"), "--workspace", str(tmp_path / "workspace"),
            "--corpora", str(tmp_path / "corpora"), "--fast", "--self-change", "off", "--no-research",
            "--owner", "Owner", "--seed", "0", "--total-steps", "100", "--device", "cpu", *extra]
    args = live_in_world.build_parser().parse_args(argv)
    return live_in_world.Living(args, live_in_world.embodied_config(args), torch.device("cpu"))


def test_the_life_learns_by_day_saves_it_and_takes_it_back_after_a_restart(tmp_path):
    living = _living(tmp_path)
    try:
        assert living.day is not None and living.session.day is living.day and living.day.paced
        living.run(20)
        assert living.day.steps >= 1 and any(s > 0 for s in living.day.size().values())
        learned = {n: p.detach().clone() for n, p in living.model.named_parameters()}
        living._learning_changed(False)                            # a learn: false session
        assert living.day.frozen
        living._learning_changed(True)
        assert living.day.learning
        living.save()
        assert sidecar(living.args.checkpoint).exists()
    finally:
        living.close()
    again = _living(tmp_path)
    try:
        for name, param in again.model.named_parameters():
            assert torch.allclose(param, learned[name], atol=1e-6), name
        assert again.day.size() == pytest.approx(living.day.size(), rel=1e-5)
    finally:
        again.close()
    off = _living(tmp_path, "--day-learning", "off")
    try:
        assert off.day is None and off.session.day is None and not sidecar(off.args.checkpoint).exists()
    finally:
        off.close()


def test_the_night_keeps_or_drops_it_before_the_trainer_takes_the_weights(tmp_path):
    living = _living(tmp_path)
    rows_written = []
    try:
        living.run(24)
        living.research = SimpleNamespace(night=lambda phase, **data: rows_written.append((phase, data)))
        assert living.day.steps >= 1
        living._day_at_night()
        living._day_row()
        decision = living._day_decision
        assert decision["report"]["steps"] >= 1 and set(decision["report"]["delta"]) == {"cerebellum", "critic"}
        assert rows_written and rows_written[0][0] == "day" and "report" in rows_written[0][1]
        assert all(size == 0.0 for size in living.day.size().values())       # a new day after it
        living._day_morning(saved=False)
        assert living.day.learning
    finally:
        living.research = None
        living.close()


def test_a_protocols_session_freezes_it_while_it_is_open(tmp_path):
    living = _living(tmp_path)
    try:
        sessions = {"s-1": {"meta": {"day_learning": False}}}
        living.research = SimpleNamespace(record=SimpleNamespace(open_sessions=sessions))
        living._day_controls()
        assert "protocol" in living.day.reasons
        sessions.clear()
        living._day_controls()
        assert living.day.learning
    finally:
        living.research = None
        living.close()


def test_a_protocol_says_whether_it_freezes_day_learning():
    from brain.research import protocol as P

    text = ('[protocol]\nname = "quiet"\nversion = "1"\ndescription = "x"\nlearn = true\n{extra}\n'
            '[[steps]]\ndo = "begin"\ntitle = "t"\n[[steps]]\ndo = "end"\n')
    assert P.parse(text.format(extra="")).day_learning is None
    assert P.parse(text.format(extra="day_learning = false")).day_learning is False
    assert P.parse(text.format(extra="day_learning = true")).day_learning is True
    with pytest.raises(P.ProtocolError, match="day_learning must be true or false"):
        P.parse(text.format(extra='day_learning = "no"'))


# ------------------------------------------------------------------ continuity of self
def _snapshot(at: float, choice: float, state: float):
    from brain.eval import continuity_of_self as battery

    return battery.Snapshot(at=at, shape={}, recall={"probed": 0, "found": [], "keys": [], "missing": []},
                            people={}, name={}, description={},
                            moments={"choices": [[choice, 1.0 - choice]], "states": [[state, 0.0]]}, story=[])


def test_the_battery_measures_the_day_between_two_nights(tmp_path):
    import json

    from brain.eval import continuity_of_self as battery

    log = battery.NightLog.beside(tmp_path / "life.pt")
    assert log.morning_path.name == "life.pt.continuity.morning.json"
    rows = []
    watch = battery.NightWatch(log, record=rows.append, say=lambda line: None)
    watch.before = _snapshot(at=50_000.0, choice=0.7, state=0.3)
    assert watch.day() is None                                    # no morning kept yet
    log.morning_path.write_text(json.dumps(_snapshot(at=10_000.0, choice=0.5, state=0.1).to_json()))
    row = watch.day()
    assert row["kind"] == "day" and row["ordinary"] and rows == [row]
    assert row["drift"]["changes"]["choices"] == pytest.approx(0.2)
    assert row["drift"]["changes"]["self_model"] == pytest.approx(0.1)
    watch.before = _snapshot(at=10_000.0 + 40 * 3600.0, choice=0.5, state=0.1)
    assert not watch.day()["ordinary"]                            # a night skipped: two days' change


def test_a_check_across_nights_allows_what_an_ordinary_day_changes(tmp_path):
    from brain.eval import continuity_of_self as battery

    log = battery.NightLog.beside(tmp_path / "life.pt")
    for value in (0.01, 0.03, 0.02):
        log.add({"kind": "night", "ordinary": True, "drift": {"changes": {"choices": value}}})
    for value in (0.004, 0.006):
        log.add({"kind": "day", "ordinary": True, "drift": {"changes": {"choices": value}}})
    log.add({"kind": "day", "ordinary": False, "drift": {"changes": {"choices": 5.0}}})
    nights = log.thresholds()
    assert nights["choices"] == pytest.approx(battery.MARGIN * 0.03)      # a night's own: as before
    spanning = log.thresholds(days=2)
    assert spanning["choices"] == pytest.approx(battery.MARGIN * 0.03 + 2 * battery.MARGIN * 0.006)
    assert spanning["recall"] == nights["recall"] == battery.FLOOR        # no day changed it
    assert log.most_a_day()["choices"] == pytest.approx(0.006)
    assert any("an ordinary day: at most 0.006" in line for line in log.summary())


# ------------------------------------------------------------------ its memory, planned and let go
def test_by_night_it_rests_and_lets_its_tensors_go_and_the_morning_binds_them_again():
    brain = _brain()
    day = _trained(brain)
    weights = {n: p.detach().clone() for n, p in brain.named_parameters()}
    decision = day.night()
    day.rest()
    assert day.groups == {} and not day.predictions and not day.values and day.frozen
    assert all(not r.rows for r in day.held.values()) and "night" in day.reasons
    assert decision["kept"] and day.folded                         # what it kept stays, until saved
    day.observe({})                                                # asleep: nothing is kept
    assert not day.predictions and not day.due
    for name, param in brain.named_parameters():
        assert torch.equal(param, weights[name]), name             # the weights are the night's
    day.morning(saved=True)
    assert day.learning and not day.folded and set(day.groups) == {"cerebellum", "critic"}
    assert all(size == 0.0 for size in day.size().values())


def test_the_plans_count_it_by_its_groups_parameters():
    import dataclasses as dc

    from brain import day_learning
    from brain.growth.budget import measure_config, planned_memory
    from brain.hardware import life_plan

    cfg = _cfg()
    count = day_learning.parameters(_brain(cfg))
    assert count == sum(p.numel() for ps in _brain(cfg).day_learning_groups().values() for p in ps) > 0
    assert day_learning.state_bytes(count, "bf16") == 24 * count and day_learning.state_bytes(count, "fp32") == 20 * count
    assert day_learning.buffer_bytes(cfg) == (32 + 512) * (2 * cfg.memory_dim + 2 * cfg.model_dim + 1) * 4
    plan = life_plan(cfg)
    assert plan["day_parameters"] == count
    day_gb = day_learning.planned_bytes(cfg, count) / 1e9
    assert plan["phases"]["day"]["parts"]["its day learner"] == pytest.approx(day_gb)
    assert plan["phases"]["infancy"]["parts"]["its day learner"] == pytest.approx(day_gb)
    assert plan["phases"]["night"]["parts"]["its day learner (resting)"] == pytest.approx(4 * count / 1e9)
    memory = planned_memory("a card", 16 * 2**30, gpu=True, unified=False, neighbours={})
    budget = measure_config(dc.replace(cfg, param_dtype="bf16"), memory=memory, life_copy=True)
    assert budget.day_parameters == count
    resting = [v for k, v in budget.resident.items() if k.startswith("the life's day learner, resting")]
    assert resting == [4.0 * count]
    assert not any(k.startswith("the life's day learner") for k in
                   measure_config(cfg, memory=memory, life_copy=False).resident)


def test_a_learner_collected_in_the_middle_of_an_optimizers_step_breaks_nothing():
    """A day learner that goes while torch runs the optimizers' step hooks (collected in another hook,
    as the cycle collector may at any allocation) takes nothing out from under them: one global hook,
    never removed, serves every learner alive."""
    import gc

    from torch.optim import optimizer as optimizers
    from torch.optim.optimizer import register_optimizer_step_post_hook

    from brain.day_learning import DayLearner

    held = {}

    def collect(optimizer, args, kwargs):
        held.clear()
        gc.collect()

    handle = register_optimizer_step_post_hook(collect)              # runs before any learner's own
    try:
        brain = _brain()
        held["learner"] = DayLearner(brain, log=lambda line: None)
        held["learner"].cycle = held
        hooks = len(optimizers._global_optimizer_post_hooks)
        DayLearner(brain, log=lambda line: None)
        assert len(optimizers._global_optimizer_post_hooks) == hooks
        layer = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
        layer(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        optimizer.step()
    finally:
        handle.remove()
