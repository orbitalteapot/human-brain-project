"""Growing up: accelerated days in the fast reference house, then real time.

* the schedule: days to live, where in the day the next stretch is, kept beside the
  checkpoint and continued after a stop;
* ``run_life.grow_now``: two accelerated days — each lived (whole-house copies and the
  kitchen that resets, the clock swept from morning to evening) and learned from, then a
  compressed night (consolidate, practice, connect, tune, improve) — and everything saved: the
  weights with its body and connectome, the tuner, the practice log, the autobiography;
* then real time: ``live_in_world.Living`` loads exactly what growing up saved;
* growing at night instead: a ``grow`` phase in its real nights lives the days.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("world.world", reason="the reference world (world.World)")

from brain.embodiment.growing import EVENING, MORNING, LifeSchedule  # noqa: E402
from synthetic import write_books  # noqa: E402
from test_embodiment import tiny  # noqa: E402


def _args(tmp_path: Path, **changes) -> SimpleNamespace:
    corpora = tmp_path / "corpora"
    (corpora / "text").mkdir(parents=True, exist_ok=True)
    write_books(corpora / "text")
    args = SimpleNamespace(
        world="inprocess", checkpoint=tmp_path / "life.pt", state=tmp_path / "world.state",
        name=None, owner="Owner", kind="being", window="01:00-05:00", night_minutes=0.0,
        live_guidance=0.0, corpora=corpora, journal=corpora / "text" / "learned" / "journal.txt",
        workspace=tmp_path / "workspace", voice="", consult=[], no_mind=True, fast=True,
        total_steps=200, seed=0, beings=2, guidance=0.8, guidance_years=3.0, log_every=1,
        device="cpu", features=None)
    for key, value in changes.items():
        setattr(args, key, value)
    return args


def test_the_schedule_is_kept_and_sweeps_the_waking_day(tmp_path):
    schedule = LifeSchedule.load(tmp_path / "life.pt", accelerated_days=2, day_steps=4)
    assert schedule.growing and schedule.hour() == MORNING
    schedule.steps_today = 2
    assert schedule.hour() == pytest.approx((MORNING + EVENING) / 2)
    schedule.save()
    again = LifeSchedule.load(tmp_path / "life.pt")
    assert again.accelerated_days == 2 and again.steps_today == 2 and again.growing
    again.days_done = 2
    again.save()
    assert LifeSchedule.load(tmp_path / "life.pt").stage == "realtime"
    assert "accelerated day 1 of 2" in schedule.describe()
    # By default its infancy is two accelerated days, the caregiver's hand gone by the end.
    infancy = LifeSchedule.load(tmp_path / "newborn.pt")
    assert infancy.accelerated_days == 2 and infancy.growing
    hand = infancy.fading(0.8)
    assert hand(0.0) == pytest.approx(0.8)
    infancy.days_done, infancy.steps_today = 1, infancy.day_steps // 2
    assert hand(0.0) == pytest.approx(0.8 * 0.25)
    infancy.days_done, infancy.steps_today = 2, 0
    assert hand(0.0) == 0.0


def test_it_grows_up_accelerated_then_lives_in_real_time_with_everything_carried(tmp_path):
    import live_in_world
    import run_life
    from brain.embodiment.growing import LifeSchedule

    from brain.agency.night import NightLedger, Window, house_clock

    cfg = tiny("text,scene")
    args = _args(tmp_path)
    own = SimpleNamespace(accelerated_night_minutes=0.15)
    schedule = LifeSchedule.load(args.checkpoint, accelerated_days=2, day_steps=2)
    # Tonight's real night already ran (a restart inside the window): its infancy's
    # compressed nights are not the house's, and are lived all the same (docs/night.md).
    ran = NightLedger.beside(args.checkpoint)
    ran.began(house_clock(), Window())
    ran.ended(now=house_clock())
    before = ran.read()
    torch.manual_seed(0)
    said = []
    assert run_life.grow_now(args, own, cfg, torch.device("cpu"), schedule, log=said.append)
    assert NightLedger.beside(args.checkpoint).read() == before
    assert schedule.days_done == 2 and schedule.stage == "realtime" and not schedule.growing
    kept = json.loads(Path(f"{args.checkpoint}.life.json").read_text())
    assert kept["days_done"] == 2 and len(kept["history"]) == 2
    assert all(day["loss"] == day["loss"] for day in kept["history"])
    nights = [line for line in said if line.startswith("Night ")]
    assert len(nights) == 2
    night = "\n".join(said)
    for phase in ("consolidate", "practice", "tune", "improve"):
        assert f"[night] {phase}:" in night
    # Everything is beside the checkpoint.
    for suffix in ("", ".self.json", ".tuning.json", ".practice.jsonl", ".life.json"):
        assert Path(f"{args.checkpoint}{suffix}").exists(), suffix
    payload = torch.load(args.checkpoint, weights_only=False)
    assert "connectome" in payload and payload["steps"] >= 4
    assert any(k.startswith("motor_cortex.") for k in payload["model"])
    autobiography = json.loads(Path(f"{args.checkpoint}.self.json").read_text())["autobiography"]
    assert sum(1 for e in autobiography if e["kind"] == "sleep") == 2
    # Real time: the living brain is the one growing up made.
    living = live_in_world.Living(args, cfg, torch.device("cpu"))
    for name, tensor in living.model.state_dict().items():
        if name.startswith(("motor_cortex.", "scene_cortex.", "cerebellum.efference.")):
            assert torch.equal(tensor, payload["model"][name].to(tensor.dtype)), name
    living.run(5)
    assert living.timing["ticks"] == 5
    living.close()


def test_it_can_grow_at_night_instead(tmp_path):
    import live_in_world
    from brain.embodiment.growing import LifeSchedule

    cfg = tiny("text,scene")
    args = _args(tmp_path)
    args.grow_schedule = LifeSchedule.load(args.checkpoint, accelerated_days=1, day_steps=2,
                                           grow_when="night")
    living = live_in_world.Living(args, cfg, torch.device("cpu"))
    assert [name for name, _ in living.night.order][:2] == ["relive", "grow"]
    phases = living._phases()
    assert "grow" in phases and "improve" in phases
    report = phases["grow"](1.0)
    assert "lived 1 accelerated day" in report["summary"], report
    assert args.grow_schedule.stage == "realtime"
    assert json.loads(Path(f"{args.checkpoint}.life.json").read_text())["days_done"] == 1
    living.trainer = None
    living.close()


def test_run_life_takes_every_option_of_live_in_world():
    import run_life

    with pytest.raises(SystemExit) as stop:
        run_life.main(["--help"])
    assert stop.value.code == 0


def test_the_log_says_it_lives_in_real_time_when_its_infancy_ends(tmp_path, monkeypatch, capsys):
    """README and setup.md say to wait for "living in real time (N accelerated day(s) behind
    it)"; found in the two-machine rehearsal: when the infancy ended in the same run, the life
    went on into real time without that line (it came only after a restart)."""
    import run_life

    def grown(args, own, cfg, device, schedule, research=None, log=print):
        while schedule.growing:
            schedule.days_done += 1
            schedule.save()
        return True

    lived = []
    monkeypatch.setattr(run_life, "grow_now", grown)
    monkeypatch.setattr(run_life, "live", lambda args, cfg, device, research=None: lived.append(True) or 0)
    code = run_life.main(["--checkpoint", str(tmp_path / "life.pt"), "--preset", "cpu", "--no-research",
                          "--accelerated-days", "1", "--day-steps", "1", "--world", "reference"])
    out = capsys.readouterr().out
    assert code == 0 and lived
    assert "growing up: accelerated day 1 of 1" in out
    assert "living in real time (1 accelerated day(s) behind it)" in out


class Talking:
    """A copy of the reference house in which Nora tells the being something new every tick."""

    def __init__(self, world):
        self._world = world

    def __getattr__(self, name):
        return getattr(self._world, name)

    def act(self, name, action):
        """The world's next observation, with Nora's line in what it heard."""
        from world.api import Heard

        observation = self._world.act(name, action)
        observation.heard.append(Heard("Nora", f"Cup number {observation.tick} is on the kitchen table, {name}."))
        return observation


def test_a_night_after_an_accelerated_day_trains_on_that_days_journal(tmp_path, monkeypatch):
    """docs/local-test-report.md, issue 30: an accelerated day wrote nothing to the journal its night
    learns from, so its consolidate and tune said "nothing new in the journal since the last sleep".
    What was said to it that day goes to the journal before its night (as itself, not as the copy of
    the house it lived in), and the night trains on it."""
    import run_life
    from brain.agency.sleep import consolidated_offset
    from brain.embodiment import growing
    from brain.embodiment.identity import Identity

    made = growing.reference_worlds
    monkeypatch.setattr(growing, "reference_worlds", lambda *a, **k: [Talking(w) for w in made(*a, **k)])
    cfg = tiny("text,scene")
    args = _args(tmp_path)
    schedule = LifeSchedule.load(args.checkpoint, accelerated_days=1, day_steps=2)
    torch.manual_seed(0)
    said = []
    assert run_life.grow_now(args, SimpleNamespace(accelerated_night_minutes=0.3), cfg, torch.device("cpu"),
                             schedule, log=said.append)
    called = Identity.load(args.checkpoint, None).world_name
    journal = args.journal.read_text(encoding="utf-8")
    assert "Nora: Cup number" in journal and f"{called}-1" not in journal and f", {called}." in journal
    log = "\n".join(said)
    consolidated = next(line for line in said if line.startswith("[night] consolidate: ")
                        and "min (until" not in line)
    assert consolidated.startswith("[night] consolidate: Slept"), log
    assert f"on {len(journal.encode())} new bytes of the journal" in consolidated
    tuned = next(line for line in said if line.startswith("[night] tune: ") and "min (until" not in line)
    assert "nothing new in the journal" not in tuned and "did not run" not in tuned, tuned
    assert consolidated_offset(args.journal) in (0, len(journal.encode()))   # kept: to its end


def _life_main(tmp_path, monkeypatch, *words):
    """``run_life.main`` on a new life with ``words``, its growing up and real time stood in for:
    returns what the infancy, the release and real time were given."""
    import run_life

    seen = {}

    def grown(args, own, cfg, device, schedule, research=None, log=print):
        seen["infancy"] = cfg.warmup_steps
        while schedule.growing:
            schedule.days_done += 1
            schedule.save()
        return True

    monkeypatch.setattr(run_life, "grow_now", grown)
    monkeypatch.setattr(run_life, "release_infancy", lambda log=print: seen.setdefault("released", "live" not in seen))
    monkeypatch.setattr(run_life, "live", lambda args, cfg, device, research=None: seen.update(live=cfg.warmup_steps) or 0)
    assert run_life.main(["--checkpoint", str(tmp_path / "life.pt"), "--preset", "cpu", "--no-research",
                          "--world", "reference", *words]) == 0
    return seen


def test_its_learning_rate_is_at_full_rate_early_in_its_infancy(tmp_path, monkeypatch, capsys):
    """docs/local-test-report.md, issue 22: the warm-up was a long training run's 2,000 steps, so
    the default infancy (two days of 200) ended at a fifth of the full rate and one of 20 steps at
    1%. It is planned from the steps its infancy has (a tenth of them), for its days and its nights
    after; the owner's own is kept; Config's is not changed (the lesion study reads it); and a
    --day-steps too low to learn much is said."""
    from brain.config import Config
    from brain.schedule import warmup_for

    assert Config().warmup_steps == 2_000
    assert warmup_for(400, 2_000) == 40 and warmup_for(20, 2_000) == 2 and warmup_for(0, 2_000) == 2_000
    assert warmup_for(100_000, 2_000) == 2_000
    seen = _life_main(tmp_path / "a", monkeypatch, "--accelerated-days", "2", "--day-steps", "200")
    assert seen == {"infancy": 40, "released": True, "live": 40}
    out = capsys.readouterr().out
    assert "warms up over its first 40 learning steps" in out and "teaches little" not in out
    seen = _life_main(tmp_path / "b", monkeypatch, "--accelerated-days", "2", "--day-steps", "10")
    assert seen["infancy"] == 2 and "--day-steps 10: an accelerated day of 10 learning steps teaches little" \
        in capsys.readouterr().out
    seen = _life_main(tmp_path / "c", monkeypatch, "--accelerated-days", "2", "--set", "warmup_steps=300")
    assert seen["infancy"] == 300 and seen["live"] == 300


def test_a_warm_up_planned_anew_takes_effect_from_the_first_step(tmp_path):
    """A checkpoint keeps the rates its schedule had set: a life whose warm-up was planned anew (an
    infancy begun before issue 22 was fixed, 20 steps into 2,000) would take its next step at 1% of
    the full rate. Loaded, its rates are the new schedule's at the step it has reached."""
    import dataclasses

    from test_embodiment import trainer_for

    slow = tiny("text,scene", warmup_steps=2_000)
    trainer = trainer_for(slow, total_steps=10_000)
    trainer.begin_life()
    for _ in range(3):
        trainer.optimizer.step()
        trainer.scheduler.step()
    trainer.steps = 3
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(slow.learning_rate * 4 / 2_000)
    trainer.save(tmp_path / "life.pt")
    planned = dataclasses.replace(slow, warmup_steps=2)
    again = trainer_for(planned, total_steps=10_000)
    again.load(tmp_path / "life.pt")
    full = planned.learning_rate * again.scheduler.lr_lambdas[0](3)
    assert full > 0.99 * planned.learning_rate
    assert [group["lr"] for group in again.optimizer.param_groups] == pytest.approx([full] * len(
        again.optimizer.param_groups))


def test_growing_up_lets_go_of_its_trainer_before_real_time(tmp_path, monkeypatch):
    """docs/local-test-report.md, issue 18: after the accelerated days a PC's card stayed at 16.0 of
    16.3 GB while it lived (13.2 after a restart): the infancy's trainer was gone, but PyTorch's
    caching allocator kept its blocks. Once its infancy is lived its trainer and the optimizer's
    moments are let go, and the card's cached blocks given back to the driver
    (``run_life.release_infancy``), before real time starts (``run_life.main``:
    ``test_its_learning_rate_is_at_full_rate_early_in_its_infancy``)."""
    import weakref

    import run_life
    from brain import training

    made = []

    class Watched(training.LifespanTrainer):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.extend([weakref.ref(self), weakref.ref(self.optimizer)])

    monkeypatch.setattr(training, "LifespanTrainer", Watched)
    cfg = tiny("text,scene")
    args = _args(tmp_path)
    schedule = LifeSchedule.load(args.checkpoint, accelerated_days=1, day_steps=1)
    torch.manual_seed(0)
    assert run_life.grow_now(args, SimpleNamespace(accelerated_night_minutes=0.1), cfg, torch.device("cpu"),
                             schedule, log=lambda line: None)
    # A card, as the PC's: 3 GB of blocks still cached for the infancy, given back.
    reserved, emptied = [3e9], []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: reserved[-1])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True) or reserved.append(0.4e9))
    said = []
    run_life.release_infancy(log=said.append)
    assert made and all(ref() is None for ref in made)
    assert emptied == [True]
    assert said == ["[grow] its infancy's trainer let go: the card holds 0.4 GB for it, 3.0 GB before"]
