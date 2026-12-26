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
