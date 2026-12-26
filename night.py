"""The night: run it at 01:00 and it sleeps until it is done — before 05:00.

    python night.py --checkpoint checkpoints/brain.pt --corpora corpora
    python night.py ... --window 01:00-05:00            # the default
    python night.py ... --wait                          # start now, sleep when the window opens
    python night.py ... --stretch --window 10:00-14:00  # a round of a training trip's stretch

Every night, in order, each with a share of the time left (``brain/agency/night.py``),
after the day's **diary** entry is written from its life memory (``brain/memory/diary.py``):

1. **consolidate** what it was told in conversation into the weights, with replay of
   what it already knew, undone if it forgot;
2. **practice**: answer checkable questions — who said it, how it knows, what it was
   told, what it read, what someone who did not see believes — and learn from the right
   answers and from whether its confidence was right, undone if it forgot;
3. **connect**: form new connections between regions where the day's evidence says
   they would help, train them, keep them only if held-out text did not get worse, and
   prune mature ones that never came to matter;
4. **tune** its core the way it has learned works for it, or grow it;
5. **improve** itself: aim at its weakest measured domain, choose a means (practise,
   write a helper tool, change its own code, tune), keep it only if the target rose
   more than a control did (``brain/agency/improve.py``; ``/improve-status`` in talk.py).

Each phase is measured and kept or undone on its own; the window's last 15 minutes are
kept for measuring and saving, so it is finished before the window closes whenever it
started. A phase still running when half of those minutes are left is left behind: the
night ends on time, saves nothing (what that phase was changing may be half changed), says
so and exits 1, without waiting for it. A night outside the window does nothing (use
``--wait`` to wait for it).

**One night a night** (``brain/agency/night.py``'s ``NightLedger``, ``<checkpoint>.night.json``):
run again inside the window after tonight's night ended, or after one that was stopped in
the middle of its phases, it does not sleep again: it says so and exits 0. Only a night
stopped before any phase began runs again.

**A training trip's rounds** (``--stretch``, ``./hbp trip``, ``brain/trip.py``): on a rented
machine, by day, the same phases run in rounds back to back, each in a window of its own. A
round is not a night of the house: it neither reads nor writes the night's ledger, so the
house's own night that follows is slept as any night is (docs/trips.md).

Run it from cron or a systemd timer (docs/night.md):

    0 1 * * *  cd /path/to/human-brain-project && python night.py --checkpoint ... --corpora ...

It will not sleep a checkpoint a training run is writing. It loads the trainer exactly
as ``sleep.py`` does; a night in which something was kept is saved with
``trainer.save`` (validated, rotated, atomic).

**Across machines** (``--core-shard NAME --core-link CIDR --core-address IP``): the
workspace trains on this machine and the core shards named, over the core link only
(``brain/regionparallel/lifecore.py``). The night decides at its start: across the shards
that came if the brain fits them, on this machine alone if no shard came and it fits here,
or it waits and says so (exit 0, nothing trained). A shard lost mid-night abandons it:
nothing is saved, and it exits 1.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import sys
import threading
from pathlib import Path
from typing import Optional, Sequence

from brain.agency.build import load_tuner, save_tuner
from brain.agency.night import (
    NightLedger, Window, connect_phase, consolidate_phase, house_clock, remember_night, run_night,
    tonight, tune_phase, wait_for,
)
from brain.agency.practice import practice_phase
from brain.agency.sleep import TRAINING_TOTAL_STEPS, text_root, training_on
from brain.agency.tuning import Tuner
from brain.cli import load_config, resolve_device
from brain.curriculum import Curriculum
from brain.memory import EpisodicStore
from brain.runlock import acquire, choose_device, explain, release
from brain.training import LifespanTrainer


def main(argv: Optional[Sequence[str]] = None) -> int:
    """One night (``argv``, default the command line). With --wait it waits for the window; it
    refuses a second night in the same window, and a night while a training run writes the checkpoint.
    Then the diary and the phases (consolidate, practice, connect, tune, improve) run within the window,
    and what changed is saved. Returns 0, or 1 when the night was abandoned (nothing saved) or its save
    failed."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/brain.pt"))
    parser.add_argument("--corpora", type=Path, default=Path("corpora"))
    parser.add_argument("--journal", type=Path, default=None,
                        help="default: <corpora>/text/learned/journal.txt, as talk.py writes it")
    parser.add_argument("--state", type=Path, default=Path("checkpoints/mind.state"))
    parser.add_argument("--window", default="01:00-05:00", help="the house's local time (world/locale.json), HH:MM-HH:MM")
    parser.add_argument("--wait", action="store_true", help="wait for the window to open")
    parser.add_argument("--stretch", action="store_true",
                        help="a round of a training trip's stretch (./hbp trip): its window is its own, not a "
                             "night of the house, so the night's ledger is neither read nor written")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-forgetting", type=float, default=0.02)
    parser.add_argument("--memory-budget-gb", type=float, default=None,
                        help="the most training memory growing its core may reach (it is "
                             "measured on this machine every night; this can only lower it)")
    parser.add_argument("--total-steps", type=int, default=TRAINING_TOTAL_STEPS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--preset", default=None)
    parser.add_argument("--set", action="append", metavar="field=value")
    # >>> improve: the owner's settings for how it may improve itself
    parser.add_argument("--workspace", type=Path, default=Path("workspace"),
                        help="where the helpers it writes live (as talk.py)")
    parser.add_argument("--voice", default="",
                        help="a borrowed model it may write helpers and code changes with")
    parser.add_argument("--self-change", choices=["auto", "propose", "off"], default="auto",
                        help="how changes to its code are kept; it can only lower the mode of the gate's own "
                             "process ($HBP_SELFCHANGE_SOCKET), without which self-change is off")
    parser.add_argument("--self-approve-tools", choices=["on", "off"], default="on")
    parser.add_argument("--code-writer", default=None, metavar="SOCKET",
                        help="who writes its code changes: the code relay's socket (world/code_relay.py; the "
                             "Claude model the owner chose, by night only); without it, --voice")
    # <<< improve
    from brain.regionparallel.lifecore import add_arguments as core_arguments

    core_arguments(parser)
    args = parser.parse_args(argv)

    window = Window.parse(args.window)
    if args.wait:
        wait_for(window)
    # One night a night: tonight's ran already, or was stopped in the middle of its phases. A
    # training trip's round is no night of the house, and keeps no ledger.
    ledger = None if args.stretch else NightLedger.beside(args.checkpoint)
    started = house_clock()
    if window.contains(started) and ledger is not None:
        unfinished = ledger.unfinished()
        if unfinished is not None:
            ledger.settle(unfinished, now=started)
        entry = ledger.tonight(started)
        if NightLedger.rule(entry) in ("ended", "interrupted"):
            print(f"Not sleeping again: {NightLedger.describe(entry)}. One night a night: the next "
                  f"night is at {window.opens(started).strftime('%H:%M')} tomorrow.")
            return 0
        if NightLedger.rule(entry) == "again":
            print(f"{NightLedger.describe(entry)} when it stopped: nothing of it happened, so it begins again.")
    journal = args.journal or args.corpora / "text" / "learned" / "journal.txt"
    busy = training_on(args.checkpoint)
    if busy is not None:
        print(f"Not sleeping: pid {busy.pid} is training {args.checkpoint}; its saves and a "
              f"night's would race.")
        return 1

    cfg = load_config(args.checkpoint, args.set, args.preset)
    choice, lock = choose_device(args.device, args.checkpoint.parent)
    if lock is not None:
        print(explain(lock, choice))
    device = resolve_device(choice)
    # How tonight trains, decided now for the whole night: across the core shards the owner
    # named, the whole brain here, only the workspace layers that fit, or nothing
    # (brain/regionparallel/lifecore.py, brain/growth/partial.py).
    from brain.regionparallel.lifecore import make_trainer, night_for, night_plan

    core = night_for(args, cfg, device, life_copy=False, batch=args.batch_size, checkpoint=args.checkpoint)
    plan = night_plan(core, args, cfg, device, life_copy=False, batch=args.batch_size,
                      checkpoint=args.checkpoint)
    if not plan.trains:
        print(f"Not sleeping tonight: {plan.reason}")
        if core is not None:
            core.close()
        return 0
    trainer = make_trainer(core, cfg, lambda model: LifespanTrainer(
        model, cfg, device, total_steps=args.total_steps, curriculum=Curriculum(cfg)),
        plan=plan, checkpoint=args.checkpoint)
    if args.checkpoint.exists():
        trainer.load(args.checkpoint)
    # The advisor's model teaching tonight on what is free, GPU first, governed (brain/night_teacher.py).
    from brain.night_teacher import attach

    attach(trainer)
    episodes = args.state.with_suffix(".episodes")
    episodic = (EpisodicStore.load(episodes, capacity=cfg.episodic_capacity)
                if episodes.exists() else None)
    tuner = Tuner()
    load_tuner(tuner, args.checkpoint)
    # The room it has to grow, measured on this machine tonight (brain/growth/budget.py);
    # --memory-budget-gb can only lower it.
    from brain.growth import measure

    trainer.growth_measure = dict(batch=args.batch_size, cap_gb=args.memory_budget_gb)

    def budget():
        return measure(trainer, **trainer.growth_measure)

    tuner.set_budget(budget())
    for line in tuner.budget.lines():
        print(line)

    corpus = text_root(args.corpora)
    common = dict(batch_size=args.batch_size, max_forgetting=args.max_forgetting)
    began = tonight(journal)          # the later phases work on tonight's material too
    from brain.memory.recollection import beside

    life = beside(args.state)
    # >>> continuity of self (brain/eval/continuity_of_self.py): the battery as the night begins
    # and as it ends, and around every growth step (tune), judged against ordinary nights
    from brain.eval.continuity_of_self import Being, NightLog, NightWatch

    def being():
        return Being.of_trainer(trainer, episodic=episodic, people=life.people, checkpoint=args.checkpoint)
    watch = NightWatch(NightLog.beside(args.checkpoint))
    # <<< continuity of self
    phases = {
        "consolidate": consolidate_phase(trainer, journal, corpus, episodic, trainer.self_model, **common),
        "practice": practice_phase(trainer, journal, corpus, episodic, trainer.self_model,
                                   state=args.state, logs=args.checkpoint, **common),
        "tune": tune_phase(trainer, journal, corpus, tuner, episodic, trainer.self_model,
                           since=began, measure=budget, checkpoint=args.checkpoint,
                           continuity=being, **common),
    }
    connect = connect_phase(trainer, journal, corpus, since=began, **common)
    if connect is not None:
        phases["connect"] = connect
    # >>> life memory: the day's diary entry, written first (brain/memory/diary.py)
    from brain.memory.diary import diary_phase

    life.diary_prefix = args.checkpoint
    phases["diary"] = diary_phase(life, args.checkpoint)
    # <<< life memory
    # >>> improve: brain/agency/improve.py
    from brain.agency.build import load_instrument
    from brain.agency.improve import improve_phase
    from brain.guard.gatekeeper import connect
    from world.code_relay import CodeWriterClient

    repo = Path(__file__).resolve().parent
    phases["improve"] = improve_phase(
        trainer, journal, corpus, episodic, trainer.self_model, checkpoint=args.checkpoint,
        state=args.state, workspace=args.workspace, tuner=tuner,
        voice=load_instrument(args.voice, str(device)) if args.voice else None,
        # Its code changes go to the gate's own process, as another account (off, and why, without one).
        gate=connect(repo, mode=args.self_change, log=print),
        self_approval=args.self_approve_tools == "on",
        hidden=[p for p in (args.checkpoint.resolve().parent, args.corpora.resolve(), repo) if p.exists()],
        log=print, code_writer=CodeWriterClient(args.code_writer) if args.code_writer else None, **common)
    # <<< improve

    if device.type == "cuda":
        acquire(args.checkpoint.parent, stage="night", device=str(device),
                checkpoint=str(args.checkpoint))
    try:
        if window.contains(house_clock()) and ledger is not None:
            ledger.began(house_clock(), window)
            phases = ledger.marking(phases)
        watch.evening(being())                                          # continuity of self
        report = run_night(phases, window, trained=plan.line())
        print(report.describe())
        if report.abandoned and not report.lost:
            core = None                  # a phase still runs on it: it ends with this process
        if report.abandoned:
            # The night ended on time without that phase, which may still be changing the
            # brain, its autobiography and the tuner: none of them is saved tonight.
            if ledger is not None:
                ledger.ended(report)
            print("Nothing of tonight is saved: " + (
                f"the night was abandoned in {report.abandoned}." if report.lost else
                f"{report.abandoned} was still running when the night had to end (it is left behind, "
                f"and stops as this process ends)."))
            return 1
        remember_night(trainer.self_model, report,
                       age_years=float(getattr(trainer, "age_years", 0.0) or 0.0))
        if report.changed:                                              # continuity of self
            grew = [g.detail for g in getattr(trainer, "growths", []) if not g.undone]
            watch.morning(being(), ordinary=not grew, what="; ".join(grew))
        if report.changed:
            saved = trainer.save(args.checkpoint)
            if not saved.get("saved"):
                if ledger is not None:
                    ledger.ended(report, saved=False)
                return 1
            if episodic is not None:
                episodic.save(episodes)
            print(f"Saved {args.checkpoint} at step {trainer.steps}.")
        else:
            trainer.self_model.save(args.checkpoint.with_suffix(args.checkpoint.suffix + ".self.json"))
        save_tuner(tuner, args.checkpoint)
        if ledger is not None:
            ledger.ended(report, saved=bool(report.changed))
    finally:
        if core is not None:
            core.close()
        if device.type == "cuda":
            release(args.checkpoint.parent, device=str(device))
    return 0


if __name__ == "__main__":
    code = main()
    if any(t.name.startswith("night-") and t.is_alive() for t in threading.enumerate()):
        # A phase left behind still runs in its thread: the night ends now, not when it does.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    sys.exit(code)
