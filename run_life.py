"""Entry point: one life — grown up fast in the reference house, then lived in real time.

    # The Spark: a newborn with inherited language, its infancy (days 0-2) accelerated in
    # the reference house, then it moves into the realistic world on the world PC and
    # lives there, sleeping 01:00-05:00. Talk to it from day 2.
    python run_life.py --checkpoint checkpoints/life.pt --preset spark-donor \\
        --modalities text,hearing,vision,scene --world ws://worldpc:8800 --corpora corpora --port 8080

    # The same, but every accelerated day is lived inside the night window instead, and
    # by day it already lives in the realistic world:
    python run_life.py ... --grow-when night

    # Only grow (stop when the accelerated days are done):
    python run_life.py ... --only-grow

**Growing up** (``brain/embodiment/growing.py``): several beings at once, each in its own
copy of the fast reference world's house — the same rooms, ids and people as the
realistic world, so what it learns carries over — one of them in the kitchen that resets
(learning to eat). Its infancy is ``--accelerated-days`` (2 by default) such days; each
is ``--day-steps`` stretches lived and learned from, the clock swept from 07:00 to 23:00
across them, a caregiver's hand fading from ``--guidance`` at birth to none by the end of
its infancy; then a compressed night — consolidate, practice, connect, tune, improve
(``brain/agency/improve.py``: its weakest measured domain), each with its share — in
``--accelerated-night-minutes``; then everything is saved. Where it is in that is ``<checkpoint>.life.json``; a stopped run continues.

**Then real time**: exactly ``live_in_world.py`` — the realistic world over the network
(``--world``), its night in the window (``--window``, 01:00-05:00 by default: to bed,
asleep, the day's diary, relive, consolidate, practice, connect, tune, improve), its
owner's visits, its name
(none until ``--name`` or its owner gives one in the world).

**One night a night.** A real night is kept in ``<checkpoint>.night.json``
(``brain/agency/night.py``'s ``NightLedger``): started again inside its window (``./hbp
update``, ``backup``, ``restore``, a crash) after tonight's night ran, or after one stopped
in the middle of its phases, it rests in bed until the window closes — no second set of
phases, growth step or report (docs/night.md). Its infancy's accelerated days and their
compressed nights are not the house's nights: they neither read nor write it, so a start
inside the window lives them as ever; with ``--grow-when night`` its days are lived in the
``grow`` phase of its real nights, which the rule covers.

**The checkpoint carries everything**: ``<checkpoint>`` (weights: its body, the
connections it formed, the optimizer, its age), ``.self.json`` (its autobiography),
``.tuning.json`` (what it learned about training itself), ``.practice.jsonl`` (practice
logs), ``.identity.json`` (its name), ``.life.json`` (the schedule), ``.mind.pt`` (what its
self learned while talking).

Every option of ``live_in_world.py`` is taken too (``python live_in_world.py --help``).

**The research record** (``docs/research/capture.md``): one record for the whole run,
opened before its infancy (``--research-root``, ``research/`` beside the checkpoints by
default; ``--no-research``). The accelerated days write their nights and the self-change
gate's decisions; real time writes everything the life lives, and serves the research API
on ``--port``.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import sys
import time
from typing import Optional, Sequence

import live_in_world

#: Fewest learning steps in an accelerated day that teach much (a step is one stretch lived by
#: every being, then learned from): a day with fewer is said to teach little.
FEW_DAY_STEPS = 50


def planned_warmup(cfg, schedule, overrides: Sequence[str] = (), log=print):
    """``cfg`` with its learning rate's warm-up planned from its infancy: a tenth of the learning
    steps its accelerated days have (``schedule``'s days times their steps; one day's for a life with
    none, whose first nights then warm up), never longer than ``Config.warmup_steps``, which is a long
    training run's (``brain.schedule.planned``). Two days of 200 steps then reach the full rate after
    40 steps, where the 2,000 of a training run left them at a fifth of it, and 20 steps at 1%
    (docs/local-test-report.md, issue 22). ``Config`` itself is not changed (the lesion study and the
    tests read it): the life's own config carries the plan, and its sidecar keeps it. A warm-up the
    owner chose is kept (``--set warmup_steps=``, ``overrides``, now or when it was born). Warns when
    ``--day-steps`` is so low that its days teach little."""
    from brain.schedule import planned

    days, per_day = int(schedule.accelerated_days), int(schedule.day_steps)
    steps = days * per_day if days > 0 else per_day
    if schedule.growing and per_day < FEW_DAY_STEPS:
        log(f"[grow] --day-steps {per_day}: an accelerated day of {per_day} learning step"
            f"{'s' if per_day != 1 else ''} teaches little (a step is one stretch lived by every being, then "
            f"learned from; {FEW_DAY_STEPS} at least, 200 by default); its infancy has {days * per_day} in all")
    whose = f"its infancy's {steps}" if days > 0 else f"a day's {steps}, its first nights"
    return planned(cfg, steps, overrides, what=whose, log=log)


def release_infancy(log=print) -> None:
    """Growing up's memory let go before real time: the infancy's trainer, its optimizer's
    moments, its reference worlds and its night's phases are no longer referenced once
    ``grow_now`` returns, but PyTorch's modules hold one another in cycles, so they are collected
    now, and on a card the blocks its caching allocator kept for them are given back to the
    driver (``torch.cuda.empty_cache``). Before this, a PC's card stayed at 16.0 of 16.3 GB while
    it lived, and at 13.2 after a restart (docs/local-test-report.md, issue 18). Says what the card
    holds before and after."""
    import gc

    import torch

    on_card = torch.cuda.is_available() and torch.cuda.is_initialized()
    before = torch.cuda.memory_reserved() if on_card else 0
    gc.collect()
    if not on_card:
        return
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    after = torch.cuda.memory_reserved()
    log(f"[grow] its infancy's trainer let go: the card holds {after / 1e9:.1f} GB for it, "
        f"{before / 1e9:.1f} GB before")


def growing_parser() -> argparse.ArgumentParser:
    """The options of its growing up, without a --help of their own: ``main`` adds them to
    live_in_world.py's parser, so one --help shows both."""
    parser = argparse.ArgumentParser(add_help=False)
    group = parser.add_argument_group("growing up (brain/embodiment/growing.py)")
    group.add_argument("--accelerated-days", type=int, default=None,
                       help="accelerated days in the reference house before real time "
                            "(default: what <checkpoint>.life.json says, else 2 — its infancy)")
    group.add_argument("--day-steps", type=int, default=None,
                       help="learning steps in an accelerated day (default 200)")
    group.add_argument("--grow-when", choices=("now", "night"), default=None,
                       help="live the accelerated days now (default) or inside the night window")
    group.add_argument("--accelerated-night-minutes", type=float, default=10.0,
                       help="real minutes an accelerated day's night takes (default 10)")
    group.add_argument("--only-grow", action="store_true",
                       help="stop once the accelerated days are lived")
    return parser


def grow_now(args, own, cfg, device, schedule, log=print, research=None) -> bool:
    """Live the remaining accelerated days now: day, compressed night, saved; repeat.
    ``research``: the record, which gets each accelerated night and the gate's decisions."""
    from brain.agency.build import load_tuner, self_model_path
    from brain.agency.tuning import Tuner
    from brain.curriculum import Curriculum
    from brain.embodiment.growing import (DayWords, compressed_night, end_of_day, live_day, night_phases,
                                          reference_worlds, save_everything, words_to_journal)
    from brain.embodiment.identity import Identity
    from brain.embodiment.life import Life
    from brain.selfhood import SelfModel
    from brain.training import LifespanTrainer

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # >>> core across machines: its days and nights train on this Spark and the core shards
    # named (brain/regionparallel/lifecore.py), decided now; a brain that fits neither the
    # shards that came nor this Spark alone waits for them, and says so. (Its accelerated days
    # train the whole brain with one trainer from start to end: a night that would train only
    # some workspace layers, the life's own, is no way to live them, so they wait too.)
    from brain.regionparallel.lifecore import make_trainer, night_for

    rows = max(int(getattr(args, "beings", 4) or 4), 4)
    core = night_for(args, cfg, device, life_copy=False, batch=rows, log=log)
    while core is not None and (core.waits or core.partial):
        if research is not None:
            research.night("core", accelerated=True, **core.record())
        log(f"[grow] waits: {core.why}"
            + ("; the accelerated days train the whole brain" if core.partial else "")
            + "; asking again in 5 minutes")
        time.sleep(300)
        core = night_for(args, cfg, device, life_copy=False, batch=rows, log=log)
    if core is not None and research is not None:
        research.night("core", accelerated=True, **core.record())
    trainer = make_trainer(core, cfg, lambda model: LifespanTrainer(
        model, cfg, device, total_steps=args.total_steps, curriculum=Curriculum(cfg),
        features=live_in_world.feature_source(args, cfg, device)))
    # <<< core
    from brain import compute

    # The offload path: its infancy's layers on every card it was given (no Godot world draws then).
    offload = compute.offload_for(compute.parse(getattr(args, "compute", "auto")), every_card=True, log=log,
                                  rows=rows)                           # its beings: a step's rows
    if args.checkpoint.exists():
        trainer.load(args.checkpoint)
    else:
        trainer.begin_life()
    sizes = getattr(args, "memory_sizes", None)        # small PCs: brain/memory_budget.py
    text_rows = sizes.text_batch if sizes is not None else 4
    if sizes is not None:
        trainer.feature_depth = min(int(trainer.feature_depth), sizes.feature_depth)
    if offload is not None:
        # Once loaded (a load may make its slow copy anew); what it grows goes to the card at once.
        offload.attach_trainer(trainer)
        log(f"[grow] {offload.describe()}")
    life_file = self_model_path(args.checkpoint)
    if life_file.exists():                       # its autobiography lives beside the weights
        trainer.self_model = SelfModel.load(life_file)
    tuner = Tuner()
    load_tuner(tuner, args.checkpoint)
    # The room its core has to grow, measured here at the start and again every night
    # (brain/growth/budget.py): its days train ``beings`` rows at once.
    from brain.growth import measure

    trainer.growth_measure = dict(batch=max(int(getattr(args, "beings", 4) or 4), 4),
                                  cap_gb=getattr(args, "memory_budget_gb", None))

    def budget():
        return measure(trainer, **trainer.growth_measure)

    tuner.set_budget(budget())
    log(f"[grow] {tuner.room()}")
    called = Identity.load(args.checkpoint, args.name).world_name
    worlds = reference_worlds(cfg, args.beings, args.seed, house=live_in_world.house_options(args),
                              **live_in_world.body_option(args))
    guidance = schedule.fading(args.guidance) if args.guidance > 0 else 0.0
    from brain.embodiment.growing import day_learner

    day = day_learner(trainer, args, research=research, log=log)       # day learning
    life = Life(trainer, worlds, names=[f"{called}-{i}" for i in range(len(worlds))],
                guidance=guidance, body=getattr(args, "body", None), day=day)
    words = DayWords.of(life, called)            # what was said to it: its night's journal (issue 30)
    voice = None                                 # improve: --voice, loaded once for its nights
    if getattr(args, "voice", "") and args.corpora.exists():
        from brain.agency.build import load_instrument

        voice = load_instrument(args.voice, str(device))
    from brain.regionparallel.pipeline import ShardLost

    def lost(where: str, why: str, said: bool = False) -> bool:
        """A core shard lost: nothing since the last saved day is kept; the next start
        decides again (this Spark alone if the brain fits it, or it waits). ``said``: the
        night's report above already says why (once, plainly)."""
        log(f"[grow] {where}: {'abandoned' if said else why}; nothing since the last saved day is kept")
        if research is not None:
            research.night("report", summary=f"{where}: {why}", kept=False, saved=False,
                           accelerated=True, day=schedule.days_done + 1, abandoned=where, lost=why)
        if core is not None:
            core.close()
        return False

    while schedule.growing:
        began = time.monotonic()
        log(f"[grow] {schedule.describe()}")
        from world.homes import revary                # --vary: the house varied anew each day

        revary(worlds, live_in_world.house_options(args), schedule.days_done + 1)
        try:
            metrics = live_day(life, schedule, log=log, log_every=max(args.log_every, 1))
        except ShardLost as error:
            log(f"[grow] the error, in full: {error.detail}")
            return lost("the accelerated day", error.during("the accelerated day"))
        if day is not None:              # day learning: kept or dropped before its night trains
            from brain.embodiment.growing import day_at_night

            day_at_night(day, research=research, log=log, accelerated_day=schedule.days_done + 1)
        # What was said to it today, in the journal its night consolidates, practises and tunes on.
        words_to_journal(words, args.journal, log=log, day=schedule.days_done + 1)
        phases = night_phases(trainer, args.checkpoint, args.corpora, args.journal, tuner,
                              state=args.state, measure=budget, batch_size=text_rows,
                              record=(lambda row: research.night("growth", accelerated=True, **row))
                              if research is not None else None)
        if phases:                               # >>> improve: as night.py wires it
            from brain.agency.sleep import text_root

            phases["improve"] = live_in_world.improve_night(
                args, trainer, args.journal, text_root(args.corpora), tuner, voice=voice,
                log=log, batch_size=text_rows, max_forgetting=0.02, research=research)
        report = compressed_night(trainer, phases, own.accelerated_night_minutes, log=log)
        log(report.describe())
        if getattr(report, "lost", ""):
            return lost(f"its night ({report.abandoned})", report.lost, said=True)
        saved = save_everything(trainer, args.checkpoint, tuner)
        if research is not None:                                        # research
            from brain.research.record import provenance

            research.night("report", summary=report.describe(), kept=bool(report.changed),
                           saved=bool(saved), accelerated=True, day=schedule.days_done + 1,
                           phases=[{k: p.get(k) for k in ("phase", "minutes", "summary", "kept", "cut_short")
                                    if k != "cut_short" or p.get(k)} for p in report.phases],
                           cut_short=report.cut_short,
                           provenance=provenance(checkpoint=args.checkpoint))
        if not saved:
            log("[grow] NOT saved: the brain went non-finite; stopping here.")
            return False
        end_of_day(schedule, metrics, time.monotonic() - began)
        log(f"[grow] day {schedule.days_done} done in {time.monotonic() - began:.0f} s; saved "
            f"{args.checkpoint}")
    if core is not None:
        core.close()
    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    """One life (``argv``, default the command line). Refused while a training run writes the
    checkpoint; its schedule loaded and saved; with --grow-when now, the accelerated days still to live,
    lived now in the reference house (``grow_now``); then, unless --only-grow, real time in its world
    (``live``). The research record is open across both, and the GPU marked as the life's while it
    lives. Returns 1 when it could not live or its growing up failed, else 0."""
    from brain.agency.sleep import training_on
    from brain.cli import resolve_device
    from brain.embodiment.growing import LifeSchedule
    from brain.runlock import acquire, choose_device, release

    own, rest = growing_parser().parse_known_args(argv)
    parser = live_in_world.build_parser()
    for action in growing_parser()._actions:     # one --help for both
        parser._add_action(action)
    args = parser.parse_args(rest)
    cfg = live_in_world.embodied_config(args)
    busy = training_on(args.checkpoint)
    if busy is not None:
        print(f"Not living: pid {busy.pid} is training {args.checkpoint} ({busy.stage}); their "
              f"saves would race.")
        return 1
    from brain import compute

    if compute.parse(args.compute)["path"] in ("cpu", "offload"):
        args.device = "cpu"                      # the brain lives in RAM (its layers may compute on a card)
    choice, _ = choose_device(args.device, args.checkpoint.parent)
    device = resolve_device(choice)
    from brain import memory_budget                  # its sizes from this machine's memory, said

    memory_budget.for_life(args, cfg, device)
    schedule = LifeSchedule.load(args.checkpoint, own.accelerated_days, own.day_steps,
                                 own.grow_when)
    schedule.save()
    print(schedule.describe())
    cfg = planned_warmup(cfg, schedule, args.set)    # warm early in its infancy (issue 22)
    locked = device.type == "cuda"
    if locked:                                   # night.py and train.py see that it lives
        acquire(args.checkpoint.parent, stage="life", device=str(device),
                checkpoint=str(args.checkpoint))
    research = None
    try:
        research = live_in_world.open_research(args)                   # research
        if schedule.growing and schedule.grow_when == "now":
            if research is not None:
                research.life_start(checkpoint=args.checkpoint, name=args.name, world="reference",
                                    preset=args.preset, modalities=cfg.modalities,
                                    stage="growing", days=schedule.days_done)
            grown = grow_now(args, own, cfg, device, schedule, research=research)
            memory_budget.release("after its infancy")    # its trainer's memory, back to the system
            if research is not None:
                research.life_stop(stage="growing", reason="grown" if grown else "failed",
                                   days=schedule.days_done)
            if not grown:
                return 1
            release_infancy()                  # its trainer's memory let go before real time
            print(schedule.describe())         # "living in real time (...)": the line the docs name
        if own.only_grow:
            if not schedule.days_done or schedule.growing:
                print(schedule.describe())
            return 0
        args.grow_schedule = schedule            # grows at night, if that is the schedule
        return live(args, cfg, device, research=research)
    finally:
        if research is not None:
            research.close()
        if locked:
            release(args.checkpoint.parent, device=str(device))


def live(args, cfg, device, research=None) -> int:
    """Real time: ``live_in_world.py``'s loop, with the page and typed commands (and the
    research API, when it records)."""
    import threading

    living = live_in_world.Living(args, cfg, device, research=research)
    if args.port:
        from brain.interface import create_app, serve

        from pathlib import Path

        from brain.interface.server import PAGE_TOKEN_NAME, page_token
        from brain.research.record import DEFAULT_ROOT

        root = getattr(living.research, "root", None) or DEFAULT_ROOT
        app = create_app(session=living.session, mode="live", mind=living.mind,
                         checkpoint=args.checkpoint, research=living.research, page_token=page_token(root),
                         learn_every=args.learn_every)     # the page's turns train it as the world's do
        live_in_world.life_routes(app, living)               # its typed lines, on its page (the page token)
        print(f"The owner's page token: {Path(root) / PAGE_TOKEN_NAME} (readable only by you)")
        threading.Thread(target=serve, args=(app, args.host, args.port), daemon=True).start()

    def typed() -> None:
        for line in sys.stdin:
            living.command(line)
            if not living.running:
                break

    if sys.stdin is not None and sys.stdin.isatty():
        threading.Thread(target=typed, daemon=True).start()
    try:
        living.run(args.ticks)
    except KeyboardInterrupt:
        pass
    finally:
        live_in_world.save_and_close(living)        # closed even when the save failed
    return 0


if __name__ == "__main__":
    sys.exit(main())
