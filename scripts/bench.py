"""How fast the life runs here: the worlds, a life's tick, an accelerated step, the night.

    nice -n 10 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/bench.py
    python scripts/bench.py world life                  # only these parts
    python scripts/bench.py accelerated --steps 20 --beings 4
    python scripts/bench.py godot                       # Godot from $GODOT_BIN, PATH or get_godot.py
    python scripts/bench.py --preset spark-donor --device cuda accelerated life   # its own brain
    python scripts/bench.py --json bench.json           # the numbers as JSON as well

Parts (all by default, ``godot`` when a Godot binary is found):

* ``world`` — the fast reference world (``world/world.py``), ticks a second: one being and the
  household on a summer morning, on a busy evening, on a winter afternoon with a date and
  weather (the lamps lit), an empty house; and with a rendered view (``world/eyes.py``) at
  224x224 and at 448x448, the size the presets that borrow vision see at (``--views``).
* ``life`` — a life's tick end to end (``live_in_world.Living.tick``: the senses, the brain's
  forward pass, the Mind, the research record), in the in-process reference house, ms a tick.
* ``accelerated`` — one step of its accelerated infancy (``brain/embodiment/growing.py``:
  ``Life.step``, a stretch lived in each copy of the house and learned from), s a step.
* ``night`` — a life lives ``--night-ticks`` ticks and is told a few things, then each phase
  of its night (``live_in_world.Living._phases``) runs with the budget a night compressed into
  ``--night-minutes`` gives it: seconds each, and what it did (its steps are in the summary).
* ``godot`` — the realistic world (Godot, headless, ``--pace lockstep``, no view): a being
  acting at once, ms an act, and the world's own step and observations (``--timing``);
  with ``--godot-view N`` its eye renders an N x N view (under ``xvfb-run`` with OpenGL:
  on a machine without a GPU that is software rendering, an upper bound).

The brain is the tiny one the tests and the soak use (``tests/test_embodiment.py`` ``tiny()``,
64 wide, ~1M parameters) on the CPU, unless ``--preset`` names another (its checkpoint is
written to a temporary folder first: a large preset needs the room). On a shared machine the
CPU parts are timed in process time, the best of ``--repeats`` runs (what other work on the
machine takes is not counted); on a GPU in wall time, synchronised. The night's phases run
on wall-clock budgets, so their seconds are wall time too.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
for _path in (REPO, REPO / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PARTS = ("world", "life", "accelerated", "night", "godot")
#: What a night is told during its day, so consolidate and tune have something new.
TOLD = ("What is a zebra?\nA zebra is a wild horse of Africa with black and white stripes; no two "
        "zebras have the same pattern.\n\n"
        "Why is the sky blue?\nSunlight scatters off the air, and blue light scatters the most, so "
        "the sky looks blue.\n\n"
        "What is ice?\nIce is water that has frozen solid below zero degrees.\n\n"
        "What is rain?\nRain is water falling from clouds.\n\n")


# ------------------------------------------------------------------ timing
class Clock:
    """Process time on the CPU (other work on a shared machine is not counted), wall time
    on a GPU (its work is not the process's), synchronised before it is read."""

    def __init__(self, device: str = "cpu"):
        self.gpu = str(device).startswith("cuda")
        self.kind = "wall time, synchronised" if self.gpu else "process time"

    def __call__(self) -> float:
        if self.gpu:
            import torch

            torch.cuda.synchronize()
            return time.perf_counter()
        return time.process_time()


def best(run: Callable[[], None], repeats: int, clock: Clock) -> float:
    """The shortest of ``repeats`` runs of ``run``, in seconds."""
    times = []
    for _ in range(max(int(repeats), 1)):
        began = clock()
        run()
        times.append(clock() - began)
    return min(times)


def say(text: str) -> None:
    """Print a line at once (each part takes a while: its lines show as they come)."""
    print(text, flush=True)


# ------------------------------------------------------------------ the brain
def make_config(args):
    """The tiny brain (the tests' and the soak's), or ``--preset``'s, with a body."""
    import dataclasses

    from test_embodiment import tiny

    if not args.preset:
        return tiny(args.modalities)
    from brain.config import Config, apply_preset

    return dataclasses.replace(apply_preset(Config(), args.preset), modalities=args.modalities)


def new_checkpoint(cfg, device, folder: Path) -> Path:
    """A new brain of ``cfg``'s saved as a life's first checkpoint under ``folder``; returns its path."""
    import torch

    from brain import Brain
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer

    torch.manual_seed(0)
    checkpoint = folder / "checkpoints" / "life.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    LifespanTrainer(Brain(cfg), cfg, device, total_steps=10, curriculum=Curriculum(cfg)).save(checkpoint)
    return checkpoint


def make_living(args, cfg, device, folder: Path):
    """A life in the in-process reference house, as the soak runs it: the Mind on, the
    research record on, its corpora written."""
    import torch

    import live_in_world
    from synthetic import write_books

    (folder / "corpora" / "text").mkdir(parents=True, exist_ok=True)
    write_books(folder / "corpora" / "text")
    checkpoint = new_checkpoint(cfg, device, folder)
    argv = ["--world", "inprocess", "--checkpoint", str(checkpoint),
            "--state", str(folder / "checkpoints" / "world.state"),
            "--journal", str(folder / "corpora" / "text" / "learned" / "journal.txt"),
            "--workspace", str(folder / "workspace"), "--corpora", str(folder / "corpora"),
            "--fast", "--self-change", "off", "--research-root", str(folder / "research"),
            "--research-state-hz", "1", "--owner", "Owner", "--seed", "0", "--total-steps", "5000"]
    if args.no_mind:
        argv.append("--no-mind")
    torch.manual_seed(0)
    living = live_in_world.Living(live_in_world.build_parser().parse_args(argv), cfg, device)
    living.world.set_time(16.5)                 # an evening: the household home, the lamps coming on
    return living


# ------------------------------------------------------------------ parts
def bench_world(args, clock: Clock) -> Dict[str, Any]:
    """The ``world`` part: ticks a second of the reference world in each case (the module docstring),
    the best of ``--repeats`` runs, each after 50 untimed ticks to settle in."""
    from world import Action, World

    cases = [
        ("one being and the household, 07:00", dict(seed=0), args.world_ticks),
        ("one being and the household, 16:30", dict(seed=0, start="16:30"), args.world_ticks),
        ("a winter afternoon (2027-01-15, weather), 16:30",
         dict(seed=0, date="2027-01-15", start="16:30", weather=True), args.world_ticks),
        ("one being, empty house", dict(seed=0, people=False), args.world_ticks),
    ] + [(f"one being and the household, a {size}x{size} view", dict(seed=0, eyes=True, view_size=size),
          max(args.world_ticks // (10 * max(size // 224, 1) ** 2), 25)) for size in args.views]
    rng = random.Random(1)
    actions = [Action(forward=rng.choice([0.0, 1.0, 1.0, 0.5]), turn=rng.uniform(-1.0, 1.0))
               for _ in range(997)]
    out = {}
    for name, options, ticks in cases:
        def run(options=options, ticks=ticks) -> float:
            world = World(**options)
            world.join("Ada")
            for i in range(50):                              # settled in, not timed
                world.act("Ada", actions[i % len(actions)])
            began = clock()
            for i in range(ticks):
                world.act("Ada", actions[(i + 50) % len(actions)])
            return clock() - began

        spent = min(run() for _ in range(max(args.repeats, 1)))
        out[name] = {"ticks_per_second": round(ticks / spent, 1), "ms_per_tick": round(1000 * spent / ticks, 3)}
        say(f"  world  {name:52s} {ticks / spent:8.0f} ticks/s  ({1000 * spent / ticks:.3f} ms a tick)")
    return out


def bench_life(args, clock: Clock, device) -> Dict[str, Any]:
    """The ``life`` part: milliseconds a life's tick takes end to end after 30 untimed ticks, with the
    world's and the brain's share in wall time."""
    cfg = make_config(args)
    folder = Path(tempfile.mkdtemp(prefix="bench-life-", dir=args.tmp))
    living = make_living(args, cfg, device, folder)
    try:
        living.run(30)                                       # warmed up, not timed
        spent = best(lambda: living.run(args.life_ticks), args.repeats, clock)
        latency = living.latency()
    finally:
        living.close()
        shutil.rmtree(folder, ignore_errors=True)
    ms = 1000 * spent / args.life_ticks
    say(f"  life   one tick end to end{'' if not args.no_mind else ' (no Mind)'}: {ms:.2f} ms "
        f"(of which the world's act, wall time: {latency['world_ms']:.2f} ms)")
    return {"ms_per_tick": round(ms, 2), "ticks": args.life_ticks,
            "world_ms_wall": round(latency["world_ms"], 2), "brain_ms_wall": round(latency["brain_ms"], 2)}


def bench_accelerated(args, clock: Clock, device) -> Dict[str, Any]:
    """The ``accelerated`` part: seconds one accelerated step takes with ``--beings`` copies of the
    house, the clock swept from morning to evening across the steps."""
    import torch

    from brain import Brain
    from brain.curriculum import Curriculum
    from brain.embodiment.growing import MORNING, EVENING, reference_worlds, sweep_clock
    from brain.embodiment.life import Life
    from brain.training import LifespanTrainer

    cfg = make_config(args)
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, device, total_steps=500, curriculum=Curriculum(cfg))
    trainer.begin_life()
    worlds = reference_worlds(cfg, args.beings, 0)
    life = Life(trainer, worlds, names=[f"being-{i}" for i in range(len(worlds))], guidance=0.8)
    hours = [MORNING + (EVENING - MORNING) * k / 40 for k in range(40)]
    done = [0]

    def steps(count: int) -> None:
        for _ in range(count):
            sweep_clock(worlds, hours[done[0] % len(hours)])
            life.step()
            done[0] += 1

    steps(3)                                                 # warmed up, not timed
    spent = best(lambda: steps(args.steps), args.repeats, clock) / args.steps
    say(f"  accelerated  one step ({len(worlds)} beings, {cfg.sequence_length} ticks each, "
        f"{cfg.modalities}): {spent:.3f} s")
    return {"seconds_per_step": round(spent, 4), "beings": len(worlds), "ticks_per_stretch": cfg.sequence_length}


def bench_night(args, device) -> Dict[str, Any]:
    """The ``night`` part: a life lives ``--night-ticks`` ticks and is told ``TOLD`` (in its journal);
    then each phase of its night runs on its share of ``--night-minutes``. Gives each phase's budget,
    wall and CPU seconds, and its summary."""
    import torch

    from brain.embodiment.night import EMBODIED_PHASES

    cfg = make_config(args)
    folder = Path(tempfile.mkdtemp(prefix="bench-night-", dir=args.tmp))
    living = make_living(args, cfg, device, folder)
    out: Dict[str, Any] = {}
    try:
        living.run(args.night_ticks)
        journal = Path(living.args.journal)
        journal.parent.mkdir(parents=True, exist_ok=True)
        with open(journal, "a", encoding="utf-8") as handle:
            handle.write(TOLD * 6)
        torch.manual_seed(1)
        phases = living._phases()
        for name, share in (("diary", 0.0),) + tuple(EMBODIED_PHASES):
            run = phases.get(name)
            if run is None:
                continue
            budget = max(share * args.night_minutes, 0.05)
            wall, cpu = time.monotonic(), time.process_time()
            result = dict(run(budget) or {})
            wall, cpu = time.monotonic() - wall, time.process_time() - cpu
            summary = " ".join(str(result.get("summary", "")).split())
            out[name] = {"budget_s": round(budget * 60, 1), "wall_s": round(wall, 2),
                         "cpu_s": round(cpu, 2), "summary": summary}
            say(f"  night  {name:12s} budget {budget * 60:6.1f} s · {wall:6.2f} s ({cpu:.2f} s of CPU) · {summary[:110]}")
    finally:
        living.close()
        shutil.rmtree(folder, ignore_errors=True)
    return out


def godot_binary(given: Optional[str]) -> Optional[str]:
    """The Godot binary to run: ``given``, else ``$GODOT_BIN``, ``godot`` or ``godot4`` on the PATH,
    else the one ``get_godot.py`` put in ``world/realistic/bin``; None when there is none."""
    candidates = [given, os.environ.get("GODOT_BIN"), shutil.which("godot"), shutil.which("godot4")]
    sys.path.insert(0, str(REPO / "world" / "realistic"))
    try:
        import get_godot

        found = get_godot.find_binary()
        candidates.append(str(found) if found else None)
    except ImportError:
        pass
    finally:
        sys.path.remove(str(REPO / "world" / "realistic"))
    return next((c for c in candidates if c), None)


def bench_godot(args) -> Dict[str, Any]:
    """The ``godot`` part: the realistic world started headless in lockstep (or under ``xvfb-run`` with
    a view) and a being acting at once: ticks a second, the median act, and the world's own step and
    observation times from its ``TIMING`` lines. Skipped without a Godot binary."""
    from world.api import Action
    from world.realistic_client import RealisticWorld

    binary = godot_binary(args.godot)
    if binary is None:
        say("  godot  no Godot binary (--godot, $GODOT_BIN, PATH or world/realistic/get_godot.py): skipped")
        return {"skipped": "no Godot binary"}
    folder = Path(tempfile.mkdtemp(prefix="bench-godot-", dir=args.tmp))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    token = folder / "admin-token"
    log = open(folder / "godot.log", "w+")
    view = int(getattr(args, "godot_view", 0) or 0)
    command = [binary, "--headless", "--path", str(REPO / "world" / "realistic")]
    if view:                     # its eye drawn: a display and OpenGL (software without a GPU)
        command = ["xvfb-run", "-a", "-s", "-screen 0 1280x720x24", binary, "--path",
                   str(REPO / "world" / "realistic"), "--rendering-driver", "opengl3"]
    command += ["--", "--server",
               "--clock", "sim", "--start", "09:00", "--pace", "lockstep", "--port", str(port),
               "--timing", "100", "--quit-after", "900", "--admin-token-file", str(token),
               "--being-token-file", str(folder / "being-token"),
               "--visitors-file", str(folder / "visitors.json")]
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 120
        while not token.exists() or not _listening(port):
            if process.poll() is not None or time.monotonic() > deadline:
                log.seek(0)
                raise RuntimeError("the Godot world did not start:\n" + log.read()[-2000:])
            time.sleep(0.2)
        world = RealisticWorld(f"ws://127.0.0.1:{port}/ws", admin_token=token.read_text().strip(),
                               timeout=600, view_size=view)
        world.join("Ada")
        if view:
            world.place("Ada", 6.0, 5.6, 1.5708)          # the hall, the mirror in view (two passes)
        rng = random.Random(1)
        for _ in range(20):
            world.act("Ada", Action(forward=1.0, turn=rng.uniform(-1.0, 1.0)))
        times = []
        for _ in range(args.godot_ticks):
            action = Action(forward=rng.choice([0.0, 1.0, 1.0, 0.5]), turn=rng.uniform(-1.0, 1.0))
            began = time.perf_counter()
            world.act("Ada", action)
            times.append(time.perf_counter() - began)
        world.close()
        time.sleep(0.5)
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        log.seek(0)
        said = log.read()
        log.close()
        shutil.rmtree(folder, ignore_errors=True)
    timing = [dict((k, float(v)) for k, v in re.findall(r"(\w+)=([\d.]+)", line))
              for line in said.splitlines() if line.startswith("TIMING")]
    step = statistics.mean(t["step_ms"] for t in timing) if timing else float("nan")
    send = statistics.mean(t["observe_send_ms"] for t in timing) if timing else float("nan")
    median = 1000 * statistics.median(times)
    how = f"a {view}x{view} view under xvfb" if view else "headless, no view"
    say(f"  godot  lockstep, {how}: {len(times) / sum(times):.1f} ticks/s · an act {median:.1f} ms "
        f"(median) · the world's step {step:.2f} ms, its observations {send:.2f} ms")
    return {"view": view, "ticks_per_second": round(len(times) / sum(times), 1), "act_ms_median": round(median, 2),
            "step_ms": round(step, 3), "observe_send_ms": round(send, 3)}


def _listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


# ------------------------------------------------------------------ main
def main(argv: Optional[List[str]] = None) -> int:
    """The command line (the module docstring): run the parts asked for, print their numbers, and write
    them to ``--json`` as well when asked."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", choices=PARTS, default=[],
                        help=f"what to measure (default: all of {', '.join(PARTS)})")
    parser.add_argument("--preset", default=None, help="the brain (default: the tiny one the tests use)")
    parser.add_argument("--modalities", default="text,scene")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=3, help="best of this many runs")
    parser.add_argument("--world-ticks", type=int, default=2000)
    parser.add_argument("--life-ticks", type=int, default=200)
    parser.add_argument("--no-mind", action="store_true", help="the life's tick without the Mind")
    parser.add_argument("--steps", type=int, default=10, help="accelerated steps a run")
    parser.add_argument("--beings", type=int, default=4, help="accelerated beings (as run_life.py)")
    parser.add_argument("--night-ticks", type=int, default=600, help="ticks lived before the night")
    parser.add_argument("--night-minutes", type=float, default=3.0, help="the night compressed into this")
    parser.add_argument("--godot", default=None, help="the Godot binary")
    parser.add_argument("--godot-ticks", type=int, default=300)
    parser.add_argument("--godot-view", type=int, default=0,
                        help="the Godot being's eye, pixels a side (0: none, headless)")
    parser.add_argument("--views", type=lambda v: [int(x) for x in v.split(",") if x], default=[224, 448],
                        help="the reference world's rendered views, pixels a side (default 224,448)")
    parser.add_argument("--tmp", default=None, help="where the temporary lives go")
    parser.add_argument("--json", default=None, help="also write the numbers here")
    args = parser.parse_args(argv)

    import torch

    parts = list(args.parts) or list(PARTS)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(int(os.environ.get("OMP_NUM_THREADS", "1") or 1), 1))
    clock = Clock(args.device)
    say(f"bench: {', '.join(parts)} · brain {args.preset or 'tiny (tests/test_embodiment.py)'} on "
        f"{args.device} · timed in {clock.kind}, best of {args.repeats} · {os.cpu_count()} CPUs, "
        f"torch threads {torch.get_num_threads()}")
    results: Dict[str, Any] = {"clock": clock.kind, "repeats": args.repeats, "preset": args.preset or "tiny",
                               "device": args.device}
    if "world" in parts:
        results["world"] = bench_world(args, clock)
    if "life" in parts:
        results["life"] = bench_life(args, clock, device)
    if "accelerated" in parts:
        results["accelerated"] = bench_accelerated(args, clock, device)
    if "night" in parts:
        results["night"] = bench_night(args, device)
    if "godot" in parts:
        results["godot"] = bench_godot(args)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))
        say(f"written: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
