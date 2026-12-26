"""Sim-to-real checks: the same skill scripts on the simulated body and the real one.

Before the being moves into a robot, the owner should see how far the simulated body it
grew up in is from the real one: how long skills take and how often they work, how
fast it walks, how steady its perception is, how often it bumps into things, how fast
its battery drains and its motors warm. This script runs **skill scripts** (JSON,
``world/robot/scripts/``) through the bridge and the safety layer, records every tick
in the trace format (``bridge.TraceWriter``; ``docs/robot.md``, "Recorded runs"), and
compares statistics::

    # on the robot's computer, a person watching, the e-stop in hand: record real runs
    python -m world.robot.sim2real run --config /etc/hbp/robot.toml --out recordings/real --runs 3
    # anywhere: run the same scripts on the simulated body and compare
    python -m world.robot.sim2real compare --config world/robot/sim.toml --real recordings/real

Without recordings it prints the simulated body's statistics and says there is nothing
real to compare yet. A statistic whose relative gap is above ``--tolerance`` is flagged.

A **skill script**::

    {"name": "fetch-cup", "about": "...",
     "start": [x, y, heading],      # the simulated body starts here; place the real one there
     "people": false,               # the simulated household (a real run: as it happens)
     "steps": [{"skill": "walk_to", "target": "cup"},           # a kind: the nearest one seen
               {"skill": "walk", "velocity": [0.4, 0, 0], "seconds": 3},
               {"skill": "turn", "angle": 3.14}, {"skill": "look_at", "head": [0, -0.3]},
               {"skill": "walk_to", "pose": [x, y, heading]}, {"wait": 1.0}, ...]}
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ..api import TICK_SECONDS
from .bridge import RobotWorld, TraceWriter
from .driver import Pose, Skill, Target

SCRIPTS = Path(__file__).with_name("scripts")


def load_scripts(where: Path = SCRIPTS) -> List[Dict[str, Any]]:
    """The skill scripts in a folder (every ``*.json``, by name), or the one script ``where`` names."""
    paths = sorted(where.glob("*.json")) if where.is_dir() else [where]
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def _skill(step: Dict[str, Any], world: RobotWorld) -> Skill:
    """The ``Skill`` one script step asks for. A ``target`` is a kind: the nearest thing of that kind
    the tracker has seen (not a reflection), or, when none has been seen, a target named
    ``unseen-<kind>`` that ``run_script`` skips. A walk's ``seconds`` become how long it is held."""
    name = step["skill"]
    target = None
    if "target" in step:
        kind = str(step["target"])
        tracks = [t for t in world.perception.tracker.tracks.values() if t.kind == kind and not t.reflection]
        if tracks:
            pose = world.sensing.pose if world.sensing is not None else Pose()
            near = min(tracks, key=lambda t: math.dist(t.position[:2], (pose.x, pose.y)))
            target = world.perception.tracker.target(near.id)
        else:
            target = Target(id=f"unseen-{kind}", kind=kind)
    pose = Pose(*step["pose"]) if "pose" in step else None
    skill = Skill(name, target=target, pose=pose, origin="script",
                  velocity=tuple(step.get("velocity", (0.0, 0.0, 0.0))), angle=float(step.get("angle", 0.0)),
                  head=tuple(step["head"]) if "head" in step else None, force=float(step.get("force", 0.0)),
                  text=str(step.get("text", "")))
    if name == "walk":
        skill.ttl = float(step.get("seconds", 1.0))
    return skill


def run_script(world: RobotWorld, script: Dict[str, Any], label: str) -> None:
    """One run of a script on a joined body; its ticks go to the body's trace."""
    trace = world.trace
    for index, step in enumerate(script.get("steps", [])):
        if trace is not None:
            trace.context = {"script": script["name"], "run": label, "step": index,
                             "skill": step.get("skill", "wait")}
        if "wait" in step:
            world.step(float(step["wait"]))
            continue
        skill = _skill(step, world)
        if skill.target is not None and skill.target.id.startswith("unseen-"):
            world.step(TICK_SECONDS)                  # a failed step is still a tick in the trace
            continue
        world.run_skill(skill, timeout=float(step.get("timeout", 60.0)))
    if trace is not None:
        trace.context = {"script": script["name"], "run": label, "step": "end", "skill": "end"}
    world.step(TICK_SECONDS)


def run(config: Path, scripts: Sequence[Dict[str, Any]], runs: int = 1, out: Optional[Path] = None,
        seed: int = 0, log=print) -> List[Dict[str, Any]]:
    """Run every script ``runs`` times on the body ``config`` names; the trace rows."""
    rows: List[Dict[str, Any]] = []
    for script in scripts:
        for n in range(runs):
            label = f"{script['name']}#{n + 1}"
            trace = TraceWriter(out / f"{script['name']}.jsonl" if out else None)
            sim = {"people": bool(script.get("people", False))}
            if script.get("start"):
                sim["at"] = list(script["start"])
            world = RobotWorld.from_config(config, seed=seed + n, sim_options=sim, trace=trace,
                                           log=lambda *_: None)
            try:
                trace.context = {"script": script["name"], "run": label, "step": "start", "skill": "start"}
                world.join("robot")
                run_script(world, script, label)
            finally:
                world.leave("robot")
            rows.extend(trace.rows)
            log(f"  {label}: {len(trace.rows)} ticks" + (f" -> {trace.path}" if trace.path else ""))
    return rows


def read_traces(where: Path) -> List[Dict[str, Any]]:
    """The trace rows of every ``*.jsonl`` in a folder (or of one file), in file order."""
    paths = sorted(where.glob("*.jsonl")) if where.is_dir() else [where]
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


# ------------------------------------------------------------------ statistics
def statistics_of(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Per script: the numbers compared between the simulated and the real body."""
    by_script: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_script[row.get("script", "?")][row.get("run", "?")].append(row)
    out: Dict[str, Dict[str, float]] = {}
    for script, runs in sorted(by_script.items()):
        stats: Dict[str, List[float]] = defaultdict(list)
        outcomes: Dict[str, List[float]] = defaultdict(list)
        seconds: Dict[str, List[float]] = defaultdict(list)
        for ticks in runs.values():
            ticks = sorted(ticks, key=lambda r: (r.get("tick", 0), r.get("t", 0.0)))
            minutes = max((ticks[-1]["t"] - ticks[0]["t"]) / 60.0, 1e-6)
            stats["duration_s"].append(minutes * 60.0)
            speeds = [math.hypot(*r["velocity"][:2]) for r in ticks
                      if set(r.get("running", [])) & {"walk", "walk_to"} and math.hypot(*r["velocity"][:2]) > 0.02]
            if speeds:
                stats["walk_speed_mean"].append(statistics.fmean(speeds))
                stats["walk_speed_max"].append(max(speeds))
            stats["seen_per_tick"].append(statistics.fmean(len(r.get("seen", [])) for r in ticks))
            jitter = []                               # how a thing's bearing wavers while the body is still
            for before, after in zip(ticks, ticks[1:]):
                if math.hypot(*after["velocity"][:2]) > 0.02 or abs(after["velocity"][2]) > 0.02:
                    continue
                was = {s["id"]: s["bearing"] for s in before.get("seen", [])}
                jitter.extend(abs(s["bearing"] - was[s["id"]]) for s in after.get("seen", []) if s["id"] in was)
            if jitter:
                stats["bearing_jitter"].append(statistics.fmean(jitter))
            bumps = [c for r in ticks for c in r.get("contacts", []) if not c.get("expected")]
            stats["contacts_per_min"].append(len(bumps) / minutes)
            stats["contact_force_max"].append(max((c["force"] for c in bumps), default=0.0))
            stats["battery_per_min"].append((ticks[0]["battery"] - ticks[-1]["battery"]) / minutes)
            first, last = ticks[0].get("temperatures", {}), ticks[-1].get("temperatures", {})
            rises = [(last[k] - first[k]) / minutes for k in first if k in last]
            if rises:
                stats["warming_per_min"].append(max(rises))
            stats["safety_per_min"].append(sum(len(r.get("safety", [])) for r in ticks) / minutes)
            for r in ticks:
                for result in r.get("results", []):
                    if result["status"] in ("succeeded", "failed", "refused"):
                        outcomes[result["skill"]].append(1.0 if result["status"] == "succeeded" else 0.0)
                        if result["status"] == "succeeded" and result.get("seconds"):
                            seconds[result["skill"]].append(result["seconds"])
        summary = {name: statistics.fmean(values) for name, values in stats.items() if values}
        for skill, values in outcomes.items():
            summary[f"{skill}_success"] = statistics.fmean(values)
        for skill, values in seconds.items():
            summary[f"{skill}_seconds"] = statistics.fmean(values)
        summary["runs"] = float(len(runs))
        out[script] = summary
    return out


def compare(sim: Dict[str, Dict[str, float]], real: Dict[str, Dict[str, float]],
            tolerance: float = 0.25) -> List[Dict[str, Any]]:
    """Every statistic both have: the simulated value, the real one, the gap."""
    rows = []
    for script in sorted(set(sim) | set(real)):
        mine, theirs = sim.get(script, {}), real.get(script, {})
        for name in sorted(set(mine) | set(theirs)):
            if name == "runs":
                continue
            a, b = mine.get(name), theirs.get(name)
            row = {"script": script, "statistic": name, "sim": a, "real": b, "gap": None, "flag": False}
            if a is not None and b is not None:
                # Relative to the real value; a success rate near 0 is measured against 10 %, so
                # one success more is not an endless gap.
                scale = max(abs(b), 1e-3 if "success" not in name else 0.1)
                row["gap"] = (a - b) / scale
                row["flag"] = abs(row["gap"]) > tolerance
            rows.append(row)
    return rows


def report(rows: List[Dict[str, Any]], real_present: bool) -> str:
    """The comparison as a table for the terminal: each statistic's simulated and real value and their
    gap, flagged past the tolerance; without real recordings, how to make them."""
    def number(value) -> str:
        return "-" if value is None else f"{value:.3g}"

    lines = []
    if not real_present:
        lines.append("No real recordings to compare yet: the simulated body's statistics follow.")
        lines.append("Record real runs on the robot with `python -m world.robot.sim2real run --config "
                     "<robot.toml> --out <dir>` (a person supervising, e-stop in hand).")
    lines.append(f"{'script':16s} {'statistic':24s} {'sim':>10s} {'real':>10s} {'gap':>8s}")
    for row in rows:
        gap = "-" if row["gap"] is None else f"{100 * row['gap']:+.0f}%"
        lines.append(f"{row['script'][:16]:16s} {row['statistic'][:24]:24s} {number(row['sim']):>10s} "
                     f"{number(row['real']):>10s} {gap:>8s}" + ("  <-- gap" if row["flag"] else ""))
    flagged = sum(r["flag"] for r in rows)
    if real_present:
        lines.append(f"{flagged} of {sum(r['gap'] is not None for r in rows)} statistics differ by more "
                     f"than the tolerance.")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (the module docstring): ``run`` records the scripts on the configured body;
    ``compare`` runs them on the simulated body and compares them with ``--real``'s traces."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["run", "compare"])
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("sim.toml"),
                        help="the driver configuration (run: the body to record; compare: the simulated one)")
    parser.add_argument("--scripts", type=Path, default=SCRIPTS)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None, help="run: where the traces go")
    parser.add_argument("--real", type=Path, default=None, help="compare: the real body's traces")
    parser.add_argument("--tolerance", type=float, default=0.25)
    parser.add_argument("--json", type=Path, default=None, help="compare: also write the comparison here")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    scripts = load_scripts(args.scripts)
    if args.action == "run":
        run(args.config, scripts, runs=args.runs, out=args.out, seed=args.seed)
        return 0
    print(f"Running {len(scripts)} script(s) x {args.runs} on {args.config} ...")
    sim = statistics_of(run(args.config, scripts, runs=args.runs, seed=args.seed))
    real_rows = read_traces(args.real) if args.real is not None and args.real.exists() else []
    real = statistics_of(real_rows)
    rows = compare(sim, real, args.tolerance)
    print(report(rows, bool(real_rows)))
    if args.json is not None:
        args.json.write_text(json.dumps({"sim": sim, "real": real, "comparison": rows}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
