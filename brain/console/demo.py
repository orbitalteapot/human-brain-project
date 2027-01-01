"""A demonstration of the console, with stand-in machines and nothing run: for looking at it.

    python -m brain.console.demo --set owner --port 18070      # then http://127.0.0.1:18070/
    python -m brain.console.demo --set spark --port 18071

``DemoBackend`` answers what ``manager.Backend`` answers, from made-up machines, and "runs" an
action by saying what it would run (a move changes its own plan, so the page shows it moved).
Two sets:

* ``owner``: one PC with a 12-core Xeon at 2.7 GHz, 128 GB of RAM, a GTX 1080 and a GTX 1070,
  the brain held in its RAM with its heaviest layers on the 1080 (the offload path), a laptop
  with an RTX 2060, and a gaming PC with an RTX 4090 and 128 GB of RAM, its agent connected,
  running nothing yet (the one the main role can be handed to);
* ``spark``: the full set docs/setup.md describes: a DGX Spark, a 32 GB GPU PC, a 16 GB world
  PC, the anchors' NAS.

The sizes' memory figures are what ``python -m brain.growth fit`` counted on this repository's
machine for those machines (the Spark set's as they are; the owner's in fp32 with plain AdamW,
the offload path's, scaled from the counts in RAM); the speeds, loads, backups and nights are
made up to show the page, and the page says "Demo data" on every section. The console token of a
demonstration is printed as it starts.

What the page asks for "runs" as a story: a machine paired joins a few seconds later; the main role
handed to another machine (``main``) goes step by step, then this page goes on as the new main
machine's console, every other machine finding it again over the next seconds, one by one (one
that was off, later); a machine removed leaves the set, its parts placed again; a restore says
what it brought back and what is lost, and waits for Start. The owner's settings change as asked:
who writes its code changes (``code-writer``), the world's library and person-runner, the anchors;
a welfare pause (the ``spark`` set's) lifts with a reason; someone registered joins the registry.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

from . import actions as A
from .. import placement as P
from .manager import Backend, Manager, serve

GIB = 2 ** 30
DAY = 86400.0


def _card(name: str, gib: float, capability: str) -> Dict[str, object]:
    """A card as fit lists it."""
    return {"name": name, "memory": gib * GIB, "capability": capability}


def _machine(name: str, kind: str, gib: float, cards: Sequence[Dict[str, object]], source: str = "enrolled",
             reported: float = 0.0, cpu: Optional[Dict[str, object]] = None, counted: bool = True, why: str = "",
             roles: Sequence[str] = ()) -> Dict[str, object]:
    """A machine as fit lists it (``Machine.as_dict``)."""
    return {"name": name, "kind": kind, "memory": gib * GIB, "cards": list(cards), "source": source,
            "reported": reported, "online": None, "counted": counted, "why": why, "roles": list(roles), "told": "",
            "cpu": cpu or {}}


#: The owner's machine as speed.py takes it: its CPU (AVX, no FMA: an older Xeon), the card fit gives the
#: brain's heaviest layers, and both cards by night (fit's ``_learning``: the 1080 and the 1070 in turn).
XEON_CPU = {"cores": 12, "ghz": 2.7, "flops_per_cycle": 16}


def _xeon_cards() -> Tuple[Dict[str, object], Dict[str, object]]:
    """The GTX 1080 as speed.py reads it, and the 1080 and 1070 by night (their throughput by memory)."""
    from ..growth import speed as S

    one = {"name": "GeForce GTX 1080", "memory": 8 * GIB, "tflops": S.published_tflops("GeForce GTX 1080", (6, 1))}
    other = S.published_tflops("GeForce GTX 1070", (6, 1))
    both = {"name": "GTX 1080 + GTX 1070", "memory": 16 * GIB, "tflops": (float(one["tflops"]) + other) / 2}
    return one, both


def _speeds(preset: str, trainable_b: float, donor: str, cpu: Optional[Dict[str, object]] = None,
            cards: bool = True) -> Tuple[Optional[Dict[str, object]], Optional[Dict[str, object]]]:
    """``preset``'s speed on the owner's machine as fit gives it (the offload path, the GTX 1080:
    ``speed.estimate_for``) and its learning on each path (fit's ``_learning``: the CPU alone, the
    1080, both cards by night, a rented H100): speed.py's own estimates, computed here. With
    ``cpu`` and no ``cards`` (the Spark's set): its CPU alone and a rented H100."""
    from types import SimpleNamespace

    from ..growth import speed as S

    cfg = SimpleNamespace(language_init=f"donor:{donor}" if donor else "")
    one, both = _xeon_cards()
    cpu = cpu or XEON_CPU
    offload = S.estimate_for(preset, cfg, "offload", cpu, one, trainable_b * 1e9) if cards else None
    paths = [("the CPU alone", S.estimate_for(preset, cfg, "cpu", cpu, None, trainable_b * 1e9), "cpu")]
    if cards:
        paths += [("offload: GTX 1080", offload, "offload"),
                  ("offload, by night: GTX 1080 + GTX 1070", S.estimate_for(preset, cfg, "offload", cpu, both,
                                                                            trainable_b * 1e9), "offload")]
    paths.append(("a rented H100 (a trip)", S.gpu_estimate(preset, cfg, trainable_b * 1e9, S.bf16_tflops("H100"), "trip"),
                  "gpu"))
    learning = {"preset": preset, "paths": [dict(S.learning(sp, kind), label=label) for label, sp, kind in paths
                                            if sp is not None]}
    return (offload.as_dict() if offload is not None else None), learning


def _row(preset: str, trainable_b: float, donor: str, day: float, night: float, device: float, mode: str = "whole",
         layers: int = 16, trained: Optional[int] = None, path: str = "", speed: Optional[Dict[str, object]] = None):
    """A size as fit's rows carry it."""
    trained = layers if trained is None else trained
    lives = day <= device
    whole = mode in ("whole", "across")
    every = 1 if whole else (0 if mode == "rest" else -(-layers // max(trained, 1)))
    return {"preset": preset, "trainable": int(trainable_b * 1e9), "trainable_b": trainable_b, "language": bool(donor),
            "donor": donor, "language_words": f"yes: {donor.split('/')[-1]}'s layers" if donor else "no: grown from nothing",
            "day_gb": day, "night_gb": night, "device_gb": device, "lives": lives, "fits": lives and whole,
            "headroom": lives and whole and night < 0.9 * device, "path": path, "speed": speed,
            "night": {"mode": mode, "layers": list(range(trained)) if mode != "rest" else [], "total": layers,
                      "every": every, "start": 0,
                      "words": {"whole": "trains the whole brain", "partial": f"trains {trained} of {layers} workspace layers",
                                "rest": "rests"}[mode] if mode in ("whole", "partial", "rest") else mode,
                      "reason": ""}}


# ------------------------------------------------------------------ the owner's machines
def owner_set(now: float) -> Dict[str, object]:
    """The owner's machines (the module docstring): status, fit's answer and the rest."""
    xeon_cpu = {"model": "Intel Xeon", "cores": 12, "threads": 24, "ghz": 2.7, "flops_per_cycle": 16, "bf16": False}
    machines = [
        _machine("xeon", "gpu", 128, [_card("GeForce GTX 1080", 8, "6.1"), _card("GeForce GTX 1070", 8, "6.1")],
                 source="here", cpu=xeon_cpu),
        _machine("laptop", "gpu", 16, [_card("GeForce RTX 2060", 6, "7.5")], reported=now - 140,
                 cpu={"model": "Intel Core i7", "cores": 6, "ghz": 2.6, "flops_per_cycle": 32}, roles=["encoders"]),
        _machine("gamer", "gpu", 128, [_card("GeForce RTX 4090", 24, "8.9")], reported=now - 35,
                 cpu={"model": "AMD Ryzen 9 7950X", "cores": 16, "ghz": 4.5, "flops_per_cycle": 32}, roles=["encoders"]),
    ]
    placement = {"core": "xeon", "trip": False, "shards": [], "path": "offload", "brain_card": "xeon:0",
                 "roles": {"xeon": ["life", "brain", "world", "asr", "people", "advisor", "gateway"], "laptop": ["senses"]},
                 "cards": {"xeon": {"0": ["brain"], "1": ["world"]}, "laptop": {"0": ["senses"]}},
                 "cpu_roles": {"xeon": ["asr", "people", "advisor"]}, "on_core": ["asr", "people", "advisor"],
                 # Its advisor on the CPU beside the brain (docs/advisor.md), as fit places it.
                 "advisor": {"machine": "xeon", "card": "cpu", "model": "Qwen/Qwen3.5-35B-A3B", "quant": "Q4_K_M",
                             "threads": 6, "ram_gb": 22.4, "card_gb": 0.0,
                             "speed": {"tokens_per_second": 14.5, "prompt_tokens_per_second": 46.7,
                                       "answer_seconds": 15.3, "threads": 6, "how": "estimated"}},
                 "unplaced": {"teacher": "no card here of Turing or newer holds it (~10 GB): the brain learns without "
                                         "distillation at home, and with it on a training trip (./hbp trip)"},
                 "loads": {}, "phones": [], "notes": [], "why": ""}
    off = "offload"
    sized = [("6gb", 0.41, "", 23.0, 37.6, {}), ("8gb", 0.52, "", 23.5, 40.6, {}), ("12gb", 0.86, "", 26.0, 52.4, {"layers": 7}),
             ("16gb", 0.95, "", 26.5, 55.1, {"layers": 12}),
             ("small-donor", 1.32, "Qwen/Qwen3.5-0.8B", 29.4, 63.7, {"layers": 12}),
             ("24gb", 1.37, "", 29.8, 66.5, {"layers": 13}), ("32gb", 1.9, "", 32.8, 77.7, {"layers": 14}),
             ("spark-donor", 4.08, "Qwen/Qwen3.5-2B", 52.4, 141.3, {"mode": "partial", "layers": 16, "trained": 11}),
             ("spark", 4.97, "", 58.8, 160.2, {"mode": "partial", "layers": 24, "trained": 14}),
             ("spark-max", 8.06, "Qwen/Qwen3.5-4B", 71.7, 208.0, {"mode": "partial", "layers": 16, "trained": 6})]
    rows, learning = [], []
    for preset, size, donor, day, night, how in sized:
        speed, learned = _speeds(preset, size, donor)
        rows.append(_row(preset, size, donor, day, night, 137.4, path=off, speed=speed, **how))
        if donor and day <= 137.4:
            learning.append(learned)
    brain = dict(copy.deepcopy(rows[7]), checkpoint="checkpoints/life.pt", grow=None, asked="none")
    brain["night"].update(layers=[11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5], start=11)
    sizes = {"rows": rows, "largest": "32gb", "recommended": "small-donor", "recommended_roomy": True, "roomier": None,
             "path": off, "grown": None, "brain": brain, "language_fits": True, "smallest_language": None,
             "optimizer": "AdamW (fp32 state)", "learning": learning,
             "more_ram": [{"ram_gb": 256, "largest": rows[9]}]}
    fit = {"schema": "hbp-fit/1", "machines": machines, "placement": placement, "sizes": sizes, "sizes_why": "",
           "verdict": ["The living brain (spark-donor, 4.08B, Qwen3.5-2B's layers) lives here by day in 52 of 137 GB "
                       "and trains 11 of its 16 layers a night, every layer in 2 nights: it is never cut down.",
                       f"It thinks a moment in ~{rows[7]['speed']['moment']:.2f} s with its heaviest layers on the GTX "
                       f"1080: about {rows[7]['speed']['moment'] / 0.2:.0f}x slower than real time (a tick is 0.2 s), so "
                       f"the world waits for it (lockstep).",
                       f"For a new brain: small-donor (1.32B, Qwen3.5-0.8B's layers) fits whole, ~"
                       f"{rows[4]['speed']['moment']:.2f} s a moment: close to real time.",
                       "On a rented H100 its infancy runs several times faster than here (How fast it learns, below)."]}
    plan = P.from_fit({"machines": machines, "placement": placement}, "spark-donor")
    plan.update(version=P.VERSION, written="2026-12-26T14:58:00", by="./hbp fit --apply")
    load_x = {"t": now, "cpu": 0.64, "cores": 12, "ram_gib": 125.8, "ram_free_gib": 61.2,
              "cards": [{"index": 0, "name": "GeForce GTX 1080", "used_gib": 6.9, "total_gib": 8.0, "busy": 71.0,
                         "temperature": 71.0},
                        {"index": 1, "name": "GeForce GTX 1070", "used_gib": 5.8, "total_gib": 8.0, "busy": 38.0,
                         "temperature": 63.0}]}
    load_l = {"t": now - 140, "cpu": 0.22, "cores": 6, "ram_gib": 15.6, "ram_free_gib": 9.1,
              "cards": [{"index": 0, "name": "GeForce RTX 2060", "used_gib": 4.4, "total_gib": 6.0, "busy": 27.0,
                         "temperature": 58.0}]}
    nights = [f"2026-11-{d:02d}" for d in range(27, 31)] + [f"2026-12-{d:02d}" for d in range(1, 26)]
    status = {"schema": "hbp-status/1", "this": {"name": "xeon", "roles": ["all"], "load": load_x},
              "services": [{"service": s, "state": "running", "health": "healthy"} for s in
                           ("life", "writer", "selfchange", "page", "door", "world", "people")],
              "fit_machines": machines, "fit_placement": placement,
              "reports": [{"name": "laptop", "connected": True, "t": now - 140, "load": load_l,
                           "applied": {"ok": True, "seq": "2026-12-26T14:58:00"}, "can": ["handover", "main", "setup"],
                           # Its live senses' round trips, as the life would have measured them (Wi-Fi).
                           "latency": {"median_ms": 38.0, "p95_ms": 72.0, "measured": 64, "late": 3}},
                          {"name": "gamer", "connected": True, "t": now - 35, "can": ["handover", "main", "setup"],
                           "load": {"t": now - 35, "cpu": 0.05, "cores": 16, "ram_gib": 125.0, "ram_free_gib": 117.2,
                                    "cards": [{"index": 0, "name": "GeForce RTX 4090", "used_gib": 0.6, "total_gib": 24.0,
                                               "busy": 1.0, "temperature": 38.0}]},
                           "applied": {"ok": True, "seq": "2026-12-26T14:58:00"},
                           "latency": {"median_ms": 7.0, "p95_ms": 11.0, "measured": 64, "late": 0}}],
              "plan": plan, "trip": {"history": [], "where": "home"}, "brain_gb": 52.4,
              "backup": {"to": "owner@nas.lan:/volume1/hbp", "nights": nights,
                         "last_good": {"t": now - 5.6 * 3600, "night": "2026-12-25", "bytes": 412e9, "sent": 21.4e9,
                                       "files": 182_311},
                         "last_try": {"t": now - 5.6 * 3600, "night": "2026-12-25", "ok": True}},
              "disk": {"path": "/var/lib/docker", "total": 3.84e12, "used": 1.21e12, "free": 2.63e12,
                       "rate_per_day": 19.6e9},
              "settings": _settings("advisor", "here", {"machine": "xeon", "card": "cpu",
                                                         "url": "http://people-models:8081/v1"}, True)}
    # Its tick as the life measures it (./hbp life latency): the brain in RAM, the world waiting for it.
    tick = {"ticks": 51_240, "tick_ms": 3120.4, "brain_ms": 2894.1, "world_ms": 226.3, "brain_share": 0.927,
            "world_share": 0.073, "budget_ms": 200.0, "lockstep": True, "ticks_per_second": 0.32}
    return {"status": status, "fit": fit, "night": _night(now, partial=True), "tick": tick, "grow": [
        "The living brain: spark-donor, 4.08B, 16 workspace layers x 2,048 units.",
        "Its nights train 11 of its 16 layers here: growth waits until its nights train it whole",
        "(more RAM, a card that trains in bf16, or a training trip). Nothing to grow now."], "can_grow": False}


# ------------------------------------------------------------------ the Spark set
def spark_set(now: float) -> Dict[str, object]:
    """The full set of docs/setup.md (the module docstring)."""
    machines = [
        _machine("spark", "spark", 128, [_card("NVIDIA GB10", 128, "12.1")], source="here",
                 cpu={"model": "NVIDIA Grace (Arm)", "cores": 20, "ghz": 3.0, "flops_per_cycle": 32}),
        _machine("gpupc", "gpu", 64, [_card("GeForce RTX 5090", 32, "12.0")], reported=now - 50,
                 cpu={"model": "AMD Ryzen 9", "cores": 16, "ghz": 4.3, "flops_per_cycle": 32},
                 roles=["encoders", "teacher", "gateway"]),
        _machine("worldpc", "gpu", 32, [_card("GeForce RTX 5080", 16, "12.0")], reported=now - 75,
                 cpu={"model": "Intel Core i7", "cores": 8, "ghz": 3.6, "flops_per_cycle": 32}, roles=["asr"]),
        _machine("nas", "gpu", 0, [], counted=False, reported=now - 3 * DAY,
                 why="it has not reported what it has since 3 days ago (./hbp up on it, then ./hbp status here)"),
    ]
    placement = {"core": "spark", "trip": False, "shards": [], "path": "spark", "brain_card": "",
                 "roles": {"spark": ["life"], "gpupc": ["teacher", "senses", "gateway"], "worldpc": ["world", "asr"]},
                 "cards": {}, "cpu_roles": {}, "on_core": [], "phones": ["people"], "notes": [],
                 "unplaced": {"advisor": "the Spark holds only what is trained; a PC that holds the brain in its RAM, "
                                         "or one with 22 GB of RAM to spare, runs it (docs/advisor.md)"},
                 "loads": {"gpupc": {"plan": "32gb", "need_gb": 27.4, "usable_gb": 30.9, "fits": True},
                           "worldpc": {"plan": "16gb", "need_gb": 11.2, "usable_gb": 15.5, "fits": True}}, "why": ""}
    rows = [_row("6gb", 0.41, "", 42.3, 44.4, 128.0, layers=4, path="spark"),
            _row("8gb", 0.52, "", 43.0, 45.6, 128.0, layers=4, path="spark"),
            _row("12gb", 0.86, "", 46.3, 50.1, 128.0, layers=7, path="spark"),
            _row("16gb", 0.95, "", 47.0, 53.8, 128.0, layers=12, path="spark"),
            _row("24gb", 1.37, "", 51.2, 58.5, 128.0, layers=13, path="spark"),
            _row("32gb", 1.9, "", 55.0, 64.0, 128.0, layers=14, path="spark"),
            _row("spark", 4.97, "", 83.9, 100.8, 128.0, layers=24, path="spark"),
            _row("spark-donor", 4.08, "Qwen/Qwen3.5-2B", 76.1, 87.8, 128.0, path="spark"),
            _row("spark-max", 8.06, "Qwen/Qwen3.5-4B", 96.6, 126.4, 128.0, path="spark")]
    for row in rows:
        row["headroom"] = row["night_gb"] < 0.9 * 128
    grown = {"from": "spark-max", "layers": 17, "hidden": 2560, "capacity": 1_000_000, "trainable": 8_160_000_000,
             "trainable_b": 8.16, "steps": 1, "words": "17 layers x 2,560 units", "language": True,
             "language_words": "yes: Qwen3.5-4B's layers", "lines": []}
    brain = dict(copy.deepcopy(rows[8]), checkpoint="checkpoints/life.pt", grow=grown, asked="none")
    sizes = {"rows": rows, "largest": "spark-max", "recommended": "spark-max", "recommended_roomy": False,
             "roomier": "spark-donor", "path": "", "grown": grown, "brain": brain, "language_fits": True,
             "smallest_language": None, "optimizer": "AdamW8bit (bitsandbytes)",
             # fit's figures where speed.py has them: the Grace CPU alone and a rented H100 (none yet
             # for the GB10 itself: ./hbp fit --measure times it).
             "learning": [_speeds(r["preset"], r["trainable_b"], "x", machines[0]["cpu"], cards=False)[1]
                          for r in rows if r["language"]]}
    fit = {"schema": "hbp-fit/1", "machines": machines, "placement": placement, "sizes": sizes, "sizes_why": "",
           "verdict": [
               "The living brain (spark-max, 8.06B, Qwen3.5-4B's layers) lives on the Spark: 97 of 128 GB by day, "
               "the whole brain at night in 126 GB.",
               "Room to grow: to 17 layers x 2,560 units (8.16B) in 1 step (./hbp grow asks for it).",
               "Speed: speed.py has no figure yet for the Spark's own GPU (GB10): ./hbp fit --measure times it there."]}
    plan = P.from_fit({"machines": machines, "placement": placement}, "spark-max")
    plan.update(version=P.VERSION, written="2026-12-20T10:12:00", by="./hbp fit --apply")
    load_s = {"t": now, "cpu": 0.41, "cores": 20, "ram_gib": 119.7, "ram_free_gib": 17.9,
              "cards": [{"index": 0, "name": "NVIDIA GB10", "used_gib": None, "total_gib": None, "busy": 58.0,
                         "temperature": 64.0}]}
    reports = [{"name": "gpupc", "connected": True, "t": now - 50, "applied": {"ok": True},
                "load": {"cpu": 0.18, "cores": 16, "ram_gib": 62.6, "ram_free_gib": 40.3,
                         "cards": [{"index": 0, "name": "GeForce RTX 5090", "used_gib": 26.1, "total_gib": 31.8,
                                    "busy": 44.0, "temperature": 66.0}]}},
               {"name": "worldpc", "connected": True, "t": now - 75, "applied": {"ok": True},
                "load": {"cpu": 0.35, "cores": 8, "ram_gib": 31.2, "ram_free_gib": 19.8,
                         "cards": [{"index": 0, "name": "GeForce RTX 5080", "used_gib": 10.4, "total_gib": 15.9,
                                    "busy": 62.0, "temperature": 69.0}]}}]
    nights = [f"2026-12-{d:02d}" for d in range(3, 26)]
    status = {"schema": "hbp-status/1", "this": {"name": "spark", "roles": ["spark"], "load": load_s},
              "services": [{"service": s, "state": "running", "health": "healthy"} for s in
                           ("life", "writer", "selfchange", "gate", "page", "door", "web-relay", "record-jobs")],
              "fit_machines": machines, "fit_placement": placement, "reports": reports, "plan": plan,
              "trip": {"where": "home", "history": [{"host": "me@h100.rented", "left": "2026-12-10 06:10",
                                                     "returned": "2026-12-12 07:42", "remote": "deleted"}]},
              "brain_gb": 96.6,
              "backup": {"to": "owner@nas.lan:/volume1/hbp", "nights": nights,
                         "last_good": {"t": now - 30 * 3600, "night": "2026-12-24", "bytes": 1.31e12, "sent": 48e9},
                         "last_try": {"t": now - 6 * 3600, "night": "2026-12-25", "ok": False,
                                      "problem": "nas.lan did not answer on port 22"}},
              "disk": {"path": "/var/lib/docker", "total": 3.7e12, "used": 3.05e12, "free": 0.65e12,
                       "rate_per_day": 24.1e9},
              "settings": _settings("", "gpupc", None, False)}
    tick = {"ticks": 902_118, "tick_ms": 148.2, "brain_ms": 121.9, "world_ms": 26.3, "brain_share": 0.823,
            "world_share": 0.177, "budget_ms": 200.0, "lockstep": False, "ticks_per_second": 5.0}
    return {"status": status, "fit": fit, "night": _night(now, partial=False), "tick": tick,
            # A welfare pause, waiting for the owner's reason to lift it.
            "paused": {"why": "sustained distress over three days (a welfare rule)", "since": "2026-12-26T09:14:00"},
            "grow": [
        "The living brain: spark-max, 8.06B, 16 workspace layers x 2,560 units.",
        "Room to grow on the Spark: to 17 layers x 2,560 units (8.16B), in 1 step, over the next night.",
        "./hbp grow asks for it; ./hbp grow --status says how far it is."], "can_grow": True}


def _settings(writes: str, gateway: str, people: Optional[Dict[str, str]], world: bool) -> Dict[str, object]:
    """The owner's settings as ``./hbp status --json`` says them (``console_settings``), made up for a set."""
    advisor = writes == "advisor"
    words = ("Its home advisor writes its code changes at night: small ones, through the same gate. The code writer (a "
             "Claude model, for any change) is off." if advisor else
             "Self-change is off: nothing writes its code changes (the code writer is off, and no advisor runs beside "
             "the life to write in its place).")
    return {"writer": {"enabled": False, "model": "", "requests": 5, "input_tokens": 250_000, "output_tokens": 60_000,
                       "price_in": 4.0, "price_out": 20.0,
                       "cost": "a night at the cap (5 requests, 250,000 input and 60,000 output tokens) costs at most "
                               "$2.20 at $4 / $20 per million (about $66 a month if every night used it all; cache "
                               "reads cost less)",
                       "gateway": "local" if gateway == "here" else "relay", "where": gateway if gateway != "here" else
                       "this machine", "key_here": False, "home": advisor, "home_possible": advisor, "home_chosen": True,
                       "writes": writes, "words": words},
            "world": {"here": world, "kind": "godot", "library": "", "people": world, "people_chosen": None},
            "people": dict(people or {"machine": "", "card": "", "url": ""}),
            "anchors": {"target": "", "key": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIDEMOnotarealkey0000000000000000 hbp-anchor"},
            "gateway": {"mode": "local" if gateway == "here" else "relay", "here": gateway == "here",
                        "planned": "" if gateway == "here" else gateway}}


def _night(now: float, partial: bool) -> Dict[str, object]:
    """A night as the record's report row says it (made up)."""
    phases = [("diary", 4.0, "the day's 1,412 rows written into its diary and checked", True),
              ("relive", 56.0, "1,580 windows of its day relived (53 min of 15 h lived)" if partial else
               "6,240 windows of its day relived", True),
              ("consolidate", 33.0, "what it was told: held-out text 0.6% better", True),
              ("practice", 41.0, "212 checkable questions; held-out text 2.9% worse: undone", False),
              ("connect", 42.0, "a pathway from hearing to memory formed; held-out moments 1.1% better", True),
              ("tune", 25.0, "its core tuned: no better on held-out moments, undone", False),
              ("improve", 24.0, "its weakest measure (naming who spoke): practised; the target rose 4.2 points "
                                "against a control's 0.8", True),
              ("measure", 15.0, "measured and saved", True)]
    plan = {"mode": "partial", "layers": [11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5], "total": 16, "start": 11,
            "reason": "the whole brain's training state needs 141 GB; 128 hold it"} if partial else None
    rotation = []
    if partial:
        from .nights import rotation as turn

        rotation = turn(plan)
    return {"night": {"t": now - 8 * 3600, "day": "2026-12-26", "window": "01:00-05:00", "began": "01:00",
                      "ended": "04:58", "kept": True, "saved": True, "abandoned": None, "lost": None,
                      "trained": ("trained 11 of 16 layers (layers 11..15, 0..5); the rest on the next nights"
                                  if partial else ""),
                      "plan": plan, "phases": [{"phase": n, "minutes": m, "summary": s, "kept": k, "cut_short": ""}
                                               for n, m, s, k in phases],
                      "growth": [], "rotation": rotation,
                      "changes": [{"id": "c-20261226-0112", "status": "kept", "reason": "a helper that names a voice "
                                   "it heard before, for its weakest measure"},
                                  {"id": "c-20261225-0140", "status": "undone", "reason": "measured worse the next night"}]}}


# ------------------------------------------------------------------ the backend
class DemoBackend(Backend):
    """``Backend`` over a demonstration set: nothing runs; a move changes the set's plan."""

    demo = True

    def world_call(self) -> Dict[str, object]:
        """No world in a demonstration: nothing rings."""
        return {"ringing": None, "on": None}

    def __init__(self, which: str = "owner", home: Optional[Path] = None, pace: float = 0.25, newborn: bool = False,
                 away: bool = False):
        super().__init__(home or Path("/nonexistent-hbp-demo"))
        self.which = which
        self.pace = pace
        self.data = (owner_set if which == "owner" else spark_set)(time.time())
        if newborn:
            # Before its first day: no brain yet, no night, no backup; its infancy ahead of it.
            self.data["status"]["life"] = {"newborn": True, "growing": ""}
            self.data["status"]["backup"] = {}
            self.data["fit"]["sizes"]["brain"] = None
            self.data["night"] = {"night": {}}
        if away:
            # Away on a training trip: the life and the world stay where they are until it is home.
            self.data["status"]["trip"] = {"where": "away", "host": "me@h100.rented", "left": "2026-12-27 06:10",
                                           "history": []}
        if not newborn:
            self.data["status"]["life"] = {"newborn": False, "growing": "", "tick": dict(self.data.get("tick") or {}),
                                           "name": "Its name is Mira; you gave it on 2026-11-30.",
                                           "how": "Rested, a little curious; it misses Marit, who is away today."}
        #: The research registry, as ./hbp participants list says it.
        self.people = ["O01  owner       Ada         consent -   recorded words,voice,face,movement",
                       "R01  researcher  Kari Nilsen consent 2   recorded words,voice"]
        #: Machines paired here, and when each joins (its owner running the one line there, in the story).
        self.joining: Dict[str, float] = {}
        #: After a handover to another machine (``main``): which machine is the main one, and when each other
        #: machine finds it again (one that was off, later).
        self.main: Dict[str, object] = {}
        self.returning: Dict[str, float] = {}
        self.data["backups"] = {"nightly": {"to": self.data["status"].get("backup", {}).get("to") or "",
                                            "nights": list((self.data["status"].get("backup") or {}).get("nights") or []),
                                            "keys": False},
                                "folder": {"path": "/mnt/usb-backup/hbp", "reachable": True, "keys": True,
                                           "backups": [{"name": n, "t": time.time() - d * DAY, "bytes": b,
                                                        "volumes": ["life-home", "record", "record-home"], "settings": True}
                                                       for n, d, b in (("hbp-2026-12-06", 21, 351e9),
                                                                       ("hbp-2026-12-13", 14, 372e9),
                                                                       ("hbp-2026-12-20", 7, 398e9))]},
                                "restored": None}

    def status(self) -> Dict[str, object]:
        """The set's status, its loads moving a little, as a living machine's do; a machine paired here joins
        a few seconds later, as a gaming PC (an RTX 4070, 12 GB) with its agent connected."""
        status = copy.deepcopy(self.data["status"])
        wobble = (time.time() % 60) / 600
        status["this"]["load"]["cpu"] = round(status["this"]["load"]["cpu"] + wobble, 3)
        for report in status["reports"]:
            at = self.returning.get(report["name"])
            if at is not None:
                # After a handover: each machine finds the new main one by itself, one after another.
                report["connected"] = time.time() >= at
                report["followed"] = {"t": at, "id": self.main.get("id"), "to": self.main.get("name")} \
                    if time.time() >= at else {}
        status["main"] = dict(self.main)
        status["backup_folder"] = self.data["backups"]["folder"]["path"]
        status["restored"] = self.data["backups"]["restored"]
        for name, at in self.joining.items():
            if time.time() >= at and name not in {m["name"] for m in status["fit_machines"]}:
                status["fit_machines"].append(_machine(name, "gpu", 32, [_card("GeForce RTX 4070", 12, "8.9")],
                                                       reported=time.time(), roles=["encoders"],
                                                       cpu={"model": "AMD Ryzen 7", "cores": 8, "ghz": 4.2,
                                                            "flops_per_cycle": 32}))
                status["reports"].append({"name": name, "connected": True, "t": time.time(),
                                          "load": {"cpu": 0.04, "cards": []}, "applied": {},
                                          "latency": {"median_ms": 9.0, "p95_ms": 14.0, "measured": 12, "late": 0}})
        return status

    def fit(self, adds: Sequence[str] = (), removes: Sequence[str] = ()) -> Dict[str, object]:
        """The set's fit answer; a what-if answers the same, said as such."""
        result = copy.deepcopy(self.data["fit"])
        if adds or removes:
            result["verdict"] = [f"Demo: a what-if ({', '.join([*adds, *['without ' + r for r in removes]])}) is counted "
                                 f"by ./hbp fit on the real machine; here the set is shown as it is."] + result["verdict"]
        return {"state": "done", "result": result, "t": time.time()}

    def grow_plan(self) -> Dict[str, object]:
        """The set's growth plan."""
        return {"ok": True, "lines": list(self.data["grow"])}

    def nights(self) -> Dict[str, object]:
        """The set's last night."""
        return copy.deepcopy(self.data["night"])

    def research(self) -> Dict[str, object]:
        """The record as its writer would say it (paused, in the ``spark`` set, until a reason lifts it)."""
        return {"writer": {"head": {"seq": 2_418_330, "day": "2026-12-26"}, "chain when it started":
                           "intact: 41 days, the closed ones vouched for by the anchored digest",
                           "paused": self.data.get("paused"), "open_sessions": [], "welfare": True}, "error": ""}

    def participants(self) -> Dict[str, object]:
        """The registry, as ./hbp participants list would say it."""
        return {"ok": True, "lines": list(self.people)}

    def changes(self) -> Dict[str, object]:
        """The gate's list."""
        lines = ["c-20261226-0112  kept      a helper that names a voice it heard before",
                 "c-20261225-0140  undone    measured worse the next night",
                 "c-20261224-0131  waiting   a change to how it reads a long page (waits for you)"]
        return {"ok": True, "lines": lines, "ids": ["c-20261224-0131", "c-20261225-0140", "c-20261226-0112"]}

    def backups(self) -> Dict[str, object]:
        """Where the set's backups go and which there are."""
        return copy.deepcopy(self.data["backups"])

    def main_info(self) -> Dict[str, object]:
        """Which machine is the main one (after a handover in the story)."""
        return dict(self.main)

    def device_code(self, name: str) -> str:
        """No codes in a demonstration."""
        return ""

    def page_token(self) -> str:
        """The demonstration's page token (the life page it is shown with uses the same)."""
        return "demo-page-token-0123456789abcdef"

    def repository(self) -> str:
        """Where a new machine clones from."""
        return "https://github.com/OWNER/human-brain-project.git"

    def can(self) -> Dict[str, str]:
        """Everything can be shown."""
        return {}

    def record(self, step: str, proposal: A.Proposal, outcome: Optional[Dict[str, object]] = None) -> str:
        """Nothing is written: a demonstration."""
        return "a demonstration writes nothing"

    def away(self) -> bool:
        """At home."""
        return False

    def run(self, words: Sequence[str], line: Callable[[str], None]) -> int:
        """Say what would run; a move changes the plan so the page shows it."""
        line(f"[demo] nothing runs here: on the main machine this is ./hbp {' '.join(words)}")
        if words[:1] == ["place"] and len(words) >= 3 and words[1] != "--auto":
            machine, card = P.parse_target(words[2])
            mode = words[words.index("--mode") + 1] if "--mode" in words else ""
            plan = self.data["status"]["plan"]
            before = dict(P.entries(plan).get(words[1]) or {})
            target = next(m for m in self.data["fit"]["machines"] if m["name"] == machine)
            new = P.assign(plan, words[1], target, card, mode)
            plan.clear()
            plan.update(new, by="./hbp place")
            where = P.entries(plan)[words[1]]
            for text in (f"{P.WORDS[words[1]]}: {P.target_words(before or None)} -> {P.target_words(where)}",
                         "placement.json written", f"on {before.get('machine') or '-'}: stopping {', '.join(P.SERVICES[words[1]]) or '-'}",
                         f"on {machine}: starting {', '.join(P.SERVICES[words[1]]) or '-'} "
                         f"({'card ' + str(card) if card is not None else 'on its CPU'})",
                         "done: it runs there now"):
                time.sleep(self.pace)
                line(text)
        elif words[:1] == ["add"]:
            time.sleep(self.pace)
            roles = words[words.index("--roles") + 1].split(",") if "--roles" in words else []
            line(f"Enrolled {words[1]}. On it, as its owner, in its copy of this repository, run this one line:")
            line("")
            line("  ./hbp add --join brain1.DEMO-NOT-A-REAL-CODE-7f3a9c --agent hbpagent1.DEMO-NOT-A-REAL-KEY.0c1d "
                 "--yes" + (f" --roles {','.join(roles)}" if roles else ""))
            line("")
            line("It reads what it has, sets up what it can run, fetches the models those need, starts, and connects "
                 "its agent. (In this demonstration it joins by itself in a few seconds.)")
            self.joining[words[1]] = time.time() + 8.0
        elif words[:1] == ["main"]:
            self._handover(words, line)
        elif words[:1] == ["remove"]:
            self._remove(words[1], line)
        elif words[:1] == ["restore"]:
            name = words[words.index("--backup") + 1] if "--backup" in words else f"the night of {words[2]}"
            for text in (f"[demo] {name}: its volumes checked by digest", "[demo] the containers stopped (the door kept)",
                         "[demo] every volume filled from it, each file with its owner",
                         "Restored. Before the life starts: run every withdrawal made since that backup again "
                         "(docs/operations.md, section 9). Then ./hbp up."):
                time.sleep(self.pace)
                line(text)
            self.data["backups"]["restored"] = {"from": name, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "t": time.time()}
        elif words[:1] == ["up"]:
            self.data["backups"]["restored"] = None
            for text in ("[demo] provisioning", "[demo] docker compose up -d", "Starting takes a minute or two."):
                time.sleep(self.pace)
                line(text)
        elif words[:1] == ["code-writer"]:
            self._writer(words, line)
        elif words[:2] == ["setup", "world"]:
            world = self.data["status"]["settings"]["world"]
            for word in words:
                if word.startswith("--library="):
                    world["library"] = word.split("=", 1)[1]
            if "--people" in words or "--no-people" in words:
                world["people"] = world["people_chosen"] = "--people" in words
            line(f"Settings: the world's library {world['library'] or 'none'}, its person-runner "
                 f"{'on' if world['people'] else 'off'}. Next: ./hbp up (Start) applies it.")
        elif words[:2] == ["setup", "spark"] and "--anchors" in words:
            self.data["status"]["settings"]["anchors"]["target"] = words[words.index("--anchors") + 1]
            line(f"Settings: the anchors' machine is {words[words.index('--anchors') + 1]}. Let its key in there once "
                 f"(./hbp setup anchors --key '...'), then ./hbp up (Start).")
        elif words[:1] == ["resume"]:
            self.data["paused"] = None
            line("The welfare pause is lifted; your reason is in the record. Research may begin again.")
        elif words[:2] == ["participants", "add"]:
            self.people.append(f"R{len(self.people):02d}  {words[words.index('--role') + 1]:<10s}  {words[2]}  consent "
                               f"{words[words.index('--consent-version') + 1]}")
            line(f"Registered {words[2]} as R{len(self.people) - 1:02d}. Their files: Their files (./hbp participants "
                 f"handover).")
        elif words[:1] == ["enrol"]:
            for text in ("[demo] the life pauses (it saves as it stops)", "[demo] the voice's print made by the speaker "
                         "model", "[demo] the face's views made by its eyes' encoder", "Enrolled. Start it again: ./hbp up"):
                time.sleep(self.pace)
                line(text)
        elif words[:2] == ["life", "embodied"]:
            for text in ("Measuring in held-out rooms (mirror mark, contingency, agency, ownership)...",
                         "mirror mark: 0.71 (chance 0.25)", "contingency: 0.64", "agency: 0.58", "ownership: 0.62"):
                time.sleep(self.pace)
                line(text)
        elif words[:1] == ["backup"] and "--set-folder" in words:
            self.data["backups"]["folder"].update(path=words[words.index("--set-folder") + 1], backups=[])
            line(f"Full backups go to {self.data['backups']['folder']['path']} from now.")
        elif words[:1] == ["backup"] and "--to" in words:
            self.data["backups"]["nightly"]["to"] = words[words.index("--to") + 1]
            line(f"The nightly backup: at 05:20, to {self.data['backups']['nightly']['to']}. Let its key in there, once:")
            line("  echo 'restrict ssh-ed25519 AAAA...demo hbp-backup@xeon' >> ~/.ssh/authorized_keys")
        elif words[:1] == ["backup"] and "--folder" in words:
            for text in ("[demo] the life pauses (it saves as it stops)", "[demo] each volume into a tar, the settings with "
                         "their keys", "[demo] the life runs again"):
                time.sleep(self.pace)
                line(text)
            name = time.strftime("hbp-%Y-%m-%d")
            self.data["backups"]["folder"]["backups"].append({"name": name, "t": time.time(), "bytes": 405e9,
                                                              "volumes": ["life-home", "record", "record-home"],
                                                              "settings": True})
            line(f"Backed up to {self.data['backups']['folder']['path']}/{name}.")
        else:
            for _ in range(3):
                time.sleep(self.pace)
                line("[demo] ...")
            line("[demo] done")
        return 0

    def _writer(self, words: Sequence[str], line: Callable[[str], None]) -> None:
        """Who writes its code changes, as ``./hbp code-writer`` changes it (the set's settings)."""
        writer = self.data["status"]["settings"]["writer"]
        if "--model" in words:
            writer["model"] = words[words.index("--model") + 1]
        for flag, key in (("--requests", "requests"), ("--input-tokens", "input_tokens"),
                          ("--output-tokens", "output_tokens")):
            if flag in words:
                writer[key] = int(words[words.index(flag) + 1])
        if "--on" in words or "--off" in words:
            writer["enabled"] = "--on" in words
        if "--home" in words or "--no-home" in words:
            writer["home_chosen"] = "--home" in words
            writer["home"] = writer["home_chosen"] and writer["home_possible"]
        if writer["enabled"]:
            writer["writes"] = "claude"
            writer["words"] = (f"The code writer ({writer['model']}) writes its code changes at night, beside its gateway "
                               f"on {writer['where']} (your API key must be there: ./hbp code-writer --key-file PATH)"
                               + (", its home advisor where the code writer cannot." if writer["home"] else "."))
        elif writer["home"]:
            writer["writes"] = "advisor"
            writer["words"] = ("Its home advisor writes its code changes at night: small ones, through the same gate. The "
                               "code writer (a Claude model, for any change) is off.")
        else:
            writer["writes"] = ""
            writer["words"] = "Self-change is off: nothing writes its code changes (the code writer is off)."
        line(writer["words"])
        line("Applying it here (./hbp up): what it touches starts again.")

    def _handover(self, words: Sequence[str], line: Callable[[str], None]) -> None:
        """The main role to another machine, as a story: each step said, then the set as the new main machine's
        console sees it, every other machine coming back over the next seconds (the last one, off now, later)."""
        from .handover import plan_for

        machine, card = P.parse_target(words[1])
        status = self.data["status"]
        old = status["this"]["name"]
        target = next(m for m in self.data["fit"]["machines"] if m["name"] == machine)
        plan, notes = plan_for(status["plan"], target, card, words[words.index("--mode") + 1] if "--mode" in words else "",
                               old)
        steps = [("check", f"{machine} has room (1,840 GB free), no life of its own, and the life's image (hbp:gpu)"),
                 ("pause", "the record says the main role moves; the life stops here"),
                 ("pack", "6 volume(s), 412.0 GB, and the management (38 files of the settings, the keys among them), "
                          "every file's digest written down"),
                 ("send", f"412.1 GB over {machine}'s own link (TLS with its key), every piece checked by digest"),
                 ("land", "the life landed in volumes of its own there, the settings in a folder of yours there"),
                 ("verify", "every file there with its digest; the record's chain whole; the checkpoint and the memories "
                            "load; every settings file as it left"),
                 ("swap", f"the life's volumes are its own there; {machine}'s settings take the main role"),
                 ("start", f"the life runs on {machine}; its console: http://{machine}:8070/ (the same console token)"),
                 ("switch", "told the new address: " + ", ".join(r["name"] for r in status["reports"] if r["name"] != machine
                                                                 and r.get("connected")) + "; the rest find it by its "
                                                                                           "announcements")]
        for note in notes:
            line(f"[main] {note}")
        for step, text in steps:
            time.sleep(self.pace)
            line(f"[main] {step}: {text}")
        for listed in (self.data["fit"]["machines"], status["fit_machines"]):
            for m in listed:
                if m["name"] == machine:
                    m["source"] = "here"
                elif m["name"] == old:
                    m.update(source="enrolled", reported=time.time())
        status["this"] = {"name": machine, "roles": ["gpu", "spark"], "load": next(
            (r.get("load") for r in status["reports"] if r["name"] == machine), status["this"]["load"])}
        status["plan"] = dict(plan, by=f"./hbp main {machine}")
        others = [m["name"] for m in status["fit_machines"] if m["name"] != machine]
        status["reports"] = [r for r in status["reports"] if r["name"] != machine]
        status["reports"].append({"name": old, "connected": False, "t": time.time(), "load": {}, "applied": {"ok": True},
                                  "can": ["handover", "main", "setup"]})
        now = time.time()
        self.returning = {name: now + 4.0 + 5.0 * i for i, name in enumerate(sorted(others, key=lambda n: n != old))}
        if len(others) > 1:
            self.returning[sorted(others, key=lambda n: n != old)[-1]] = now + 25.0     # this one was off
        self.main = {"here": True, "name": machine, "self": machine, "from": old, "since": time.strftime("%Y-%m-%dT%H:%M:%S"),
                     "t": now, "id": f"{time.strftime('%Y%m%d-%H%M%S')}-main-{machine}-demo"}
        line(f"[main] done: {machine} is the main machine: the console is http://{machine}:8070/; {old} is one of the house, "
             f"its copy of the life kept there, stopped. (In this demonstration this page goes on as {machine}'s console.)")

    def _remove(self, name: str, line: Callable[[str], None]) -> None:
        """A machine out of the set: its parts placed again on the main machine where they can be, else nowhere."""
        status = self.data["status"]
        here = status["this"]["name"]
        target = next(m for m in self.data["fit"]["machines"] if m["name"] == here)
        plan = status["plan"]
        for part, entry in list(P.entries(plan).items()):
            if entry.get("machine") != name:
                continue
            try:
                plan = P.assign(plan, part, target, None)
                line(f"{P.WORDS[part]}: to {here} (its CPU)")
            except P.PlanError:
                plan.setdefault("roles", {})[part] = None
                line(f"{P.WORDS[part]}: placed nowhere for now")
        status["plan"] = plan
        for listed in (self.data["fit"]["machines"], status["fit_machines"]):
            listed[:] = [m for m in listed if m["name"] != name]
        status["reports"] = [r for r in status["reports"] if r["name"] != name]
        self.joining.pop(name, None)
        time.sleep(self.pace)
        line(f"Removed {name}: its device revoked, its agent's key gone (its link closes), off the machines' list.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Serve a demonstration console on the loopback address (the module docstring)."""
    parser = argparse.ArgumentParser(prog="python -m brain.console.demo", description=__doc__.splitlines()[0])
    parser.add_argument("--set", choices=("owner", "spark"), default="owner")
    parser.add_argument("--port", type=int, default=18070)
    parser.add_argument("--life-port", type=int, default=18080, help="where a demonstration life page answers")
    parser.add_argument("--token", default="demo-console-token-0123456789abcdef")
    parser.add_argument("--log", default="", help="the console's log folder (default: a temporary one)")
    parser.add_argument("--newborn", action="store_true", help="before its first day: no brain yet, its infancy ahead")
    parser.add_argument("--away", action="store_true", help="the life away on a training trip (its parts stay put)")
    args = parser.parse_args(argv)
    import tempfile

    folder = Path(args.log or tempfile.mkdtemp(prefix="hbp-console-demo-"))
    manager = Manager(DemoBackend(args.set, newborn=args.newborn, away=args.away), args.token, A.Log(folder),
                      life_port=args.life_port,
                      research_port=8090)
    server = serve(manager, port=args.port)
    print(json.dumps({"console": f"http://127.0.0.1:{args.port}/", "token": args.token, "set": args.set}), flush=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
