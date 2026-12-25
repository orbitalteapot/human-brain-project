"""The owner's commands for growing the core (``python -m brain.growth``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence


def _config(checkpoint: Path, preset: Optional[str]):
    from ..config import PRESETS, Config, apply_preset, read_config_sidecar

    cfg = read_config_sidecar(checkpoint) if checkpoint else None
    if cfg is not None:
        return cfg, "its checkpoint's config"
    if preset:
        if preset not in PRESETS:
            raise SystemExit(f"unknown preset {preset!r}")
        return apply_preset(Config(), preset), f"the {preset} preset (no checkpoint yet)"
    raise SystemExit(f"no config beside {checkpoint} (no brain there yet); give --preset")


def cmd_room(args) -> int:
    from .budget import measure_config

    cfg, source = _config(args.checkpoint, args.preset)
    budget = measure_config(cfg, args.device, batch=args.batch, life_copy=args.life,
                            cap_gb=args.memory_budget_gb)
    if args.json:
        print(json.dumps(budget.as_dict(), indent=1, default=str))
        return 0
    print(f"The core ({source}) on this machine:")
    for line in budget.lines():
        print(f"  {line}")
    return 0


def cmd_grow(args) -> int:
    """The owner asks for the largest brain this machine now allows (``owner.py``)."""
    from . import owner
    from .budget import measure_config

    cfg, source = _config(args.checkpoint, args.preset)
    budget = measure_config(cfg, args.device, batch=args.batch, life_copy=args.life,
                            cap_gb=args.memory_budget_gb)
    filling = True
    episodes = args.checkpoint.with_name(args.checkpoint.name + ".episodes")
    if episodes.exists():
        try:
            import torch

            stored = torch.load(episodes, map_location="cpu", weights_only=False)
            filling = int(stored.get("count", 0)) >= 0.5 * int(stored.get("capacity", 1))
        except Exception:  # noqa: BLE001 — unknown: plan as if it were filling
            filling = True
    target = owner.largest(cfg, budget, memory_filling=filling).at_least(owner.shape_of(cfg, budget))
    print(f"Growing the core ({source}):")
    for line in owner.describe_plan(cfg, budget, target, args.per_night):
        print(f"  {line}")
    if not filling:
        print("  (its memory is less than half full: it is not planned to grow; ask again later)")
    print(f"  Now: {owner.status(args.checkpoint)}")
    if args.plan:
        print("\nThat is the plan; nothing was changed. Without --plan the next nights grow it.")
        return 0
    plan = owner.ask(args.checkpoint, cfg, budget, per_night=args.per_night, memory_filling=filling)
    if plan.status == "reached":
        print("\nNothing to grow: it already is the largest this machine allows.")
        return 0
    print(f"\nAsked: {owner.plan_path(args.checkpoint)}. From tonight, each night takes "
          f"{plan.per_night} step{'s' if plan.per_night != 1 else ''} before it tunes; "
          f"`python -m brain.growth status` (./hbp grow --status) says how far it is.")
    return 0


def cmd_status(args) -> int:
    from . import owner

    print(owner.status(args.checkpoint))
    return 0


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="python -m brain.growth", description=__doc__)
    sub = top.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/life.pt"))
        p.add_argument("--preset", default=None, help="for a brain not made yet")
        p.add_argument("--device", default="auto")
        p.add_argument("--batch", type=int, default=None, help="rows a step trains (the night's 4)")
        p.add_argument("--life", action=argparse.BooleanOptionalAction, default=True,
                       help="the life's own copy of the weights stays resident while a night "
                            "trains one (live_in_world.py); --no-life for night.py alone")
        p.add_argument("--memory-budget-gb", type=float, default=None,
                       help="your limit on the training state (it can only lower the measured one)")
        p.add_argument("--json", action="store_true")
        return p

    room = common(sub.add_parser("room", help="the room the core has to grow on this machine, now"))
    room.set_defaults(func=cmd_room)
    grow = common(sub.add_parser("grow", help="ask for the largest brain this machine allows; the "
                                              "next nights grow it in steps (--plan: show only)"))
    grow.add_argument("--plan", action="store_true", help="show the plan; change nothing")
    grow.add_argument("--per-night", type=int, default=1, help="steps a night takes (1)")
    grow.set_defaults(func=cmd_grow)
    state = common(sub.add_parser("status", help="how far the growth you asked for has come"))
    state.set_defaults(func=cmd_status)
    return top


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parser().parse_args(argv)
    return args.func(args)
