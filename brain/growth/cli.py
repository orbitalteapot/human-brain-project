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
    return top


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parser().parse_args(argv)
    return args.func(args)
