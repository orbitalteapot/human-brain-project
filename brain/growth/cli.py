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


def _shard_memory(text: str):
    """``NAME=GB[:gpu|unified|cpu]``: a core shard the owner describes (for a plan)."""
    name, _, rest = text.partition("=")
    size, _, kind = rest.partition(":")
    kind = (kind or "gpu").strip().lower()
    if not name or kind not in ("gpu", "unified", "cpu"):
        raise SystemExit(f"--shard-memory {text!r}: NAME=GB[:gpu|unified|cpu]")
    return name.strip(), {"total": float(size) * 1e9, "gpu": kind != "cpu", "unified": kind == "unified"}


def across(args, cfg, budget, shape):
    """The machines' budget when core shards are named (``--core-shard``) or described
    (``--shard-memory``): each named shard that answers the core door now counts with the
    memory it reports, one that does not is shown, not counted. None without shards."""
    from ..regionparallel import lifecore
    from .budget import StageRoom, core_budget, device_memory
    from .ops import default_hidden

    named = list(getattr(args, "core_shard", None) or [])
    given = [_shard_memory(t) for t in (getattr(args, "shard_memory", None) or [])]
    if not named and not given:
        return None
    rooms = [StageRoom.of(name, memory, budget.optimizer, cfg.param_dtype) for name, memory in given]
    if named and getattr(args, "core_address", "") and getattr(args, "core_link", None):
        settings = lifecore.CoreSettings(shards=named, link=args.core_address, networks=args.core_link)
        rows = {r["name"]: r for r in lifecore.check_spark(settings, seconds=args.probe_seconds, megabytes=1)}
        night = (lifecore.status_rows().get("night") or {})
        known = {s["name"]: s for s in night.get("shards") or []}
        for name in named:
            row = rows.get(name, {})
            if row.get("authenticated"):
                memory = {"total": float(row.get("memory") or 0), "free": row.get("free"),
                          "gpu": row.get("gpu"), "unified": row.get("unified")}
                rooms.append(StageRoom.of(name, memory, budget.optimizer, cfg.param_dtype))
            elif row.get("busy") and name in known:
                memory = {"total": float(known[name]["memory_gb"]) * 1e9, "gpu": known[name].get("gpu"),
                          "unified": known[name].get("unified")}
                rooms.append(StageRoom.of(name, memory, budget.optimizer, cfg.param_dtype))
            else:
                rooms.append(StageRoom.of(name, {"total": 0.0}, budget.optimizer, cfg.param_dtype,
                                          online=False, why=str(row.get("detail") or "it did not answer now")))
    else:
        rooms += [StageRoom.of(name, {"total": 0.0}, budget.optimizer, cfg.param_dtype, online=False,
                               why="no core link given (--core-link, --core-address)") for name in named]
    layers = int(shape.get("layers") or cfg.transformer_layers)
    hidden = int(shape.get("hidden") or getattr(cfg, "workspace_ffn_hidden", 0) or default_hidden(cfg.model_dim))
    return core_budget(budget, rooms, layers, hidden, int(shape.get("dim") or cfg.model_dim), cfg=cfg,
                       memory=device_memory(budget_device(args)), cap_gb=args.memory_budget_gb)


def budget_device(args):
    """The device the budget is measured for: ``--device``, or a GPU when there is one."""
    import torch

    return ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device


def measured(args, cfg):
    """The budget for ``room`` and ``grow``: this machine's, or the machines' with shards."""
    from .budget import measure_config

    shape: dict = {}
    budget = measure_config(cfg, args.device, batch=args.batch, life_copy=args.life,
                            cap_gb=None if (getattr(args, "core_shard", None) or getattr(args, "shard_memory", None))
                            else args.memory_budget_gb, shape=shape)
    return across(args, cfg, budget, shape) or budget


def cmd_room(args) -> int:
    """``room``: the room the core has to grow, measured now, line by line
    (or ``--json``)."""
    cfg, source = _config(args.checkpoint, args.preset)
    budget = measured(args, cfg)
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

    cfg, source = _config(args.checkpoint, args.preset)
    budget = measured(args, cfg)
    filling = owner.memory_filling(args.checkpoint)        # the store's counts, not the store
    toward = owner.preset_shape(args.to, cfg) if getattr(args, "to", "") else None
    if getattr(args, "width", 0):
        from .width import wider_config

        wider_config(cfg, args.width)                       # refused now, with why, not at night
        toward = (toward or owner.Shape(0, 0, 0)).at_least(owner.Shape(0, 0, 0, width=int(args.width)))
    target = owner.largest(cfg, budget, memory_filling=filling).at_least(owner.shape_of(cfg, budget))
    if toward is not None:
        target = target.at_least(toward)
    sight = owner.sight_offer(cfg, budget)
    if args.sight and sight["able"]:
        target.grid = int(sight["to"])
    print(f"Growing the core ({source}):")
    for line in owner.describe_plan(cfg, budget, target, args.per_night, sight=sight):
        print(f"  {line}")
    if args.sight and not sight["able"]:
        print(f"  Sharper sight was asked for and is not offered now: {sight['why'] or 'no borrowed sight'}.")
        if not args.plan:
            return 1
    if not filling:
        print("  (its memory is less than half full: it is not planned to grow; ask again later)")
    print(f"  Now: {owner.status(args.checkpoint)}")
    # Where its nights grew it themselves (its regions' own layers: regions.py), and, when the last
    # night found nothing it needs fits, that it is full and what would let it grow (need.py): what
    # the console's growth view shows.
    from . import need, regions

    for line in regions.describe(cfg):
        print(f"  Grown at night where it was needed: {line}")
    for line in need.full_lines(need.read_full(args.checkpoint)):
        print(f"  {line[0].upper()}{line[1:]}")
    if args.plan:
        print("\nThat is the plan; nothing was changed. Without --plan the next nights grow it.")
        return 0
    plan = owner.ask(args.checkpoint, cfg, budget, per_night=args.per_night, memory_filling=filling,
                     sight=bool(args.sight), toward=toward)
    if plan.status == "reached":
        from .need import next_step

        print("\nNothing to grow: it already is the largest these machines allow (no size caps it: their room "
              f"does). Next: {next_step(budget, float(getattr(budget, 'layer_cost', 0.0) or 0.0))}; it resumes "
              "by itself when they are added.")
        return 0
    print(f"\nAsked: {owner.plan_path(args.checkpoint)}. From tonight, each night takes "
          f"{plan.per_night} step{'s' if plan.per_night != 1 else ''} before it tunes; "
          f"`python -m brain.growth status` (./hbp grow --status) says how far it is.")
    return 0


def cmd_status(args) -> int:
    """``status``: how far the growth the owner asked for has come."""
    from . import owner

    print(owner.status(args.checkpoint))
    return 0


def cmd_speed(args) -> int:
    """``speed``: one brain (a preset, or a living one's config, never its weights) timed here on one
    path (``brain.growth.speed.measure``), printed as one line of JSON last; what failed is said and
    exits 1 (``./hbp fit --measure`` then leaves that path out)."""
    import sys

    from . import fit, speed

    path, _, device = args.path.partition(":")
    if args.checkpoint:
        cfg, _ = _config(args.checkpoint, None)
    else:
        cfg = fit.new_life(args.preset or "spark-donor", args.modalities)
    try:
        measured = speed.measure(cfg, path, device, log=lambda line: print(line, file=sys.stderr, flush=True),
                                 tune=args.tune)
    except Exception as error:           # noqa: BLE001 - said, and that path is left out
        print(json.dumps({"path": args.path, "error": f"{type(error).__name__}: {error}"}))
        return 1
    print(json.dumps(measured.as_dict()))
    return 0


def cmd_fit(args) -> int:
    """``fit``: the brain sizes the machines ``./hbp fit`` sends (its request: the core's
    machine, the core shards, what shares the core's memory) hold, and the living brain's
    nights there when ``--checkpoint`` has one (``fit.sizes``), as one line of JSON."""
    import sys

    from . import fit

    given = args.request.strip()
    text = sys.stdin.read() if given == "-" else given if given.startswith("{") else \
        Path(given).read_text(encoding="utf-8")
    checkpoint = args.checkpoint if args.checkpoint is not None and args.checkpoint.exists() else None
    print(json.dumps(fit.sizes(json.loads(text), checkpoint=checkpoint), default=str))
    return 0


def cmd_senses(args) -> int:
    """``senses``: its eyes or its speaker model upgraded (``senses.py``): ``--plan`` says what changes
    and what is kept; otherwise, with the life stopped, the switch is taken under the continuity
    battery (a bridge fitted on its archived frames, its face views made again; its voice prints
    made again from the clips kept by consent) and kept only if it stayed itself."""
    import dataclasses

    from . import senses

    cfg, source = _config(args.checkpoint, args.preset)
    planned = senses.plan(cfg, args.to)
    print(f"Its senses ({source}) -> {args.to}:")
    for line in planned["lines"]:
        print(f"  {line}")
    from ..eval.continuity_of_self import NightLog

    waiting = NightLog.beside(args.checkpoint).waiting()
    if waiting:
        print(f"  The switch waits: {waiting}.")
    if args.plan or not {"vision_encoder", "speaker_encoder"} & set(planned["changes"]):
        return 0
    if waiting:
        return 1
    import torch

    from ..brain import Brain
    from ..curriculum import Curriculum
    from ..embodiment.day_frames import archive_root
    from ..eval.continuity_of_self import Being, guarded
    from ..memory.episodic import EpisodicStore
    from ..memory.people import PeopleMemory
    from ..regions import frozen
    from ..training import LifespanTrainer

    device = torch.device(budget_device(args))
    trainer = LifespanTrainer(Brain(cfg), cfg, device, total_steps=1, curriculum=Curriculum(cfg))
    trainer.load(args.checkpoint)
    folder = Path(args.state).parent / "memory" / "people"
    people = PeopleMemory.load(folder)
    episodes = Path(args.state).with_suffix(".episodes")
    store = EpisodicStore.load(episodes) if episodes.exists() else None
    switches = []
    to = planned["changes"].get("vision_encoder")
    if to:
        old = frozen.VisionEncoder.build(frozen.specs_for(cfg)[frozen.VISION], device)
        new = frozen.VisionEncoder.build(frozen.specs_for(dataclasses.replace(cfg, vision_encoder=to))[frozen.VISION],
                                         device)
        root = Path(args.archive) if args.archive else archive_root()
        switches.append((f"its eyes to {to}", lambda: senses.switch_sight(trainer, to, root, people, old, new,
                                                                         folder=folder)))
    voice = planned["changes"].get("speaker_encoder")
    spec = frozen.speaker_spec(voice) if voice else None
    if spec is not None:
        speaker = frozen.SpeakerEncoder.build(spec, device)
        switches.append((f"its voice prints to {voice}",
                         lambda: senses.switch_voices(trainer.cfg, voice, people, folder, speaker)))
    for what, switch in switches:
        watched = guarded(switch, lambda: Being.of_trainer(trainer, episodic=store, people=people,
                                                           checkpoint=args.checkpoint),
                          NightLog.beside(args.checkpoint), kind="senses", what=what)
        print(f"  {watched.result.detail}")
        if watched.undone:
            print(f"  Undone: {watched.verdict.words()}")
            return 1
        trainer.save(args.checkpoint)
        people.save(folder)
        print(f"  Kept and saved: {watched.verdict.words()}.")
    print("  Serve the new encoders on the feature hosts before the life starts.")
    return 0


def parser() -> argparse.ArgumentParser:
    """The argument parser: ``room``, ``grow`` and ``status``, sharing the options that say
    which brain and which machines are measured; and ``fit``, for ``./hbp fit``."""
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
        # The machines the owner added for the core (brain/regionparallel/lifecore.py).
        p.add_argument("--core-shard", action="append", default=[], metavar="NAME",
                       help="a core shard to count (it is asked over the core link now; one that "
                            "does not answer is shown, not counted)")
        p.add_argument("--core-link", action="append", default=[], metavar="CIDR")
        p.add_argument("--core-address", default="", help="this Spark's address on the core link")
        p.add_argument("--probe-seconds", type=float, default=15.0,
                       help="how long the core door waits for the shards to answer")
        p.add_argument("--shard-memory", action="append", default=[], metavar="NAME=GB[:gpu|unified|cpu]",
                       help="plan as if this core shard were here (what adding it would give)")
        return p

    room = common(sub.add_parser("room", help="the room the core has to grow on this machine, now"))
    room.set_defaults(func=cmd_room)
    grow = common(sub.add_parser("grow", help="ask for the largest brain this machine allows; the "
                                              "next nights grow it in steps (--plan: show only)"))
    grow.add_argument("--plan", action="store_true", help="show the plan; change nothing")
    grow.add_argument("--per-night", type=int, default=1, help="steps a night takes (1)")
    grow.add_argument("--width", type=int, default=0,
                      help="its residual width (model_dim) grown to N, every region, function-preserving "
                           "(brain/growth/width.py): a whole number of its attention heads")
    grow.add_argument("--to", default="", metavar="PRESET",
                      help="toward a bigger preset's shape: its width, workspace and self cortex depth and "
                           "memory, over nights, each step within the budget measured that night")
    grow.add_argument("--sight", action="store_true",
                      help="sharper sight too: borrowed vision's scene grid 8x8 -> 16x16, when the "
                           "budget measured now allows it (--plan shows whether it does)")
    grow.set_defaults(func=cmd_grow)
    eyes = common(sub.add_parser("senses", help="upgrade its senses' encoders keeping what it sees and whom it "
                                                "knows (--plan: show only; the life stopped to apply)"))
    eyes.add_argument("--to", required=True, help="a preset whose encoders it takes, or a vision encoder's name")
    eyes.add_argument("--plan", action="store_true", help="show what changes and what is kept; change nothing")
    eyes.add_argument("--state", type=Path, default=Path("checkpoints/life.state"),
                      help="its mind state (the people it knows and its episodes beside it)")
    eyes.add_argument("--archive", default="", help="its day frames (default: the life's archive)")
    eyes.set_defaults(func=cmd_senses)
    state = common(sub.add_parser("status", help="how far the growth you asked for has come"))
    state.set_defaults(func=cmd_status)
    speed = sub.add_parser("speed", help="for ./hbp fit --measure: time a brain here on one path (JSON out)")
    speed.add_argument("--preset", default="", help="the brain: a preset (a new brain)")
    speed.add_argument("--checkpoint", type=Path, default=None, help="the brain: a living one's config sidecar")
    speed.add_argument("--path", default="cpu", help="cpu, or offload:cuda:N")
    speed.add_argument("--modalities", default="", help="its senses (the life's)")
    speed.add_argument("--tune", action="store_true",
                       help="also the night's rows and the infancy's beings that learn the most a second here")
    speed.set_defaults(func=cmd_speed)
    fits = sub.add_parser("fit", help="for ./hbp fit: the brain sizes a set of machines holds (JSON in, JSON "
                                      "out), and the living brain's nights there")
    fits.add_argument("--request", default="-", help="the machines and where each part runs, as ./hbp fit "
                                                    "sends them: the JSON itself, a file, or - for stdin")
    fits.add_argument("--checkpoint", type=Path, default=None, help="the living brain, if there is one")
    fits.set_defaults(func=cmd_fit)
    return top


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line; returns the exit status."""
    args = parser().parse_args(argv)
    return args.func(args)
