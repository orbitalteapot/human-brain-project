"""``train.py --split`` and ``scripts/preflight.py --split``: the owner's switches.

    python train.py corpora/ --preset spark --split
    python train.py corpora/ --preset spark --split --place vision=pc32 --place hearing=local
    python train.py corpora/ --preset spark --split --fallback-local

``--split`` opens the region port (TLS-PSK, enrolled devices only), waits for the
region hosts the owner started, measures this machine, builds the body from what every
part measured, plans placement (``placement.py``), prints the plan with its reasons and
trains: the core here, each placed sense on its host. A sense the plan keeps here is
trained here exactly as without ``--split``.

Borrowed senses (``senses="pretrained"``) are served instead (``add_feature_arguments``,
``start_features``): the frozen encoders run on the feature hosts, the coordinator only
checks their fingerprints, and with no host serving an encoder training pauses. The
coordinator encodes only with ``--encode-on-coordinator``, or as a life's **standby**
(``--standby-senses``, ``standby_devices``): where the brain is held in RAM (a PC whose senses'
host may be a laptop that leaves) or on a trip (``brain/trip.py``: its hosts are at home), the
life encodes a sense itself whenever no host serves it, and only then, so it is never blind and
deaf: each encoder on a card of its own where one has room (``standby_device``), else its CPU.
It reads frames at the size every host does (the brain's ``image_size``: one function, one
fingerprint), so what the being perceives does not change with where its senses run.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch

from .server import DEFAULT_REGION_PORT

#: The life's standby senses when ``--standby-senses`` is ``auto``: ``on``, ``off``, or the devices
#: it tries in order (``cuda:1``; the CPU always last). A trip sets it (``brain/trip.py``).
STANDBY_ENV = "HBP_STANDBY_SENSES"
#: What the standby leaves free on a card beside the brain's layers, bytes: the offload's working
#: allowance (``brain/offload.py`` ``WORKING_BYTES``), which the brain's moments need.
STANDBY_MARGIN = 1.0e9


def add_split_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the ``--split`` options (training senses on region hosts) to ``parser``;
    returns it."""
    group = parser.add_argument_group("region-parallel training (docs/region-parallel.md)")
    group.add_argument("--split", action="store_true",
                       help="train senses on the owner's enrolled devices (region hosts)")
    group.add_argument("--place", action="append", metavar="sense=device|local",
                       help="override placement: vision=<device>, hearing=local, ...")
    group.add_argument("--fallback-local", action="store_true",
                       help="if a region host disappears, train its sense here at a "
                            "smaller batch instead of pausing until it returns")
    group.add_argument("--region-port", type=int, default=DEFAULT_REGION_PORT,
                       help=f"TLS-PSK port region hosts connect to (default {DEFAULT_REGION_PORT})")
    group.add_argument("--micro-batches", type=int, default=2, choices=(1, 2, 3, 4),
                       help="micro-batches a window is pipelined in (default 2)")
    group.add_argument("--wait-hosts", type=float, default=60.0,
                       help="seconds to wait for enrolled region hosts to connect")
    return parser


def corpus_roots(root: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """The media and speech roots ``train.py``'s loaders read, for window ids."""
    root = Path(root)
    media = root / "video" if (root / "video").is_dir() else (root if root.is_file() else None)
    speech = root / "speech" if (root / "speech").is_dir() else None
    return media, speech


def gather_body(server, device: torch.device, wait: float, log: Callable[[str], None]):
    """This machine (its throughput measured) and every region host that connected."""
    from ..remote import local_capabilities
    from .placement import body_with_throughput

    enrolled = [d for d in server.registry.devices() if not d.revoked]
    if enrolled and wait > 0:
        log(f"Region port {server.address[0]}:{server.address[1]} (TLS-PSK): waiting up to "
            f"{wait:.0f} s for region hosts — {len(enrolled)} device(s) enrolled.")
        live = server.wait_for(len(enrolled), wait)
        log(f"  {live} region host(s) connected.")
    body = body_with_throughput(local_capabilities(), device)
    body.update(server.status())
    return body


def start_split(args, cfg, device: torch.device, corpora: Path, *, batch: int,
                log: Callable[[str], None] = print):
    """(regions or None, plan, server) for a ``--split`` run."""
    from ..distributed.devices import Registry
    from .placement import parse_overrides, plan_placement
    from .regionset import RegionSet
    from .server import RegionServer

    server = RegionServer(Registry(), port=args.region_port, log=log).start()
    body = gather_body(server, device, args.wait_hosts, log)
    plan = plan_placement(body, cfg, parse_overrides(args.place), batch=batch)
    for line in plan.describe():
        log(line)
    remote = plan.remote()
    if not remote:
        log("Every sense trains here: nothing is split.")
        return None, plan, server
    media, speech = corpus_roots(corpora)
    regions = RegionSet(
        cfg, device, remote, server=server, micro_batches=args.micro_batches,
        media_root=media, speech_root=speech,
        on_lost="local" if args.fallback_local else "pause",
        connect_timeout=max(args.wait_hosts, 1.0), recompute=plan.recompute(), log=log)
    return regions, plan, server


def preflight_plan(cfg, *, batch: int, overrides=None, wait: float = 0.0,
                   port: int = DEFAULT_REGION_PORT, status_path: Optional[Path] = None,
                   device: Optional[str] = None) -> list:
    """The plan a ``--split`` run would make, as lines: from region hosts connecting
    within ``wait`` seconds, else from the last status the task coordinator wrote."""
    import json

    from ..distributed.devices import Registry
    from .placement import body_with_throughput, parse_overrides, plan_placement
    from ..remote import local_capabilities

    registry = Registry()
    lines = []
    body = None
    if wait > 0:
        from .server import RegionServer

        with RegionServer(registry, port=port, log=lambda _: None) as server:
            body = gather_body(server, torch.device(device or "cpu"), wait, lines.append)
    if body is None:
        body = body_with_throughput(local_capabilities(), device)
        path = status_path or registry.path.with_name("status.json")
        if Path(path).exists():
            try:
                body.update(json.loads(Path(path).read_text()))
                lines.append(f"Parts from {path} (as the device workers last measured "
                             f"them; region hosts measure throughput when they start).")
            except (OSError, ValueError) as error:
                lines.append(f"Could not read {path}: {error}")
        else:
            lines.append("No device has reported yet: the plan is this machine alone.")
    plan = plan_placement(body, cfg, parse_overrides(overrides), batch=batch)
    return lines + plan.describe()


# ------------------------------------------------------------- borrowed senses
def add_feature_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the borrowed senses' options (frozen encoders on feature hosts) to ``parser``;
    returns it."""
    group = parser.add_argument_group(
        "borrowed senses: frozen encoders on feature hosts (docs/region-parallel.md)")
    group.add_argument("--feature-hosts", nargs="*", default=None, metavar="DEVICE",
                       help="serve DINOv2/Whisper from these enrolled devices (no names: "
                            "every enrolled device). With senses=pretrained the hosts are "
                            "used whether or not this is given; it narrows them")
    group.add_argument("--encode-on-coordinator", action="store_true",
                       help="let THIS machine run the frozen encoders (a single-machine "
                            "setup). Off by default: without it, no host serving an "
                            "encoder pauses training")
    group.add_argument("--feature-depth", type=int, default=4,
                       help="media batches whose features are asked for ahead (default 4)")
    group.add_argument("--feature-port", type=int, default=DEFAULT_REGION_PORT,
                       help=f"TLS-PSK port feature hosts connect to (default {DEFAULT_REGION_PORT})")
    group.add_argument("--feature-wait", type=float, default=30.0,
                       help="seconds to wait for feature hosts before the first step")
    group.add_argument("--standby-senses", default="auto", metavar="auto|on|off|DEVICE[,DEVICE]",
                       help="a life encodes a sense itself whenever no host serves it: auto (on where the "
                            "brain is held in RAM, --compute cpu or offload, or as $HBP_STANDBY_SENSES says), "
                            "on, off, or the devices to try (cuda:1; the CPU last)")
    return parser


def standby_devices(args) -> List[str]:
    """Where a life's standby may encode a sense no host serves, in the order tried (the CPU last);
    [] for no standby. ``--standby-senses``: ``off``; ``on``; the devices; or ``auto``: what
    ``$HBP_STANDBY_SENSES`` says (a trip's), else on where the brain is held in RAM (``--compute
    cpu``, or ``offload`` with its day card first: the brain's layers there take what they need when
    the life starts, and the standby only what is left) and off elsewhere (a Spark holds only what
    is trained; a card that trains the brain has its senses' host beside it)."""
    from .. import compute

    choice = str(getattr(args, "standby_senses", "auto") or "auto").strip().lower()
    if choice == "auto":
        choice = (os.environ.get(STANDBY_ENV) or "auto").strip().lower()
    if choice == "off":
        return []
    try:
        held = compute.parse(str(getattr(args, "compute", "auto") or "auto"))
    except ValueError:
        held = {"path": "auto", "device": "", "devices": []}
    day = [held["device"]] if held["path"] == "offload" and held["device"] else []
    if choice == "auto":
        if held["path"] not in ("cpu", "offload"):
            return []
        devices = day
    elif choice == "on":
        devices = day or (["cuda"] if held["path"] != "cpu" and torch.cuda.is_available() else [])
    else:
        devices = [d.strip() for d in choice.split(",") if d.strip()]
    return list(dict.fromkeys([d for d in devices if d != "cpu"] + ["cpu"]))


def standby_device(devices: List[str], spec: dict) -> str:
    """The first of ``devices`` with room now for ``spec``'s encoder: a card whose free memory holds
    its weights in the precision that card runs them (``brain.machines.host_dtype``), half as much
    again for its working memory and a CUDA allowance, and ``STANDBY_MARGIN`` beside (the brain's
    moments keep theirs); else the CPU. Asked when the encoder is first needed, after the brain's
    layers took their share."""
    from ..machines import host_dtype
    from .encoders import spec_parameters

    parameters = float(spec_parameters(spec) or 0.0)
    for device in devices:
        if device == "cpu":
            return "cpu"
        try:
            where = torch.device(device)
            if where.type != "cuda" or not torch.cuda.is_available():
                continue
            size = torch.empty((), dtype=host_dtype(where)).element_size()
            need = parameters * size * 1.5 + 0.3e9 + STANDBY_MARGIN
            if float(torch.cuda.mem_get_info(where)[0]) >= need:
                return device
        except Exception:  # noqa: BLE001 - a card that will not say: the next, then the CPU
            continue
    return "cpu"


def start_features(args, cfg, device: torch.device, media_root: Optional[Path], *,
                   log: Callable[[str], None] = print, server=None, raw_only: bool = False,
                   specs: Optional[dict] = None):
    """``(source, server)`` for a run with borrowed senses.

    The hosts are always the source when any device is enrolled or ``--feature-hosts``
    is given; with ``--encode-on-coordinator`` this machine fills in for an encoder no
    host serves (or is the source outright when there are no hosts). A life (``raw_only``)
    with a standby (``standby_devices``) fills in too, at once (a live moment cannot wait for
    a host), each encoder where ``standby_device`` finds room. Without either nothing frozen
    is ever built here: with no host, the first step pauses and says so.

    A conversation (``raw_only``) also asks the hosts for the speaker model its people
    memory knows voices by (``frozen.voice_specs``); ``specs`` replaces all of them
    (``scripts/enrol_owner.py`` asks for the speaker model alone). A training run asks the
    hosts for it too, for the raw sound of a life lived in a world: who is speaking reaches
    borrowed hearing (round eight); not where this machine may encode (it never builds it for one).
    """
    from ..regions.frozen import specs_for, voice_specs
    from ..regions.sources import HostFeatures, LocalFeatures, describe_choice
    from .features import FeaturePool

    asked = specs is None                                                     # round eight
    if specs is None:                                                         # speaker
        specs = {**specs_for(cfg), **(voice_specs(cfg) if raw_only else {})}
    here = bool(getattr(args, "encode_on_coordinator", False))
    hosted = {**specs, **voice_specs(cfg)} if asked and not here else specs  # round eight
    names = getattr(args, "feature_hosts", None)
    if server is None:
        from ..distributed.devices import Registry
        from .server import RegionServer

        registry = Registry()
        enrolled = [d for d in registry.devices() if not d.revoked]
        if here and not enrolled and names is None:
            log(f"Senses: {describe_choice(True, False)}.")
            return LocalFeatures(specs, device), None
        try:
            server = RegionServer(registry, port=getattr(args, "feature_port",
                                                         DEFAULT_REGION_PORT), log=log).start()
        except OSError as error:
            if not raw_only:
                raise
            # A conversation beside a training run that already holds the port: its
            # senses are unavailable (and it is told so), never encoded here.
            log(f"Feature port unavailable ({error}); sight and hearing are unavailable "
                f"to this conversation.")
            return None, None
        wait = float(getattr(args, "feature_wait", 0.0) or 0.0)
        if enrolled and wait > 0:
            log(f"Feature port {server.address[0]}:{server.address[1]} (TLS-PSK): waiting "
                f"up to {wait:.0f} s for feature hosts — {len(enrolled)} device(s) enrolled.")
            server.wait_for(len(enrolled) if not names else len(names), wait)
    if media_root is None and not raw_only:
        raise SystemExit("Borrowed senses need the media corpus root (corpora/video) so the "
                         "hosts can read the same windows from their copies.")
    standby = standby_devices(args) if raw_only and not here else []
    local = str(device) if here else ((lambda name, spec: standby_device(standby, spec)) if standby else None)
    pool = FeaturePool(server, hosted, media_root or Path("."), cfg, devices=names or None,
                       local_device=local, fallback_after=5.0 if here else (0.0 if standby else float("inf")),
                       log=log, raw_only=raw_only).start()
    if standby:
        log(f"Senses: feature hosts, and this life itself whenever none serves a sense (its standby: "
            f"{', '.join(standby)}, the first with room).")
    else:
        log(f"Senses: {describe_choice(here, True)}.")
    return HostFeatures(pool, log=log), server

