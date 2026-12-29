"""``python -m brain.distributed pair | worker | coordinator | status | revoke | code | beacon-key``.

    # on the coordinator (the machine that trains):
    python -m brain.distributed pair --name pc-32gb          # prints a join code
    python -m brain.distributed coordinator                  # accepts paired workers
    python -m brain.distributed status                       # every device, what it does
    python -m brain.distributed revoke pc-32gb               # cuts it off
    python -m brain.distributed code pc-32gb --address spark:47475   # an enrolled device's code again (JSON)
    python -m brain.distributed beacon-key                   # the beacon key, for the owner's announcer (JSON)

    # on the device, as its owner:
    python -m brain.distributed worker --join CODE --cpu 0.5 --hours 22:00-07:00
    python -m brain.distributed worker --join CODE --gpu --models Qwen/Qwen3.5-9B
    python -m brain.distributed worker --join - < code.txt   # keeps it out of `ps`

    # a phone or CPU-only PC hosting a small model as an aux brain (llama.cpp / Ollama
    # already running there, on this device's loopback address only):
    python -m brain.distributed worker --join CODE --aux qwen=llamacpp:http://127.0.0.1:8080
    python -m brain.distributed worker --join CODE --aux small=ollama:qwen2.5:1.5b

On a phone (Termux) without torch, copy the ``brain/distributed`` folder and run it as
a top-level package: ``python -m distributed worker --join CODE``. Android workers are
charging-only unless ``--no-charging-only`` is given.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

from . import DEFAULT_BEACON_PORT, DEFAULT_PORT
from .capabilities import is_android
from .devices import JoinCode, Registry
from .limits import Limits, parse_size


def _registry(args) -> Registry:
    return Registry(args.devices) if args.devices else Registry()


def cmd_pair(args) -> int:
    """``pair``: enroll a device and print its join code with what to run on it (the
    ``./hbp`` lines when run in the life's container). The code is printed once and never
    stored outside the registry."""
    registry = _registry(args)
    if args.address:
        registry.set_address(args.address)
    device = registry.add(args.name)
    code = registry.join_code(device, args.address)
    print(f"Enrolled {device.name} ({device.id}) in {registry.path}")
    if os.environ.get("HBP_CONTAINER"):
        # ./hbp pair, in the life's container: the machine joins with ./hbp too.
        print("On that machine, as its owner, in its clone of this repository:\n")
        print(f"  ./hbp setup gpu --join {code}    # the GPU PC's hosts (or ./hbp add --join: it asks)\n")
        print("A phone or a small PC without Docker (an aux brain): python -m brain.distributed worker "
              f"--join {code} --aux NAME=llamacpp:http://127.0.0.1:8080\n")
        print("The code is a password for this device until `./hbp as-life python -m brain.distributed "
              f"revoke {device.name}`. It is shown once; pair again for a new one.")
        return 0
    print("On that device, as its owner, run:\n")
    print(f"  python -m brain.distributed worker --join {code}\n")
    print("The code is a password for this device until `revoke "
          f"{device.name}`. It is shown once; pair again for a new one.")
    return 0


def cmd_revoke(args) -> int:
    """``revoke``: cut a device off by name or id; exit status 1 when there is none."""
    registry = _registry(args)
    try:
        device = registry.revoke(args.name)
    except KeyError as error:
        print(error.args[0], file=sys.stderr)
        return 1
    print(f"Revoked {device.name} ({device.id}). A running coordinator refuses it from "
          f"now on and drops its connection within a second.")
    return 0


def cmd_code(args) -> int:
    """``code``: an enrolled, unrevoked device's join code again, addressed to ``--address`` (the same device,
    secret and beacon key), as one JSON line (``{"join": CODE}``): what ``./hbp agent code`` reads for the
    console's manager, which sends it over that machine's own link to a GPU host placed there. Exit status 1,
    and the reason, for a device that is not enrolled or is revoked."""
    registry = _registry(args)
    try:
        code = registry.join_code(args.name, args.address)
    except (KeyError, ValueError) as error:
        print(json.dumps({"join": "", "why": str(error.args[0] if error.args else error)}))
        return 1
    print(json.dumps({"join": code}))
    return 0


def cmd_beacon_key(args) -> int:
    """``beacon-key``: the registry's beacon key (made the first time), as one JSON line (``{"beacon_key": HEX}``):
    what ``./hbp up`` keeps for the console's manager, which sends the coordinator's beacon on the home network."""
    print(json.dumps({"beacon_key": _registry(args).beacon_key.hex()}))
    return 0


def cmd_status(args) -> int:
    """``status``: every enrolled device, from the registry joined with what a running
    coordinator wrote to ``status.json`` in the last 30 s, and the life's feature pool's
    ``features.json`` for devices that serve as feature hosts (they connect to the life, not
    to the coordinator). ``--json`` prints the rows instead of the table."""
    from .coordinator import format_status

    registry = _registry(args)
    status_path = registry.path.with_name("status.json")
    live = {}
    stamp = None
    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
        stamp = data.get("time")
        if stamp and time.time() - stamp < 30:
            live = {row["id"]: row for row in data.get("devices", [])}
    except (OSError, ValueError):
        data = {}
    # A feature host connects to the life's feature port, not to the coordinator: the life's
    # feature pool says which serve it (brain/regionparallel/features.py, write_status).
    serving = {}
    try:
        features = json.loads(status_path.with_name("features.json").read_text(encoding="utf-8"))
        if time.time() - float(features.get("time") or 0) < 30:
            serving = {name: host for name, host in (features.get("hosts") or {}).items() if host.get("ready")}
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    rows = []
    for device in registry.devices():
        row = live.get(device.id) or {"name": device.name, "id": device.id,
                                      "connected": False}
        row["revoked"] = device.revoked
        if device.name in serving and not device.revoked:
            row["connected"] = True
            row["feature_host"] = list(serving[device.name].get("serves") or [])
            row["sense_latency"] = dict(serving[device.name].get("latency") or {})
        rows.append(row)
    if args.json:
        print(json.dumps(rows, indent=1, default=str))
        return 0
    if not rows:
        print(f"No devices enrolled in {registry.path}. Add one with "
              f"`python -m brain.distributed pair --name NAME`.")
        return 0
    print(format_status(rows))
    if stamp is None or not live:
        print("\n(no running coordinator has reported in the last 30 s)")
    else:
        print(f"\ncoordinator {data.get('address')} · {data.get('queued', 0)} queued · "
              f"{data.get('running', 0)} running · "
              f"{data.get('refused_handshakes', 0)} handshakes refused")
    return 0


def cmd_coordinator(args) -> int:
    """``coordinator``: run a coordinator in the foreground, printing the status table every
    ``--report`` seconds until Ctrl-C or SIGTERM."""
    from .coordinator import Coordinator, format_status
    from .discovery import targets_from

    registry = _registry(args)
    coordinator = Coordinator(
        registry, host=args.host, port=args.port, beacon=not args.no_beacon,
        beacon_port=args.beacon_port, beacon_interval=args.beacon_interval,
        beacon_targets=targets_from(args.beacon_to, args.beacon_port),
        advertise_host=args.advertise or "", model_reserve=args.model_reserve,
    ).start()
    host, port = coordinator.address
    print(f"Coordinator listening on {host}:{port} (TLS-PSK); "
          + ("no beacon" if args.no_beacon else
             f"beacon on UDP {args.beacon_port} every {args.beacon_interval:g} s"))
    print(f"{len(registry.devices())} device(s) enrolled in {registry.path}. Ctrl-C to stop.")
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        while not stop.wait(args.report):
            print("\n" + format_status(coordinator.status()), flush=True)
    except KeyboardInterrupt:
        pass
    coordinator.stop()
    return 0


def _read_code(value: str) -> str:
    from .devices import read_join

    return read_join(value)


def cmd_worker(args) -> int:
    """``worker``: run this device's worker under the owner's limits until it is stopped or
    revoked. The thread-pool variables and the process's ``nice`` are set before any work
    starts. Exit status 2 for a bad join code, 3 when the coordinator says the device was
    revoked, else 0."""
    from .worker import Worker

    try:
        join = JoinCode.decode(_read_code(args.join))
    except ValueError as error:
        print(f"bad join code: {error}", file=sys.stderr)
        return 2
    charging_only = args.charging_only
    if charging_only is None:
        charging_only = is_android()
    limits = Limits(
        max_cpu=args.cpu, gpu=args.gpu, hours=args.hours, charging_only=charging_only,
        max_disk=parse_size(args.max_disk), shared_folder=args.shared,
        models=[m for m in (args.models or "").split(",") if m], max_tasks=args.tasks,
    )
    # Aux brains are checked before anything else is touched: a URL that is not this
    # device's loopback address stops the worker here (ValueError -> exit status 2).
    from .auxbrain import AuxBrains

    aux = AuxBrains(args.aux or (), timeout=args.aux_timeout,
                    max_new_tokens=args.aux_max_tokens)
    cores = os.cpu_count() or 1
    threads = str(limits.threads(cores))
    # Thread pools read these when first used; nothing has used them yet.
    for name in ("RAYON_RS_NUM_CPUS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = threads
    if limits.niceness and hasattr(os, "nice"):
        try:
            os.nice(limits.niceness)
        except OSError:
            pass

    def log(message: str) -> None:
        print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)

    from .models import ModelHost

    worker = Worker(join, limits=limits, workdir=args.workdir,
                    coordinator=args.coordinator, beacon_port=args.beacon_port,
                    gpu_probe=not args.no_gpu_probe, log=log, aux=aux,
                    models=ModelHost(idle_release=args.release_after))
    log(f"worker for device {join.device_id}: {threads} thread(s)"
        + (", GPU allowed" if limits.gpu else "")
        + (f", hours {limits.hours}" if limits.hours else "")
        + (", charging only" if limits.charging_only else "")
        + (f", shared folder {limits.shared_folder}" if limits.shared_folder else ""))
    for entry in aux.probe():
        brain = aux.get(entry["name"])
        log(f"aux brain {entry['name']}: {brain.spec} -> "
            + (f"{entry.get('model') or 'model unknown'}, answering" if entry["healthy"]
               else f"not answering yet ({entry['detail']})"))
    signal.signal(signal.SIGTERM, lambda *_: worker.stop(timeout=0))
    try:
        worker.run()
    except KeyboardInterrupt:
        worker.stop()
    return 3 if worker.revoked else 0


def build_parser() -> argparse.ArgumentParser:
    """The argument parser: one subcommand per ``cmd_*``, each storing its function
    as ``run``."""
    parser = argparse.ArgumentParser(
        prog="python -m brain.distributed", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--devices", type=Path, default=None,
                        help="device registry (default ~/.brain/devices.json)")
    commands = parser.add_subparsers(dest="command", required=True)

    pair = commands.add_parser("pair", help="enroll a device and print its join code")
    pair.add_argument("--name", required=True)
    pair.add_argument("--address", default=None,
                      help="host:port workers should try if they hear no beacon")
    pair.set_defaults(run=cmd_pair)

    revoke = commands.add_parser("revoke", help="cut a device off")
    revoke.add_argument("name")
    revoke.set_defaults(run=cmd_revoke)

    code = commands.add_parser("code", help="an enrolled device's join code again, as JSON")
    code.add_argument("name")
    code.add_argument("--address", default=None, help="host:port the code names")
    code.set_defaults(run=cmd_code)

    beacon = commands.add_parser("beacon-key", help="the beacon key, as JSON")
    beacon.set_defaults(run=cmd_beacon_key)

    status = commands.add_parser("status", help="every device and what it is doing")
    status.add_argument("--json", action="store_true")
    status.set_defaults(run=cmd_status)

    coord = commands.add_parser("coordinator", help="accept paired workers")
    coord.add_argument("--host", default="0.0.0.0")
    coord.add_argument("--port", type=int, default=DEFAULT_PORT)
    coord.add_argument("--beacon-port", type=int, default=DEFAULT_BEACON_PORT)
    coord.add_argument("--beacon-interval", type=float, default=5.0)
    coord.add_argument("--beacon-to", default=None,
                       help="comma-separated broadcast addresses (default 255.255.255.255)")
    coord.add_argument("--advertise", default=None,
                       help="host to put in the beacon (default: whatever it arrives from)")
    coord.add_argument("--no-beacon", action="store_true")
    coord.add_argument("--model-reserve", type=float, default=300.0, metavar="SECONDS",
                       help="keep a device that served a model task this recently for "
                            "model tasks only (default 300)")
    coord.add_argument("--report", type=float, default=60.0,
                       help="print the status table this often, in seconds")
    coord.set_defaults(run=cmd_coordinator)

    worker = commands.add_parser("worker", help="run tasks for a coordinator")
    worker.add_argument("--join", required=True, help="join code from `pair` (- for stdin, file:PATH, env:NAME)")
    worker.add_argument("--coordinator", default=None,
                        help="host:port, skipping discovery (where broadcast is blocked)")
    worker.add_argument("--beacon-port", type=int, default=DEFAULT_BEACON_PORT)
    worker.add_argument("--workdir", type=Path, default=None,
                        help="scratch folder for task work dirs (default ~/.brain/work)")
    worker.add_argument("--cpu", type=float, default=0.5,
                        help="fraction of cores to use, 0-1 (default 0.5; below 1 runs niced)")
    worker.add_argument("--gpu", action="store_true", help="allow GPU work")
    worker.add_argument("--no-gpu-probe", action="store_true",
                        help="do not import torch to look for GPUs")
    worker.add_argument("--hours", default=None, help="active hours, e.g. 22:00-07:00")
    worker.add_argument("--charging-only", dest="charging_only", action="store_true",
                        default=None, help="work only while plugged in (default on Android)")
    worker.add_argument("--no-charging-only", dest="charging_only", action="store_false")
    worker.add_argument("--max-disk", default=None, help="per-task disk limit, e.g. 20G")
    worker.add_argument("--shared", default=None,
                        help="the one folder tasks may read files from by path")
    worker.add_argument("--models", default=None,
                        help="comma-separated models this device may host, named exactly "
                             "as the trainer names them (e.g. Qwen/Qwen3.5-9B); needs "
                             "torch and the brain package; uses the GPU only with --gpu")
    worker.add_argument("--release-after", type=float, default=0.0, metavar="SECONDS",
                        help="let a hosted model go this long after the last task asked for it (0: never); "
                             "a teacher hosted by night on a card the senses hold by day")
    worker.add_argument("--tasks", type=int, default=1, help="tasks at once (default 1)")
    worker.add_argument("--aux", action="append", default=[], metavar="NAME=BACKEND:...",
                        help="a small model served on this device, offered as an aux "
                             "brain: NAME=llamacpp:http://127.0.0.1:PORT or "
                             "NAME=ollama:MODEL[@http://127.0.0.1:11434]; loopback only; "
                             "repeatable")
    worker.add_argument("--aux-timeout", type=float, default=120.0, metavar="SECONDS",
                        help="longest an aux brain may take to answer (default 120)")
    worker.add_argument("--aux-max-tokens", type=int, default=512,
                        help="most tokens an aux brain may be asked for (default 512)")
    worker.set_defaults(run=cmd_worker)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line; returns the exit status. A ``ValueError`` (a bad limit, address
    or aux URL) is printed and gives status 2."""
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
