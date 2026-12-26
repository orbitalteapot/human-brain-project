"""``python -m brain.regionparallel host ...`` (``host.py``), ``shard``, ``check`` or ``status``.

    python -m brain.regionparallel host --join CODE --media PATH [--speech PATH] ...
    python -m brain.regionparallel shard --join - --spark 192.168.100.11 \\
        --link 192.168.100.12 --core-link 192.168.100.0/24 [--forever] < code.txt
    python -m brain.regionparallel check --core-shard NAME --core-link CIDR --core-address IP
    python -m brain.regionparallel check --side shard --spark IP --link IP --status FILE
    python -m brain.regionparallel status [--json]

A core shard (``pipeline.py``, ``corelink.py``, ``lifecore.py``) holds part of the main
brain's workspace at night: it is admitted over TLS-PSK as its enrolled device and then
trains its layers over the core's own link (the direct cable), which it refuses to leave.
``--forever`` is the service's way (``deploy/compose.core-shard.yaml``): it waits at the
Spark's door, serves a night, and waits again. ``check`` is ``./hbp check``'s core link
line on either side; ``status`` what the Spark's last night and check found.
"""

import argparse
import json
import sys
from pathlib import Path


def shard(argv) -> None:
    """``shard``: serve as a core shard (``pipeline.run_shard``): once, or with ``--forever``
    night after night. The join code comes from the command line, stdin (``-``) or an
    environment variable (``env:NAME``), so it need not appear in ``ps``."""
    parser = argparse.ArgumentParser(prog="python -m brain.regionparallel shard")
    parser.add_argument("--join", required=True,
                        help="the join code (./hbp add NAME on the Spark); - reads stdin; env:NAME "
                             "reads that environment variable; file:PATH that file")
    parser.add_argument("--spark", required=True, help="the Spark's address on the core link")
    parser.add_argument("--link", required=True, help="this machine's address on the core link")
    parser.add_argument("--core-link", action="append", required=True, metavar="CIDR",
                        help="the core link's network (the direct cable's own subnet)")
    parser.add_argument("--forever", action="store_true",
                        help="wait at the Spark's door, serve each night, and wait again")
    parser.add_argument("--status", type=Path, default=None,
                        help="where it says what it is doing (./hbp check reads it)")
    parser.add_argument("--spool", type=Path, default=None,
                        help="a folder on disk its stage passes through on its way to a checkpoint")
    args = parser.parse_args(argv)
    from ..distributed.devices import read_join

    try:
        code = read_join(args.join)
    except OSError as error:
        raise SystemExit(f"{args.join}: {error}: the core shard's join code (./hbp add)") from None
    if not code:
        raise SystemExit(f"{args.join} is empty: the core shard's join code (./hbp add)")
    from .pipeline import run_shard

    run_shard(code, args.spark, args.link, args.core_link, forever=args.forever,
              status=args.status, spool=args.spool)


def check(argv) -> int:
    """``check``: the core link's state, from the Spark's side (every named shard knocked on and
    the link measured) or a shard's; exit status 1 when one is neither reachable nor busy
    serving a night."""
    parser = argparse.ArgumentParser(prog="python -m brain.regionparallel check")
    parser.add_argument("--side", choices=("spark", "shard"), default="spark")
    parser.add_argument("--core-shard", action="append", default=[], metavar="NAME")
    parser.add_argument("--core-link", action="append", default=[], metavar="CIDR")
    parser.add_argument("--core-address", default="")
    parser.add_argument("--spark", default="", help="(shard side) the Spark's address on the core link")
    parser.add_argument("--link", default="", help="(shard side) this machine's address on the core link")
    parser.add_argument("--status", type=Path, default=None)
    parser.add_argument("--seconds", type=float, default=20.0, help="how long the door waits for knocks")
    parser.add_argument("--megabytes", type=float, default=64.0, help="sent to measure the link")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    from . import lifecore

    if args.side == "shard":
        rows = [lifecore.check_shard(args.spark, args.link, args.status)]
    else:
        if not args.core_shard:
            print(json.dumps([]) if args.json else "core link: no core shard named (./hbp add NAME --roles core)")
            return 0
        settings = lifecore.CoreSettings(shards=args.core_shard, link=args.core_address,
                                         networks=args.core_link, status=args.status)
        rows = lifecore.check_spark(settings, seconds=args.seconds, megabytes=args.megabytes)
    if args.json:
        print(json.dumps(rows, default=str))
    else:
        for row in rows:
            print(lifecore.describe_row(row))
    return 0 if all(r.get("reachable") or r.get("busy") for r in rows) else 1


def status(argv) -> int:
    """``status``: what the Spark's last night decided — across machines, its cut and its
    shards; and what it trained when not the whole brain."""
    parser = argparse.ArgumentParser(prog="python -m brain.regionparallel status")
    parser.add_argument("--status", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    from . import lifecore

    found = lifecore.status_rows(args.status)
    if args.json:
        print(json.dumps(found, default=str))
        return 0
    night = found.get("night") or {}
    if not night:
        print("core: no night across machines yet")
        return 0
    print(f"core, last night: {night.get('decision')} — {night.get('why')}")
    if night.get("trained"):                     # part of the brain, or nothing (brain/growth/partial.py)
        print(f"  {night['trained']}")
    for stage in night.get("stages") or []:
        print(f"  layers {stage['layers']} on {stage['where']}")
    for shard in night.get("shards") or []:
        print(f"  {shard['name']}: {shard['memory_gb']} GB{' (unified)' if shard.get('unified') else ''}, "
              f"link {shard.get('link')}")
    return 0


def main(argv=None) -> None:
    """Dispatch to ``host``, ``shard``, ``check`` or ``status``; no command prints the usage."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    if argv[0] == "shard":
        shard(argv[1:])
        return
    if argv[0] == "check":
        raise SystemExit(check(argv[1:]))
    if argv[0] == "status":
        raise SystemExit(status(argv[1:]))
    if argv[0] != "host":
        raise SystemExit(f"unknown command {argv[0]!r}; `host`, `shard`, `check` or `status`")
    from .host import main as host_main

    host_main(argv[1:])


if __name__ == "__main__":
    main()
