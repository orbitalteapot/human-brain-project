"""``python -m brain.regionparallel host ...`` (``host.py``) or ``... shard ...``.

    python -m brain.regionparallel host --join CODE --media PATH [--speech PATH] ...
    python -m brain.regionparallel shard --join - --spark 192.168.100.1 \\
        --link 192.168.100.2 --core-link 192.168.100.0/30 < code.txt

A core shard (``pipeline.py``, ``corelink.py``) holds part of the main brain's workspace:
it is admitted over TLS-PSK as its enrolled device and then trains its layers over the
core's own link (the direct cable), which it refuses to leave.
"""

import argparse
import sys


def shard(argv) -> None:
    parser = argparse.ArgumentParser(prog="python -m brain.regionparallel shard")
    parser.add_argument("--join", required=True, help="the join code (./hbp add NAME on the Spark); - reads stdin")
    parser.add_argument("--spark", required=True, help="the Spark's address on the core link")
    parser.add_argument("--link", required=True, help="this machine's address on the core link")
    parser.add_argument("--core-link", action="append", required=True, metavar="CIDR",
                        help="the core link's network (the direct cable's own subnet)")
    args = parser.parse_args(argv)
    code = sys.stdin.readline().strip() if args.join == "-" else args.join
    from .pipeline import run_shard

    run_shard(code, args.spark, args.link, args.core_link)


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    if argv[0] == "shard":
        shard(argv[1:])
        return
    if argv[0] != "host":
        raise SystemExit(f"unknown command {argv[0]!r}; `host` or `shard`")
    from .host import main as host_main

    host_main(argv[1:])


if __name__ == "__main__":
    main()
