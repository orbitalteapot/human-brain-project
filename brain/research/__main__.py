"""``python -m brain.research verify [--full]|sessions|head [--root research]``; a researcher's
``begin|end|mark|note|state|alerts [--life URL --token-file PATH]``; and the owner's
``resume --reason TEXT``, which lifts the welfare pause before the entity's next night
(``client.py``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .capture import ENDED_BY
from .client import COMMANDS as RESEARCHER, add_commands, run_command
from .record import DEFAULT_ROOT, list_sessions, verify


def main(argv=None) -> int:
    """The command line (the module docstring): the record's own commands here, a
    researcher's in ``client.py``."""
    parser = argparse.ArgumentParser(prog="python -m brain.research")
    parser.add_argument("--root", type=Path, default=None, help="the record's folder (default research/)")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("verify", help="check the chain: closed days the anchored verified prefix "
                                          "vouches for by their digest, the rest row by row")
    check.add_argument("--anchor", default=None, help="a head hash copied earlier")
    check.add_argument("--full", action="store_true", help="walk every row of the whole chain")
    sub.add_parser("sessions", help="list research sessions")
    sub.add_parser("head", help="the last row's seq and hash, to copy as an anchor")
    add_commands(sub)                       # begin|end|mark|note|state|alerts|resume (client.py)
    args = parser.parse_args(argv)
    args.root_given = args.root is not None              # client._local: a new record only when asked
    args.root = args.root if args.root is not None else DEFAULT_ROOT
    if args.command in RESEARCHER:
        return run_command(args)

    if args.command == "verify":
        verdict = verify(args.root, anchor=args.anchor, incremental=not args.full)
        print(verdict.describe())
        return 0 if verdict.ok else 1
    if args.command == "sessions":
        for info in list_sessions(args.root):
            reason = str(info.get("end_reason") or "")
            state = ("open" if not info.get("ended") else ENDED_BY[reason] if reason in ENDED_BY
                     else f"ended {reason}".strip())
            people = ", ".join(p.get("name", "?") for p in info.get("participants", []))
            print(f"{info['id']}  {info.get('title', '')}  [{state}]  {people}")
        return 0
    head = args.root / "head.json"
    print(head.read_text() if head.exists() else json.dumps({"seq": -1}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
