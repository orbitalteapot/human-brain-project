"""The console's actions in the research record, as the owner's: one ``owner.console`` row a step.

    python -m brain.console.record asked --data '{"action": "place", ...}' --who Owner
    python -m brain.console.record done  --data '{"action": "place", ..., "outcome": {...}}'

Run by the console's manager as the owner, in the owner's tools container (``./hbp owner``:
the owner's account, the record's writer's socket), as ``./hbp resume`` and ``./hbp trip`` write
their rows: the writer reads who asks from the socket itself, so the row is the owner's and can
be no one else's. ``asked`` is written before the action runs (the decision, with its
arguments and the command), ``done`` after it (its outcome); a machine agent's ``applied``, a move's
``moved``, a handover's ``main`` (the main role to another machine) and a machine's ``removed`` the
same way. Prints the row's sequence number and hash as JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

#: The row's kind (not one of the writer's own: ``brain/research/recorder.py`` RESERVED).
KIND = "owner.console"
STEPS = ("asked", "done", "applied", "moved", "main", "removed")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Write one step's row through the record's writer (``$HBP_RECORD_SOCKET``); 0 when written."""
    parser = argparse.ArgumentParser(prog="python -m brain.console.record", description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("--data", required=True, help="the step, as a JSON object")
    parser.add_argument("--who", default="", help="who (a name)")
    parser.add_argument("--socket", default="", help="the writer's socket (default $HBP_RECORD_SOCKET)")
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.data)
    except ValueError as error:
        print(json.dumps({"ok": False, "error": f"--data is not JSON: {error}"}))
        return 2
    if not isinstance(data, dict) or len(args.data) > 32_000:
        print(json.dumps({"ok": False, "error": "--data is one JSON object of at most 32 kB"}))
        return 2
    from ..research.recorder import RECORDER_ERRORS, RemoteRecord, writer_socket

    where = args.socket or writer_socket()
    if not where:
        print(json.dumps({"ok": False, "error": "no record's writer here ($HBP_RECORD_SOCKET)"}))
        return 1
    try:
        with RemoteRecord(where) as record:
            row = record.event(KIND, dict(data, step=args.step), who=args.who or "owner")
    except RECORDER_ERRORS as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1
    print(json.dumps({"ok": True, "seq": row.get("seq"), "hash": row.get("hash")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
