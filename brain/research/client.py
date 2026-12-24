"""A researcher's commands against the living entity's research API.

    python -m brain.research begin --life http://spark:8080 --token-file ~/.hbp/research-token \\
        --title "first visit" --protocol greeting-v1 --participant Anna:researcher --no-learn
    python -m brain.research mark  --life http://spark:8080 --token-file ... "it turned to look"
    python -m brain.research note  --life http://spark:8080 --token-file ... "the TV was on"
    python -m brain.research end   --life http://spark:8080 --token-file ... s-20270105-140200-a1b2
    python -m brain.research state --life http://spark:8080 --token-file ...

The life owns the record's writer lock, so while it lives every write goes through its
API (``docs/research/contract.md`` section 3). The address must be on the home network
(``world/home_network.py``) and is reached with no proxy and no redirect: nothing leaves
the house. Without ``--life`` the same commands write the record at ``--root`` directly,
for when no life is running (a conversation in ``talk.py``, a session prepared ahead).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from .capture import TOKEN_FILE
from .record import DEFAULT_ROOT, RecordLocked, ResearchRecord

COMMANDS = ("begin", "end", "mark", "note", "state")


class APIError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"{status}: {message}")
        self.status = status


def read_token(path) -> str:
    token = Path(path).expanduser().read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError(f"{path} holds no token")
    return token


def call(life: str, path: str, token: str, payload: Optional[Dict[str, Any]] = None,
         timeout: float = 30.0) -> Any:
    """One call to the life's research API; its JSON answer, or ``APIError``."""
    from world.home_network import check_url, opener

    url = check_url(life.rstrip("/") + path, "life")
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="GET" if data is None else "POST",
                                     headers={"Authorization": f"Bearer {token}",
                                              "Content-Type": "application/json"})
    try:
        with opener().open(request, timeout=timeout) as answer:
            return json.loads(answer.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as error:
        try:
            message = json.loads(error.read().decode("utf-8")).get("error", "")
        except (ValueError, AttributeError):
            message = error.reason
        raise APIError(error.code, str(message)) from None


def add_commands(sub) -> None:
    """The researcher's subcommands, beside ``verify|sessions|head``."""
    def common(parser) -> None:
        parser.add_argument("--life", default=os.environ.get("RESEARCH_LIFE") or None,
                            help="the life's page, e.g. http://spark:8080 (default "
                                 "$RESEARCH_LIFE; without one, the record at --root directly)")
        parser.add_argument("--token-file", type=Path, default=None,
                            help=f"a copy of the life's research token (default "
                                 f"<root>/{TOKEN_FILE})")
        parser.add_argument("--who", default="", help="who is doing this (a name)")

    begin = sub.add_parser("begin", help="open a research session; prints its id")
    common(begin)
    begin.add_argument("--title", required=True)
    begin.add_argument("--protocol", default="")
    begin.add_argument("--participant", action="append", default=[], metavar="NAME:ROLE",
                       help="someone taking part (repeatable); ROLE: owner, researcher, "
                            "guest or household")
    begin.add_argument("--no-learn", action="store_true",
                       help="the night does not learn from what happens while it is open")
    begin.add_argument("--notes", default="")
    begin.add_argument("--not-live", action="store_true",
                       help="the session is not lived by the running entity (a replay, a fork)")
    end = sub.add_parser("end", help="close a research session")
    common(end)
    end.add_argument("id")
    end.add_argument("--reason", default="")
    mark = sub.add_parser("mark", help="a researcher's marker, now")
    common(mark)
    mark.add_argument("label")
    mark.add_argument("--note", default="")
    note = sub.add_parser("note", help="a researcher's note, now")
    common(note)
    note.add_argument("text")
    state = sub.add_parser("state", help="its newest sampled inside (from the life)")
    common(state)


def _participants(specs):
    out = []
    for spec in specs:
        name, _, role = spec.partition(":")
        if not name.strip():
            raise SystemExit(f"--participant {spec!r}: NAME:ROLE")
        out.append({"name": name.strip(), "role": role.strip()})
    return out


def run_command(args) -> int:
    """Run one of ``COMMANDS``: over the API with ``--life``, else on the record."""
    if args.command == "begin":
        payload = {"title": args.title, "protocol": args.protocol,
                   "participants": _participants(args.participant), "learn": not args.no_learn,
                   "notes": args.notes, "live": not args.not_live, "who": args.who}
    elif args.command == "end":
        payload = {"reason": args.reason, "who": args.who}
    elif args.command == "mark":
        payload = {"label": args.label, "note": args.note, "who": args.who}
    elif args.command == "note":
        payload = {"text": args.text, "who": args.who}
    else:
        payload = None
    if args.life:
        return _remote(args, payload)
    return _local(args, payload)


def _remote(args, payload) -> int:
    token = read_token(args.token_file or Path(args.root) / TOKEN_FILE)
    paths = {"begin": "/api/research/sessions", "end": f"/api/research/sessions/{getattr(args, 'id', '')}/end",
             "mark": "/api/research/markers", "note": "/api/research/notes",
             "state": "/api/research/state"}
    try:
        answer = call(args.life, paths[args.command], token, payload)
    except APIError as error:
        print(f"refused: {error}")
        return 1
    except (OSError, ValueError) as error:
        print(f"could not reach {args.life}: {error}")
        return 1
    print(answer["id"] if args.command == "begin" else json.dumps(answer, indent=1))
    return 0


def _local(args, payload) -> int:
    root = Path(args.root or DEFAULT_ROOT)
    if args.command == "state":
        print("state comes from a living entity: give --life")
        return 1
    try:
        record = ResearchRecord(root)
    except RecordLocked:
        print(f"{root} is being written by a running life: give --life (its page) instead")
        return 1
    try:
        if args.command == "begin":
            print(record.begin(**{k: v for k, v in payload.items()}))
        elif args.command == "end":
            try:
                record.end(args.id, reason=payload["reason"], who=payload["who"])
            except KeyError as error:
                print(str(error).strip("'\""))
                return 1
            print(f"ended {args.id}")
        elif args.command == "mark":
            print(record.mark(payload["label"], note=payload["note"], who=payload["who"])["seq"])
        else:
            print(record.note(payload["text"], who=payload["who"])["seq"])
    finally:
        record.close()
    return 0
