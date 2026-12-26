"""The life's research API, from a researcher's PC or a protocol (``docs/research/contract.md`` §3).

From the command line, beside ``verify|sessions|head``::

    python -m brain.research begin --life http://spark:8080 --token-file ~/.hbp/research-token \\
        --title "first visit" --protocol greeting-v1 --participant Anna:researcher --no-learn
    python -m brain.research mark  --life http://spark:8080 --token-file ... "it turned to look"
    python -m brain.research note  --life http://spark:8080 --token-file ... "the TV was on"
    python -m brain.research end   --life http://spark:8080 --token-file ... s-20270105-140200-a1b2
    python -m brain.research state --life http://spark:8080 --token-file ...
    python -m brain.research alerts --life http://spark:8080 --token-file ...
    python -m brain.research resume --life http://127.0.0.1:8080 --reason "I checked on it; it is well"
    # the owner's, on the Spark; with the record's own writer: python -m brain.research.recorder resume

From code (a protocol's live mode, the daily battery)::

    client = ResearchClient("http://spark:8080", token_from())
    sid = client.begin("Mirror mark", protocol="mirror-mark@1", participants=[...], learn=False)
    client.mark("mark placed", who="Anna")
    client.row("measure", {"name": "awareness", "result": {...}, "fork": True})
    client.end(sid, "done")

The life owns the record's writer lock, so while it lives every write goes through its
API. Every call carries ``Authorization: Bearer <token>``. The address must be on the home
network (``world/home_network.py``): anything else is refused before a byte is sent, the
environment's proxy settings are ignored and no redirect is followed — nothing leaves the
house. The token is ``research/.token`` on the life's machine (a copy goes to each
researcher), or ``--token-file``/``--token``/``$RESEARCH_TOKEN``.

Without ``--life`` the commands write the record at ``--root`` directly, for when no life
is running (a conversation in ``talk.py``, a session prepared ahead); while a life holds
the record they refuse and say to use ``--life``.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .record import DEFAULT_ROOT, ParticipantRefused, RecordLocked, ResearchPaused

#: The token's file in the record's folder (``research/.token`` on the life's machine).
TOKEN_NAME = ".token"
#: Where the token is when nothing else says (contract §3); a researcher keeps a copy.
TOKEN_FILE = DEFAULT_ROOT / TOKEN_NAME
TOKEN_ENV = "RESEARCH_TOKEN"

COMMANDS = ("begin", "end", "mark", "note", "state", "alerts", "resume")


class ResearchAPIError(RuntimeError):
    """The life refused or could not answer a call. ``status`` is the HTTP status (0: it
    did not answer); ``message`` the life's own words."""

    def __init__(self, message: str, status: int = 0, detail: str = ""):
        super().__init__(message)
        self.status = status
        self.message = detail or message


def token_from(path: Optional[os.PathLike] = None, token: str = "",
               root: Optional[os.PathLike] = None) -> str:
    """``token`` if given; else the file at ``path`` (an error if it cannot be read or is
    empty); else ``$RESEARCH_TOKEN``; else ``<root>/.token`` (``research/.token``); ""
    if none has one."""
    if token:
        return token.strip()
    from world.hosting import owner_token

    if path:
        # A copy of the token: never a link, never written; one's own made owner-only, the
        # record's (another account's, read through the group) taken if no one else can read it.
        return owner_token(path, create=False, shared=True)
    if os.environ.get(TOKEN_ENV, "").strip():
        return os.environ[TOKEN_ENV].strip()
    try:
        return owner_token(Path(root) / TOKEN_NAME if root else TOKEN_FILE, create=False, shared=True)
    except (OSError, ValueError):
        return ""


class ResearchClient:
    """One life's research API. ``base``: its page, ``http://spark:8080``."""

    def __init__(self, base: str, token: str, timeout: float = 30.0, log=print):
        from world.home_network import check_url, opener

        self.base = check_url(str(base).rstrip("/"), "life's research API")
        self.token = token
        self.timeout = float(timeout)
        self.log = log
        self._open = opener()

    # ---------------------------------------------------------------- the wire
    def _call(self, method: str, path: str, body: Optional[Dict[str, Any]] = None,
              timeout: Optional[float] = None) -> Any:
        """One request to the life's API with the research token; the answer's JSON
        (``None`` for an empty answer). A refusal is ``ResearchAPIError`` with its status
        and what the life said; no answer at all (unreachable, too slow) is one with status
        0."""
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.base + path, data=data, method=method,
                                         headers={"Authorization": f"Bearer {self.token}",
                                                  "Content-Type": "application/json",
                                                  "Accept": "application/json"})
        try:
            with self._open.open(request, timeout=self.timeout if timeout is None else float(timeout)) as response:
                text = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            raw = error.read().decode("utf-8", "replace")
            try:
                said = str(json.loads(raw).get("error", "") or raw)
            except (ValueError, AttributeError):
                said = raw or str(error.reason)
            raise ResearchAPIError(f"{method} {path}: {error.code} {said[:300]}", error.code,
                                   said[:300]) from None
        except urllib.error.URLError as error:
            raise ResearchAPIError(f"{method} {path}: the life did not answer ({error.reason})") from None
        except (TimeoutError, OSError) as error:          # it answered too slowly, or went away
            raise ResearchAPIError(f"{method} {path}: the life did not answer ({error or 'timed out'})") from None
        return json.loads(text) if text.strip() else None

    # ---------------------------------------------------------------- contract §3
    def head(self) -> Dict[str, Any]:
        """The record's head: seq, hash and day (``GET /api/research/head``)."""
        return self._call("GET", "/api/research/head")

    def sessions(self) -> List[Dict[str, Any]]:
        """Every session's info (``GET /api/research/sessions``)."""
        return self._call("GET", "/api/research/sessions")

    def session(self, sid: str) -> Optional[Dict[str, Any]]:
        """One session's info (``sessions/<id>.json``), or None if the life has none."""
        return next((info for info in self.sessions() or [] if info.get("id") == sid), None)

    def state(self) -> Dict[str, Any]:
        """The life's newest state as the record has it (``GET /api/research/state``)."""
        return self._call("GET", "/api/research/state") or {}

    def alerts(self) -> Dict[str, Any]:
        """``{"alerts": [newest last], "paused": the welfare pause or null}``."""
        return self._call("GET", "/api/research/alerts") or {}

    def begin(self, title: str, protocol: str = "", participants: Sequence[Dict[str, str]] = (),
              learn: bool = True, notes: str = "", live: bool = True, who: str = "",
              meta: Optional[Dict[str, Any]] = None) -> str:
        """Open a research session (``POST /api/research/sessions``); its id."""
        body: Dict[str, Any] = {"title": title, "protocol": protocol,
                                "participants": [dict(p) for p in participants], "learn": bool(learn),
                                "notes": notes, "live": bool(live), "who": who}
        if meta is not None:
            body["meta"] = meta
        return str(self._call("POST", "/api/research/sessions", body)["id"])

    def end(self, sid: str, reason: str = "", who: str = "") -> Dict[str, Any]:
        """Close session ``sid`` (``POST /api/research/sessions/<id>/end``); its info."""
        return self._call("POST", f"/api/research/sessions/{sid}/end", {"reason": reason, "who": who})

    def mark(self, label: str, note: str = "", who: str = "") -> Dict[str, Any]:
        """A marker (``POST /api/research/markers``); the row."""
        return self._call("POST", "/api/research/markers", {"label": label, "note": note, "who": who})

    def note(self, text: str, who: str = "") -> Dict[str, Any]:
        """A note (``POST /api/research/notes``); the row."""
        return self._call("POST", "/api/research/notes", {"text": text, "who": who})

    def row(self, kind: str, data: Dict[str, Any], who: str = "", tick: Optional[int] = None,
            request: Optional[str] = None) -> Dict[str, Any]:
        """A protocol's row (``brain/research/rows.py``: ``scenario``, ``measure``,
        ``protocol.step``, ``perturbation``, ``experiment``) through ``POST
        /api/research/rows``. A life that does not take it answers with an error, which is
        raised: a protocol's rows are never written as something else. ``request``: an id
        (32 hexadecimal digits) the record writes once, however often it is sent."""
        body = {"kind": kind, "data": data, "who": who, "tick": tick}
        if request:
            body["request"] = request
        return self._call("POST", "/api/research/rows", body)

    def save(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Ask the running life to save itself now (its mind state, its people and life
        memory, its Mind), so that a fork copied next is of its present (``targets.
        life_snapshot``). Answered on the life's own machine only. ``{"saved", "t",
        "seconds", "recent"}``: ``recent`` when it had saved for a fork moments before."""
        return self._call("POST", "/api/research/save", {}, timeout=timeout) or {}

    def resume(self, reason: str, who: str = "") -> Dict[str, Any]:
        """Lift the welfare pause before the entity's next night (the owner's; answered on
        the life's own machine only)."""
        return self._call("POST", "/api/research/resume", {"reason": reason, "who": who})


# ------------------------------------------------------------------ the command line
def add_commands(sub) -> None:
    """The researcher's subcommands, beside ``verify|sessions|head``."""
    def common(parser) -> None:
        parser.add_argument("--life", default=os.environ.get("RESEARCH_LIFE") or None,
                            help="the life's page, e.g. http://spark:8080 (default "
                                 "$RESEARCH_LIFE; without one, the record at --root directly)")
        parser.add_argument("--token-file", type=Path, default=None,
                            help=f"a copy of the life's research token (default ${TOKEN_ENV}, "
                                 f"else <root>/{TOKEN_NAME})")
        parser.add_argument("--who", default="", help="who is doing this (a name)")

    begin = sub.add_parser("begin", help="open a research session; prints its id")
    common(begin)
    begin.add_argument("--title", required=True)
    begin.add_argument("--protocol", default="")
    begin.add_argument("--participant", action="append", default=[], metavar="NAME:ROLE",
                       help="someone taking part (repeatable); ROLE: owner, researcher, "
                            "guest or household")
    begin.add_argument("--no-learn", action="store_true",
                       help="the night does not learn from what happens while it is open "
                            "(by default it does)")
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
    alerts = sub.add_parser("alerts", help="the newest welfare alerts, and whether research "
                                           "sessions are paused")
    common(alerts)
    alerts.add_argument("-n", type=int, default=20)
    resume = sub.add_parser("resume", help="the owner lifts the welfare pause before the "
                                           "entity's next night (written into the record)")
    common(resume)
    resume.add_argument("--reason", required=True, help="why, in words (kept in the record)")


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
        from .capture import reason_refused

        if reason_refused(args.reason):
            print(reason_refused(args.reason))
            return 1
        payload = {"reason": args.reason, "who": args.who}
    elif args.command == "mark":
        payload = {"label": args.label, "note": args.note, "who": args.who}
    elif args.command == "note":
        payload = {"text": args.text, "who": args.who}
    elif args.command == "resume":
        if not args.reason.strip():
            print("resume needs --reason: why the pause is lifted, in words")
            return 1
        payload = {"reason": args.reason, "who": args.who}
    else:
        payload = None
    if args.life:
        return _remote(args, payload)
    return _local(args, payload)


def _remote(args, payload) -> int:
    """Carry out the command through the life's research API (``--life``); the exit status."""
    try:
        token = token_from(args.token_file, root=args.root)
        if not token:
            print(f"no research token: give --token-file (a copy of the life's research/{TOKEN_NAME})")
            return 1
        client = ResearchClient(args.life, token)
        command = args.command
        if command == "begin":
            answer: Any = client.begin(**payload)
        elif command == "end":
            answer = client.end(args.id, **payload)
        elif command == "mark":
            answer = client.mark(**payload)
        elif command == "note":
            answer = client.note(**payload)
        elif command == "state":
            answer = client.state()
        elif command == "alerts":
            answer = client.alerts()
        else:
            answer = client.resume(**payload)
    except ResearchAPIError as error:
        if error.status:
            print(f"refused: {error.status}: {error.message}")
        else:
            print(f"could not reach {args.life}: {error}")
        return 1
    except (OSError, ValueError) as error:
        print(f"could not reach {args.life}: {error}")
        return 1
    if args.command == "begin":
        print(answer)
    elif args.command == "alerts":
        _print_alerts(answer.get("alerts") or [], answer.get("paused"), args.n)
    else:
        print(json.dumps(answer, indent=1))
    return 0


def _print_alerts(alerts, paused, count: int) -> None:
    for alert in list(alerts)[-max(int(count), 0):] if count > 0 else []:
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(float(alert.get("t") or 0)))
        print(f"{when} UTC  {alert.get('rule')}: {alert.get('message')}  [{alert.get('action')}]")
    if not alerts:
        print("no welfare alerts")
    print(paused["message"] if paused else "research sessions may begin")


def _local(args, payload) -> int:
    """Carry out the command on the record itself, when no life holds it: through the
    record's writer process when ``$HBP_RECORD_SOCKET`` names one, else opening the record
    here. Refuses, with what to do, where that would write the wrong record. The exit
    status."""
    root = Path(args.root or DEFAULT_ROOT)
    if args.command == "state":
        print("state comes from a living entity: give --life")
        return 1
    if args.command == "alerts":
        from .record import pause_of
        from .welfare import read_alerts

        _print_alerts(read_alerts(root, args.n), pause_of(root), args.n)
        return 0
    from . import recorder
    from .recorder import RECORDER_ERRORS, open_writer

    if (not getattr(args, "root_given", True) and not recorder.writer_socket()
            and Path(recorder.DEFAULT_SOCKET).exists()
            and not (root / "head.json").exists() and not (root / "days").exists()):
        # The two-account Spark: the record is /srv/hbp/research, written by its own process. Run
        # from /srv/hbp/code without the socket, this would have begun a new, empty record here.
        print(f"{root.resolve()} holds no record, and this machine's record has its own writer: "
              f"set HBP_RECORD_SOCKET={recorder.DEFAULT_SOCKET} (the owner may write and resume "
              f"there; or python -m brain.research.recorder resume --reason TEXT), or give --life")
        return 1
    try:
        record = open_writer(root)            # the writer process's, when $HBP_RECORD_SOCKET names it
    except RecordLocked:
        print(f"{root} is being written by a running life (give --life: its page) or by the record's "
              f"writer process (set HBP_RECORD_SOCKET=/run/hbp-record/record.sock)")
        return 1
    except RECORDER_ERRORS as error:
        print(f"refused: {error}" if isinstance(error, PermissionError) else str(error))
        return 1
    except PermissionError:
        print(f"{root} is written by the record's writer process: set HBP_RECORD_SOCKET="
              f"/run/hbp-record/record.sock (the owner may write and resume there), or give --life")
        return 1
    try:
        if args.command == "begin":
            try:
                print(record.begin(**{k: v for k, v in payload.items()}))
            except (ResearchPaused, ParticipantRefused) as error:
                print(f"refused: {error}")
                return 1
        elif args.command == "end":
            try:
                record.end(args.id, reason=payload["reason"], who=payload["who"])
            except KeyError as error:
                print(str(error).strip("'\""))
                return 1
            print(f"ended {args.id}")
        elif args.command == "mark":
            print(record.mark(payload["label"], note=payload["note"], who=payload["who"])["seq"])
        elif args.command == "resume":
            try:
                row = record.resume(payload["reason"], who=payload["who"])
            except PermissionError as error:      # the writer process: the owner's account only
                print(f"refused: {error}")
                return 1
            if row is None:
                print("nothing to resume: research sessions are not paused")
                return 1
            print(f"resumed: research sessions may begin again (row {row['seq']})")
        else:
            print(record.note(payload["text"], who=payload["who"])["seq"])
    finally:
        record.close()
    return 0
