"""The Spark's way to the writer of its code changes, and what keeps that way narrow.

    python -m world.code_relay serve --config /etc/hbp/code-relay.toml    # hbp-code-relay, on the Spark
    python -m world.code_relay status --config ...                        # ./hbp status: tonight's use
    python -m world.code_relay probe --config ... [--key]                 # ./hbp check: configured, reachable, key

**What it is for** (``docs/self-change.md``, "Who writes its code changes"). The night's
``code`` means (``brain/agency/improve.py``) asks the code writer on the gateway PC
(``world/code_writer.py``: the Claude model the owner chose, through the Anthropic API) to
write the change the night has decided to make. The being's code may change; this relay is not
its to change (``world/`` is protected), and it decides what may leave the Spark and when:

* **Who.** It answers on a Unix socket (``/run/hbp-code/code.sock``) the life's account and the
  owner's, read from the socket itself (``SO_PEERCRED``); anyone else is refused before a byte
  is read. Only the life may ask for a change; only the owner may ask for the key check.
* **When.** Only inside the night's window, by this relay's own clock, on the house's wall clock
  (``brain/research/record.py``'s ``HouseNight``: ``window``, else ``$HBP_NIGHT_WINDOW``, else
  01:00-05:00, Europe/Oslo), as the record's writer decides a night's report. By day every
  request is refused, so code the being changes cannot make the borrowed model a daytime voice.
* **What.** The two request shapes and nothing else (``world/code_writer.py`` ``check_request``):
  the files to change (non-protected code and text paths, size-limited), the weakness the night
  found and its test results. The answer the being gets is only that: paths (``choose``) or
  whole files (``write``), never the model's free text.
* **How much.** The owner's budget (set on the gateway PC, read from it): at most so many
  requests a night and so many input and output tokens, counted here from each response's
  ``usage`` (and again on the gateway PC by its own clock).
* **What leaves.** Before anything leaves the Spark: names, email addresses and phone numbers
  are stripped from the weakness and the test results (the web relay's sanitiser and name
  lists, ``world/web_privacy.py``); a request that carries a participant's name (the registry's,
  and the owner's own list) anywhere, an email address in a file, or what looks like the research
  record (its rows' hashes and salts, a session's id) is refused whole; memories, the record, the
  workspace and checkpoints are never sendable paths. Only code, test output and the weakness go.
* **The record.** Every exchange, as it left and as it came back, is sealed in the research record
  through the record's writer as one ``code_writer`` row (the relay's own account may write that
  kind of row and no other; the life may not write it), with the tokens it used. A refusal here is
  a row too, without what was asked. The key never passes here: the relay holds only the pairing
  key it shares with the gateway PC.

The life's side is ``CodeWriterClient``; ``night_change`` is what the night does with it: the
files chosen, then the change written, then a diff of whole files put to the gate.

No external services: the standard library, the gate's own lists, and the web relay's pieces.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import socket
import ssl
import sys
import threading
import time
import tomllib
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .code_writer import (CODE_WRITER_PORT, MAX_SECONDS, MAX_WIRE, MIN_SECONDS, OPS, PROTOCOL, SUFFIXES,
                          Budget, Ledger, Refused, check_patch, check_request, estimate_tokens, refusal,
                          system_prompt, user_message)

PathLike = Union[str, Path]

DEFAULT_SOCKET = "/run/hbp-code/code.sock"
DEFAULT_CONFIG = "/etc/hbp/code-relay.toml"
#: The record's kind for an exchange with the code writer (only the relay writes it).
KIND = "code_writer"
#: How long the gateway PC's status is kept (every request asks for its budget).
STATUS_SECONDS = 30.0
CONNECT_SECONDS = 10.0
#: Refusal rows kept a day at most (a being asking by day all day would fill the record).
REFUSAL_ROWS = 50
#: What the research record's rows look like: their hashes, their salts, a session's id.
RECORD_MARKS = re.compile(r'"(?:prev|hash)"\s*:\s*"[0-9a-f]{64}"|"salt"\s*:\s*\{|\bs-\d{8}-\d{4}-[0-9a-f]{4}\b')
#: A long run of encoded data in a file: not code to change.
ENCODED = re.compile(r"[A-Za-z0-9+/=_-]{400,}")
#: A phone number in its international form, in a file.
PHONE_IN_CODE = re.compile(r"\+\d[\d\s().-]{7,}\d")

RELAY_DEFAULTS: Dict[str, Any] = {
    "socket": DEFAULT_SOCKET,
    "life_user": ["10001"],
    "admin_user": [],
    # The code writer: "host:port" (the gateway PC, TLS 1.3 with the pairing key) or
    # "unix:/run/hbp-code-link/writer.sock" (on one machine).
    "remote": "",
    "remote_key": "",
    # Names stripped from what leaves (the web relay's sources), and the names that refuse a
    # request whole (the participants registry's; the owner's own list).
    "names": [],
    "owner_names": [],
    "participants": [],
    "window": "",                          # "" -> $HBP_NIGHT_WINDOW -> 01:00-05:00
    "ledger": "/var/lib/hbp-code-relay/ledger.json",
    "record_socket": "/run/hbp-record/record.sock",
    "max_seconds": MAX_SECONDS,
}


def load_config(path: Optional[PathLike]) -> Dict[str, Any]:
    """The relay's settings: ``RELAY_DEFAULTS`` with the TOML file at ``path`` over them
    (None: the defaults alone); a single account or name given where a list belongs is made a
    list. Raises ValueError for a file that is not there or a setting it does not know."""
    config = dict(RELAY_DEFAULTS)
    if path is None:
        return config
    path = Path(path)
    if not path.exists():
        raise ValueError(f"{path} does not exist")
    with open(path, "rb") as handle:
        data = tomllib.load(handle)
    unknown = sorted(set(data) - set(RELAY_DEFAULTS))
    if unknown:
        raise ValueError(f"{path}: unknown settings {', '.join(unknown)} (known: {', '.join(sorted(RELAY_DEFAULTS))})")
    for key in ("life_user", "admin_user", "names", "owner_names", "participants"):
        if key in data and isinstance(data[key], (str, int)):
            data[key] = [data[key]]
    config.update(data)
    return config


class Unreachable(Exception):
    """The code writer did not answer, or did not let this Spark in."""

    def __init__(self, message: str, code: str = "connection"):
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------ the relay
class CodeRelay:
    """The narrow way from the life's night to the code writer (module docstring).

    ``clock``: wall time (the window, the night's budget); ``record``: where the rows go (a
    ``RemoteRecord`` on the record's socket by default; tests give a record in process);
    ``connect(where, timeout)``: the TCP connection to the gateway PC (tests)."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, *, clock: Callable[[], float] = time.time,
                 record: Any = None, connect: Optional[Callable[[Tuple[str, int], float], socket.socket]] = None,
                 log: Callable[[str], None] = print):
        from brain.research.record import HouseNight

        from .web_privacy import Sanitiser

        self.config = {**RELAY_DEFAULTS, **(config or {})}
        cfg = self.config
        if not cfg.get("remote"):
            raise ValueError("remote: where the code writer answers (the gateway PC's host:port, or unix:PATH)")
        self.night_window = HouseNight.configured(cfg.get("window") or None)
        self.strip = Sanitiser(list(cfg["names"]) + list(cfg["participants"]), cfg["owner_names"])
        self.refuse = Sanitiser(cfg["participants"], cfg["owner_names"])
        self.ledger = Ledger(cfg.get("ledger") or None)
        self.clock, self.log = clock, log
        self.connect = connect or (lambda where, timeout: socket.create_connection(where, timeout=timeout))
        self._record = record
        self._record_lock = threading.Lock()
        self._status: Tuple[float, Dict[str, Any]] = (float("-inf"), {})
        self._status_lock = threading.Lock()
        self._refusal_rows: Dict[str, int] = {}

    # -------------------------------------------------------------- the night
    def night(self) -> Optional[str]:
        """Tonight's name (the date its window opened), or None by day: this relay's own clock."""
        return self.night_window.night_of(self.clock())

    def seconds_left(self) -> float:
        """Seconds until the window closes, by this relay's clock (0 by day)."""
        import datetime as dt

        now = self.clock()
        if self.night_window.night_of(now) is None:
            return 0.0
        wall = self.night_window.wall(now)
        _, end = self.night_window.window._times()
        close = wall.replace(hour=end.hour, minute=end.minute, second=0, microsecond=0)
        if close <= wall:
            close += dt.timedelta(days=1)
        return max((close - wall).total_seconds(), 0.0)

    # -------------------------------------------------------------- the record
    def _rows(self):
        if self._record is None:
            from brain.research.recorder import RemoteRecord

            self._record = RemoteRecord(self.config["record_socket"],
                                        provenance_of={"via": "code-relay", "pid": os.getpid()})
        return self._record

    def _row(self, data: Dict[str, Any]) -> bool:
        """One ``code_writer`` row, sealed by the record's writer; False if it could not be
        written (said in the log)."""
        try:
            with self._record_lock:
                self._rows().event(KIND, data, who="code-relay")
            return True
        except Exception as error:  # noqa: BLE001 — the record's writer down: said, and the answer withheld
            self.log(f"[code-relay] the record's writer did not take a row: {type(error).__name__}")
            return False

    def _refused(self, op: str, night: Optional[str], reason: str, code: str, **more) -> Dict[str, Any]:
        """A refusal here: said to the night, and a row without what was asked (a day's rows
        capped at ``REFUSAL_ROWS``)."""
        day = night or time.strftime("%Y-%m-%d", time.gmtime(self.clock()))
        count = self._refusal_rows.get(day, 0) + 1
        self._refusal_rows = {day: count}               # today's count only: a new day starts again
        if count <= REFUSAL_ROWS:
            self._row({"op": op, "night": night, "refused": True, "code": code, "reason": reason, "by": "relay",
                       **more})
        elif count == REFUSAL_ROWS + 1:
            self.log(f"[code-relay] more than {REFUSAL_ROWS} refusals today: no more rows for them")
        return refusal(reason, code)

    # -------------------------------------------------------------- the code writer
    def _ask(self, op: str, timeout: float, **arguments) -> Dict[str, Any]:
        """One request to the code writer, its result; ``Unreachable`` otherwise."""
        remote = str(self.config["remote"])
        if remote.startswith("unix:"):
            raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                raw.settimeout(CONNECT_SECONDS)
                raw.connect(remote[len("unix:"):])
            except OSError as error:
                raw.close()
                raise Unreachable(f"the code writer ({remote}) did not answer ({type(error).__name__})") from None
            return self._exchange(raw, op, timeout, arguments, remote)
        from .web_remote import load_key, split_address
        from brain.distributed.transport import client_context, require_psk

        require_psk()
        host, port = split_address(remote, CODE_WRITER_PORT)
        try:
            identity, secret = load_key(self.config["remote_key"])
        except ValueError as error:
            raise Unreachable(str(error), "unauthenticated") from None
        try:
            raw = self.connect((host, port), CONNECT_SECONDS)
        except OSError as error:
            raise Unreachable(f"the gateway PC's code writer ({host}:{port}) did not answer "
                              f"({type(error).__name__})") from None
        try:
            raw.settimeout(CONNECT_SECONDS)
            conn = client_context(identity, secret).wrap_socket(raw, server_hostname=None)
        except (ssl.SSLError, OSError) as error:
            raw.close()
            raise Unreachable(f"the gateway PC ({host}:{port}) did not let this Spark in: its pairing key, or "
                              f"this Spark's address, is not the one it was given ({type(error).__name__})",
                              "unauthenticated") from None
        return self._exchange(conn, op, timeout, arguments, f"{host}:{port}")

    @staticmethod
    def _exchange(conn: socket.socket, op: str, timeout: float, arguments: Dict[str, Any], where: str
                  ) -> Dict[str, Any]:
        """Send one request over an open connection to the code writer and read its answer,
        closing the connection either way. Returns the result; raises ``Unreachable`` when the
        connection fails or closes, or when the writer answers with an error (code
        ``remote``)."""
        from .web_gateway import GatewayError, receive_message, send_message

        try:
            send_message(conn, {"op": op, **arguments}, timeout=CONNECT_SECONDS + 20.0)
            reply = receive_message(conn, MAX_WIRE, timeout=timeout)
        except (OSError, GatewayError) as error:
            raise Unreachable(f"the code writer ({where}) stopped answering ({type(error).__name__})") from None
        finally:
            try:
                conn.close()
            except OSError:
                pass
        if not isinstance(reply, dict):
            raise Unreachable(f"the code writer ({where}) closed the connection")
        if not reply.get("ok"):
            error = reply.get("error") or {}
            raise Unreachable(f"the code writer refused: {error.get('message') or 'no reason given'}", "remote")
        result = reply.get("result")
        return result if isinstance(result, dict) else {}

    def writer_status(self, fresh: bool = False) -> Dict[str, Any]:
        """The code writer's status (kept ``STATUS_SECONDS``), or ``{"reachable": False, ...}``."""
        with self._status_lock:
            at, kept = self._status
        if not fresh and time.monotonic() - at < STATUS_SECONDS:
            return kept
        try:
            there = {**self._ask("status", CONNECT_SECONDS + 20.0), "reachable": True}
        except Unreachable as error:
            there = {"reachable": False, "configured": False, "why": str(error), "code": error.code}
        with self._status_lock:
            self._status = (time.monotonic(), there)
        return there

    # -------------------------------------------------------------- what leaves the Spark
    def private(self, asked: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
        """``asked`` as it may leave the Spark, and how many details were stripped; or
        ``Refused`` when it carries what must never leave (module docstring)."""
        texts = [("the weakness", asked.get("weakness", "")), ("the test results", asked.get("tests", ""))]
        texts += [(item["path"], item["path"] + "\n" + item.get("summary", "")) for item in asked.get("catalogue") or []]
        files = [(item["path"], item["path"] + "\n" + item["content"]) for item in asked.get("files") or []]
        for where, text in texts + files:
            if self.refuse.clean(text).removed.get("names"):
                raise Refused(f"{where} carries a participant's name: participants' data never leaves the house",
                              "participant")
            if RECORD_MARKS.search(text):
                raise Refused(f"{where} carries what looks like the research record: it never leaves the house",
                              "record")
        for where, text in files:
            found = self.strip.clean(text).removed
            if found.get("emails") or PHONE_IN_CODE.search(text):
                raise Refused(f"{where} carries an email address or a phone number: not sent", "personal")
            if ENCODED.search(text):
                raise Refused(f"{where} carries a long run of encoded data: only code and text are sent", "encoded")
        removed: Dict[str, int] = {}
        out = dict(asked)
        for key in ("weakness", "tests"):
            cleaned = self.strip.clean(asked.get(key, ""))
            out[key] = cleaned.text
            for kind, count in cleaned.removed.items():
                removed[kind] = removed.get(kind, 0) + count
        return out, removed

    # -------------------------------------------------------------- the operations
    def answer(self, request: Any, role: str) -> Dict[str, Any]:
        """One request from the life (``role`` "life") or the owner ("admin")."""
        if not isinstance(request, dict) or not isinstance(request.get("op"), str):
            return {"ok": False, "error": {"type": "Protocol", "message": 'a request is {"op": ...}'}}
        op = request["op"]
        if op in ("hello", "status"):
            return {"ok": True, "result": self.status()}
        if op == "check":
            if role != "admin":
                return {"ok": True, "result": self._refused("check", self.night(), "the key check is the owner's",
                                                            "account")}
            return {"ok": True, "result": self.check_key()}
        if op in OPS:
            if role != "life":
                return {"ok": True, "result": refusal("only the life's night asks for a change", "account")}
            return {"ok": True, "result": self.write(op, request)}
        return {"ok": False, "error": {"type": "Protocol",
                                       "message": f"no operation {op!r} (hello, status, choose, write, check)"}}

    def status(self) -> Dict[str, Any]:
        """Tonight as ``./hbp status`` and the night see it: whether the window is open, the
        code writer's own status (configured, reachable, its model, the budget and prices),
        what tonight has used here and on the gateway PC, and the last exchange."""
        night = self.night()
        there = self.writer_status()
        budget = Budget.of(there.get("budget"))
        key = night or ""
        return {"protocol": PROTOCOL, "open": night is not None, "night": night, "window": str(self.night_window),
                "configured": bool(there.get("configured")), "reachable": bool(there.get("reachable")),
                "why": there.get("why") or "", "model": there.get("model") or "", "budget": asdict(budget),
                "prices": there.get("prices") or {}, "tonight": self.ledger.tonight(key) if night else {},
                "last": self.ledger.latest(),
                "there": {"night": there.get("night"), "tonight": there.get("tonight")}}

    def write(self, op: str, request: Dict[str, Any]) -> Dict[str, Any]:
        """Answer the life's ``choose`` or ``write`` (see the module). It is refused by day,
        for a request of the wrong shape or one that carries a private detail, when the code
        writer is unavailable, past the night's budget, or with too little of the night left.
        Otherwise the request, cleaned, goes to the code writer with a time bounded by the
        night, its tokens are counted, and its answer is checked (``check_patch``). Each
        exchange is a row in the research record, and an answer whose row the record's writer
        did not take is withheld. Returns the files and tonight's use, or a refusal."""
        started = time.monotonic()
        night = self.night()
        if night is None:
            return self._refused(op, None, f"the code writer is closed by day: it writes code changes in the night "
                                           f"({self.night_window}), by this relay's clock", "day")
        try:
            asked = check_request(op, request)
        except Refused as error:
            return self._refused(op, night, error.reason, error.code)
        try:
            cleaned, removed = self.private(asked)
        except Refused as error:
            return self._refused(op, night, error.reason, error.code, paths=_paths(asked))
        there = self.writer_status()
        if not there.get("reachable"):
            return self._refused(op, night, f"the code writer is unavailable: {there.get('why')}", "connection")
        if not there.get("configured"):
            return self._refused(op, night, f"the code writer is unavailable: {there.get('why') or 'not configured'}",
                                 "unconfigured")
        budget = Budget.of(there.get("budget"))
        estimate = estimate_tokens(system_prompt(), user_message(cleaned))
        why, _ = self.ledger.take(night, budget, estimate)
        if why:
            return self._refused(op, night, why, "budget")
        seconds = min(float(cleaned.get("seconds") or MAX_SECONDS), float(self.config["max_seconds"]),
                      self.seconds_left())
        if seconds < MIN_SECONDS:
            return self._refused(op, night, "too little of the night is left for the code writer", "time")
        cleaned["seconds"] = round(seconds, 1)
        exchange: Dict[str, Any] = {"request": cleaned, "answer": None}
        row: Dict[str, Any] = {"op": op, "night": night, "refused": False, "by": "relay", "paths": _paths(cleaned),
                               "removed": removed or None, "model": there.get("model"), "exchange": exchange}
        try:
            result = self._ask(op, seconds + 60.0, **{k: v for k, v in cleaned.items() if k != "op"},
                               who="life", night=night)
        except Unreachable as error:
            self.ledger.spend(night, {})
            row.update(refused=True, code=error.code, reason=f"the code writer is unavailable: {error}",
                       seconds=round(time.monotonic() - started, 3))
            self._row(row)
            return refusal(row["reason"], error.code)
        usage = {k: int(v) for k, v in (result.get("usage") or {}).items() if isinstance(v, int)}
        tonight = self.ledger.spend(night, usage)
        row.update(usage=usage or None, stop_reason=result.get("stop_reason"), category=result.get("category"),
                   served_by=result.get("served_by"), tonight=tonight, by="gateway PC")
        if result.get("refused"):
            row.update(refused=True, code=result.get("code"), reason=str(result.get("reason") or "")[:1000],
                       seconds=round(time.monotonic() - started, 3))
            self._row(row)
            return refusal(row["reason"], str(result.get("code") or "refused"))
        try:
            patch = check_patch(op, {k: result.get(k) for k in (("files", "why") if op == "choose"
                                                                else ("summary", "files", "why_it_should_help"))},
                                cleaned)
        except Refused as error:
            row.update(refused=True, code=error.code, reason=f"the code writer's answer was not used: {error.reason}",
                       seconds=round(time.monotonic() - started, 3))
            self._row(row)
            return refusal(row["reason"], error.code)
        exchange["answer"] = patch
        row.update(summary=patch.get("summary") or patch.get("why") or "",
                   seconds=round(time.monotonic() - started, 3), answered=_paths(patch))
        if not self._row(row):
            return refusal("the code writer's answer is not given: the record's writer did not take its row",
                           "record")
        self.log(f"[code-relay] {op} for the night of {night}: {len(patch['files'])} file(s); "
                 f"{usage.get('input_tokens', 0) + usage.get('cache_read_input_tokens', 0) + usage.get('cache_creation_input_tokens', 0):,}"
                 f" input tokens ({usage.get('cache_read_input_tokens', 0):,} from the cache), "
                 f"{usage.get('output_tokens', 0):,} output")
        # Only the patch: paths, or whole files. Never the model's words.
        return {"refused": False, "files": patch["files"], "night": night, "tonight": tonight}

    def check_key(self) -> Dict[str, Any]:
        """The owner's ``./hbp check --code-writer``: the gateway PC makes one very small request."""
        try:
            result = self._ask("check", 120.0, who="admin")
        except Unreachable as error:
            result = {"accepted": False, "reason": f"the code writer is unavailable: {error}", "code": error.code}
        self._row({"op": "check", "night": self.night(), "refused": not result.get("accepted"),
                   "code": result.get("code"), "reason": str(result.get("reason") or "")[:500],
                   "usage": result.get("usage"), "by": "owner"})
        return result


def _paths(asked: Dict[str, Any]) -> List[str]:
    files = asked.get("files") or []
    return [item if isinstance(item, str) else item.get("path") for item in files]


# ------------------------------------------------------------------ the life's side
class CodeWriterClient:
    """The night's side: ``status``, ``choose`` and ``write`` through the relay's socket. Each
    call connects and asks once; a refusal (by day, the budget, privacy, the API) is a result
    (``refused``, ``reason``), and so is a relay that does not answer."""

    def __init__(self, socket_path: PathLike = DEFAULT_SOCKET, timeout: float = MAX_SECONDS + 300.0):
        self.socket_path = str(socket_path)
        self.timeout = float(timeout)
        self._status: Tuple[float, Dict[str, Any]] = (float("-inf"), {})

    def call(self, op: str, timeout: Optional[float] = None, **arguments) -> Dict[str, Any]:
        """Ask the relay once: send ``op`` with ``arguments`` and wait up to ``timeout``
        seconds (default: the client's) for the answer. Returns the result, or a refusal (code
        ``relay``) when the relay does not answer or answers with an error."""
        from .web_gateway import GatewayError, receive_message, send_message

        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.settimeout(CONNECT_SECONDS)
            conn.connect(self.socket_path)
            try:
                send_message(conn, {"op": op, **arguments}, timeout=CONNECT_SECONDS + 20.0)
            except OSError:
                # An account the relay refuses is told so before it closes: the refusal may be
                # waiting to be read though the request could no longer be written.
                timeout = CONNECT_SECONDS
            reply = receive_message(conn, MAX_WIRE, timeout=timeout or self.timeout)
        except (OSError, GatewayError) as error:
            return refusal(f"the code writer is unavailable: its relay ({self.socket_path}) did not answer "
                           f"({type(error).__name__})", "relay")
        finally:
            conn.close()
        if not isinstance(reply, dict) or not reply.get("ok"):
            message = ((reply or {}).get("error") or {}).get("message") if isinstance(reply, dict) else None
            return refusal(f"the code writer is unavailable: {message or 'its relay closed the connection'}", "relay")
        result = reply.get("result")
        return result if isinstance(result, dict) else {}

    def status(self) -> Dict[str, Any]:
        """The relay's ``status`` (``CodeRelay.status``), kept for ``present`` and
        ``unavailable``."""
        out = self.call("status", timeout=60.0)
        self._status = (time.monotonic(), out)
        return out

    def present(self) -> bool:
        """Whether the relay reaches a code writer that is set up (else its voice writes, if it
        has one), asked at most once a minute."""
        at, kept = self._status
        status = kept if time.monotonic() - at < 60.0 else self.status()
        return bool(status.get("reachable") and status.get("configured"))

    def unavailable(self) -> str:
        """Why it cannot write a change now ("" when it can), asked at most once a minute."""
        at, kept = self._status
        status = kept if time.monotonic() - at < 60.0 else self.status()
        if status.get("refused"):
            return str(status.get("reason"))
        if not status.get("reachable"):
            return f"the code writer is unavailable: {status.get('why') or 'not reachable'}"
        if not status.get("configured"):
            return f"the code writer is unavailable: {status.get('why') or 'not configured on the gateway PC'}"
        if not status.get("open"):
            return f"the code writer is closed by day (it writes in the night, {status.get('window')})"
        budget, used = status.get("budget") or {}, status.get("tonight") or {}
        if budget.get("requests", 0) - used.get("requests", 0) < 2:          # the files chosen, then written
            return (f"tonight's budget for the code writer is spent ({used.get('requests', 0)} of "
                    f"{budget.get('requests', 0)} requests: a change takes two)")
        return ""

    def choose(self, weakness: str, tests: str, catalogue: List[Dict[str, str]], seconds: float) -> Dict[str, Any]:
        """Ask which files a change for ``weakness`` needs, from the ``catalogue`` of files it
        may change, giving the code writer ``seconds`` to answer."""
        return self.call("choose", timeout=seconds + 180.0, weakness=weakness, tests=tests, catalogue=catalogue,
                         seconds=seconds)

    def write(self, weakness: str, tests: str, files: List[Dict[str, str]], seconds: float) -> Dict[str, Any]:
        """Ask for the change to ``files`` (the chosen files, whole) that should mend
        ``weakness``, giving the code writer ``seconds`` to answer: whole files back, or a
        refusal."""
        return self.call("write", timeout=seconds + 180.0, weakness=weakness, tests=tests, files=files,
                         seconds=seconds)


def _lines(text: str) -> List[str]:
    """``text`` in lines, each with its newline, split at newlines only (as git counts them)."""
    parts = text.split("\n")
    return [part + "\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def whole_file_diff(repo: PathLike, files: Sequence[Dict[str, str]], sent: Sequence[str]) -> str:
    """A git diff that makes each of ``files`` (whole contents) what it says: changed where it
    was sent, added where it does not exist yet. A file that exists but was not sent is refused
    (the writer never saw it)."""
    repo = Path(repo)
    parts: List[str] = []
    for item in files:
        path, new = item["path"], item["content"]
        target = repo / path
        old: Optional[str] = None
        if target.is_file():
            if path not in sent:
                raise Refused(f"{path} exists, and the code writer was not given it", "answer")
            old = target.read_text(encoding="utf-8")
        elif target.exists() or target.is_symlink():
            raise Refused(f"{path} is not a plain file", "answer")
        if old == new:
            continue
        lines = list(difflib.unified_diff(_lines(old or ""), _lines(new), n=3))[2:]
        body = []
        for line in lines:
            body.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
        head = f"diff --git a/{path} b/{path}\n"
        head += (f"new file mode 100644\n--- /dev/null\n+++ b/{path}\n" if old is None
                 else f"--- a/{path}\n+++ b/{path}\n")
        parts.append(head + "".join(body))
    return "".join(parts)


def evidence(measured: Optional[Dict[str, float]], gate=None) -> str:
    """The test results the night sends: tonight's measurements, and how the gate judged its
    last code change (its tests' tail when it failed)."""
    lines = []
    if measured:
        lines.append("Measured tonight (each from chance to perfect, 0 to 1):")
        lines += [f"- {domain}: {value:.3f}" for domain, value in sorted(measured.items())]
    changes = sorted((getattr(gate, "changes", None) or {}).values(), key=lambda c: c.created)
    if changes:
        last = changes[-1]
        lines.append(f"The last change put to the gate ({', '.join(last.files) or 'no files'}): {last.status}, "
                     f"{last.detail}")
        if last.status in ("failed", "refused") and last.tests:
            lines.append("Its test run ended:\n" + last.tests[-3000:])
    return "\n".join(lines)


#: The share of what is left of the means' time a night's change may take to write (the rest
#: is the gate's, for the whole test suite).
WRITING_SHARE = 0.5


def night_change(client: CodeWriterClient, gate, why: str, tests: str, deadline: float,
                 log: Callable[[str], None] = print) -> Tuple[str, Any]:
    """The night's change, written by the code writer: (what happened, in a line; the gate's
    ``Change`` or None). The files to change are chosen first, then written whole; the change
    goes to the gate as a diff, exactly as one its voice wrote would."""
    from brain.guard.selfchange import editable_files

    def seconds() -> float:
        return min(max(WRITING_SHARE * (deadline - time.monotonic()), 0.0), MAX_SECONDS)

    catalogue = [{"path": path, "summary": summary} for path, summary in editable_files(gate.repo)
                 if path.endswith(SUFFIXES)]
    if not catalogue:
        return "[change] there is no file it may change", None
    if seconds() < MIN_SECONDS:
        return "[change] too little of the night is left to ask the code writer", None
    chosen = client.choose(why, tests, catalogue, seconds())
    if chosen.get("refused"):
        return f"[change] {chosen.get('reason')}", None
    paths = [p for p in chosen.get("files") or [] if isinstance(p, str) and (Path(gate.repo) / p).is_file()]
    if not paths:
        return "[change] the code writer chose no file it may change", None
    if seconds() < MIN_SECONDS:
        return "[change] too little of the night is left for the code writer to write", None
    files = [{"path": p, "content": (Path(gate.repo) / p).read_text(encoding="utf-8")} for p in paths]
    written = client.write(why, tests, files, seconds())
    if written.get("refused"):
        return f"[change] {written.get('reason')}", None
    try:
        diff = whole_file_diff(gate.repo, written.get("files") or [], paths)
    except Refused as error:
        return f"[change] the code writer's change was not used: {error.reason}", None
    if not diff:
        return "[change] the code writer's change changes nothing", None
    log(f"[improve] the code writer wrote a change to {', '.join(f['path'] for f in written['files'])}")
    change = gate.propose(why, diff)
    return f"[change {change.id}] {change.status}: {change.detail}", change


# ------------------------------------------------------------------ the names that refuse a request
def people_of(registry: PathLike) -> List[str]:
    """The participants registry's people: everyone but the household (the house's small models,
    not people) and the forgotten."""
    try:
        data = json.loads(Path(registry).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    people = data.get("people") if isinstance(data, dict) else None
    if not isinstance(people, dict):
        return []
    return sorted({" ".join(str(name).split()) for name, entry in people.items()
                   if not str(name).startswith("[forgotten]") and str(name).strip()
                   and (entry or {}).get("role") != "household"}, key=str.casefold)


def write_people(registry: PathLike, out: PathLike, mode: int = 0o640) -> int:
    """``out``: the registry's people, one a line (what the relay refuses a request for),
    written whole; how many."""
    names = people_of(registry)
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, mode)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write("# the participants the code relay refuses a request for (python -m world.code_relay people)\n")
            handle.write("".join(f"{name}\n" for name in names))
        os.chmod(temporary, mode)
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return len(names)


# ------------------------------------------------------------------ its socket
def _server(relay: CodeRelay, config: Dict[str, Any], log: Callable[[str], None]):
    """The relay's socket server: the web gateway's ``GatewayServer`` (the account read from
    the socket, the life's and the owner's only), each request answered by ``relay.answer``; a
    connection may wait as long as the longest exchange, and five minutes more."""
    from .web_gateway import GatewayServer, account_ids

    class Relay(GatewayServer):
        max_request = MAX_WIRE
        tag = "code-relay"
        what = "the code relay"

        def handle(self, request, role, uid):
            return relay.answer(request, role)

    return Relay(relay, config["socket"], account_ids(config["life_user"]), account_ids(config["admin_user"]),
                 log=log, idle_seconds=MAX_SECONDS + 300.0)


def _serve(args) -> int:
    """``serve``: start the relay on its socket and serve until SIGTERM or SIGINT. Returns the
    exit status, 1 when it could not start (its settings, its socket)."""
    import signal

    say = lambda text: print(text, flush=True)                      # noqa: E731
    try:
        config = load_config(args.config)
        relay = CodeRelay(config, log=say)
        server = _server(relay, config, say)
        server.bind()
    except (ValueError, OSError, KeyError, ImportError, tomllib.TOMLDecodeError) as error:
        print(f"The code relay did not start: {error}", file=sys.stderr)
        return 1
    signal.signal(signal.SIGTERM, lambda *_: server.interrupt())
    signal.signal(signal.SIGINT, lambda *_: server.interrupt())
    say(f"[code-relay] serving {config['socket']} for uid(s) {sorted(server.life_uids)} (the life) and "
        f"{sorted(server.admin_uids)} (the owner); the code writer at {config['remote']}; open in the night "
        f"({relay.night_window}) by this relay's clock; names stripped: {relay.strip.count}, names that refuse "
        f"a request: {relay.refuse.count}")
    try:
        server.serve_forever()
    finally:
        server.stop()
    return 0


def status_lines(status: Dict[str, Any]) -> List[str]:
    """``./hbp status``'s lines: tonight's use and the budget."""
    if not status.get("reachable"):
        return [f"Code writer: not reachable ({status.get('why')})"]
    if not status.get("configured"):
        return [f"Code writer: not configured on the gateway PC ({status.get('why')})"]
    budget = status.get("budget") or {}
    if status.get("open"):
        when, shown = f"tonight ({status['night']})", status.get("tonight") or {}
    else:
        shown = status.get("last") or {}
        when = f"closed by day (open {status.get('window')}); " + (
            f"its last night ({shown['night']})" if shown.get("night") else "no night has used it yet")
    return [f"Code writer: {when}: " + (
        f"{shown.get('requests', 0)} of {budget.get('requests')} requests, {shown.get('input_tokens', 0):,} of "
        f"{budget.get('input_tokens', 0):,} input tokens ({shown.get('cache_read_input_tokens', 0):,} read from the "
        f"cache), {shown.get('output_tokens', 0):,} of {budget.get('output_tokens', 0):,} output tokens")]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: ``people`` writes the registry's people for the relay to refuse,
    ``serve`` runs it, ``status`` prints tonight's use, and ``probe`` prints whether the code
    writer is configured and reachable (with ``--key``, whether it takes the key). Returns the
    exit status."""
    parser = argparse.ArgumentParser(prog="python -m world.code_relay",
                                     description="The Spark's way to the writer of its code changes "
                                                 "(docs/self-change.md).")
    sub = parser.add_subparsers(dest="command", required=True)
    people = sub.add_parser("people", help="write the registry's people (not the household) for the relay to refuse")
    people.add_argument("--from", dest="registry", required=True, metavar="REGISTRY")
    people.add_argument("--out", required=True)
    for name, text in (("serve", "answer the life's night and the owner on the relay's socket"),
                       ("status", "tonight's use and the budget"),
                       ("probe", "the code writer: configured, reachable; --key: the key accepted (JSON)")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--config", default=DEFAULT_CONFIG)
        if name == "probe":
            p.add_argument("--key", action="store_true", help="one very small request on the gateway PC")
        if name == "status":
            p.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "people":
        print(f"{args.out}: {write_people(args.registry, args.out)} people")
        return 0
    if args.command == "serve":
        return _serve(args)
    try:
        relay = CodeRelay(load_config(args.config), log=lambda text: None)
    except (ValueError, ImportError, tomllib.TOMLDecodeError) as error:
        print(json.dumps({"reachable": False, "configured": False, "why": str(error)}))
        return 1
    status = relay.status()
    if args.command == "status":
        print(json.dumps(status, ensure_ascii=False) if args.json else "\n".join(status_lines(status)))
        return 0
    out = dict(status)
    if args.key:
        out["key"] = relay.check_key()
    print(json.dumps(out, ensure_ascii=False))
    return 0 if status.get("configured") and (not args.key or out["key"].get("accepted")) else 1


if __name__ == "__main__":
    sys.exit(main())
