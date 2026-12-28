"""The machine agent: on every machine of the house, the part of the placement plan that is its own.

    ./hbp agent pair laptop          # on the main machine: the agent's code for laptop, shown once
    ./hbp agent join CODE            # on laptop: keep it, and start the agent (./hbp up starts it after)
    ./hbp agent serve                # what its systemd user unit runs

**What it is.** A small process under the owner's own account on each machine but the main one
(as the console's manager is on the main one: it acts through the owner's ``./hbp`` there). It
holds one connection to the main machine's manager and does only two things it is sent:

* ``assign``: this machine's part of the placement plan (``brain/placement.py`` ``assignment``: which parts,
  on which card, the brain's mode). It checks every part against this machine as it probes itself
  (``brain/placement.py`` ``refusal``: ``brain/machines.py``'s rules for its cards, a card it has, a part that
  needs none), and refuses the whole assignment, saying why, if any part cannot run here, or if
  it would bring a part that keeps what the life lived (the life, the world: those come only by a
  move, with their data). Otherwise it writes the plan's copy and this machine's card overlay,
  sets the GPU hosts it runs (``gpu.hosts``), fetches the models they serve where any is missing
  (``./hbp fetch --missing``) and applies it with ``./hbp up``, and answers what it
  did. Every assignment it applies or refuses is logged here (``agent/applied.jsonl``) and, by the
  manager, in the research record as the owner's.
* ``move``: one step of a move of a part with its data to this machine (``move.py``: check,
  receive, land, verify, swap, start, running, discard), each a fixed operation on this machine's
  own volumes, never anything else.

It runs no command it is sent and loads no code it is sent: a frame of any other type is refused
and the connection closed. It reports this machine's load and its containers' health every
``REPORT`` seconds, which the console shows.

**The link** is the device link's (``brain/distributed/transport.py``): TLS 1.3 with a pre-shared
key, framed, every body checked by its SHA-256. Its key is the agent's own (32 random bytes, made
by the owner's ``./hbp agent pair`` on the main machine, ``~/.config/hbp/agents/NAME.key`` there
and ``~/.config/hbp/agent/key`` here, owner-only), never the life's: the manager, the owner's
process, is the other end, not the life's coordinator, so nothing the life runs can send an
assignment, read one, or stand in for either side. The door on the main machine passes the
link's port (``PORT``) from the home network to the manager on its loopback (``DOOR``).
TLS-PSK needs Python 3.13 or newer (``psk_python``).
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .. import placement as P

#: The link's port on the main machine's door (home network), and the manager's on its loopback.
PORT, DOOR = 47477, 47478
CODE_PREFIX = "hbpagent1."
IDENTITY = "agent:"
#: Frames an agent takes, and frames it sends.
TO_AGENT = ("assign", "move")
TO_MAIN = ("hello", "report", "applied", "moved", "refused")
REPORT = 30.0
#: The largest frame on the link: a piece of a moved volume and its header.
MAX_BODY = 32 << 20


# ------------------------------------------------------------------ keys and codes
def psk_python() -> str:
    """A Python on this machine whose ``ssl`` does TLS with a pre-shared key (3.13 or newer):
    this one, else ``python3.14`` or ``python3.13`` on the path; "" when there is none."""
    if getattr(ssl, "HAS_PSK", False) and hasattr(ssl.SSLContext, "set_psk_client_callback"):
        return sys.executable
    for name in ("python3.14", "python3.13"):
        found = shutil.which(name)
        if found:
            return found
    return ""


def _private(path: Path, data: bytes) -> Path:
    """Write ``data`` to ``path``, the owner's alone (0600, its folder 0700), never through a link."""
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    if path.is_symlink():
        path.unlink()
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return path


def key_path(home: Path, name: str) -> Path:
    """On the main machine: machine ``name``'s agent key."""
    if not P.NAME.match(name):
        raise ValueError(f"{name!r} is not a machine's name")
    return Path(home) / "agents" / f"{name}.key"


def pair(home: Path, name: str, address: str, port: int = PORT) -> str:
    """On the main machine: a new key for machine ``name``'s agent (any older one stops working), and
    the code that carries it, with where to reach this machine, for ``./hbp agent join``."""
    key = os.urandom(32)
    _private(key_path(home, name), key)
    return encode(name, address, port, key)


def encode(name: str, address: str, port: int, key: bytes) -> str:
    """The agent's code: its name, the main machine's address and port, the key; and a checksum."""
    body = json.dumps({"name": name, "address": address, "port": int(port), "key": key.hex()},
                      separators=(",", ":")).encode()
    check = hashlib.sha256(body).hexdigest()[:8]
    return CODE_PREFIX + base64.urlsafe_b64encode(body).decode().rstrip("=") + "." + check


def decode(code: str) -> Tuple[str, str, int, bytes]:
    """``encode``'s parts back; ``ValueError`` for a code that is not one (or was mistyped)."""
    code = (code or "").strip()
    if not code.startswith(CODE_PREFIX) or code.count(".") < 2:
        raise ValueError("not an agent's code (it begins hbpagent1.)")
    text, _, check = code[len(CODE_PREFIX):].rpartition(".")
    try:
        body = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
        data = json.loads(body)
        key = bytes.fromhex(data["key"])
    except (ValueError, KeyError, TypeError):
        raise ValueError("the agent's code does not read: copy it again, whole") from None
    if hashlib.sha256(body).hexdigest()[:8] != check or len(key) != 32 or not P.NAME.match(str(data.get("name"))):
        raise ValueError("the agent's code is damaged: copy it again, whole")
    return str(data["name"]), str(data["address"]), int(data["port"]), key


def join(home: Path, code: str) -> Dict[str, object]:
    """On the new machine: keep the agent's settings and key (``agent/agent.json``, ``agent/key``)."""
    name, address, port, key = decode(code)
    folder = Path(home) / "agent"
    _private(folder / "key", key)
    settings = {"name": name, "address": address, "port": port, "joined": dt.datetime.now().isoformat(timespec="seconds")}
    _private(folder / "agent.json", json.dumps(settings, indent=1).encode())
    return settings


def lookup(home: Path) -> Callable[[str], Optional[bytes]]:
    """The manager's key for an identity ``agent:NAME`` (None for any other, or a machine never paired)."""
    def find(identity: str) -> Optional[bytes]:
        if not isinstance(identity, str) or not identity.startswith(IDENTITY):
            return None
        try:
            return key_path(home, identity[len(IDENTITY):]).read_bytes() or None
        except (OSError, ValueError):
            return None
    return find


# ------------------------------------------------------------------ an assignment, here
def check(assignment: Dict[str, object], machine: Dict[str, object], roles_here: List[str]) -> List[str]:
    """Why this machine (fit's form of it, as it probes itself) cannot take ``assignment``, in words;
    empty when it can. ``roles_here``: what it is set up for (``./hbp``'s roles), so a part that keeps
    what the life lived never arrives by an assignment."""
    problems = []
    if not isinstance(assignment, dict) or assignment.get("machine") != machine.get("name"):
        return [f"this is not {machine.get('name')}'s assignment"]
    parts = assignment.get("roles")
    if not isinstance(parts, dict):
        return ["an assignment's parts are an object"]
    for role, where in parts.items():
        if role not in P.PARTS or not isinstance(where, dict):
            problems.append(f"{role!r} is not a part")
            continue
        card = where.get("card", "cpu")
        if not (str(card) == "cpu" or (isinstance(card, str) and card.isdigit())):
            problems.append(f"{role}: its card is an index or cpu")
            continue
        if role == "brain" and "spark" not in roles_here:
            problems.append("the life comes here only by a move, with all it keeps (./hbp move brain)")
            continue
        if role == "world" and "world" not in roles_here:
            problems.append("the world comes here only by a move, with its house (./hbp move world)")
            continue
        why = P.refusal(role, machine, P.card_on(where, machine, role), str(where.get("mode") or ""))
        if why:
            problems.append(f"{P.WORDS[role]}: {why}")
        elif role in P.HOSTS and "gpu" not in roles_here:
            problems.append(f"{P.WORDS[role]}: this machine has no GPU hosts set up (./hbp add --join CODE "
                            f"sets them up)")
    return problems


def hosts_of(assignment: Dict[str, object]) -> str:
    """This machine's ``gpu.hosts`` for the assignment: "" (``./hbp`` takes the plan's parts here) when
    it gives it a GPU host, ``none`` when it gives it none."""
    parts = assignment.get("roles") or {}
    return "" if any(r in parts for r in P.HOSTS) else "none"


class Here:
    """What applying an assignment does on this machine (the real one runs ``./hbp``; the tests use a
    stand-in): its settings, its plan's copy and card overlay, ``./hbp up``."""

    def __init__(self, home: Path, hbp: Path, python: str = sys.executable):
        self.home, self.hbp, self.python = Path(home), Path(hbp), python

    def roles(self) -> List[str]:
        """What this machine is set up for (hbp.json's roles, ``all`` spelled out)."""
        try:
            roles = json.loads((self.home / "hbp.json").read_text()).get("roles") or []
        except (OSError, ValueError):
            return []
        return sorted({r for role in roles for r in (("spark", "world", "gpu", "gateway") if role == "all" else (role,))})

    def set_hosts(self, hosts: str) -> bool:
        """Its GPU hosts set to ``hosts`` in hbp.json; whether they changed."""
        file = self.home / "hbp.json"
        cfg = json.loads(file.read_text())
        if ((cfg.get("gpu") or {}).get("hosts") or "") == hosts:
            return False
        cfg.setdefault("gpu", {})["hosts"] = hosts
        _private(file, (json.dumps(cfg, indent=1, sort_keys=True) + "\n").encode())
        return True

    def keep_plan(self, plan: Dict[str, object], name: str) -> None:
        """The plan's copy here (``./hbp up`` reads this machine's parts from it, and pins each to its card)."""
        P.save(self.home, plan, by=str(plan.get("by") or "the main machine, through its agent"))

    def up(self) -> Tuple[int, List[str]]:
        """``./hbp up`` here; its exit status and its last lines."""
        return self._hbp(["up"], 3600)

    def fetch(self) -> Tuple[int, List[str]]:
        """``./hbp fetch --missing`` here: the models its hosts serve that are not here yet (no network when
        none is missing); its exit status and its last lines."""
        return self._hbp(["fetch", "--missing"], 4 * 3600)

    def _hbp(self, words: List[str], timeout: float) -> Tuple[int, List[str]]:
        """One fixed ``./hbp`` command here, as the owner, with this machine's settings; its exit status and
        its last lines (124 when it took longer than ``timeout`` seconds)."""
        try:
            done = subprocess.run([self.python, str(self.hbp), *words], stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, cwd=str(self.hbp.parent), timeout=timeout,
                                  env=dict(os.environ, HBP_HOME=str(self.home)))
        except subprocess.TimeoutExpired:
            return 124, [f"./hbp {' '.join(words)} took more than {timeout / 3600:.0f} h"]
        return done.returncode, (done.stdout + done.stderr).strip().splitlines()[-20:]


def log_line(home: Path, entry: Dict[str, object]) -> None:
    """One line of the agent's own log (``agent/applied.jsonl``, owner-only, appended)."""
    folder = Path(home) / "agent"
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(folder / "applied.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as handle:
        handle.write(json.dumps(dict(entry, t=time.time()), default=str) + "\n")


def apply(assignment: Dict[str, object], plan: Dict[str, object], machine: Dict[str, object], here: Here) -> Dict[str, object]:
    """An assignment, checked (``check``) and only then applied whole: the plan's copy and the card
    overlay, the GPU hosts, the models they serve where any is missing (``./hbp fetch --missing``: a part
    placed from the console never starts without its model), ``./hbp up``.
    ``{"ok", "problems", "changed", "code", "lines"}``; logged."""
    problems = check(assignment, machine, here.roles())
    if problems or P.check(plan):
        out = {"ok": False, "problems": problems or P.check(plan), "changed": [], "code": None, "lines": []}
        log_line(here.home, {"step": "refused", "assignment": assignment, "problems": out["problems"]})
        return out
    changed = []
    here.keep_plan(plan, str(machine["name"]))
    if "gpu" in here.roles() and here.set_hosts(hosts_of(assignment)):
        changed.append(f"gpu.hosts: {hosts_of(assignment) or 'the plan'}")
    if "gpu" in here.roles() and not hosts_of(assignment):
        code, lines = here.fetch()
        if code:
            out = {"ok": False, "problems": [f"the models its parts serve could not be fetched (./hbp fetch --missing "
                                             f"ended with {code}): this machine needs the internet once for them"],
                   "changed": changed, "code": code, "lines": lines}
            log_line(here.home, {"step": "not fetched", "assignment": assignment, "code": code})
            return out
    code, lines = here.up()
    out = {"ok": code == 0, "problems": [] if code == 0 else [f"./hbp up ended with {code}"], "changed": changed,
           "code": code, "lines": lines}
    log_line(here.home, {"step": "applied", "assignment": assignment, "ok": out["ok"], "changed": changed, "code": code})
    return out


# ------------------------------------------------------------------ the agent's side of the link
class Agent:
    """The agent's loop: connect, say hello, take ``assign`` and ``move`` frames (nothing else), report.
    ``machine``: this machine as fit's form of it; ``landing``: the move steps' handler (or None)."""

    def __init__(self, home: Path, here: Here, machine: Callable[[], Dict[str, object]],
                 load: Callable[[], Dict[str, object]], landing=None, connect=None, log: Callable[[str], None] = print):
        settings = json.loads((Path(home) / "agent" / "agent.json").read_text())
        self.home, self.here, self.machine, self.load = Path(home), here, machine, load
        self.name, self.address, self.port = settings["name"], settings["address"], int(settings["port"])
        self.key = (Path(home) / "agent" / "key").read_bytes()
        self.landing = landing
        self.log = log
        self.stopping = threading.Event()
        if connect is None:
            from ..distributed.transport import connect as connect_
            connect = connect_
        self._connect = connect

    def handle(self, header: Dict[str, object], body: bytes) -> Tuple[str, Dict[str, object]]:
        """One frame from the manager: an ``assign`` applied, a ``move`` step done; anything else refused.
        Returns the answer's type and its fields (sent as a JSON body). A move's step names itself in the
        header; its data is the body (JSON), but for ``receive``, whose body is a piece of a volume."""
        kind = header.get("type")
        if kind == "assign":
            try:
                data = json.loads(body or b"{}")
            except ValueError:
                return "applied", {"ok": False, "problems": ["not JSON"]}
            result = apply(dict(data.get("assignment") or {}), dict(data.get("plan") or {}), self.machine(), self.here)
            return "applied", {"seq": data.get("seq"), **result}
        if kind == "move" and self.landing is not None:
            step = str(header.get("step") or "")
            try:
                data = json.loads(header.get("data") or "{}") if step == "receive" else json.loads(body or b"{}")
            except ValueError:
                return "moved", {"ok": False, "why": "not JSON"}
            answer = self.landing.step(step, data, body if step == "receive" else b"")
            log_line(self.home, {"step": f"move {step}", "ok": answer.get("ok"), "why": answer.get("why")})
            return "moved", answer
        log_line(self.home, {"step": "refused", "frame": str(kind)[:40]})
        return "refused", {"why": f"an agent takes {' and '.join(TO_AGENT)} frames only, not {str(kind)[:40]!r}"}

    def session(self, connection) -> None:
        """One connection: hello, then frames in, answers and reports out, until it ends."""
        connection.send("hello", "", json.dumps({"machine": self.machine(), "load": self.load()}).encode())
        last = 0.0
        while not self.stopping.is_set():
            if time.monotonic() - last >= REPORT:
                connection.send("report", "", json.dumps({"load": self.load(), "t": time.time()}).encode())
                last = time.monotonic()
            try:
                header, body = connection.recv(timeout=REPORT)
            except (TimeoutError, socket.timeout):
                return
            kind, answer = self.handle(header, body)
            connection.send(kind, str(header.get("id") or ""), json.dumps(answer, default=str).encode())
            if kind == "refused":
                connection.close()
                return

    def run(self) -> None:
        """Connect and serve until stopped, connecting again after a pause when the link breaks."""
        failures = 0
        while not self.stopping.is_set():
            try:
                connection = self._connect((self.address, self.port), IDENTITY + self.name, self.key,
                                           max_body=MAX_BODY)
                failures = 0
                self.log(f"[agent] connected to the main machine at {self.address}:{self.port}")
                self.session(connection)
            except (OSError, ConnectionError, ValueError) as error:
                failures += 1
                self.log(f"[agent] the link to {self.address}:{self.port}: {error}")
            self.stopping.wait(min(60.0, 2.0 * 2 ** min(failures, 5)))


# ------------------------------------------------------------------ the manager's side of the link
class Door:
    """The manager's end of the agents' links: who is connected, their reports (``agents/NAME.json``),
    the plan's assignments sent as it changes, their answers logged and recorded, and a move's steps
    asked of one of them (``ask``)."""

    def __init__(self, home: Path, record: Callable[[str, Dict[str, object]], str], log: Callable[[str], None] = print):
        self.home = Path(home)
        self.record = record
        self.log = log
        self.connections: Dict[str, object] = {}
        self.sent: Dict[str, str] = {}
        self.waiting: Dict[str, Tuple[threading.Event, list]] = {}
        self._lock = threading.Lock()
        self.stopping = threading.Event()

    def _status(self, name: str, **changes) -> None:
        """Keep what is known of agent ``name`` (``agents/NAME.json``, owner-only) for ``./hbp status --json``."""
        file = self.home / "agents" / f"{name}.json"
        try:
            known = json.loads(file.read_text())
        except (OSError, ValueError):
            known = {}
        known.update(changes)
        _private(file, json.dumps(known, default=str).encode())

    def assignment_for(self, name: str) -> Optional[Dict[str, object]]:
        """``name``'s part of the saved plan, with the plan, as an ``assign`` frame's body; None without a plan."""
        plan = P.load(self.home)
        if not plan:
            return None
        return {"assignment": P.assignment(plan, name), "plan": plan, "seq": plan.get("written")}

    def push(self) -> None:
        """Send each connected agent its part of the plan where it changed since it was last sent."""
        for name, connection in list(self.connections.items()):
            body = self.assignment_for(name)
            if body is None:
                continue
            text = json.dumps(body["assignment"], sort_keys=True)
            if self.sent.get(name) == text:
                continue
            try:
                connection.send("assign", f"assign-{time.time():.0f}", json.dumps(body).encode())
                self.sent[name] = text
            except (OSError, ConnectionError):
                continue

    def ask(self, name: str, step: str, data: Dict[str, object], body: bytes = b"",
            timeout: float = 3600.0) -> Dict[str, object]:
        """One step of a move, asked of agent ``name``; its answer (``{"ok": False, "why"}`` when it is not
        connected, or does not answer within ``timeout``)."""
        connection = self.connections.get(name)
        if connection is None:
            return {"ok": False, "why": f"{name}'s agent is not connected (./hbp up on it starts it)"}
        ident = f"move-{os.urandom(6).hex()}"
        event, box = threading.Event(), []
        with self._lock:
            self.waiting[ident] = (event, box)
        try:
            if step == "receive":
                connection.send("move", ident, body, step=step, data=json.dumps(data, default=str))
            else:
                connection.send("move", ident, json.dumps(data, default=str).encode(), step=step)
        except (OSError, ConnectionError) as error:
            return {"ok": False, "why": f"the link to {name} broke: {error}"}
        if not event.wait(timeout):
            return {"ok": False, "why": f"{name} did not answer {step} within {timeout:.0f} s"}
        return box[0] if box else {"ok": False, "why": "no answer"}

    def serve_connection(self, connection, identity: str) -> None:
        """One agent's link: its hello, its assignment, then its frames until it ends."""
        name = identity[len(IDENTITY):]
        try:
            header, body = connection.recv(timeout=60)
            if header.get("type") != "hello":
                connection.close()
                return
            hello = json.loads(body or b"{}")
            with self._lock:
                old = self.connections.get(name)
                self.connections[name] = connection
                self.sent.pop(name, None)
            if old is not None:
                old.close()
            self._status(name, connected=True, t=time.time(), load=hello.get("load") or {},
                         machine=hello.get("machine") or {})
            self.log(f"[console] {name}'s agent connected from {connection.peer}")
            self.push()
            while not self.stopping.is_set():
                header, body = connection.recv(timeout=4 * REPORT)
                kind = header.get("type")
                if kind == "report":
                    self._status(name, connected=True, t=time.time(), load=json.loads(body or b"{}").get("load") or {})
                elif kind == "applied":
                    said = json.loads(body or b"{}")
                    fields = {k: said.get(k) for k in ("seq", "ok", "problems", "changed", "code")}
                    self._status(name, applied=fields, t=time.time())
                    why = self.record("applied", {"machine": name, **fields})
                    self.log(f"[console] {name} {'applied' if fields.get('ok') else 'refused'} its part of the plan"
                             + ("" if not why else f" (not in the record: {why})"))
                elif kind in ("moved", "refused") and header.get("id") in self.waiting:
                    with self._lock:
                        event, box = self.waiting.pop(str(header["id"]))
                    said = json.loads(body or b"{}")
                    box.append(said if kind == "moved" else {"ok": False, "why": said.get("why", "refused")})
                    event.set()
                else:
                    break
        except (OSError, ConnectionError, ValueError, TimeoutError):
            pass
        finally:
            with self._lock:
                if self.connections.get(name) is connection:
                    del self.connections[name]
                    self._status(name, connected=False)
            connection.close()

    def serve(self, port: int = DOOR, host: str = "127.0.0.1") -> threading.Thread:
        """Listen on ``host``:``port`` (the loopback: the door passes the home network's to it) and serve
        each agent that completes the handshake with its own key; and send the plan as it changes."""
        from ..distributed.transport import accept

        listener = socket.create_server((host, port))
        listener.settimeout(1.0)
        self.port = listener.getsockname()[1]
        keys = lookup(self.home)

        def loop():
            while not self.stopping.is_set():
                try:
                    raw, _ = listener.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break

                def handshake(raw=raw):
                    try:
                        connection, identity = accept(raw, keys, max_body=MAX_BODY)
                    except (OSError, ssl.SSLError, ValueError):
                        return
                    self.serve_connection(connection, identity)
                threading.Thread(target=handshake, daemon=True).start()
            listener.close()

        def watch():
            seen = None
            while not self.stopping.wait(2.0):
                try:
                    stamp = P.path(self.home).stat().st_mtime
                except OSError:
                    continue
                if stamp != seen:
                    seen = stamp
                    self.push()

        threading.Thread(target=watch, daemon=True).start()
        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        return thread
