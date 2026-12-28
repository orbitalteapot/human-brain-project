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
  receive, land, verify, swap, start, running, discard), and of a handover of the main role to it
  (``handover.py``: prepare, settings_receive, settings_verify, settings_apply), each a fixed
  operation on this machine's own volumes and settings, never anything else.
* ``main``: the main machine is now another one (a handover): its name, its address on the home
  network, its agents' port, the handover's id; nothing else. The agent connects there with its own
  key, and only once that handshake completes does it keep the address and follow it
  (``rediscover.follow``). Where its link is down it listens for the main machine's announcements
  (``rediscover.py``), signed under its own key, and does the same.

It runs no command it is sent and loads no code it is sent: a frame of any other type is refused
and the connection closed. It reports this machine's load and its containers' health every
``REPORT`` seconds, which the console shows.

**A part its machine was not set up for** (a GPU host on a machine joined for another role, or none):
the agent sets the host up itself as a fixed operation (``./hbp setup gpu --yes --no-build --hosts H``)
where its card can run the part (``placement.refusal``), and a host that reaches the life's coordinator
takes the device code the main machine sends with the assignment, over this same link, into its
settings (never on a command line, never in a log).

**Its computer's gateway** (``gateway_step``): where the plan gives this machine the gateway, the main
machine sends with the assignment the gateway's pairing (``GATEWAY_FIELDS``: the key's identity and its
32 bytes, the Spark's addresses it is to answer alone, the code writer's settings, and the owner's API key
for it where the main machine holds one); the agent checks each field and writes them into this machine's
settings, owner-only (``gateway.key``, ``code-writer.key``, hbp.json's ``gateway``), and ``./hbp up``
starts the gateway (``./hbp`` runs it where the plan says). Where the plan puts the gateway on another
machine and this one holds its key, the agent removes the key and the API key's copy, and ``./hbp up``
stops it here. The main machine makes a new key whenever the gateway goes to another machine, so the old
one's stops working. Nothing of it is logged. **The household's models** placed here are fetched like a
GPU host's (``./hbp fetch --missing``: their model made from its maker's files, checked). **The visitors
file** (``./hbp visitors`` on the main machine) comes with the world's part and is written into this
machine's settings, where ``./hbp up`` gives it to the world.

**The link** is the device link's (``brain/distributed/transport.py``): TLS 1.3 with a pre-shared
key, framed, every body checked by its SHA-256. Its key is the agent's own (32 random bytes, made
by the owner's ``./hbp agent pair`` on the main machine, ``~/.config/hbp/agents/NAME.key`` there
and ``~/.config/hbp/agent/key`` here, owner-only), never the life's: the manager, the owner's
process, is the other end, not the life's coordinator, so nothing the life runs can send an
assignment, read one, or stand in for either side. The door on the main machine passes the
link's port (``PORT``) from the home network to the manager on its loopback (``DOOR``).
TLS-PSK needs Python 3.13 or newer (``psk_python``); on a machine whose own Python is older (Ubuntu
24.04's 3.12), the link's TLS runs in a small container of the image this machine already has, its
Python 3.13 (``link.py``), and the agent and the manager stay the owner's own processes, as they are.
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
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .. import placement as P

#: The link's port on the main machine's door (home network), and the manager's on its loopback.
PORT, DOOR = 47477, 47478
CODE_PREFIX = "hbpagent1."
IDENTITY = "agent:"
#: Frames an agent takes, and frames it sends.
TO_AGENT = ("assign", "move", "main")
TO_MAIN = ("hello", "report", "applied", "moved", "noted", "refused")
#: What this agent can do beyond an assignment and a move (said in its hello): take the main role, follow
#: the main machine, set a host up it was not set up for, take or give up its computer's gateway, take the
#: world's visitors file.
CAN = ("handover", "main", "setup", "gateway", "visitors")
REPORT = 30.0
#: The largest frame on the link: a piece of a moved volume and its header.
MAX_BODY = 32 << 20


# ------------------------------------------------------------------ keys and codes
def psk_here() -> bool:
    """Whether this Python's ``ssl`` does TLS with a pre-shared key (3.13 or newer, with OpenSSL's PSK)."""
    return bool(getattr(ssl, "HAS_PSK", False) and hasattr(ssl.SSLContext, "set_psk_client_callback"))


def psk_python() -> str:
    """A Python on this machine whose ``ssl`` does TLS with a pre-shared key (3.13 or newer):
    this one, else ``python3.14`` or ``python3.13`` on the path; "" when there is none (the link's TLS
    then runs in the image's Python: ``link.py``)."""
    if psk_here():
        return sys.executable
    for name in ("python3.14", "python3.13"):
        found = shutil.which(name)
        if found:
            return found
    return ""


def _private(path: Path, data: bytes) -> Path:
    """Write ``data`` to ``path``, the owner's alone (0600, its folder 0700), never through a link, and whole: a
    new file moved into place, so a reader (``./hbp status``, the console) never finds it half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.new")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)                  # a link at ``path`` is replaced, never followed
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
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
    what the life lived never arrives by an assignment. A GPU host it was not set up for is no reason (the
    agent sets it up: ``apply``), where its card can run it."""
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
    return problems


#: The GPU hosts that reach the life's coordinator with this machine's device code, by part: the setting
#: of hbp.json that holds it (``gpu.features_join``, ``gpu.teacher_join``).
JOINED = {"senses": "features", "teacher": "teacher"}
#: The gateway's pairing as the main machine sends it with the part (``gateway_step``), and nothing else; the
#: code writer's settings it may carry; the files it is written into (hbp's GATEWAY_KEY, CODE_WRITER_KEY).
GATEWAY_FIELDS = ("identity", "key", "from", "writer", "writer_key")
WRITER_FIELDS = {"enabled": bool, "model": str, "requests": int, "input_tokens": int, "output_tokens": int,
                 "price_in": float, "price_out": float}
GATEWAY_FILE, WRITER_KEY_FILE = "gateway.key", "code-writer.key"
#: The largest visitors file the main machine sends with the world's part.
MAX_VISITORS = 1 << 20


def gateway_problem(handoff: object) -> str:
    """Why a gateway's pairing sent with the part is not one to write ("" when it is): its fields
    (``GATEWAY_FIELDS``) and nothing else, an identity, a 32-byte key, one to eight home addresses, the code
    writer's settings of their kinds, an API key of one line."""
    import ipaddress

    if not isinstance(handoff, dict) or not set(handoff) <= set(GATEWAY_FIELDS):
        return "a gateway's pairing holds its key, the Spark's addresses and the code writer's settings, nothing else"
    identity, key = handoff.get("identity"), handoff.get("key")
    if not isinstance(identity, str) or not 0 < len(identity) <= 64 or not identity.isprintable():
        return "the gateway key's identity is not one"
    try:
        if not isinstance(key, str) or len(bytes.fromhex(key)) != 32:
            raise ValueError
    except ValueError:
        return "the gateway's key is not 32 bytes"
    addresses = handoff.get("from")
    if not isinstance(addresses, list) or not 0 < len(addresses) <= 8:
        return "the gateway answers one to eight of the Spark's addresses"
    for address in addresses:
        try:
            ipaddress.ip_address(str(address))
        except ValueError:
            return f"{str(address)[:40]!r} is not an address"
    writer = handoff.get("writer") or {}
    if not isinstance(writer, dict) or not set(writer) <= set(WRITER_FIELDS):
        return "the code writer's settings are its model, its budget and its prices"
    for name, value in writer.items():
        kind = WRITER_FIELDS[name]
        if value is not None and not (isinstance(value, kind) or (kind is float and isinstance(value, int))) or \
                (isinstance(value, bool) and kind is not bool):
            return f"the code writer's {name} is not a {kind.__name__}"
    api = handoff.get("writer_key")
    if api is not None and (not isinstance(api, str) or not 20 <= len(api) <= 1024 or
                            any(c.isspace() or not c.isprintable() for c in api)):
        return "the code writer's API key is not one line"
    return ""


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

    def _settings(self) -> Dict[str, object]:
        """hbp.json as it is now ({} without one)."""
        try:
            value = json.loads((self.home / "hbp.json").read_text())
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    def roles(self) -> List[str]:
        """What this machine is set up for (hbp.json's roles, ``all`` spelled out)."""
        roles = self._settings().get("roles") or []
        return sorted({r for role in roles for r in (("spark", "world", "gpu", "gateway") if role == "all" else (role,))})

    def joins(self) -> List[str]:
        """The GPU hosts here that hold a device code for the life's coordinator (``features``, ``teacher``)."""
        gpu = self._settings().get("gpu") or {}
        return [host for host in ("features", "teacher") if str(gpu.get(f"{host}_join") or "").strip()]

    def set_hosts(self, hosts: str) -> bool:
        """Its GPU hosts set to ``hosts`` in hbp.json; whether they changed."""
        file = self.home / "hbp.json"
        cfg = json.loads(file.read_text())
        if ((cfg.get("gpu") or {}).get("hosts") or "") == hosts:
            return False
        cfg.setdefault("gpu", {})["hosts"] = hosts
        _private(file, (json.dumps(cfg, indent=1, sort_keys=True) + "\n").encode())
        return True

    def set_join(self, hosts: Sequence[str], code: str) -> List[str]:
        """The device code ``code`` (sent by the main machine with the assignment) kept for each of ``hosts``
        that has none yet (``gpu.HOST_join``), owner-only; the hosts that took it. Never logged."""
        from ..distributed.devices import JoinCode

        JoinCode.decode(code)                              # a code, whole, or ValueError
        file = self.home / "hbp.json"
        cfg = json.loads(file.read_text())
        gpu = cfg.setdefault("gpu", {})
        taken = [h for h in hosts if not str(gpu.get(f"{h}_join") or "").strip()]
        for host in taken:
            gpu[f"{host}_join"] = code.strip()
        if taken:
            _private(file, (json.dumps(cfg, indent=1, sort_keys=True) + "\n").encode())
        return taken

    def gateway_identity(self) -> str:
        """The identity of the gateway key this machine holds ("" for none)."""
        try:
            return str(json.loads((self.home / GATEWAY_FILE).read_text()).get("identity") or "")
        except (OSError, ValueError, AttributeError):
            return ""

    def set_gateway(self, handoff: Dict[str, object]) -> List[str]:
        """The gateway's pairing (``gateway_problem`` checked it) written into this machine's settings,
        owner-only: its key (``gateway.key``), the Spark's addresses it answers alone and the code writer's
        settings (hbp.json's ``gateway``), the owner's API key for it where one was sent. What changed, in
        words (never a key)."""
        changed = []
        key = {"identity": str(handoff["identity"]), "key": str(handoff["key"])}
        try:
            held = json.loads((self.home / GATEWAY_FILE).read_text())
        except (OSError, ValueError):
            held = {}
        if {k: held.get(k) for k in key} != key:
            _private(self.home / GATEWAY_FILE, (json.dumps(key) + "\n").encode())
            changed.append("its computer's gateway: paired with the main machine (a new key)")
        cfg = self._settings()
        gateway = cfg.setdefault("gateway", {})
        addresses = [str(a) for a in handoff["from"]]
        writer = {k: v for k, v in dict(handoff.get("writer") or {}).items() if v is not None}
        before = json.dumps(gateway, sort_keys=True)
        gateway["from"] = addresses
        gateway["code_writer"] = {**dict(gateway.get("code_writer") or {}), **writer}
        if json.dumps(gateway, sort_keys=True) != before:
            _private(self.home / "hbp.json", (json.dumps(cfg, indent=1, sort_keys=True) + "\n").encode())
            changed.append(f"its computer's gateway answers {', '.join(addresses)} alone; the code writer's settings "
                           f"as the main machine keeps them")
        api = handoff.get("writer_key")
        if isinstance(api, str):
            try:
                same = (self.home / WRITER_KEY_FILE).read_text().strip() == api
            except OSError:
                same = False
            if not same:
                _private(self.home / WRITER_KEY_FILE, (api + "\n").encode())
                changed.append("the code writer's API key: its copy from the main machine (owner-only)")
        return changed

    def drop_gateway(self) -> List[str]:
        """Its computer's gateway no longer here (the plan put it on another machine): its key and the API
        key's copy removed, the addresses it answered forgotten. What changed, in words."""
        gone = [name for name in (GATEWAY_FILE, WRITER_KEY_FILE) if (self.home / name).exists()]
        for name in gone:
            (self.home / name).unlink()
        cfg = self._settings()
        if (cfg.get("gateway") or {}).get("from"):
            cfg["gateway"]["from"] = []
            _private(self.home / "hbp.json", (json.dumps(cfg, indent=1, sort_keys=True) + "\n").encode())
        return [f"its computer's gateway: stopped here (another machine runs it now); removed {', '.join(gone)}"] \
            if gone else []

    def visitors_digest(self) -> str:
        """The SHA-256 of the visitors file in this machine's settings ("" for none)."""
        try:
            return hashlib.sha256((self.home / "visitors.json").read_bytes()).hexdigest()
        except OSError:
            return ""

    def set_visitors(self, text: str) -> bool:
        """The world's visitors file as the main machine wrote it (``./hbp visitors``), into this machine's
        settings, where ``./hbp up`` gives it to the world; whether it changed. JSON of at most
        ``MAX_VISITORS`` bytes, or ValueError."""
        data = text.encode("utf-8")
        if len(data) > MAX_VISITORS or not isinstance(json.loads(text), (dict, list)):
            raise ValueError("not a visitors file")
        if self.visitors_digest() == hashlib.sha256(data).hexdigest():
            return False
        _private(self.home / "visitors.json", data)
        os.chmod(self.home / "visitors.json", 0o644)
        return True

    def setup_gpu(self, hosts: Sequence[str]) -> Tuple[int, List[str]]:
        """This machine set up for GPU hosts, where it was not (``./hbp setup gpu --yes --no-build --hosts``:
        its card's plan, as it probes itself; nothing secret on the command line); exit status and lines."""
        return self._hbp(["setup", "gpu", "--yes", "--no-build", "--hosts", ",".join(hosts) or "none"], 600)

    def keep_backup(self, backup: Optional[Dict[str, object]]) -> bool:
        """The main machine's nightly backup setting for this machine's own world (``backup_for``: the same backup
        machine, a folder of its own there), kept in hbp.json's ``backup`` (owner-only) where this machine is set
        up for the world; ``None``: the main machine backs up nothing, so neither does it. Checked first (a
        ``USER@HOST:PATH``, a port, a time, a count); whether it changed (``./hbp up`` then applies it)."""
        import re

        from ..backup import parse_target

        if "world" not in self.roles():
            return False
        want = {"to": ""}
        if isinstance(backup, dict) and backup.get("to"):
            port, at, keep = backup.get("port", 22), str(backup.get("at") or "05:20"), backup.get("keep", 30)
            try:
                parse_target(str(backup["to"]))
            except ValueError:
                return False
            if not (isinstance(port, int) and 0 < port < 65536 and isinstance(keep, int) and 0 < keep <= 3650
                    and re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", at)):
                return False
            want = {"to": str(backup["to"]), "port": port, "at": at, "keep": keep}
        file = self.home / "hbp.json"
        cfg = json.loads(file.read_text())
        now = cfg.get("backup") if isinstance(cfg.get("backup"), dict) else {}
        if all(now.get(k) == v for k, v in want.items()):
            return False
        cfg["backup"] = dict(now, **want)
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

    def follow(self, address: str, port: int, name: str = "", ident: str = "") -> List[str]:
        """This machine follows the main machine to ``address`` (``rediscover.follow``), and ``./hbp up`` when
        its settings changed (its GPU hosts reach the life's coordinator there); what changed, in words."""
        from . import rediscover

        changed = rediscover.follow(self.home, address, port, name, ident)
        if len(changed) > 1 and (self.home / "hbp.json").exists():
            code, _ = self.up()
            changed.append("./hbp up: " + ("done" if code == 0 else f"ended with {code}"))
        return changed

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


def backup_for(home: Path, name: str) -> Optional[Dict[str, object]]:
    """On the main machine: its nightly backup setting for machine ``name``'s own world (an assignment carries it):
    the same backup machine, a folder of its own there (``PATH/machine-NAME``), its time and its nights; None where
    the main machine backs up nothing."""
    try:
        cfg = json.loads((Path(home) / "hbp.json").read_text())
    except (OSError, ValueError):
        return None
    backup = cfg.get("backup") if isinstance(cfg.get("backup"), dict) else {}
    to = str(backup.get("to") or "").strip().rstrip("/")
    if not to or not P.NAME.match(name):
        return None
    return {"to": f"{to}/machine-{name}", "port": int(backup.get("port") or 22), "at": str(backup.get("at") or "05:20"),
            "keep": int(backup.get("keep") or 30)}


def backup_report(home: Path) -> Dict[str, object]:
    """What this machine says of its own world's nightly backup (its hello and reports, for the console's Data):
    where, when, its last good night and last try, and its key's public half (for the line that lets it in on the
    backup machine); {} where it backs up nothing."""
    try:
        cfg = json.loads((Path(home) / "hbp.json").read_text())
    except (OSError, ValueError):
        return {}
    backup = cfg.get("backup") if isinstance(cfg.get("backup"), dict) else {}
    roles = cfg.get("roles") or []
    if not backup.get("to") or not ({"world", "all"} & set(roles)) or "spark" in roles or "all" in roles:
        return {}
    try:
        status = json.loads((Path(home) / "backup" / "status.json").read_text())
    except (OSError, ValueError):
        status = {}
    public = Path(home) / "backup" / "key.pub"
    return {"to": backup.get("to"), "at": backup.get("at"), "keep": backup.get("keep"),
            "last_good": status.get("last_good"), "last_try": status.get("last_try"),
            "public": public.read_text().strip()[:400] if public.is_file() else ""}


def gateway_step(assignment: Dict[str, object], plan: Dict[str, object], here: Here,
                 handoff: Optional[Dict[str, object]]) -> Tuple[List[str], List[str], str]:
    """The gateway's part of an assignment (the module docstring): its pairing written where the plan gives
    this machine the gateway and the main machine sent it; its key removed where the plan gives it to
    another. (what changed, what waits, why it was refused: "" when it was not)."""
    parts = assignment.get("roles") or {}
    planned = (P.entries(plan).get("gateway") or {}).get("machine")
    if "gateway" in parts:
        if handoff:
            why = gateway_problem(handoff)
            if why:
                return [], [], f"the gateway's pairing the main machine sent does not read: {why}"
            return here.set_gateway(handoff), [], ""
        if not here.gateway_identity():
            return [], [f"{P.WORDS['gateway']}: no key from the main machine yet (it sends it with the part)"], ""
        return [], [], ""
    if planned and planned != assignment.get("machine") and here.gateway_identity():
        return here.drop_gateway(), [], ""
    return [], [], ""


def apply(assignment: Dict[str, object], plan: Dict[str, object], machine: Dict[str, object], here: Here,
          join: str = "", backup: Optional[Dict[str, object]] = None, gateway: Optional[Dict[str, object]] = None,
          visitors: str = "") -> Dict[str, object]:
    """An assignment, checked (``check``) and only then applied whole: a GPU host this machine was not set up
    for set up (``Here.setup_gpu``) and the device code ``join`` the main machine sent kept for the hosts
    that reach the coordinator and have none (``Here.set_join``); the plan's copy and the card overlay, the
    GPU hosts, the models they serve where any is missing (``./hbp fetch --missing``: a part placed from
    the console never starts without its model), ``./hbp up``.
    ``{"ok", "problems", "changed", "code", "lines", "waiting"}`` (``waiting``: a host that reaches the life's
    coordinator and has no device code yet, neither kept here nor sent: it does not start until one comes);
    logged (never the code). ``backup``: the nightly backup's setting for this machine's own world
    (``Here.keep_backup``); ``gateway``: the gateway's pairing the main machine sent (``gateway_step``);
    ``visitors``: the world's visitors file it sent with the world's part."""
    problems = check(assignment, machine, here.roles())
    if problems or P.check(plan):
        out = {"ok": False, "problems": problems or P.check(plan), "changed": [], "code": None, "lines": []}
        log_line(here.home, {"step": "refused", "assignment": assignment, "problems": out["problems"]})
        return out
    changed = []
    parts = assignment.get("roles") or {}
    hosts = [P.HOSTS[r] for r in P.PARTS if r in parts and r in P.HOSTS]
    if hosts and "gpu" not in here.roles():
        code, lines = here.setup_gpu(hosts)
        if code or "gpu" not in here.roles():
            out = {"ok": False, "problems": [f"this machine could not be set up for {', '.join(hosts)} (./hbp setup "
                                             f"gpu ended with {code}): {(lines or [''])[-1]}"],
                   "changed": changed, "code": code, "lines": lines}
            log_line(here.home, {"step": "not set up", "assignment": assignment, "code": code})
            return out
        changed.append(f"set up for {', '.join(hosts)} (./hbp setup gpu)")
    wanted = [JOINED[r] for r in parts if r in JOINED]
    if join and wanted:
        try:
            taken = here.set_join(wanted, join)
        except ValueError:
            taken = []
            out = {"ok": False, "problems": ["the device code the main machine sent does not read"], "changed": changed,
                   "code": None, "lines": []}
            log_line(here.home, {"step": "refused", "assignment": assignment, "problems": out["problems"]})
            return out
        if taken:
            changed.append(f"its device code for {', '.join(taken)} (from the main machine)")
    done, held_back, why = gateway_step(assignment, plan, here, gateway)
    if why:
        out = {"ok": False, "problems": [why], "changed": changed, "code": None, "lines": []}
        log_line(here.home, {"step": "refused", "assignment": assignment, "problems": out["problems"]})
        return out
    changed += done
    if visitors and "world" in parts:
        try:
            if here.set_visitors(visitors):
                changed.append("the world's visitors file, as the main machine wrote it")
        except ValueError:
            out = {"ok": False, "problems": ["the visitors file the main machine sent does not read"],
                   "changed": changed, "code": None, "lines": []}
            log_line(here.home, {"step": "refused", "assignment": assignment, "problems": out["problems"]})
            return out
    here.keep_plan(plan, str(machine["name"]))
    if here.keep_backup(backup):
        changed.append("its world's nightly backup: " + (str((backup or {}).get("to")) if backup else "off"))
    if "gpu" in here.roles() and here.set_hosts(hosts_of(assignment)):
        changed.append(f"gpu.hosts: {hosts_of(assignment) or 'the plan'}")
    if ("gpu" in here.roles() and not hosts_of(assignment)) or "people" in parts:
        code, lines = here.fetch()
        if code:
            out = {"ok": False, "problems": [f"the models its parts serve could not be fetched (./hbp fetch --missing "
                                             f"ended with {code}): this machine needs the internet once for them"],
                   "changed": changed, "code": code, "lines": lines}
            log_line(here.home, {"step": "not fetched", "assignment": assignment, "code": code})
            return out
    code, lines = here.up()
    held = here.joins()
    waiting = [f"{P.WORDS[r]}: no device code here for the life's coordinator yet (the main machine sends it with the "
               f"part)" for r in parts if r in JOINED and JOINED[r] not in held] + held_back
    out = {"ok": code == 0, "problems": [] if code == 0 else [f"./hbp up ended with {code}"], "changed": changed,
           "code": code, "lines": lines, **({"waiting": waiting} if waiting else {})}
    log_line(here.home, {"step": "applied", "assignment": assignment, "ok": out["ok"], "changed": changed, "code": code,
                         **({"waiting": waiting} if waiting else {})})
    return out


# ------------------------------------------------------------------ the agent's side of the link
class Agent:
    """The agent's loop: connect, say hello, take ``assign``, ``move`` and ``main`` frames (nothing else),
    report; where the link is down, listen for the main machine's announcements (``rediscover.py``).
    ``machine``: this machine as fit's form of it; ``landing``: the move steps' handler (or None);
    ``listen``: makes the announcements' listener for a ``rediscover.Hearing`` (tests give their own port);
    ``backoff``: the shortest and longest pause after a failed link, in seconds."""

    def __init__(self, home: Path, here: Here, machine: Callable[[], Dict[str, object]],
                 load: Callable[[], Dict[str, object]], landing=None, connect=None, log: Callable[[str], None] = print,
                 listen: Optional[Callable[[object], object]] = None, backoff: Tuple[float, float] = (2.0, 60.0)):
        settings = json.loads((Path(home) / "agent" / "agent.json").read_text())
        self.home, self.here, self.machine, self.load = Path(home), here, machine, load
        self.name, self.address, self.port = settings["name"], settings["address"], int(settings["port"])
        self.key = (Path(home) / "agent" / "key").read_bytes()
        self.landing = landing
        self.log = log
        self.stopping = threading.Event()
        if connect is None and not psk_here():
            from . import link

            # This Python has no TLS with a pre-shared key: the link's relay (link.py) holds it, with this
            # machine's own key, in a container of the image.
            connect = lambda target, identity, key, max_body: link.connect_through(self.home, target, max_body)  # noqa: E731
        if connect is None:
            from ..distributed.transport import connect as connect_
            connect = connect_
        self._connect = connect
        #: Where the main machine said, or was heard to say, it is now: tried before the address kept, and
        #: kept only once the handshake there completes. ``told``: its name and the handover's id.
        self.pending: Optional[Tuple[str, int]] = None
        self.told: Dict[str, str] = {}
        self._tries = 0
        self._listen = listen
        self._listener = None
        self.backoff = backoff

    def handle(self, header: Dict[str, object], body: bytes) -> Tuple[str, Dict[str, object]]:
        """One frame from the manager: an ``assign`` applied, a ``move`` step done, a ``main`` noted (the main
        machine's new address, tried next); anything else refused. Returns the answer's type and its fields
        (sent as a JSON body). A move's step names itself in the header; its data is the body (JSON), but for
        a piece of a volume or of the settings (``receive``, ``settings_receive``), whose body is the piece."""
        kind = header.get("type")
        if kind == "assign":
            try:
                data = json.loads(body or b"{}")
            except ValueError:
                return "applied", {"ok": False, "problems": ["not JSON"]}
            join = data.get("join") if isinstance(data.get("join"), str) else ""
            backup = data.get("backup") if isinstance(data.get("backup"), dict) else None
            visitors = data.get("visitors") if isinstance(data.get("visitors"), str) else ""
            gateway = data.get("gateway") if isinstance(data.get("gateway"), dict) else None
            result = apply(dict(data.get("assignment") or {}), dict(data.get("plan") or {}), self.machine(), self.here,
                           join=join, backup=backup, gateway=gateway, visitors=visitors)
            return "applied", {"seq": data.get("seq"), **result, "joins": self.here.joins(),
                               "gateway": self.here.gateway_identity(), "visitors": self.here.visitors_digest()}
        if kind == "move" and self.landing is not None:
            step = str(header.get("step") or "")
            pieces = step in ("receive", "settings_receive")
            try:
                data = json.loads(header.get("data") or "{}") if pieces else json.loads(body or b"{}")
            except ValueError:
                return "moved", {"ok": False, "why": "not JSON"}
            answer = self.landing.step(step, data, body if pieces else b"")
            log_line(self.home, {"step": f"move {step}", "ok": answer.get("ok"), "why": answer.get("why")})
            return "moved", answer
        if kind == "main":
            try:
                said = json.loads(body or b"{}")
            except ValueError:
                said = None
            why = main_problem(said)
            log_line(self.home, {"step": "told", "ok": not why, "why": why,
                                 **({} if why else {"main": said["name"], "address": said["address"]})})
            if why:
                return "noted", {"ok": False, "why": why}
            self.pending = (str(said["address"]), int(said["port"]))
            self.told = {"name": str(said["name"]), "id": str(said.get("id") or "")}
            self._tries = 0
            return "noted", {"ok": True}
        log_line(self.home, {"step": "refused", "frame": str(kind)[:40]})
        return "refused", {"why": f"an agent takes {', '.join(TO_AGENT)} frames only, not {str(kind)[:40]!r}"}

    def hello(self) -> Dict[str, object]:
        """What this machine says as it connects: itself, its load, what it can do, which hosts hold a device
        code, its own address on the home network (an announcement comes there too), and when it last
        followed the main machine."""
        from .rediscover import sender_toward

        try:
            settings = json.loads((self.home / "agent" / "agent.json").read_text())
        except (OSError, ValueError):
            settings = {}
        return {"machine": self.machine(), "load": self.load(), "can": list(CAN), "joins": self.here.joins(),
                "address": sender_toward(self.address), "followed": settings.get("followed") or {},
                "backup": backup_report(self.home), "gateway": self.here.gateway_identity(),
                "visitors": self.here.visitors_digest()}

    def session(self, connection) -> None:
        """One connection: hello, then frames in, answers and reports out, until it ends (or the main machine
        says it is elsewhere now: then at once, to go there)."""
        connection.send("hello", "", json.dumps(self.hello(), default=str).encode())
        last = 0.0
        while not self.stopping.is_set():
            if time.monotonic() - last >= REPORT:
                connection.send("report", "", json.dumps({"load": self.load(), "t": time.time(),
                                                          "backup": backup_report(self.home)}).encode())
                last = time.monotonic()
            try:
                header, body = connection.recv(timeout=REPORT)
            except (TimeoutError, socket.timeout):
                return
            kind, answer = self.handle(header, body)
            connection.send(kind, str(header.get("id") or ""), json.dumps(answer, default=str).encode())
            if kind == "refused" or (kind == "noted" and answer.get("ok")):
                connection.close()
                return
            if getattr(self.landing, "retiring", False):
                # A handover to this machine is done: the console's manager runs here now; the agent stops.
                log_line(self.home, {"step": "retired", "why": "this machine is the main one now"})
                self.stopping.set()
                self.landing.retire()
                connection.close()
                return

    def adopt(self, target: Tuple[str, int]) -> List[str]:
        """The handshake at ``target`` completed: the main machine is there. This machine keeps it and follows
        it (``Here.follow``); what changed, in words."""
        told = self.told if self.pending == target else {}
        changed = self.here.follow(target[0], target[1], told.get("name", ""), told.get("id", ""))
        self.address, self.port = target
        log_line(self.home, {"step": "followed", "to": f"{target[0]}:{target[1]}", "changed": changed})
        self.log(f"[agent] the main machine is at {target[0]}:{target[1]} now: " + "; ".join(changed))
        return changed

    def listen(self, seconds: float) -> None:
        """Wait ``seconds`` (the pause after a failed link), hearing the main machine's announcements meanwhile:
        one believed (``rediscover.Hearing``) that names another address is tried next."""
        from . import rediscover

        if self._listener is None:
            try:
                hearing = rediscover.Hearing(self.name, self.key)
                self._listener = (self._listen or rediscover.Listener)(hearing)
            except OSError as error:
                self.log(f"[agent] cannot hear the main machine's announcements here ({error})")
                self._listener = False
        if not self._listener:
            self.stopping.wait(seconds)
            return
        found = self._listener.wait(seconds)
        if found and found != (self.address, self.port) and found != self.pending:
            self.pending, self.told, self._tries = found, {}, 0
            self.log(f"[agent] heard the main machine at {found[0]}:{found[1]}")

    def run(self) -> None:
        """Connect and serve until stopped: where the main machine said, or was heard, it is now (``pending``),
        else where it was; after a failed link, listen for its announcements while waiting."""
        failures = 0
        while not self.stopping.is_set():
            target = self.pending or (self.address, self.port)
            try:
                connection = self._connect(target, IDENTITY + self.name, self.key, max_body=MAX_BODY)
            except (OSError, ConnectionError, ValueError) as error:
                failures += 1
                self.log(f"[agent] the link to {target[0]}:{target[1]}: {error}")
                if self.pending == target:
                    self._tries += 1
                    if self._tries >= 3:                  # not there: where it was, and listen again
                        self.pending, self.told, self._tries = None, {}, 0
                self.listen(min(self.backoff[1], self.backoff[0] * 2 ** min(failures, 5)))
                continue
            failures = 0
            if target != (self.address, self.port):
                self.adopt(target)
            self.pending, self.told, self._tries = None, {}, 0
            self.log(f"[agent] connected to the main machine at {target[0]}:{target[1]}")
            try:
                self.session(connection)
            except (OSError, ConnectionError, ValueError) as error:
                self.log(f"[agent] the link to {target[0]}:{target[1]}: {error}")
            if self.pending is None:
                self.stopping.wait(self.backoff[0])
        if self._listener:
            self._listener.close()


def _backup_of(said: object) -> Dict[str, object]:
    """An agent's word on its own world's nightly backup (``backup_report``), only its known fields, each short."""
    backup = said.get("backup") if isinstance(said, dict) else None
    if not isinstance(backup, dict):
        return {}
    out = {k: backup.get(k) for k in ("to", "at", "keep", "public") if isinstance(backup.get(k), (str, int))}
    out.update({k: backup[k] for k in ("last_good", "last_try") if isinstance(backup.get(k), dict)})
    return {k: (v[:400] if isinstance(v, str) else v) for k, v in out.items()}


def main_problem(said: object) -> str:
    """Why a ``main`` frame's body is not one to try (it is fixed: the main machine's ``name``, its
    ``address`` on the home network, its agents' ``port``, the handover's ``id``, nothing else); "" when it is."""
    from .rediscover import home_address

    if not isinstance(said, dict) or not set(said) <= {"name", "address", "port", "id"}:
        return "a main frame holds a name, an address, a port and an id, nothing else"
    if not P.NAME.match(str(said.get("name") or "")):
        return "the main machine's name is not a name"
    if not home_address(said.get("address")):
        return "the main machine's address is not one on the home network"
    port = said.get("port")
    if not isinstance(port, int) or isinstance(port, bool) or not 0 < port < 65536:
        return "the main machine's port is not a port"
    if not isinstance(said.get("id", ""), str) or len(str(said.get("id", ""))) > 80:
        return "the handover's id is not one"
    return ""


# ------------------------------------------------------------------ the manager's side of the link
class Door:
    """The manager's end of the agents' links: who is connected and what each said (``agents/NAME.json``),
    the plan's assignments sent as it changes (with a machine's device code where a part it is given needs
    one it does not hold: ``codes``; the gateway's pairing where it is given the gateway: ``gateway``; the
    world's visitors file where it is given the world and holds another: ``visitors``), their answers logged
    and recorded, a move's or a handover's steps asked of one of them (``ask``), the main machine's new
    address told (``tell``), and a link closed when its machine's key is gone (removed from the house)."""

    def __init__(self, home: Path, record: Callable[[str, Dict[str, object]], str], log: Callable[[str], None] = print,
                 codes: Optional[Callable[[str], str]] = None,
                 gateway: Optional[Callable[[str], Dict[str, object]]] = None,
                 visitors: Optional[Callable[[], str]] = None):
        self.home = Path(home)
        self.record = record
        self.log = log
        self.codes = codes
        self.gateway = gateway
        self.visitors = visitors
        self.connections: Dict[str, object] = {}
        self.hellos: Dict[str, Dict[str, object]] = {}
        self.sent: Dict[str, str] = {}
        self.waiting: Dict[str, Tuple[threading.Event, list]] = {}
        self._lock = threading.Lock()
        self.stopping = threading.Event()

    def _status(self, name: str, **changes) -> None:
        """Keep what is known of agent ``name`` (``agents/NAME.json``, owner-only) for ``./hbp status --json``;
        nothing for a machine whose key is gone (it was removed)."""
        if not key_path(self.home, name).exists():
            return
        file = self.home / "agents" / f"{name}.json"
        try:
            known = json.loads(file.read_text())
        except (OSError, ValueError):
            known = {}
        known.update(changes)
        _private(file, json.dumps(known, default=str).encode())

    def assignment_for(self, name: str) -> Optional[Dict[str, object]]:
        """``name``'s part of the saved plan, with the plan and the nightly backup's setting for its own world
        (``backup_for``), as an ``assign`` frame's body; None without a plan.
        Where a part it is given reaches the life's coordinator (``JOINED``) and its hello said it holds no
        device code for it, the code (``codes``) goes with it."""
        plan = P.load(self.home)
        if not plan:
            return None
        body: Dict[str, object] = {"assignment": P.assignment(plan, name), "plan": plan, "seq": plan.get("written"),
                                   "backup": backup_for(self.home, name)}
        said = self.hellos.get(name) or {}
        held = said.get("joins")
        wanted = [JOINED[r] for r in body["assignment"]["roles"] if r in JOINED]
        if self.codes is not None and wanted and isinstance(held, list) and not set(wanted) <= set(held):
            code = self.codes(name)
            if code:
                body["join"] = code
        if self.gateway is not None and "gateway" in body["assignment"]["roles"]:
            handoff = self.gateway(name)
            if handoff:
                body["gateway"] = handoff
        if self.visitors is not None and "world" in body["assignment"]["roles"]:
            text = self.visitors()
            if text and hashlib.sha256(text.encode("utf-8")).hexdigest() != said.get("visitors"):
                body["visitors"] = text
        return body

    @staticmethod
    def sent_as(body: Dict[str, object]) -> str:
        """What of an assign frame's body decides whether it is sent again: the assignment, the gateway's
        pairing's identity and its code writer's settings (never its key), the visitors file's digest and the
        nightly backup's setting for the machine's own world."""
        gateway = body.get("gateway") or {}
        return json.dumps({"assignment": body["assignment"], "gateway": [gateway.get("identity"), gateway.get("writer"),
                                                                          bool(gateway.get("writer_key"))],
                           "visitors": hashlib.sha256(str(body.get("visitors") or "").encode()).hexdigest(),
                           "backup": body.get("backup")},
                          sort_keys=True, default=str)

    def push(self) -> None:
        """Send each connected agent its part of the plan where it changed since it was last sent."""
        for name, connection in list(self.connections.items()):
            body = self.assignment_for(name)
            if body is None:
                continue
            text = self.sent_as(body)
            if self.sent.get(name) == text:
                continue
            try:
                connection.send("assign", f"assign-{time.time():.0f}", json.dumps(body).encode())
                self.sent[name] = text
            except (OSError, ConnectionError):
                continue

    def _ask(self, name: str, kind: str, body: bytes, fields: Dict[str, object], timeout: float) -> Dict[str, object]:
        """One frame of ``kind`` to agent ``name``, and its answer (``{"ok": False, "why"}`` when it is not
        connected, the link broke, or it did not answer within ``timeout``)."""
        connection = self.connections.get(name)
        if connection is None:
            return {"ok": False, "why": f"{name}'s agent is not connected (./hbp up on it starts it)"}
        ident = f"{kind}-{os.urandom(6).hex()}"
        event, box = threading.Event(), []
        with self._lock:
            self.waiting[ident] = (event, box)
        try:
            connection.send(kind, ident, body, **fields)
        except (OSError, ConnectionError) as error:
            return {"ok": False, "why": f"the link to {name} broke: {error}"}
        if not event.wait(timeout):
            return {"ok": False, "why": f"{name} did not answer {fields.get('step') or kind} within {timeout:.0f} s"}
        return box[0] if box else {"ok": False, "why": "no answer"}

    def ask(self, name: str, step: str, data: Dict[str, object], body: bytes = b"",
            timeout: float = 3600.0) -> Dict[str, object]:
        """One step of a move (or a handover) asked of agent ``name``; its answer (``{"ok": False, "why"}`` when
        it is not connected, or does not answer within ``timeout``). A piece of a tar travels as the body."""
        if step in ("receive", "settings_receive"):
            return self._ask(name, "move", body, {"step": step, "data": json.dumps(data, default=str)}, timeout)
        return self._ask(name, "move", json.dumps(data, default=str).encode(), {"step": step}, timeout)

    def tell(self, name: str, main: Dict[str, object], timeout: float = 60.0) -> Dict[str, object]:
        """Tell agent ``name`` the main machine is now ``main`` (its ``name``, ``address``, ``port``, ``id``:
        nothing else); its answer. It goes there with its own key, and keeps it once the handshake is done."""
        body = {k: main[k] for k in ("name", "address", "port", "id") if k in main}
        return self._ask(name, "main", json.dumps(body).encode(), {}, timeout)

    def forget(self, name: str) -> bool:
        """Close machine ``name``'s link (its key is gone: it was removed from the house); whether it was open."""
        with self._lock:
            connection = self.connections.pop(name, None)
            self.hellos.pop(name, None)
            self.sent.pop(name, None)
        if connection is not None:
            connection.close()
        if not key_path(self.home, name).exists():
            (self.home / "agents" / f"{name}.json").unlink(missing_ok=True)       # what it reported goes with it
        return connection is not None

    def close(self) -> None:
        """Stop for good: no new link, every link closed, nothing more kept of any (this machine handed the
        main role over: its machines are told, and go to the new main machine)."""
        self.stopping.set()
        with self._lock:
            connections, self.connections = list(self.connections.values()), {}
        for connection in connections:
            connection.close()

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
                self.hellos[name] = hello if isinstance(hello, dict) else {}
                self.sent.pop(name, None)
            if old is not None:
                old.close()
            from .rediscover import home_address

            address = str(hello.get("address") or "") if isinstance(hello, dict) else ""
            self._status(name, connected=True, t=time.time(), load=hello.get("load") or {},
                         machine=hello.get("machine") or {}, can=list(hello.get("can") or []),
                         followed=hello.get("followed") or {}, backup=_backup_of(hello),
                         **({"address": address} if home_address(address) else {}))
            self.log(f"[console] {name}'s agent connected from {connection.peer}")
            self.push()
            while not self.stopping.is_set():
                header, body = connection.recv(timeout=4 * REPORT)
                kind = header.get("type")
                if kind == "report":
                    said = json.loads(body or b"{}")
                    self._status(name, connected=True, t=time.time(), load=said.get("load") or {},
                                 backup=_backup_of(said))
                elif kind == "applied":
                    said = json.loads(body or b"{}")
                    fields = {k: said.get(k) for k in ("seq", "ok", "problems", "changed", "code", "waiting")
                              if k in said or k != "waiting"}
                    self._status(name, applied=fields, t=time.time())
                    if isinstance(said.get("joins"), list) and isinstance(self.hellos.get(name), dict):
                        self.hellos[name]["joins"] = said["joins"]        # a code it took: not sent again
                    if isinstance(self.hellos.get(name), dict):
                        for key in ("gateway", "visitors"):               # what it holds now
                            if isinstance(said.get(key), str):
                                self.hellos[name][key] = said[key]
                    why = self.record("applied", {"machine": name, **fields})
                    self.log(f"[console] {name} {'applied' if fields.get('ok') else 'refused'} its part of the plan"
                             + ("" if not why else f" (not in the record: {why})"))
                elif kind in ("moved", "noted", "refused") and header.get("id") in self.waiting:
                    with self._lock:
                        event, box = self.waiting.pop(str(header["id"]))
                    said = json.loads(body or b"{}")
                    box.append(said if kind != "refused" else {"ok": False, "why": said.get("why", "refused")})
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

    def serve_relayed(self) -> threading.Thread:
        """Where this machine's Python cannot do TLS with a pre-shared key: serve each agent whose handshake the
        link's relay completed with its own key (``link.serve_through``, the relay in a container of the image:
        ``link.py``); send the plan as it changes; close the link of a machine whose key is gone."""
        from . import link

        self._watch()
        return link.serve_through(self.home, lambda connection, identity: self.serve_connection(connection, identity),
                                  lookup(self.home), MAX_BODY, self.stopping)

    def serve(self, port: int = DOOR, host: str = "127.0.0.1") -> threading.Thread:
        """Listen on ``host``:``port`` (the loopback: the door passes the home network's to it) and serve
        each agent that completes the handshake with its own key; send the plan as it changes; close the
        link of a machine whose key is gone."""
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

        self._watch()
        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        return thread

    def _watch(self) -> None:
        """Every two seconds, until stopped: the plan sent where it changed, and the link of a machine whose key
        is gone closed."""
        def watch():
            seen = None
            while not self.stopping.wait(2.0):
                # The plan, the owner's settings (the code writer's) and the visitors file: a change sends again.
                stamps = []
                for path in (P.path(self.home), self.home / "hbp.json", self.home / "visitors.json"):
                    try:
                        stamps.append(path.stat().st_mtime)
                    except OSError:
                        stamps.append(None)
                stamp = tuple(stamps)
                if stamp != seen:
                    seen = stamp
                    self.push()          # first: a machine being removed is sent the empty part it is left with
                for name in list(self.connections):
                    if not key_path(self.home, name).exists():
                        self.forget(name)
                        self.log(f"[console] {name} was removed: its link is closed")

        threading.Thread(target=watch, daemon=True).start()
