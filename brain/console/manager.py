"""The console's manager: the one process that acts for the console's page, as the owner.

    ./hbp console serve        # what ./hbp up starts on the main machine (a systemd user unit)

The page (``brain/console/static``) runs nothing itself. This small service, under the owner's
own account (never the life's: it runs the owner's ``./hbp``, from the owner's checkout, which
the life cannot write), answers it with JSON:

* **what is** (GET, read-only): the machines and the parts on them (``./hbp status --json``),
  which brain fits (``./hbp fit --json``, with what-ifs), the growth plan (``./hbp grow
  --plan``), the last night (``brain/console/nights.py`` over the record, read-only), the
  backups, the disk and the trip, the record's state and the self-change gate's list;
* **what to do** (POST, two steps): ``propose`` an action of the fixed allow-list
  (``actions.py``: each a ``./hbp`` command with its arguments checked), shown with its command
  and, for a move, its preview (``preview.py``); then ``confirm`` it (its id, and the word to type
  where the page asks for one). It runs one at a time, as a job whose output the page follows.
  Every step goes to the console's log, and the decision and its outcome to the research record
  as the owner's (``record.py``).

**Who it answers** (docs/security-review.md, "The console and its manager"). It listens on
the loopback address only, so the one way in from the network is the door (nginx, port
``PORT`` on the home network), which hands it each client's own address in
``X-Forwarded-For``. Every request must come from the home network (``world/home_network.py``,
outside Docker's own networks, ``HBP_NOT_HOME``), name this machine by a home-network name in
``Host`` (``trusted_host``: no DNS rebinding) and, if a browser sends ``Origin``, come from
this page's own origin. Everything but the page's own three files (which hold no data) needs
``Authorization: Bearer <console token>``: ``~/.config/hbp/console-token``, the owner's alone
(0600), never given to any container, and not the page token the life's page knows (the life
holds a copy of that one; this one it never sees). A ``POST`` must be ``application/json`` of
at most ``MAX_BODY`` bytes, but a file an action takes (``/api/upload``: a recording of a voice, a photo of
a face), which is its own type, at most ``MAX_UPLOAD`` bytes, and checked as what it says it is. The page's own content security policy lets it load only its own
files, talk only to this service, and frame only the life's page (Talk, Mind).
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlsplit

from . import actions as A
from .. import placement as P
from . import preview as V
from . import views

REPO = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).with_name("static")
#: The door's port for the console on the home network, and the manager's own on loopback.
PORT = 8070
UPSTREAM = 47470
#: The life's page and the research page, on the same machine's door.
LIFE_PORT, RESEARCH_PORT = 8080, 8090
TOKEN_FILE = "console-token"
MAX_BODY = 64 << 10
#: The largest file the page uploads for an action (``actions.UPLOAD_KINDS``: a recording, a photo).
MAX_UPLOAD = max(largest for _, largest in A.UPLOAD_KINDS.values())
#: Lines of a job's output kept for the page.
JOB_LINES = 2000
#: How long a read of ``./hbp`` is kept before it is asked again (seconds).
FRESH = {"status": 10.0, "nights": 120.0, "research": 60.0, "changes": 30.0, "grow": 300.0, "fit": 1800.0,
         "backups": 60.0, "participants": 60.0, "call": 4.0, "house": 15.0}
#: The page's files: the only routes without the token (they hold no data).
FILES = {"/": ("index.html", "text/html; charset=utf-8"), "/console.css": ("console.css", "text/css; charset=utf-8"),
         "/console.js": ("console.js", "text/javascript; charset=utf-8")}
#: A what-if as ./hbp fit takes it: ``[NAME=]SPEC`` (fit parses it further), or a machine's name.
WITH_SPEC = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]{0,62}=)?[a-z0-9][a-z0-9:.+x-]{0,79}$")
WHAT_IFS = 4


def token_path(home: Path) -> Path:
    """The console token's file in the owner's settings folder."""
    return Path(home) / TOKEN_FILE


def ensure_token(home: Path) -> str:
    """The console token, made the first time (32 random hexadecimal digits, the owner's alone,
    0600); a file that others may read is refused (it must be made again)."""
    file = token_path(home)
    if file.exists():
        if file.stat().st_mode & 0o077:
            raise SystemExit(f"{file} may be read by others: remove it, and ./hbp console token makes a new one")
        token = file.read_text().strip()
        if len(token) >= 32:
            return token
    Path(home).mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(16)
    fd = os.open(str(file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(token + "\n")
    return token


# ------------------------------------------------------------------ jobs
class Job:
    """One action running (or run): its proposal, its output's lines (the newest ``JOB_LINES``),
    whether it ended and how, and whether its steps reached the record."""

    def __init__(self, proposal: A.Proposal):
        self.id = proposal.id
        self.proposal = proposal
        self.lines: deque = deque(maxlen=JOB_LINES)
        self.began = time.time()
        self.ended: Optional[float] = None
        self.code: Optional[int] = None
        self.recorded: List[str] = []

    def public(self) -> Dict[str, object]:
        """What the page is told of it."""
        return {"id": self.id, "action": self.proposal.action, "command": "./hbp " + " ".join(self.proposal.words),
                "began": self.began, "ended": self.ended, "code": self.code, "running": self.ended is None,
                "ok": self.code == 0 if self.ended else None, "lines": list(self.lines), "recorded": self.recorded}


# ------------------------------------------------------------------ the backend: ./hbp
class Backend:
    """What the manager asks: ``./hbp``, as the owner, on this machine. Each read is kept for
    ``FRESH`` seconds; the sizes (``fit``) are counted in the background, a what-if each."""

    demo = False

    def __init__(self, home: Path, hbp: Path = REPO / "hbp", python: str = sys.executable):
        self.home = Path(home)
        self.hbp = Path(hbp)
        self.python = python
        self._cache: Dict[str, Tuple[float, object]] = {}
        self._fits: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], Dict[str, object]] = {}
        self._lock = threading.Lock()

    # -------------------------------------------------------------- running ./hbp
    def words(self, words: Sequence[str]) -> List[str]:
        """The full command line for ``./hbp WORDS`` (never through a shell)."""
        return [self.python, str(self.hbp), *words]

    def run(self, words: Sequence[str], line: Callable[[str], None], env: Optional[Dict[str, str]] = None) -> int:
        """``./hbp WORDS``, each line of its output (both streams) to ``line``; its exit status. No
        terminal: ./hbp asks nothing and takes its defaults (its --yes where an action needs it)."""
        env = dict(os.environ, HBP_HOME=str(self.home), PYTHONUNBUFFERED="1", **(env or {}))
        process = subprocess.Popen(self.words(words), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, cwd=str(self.hbp.parent), env=env)
        for text in process.stdout:
            line(text.rstrip("\n"))
        return process.wait()

    def output(self, words: Sequence[str], timeout: float = 600.0) -> Tuple[int, str, str]:
        """``./hbp WORDS``' exit status, standard output and error."""
        env = dict(os.environ, HBP_HOME=str(self.home))
        try:
            done = subprocess.run(self.words(words), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  cwd=str(self.hbp.parent), env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124, "", f"./hbp {' '.join(words)} took more than {timeout:.0f} s"
        return done.returncode, done.stdout, done.stderr

    def _kept(self, key: str, make: Callable[[], object]) -> object:
        """``make()``'s answer, asked again only once it is older than ``FRESH[key]``."""
        with self._lock:
            hit = self._cache.get(key)
            if hit and time.time() - hit[0] < FRESH.get(key.split(":")[0], 10.0):
                return hit[1]
        value = make()
        with self._lock:
            self._cache[key] = (time.time(), value)
        return value

    def forget(self) -> None:
        """Every kept read asked again next time (after an action changed something)."""
        with self._lock:
            self._cache.clear()
            self._fits.clear()

    # -------------------------------------------------------------- reads
    def status(self) -> Dict[str, object]:
        """``./hbp status --json``."""
        def make():
            code, out, err = self.output(["status", "--json"], timeout=120)
            try:
                return json.loads(out)
            except ValueError:
                return {"error": (err or out).strip()[-800:] or f"./hbp status --json ended with {code}"}
        return self._kept("status", make)

    def fit(self, adds: Sequence[str] = (), removes: Sequence[str] = ()) -> Dict[str, object]:
        """``./hbp fit --json`` with the what-ifs, counted in the background: ``{"state": "counting"}``
        until it is done, then ``{"state": "done", "result": ...}`` (or ``failed`` and why)."""
        key = (tuple(adds), tuple(removes))
        with self._lock:
            known = self._fits.get(key)
            if known and (known["state"] == "counting" or time.time() - known["t"] < FRESH["fit"]):
                return known
            entry = {"state": "counting", "t": time.time()}
            self._fits[key] = entry

        def count():
            words = ["fit", "--json", *[w for a in adds for w in ("--with", a)],
                     *[w for r in removes for w in ("--without", r)]]
            code, out, err = self.output(words, timeout=1800)
            try:
                result = json.loads(out)
                entry.update(state="done", result=result, t=time.time())
            except ValueError:
                entry.update(state="failed", why=(err or out).strip()[-800:] or f"./hbp fit ended with {code}",
                             t=time.time())
        threading.Thread(target=count, daemon=True).start()
        return entry

    def grow_plan(self) -> Dict[str, object]:
        """``./hbp grow --plan``'s lines."""
        def make():
            code, out, err = self.output(["grow", "--plan"], timeout=600)
            return {"ok": code == 0, "lines": (out + err).strip().splitlines()[-80:]}
        return self._kept("grow", make)

    def nights(self) -> Dict[str, object]:
        """The last night (``brain/console/nights.py`` in the owner's container, the record read-only)."""
        def make():
            code, out, err = self.output(["owner", "python", "-m", "brain.console.nights", "--root",
                                          "/srv/hbp/research"], timeout=120)
            for text in reversed(out.splitlines()):
                if text.startswith("{"):
                    try:
                        return json.loads(text)
                    except ValueError:
                        break
            return {"night": {}, "error": (err or out).strip()[-600:]}
        return self._kept("nights", make)

    def research(self) -> Dict[str, object]:
        """The record's writer's own words on the record (``recorder status``), as the owner."""
        def make():
            code, out, err = self.output(["owner", "python", "-m", "brain.research.recorder", "status"], timeout=120)
            start = out.find("{")
            try:
                return {"writer": json.loads(out[start:]) if start >= 0 else None,
                        "error": "" if start >= 0 else (err or out).strip()[-400:]}
            except ValueError:
                return {"writer": None, "error": (err or out).strip()[-400:]}
        return self._kept("research", make)

    def changes(self) -> Dict[str, object]:
        """The self-change gate's list (``./hbp changes list``): its lines, and the ids in them."""
        def make():
            code, out, err = self.output(["changes", "list"], timeout=120)
            lines = (out or err).strip().splitlines()
            ids = sorted({m.group(1) for m in (re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]{3,63})\b", t) for t in lines)
                          if m and A.CHANGE_ID.match(m.group(1))})
            return {"ok": code == 0, "lines": lines[-60:], "ids": ids}
        return self._kept("changes", make)

    def backups(self) -> Dict[str, object]:
        """Where the backups go and which there are (``./hbp backup --list --json``): the nightly backup's
        machine and its nights, the folder for full backups and the ones in it."""
        def make():
            code, out, err = self.output(["backup", "--list", "--json"], timeout=120)
            try:
                return json.loads(out)
            except ValueError:
                return {"error": (err or out).strip()[-600:] or f"./hbp backup --list ended with {code}"}
        return self._kept("backups", make)

    def participants(self) -> Dict[str, object]:
        """The research registry, as ``./hbp participants list`` says it (read in the owner's container)."""
        def make():
            code, out, err = self.output(["participants", "list"], timeout=120)
            return {"ok": code == 0, "lines": (out or err).strip().splitlines()[-80:]}
        return self._kept("participants", make)

    def device_code(self, name: str) -> str:
        """Machine ``name``'s device code (``./hbp agent code NAME``), for a GPU host placed on it: sent over its
        agent's own link only, never kept or logged here; "" when there is none."""
        if not P.NAME.match(str(name or "")):
            return ""
        code, out, _ = self.output(["agent", "code", name], timeout=300)
        for text in reversed(out.splitlines()):
            if text.startswith("{"):
                try:
                    return str(json.loads(text).get("join") or "")
                except ValueError:
                    return ""
        return ""

    def gateway_handoff(self, name: str) -> Dict[str, object]:
        """What machine ``name`` is sent with its part where the plan gives it its computer's gateway (``./hbp``'s
        ``gateway_handoff``: the pairing, the code writer's settings): over its agent's own link only, never kept
        or logged here; {} where the plan does not give it the gateway."""
        if not P.NAME.match(str(name or "")):
            return {}
        H = hbp_module()
        try:
            cfg = H.load(self.home)
        except SystemExit:
            return {}
        cfg["_home"] = str(self.home)
        return H.gateway_handoff(cfg, self.home, name)

    def visitors_text(self) -> str:
        """The world's visitors file as ``./hbp visitors`` last wrote it here, for a world on another machine
        ("" for none)."""
        try:
            return (self.home / "visitors.json").read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return ""

    def page_token(self) -> str:
        """The life's page token (``page-token`` in the owner's settings), for Talk and Mind."""
        try:
            return (self.home / "page-token").read_text().strip()
        except OSError:
            return ""

    def repository(self) -> str:
        """Where this checkout came from (``git remote get-url origin``), for a new machine's clone."""
        try:
            done = subprocess.run(["git", "-C", str(self.hbp.parent), "remote", "get-url", "origin"],
                                  capture_output=True, text=True, timeout=10)
            return done.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    def can(self) -> Dict[str, str]:
        """The actions this machine's ./hbp cannot do yet, each with why (an older ./hbp)."""
        out = {}
        code, text, _ = self.output(["backup", "--help"], timeout=30)
        if "--now" not in text:
            out["backup_now"] = "this ./hbp backs up by hand only (./hbp backup DIR, the life stopped): the nightly " \
                                "backups to another machine come with its next update"
        return out

    def record(self, step: str, proposal: A.Proposal, outcome: Optional[Dict[str, object]] = None) -> str:
        """One step of an action into the research record, as the owner (``record.py`` through
        ``./hbp owner``); "" when written, else why not."""
        code, out, err = self.output(A.record_words(step, proposal, outcome, who="owner (console)"), timeout=120)
        for text in reversed(out.splitlines()):
            if text.startswith("{"):
                try:
                    said = json.loads(text)
                except ValueError:
                    break
                return "" if said.get("ok") else str(said.get("error") or "not written")
        return (err or out).strip()[-300:] or f"not written ({code})"

    def record_row(self, step: str, data: Dict[str, object]) -> str:
        """Any of the console's steps into the record as the owner's (a machine's applied assignment, a
        move's step); "" when written, else why not."""
        code, out, err = self.output(["owner", "python", "-m", "brain.console.record", step, "--data",
                                      json.dumps(data, sort_keys=True, default=str), "--who", "owner (console)"],
                                     timeout=120)
        for text in reversed(out.splitlines()):
            if text.startswith("{"):
                try:
                    said = json.loads(text)
                except ValueError:
                    break
                return "" if said.get("ok") else str(said.get("error") or "not written")
        return (err or out).strip()[-300:] or f"not written ({code})"

    def world_call(self) -> Dict[str, object]:
        """Whether the being's tablet rings, and who is on a call through it (``world/video_call.py``):
        the world's ``/api/call``, where the life reaches it (``world_target``: the world PC's, else
        this machine's 8800). Who and since when only, never a picture or a sound;
        ``{"ringing": None, "on": None, "error": why}`` when the world does not answer."""
        def make():
            try:
                H = hbp_module()
                target = H.world_target(H.load(self.home)) or "127.0.0.1:8800"
                said = world_json(f"http://{target}/api/call")
                return {"ringing": said.get("ringing"), "on": said.get("on")}
            except Exception as error:  # noqa: BLE001 — the console says why, and asks again later
                return {"ringing": None, "on": None, "error": f"the world did not answer: {type(error).__name__}"}
        return self._kept("call", make)

    def world_house(self) -> Dict[str, object]:
        """When the world last kept the house it keeps across restarts (``world/realistic/scripts/house_state.gd``):
        the world's ``/api/house``, where the life reaches it, as ``world_call``: when, how often, where the
        house came from at its start (file, prev or fresh) and whether its places were this house's
        (``same_house``), never where it is kept; ``{"state": None, "error": why}`` when the world does not answer."""
        def make():
            try:
                H = hbp_module()
                target = H.world_target(H.load(self.home)) or "127.0.0.1:8800"
                said = world_json(f"http://{target}/api/house")
                return {k: said.get(k) for k in ("state", "saved_at", "saved", "every", "restored_from", "same_house",
                                                 "why", "error") if k in said}
            except Exception as error:  # noqa: BLE001 — the console says why, and asks again later
                return {"state": None, "error": f"the world did not answer: {type(error).__name__}"}
        return self._kept("house", make)

    def main_info(self) -> Dict[str, object]:
        """What this machine knows of the main machine (``rediscover.main_of``: ``main.json``)."""
        from . import rediscover as R

        return R.main_of(self.home)

    def away(self) -> bool:
        """Whether the life is away on a trip (its record goes with it: nothing is written here then)."""
        try:
            return json.loads((self.home / "trip" / "trip.json").read_text()).get("where") == "away"
        except (OSError, ValueError, AttributeError):
            return False


def bootstrap(repository: str) -> List[str]:
    """What a new machine runs once before it joins (docs/setup.md, "What every machine needs"): Docker
    with Compose v2, on a machine with an NVIDIA card its driver and the container toolkit, this
    repository, then the one line the console shows (``./hbp add --join CODE --agent AGENTCODE --yes``)."""
    return ["# Docker with Compose v2 (docs/setup.md), and your account in its group; then log in again:",
            "sudo apt install -y docker.io docker-compose-v2 git python3 && sudo usermod -aG docker $USER",
            "# With an NVIDIA card: its driver (580 for a GTX 10xx) and the NVIDIA Container Toolkit:",
            "sudo apt install -y nvidia-driver-580 nvidia-container-toolkit && sudo nvidia-ctk runtime configure "
            "--runtime=docker && sudo systemctl restart docker",
            f"git clone {repository or '<this repository>'} ~/human-brain-project && cd ~/human-brain-project",
            "# then the one line the console shows once, after Pair it (joins, sets up, fetches, starts):",
            "./hbp add --join CODE --agent AGENTCODE --yes"]


# ------------------------------------------------------------------ the manager
class Manager:
    """The API (the module docstring) over a ``Backend``: reads, proposals, confirmations, jobs."""

    def __init__(self, backend: Backend, token: str, log: A.Log, life_port: int = LIFE_PORT,
                 research_port: int = RESEARCH_PORT, console_port: int = PORT):
        self.backend = backend
        self.token = token
        self.log = log
        # The files actions take (a voice, a face), uploaded first, kept owner-only beside the console's log.
        self.uploads = A.Uploads(log.folder / "uploads")
        self.proposals = A.Proposals(uploads=self.uploads)
        self.jobs: Dict[str, Job] = {}
        self.job: Optional[Job] = None
        self._run_lock = threading.Lock()
        self.life_port, self.research_port = life_port, research_port
        # Its own page's port on the door (hbp.json ports): the main machine's console is named at it too.
        self.console_port = console_port
        self._unable: Optional[Dict[str, str]] = None

    # -------------------------------------------------------------- reads
    def unable(self) -> Dict[str, str]:
        """The actions not available here, each with why (asked once)."""
        if self._unable is None:
            self._unable = self.backend.can()
        return self._unable

    def info(self) -> Dict[str, object]:
        """What the page needs to begin: the machine, the ports of the life's and the research page,
        whether this is a demonstration, the actions and which cannot be done here."""
        status = self.backend.status()
        return {"machine": (status.get("this") or {}).get("name"), "roles": (status.get("this") or {}).get("roles"),
                "life_port": self.life_port, "research_port": self.research_port, "demo": self.backend.demo,
                "actions": A.describe(), "unable": self.unable(), "bootstrap": bootstrap(self.backend.repository()),
                "budget": V.BUDGET, "main": self.main()}

    def main(self) -> Dict[str, object]:
        """Which machine is the main one, as this one knows it (``rediscover.main_of``): ``here`` (this one, since
        when and from which, after a handover), or another, with where its console is now."""
        known = self.backend.main_info()
        if known.get("here") is False:
            address = str(known.get("address") or known.get("name") or "")
            host = f"[{address}]" if ":" in address else address
            return dict(known, console=f"https://{host}:{self.console_port}/")
        return known

    def stepped_down(self) -> str:
        """Why this console takes no action (this machine handed the main role over), "" when it does."""
        known = self.main()
        if known.get("here") is False:
            return (f"this machine is no longer the main one: {known.get('name')} is, since {known.get('since')}; its "
                    f"console is {known.get('console')} (the same console token)")
        return ""

    def machines(self) -> Dict[str, object]:
        """The Machines section (``views.machines_view``)."""
        status = self.backend.status()
        if status.get("error"):
            return {"error": status["error"], "machines": [], "blocks": [], "unplaced": []}
        return views.machines_view(status)

    def data(self) -> Dict[str, object]:
        """The Data section (``views.data_view``)."""
        return views.data_view(self.backend.status())

    def settings(self) -> Dict[str, object]:
        """The owner's settings the page shows and changes (``views.settings_view``)."""
        return views.settings_view(self.backend.status())

    def upload(self, kind: str, content_type: str, data: bytes) -> Dict[str, object]:
        """A file for an action (a voice, a face), checked and kept (``actions.Uploads``); logged without its
        content."""
        if self.stepped_down():
            raise A.Refused(self.stepped_down())
        try:
            said = self.uploads.add(kind, content_type, data)
        except A.Refused as refusal:
            self.log.write("refused", path="/api/upload", kind=str(kind)[:20], why=str(refusal))
            raise
        self.log.write("uploaded", id=said["id"], kind=said["kind"], bytes=said["bytes"])
        return said

    def scale(self, query: Dict[str, List[str]]) -> Dict[str, object]:
        """The Scale section: fit's answer for the what-ifs asked (``with``, ``without``), checked
        first: at most ``WHAT_IFS`` of each, each a spec or a name."""
        adds = [w for w in query.get("with", []) if w]
        removes = [w for w in query.get("without", []) if w]
        if len(adds) > WHAT_IFS or len(removes) > WHAT_IFS:
            raise A.Refused(f"at most {WHAT_IFS} what-ifs of each kind")
        for word in adds:
            if not WITH_SPEC.match(word):
                raise A.Refused(f"with {word[:40]!r}: a machine as ./hbp fit --with takes it (gpu:16gb, 1080, "
                                f"cpu:128gb+1080, spark, NAME=SPEC)")
        for word in removes:
            if not (P.NAME.match(word)):
                raise A.Refused(f"without {word[:40]!r}: a machine's name, or all")
        return self.backend.fit(adds, removes)

    def nights(self) -> Dict[str, object]:
        """The Nights section: the last night, the gate's list of changes, and the brain's nights as fit
        counts them (its living brain's row: how its nights train, the rotation's place)."""
        out = dict(self.backend.nights())
        out["changes"] = self.backend.changes()
        fit = self.backend.fit()
        brain = ((fit.get("result") or {}).get("sizes") or {}).get("brain") if fit.get("state") == "done" else None
        out["brain"] = brain
        return out

    def preview(self, body: Dict[str, object]) -> Dict[str, object]:
        """What moving a part would do (``preview.preview``) against fit's last answer and the plan."""
        role = body.get("role")
        machine = body.get("machine")
        card = body.get("card")
        mode = body.get("mode") or ""
        if role not in P.PARTS or not isinstance(machine, str) or not P.NAME.match(machine):
            raise A.Refused("a part (role) and a machine's name")
        if card is not None and (isinstance(card, bool) or not isinstance(card, int) or not 0 <= card < P.MAX_CARDS):
            raise A.Refused("card: an index, or null for the CPU")
        if mode and mode not in P.MODES:
            raise A.Refused(f"mode: one of {', '.join(P.MODES)}")
        status = self.backend.status()
        fitted = self.backend.fit()
        result = dict(fitted.get("result") or {}) if fitted.get("state") == "done" else {}
        result.setdefault("machines", status.get("fit_machines") or [])
        out = V.preview(result, views.plan_of(status), role, machine, card, mode)
        out["counted"] = fitted.get("state")
        return out

    def main_preview(self, given: object) -> Dict[str, object]:
        """What making a machine the main one would do: where the life goes (``preview.preview`` of the life
        there), which machines follow (those with agents now), what stays here; refused when the life cannot
        run there (its cards), when it is the main machine already, or when it has no agent."""
        if not isinstance(given, dict) or not P.NAME.match(str(given.get("machine") or "")):
            raise A.Refused("main: a machine's name")
        machine = str(given["machine"])
        view = self.machines()
        found = next((m for m in view.get("machines") or [] if m.get("name") == machine), None)
        if found is None:
            raise A.Refused(f"no machine called {machine}")
        if found.get("here"):
            raise A.Refused(f"{machine} is the main machine already")
        if not (found.get("agent") or {}).get("connected"):
            raise A.Refused(f"{machine}'s agent is not connected: the main role goes only to a machine whose agent is "
                            f"(./hbp up on {machine} starts it)")
        out = self.preview({"role": "brain", "machine": machine, "card": given.get("card"), "mode": given.get("mode") or ""})
        if not out.get("allowed") and out.get("why") != "it is there already":
            raise A.Refused(out.get("why") or f"the life cannot run on {machine}")
        from . import handover as HO

        here = next((m for m in view.get("machines") or [] if m.get("here")), {})
        status = self.backend.status()
        target = next((m for m in status.get("fit_machines") or [] if m.get("name") == machine), None)
        plan = {k: v for k, v in views.plan_of(status).items() if k != "saved"}
        try:
            planned, notes = HO.plan_for(plan, target, given.get("card"), str(given.get("mode") or out["to"].get("mode")
                                                                                 or ""), str(here.get("name") or ""))
        except P.PlanError as error:
            raise A.Refused(str(error)) from None
        stays = [P.WORDS[r] for r, e in P.entries(planned).items() if e.get("machine") == here.get("name")]
        follow = [m["name"] for m in view.get("machines") or [] if not m.get("here") and m["name"] != machine]
        return dict(out, main={"to": machine, "from": here.get("name"), "stays": stays, "follow": follow,
                               "notes": notes, "console": f"https://{machine}:{self.console_port}/"})

    def remove_preview(self, given: object) -> Dict[str, object]:
        """What removing a machine would do: the parts it runs (placed again, as fit would or nowhere); refused for
        the main machine, and for one that holds the life or the world (they move first, with what they keep)."""
        if not isinstance(given, dict) or not P.NAME.match(str(given.get("name") or "")):
            raise A.Refused("remove_machine: a machine's name")
        name = str(given["name"])
        view = self.machines()
        found = next((m for m in view.get("machines") or [] if m.get("name") == name), None)
        if found is None:
            raise A.Refused(f"no machine called {name}")
        if found.get("here"):
            raise A.Refused(f"{name} is the main machine: make another machine the main one first, then remove it there")
        parts = [b for b in view.get("blocks") or [] if b.get("machine") == name]
        kept = [b["words"] for b in parts if b.get("stateful")]
        if kept:
            raise A.Refused(f"{name} holds {' and '.join(kept)}: move {'them' if len(kept) > 1 else 'it'} to another "
                            f"machine first, with what {'they keep' if len(kept) > 1 else 'it keeps'}, then remove {name}")
        return {"remove": {"name": name, "parts": [b["words"] for b in parts]}}

    # -------------------------------------------------------------- actions
    def propose(self, body: Dict[str, object]) -> Dict[str, object]:
        """Check an action (``actions.command``) and keep it for its confirmation; the proposal, with
        the preview for a move. Refused while another action runs, or when this machine cannot do it."""
        name = body.get("action")
        if self.stepped_down():
            raise A.Refused(self.stepped_down())
        if isinstance(name, str) and name in self.unable():
            raise A.Refused(self.unable()[name])
        extra = {}
        roles = set((self.backend.status().get("this") or {}).get("roles") or [])
        if name == "world_settings" and not roles & {"world", "all"}:
            raise A.Refused("the world does not run on this machine: set its library and its person-runner on the "
                            "world PC (./hbp setup world there)")
        if name == "world_fresh" and not roles & {"world", "all"}:
            raise A.Refused("the world does not run on this machine: start its house fresh on the world PC "
                            "(./hbp world fresh --yes there)")
        if name == "anchors" and not roles & {"spark", "all"}:
            raise A.Refused("the anchors' machine is the main machine's setting: this is not the main machine")
        if name == "main":
            extra = self.main_preview(body.get("args") or {})
        if name == "remove_machine":
            extra = self.remove_preview(body.get("args") or {})
        if name in ("place", "move"):
            given = body.get("args") or {}
            extra = self.preview({k: given.get(k) for k in ("role", "machine", "card", "mode")} if isinstance(given, dict)
                                 else {})
            if not extra.get("allowed"):
                raise A.Refused(extra.get("why") or "that move is not possible")
            crossing = extra.get("stateful") and (extra.get("from") or {}).get("machine") not in (None, given.get("machine"))
            if crossing != (name == "move"):
                raise A.Refused("the life and the world go to another machine with their data (move); every other "
                                "change of place is a place")
        proposal = self.proposals.add(name, body.get("args") or {}, extra)
        self.log.write("proposed", id=proposal.id, action=proposal.action, args=proposal.args,
                       command="./hbp " + " ".join(proposal.words))
        return proposal.public()

    def confirm(self, body: Dict[str, object]) -> Dict[str, object]:
        """Run a proposal (once, with the word it asks for typed) as a job; the job."""
        if self.job is not None and self.job.ended is None:
            raise A.Refused(f"{self.job.proposal.action} is still running: one action at a time")
        proposal = self.proposals.take(body.get("id"), body.get("typed") or "")
        job = Job(proposal)
        with self._run_lock:
            if self.job is not None and self.job.ended is None:
                raise A.Refused(f"{self.job.proposal.action} is still running: one action at a time")
            self.job = job
            self.jobs[job.id] = job
        self.log.write("confirmed", id=proposal.id, action=proposal.action, args=proposal.args)
        threading.Thread(target=self._work, args=(job,), daemon=True).start()
        return job.public()

    def _work(self, job: Job) -> None:
        """A confirmed action: the record told first (unless the life is away: its record is with it),
        then ``./hbp``, then its outcome logged and recorded."""
        proposal = job.proposal
        recordable = not self.backend.away()
        if recordable:
            why = self.backend.record("asked", proposal)
            job.recorded.append("asked: in the record" if not why else f"asked: NOT in the record ({why})")
        else:
            job.recorded.append("asked: not in the record (the life and its record are away on a trip)")
        self.log.write("recorded", id=job.id, of="asked", result=job.recorded[-1])
        try:
            job.code = self.backend.run(proposal.words, job.lines.append)
        except Exception as error:  # noqa: BLE001 — the page and the log must hear of it, whatever it was
            job.lines.append(f"[console] it could not run: {type(error).__name__}: {error}")
            job.code = 1
        job.ended = time.time()
        summary = next((text for text in reversed(job.lines) if text.strip()), "")[-300:]
        outcome = {"ok": job.code == 0, "code": job.code, "summary": summary if proposal.action != "add_machine" else ""}
        self.log.write("done", id=job.id, action=proposal.action, code=job.code, seconds=round(job.ended - job.began, 1))
        for name, arg in A.ACTIONS[proposal.action].args.items():
            if arg.kind == "upload" and proposal.args.get(name):
                self.uploads.forget(str(proposal.args[name]))       # used: not kept
        self.backend.forget()
        if not self.backend.away():
            why = self.backend.record("done", proposal, outcome)
            job.recorded.append("done: in the record" if not why else f"done: NOT in the record ({why})")
        else:
            job.recorded.append("done: not in the record (the life and its record are away on a trip)")
        self.log.write("recorded", id=job.id, of="done", result=job.recorded[-1])

    def job_status(self, query: Dict[str, List[str]]) -> Dict[str, object]:
        """A job by ``id`` (default: the newest), or ``{}``."""
        wanted = (query.get("id") or [""])[0]
        job = self.jobs.get(wanted) if wanted else self.job
        return job.public() if job else {}

    # -------------------------------------------------------------- routing
    def get(self, path: str, query: Dict[str, List[str]]) -> Dict[str, object]:
        """A read, by its path."""
        routes = {
            "/api/info": self.info, "/api/machines": self.machines, "/api/data": self.data,
            "/api/nights": self.nights, "/api/grow": self.backend.grow_plan,
            "/api/research": lambda: {**self.backend.research(), "research_port": self.research_port},
            "/api/changes": self.backend.changes, "/api/actions": lambda: {"actions": A.describe()},
            "/api/log": lambda: {"lines": self.log.last(100)}, "/api/backups": self.backend.backups,
            "/api/page-token": lambda: {"token": self.backend.page_token()},
            "/api/settings": self.settings, "/api/participants": self.backend.participants,
            "/api/call": self.backend.world_call, "/api/house": self.backend.world_house,
        }
        if path == "/api/scale":
            return self.scale(query)
        if path == "/api/job":
            return self.job_status(query)
        if path not in routes:
            raise KeyError(path)
        return routes[path]()

    def post(self, path: str, body: Dict[str, object]) -> Dict[str, object]:
        """An action's step, or a preview, by its path."""
        routes = {"/api/preview": self.preview, "/api/propose": self.propose, "/api/confirm": self.confirm}
        if path not in routes:
            raise KeyError(path)
        try:
            return routes[path](body)
        except A.Refused as refusal:
            if path != "/api/preview":
                self.log.write("refused", path=path, action=body.get("action"), why=str(refusal))
            raise


# ------------------------------------------------------------------ moves: the control socket, the agents
def world_json(url: str, timeout: float = 2.0) -> Dict[str, object]:
    """A small JSON answer of the world's (``/api/call``, ``/api/house``), from the home network; ValueError for
    anything but a JSON object."""
    import urllib.request

    with urllib.request.urlopen(url, timeout=timeout) as answer:
        value = json.loads(answer.read(64 * 1024).decode())
    if not isinstance(value, dict):
        raise ValueError("not a JSON object")
    return value


def hbp_module():
    """The owner's ./hbp, loaded as a module (standard library only), for a move's steps here."""
    import importlib.machinery
    import importlib.util

    if "hbp_for_console" in sys.modules:
        return sys.modules["hbp_for_console"]
    loader = importlib.machinery.SourceFileLoader("hbp_for_console", str(REPO / "hbp"))
    spec = importlib.util.spec_from_loader("hbp_for_console", loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules["hbp_for_console"] = module
    loader.exec_module(module)
    return module


class AgentDestination:
    """A move's destination through its agent's link (``agent.Door.ask``)."""

    def __init__(self, door, name: str):
        self.door, self.name = door, name

    #: The steps that take longer than an hour there: the life's image built and its models fetched (a handover's
    #: ``prepare``: the advisor's model alone is a download of hours and an hour's making), and
    #: ``./hbp up`` with the main role (images built where missing, the life and the console's manager started).
    LONG = {"prepare": 14 * 3600.0, "start": 3 * 3600.0}

    def ask(self, step: str, data: Dict[str, object], body: bytes = b"") -> Dict[str, object]:
        """One step, asked of the destination's agent."""
        return self.door.ask(self.name, step, data, body, timeout=self.LONG.get(step, 3600.0))


class Moves:
    """The manager's moves of a part with its data (``move.py``), asked by ``./hbp move`` over the
    control socket (``CONTROL``: the owner's account alone, by the socket's own credentials), one at a
    time; each step said back as it happens."""

    def __init__(self, home: Path, backend: Backend, door, log: A.Log):
        self.home, self.backend, self.door, self.log = Path(home), backend, door, log
        self._lock = threading.Lock()
        self.retiring: Optional[threading.Thread] = None

    def run(self, role: str, machine: str, card: Optional[int], mode: str, say: Callable[[str], None]) -> str:
        """Move ``role`` to ``machine`` (``card``, ``mode``); its outcome, ``done`` or ``failed``. The life goes
        to another machine with the main role (``handover``): the console, the plan and every key with it."""
        from . import move as MV
        from . import volumes

        if role == "brain":
            say(f"[main] the life goes to {machine} with the main role: the console, the plan and every machine's key "
                f"go with it (./hbp main {machine})")
            return self.handover(machine, card, mode, say)
        if role not in P.STATEFUL:
            raise A.Refused(f"{role} holds nothing of a life: ./hbp place moves it")
        if self.door is None:
            raise A.Refused("the agents' link is not running here (the console's log says why: its TLS runs in "
                            "this Python or in a container of the image; ./hbp up starts it again)")
        if not self._lock.acquire(blocking=False):
            raise A.Refused("another move is running: one at a time")
        try:
            status = self.backend.status()
            target = next((m for m in status.get("fit_machines") or [] if m.get("name") == machine), None)
            if target is None:
                raise A.Refused(f"no machine called {machine}")
            plan = views.plan_of(status)
            saved = {k: v for k, v in plan.items() if k != "saved"}
            planned = P.assign(saved, role, target, card, mode)                  # the cards allow it
            H = hbp_module()
            cfg = H.load(self.home)
            address = ""
            if role == "world":                     # the life reaches it there through the door: its address
                address, why = volumes.world_address(cfg, machine)
                if why:
                    raise A.Refused(why)
            source = volumes.DockerSource(H, cfg, self.home, self.backend.record_row)
            # The same move asked again (it did not finish after its copy was put in place there) goes by
            # the id it had, so that the copy there is known as its own.
            move = MV.Move(volumes.move_id(self.home, role, machine), role, machine, card, mode, plan=planned)
            self.log.write("move", id=move.id, role=role, to=machine, card=card)
            MV.run(move, source, AgentDestination(self.door, machine), self.home / "move" / move.id, say=say)
            self.log.write("moved", id=move.id, state=move.state, last=move.steps[-1]["words"] if move.steps else "")
            placed_there = any(s["step"] == "swap" and s["ok"] for s in move.steps)
            volumes.set_pending(self.home, role, {"id": move.id, "machine": machine}
                                if move.state != "done" and placed_there else None)
            if move.state == "done":
                P.save(self.home, planned, by=f"./hbp move {role}")
                volumes.mark_moved(self.home, role, machine, move.id)
                source.mark_moved(role, machine, move.id)          # beside its data: the copy here moved
                if role == "world":
                    # The life's way to its world: through the door, to it there (./hbp up applies it here).
                    volumes.after_world_move(H, self.home, address)
                    self.backend.run(["up"], lambda text: say(f"[up] {text}"))
                note = volumes.moving_note(role, machine, address)
                if note:
                    say(f"[move] {note}")
                self.backend.forget()
            self.backend.record_row("moved", {"step": move.state, "role": role, "to": machine, "id": move.id})
            return move.state
        finally:
            self._lock.release()

    def handover(self, machine: str, card: Optional[int], mode: str, say: Callable[[str], None]) -> str:
        """Make ``machine`` the main one (``handover.py``): the life there at ``card`` in ``mode``, the whole
        management with it, every other machine told; its outcome, ``done`` or ``failed``. Done, this manager
        steps down a moment later (``retire``): this machine's ``./hbp up`` (its agent, its other parts), then
        its own unit stopped."""
        from . import handover as HO
        from . import volumes

        if self.door is None:
            raise A.Refused("the agents' link is not running here (the console's log says why: its TLS runs in "
                            "this Python or in a container of the image; ./hbp up starts it again)")
        if not self._lock.acquire(blocking=False):
            raise A.Refused("a move or a handover is running: one at a time")
        try:
            status = self.backend.status()
            target = next((m for m in status.get("fit_machines") or [] if m.get("name") == machine), None)
            if target is None:
                raise A.Refused(f"no machine called {machine}")
            here = str((status.get("this") or {}).get("name") or "")
            plan = views.plan_of(status)
            saved = {k: v for k, v in plan.items() if k != "saved"}
            planned, notes = HO.plan_for(saved, target, card, mode, here)        # the cards allow it
            H = hbp_module()
            cfg = H.load(self.home)
            source = volumes.DockerMain(H, cfg, self.home, self.backend.record_row, self.door, here)
            # The same handover asked again (it failed after its copy of the life was put in place there) goes by
            # the id it had, so that the copy there is known as its own and replaced.
            begun = volumes.pending(self.home).get("main") or {}
            ident = str(begun["id"]) if begun.get("machine") == machine and begun.get("id") else HO.new_id(machine)
            handover = HO.Handover(ident, machine, card, mode, plan=planned, notes=notes)
            if (cfg.get("backup") or {}).get("to"):
                notes.append(f"the nightly backup goes from {machine} from now: where its key was let in on "
                             f"{str(cfg['backup']['to']).split(':')[0]} only from this machine's address (from=...), let it "
                             f"in from {machine}'s too, once (Data says when the next one fails)")
            self.log.write("main", id=handover.id, to=machine, card=card)
            for note in notes:
                say(f"[main] {note}")
            HO.run(handover, source, AgentDestination(self.door, machine), self.home / "handover" / handover.id / "pack",
                   say=say)
            self.log.write("main done", id=handover.id, state=handover.state,
                           last=handover.steps[-1]["words"] if handover.steps else "")
            placed = any(s["step"] == "swap" and s["ok"] for s in handover.steps)
            volumes.set_pending(self.home, "main", {"id": handover.id, "machine": machine}
                                if handover.state != "done" and placed else None)
            self.backend.forget()
            if handover.state == "done":
                self.retiring = threading.Thread(target=self.retire, args=(handover,), daemon=True)
                self.retiring.start()
            return handover.state
        finally:
            self._lock.release()

    #: How long the old main machine's manager waits after a handover before it steps down (the page reads
    #: the handover's last lines, with where the console is now, in that time).
    RETIRE_AFTER = 20.0

    def retire(self, handover) -> None:
        """After a handover from here: this machine's ``./hbp up`` as an ordinary one of the house (the life's
        containers and the door removed, its volumes kept; its agent started, which connects to the new main
        machine), then this manager's own unit stopped and disabled."""
        from .commands import retire_console

        time.sleep(self.RETIRE_AFTER)
        self.log.write("stepping down", id=handover.id, to=handover.machine)
        self.backend.run(["up"], lambda text: None, env={"HBP_KEEP_CONSOLE": "1"})
        retire_console(agent=False)

    def serve(self, path: Path) -> threading.Thread:
        """The control socket at ``path`` (0600, its folder 0700): one JSON request a connection,
        ``{"op": "move", "role", "machine", "card", "mode"}`` or ``{"op": "main", "machine", "card", "mode"}``,
        answered line by line; only the owner's account (``SO_PEERCRED``)."""
        import socket
        import struct

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(path.parent, 0o700)
        if path.exists() or path.is_symlink():
            path.unlink()
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(path))
        os.chmod(path, 0o600)
        listener.listen(4)

        def one(conn) -> None:
            with conn:
                creds = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
                _, uid, _ = struct.unpack("3i", creds)
                stream = conn.makefile("rw", encoding="utf-8")

                def say(text: str) -> None:
                    stream.write(json.dumps({"line": text}) + "\n")
                    stream.flush()
                if uid != os.getuid():
                    stream.write(json.dumps({"error": "only the owner's account asks this"}) + "\n")
                    return
                try:
                    request = json.loads(stream.readline(65536) or "{}")
                    card = request.get("card")
                    if request.get("op") not in ("move", "main") or (card is not None and not isinstance(card, int)) or \
                            not P.NAME.match(str(request.get("machine") or "")) or \
                            str(request.get("mode") or "") not in ("", *P.MODES):
                        raise A.Refused("a move: its role, machine, card and mode")
                    if request.get("op") == "main":
                        state = self.handover(str(request["machine"]), card, str(request.get("mode") or ""), say)
                    else:
                        state = self.run(str(request.get("role")), str(request["machine"]), card,
                                         str(request.get("mode") or ""), say)
                    stream.write(json.dumps({"done": state}) + "\n")
                except (A.Refused, P.PlanError, ValueError) as refused:
                    stream.write(json.dumps({"error": str(refused)}) + "\n")
                stream.flush()

        def loop() -> None:
            while True:
                try:
                    conn, _ = listener.accept()
                except OSError:
                    return
                threading.Thread(target=one, args=(conn,), daemon=True).start()

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        return thread


CONTROL = "console/control.sock"


def ask_move(home: Path, role: str, machine: str, card: Optional[int], mode: str,
             say: Callable[[str], None] = print, op: str = "move") -> int:
    """``./hbp move``'s (and ``./hbp main``'s, ``op``) side of the control socket: the request, each line said as
    it comes; 0 when it moved, 1 when it failed (and runs where it was), 2 when it was refused."""
    import socket

    path = Path(home) / CONTROL
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client.connect(str(path))
    except OSError:
        say("The console's manager runs moves, and it is not running here (./hbp console install; or ./hbp up).")
        return 2
    with client:
        stream = client.makefile("rw", encoding="utf-8")
        stream.write(json.dumps({"op": op, "role": role, "machine": machine, "card": card, "mode": mode}) + "\n")
        stream.flush()
        for text in stream:
            said = json.loads(text)
            if "line" in said:
                say(said["line"])
            elif "error" in said:
                say(f"Not moved: {said['error']}")
                return 2
            elif "done" in said:
                return 0 if said["done"] == "done" else 1
    return 1


# ------------------------------------------------------------------ HTTP
def _security_headers(host: str, life_port: int, scheme: str = "http") -> Dict[str, str]:
    """The headers every answer carries: no caching, no sniffing, no referrer, and the page's policy
    (its own files only; it talks to this service only; it frames the life's page only, on this host, by the
    page's own scheme: https behind the door's TLS, ``scheme``)."""
    from world.home_network import host_name

    name = host_name(host) or "localhost"
    name = f"[{name}]" if ":" in name else name
    life = f"{'https' if scheme == 'https' else 'http'}://{name}:{life_port}"
    return {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": (f"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                                        f"connect-src 'self'; frame-src {life}; frame-ancestors 'none'; "
                                        f"form-action 'none'; base-uri 'none'"),
            "X-Frame-Options": "DENY"}


def refusal(peer: Optional[str], headers, trusted: Sequence[str]) -> Optional[str]:
    """Why a request is refused before its token is looked at: a peer that is not the door (the
    loopback address), a client off the home network (its address from the door's
    ``X-Forwarded-For``), an internet name in ``Host``, or a page of another origin."""
    from world.home_network import home_peer, same_origin, trusted_host

    if peer not in trusted:
        return "the console answers through the door only"
    forwarded = (headers.get("X-Forwarded-For") or "").split(",")[-1].strip()
    client = forwarded or peer
    try:
        ipaddress.ip_address(client)
    except ValueError:
        return "the console answers the home network only"
    if not home_peer(client):
        return "the console answers the home network only"
    if not trusted_host(headers.get("Host")):
        return "the console answers home-network names only (an address, a local name, or one in HBP_HOME_NAMES)"
    if not same_origin(headers.get("Origin"), headers.get("Host")):
        return "the console takes requests from its own page only"
    return None


def handler(manager: Manager, trusted: Sequence[str] = ("127.0.0.1", "::1")):
    """The request handler class for ``manager``."""

    class Handler(BaseHTTPRequestHandler):
        """One request: checked (``refusal``, the token, the body), then answered."""

        server_version = "hbp-console"
        sys_version = ""

        def log_message(self, fmt, *args):            # the log is actions.jsonl; requests are not kept
            return

        def _send(self, code: int, body: bytes, kind: str = "application/json", extra: Optional[Dict[str, str]] = None):
            self.send_response(code)
            # The door says the page came over TLS (X-Forwarded-Proto: it alone reaches this loopback port).
            scheme = "https" if (self.headers.get("X-Forwarded-Proto") or "").strip().lower() == "https" else "http"
            for key, value in {**_security_headers(self.headers.get("Host") or "", manager.life_port, scheme),
                               **(extra or {})}.items():
                self.send_header(key, value)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code: int, value: object, extra: Optional[Dict[str, str]] = None):
            self._send(code, json.dumps(value, default=str).encode("utf-8"), extra=extra)

        def _checked(self) -> bool:
            why = refusal(self.client_address[0] if self.client_address else None, self.headers, trusted)
            if why:
                self._json(403, {"error": why})
                return False
            return True

        def _authorized(self) -> bool:
            scheme, _, given = (self.headers.get("Authorization") or "").partition(" ")
            if scheme.lower() == "bearer" and manager.token and \
                    secrets.compare_digest(given.strip().encode(), manager.token.encode()):
                return True
            self._json(401, {"error": "the console token is needed (Authorization: Bearer ...): "
                                      "~/.config/hbp/console-token on the main machine"},
                       extra={"WWW-Authenticate": "Bearer"})
            return False

        def do_GET(self):
            if not self._checked():
                return
            url = urlsplit(self.path)
            if url.path in FILES:
                name, kind = FILES[url.path]
                self._send(200, (STATIC / name).read_bytes(), kind)
                return
            if not self._authorized():
                return
            try:
                self._json(200, manager.get(url.path, parse_qs(url.query)))
            except KeyError:
                self._json(404, {"error": "no such page"})
            except A.Refused as refused:
                self._json(400, {"error": str(refused)})

        do_HEAD = do_GET

        def _upload(self, size: str) -> None:
            """``POST /api/upload?kind=voice|face``: a file for an action, its own content type, at most
            ``MAX_UPLOAD`` bytes (``Manager.upload`` checks it as what it says it is)."""
            if not size.isdigit() or int(size) > MAX_UPLOAD:
                self._json(413 if size.isdigit() else 411, {"error": f"a file with a length, at most {MAX_UPLOAD >> 20} MB"})
                return
            data = self.rfile.read(int(size))
            kind = (parse_qs(urlsplit(self.path).query).get("kind") or [""])[0]
            try:
                self._json(200, manager.upload(kind, self.headers.get("Content-Type") or "", data))
            except A.Refused as refused:
                self._json(400, {"error": str(refused)})

        def do_POST(self):
            if not self._checked() or not self._authorized():
                return
            kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            size = self.headers.get("Content-Length") or ""
            if urlsplit(self.path).path == "/api/upload":
                self._upload(size)
                return
            if kind != "application/json":
                self._json(415, {"error": "send application/json"})
                return
            if not size.isdigit() or int(size) > MAX_BODY:
                self._json(413 if size.isdigit() else 411, {"error": f"a body with a length, at most {MAX_BODY} bytes"})
                return
            try:
                body = json.loads(self.rfile.read(int(size)) or b"{}")
            except ValueError:
                self._json(400, {"error": "the body is not JSON"})
                return
            if not isinstance(body, dict):
                self._json(400, {"error": "the body is a JSON object"})
                return
            try:
                self._json(200, manager.post(urlsplit(self.path).path, body))
            except KeyError:
                self._json(404, {"error": "no such action route"})
            except A.Refused as refused:
                self._json(400, {"error": str(refused)})

        def do_PUT(self):
            self._json(405, {"error": "GET and POST only"})

        do_DELETE = do_PATCH = do_PUT

    return Handler


def serve(manager: Manager, host: str = "127.0.0.1", port: int = UPSTREAM,
          trusted: Sequence[str] = ("127.0.0.1", "::1")) -> ThreadingHTTPServer:
    """The manager's HTTP server on ``host``:``port`` (loopback: the door is its one way in), not
    yet serving (``serve_forever``)."""
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise SystemExit(f"the console's manager listens on the loopback address only (not {host}): the door "
                         f"is its way in")
    server = ThreadingHTTPServer((host, port), handler(manager, trusted))
    server.daemon_threads = True
    return server


def record_arrival(backend: Backend, log: A.Log, tries: int = 20, every: float = 30.0,
                   sleep: Callable[[float], None] = time.sleep) -> bool:
    """On a machine the main role came to (a handover, or a restore here): the record, which came with the life,
    gets the owner's row that it is the main machine now (``main``, done: from which machine, the handover's
    id), once (``main.json``'s ``recorded``), as soon as its writer answers. Whether it was written."""
    from . import rediscover as R

    known = backend.main_info()
    if known.get("here") is not True or known.get("recorded"):
        return False
    data = {"step": "arrived", "from": known.get("from"), "id": known.get("id"), "since": known.get("since"),
            "restored": bool(known.get("restored"))}
    for attempt in range(tries):
        why = backend.record_row("main", data)
        if not why:
            R.set_main(backend.home, recorded=True)
            log.write("recorded", of="main", id=known.get("id"), result="the main role here: in the record")
            return True
        if attempt + 1 < tries:
            sleep(every)
    log.write("recorded", of="main", id=known.get("id"), result=f"the main role here: NOT in the record ({why})")
    return False


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``./hbp console serve``'s process: the manager for this machine's ./hbp, until stopped."""
    parser = argparse.ArgumentParser(prog="python -m brain.console.manager", description=__doc__.splitlines()[0])
    parser.add_argument("--home", default=os.environ.get("HBP_HOME") or str(Path.home() / ".config" / "hbp"))
    parser.add_argument("--port", type=int, default=UPSTREAM)
    parser.add_argument("--life-port", type=int, default=LIFE_PORT)
    parser.add_argument("--research-port", type=int, default=RESEARCH_PORT)
    parser.add_argument("--console-port", type=int, default=PORT, help="its own page's port on the door")
    args = parser.parse_args(argv)
    if hasattr(os, "getuid") and os.getuid() == 0:
        raise SystemExit("the console's manager runs as the owner, never as root")
    home = Path(args.home).expanduser()
    if not shutil.which("docker"):
        print("[console] Docker is not here: the console shows what ./hbp can say without it", file=sys.stderr)
    backend = Backend(home)
    log = A.Log(home / "console")
    manager = Manager(backend, ensure_token(home), log, args.life_port, args.research_port, args.console_port)
    door, relayed = start_door(home, backend)
    Moves(home, backend, door, log).serve(home / CONTROL)
    threading.Thread(target=record_arrival, args=(backend, log), daemon=True).start()
    server = serve(manager, port=args.port)
    print(f"[console] answering the door on 127.0.0.1:{args.port} (the page: https://<this machine>:"
          f"{args.console_port}/)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if relayed:
            from . import link

            link.stop(relayed, "door")
    return 0


def start_door(home: Path, backend: Backend) -> Tuple[object, Optional[dict]]:
    """The machines' agents' link (``agent.Door``) and the main machine's announcements (``rediscover.Announcer``),
    whatever this machine's Python is: with TLS here where its ``ssl`` does it with a pre-shared key, else through
    the link's relay in a container of the image (``link.py``, its Python 3.13), which this starts. Returns the
    door (None where neither can run, said) and, for a relay, this machine's settings (to stop it after)."""
    from . import link
    from .agent import DOOR, Door, psk_here
    from .agent import PORT as AGENTS
    from .rediscover import Announcer

    door = Door(home, record=backend.record_row, log=lambda text: print(text, flush=True), codes=backend.device_code,
                gateway=backend.gateway_handoff, visitors=backend.visitors_text)
    relayed = None
    if psk_here():
        door.serve()
        print(f"[console] the machines' agents: their link on 127.0.0.1:{DOOR}", flush=True)
    else:
        H = hbp_module()
        cfg = H.load(home)
        door.serve_relayed()
        why = link.start(cfg, home, H.REPO, H.images_for(cfg), "door", DOOR)
        if why:
            door.close()
            print(f"[console] the machines' agents' link did not start: this Python has no TLS with a pre-shared key, "
                  f"and its relay (the image's Python) did not run: {why}", flush=True)
            return None, None
        relayed = cfg
        print(f"[console] the machines' agents: their link on 127.0.0.1:{DOOR}, its TLS in the image's Python "
              f"({link.container(cfg['project'], 'door')})", flush=True)
    if backend.main_info().get("here") is not False:
        # Every paired machine hears where the main machine is (its own key signs each), and the devices the
        # coordinator's beacon: a machine that was off at a handover, or a restore, finds it so.
        Announcer(home, AGENTS).start()
    return door, relayed


if __name__ == "__main__":
    sys.exit(main())
