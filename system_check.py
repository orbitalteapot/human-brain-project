"""Is every piece of the life reachable and right? A green/red list, with the fix for each red.

    python system_check.py --role spark --world ws://worldpc:8800 --checkpoint checkpoints/life.pt \\
        --preset spark-donor --modalities text,hearing,vision,scene
    python system_check.py --role world             # on the world PC
    python system_check.py --role gpu               # a teacher / feature host
    python system_check.py --role phone             # a phone serving a person's mind or an aux brain
    python system_check.py --role all ...           # everything this machine can check

What it checks (each only where the role needs it):

* **the world server** — its protocol: a probe body joins (as an unnamed being), acts one
  tick and leaves; the realistic world's admin ``hello`` (engine, pace, rendering); the
  rendered view arrives when the brain sees; the world is on the home network; its
  **admin token** is required (admin messages without it are refused), the owner's copy
  opens it, and the token file is owner-only (the life is never given it: it joins with
  its being token);
* **feature hosts** — with borrowed senses, an enrolled host serves each frozen encoder
  (listened for on the feature port), or the owner chose ``--encode-on-coordinator``;
* **the teacher host** and **aux brains** — from the device coordinator's last status;
* **the people's minds** — every person's model endpoint (their ``mind`` in
  ``world/household.json``) answers, and is on the home network (isolated: anything
  outside private address ranges is red; ``world/home_network.py``);
* **caches** — the life can keep the caches of the libraries it loads (torch, CUDA, Triton, the
  XDG folders: ``deploy/caches.env``) in a folder of its own, its home being root's;
* **containment** — the self-change sandbox holds (probed);
* **the night** — a cron entry or systemd timer/service runs the life (or ``night.py``);
* **disk** and the **memory budget** of the configured brain against this machine;
* on the world PC, **Godot** (4.3+) and the **assets** manifest; on a phone, the local
  ``llama-server``;
* **the visitors' words** — on the GPU PC the ASR host (``python -m world.asr_host``)
  answers a second of sound with JSON; on the world PC the world says (admin ``hello``)
  whether it was started with ``--asr`` and kept the address (home network only);
* **the life's own account** (on the Spark, once ``deploy/accounts.sh`` installed the
  system units; in containers, ``./hbp check`` inspects the containers from the host and
  runs this inside the owner's container, where the writer, the anchors and the chain are
  checked as here): the life runs as ``hbp-life`` and cannot read the owner's tokens and
  keys; the record is owned by ``hbp-record``; the record's writer runs as ``hbp-record``,
  lets only the life's account write and refuses every other (``SO_PEERCRED``); the
  newest daily anchor on another machine's log (``brain/research/anchor.py``) is under 26
  hours old; the record's chain holds, checked the routine way against the local copy of
  the anchors (closed days the verified prefix vouches for by their digest,
  ``brain/research/verified.py``), and its last whole walk (``hbp-verify.timer``) is under
  8 days old and found it intact;
* **withdrawals** (on the Spark, either setup) — every withdrawal finished: none stopped
  part-way (and, for one that did, how many files this account can read still hold their
  name), a ``forget`` row for everyone marked withdrawn, no join token or visitors-file
  entry left for them, every redacted copy as its ``forget`` row committed;
* **who may join** (``world/join_tokens.py``) — the world refuses a being without the life's
  token, a visitor under a registered researcher's name without their join token (the
  first name in ``--visitors-file``; with no file, an unknown visitor must be refused unless
  the world lets guests in), and a browser page from another origin; the life's being token
  opens it (``--being-token-file``, owner-only);
* **the life's page** (``--life http://spark:8080``) — refuses a request without the owner's
  page token, and with it (``--page-token-file``) answers, and ``/api/pipeline`` reads no
  file named in the request;
* **its computer's web gateway** (on the Spark, once it is installed or ``--web-socket`` names
  it; ``docs/computer.md``) — it answers and lets the life's account ask, refuses a private
  target, and the house's SearXNG answers a search with safe search on.

Exit status 1 when anything is red. Nothing here changes anything.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
OK, FAIL, WARN, SKIP = "ok", "fail", "warn", "skip"
ROLES = ("spark", "world", "gpu", "phone", "all")


@dataclass
class Check:
    """One finding: its name, its state (ok, fail, warn, skip), what was found and, for a red or
    warning line, what to do."""
    name: str
    state: str
    detail: str = ""
    fix: str = ""


@dataclass
class Checklist:
    """The report: every finding in order, and the checks to run (``--only``)."""
    checks: List[Check] = field(default_factory=list)
    #: The checks to run, by name (``--only``); empty: all of them.
    only: Tuple[str, ...] = ()

    def add(self, name: str, state: str, detail: str = "", fix: str = "") -> Check:
        """Adds a finding and returns it."""
        check = Check(name, state, detail, fix)
        self.checks.append(check)
        return check

    @property
    def failures(self) -> int:
        """How many findings are red."""
        return sum(1 for c in self.checks if c.state == FAIL)

    def lines(self, color: bool = False) -> List[str]:
        """The report as printed: a line for each finding (coloured with ``color``) and, under a
        red or warning line, its fix."""
        paint = {OK: ("32", " OK "), FAIL: ("31", "FAIL"), WARN: ("33", "WARN"),
                 SKIP: ("90", "skip")}
        out = []
        for check in self.checks:
            code, word = paint[check.state]
            mark = f"\033[{code}m[{word}]\033[0m" if color else f"[{word}]"
            out.append(f"{mark} {check.name:<18} {check.detail}")
            if check.fix and check.state in (FAIL, WARN):
                out.append(f"       {'fix' if check.state == FAIL else 'note'}: {check.fix}")
        return out


def _guard(checklist: Checklist, name: str, run: Callable[[], None]) -> None:
    """A check that raises is a red line with its error, never a crashed report. One not
    among ``checklist.only`` (when it names any) is not run."""
    if checklist.only and name not in checklist.only:
        return
    try:
        run()
    except Exception as error:  # noqa: BLE001
        checklist.add(name, FAIL, f"{type(error).__name__}: {error}"[:300])


# ------------------------------------------------------------------ the world
def check_token_file(checklist: Checklist, path: Optional[Path], name: str = "admin token file") -> None:
    """The world's admin token (or the being's) is kept in a file only its owner can read."""
    if path is None:
        return
    path = Path(path).expanduser()
    if path.is_symlink():
        checklist.add(name, FAIL, f"{path}: a symbolic link", "Keep the token in a file of its own (chmod 600).")
        return
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        checklist.add(name, FAIL, f"{path}: missing or empty",
                      "Start the world server once (it writes the token there), or write one: "
                      "python -c \"import secrets; print(secrets.token_urlsafe(24))\" > FILE; "
                      "chmod 600 FILE.")
        return
    mode = path.stat().st_mode & 0o777
    if os.name == "posix" and mode & 0o077:
        checklist.add(name, FAIL, f"{path}: mode {mode:o} — others can read it",
                      f"chmod 600 {path}")
    else:
        checklist.add(name, OK, f"{path}: owner-only")


def check_admin(checklist: Checklist, url: str, token: str, timeout: float = 10.0) -> None:
    """The realistic world wants its admin token (scenarios, marks, placing bodies), and the
    owner's copy (``--admin-token-file``) is the one it wants. The life never holds it."""
    from world.realistic_client import RealisticWorld, WorldError

    bare = RealisticWorld(url, timeout=min(timeout, 3.0), reconnect=False, admin_token="")
    try:
        try:
            realistic = bare.hello().get("world") == "realistic"
        except Exception:  # noqa: BLE001 — the reference server does not answer admin messages
            realistic = False
        if not realistic:
            checklist.add("admin token", SKIP, "the reference server has no admin messages")
            return
        try:
            bare.snapshot()
            checklist.add("admin token", FAIL, "the world accepts admin messages without a token",
                          "Start the world as it is (it makes its admin token at its first "
                          "start, in world/realistic/.admin-token) or with --admin-token TOKEN; "
                          "copy it to the Spark for your own tools (~/.config/hbp/world-admin-token), "
                          "never to the life.")
            return
        except WorldError:
            pass
    finally:
        bare.close()
    if not token:
        checklist.add("admin token", WARN, "the world wants a token; this check was given none",
                      "Pass --admin-token-file (or $WORLD_ADMIN_TOKEN) to check your copy of "
                      "the world's admin token against the world.")
        return
    keyed = RealisticWorld(url, timeout=timeout, reconnect=False, admin_token=token)
    try:
        keyed.snapshot()
        checklist.add("admin token", OK, "set on the world, and the token given here opens it")
    except WorldError as error:
        checklist.add("admin token", FAIL, f"the world refused the admin token given here: {error}",
                      "Copy the world's world/realistic/.admin-token to ~/.config/hbp/world-admin-token "
                      "on the Spark (chmod 600) and point --admin-token-file at it.")
    finally:
        keyed.close()


def check_joins(checklist: Checklist, url: str, visitors_file: Optional[Path] = None,
                timeout: float = 5.0) -> None:
    """Nobody joins as the being, or as a researcher, without their token; no page from
    another origin opens the socket (docs/security-review.md H5)."""
    from websockets.sync.client import connect

    from world.join_tokens import VISITORS_FILE, read_visitors
    from world.realistic_client import normalize_url

    url = normalize_url(url)

    def answer(message: dict, **options) -> dict:
        with connect(url, open_timeout=timeout, close_timeout=1.0, max_size=None, **options) as ws:
            ws.send(json.dumps(message))
            deadline = time.monotonic() + timeout
            while True:
                raw = ws.recv(timeout=max(0.05, deadline - time.monotonic()))
                if isinstance(raw, str):
                    reply = json.loads(raw)
                    if reply.get("type") in ("error", "observation", "joined"):
                        if reply.get("type") != "error":
                            ws.send(json.dumps({"type": "leave"}))
                        return reply

    refused = []
    being = answer({"type": "join", "name": "system-check", "kind": "being", "unnamed": True})
    if being.get("type") != "error":
        checklist.add("world joins", FAIL, "a being joined without the life's token",
                      "Update the world (net_server.gd / world/server.py join rules) and restart it.")
        return
    refused.append("a being without the life's token")
    try:
        names = [name for name, _ in read_visitors(visitors_file or VISITORS_FILE).values()]
    except (OSError, ValueError):
        names = []
    if names:
        joined = answer({"type": "join", "name": names[0], "kind": "visitor"})
        if joined.get("type") != "error":
            checklist.add("world joins", FAIL, f"a visitor joined as {names[0]} without their join token",
                          "Copy the visitors file to the world PC (world/visitors.json) and restart it.")
            return
        refused.append(f"{names[0]} without their join token")
    stranger = answer({"type": "join", "name": "system-check visitor", "kind": "visitor"})
    guests = stranger.get("type") == "joined"
    try:
        answer({"type": "hello", "id": 1}, origin="http://example.com")
        checklist.add("world joins", FAIL, "a browser page from another origin opened the world's socket",
                      "Update the world (net_gate.gd / world/server.py) and restart it.")
        return
    except Exception:  # noqa: BLE001 — refused at the handshake, as it should be
        refused.append("a page from another origin")
    checklist.add("world joins", WARN if guests else OK,
                  "refused " + ", ".join(refused) + ("; guests are let in (--allow-guests)" if guests else ""),
                  "Guests join as 'guest N' and speak into the record unnamed: start the world "
                  "without --allow-guests unless the owner wants that." if guests else
                  ("" if names else "No visitors file here to check a researcher's name with "
                   "(--visitors-file)."))


def check_page(checklist: Checklist, life: str, token: str = "", timeout: float = 5.0) -> None:
    """The life's page refuses anyone without the owner's page token (M10)."""
    import urllib.error
    import urllib.request

    from world.home_network import check_url, opener

    base = check_url(life.rstrip("/"), "life's page")
    open_ = opener()

    def status(path: str, key: str = "") -> tuple:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            with open_.open(urllib.request.Request(base + path, headers=headers), timeout=timeout) as response:
                return response.status, response.read(200_000).decode("utf-8", "replace")
        except urllib.error.HTTPError as error:
            return error.code, ""

    bare, _ = status("/api/state")
    if bare == 200:
        checklist.add("life's page", FAIL, f"{base}/api/state answered without the owner's page token",
                      "Update brain/interface/server.py and restart the life.")
        return
    if not token:
        checklist.add("life's page", OK, f"refuses a request without the page token ({bare}); "
                      "give --page-token-file to check the token opens it")
        return
    keyed, _ = status("/api/state", token)
    named, text = status("/api/pipeline?path=research/participants.json", token)
    if keyed != 200:
        checklist.add("life's page", FAIL, f"the owner's page token was refused ({keyed})",
                      "Use the life's research/.page-token (copied owner-only).")
    elif named == 200 and '"people"' in text:
        checklist.add("life's page", FAIL, "/api/pipeline read a file named in the request",
                      "Update brain/interface/server.py and restart the life.")
    else:
        checklist.add("life's page", OK, f"refuses a request without the page token ({bare}), opens "
                      "with it, and reads no file a request names")


def check_world(checklist: Checklist, url: str, sees: bool = False, timeout: float = 10.0,
                admin_token: str = "", being_token_file: Optional[Path] = None) -> None:
    """The world server at ``url``: on the home network; a probe body (unnamed, with the being
    token where the world wants one) joins, acts one tick and leaves; the realistic world's admin hello
    says what it is; with ``sees``, the rendered view arrives."""
    from world.api import Action
    from world.home_network import home_network
    from world.realistic_client import RealisticWorld, normalize_url

    url = normalize_url(url)
    home, why = home_network(url)
    if not home:
        checklist.add("world network", FAIL, f"{url}: {why}",
                      "Use the world PC's address on the home network (e.g. ws://192.168.1.20:8800); "
                      "the being's world never reaches the internet.")
    world = RealisticWorld(url, view_size=64 if sees else 0, timeout=timeout, reconnect=False,
                           admin_token=admin_token or None, being_token_file=being_token_file)
    began = time.monotonic()
    try:
        obs = world.join("system-check", unnamed=True)
        after = world.act("system-check", Action())
    except Exception as error:  # noqa: BLE001
        refused = "token" in str(error) or "being" in str(error)
        checklist.add("world server", FAIL, f"{url}: {type(error).__name__}: {error}"[:300],
                      "Give the life a copy of the world's being token (world/realistic/.being-token on "
                      "the world PC; --being-token-file, owner-only): it joins with that alone."
                      if refused else
                      "Start it on the world PC: godot --path world/realistic -- --server "
                      "(or python -m world.server --port 8800), open TCP 8800 in its firewall, "
                      "and check the address.")
        return
    finally:
        try:
            world.leave("system-check")
        except Exception:  # noqa: BLE001
            pass
    ok = after.tick == obs.tick + 1 or after.tick > obs.tick
    about = ""
    try:
        hello = world.hello()
        about = (f"{hello.get('world', '?')} world ({hello.get('engine', '')}), pace "
                 f"{hello.get('pace', '?')}, rendering {'on' if hello.get('rendering') else 'off'}")
    except Exception:  # noqa: BLE001 — the reference server has no admin messages
        about = "reference world server"
    finally:
        world.close()
    checklist.add("world server", OK if ok else FAIL,
                  f"{url}: {about}; a body joined, acted one tick and left in "
                  f"{time.monotonic() - began:.2f} s",
                  "" if ok else "The world did not step after an action: is another being "
                                "connected to a lockstep world and not acting?")
    if sees:
        if obs.view is not None and len(obs.view) == 64 * 64 * 3:
            checklist.add("world view", OK, "the rendered view arrives (64x64 probe)")
        else:
            checklist.add("world view", FAIL, "no rendered view: the world runs without eyes",
                          "Run the Godot server with a display (not --headless): a desktop "
                          "session, a dummy HDMI plug, or an X session on the NVIDIA GPU "
                          "(docs/realistic-world.md).")


# ------------------------------------------------------------------ the brain's parts
def _status(registry=None) -> Optional[dict]:
    from brain.distributed.devices import Registry

    registry = registry or Registry()
    path = registry.path.with_name("status.json")
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def check_feature_hosts(checklist: Checklist, cfg, wait: float, encode_here: bool = False) -> None:
    """With borrowed senses, whether an enrolled feature host serves each frozen encoder
    within ``wait`` seconds (listened for on the feature port, which this opens for that while). A
    warning with --encode-on-coordinator, or when the port is held by the life or a training run, which
    check their hosts themselves."""
    from brain import modalities

    if cfg is None:
        checklist.add("feature hosts", SKIP, "no brain configured (--preset/--checkpoint)")
        return
    if getattr(cfg, "senses", "grown") != "pretrained" or not modalities.senses(cfg):
        checklist.add("feature hosts", SKIP, "senses are grown here (or none borrowed)")
        return
    if encode_here:
        checklist.add("feature hosts", WARN, "--encode-on-coordinator: DINOv2/Whisper run here",
                      "Only for a single machine; on the Spark start feature hosts instead.")
        return
    from brain.distributed.devices import Registry
    from brain.regionparallel.features import FeaturePool
    from brain.regionparallel.server import DEFAULT_REGION_PORT, RegionServer
    from brain.regions.frozen import specs_for

    registry = Registry()
    enrolled = [d for d in registry.devices() if not d.revoked]
    if not enrolled:
        checklist.add("feature hosts", FAIL, "no device is enrolled to serve the frozen encoders",
                      "On the Spark: python -m brain.distributed pair <name>; on the GPU PC: "
                      "python -m brain.regionparallel host --join CODE --media <its corpus copy> "
                      "--device cuda (docs/setup.md).")
        return
    try:
        server = RegionServer(registry, port=DEFAULT_REGION_PORT, log=lambda _: None).start()
    except OSError:
        checklist.add("feature hosts", WARN, f"the feature port {DEFAULT_REGION_PORT} is held "
                      "(the life or a training run is using it)",
                      "That process checks its hosts itself: its log says \"Senses: ...\" and "
                      "pauses with the reason when none serves an encoder.")
        return
    try:
        pool = FeaturePool(server, specs_for(cfg), Path("."), cfg, log=lambda _: None).start()
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline and pool.missing():
            time.sleep(0.25)
        missing = pool.missing()
        hosts = sorted(pool.metrics()["hosts"])
        pool.stop()
    finally:
        server.stop()
    if missing:
        checklist.add("feature hosts", FAIL, f"no host served {', '.join(missing)} within "
                      f"{wait:.0f} s ({len(enrolled)} enrolled)",
                      "Start the feature host on the GPU PC: python -m brain.regionparallel "
                      "host --join CODE --media <corpus copy> --device cuda (and let it reach "
                      f"the Spark's TCP {DEFAULT_REGION_PORT}).")
    else:
        checklist.add("feature hosts", OK, f"{', '.join(specs_for(cfg))} served by "
                      f"{', '.join(hosts)}")


def check_teacher(checklist: Checklist, cfg) -> None:
    """With a remote teacher, whether a connected device hosts it, from the device coordinator's
    last status."""
    if cfg is None:
        checklist.add("teacher host", SKIP, "no brain configured (--preset/--checkpoint)")
        return
    teacher = getattr(cfg, "teacher", "") or ""
    if not teacher.startswith("remote:"):
        checklist.add("teacher host", SKIP, f"teacher {teacher or 'none'} (not remote)")
        return
    from brain.teachers import model_id

    model = model_id(teacher)
    status = _status()
    if status is None:
        checklist.add("teacher host", WARN, "the device coordinator has written no status yet",
                      "Start it (python -m brain.distributed coordinator) and the teacher host "
                      f"(python -m brain.distributed worker --join CODE --gpu --models {model}).")
        return
    hosting = [row["name"] for row in status.get("devices", []) if row.get("connected")
               and (model in json.dumps(row.get("capabilities") or {})
                    or "teacher_targets" in (row.get("kinds") or []))]
    if hosting:
        checklist.add("teacher host", OK, f"{model} hosted by {', '.join(hosting)}")
    else:
        checklist.add("teacher host", FAIL, f"no connected device hosts {model}",
                      f"On the GPU PC: python -m brain.distributed worker --join CODE --gpu "
                      f"--models {model}. Without it training runs without distillation.")


def check_aux(checklist: Checklist) -> None:
    """The aux brains connected, from the coordinator's last status, and any that does not answer;
    they are optional, so a warning at most."""
    status = _status()
    if status is None:
        checklist.add("aux brains", SKIP, "no coordinator status (aux brains are optional)")
        return
    aux = [(row["name"], a) for row in status.get("devices", []) if row.get("connected")
           for a in (row.get("capabilities") or {}).get("aux") or [] if isinstance(a, dict)]
    if not aux:
        checklist.add("aux brains", WARN, "none connected (optional: small models it may consult)",
                      "On a phone: llama-server -m model.gguf --port 8080, then python -m "
                      "brain.distributed worker --join CODE --aux phone=llamacpp:http://127.0.0.1:8080")
        return
    down = [f"{d}/{a.get('name')}" for d, a in aux if a.get("healthy") is False]
    checklist.add("aux brains", WARN if down else OK,
                  ", ".join(f"{d}/{a.get('name')}" for d, a in aux)
                  + (f"; not answering: {', '.join(down)}" if down else ""),
                  "Restart llama-server / Ollama on those devices." if down else "")


def check_minds(checklist: Checklist, path: Optional[Path]) -> None:
    """Each person's model, as the household file names it (``mind`` on their card)."""
    from world.home_network import home_network
    from world.people_minds import DEFAULT_PATH, MindsConfig, status

    config = MindsConfig.load(path)
    if config.path is None:
        checklist.add("people's minds", FAIL, f"no household file at {path or DEFAULT_PATH}",
                      "Both worlds read world/household.json; restore it (git checkout "
                      "world/household.json) or pass --household PATH.")
        return
    if not config.people:
        checklist.add("people's minds", OK, f"templates for everyone (no person's card in "
                      f"{config.path.name} names a model)", "")
        return
    for name, (mode, detail) in status(config, timeout=3.0).items():
        endpoint = config.endpoint_for(name)
        if endpoint and not home_network(endpoint.base)[0]:
            checklist.add(f"mind: {name}", FAIL, detail,
                          "Isolated: point it at a model on the home network (a phone's "
                          "llama-server, a PC's Ollama) — never a public endpoint.")
        elif mode == "model":
            checklist.add(f"mind: {name}", OK, detail)
        elif endpoint:
            checklist.add(f"mind: {name}", WARN, f"{detail} — templates until it answers",
                          "Start the server on that device (llama-server --host 0.0.0.0 --port "
                          "8080 -m model.gguf, or ollama serve) and check its address.")
        else:
            checklist.add(f"mind: {name}", OK, "templates (no model configured)")


def in_containers() -> bool:
    """Whether this runs in one of the deployment's containers (deploy/container/Dockerfile
    sets HBP_CONTAINER): the accounts, units and timers are then containers, which
    ./hbp check inspects from the host."""
    return bool(os.environ.get("HBP_CONTAINER"))


def gate_where() -> Optional[Tuple[str, str]]:
    """Where the self-change gate's own process (brain/guard/gatekeeper.py) runs a change's tests
    and why, as it says itself: ("here" | "gate container" | "", why). None where no gate process is
    named for this life ($HBP_SELFCHANGE_SOCKET); ("", why) where it does not answer."""
    from brain.guard import gatekeeper

    path = os.environ.get(gatekeeper.SOCKET_ENV)
    if not path:
        return None
    try:
        status = gatekeeper.GateClient(path, Path.cwd()).status()
    except gatekeeper.GateError as error:
        return "", str(error)
    return str(status.get("where") or ""), str(status.get("where_why") or status.get("why") or "")


def check_containment(checklist: Checklist) -> None:
    """Whether the self-change gate's sandbox holds where its changes are tested: where the gate's
    own process says (in containers, the gate container beside the life), or, without one, here
    (probed: the accounts' gate runs on this machine). Skipped in any container but the life's:
    ./hbp check asks the gate itself."""
    from brain.guard import containment

    if in_containers() and os.getuid() != 10001:
        checklist.add("containment", SKIP, "in containers the self-change gate is a process of its own: "
                      "./hbp check asks it, and probes the life's own sandbox for its helpers")
        return

    gate = gate_where()
    if gate is not None and gate[0]:
        checklist.add("containment", OK, f"its changes are tested {'in the gate container' if gate[0] == containment.GATE else 'by the gate'}: "
                      f"{gate[1]}")
        return
    held, why = containment.available()
    if gate is not None:
        held, why = False, gate[1] or why
    if in_containers():
        hint = ("The gate container needs the gate's sandbox profiles: ./hbp setup spark (on by default: "
                "deploy/compose.selfchange.yaml), then ./hbp up; ./hbp check says what is missing "
                "(docs/self-change.md).")
    else:
        hint = ("Allow unprivileged user namespaces (Ubuntu 24.04: sudo sysctl "
                "kernel.apparmor_restrict_unprivileged_userns=0, your decision: it affects "
                "every program), or run with --self-change propose (docs/self-change.md).")
    checklist.add("containment", OK if held else FAIL, why, "" if held else hint)


def check_schedule(checklist: Checklist, crontab: Optional[str] = None,
                   systemctl: Optional[Callable[[str], str]] = None) -> None:
    """A cron entry or a systemd unit runs the life (its night inside it) or night.py."""
    if in_containers() and crontab is None and systemctl is None:
        checklist.add("night schedule", SKIP, "in containers: the night runs inside the life, whose container "
                      "restarts with the machine; the battery and the anchors run by the house's clock "
                      "(deploy/container/clock.py; ./hbp check sees them running)")
        return
    if crontab is None:
        try:
            crontab = subprocess.run(["crontab", "-l"], capture_output=True, text=True,
                                     timeout=10).stdout
        except (OSError, subprocess.TimeoutExpired):
            crontab = ""
    entries = [line for line in (crontab or "").splitlines()
               if line.strip() and not line.lstrip().startswith("#")
               and ("run_life.py" in line or "night.py" in line or "live_in_world.py" in line)]
    if systemctl is None:
        def systemctl(unit: str) -> str:
            found = ""
            for scope in (["--user"], []):         # your units, or the system's (deploy/accounts.sh)
                try:
                    found = subprocess.run(["systemctl", *scope, "is-enabled", unit],
                                           capture_output=True, text=True, timeout=10).stdout.strip()
                except (OSError, subprocess.TimeoutExpired):
                    found = ""
                if found == "enabled":
                    break
            return found
    units = [u for u in ("hbp-life.service", "hbp-night.timer") if systemctl(u) == "enabled"]
    if entries or units:
        checklist.add("night schedule", OK, "; ".join(units + [e.strip()[:90] for e in entries]))
    else:
        checklist.add("night schedule", FAIL, "no cron entry or systemd unit runs the life or the night",
                      "Install deploy/systemd/hbp-life.service (the life sleeps 01:00-05:00 "
                      "inside it), or deploy/cron/hbp.cron for night.py: see docs/setup.md.")


# ------------------------------------------------------------------ the life's own account
LIFE_ACCOUNT, RECORD_ACCOUNT, READERS = "hbp-life", "hbp-record", "hbp-research"
SYSTEM_UNITS = Path("/etc/systemd/system")
RECORD_ROOT = Path("/srv/hbp/research")
ANCHOR_HOURS = 26.0
#: The record's last whole walk (hbp-verify.timer, weekly) should be younger than this.
FULL_WALK_DAYS = 8.0


def account(name: str):
    """(uid, set of gids) of an account, or None when there is no such account."""
    import pwd

    try:
        entry = pwd.getpwnam(name)
    except KeyError:
        return None
    try:
        gids = set(os.getgrouplist(name, entry.pw_gid))
    except OSError:
        gids = {entry.pw_gid}
    return entry.pw_uid, gids


def readable_by(path: Path, uid: int, gids, bit: int = 4) -> bool:
    """Whether an account could read ``path`` by its mode bits and its folders' (ACLs and
    sandboxes aside): every folder above searchable, the file itself readable."""
    def allows(info, want: int) -> bool:
        if uid == 0:
            return True
        if info.st_uid == uid:
            return bool((info.st_mode >> 6) & want)
        if info.st_gid in gids:
            return bool((info.st_mode >> 3) & want)
        return bool(info.st_mode & want)

    path = Path(path).absolute()
    try:
        for folder in reversed(path.parents):
            if not allows(folder.stat(), 1):
                return False
        return allows(path.stat(), bit)
    except OSError:
        return False


def _unit(unit: str) -> dict:
    try:
        out = subprocess.run(["systemctl", "show", unit, "-p", "User", "-p", "MainPID", "-p",
                              "ProtectHome", "-p", "ActiveState", "-p", "LoadState"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def _process_uid(pid: int) -> Optional[int]:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("Uid:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def _process_args(pid: int) -> List[str]:
    """A process's command line (``/proc/<pid>/cmdline``: readable by every account)."""
    try:
        return [a for a in Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace").split("\0") if a]
    except OSError:
        return []


#: Where accounts.sh once put the life's copy of the world's admin token (it holds none now).
LIFE_ADMIN_TOKEN = Path("/srv/hbp/life/.config/hbp/world-admin-token")


def check_life_admin(checklist: Checklist, pid: int, life, admin_files: List[Path],
                     process_args: Callable[[int], List[str]] = _process_args,
                     readable: Callable[..., bool] = readable_by) -> None:
    """The life joins its world with its being token only (docs/security-review.md, H1, H5):
    a warning if its command line names the world's admin token, or if its account could
    read a copy (its own old one, or yours given with --admin-token-file)."""
    args = process_args(pid) if pid else []
    named = [a for a in args if a.split("=", 1)[0] in ("--admin-token", "--admin-token-file")]
    readable_copies = []
    for path in admin_files:
        try:
            path.lstat()
        except PermissionError:
            continue                                  # not ours to see: the life's own folder
        except OSError:
            continue
        if readable(path, life[0], life[1]):
            readable_copies.append(path)
    if named or readable_copies:
        where = f"its command line names {named[0]}" if named else f"it could read {readable_copies[0]}"
        checklist.add("life's world key", WARN, f"the life can read the world's admin token ({where}); it "
                      f"needs only its being token",
                      "take --admin-token(-file) out of LIFE_ARGS in /etc/hbp/life.env (sudoedit) for "
                      "--being-token-file /srv/hbp/life/.config/hbp/world-being-token; sudo deploy/accounts.sh "
                      "--owner $USER (takes its copy back); sudo systemctl restart hbp-life")
    else:
        checklist.add("life's world key", OK, "the life holds its being token only: its command line names "
                      "no admin token" + (", and it can read none of " + ", ".join(map(str, admin_files))
                                          if admin_files else ""))


#: The life's clone of the code in the accounts' way (deploy/accounts.sh): the self-change gate's.
LIFE_CODE = Path("/srv/hbp/life/human-brain-project")


def life_code_writable(repo: Path, uid: int, gids: Iterable[int]) -> str:
    """The first path of the life's code the account ``uid`` (in ``gids``) could change, by owner and
    mode (its home above it included: who may write the home may rename the clone), or "". The
    folders it writes in the clone (checkpoints, workspace, corpora, research, experiments) are its
    own, and not looked in; links are not followed."""
    from brain.guard.gatekeeper import DATA_FOLDERS

    groups = set(gids)

    def writable(info: os.stat_result) -> bool:
        return info.st_uid == uid or (info.st_gid in groups and info.st_mode & 0o020) or bool(info.st_mode & 0o002)

    for top in (repo.parent, repo):
        if writable(os.stat(top)):
            return str(top)
    for folder, dirs, files in os.walk(repo, followlinks=False):
        here = Path(folder)
        if here == repo:                                   # its own folders: not code
            dirs[:] = [d for d in dirs if d not in DATA_FOLDERS]
            files = [f for f in files if f not in DATA_FOLDERS]
        for name in dirs + files:
            try:
                info = os.lstat(here / name)
            except OSError:
                continue
            if not stat.S_ISLNK(info.st_mode) and writable(info):
                return str(here / name)
    return ""


#: The one list of the caches the libraries the life loads write (deploy/caches.env), the copy its
#: units read in the accounts' way (deploy/accounts.sh), and its own cache folder there.
CACHES = ROOT / "deploy" / "caches.env"
UNIT_CACHES = Path("/etc/hbp/caches.env")
LIFE_CACHE = Path("/srv/hbp/life/.cache")


def cache_names(source: Path = CACHES) -> List[str]:
    """The cache variables deploy/caches.env names, in its order."""
    return [line.split("=", 1)[0].strip() for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


def check_caches(checklist: Checklist, environ: Optional[Dict[str, str]] = None, unit_env: Path = UNIT_CACHES,
                 unit_dir: Path = SYSTEM_UNITS, life_cache: Path = LIFE_CACHE,
                 lookup: Callable[[str], object] = None) -> None:
    """Whether the life can keep the caches of the libraries it loads (torch, CUDA, Triton, the XDG
    folders: deploy/caches.env), its home being root's: run as the life (in its container: ./hbp
    check runs it there), every variable is set and its folder can be made and written; in the
    accounts' way, its units' copy (/etc/hbp/caches.env) names every one in its own .cache, which
    is its own. Skipped elsewhere: as anyone else in the containers, and single-user (the caches
    are in your own home)."""
    names = cache_names()
    environ = os.environ if environ is None else environ
    installed = (Path(unit_dir) / "hbp-life.service").exists() and not in_containers()
    if in_containers() and os.getuid() != 10001:
        checklist.add("caches", SKIP, "in containers the life's caches are checked as the life, in its container "
                      "(./hbp check)")
        return
    if installed:
        try:
            given = dict(line.split("=", 1) for line in Path(unit_env).read_text().splitlines()
                         if line.strip() and not line.startswith("#"))
        except (OSError, ValueError) as error:
            checklist.add("caches", FAIL, f"{unit_env} cannot be read ({error})",
                          "sudo deploy/accounts.sh --owner $USER (it writes it from deploy/caches.env)")
            return
        outside = [n for n in names if not str(given.get(n, "")).startswith(str(life_cache))]
        life = (lookup or account)(LIFE_ACCOUNT)
        owned = life is not None and Path(life_cache).is_dir() and Path(life_cache).stat().st_uid == life[0]
        if outside or not owned:
            checklist.add("caches", FAIL, (f"{unit_env} does not put {', '.join(outside[:4])} in {life_cache}"
                                           if outside else f"{life_cache} is not {LIFE_ACCOUNT}'s"),
                          "sudo deploy/accounts.sh --owner $USER")
        else:
            checklist.add("caches", OK, f"its units keep every library's cache in {life_cache}, its own")
        return
    if not any(n in environ for n in names):
        checklist.add("caches", SKIP, "single-user: the libraries' caches are in your own home")
        return
    problems = []
    for name in names:
        folder = environ.get(name)
        if not folder:
            problems.append(f"{name} is not set")
            continue
        try:
            Path(folder).mkdir(parents=True, exist_ok=True)
        except OSError as error:
            problems.append(f"{name}: {folder} cannot be made ({error.strerror})")
            continue
        if not os.access(folder, os.W_OK):
            problems.append(f"{name}: {folder} is not writable")
    if problems:
        checklist.add("caches", FAIL, "; ".join(problems[:4]) + (f" (and {len(problems) - 4} more)" if len(problems) > 4
                                                                   else ""),
                      "./hbp up (it writes the caches' env file from deploy/caches.env and provisions the life's .cache)")
    else:
        checklist.add("caches", OK, f"every library's cache in a folder it can write ({environ.get('XDG_CACHE_HOME')})")


def check_accounts(checklist: Checklist, record_root: Path = RECORD_ROOT,
                   socket_path: Optional[str] = None, anchors: Optional[Path] = None,
                   owner_paths: Optional[List[Path]] = None, unit_dir: Path = SYSTEM_UNITS,
                   unit: Callable[[str], dict] = _unit, lookup: Callable[[str], object] = account,
                   process_uid: Callable[[int], Optional[int]] = _process_uid,
                   readable: Callable[..., bool] = readable_by, now: Optional[float] = None,
                   process_args: Callable[[int], List[str]] = _process_args,
                   admin_files: Optional[List[Path]] = None, life_code: Path = LIFE_CODE) -> None:
    """The life under its own account and the record under another (docs/security-review.md,
    H1 and M8): which account the life runs as, what of the owner's it could read, whether
    it holds the world's admin token (``admin_files``: copies to look at, by default its
    old copy), whether it could change its own code (``life_code``: the self-change gate's
    account's alone to write), who owns the record, whom the record's writer lets write, and
    how old the newest anchor is."""
    installed = (Path(unit_dir) / "hbp-life.service").exists()
    contained = in_containers() and not installed
    life = lookup(LIFE_ACCOUNT)
    record_account = lookup(RECORD_ACCOUNT)
    if contained:
        checklist.add("life's account", SKIP, "in containers: ./hbp check inspects the life's container from "
                      "the host (its account, its internal network, its mounts, what it cannot reach)")
    elif not installed:
        checklist.add("life's account", SKIP, "the life's system units are not installed: it runs as "
                      "your own account (single-user). sudo deploy/accounts.sh --owner $USER "
                      "--install-units separates it (docs/setup.md)")
    else:
        props = unit("hbp-life.service")
        if life is None:
            checklist.add("life's account", FAIL, f"there is no account {LIFE_ACCOUNT}",
                          "sudo deploy/accounts.sh --owner $USER")
        elif not props:
            # No answer from systemd (it is not running here): its unit's User= and MainPID are
            # not known, which is not the same as the life running as root.
            checklist.add("life's account", WARN, "systemd did not answer (systemctl show "
                          "hbp-life.service): which account runs the life is not known here",
                          "Run this check on the Spark, where systemd runs the units.")
        elif props.get("User") != LIFE_ACCOUNT:
            checklist.add("life's account", FAIL, f"hbp-life.service runs as {props.get('User') or 'root'!r}",
                          "sudo deploy/accounts.sh --owner $USER --install-units (User=hbp-life)")
        else:
            pid = int(props.get("MainPID") or 0)
            running = process_uid(pid) if pid else None
            if pid and running == life[0]:
                checklist.add("life's account", OK, f"the life runs as {LIFE_ACCOUNT} (pid {pid})")
            elif pid and running is not None:
                checklist.add("life's account", FAIL, f"the life (pid {pid}) runs as uid {running}, not "
                              f"{LIFE_ACCOUNT} ({life[0]})", "sudo systemctl restart hbp-life.service")
            else:
                checklist.add("life's account", WARN, f"hbp-life.service runs as {LIFE_ACCOUNT}, but is "
                              f"not running now", "sudo systemctl enable --now hbp-life.service")
            home = Path.home()
            paths = owner_paths if owner_paths is not None else [home / ".config" / "hbp", home / ".brain"]
            if props.get("ProtectHome") in ("yes", "tmpfs", "true"):
                checklist.add("owner's tokens", OK, f"the life cannot see /home at all "
                              f"(ProtectHome={props['ProtectHome']})")
            else:
                exposed = []
                for root in paths:
                    files = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()] \
                        if root.is_dir() else []
                    exposed += [p for p in files if readable(p, life[0], life[1])]
                if exposed:
                    checklist.add("owner's tokens", FAIL, f"{LIFE_ACCOUNT} could read {len(exposed)} of "
                                  f"your files there, e.g. {exposed[0]}",
                                  "chmod -R go-rwx ~/.config/hbp ~/.brain, and ProtectHome=yes in "
                                  "hbp-life.service")
                else:
                    checklist.add("owner's tokens", OK, f"{LIFE_ACCOUNT} can read none of "
                                  f"{', '.join(str(p) for p in paths)}")
            check_life_admin(checklist, pid, life, [LIFE_ADMIN_TOKEN] if admin_files is None else admin_files,
                             process_args, readable)
            if Path(life_code).is_dir():
                found = life_code_writable(Path(life_code), life[0], life[1])
                checklist.add("life's code", FAIL if found else OK,
                              f"{LIFE_ACCOUNT} could change {found}: a change it kept could write its code past "
                              "the gate" if found else f"{LIFE_ACCOUNT} can write none of it (the self-change gate's "
                              "account's alone; its own folders in it excepted)",
                              "sudo deploy/accounts.sh --owner $USER (its home root's, its clone hbp-selfchange's)"
                              if found else "")
    record_root = Path(record_root)
    if installed or record_root.exists():
        _check_record_owner(checklist, record_root, life, record_account, readable)
    if installed or contained or socket_path:
        _check_writer(checklist, socket_path or os.environ.get("HBP_RECORD_SOCKET") or
                      "/run/hbp-record/record.sock", life, record_account)
    anchors = Path(anchors) if anchors is not None else record_root / "anchors.jsonl"
    if installed or contained or anchors.exists():
        _check_anchor(checklist, anchors, now)
    if (record_root / "days").is_dir():
        _check_chain(checklist, record_root, anchors, now, weekly=installed or contained)


def _check_record_owner(checklist: Checklist, root: Path, life, record_account,
                        readable: Callable[..., bool] = readable_by) -> None:
    """The record is the record's account's and nobody else's (its folder, its days, the
    newest day's file), its join tokens' folder is 0700, and the life's account cannot read the newest
    day."""
    import grp
    import pwd

    if not (root / "days").is_dir():
        checklist.add("record's owner", FAIL, f"{root} holds no record (no days/ folder)",
                      "sudo systemctl enable --now hbp-record.service (it makes it)")
        return
    newest = sorted((root / "days").glob("*.jsonl"))[-1:] or [root / "days"]
    wrong = []
    for path in [root, root / "days", *newest]:
        info = path.stat()
        try:
            owner = pwd.getpwuid(info.st_uid).pw_name
        except KeyError:
            owner = str(info.st_uid)
        try:
            group = grp.getgrgid(info.st_gid).gr_name
        except KeyError:
            group = str(info.st_gid)
        if owner != RECORD_ACCOUNT or info.st_mode & 0o007:
            wrong.append(f"{path} is {owner}:{group} {stat_mode(info.st_mode)}")
    join = root / "join"                 # the visitors' join tokens: the record account's alone
    try:
        info = join.lstat()
    except OSError:
        info = None
    if info is not None and (not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077):
        wrong.append(f"{join} (the join tokens) is {stat_mode(info.st_mode)}, not 0700")
    if wrong:
        checklist.add("record's owner", FAIL, "; ".join(wrong[:2]),
                      "sudo deploy/accounts.sh --owner $USER (re-applies hbp-record:hbp-research, 2750/0640, "
                      "join/ 0700 and its tokens 0600)")
        return
    if life is not None and any(readable(p, life[0], life[1]) for p in newest if p.is_file()):
        checklist.add("record's owner", FAIL, f"{LIFE_ACCOUNT} could read the record's files",
                      f"sudo gpasswd -d {LIFE_ACCOUNT} {READERS}; sudo deploy/accounts.sh --owner $USER")
        return
    checklist.add("record's owner", OK, f"{root} is {RECORD_ACCOUNT}'s, read by {READERS}; "
                  f"{LIFE_ACCOUNT} cannot read it")


def stat_mode(mode: int) -> str:
    """A file's permission bits as four octal digits (``0640``)."""
    return f"{mode & 0o7777:04o}"


def _check_writer(checklist: Checklist, socket_path: str, life, record_account) -> None:
    """The record's writer on ``socket_path``: it runs as the record's account (read from its
    peer credentials), and, asked hello, lets only the life's account write, does not let the life lift
    the welfare pause, and watches the welfare rules. A writer that refuses this account outright is
    right too."""
    import socket as sockets
    import struct

    conn = sockets.socket(sockets.AF_UNIX, sockets.SOCK_STREAM)
    conn.settimeout(10.0)
    try:
        conn.connect(socket_path)
    except OSError as error:
        conn.close()
        checklist.add("record's writer", FAIL, f"{socket_path} does not answer ({error})",
                      "sudo systemctl enable --now hbp-record.service; journalctl -u hbp-record")
        return
    try:
        _pid, uid, _gid = struct.unpack("3i", conn.getsockopt(sockets.SOL_SOCKET, sockets.SO_PEERCRED,
                                                              struct.calcsize("3i")))
        if record_account is not None and uid != record_account[0]:
            checklist.add("record's writer", FAIL, f"the writer at {socket_path} runs as uid {uid}, not "
                          f"{RECORD_ACCOUNT} ({record_account[0]})",
                          "sudo deploy/accounts.sh --owner $USER --install-units (User=hbp-record)")
            return
        from brain.research.recorder import MAX_REPLY, receive_message, send_message

        try:
            send_message(conn, {"op": "hello", "provenance": {}})
        except OSError:
            pass               # a writer that refuses this account says why and closes at once
        reply = receive_message(conn, MAX_REPLY) or {}
    except (OSError, ValueError, RuntimeError) as error:
        checklist.add("record's writer", FAIL, f"{socket_path}: {type(error).__name__}: {error}")
        return
    finally:
        conn.close()
    me = os.getuid()
    if not reply.get("ok"):
        kind = (reply.get("error") or {}).get("type")
        if kind == "Refused":
            checklist.add("record's writer", OK, f"runs as {RECORD_ACCOUNT}, and refuses this account "
                          f"(uid {me}), as it refuses every account but the life's and the owner's")
        else:
            checklist.add("record's writer", FAIL, f"it answered: {reply.get('error')}")
        return
    hello = reply.get("result") or {}
    allowed = hello.get("allowed") or {}
    writers = set(allowed.get("life") or [])
    expected = {life[0]} if life is not None else set()
    problems = []
    if life is not None and writers != expected:
        problems.append(f"it lets uid(s) {sorted(writers)} write, not only {LIFE_ACCOUNT} ({life[0]})")
    if life is not None and life[0] in set(allowed.get("admin") or []):
        problems.append(f"{LIFE_ACCOUNT} may lift the welfare pause")
    if not hello.get("welfare"):
        problems.append("it watches no welfare rules")
    if problems:
        checklist.add("record's writer", FAIL, "; ".join(problems),
                      "the writer's --life-user/--admin-user in hbp-record.service and HBP_OWNER in "
                      "/etc/hbp/record.env")
        return
    checklist.add("record's writer", OK, f"runs as {RECORD_ACCOUNT}; only {LIFE_ACCOUNT} writes, you (uid "
                  f"{me}, {hello.get('role')}) may also resume; any other account is refused (SO_PEERCRED); "
                  f"welfare watched there")


def _check_anchor(checklist: Checklist, path: Path, now: Optional[float]) -> None:
    """The newest daily anchor in the local copy at ``path`` is under ``ANCHOR_HOURS`` old;
    lines that are not anchors make it a warning."""
    from brain.research.anchor import parse, read_text

    try:
        found, problems = parse(read_text(path), str(path))
    except OSError as error:
        checklist.add("daily anchor", FAIL, f"{path}: {error}")
        return
    fix = ("ANCHOR_TARGETS in /etc/hbp/record.env; sudo systemctl enable --now hbp-anchor.timer; "
           "sudo systemctl start hbp-anchor.service; journalctl -u hbp-anchor")
    if in_containers():
        fix = ("./hbp setup spark --anchors HOST (the anchors' machine), ./hbp up; the first now: ./hbp record "
               "--net python -m brain.research.anchor push --root /srv/hbp/research --key "
               "/srv/hbp/record/.ssh/hbp-anchor --ssh hbp-anchor@anchors; ./hbp logs record-jobs")
    if not found:
        checklist.add("daily anchor", FAIL, f"no anchor in {path} yet: nothing shows the record was not "
                      f"rewritten", fix)
        return
    newest = max(found, key=lambda a: float(a["t"]))
    age = ((time.time() if now is None else now) - float(newest["t"])) / 3600.0
    if age > ANCHOR_HOURS:
        checklist.add("daily anchor", FAIL, f"the newest anchor (row {newest['seq']}) is {age:.0f} hours "
                      f"old", fix)
    else:
        extra = f"; {len(problems)} line(s) that are not anchors" if problems else ""
        checklist.add("daily anchor", WARN if problems else OK,
                      f"the newest anchor (row {newest['seq']}) is {age:.1f} hours old{extra}",
                      "python -m brain.research.anchor check --root ... --ssh ...: compare with the "
                      "other machine's log" if problems else "")


def _check_chain(checklist: Checklist, root: Path, anchors: Path, now: Optional[float],
                 weekly: bool = False) -> None:
    """The record's chain, checked the routine way through the local copy of the anchors
    (closed days the verified prefix vouches for by their digest, the rest row by row),
    and its last whole walk (``hbp-verify.timer``; ``weekly``: that timer is installed, so
    a missing or old one is said)."""
    from brain.research import verified
    from brain.research.anchor import parse, read_text, standing

    try:
        given, _ = parse(read_text(anchors))
    except OSError:
        given = []
    held, _ = standing(given)
    began = time.monotonic()
    walked = verified.walk(root, live=True, anchors=held)
    verdict = walked.as_verdict()
    fix = ("python -m brain.research.anchor check --root ... --ssh ... (it says between which anchors "
           "history changed; docs/research/capture.md)")
    if not verdict.ok:
        checklist.add("record's chain", FAIL, verdict.describe()[:400], fix)
        return
    said = f"intact: {verdict.rows} rows ({walked.how()})"
    full = walked.prefix.newest_full()
    if full is None:
        if weekly:
            checklist.add("record's chain", WARN, said + "; no whole walk kept yet",
                          ("the record-jobs container walks it each Sunday at 07:20 (./hbp logs record-jobs)" if in_containers()
                           else "sudo systemctl enable --now hbp-verify.timer (each Sunday: anchor check --full)"))
        else:
            checklist.add("record's chain", OK, said)
        return
    days = ((time.time() if now is None else now) - float(full.get("t") or 0)) / 86400.0
    when = f"the last whole walk, {days:.1f} days ago"
    if not full.get("ok"):
        checklist.add("record's chain", FAIL, f"{said}; but {when}, found: {str(full.get('problem'))[:300]}", fix)
    elif weekly and days > FULL_WALK_DAYS:
        checklist.add("record's chain", WARN, f"{said}; {when}, found it intact: older than "
                      f"{FULL_WALK_DAYS:g} days", "is record-jobs running? ./hbp logs record-jobs" if in_containers()
                      else "is hbp-verify.timer running? journalctl -u hbp-verify")
    else:
        checklist.add("record's chain", OK, f"{said}; {when}, found it intact ({time.monotonic() - began:.1f} s)")


# ------------------------------------------------------------------ its computer
def check_web(checklist: Checklist, socket_path: Optional[str] = None, timeout: float = 30.0,
              unit_dir: Path = SYSTEM_UNITS, lookup: Callable[[str], object] = None,
              probe: str = "clouds") -> None:
    """Its computer's read-only web gateway (docs/computer.md): it answers, lets the life's
    account ask, refuses a private target, and the house's SearXNG answers with safe search
    on. Skipped where no gateway is set up (it is the owner's choice to have one)."""
    from world.web_gateway import DEFAULT_SOCKET, GatewayError, GatewayRefused, WebClient, web_socket

    lookup = lookup or account
    path = socket_path or web_socket() or DEFAULT_SOCKET
    installed = (Path(unit_dir) / "hbp-web-gateway.service").exists()
    if socket_path is None and not installed and not Path(path).exists():
        checklist.add("web gateway", SKIP, "its computer has no web gateway here: it has no connection "
                      "(docs/computer.md says how to set one up)")
        return
    client = WebClient(path, timeout=timeout)
    try:
        hello = client.hello()
    except GatewayRefused as error:
        checklist.add("web gateway", WARN, f"it answers, and refused this account: {error}",
                      "run the check as the owner (admin_user in /etc/hbp/web-gateway.toml)")
        return
    except GatewayError as error:
        checklist.add("web gateway", FAIL, f"{path} does not answer ({error})",
                      "sudo systemctl enable --now hbp-web-gateway.service (docs/computer.md)")
        return
    life = lookup(LIFE_ACCOUNT) if installed else None
    allowed = (hello.get("allowed") or {}).get("life") or []
    if life is not None and life[0] not in allowed:
        checklist.add("web gateway", FAIL, f"it answers, but does not let {LIFE_ACCOUNT} (uid {life[0]}) ask "
                      f"(it lets {allowed})", "life_user = [\"hbp-life\"] in /etc/hbp/web-gateway.toml")
    else:
        remote = (f"; the look-ups on the gateway PC at {hello['remote']} (TLS with a pre-shared key"
                  + ("" if hello.get("reachable") else f": NOT reached, {hello.get('error')}") + ")"
                  if hello.get("remote") else "")
        checklist.add("web gateway", OK if not hello.get("remote") or hello.get("reachable") else FAIL,
                      f"answers at {path} and lets the life ask (uid(s) {allowed}); "
                      f"{hello.get('blocklist')} blocklist entries, {hello.get('names')} names stripped, "
                      f"robots.txt {'respected' if hello.get('robots') else 'ignored'}{remote}",
                      "" if not hello.get("remote") or hello.get("reachable") else
                      "./hbp check on the Spark and on the gateway PC (docs/computer.md, \"Where it runs\")")
    refused = client.open("http://192.168.1.1/")
    if refused.get("refused") and refused.get("code") == "private":
        checklist.add("web: private", OK, "refuses a home-network target (192.168.1.1)")
    else:
        checklist.add("web: private", FAIL, f"did not refuse a home-network target: {refused}",
                      "the gateway's code or settings were changed: reinstall world/web_gateway.py")
    if hello.get("safe_search") != "strict":
        checklist.add("searxng", WARN, f"safe search is {hello.get('safe_search')!r}, not strict",
                      "safe_search = \"strict\" in /etc/hbp/web-gateway.toml")
        return
    found = client.search(probe)
    if found.get("refused"):
        checklist.add("searxng", FAIL, f"a search was refused: {found.get('reason')}",
                      "sudo deploy/searxng/install.sh; sudo systemctl enable --now hbp-searxng.service")
    else:
        checklist.add("searxng", OK, f"answers with safe search strict ({found.get('count')} results for "
                      f"{probe!r})")


# ------------------------------------------------------------------ withdrawals
def _record_here(given: Path) -> Path:
    """The record to check: ``--record-root`` (the two-account default) when it is there,
    else ``research/`` (a single-user setup)."""
    return Path(given) if Path(given).exists() else Path("research")


_STOPPED_NOTE = re.compile(r"^forgetting ([A-Za-z]{1,3}[0-9]{1,6}) stopped part-way")


def check_withdrawals(checklist: Checklist, record_root: Path, checkpoint: Optional[Path] = None,
                      visitors_file: Optional[Path] = None, experiments: Optional[Path] = None) -> None:
    """Every withdrawal finished (``docs/research/governance.md``): no ``forget`` that
    stopped part-way (a ``note`` row saying so with no ``forget`` row after it, or a life
    pass's receipt that did not finish) — and, for one that did, where this account can
    still read their name (the registry, which changes last, still knows it: the record,
    the life's checkpoint folder and its forks, ``experiments``: default
    ``$HBP_EXPERIMENTS``, else ``experiments/``); every person marked withdrawn has a
    ``forget`` row, no join token or visitors-file entry, and every redacted copy is as
    its ``forget`` row committed. The record is read the routine way
    (``verified.read_indexed``): its forget rows, notes and redacted copies, where the anchored
    verified prefix says they are in each closed day it vouches for, and as a routine check
    walks the rest (every row when the chain does not verify)."""
    from brain.research import governance as gov
    from brain.research.participants import Registry, join_token_path
    from brain.research.verified import read_indexed, walk

    root = Path(record_root)
    if not (root / "days").is_dir():
        checklist.add("withdrawals", SKIP, f"no record at {root} (--record-root)")
        return
    registry = Registry.at(root)
    walked = walk(root, live=True)
    found = read_indexed(root, walked)
    forgotten: Dict[str, int] = {}
    stopped: Dict[str, int] = {}
    for row in found.rows:
        if row.get("kind") not in ("forget", "note"):
            continue
        data = row.get("data") or {}
        if row["kind"] == "forget" and data.get("pseudonym"):
            forgotten[str(data["pseudonym"])] = int(row["seq"])
        elif row["kind"] == "note":
            match = _STOPPED_NOTE.match(str(data.get("text") or ""))
            if match:
                stopped[match.group(1)] = int(row["seq"])
    unfinished = {p for p, seq in stopped.items() if forgotten.get(p, -1) < seq}
    life = gov.Stores(record=None, checkpoint=checkpoint) if checkpoint is not None else None
    try:
        for receipt in gov.receipts(life) if life is not None else []:
            pseudonym = str(receipt.get("pseudonym"))
            if receipt.get("status") != gov.DONE or pseudonym not in forgotten:
                unfinished.add(pseudonym)
    except OSError:
        life = None                                   # the life's folder is the life's account's
    problems = []
    for pseudonym in sorted(unfinished):
        name = next((key for key, entry in registry.people.items()
                     if entry.get("pseudonym") == pseudonym and not entry.get("withdrawn")), None)
        if experiments is None:
            from brain.research.fork import default_experiments

            experiments = default_experiments()
        places = [root, Path(experiments)] + ([life.folder] if life is not None and life.folder is not None else [])
        held = gov.scan([p for p in places if p.exists()], gov.Redactor([name])) if name else []
        problems.append(f"{pseudonym}'s withdrawal stopped part-way"
                        + (f" ({len(held)} file(s) here still hold their name)" if held else ""))
    withdrawn = sorted(str(e.get("pseudonym")) for e in registry.people.values() if e.get("withdrawn"))
    problems += [f"{p} is marked withdrawn, but no forget row says they were forgotten"
                 for p in withdrawn if p not in forgotten]

    def token_left(pseudonym: str) -> bool:
        try:
            return join_token_path(root, pseudonym).exists()
        except PermissionError:
            # join/ is the record account's alone (0700): as you, the registry says instead,
            # which keeps a token's digest exactly as long as the token (participants.py).
            return any(e.get("pseudonym") == pseudonym and e.get("join") for e in registry.people.values())

    problems += [f"{p}'s join token is still there ({join_token_path(root, p)})"
                 for p in withdrawn if token_left(p)]
    if visitors_file is None:
        from world.join_tokens import VISITORS_FILE as visitors_file
    visitors = Path(visitors_file)
    if visitors.is_file():
        try:
            listed = (json.loads(visitors.read_text(encoding="utf-8")).get("visitors") or {}).values()
            problems += [f"{entry.get('pseudonym')} withdrew but is still in {visitors}" for entry in listed
                         if isinstance(entry, dict) and entry.get("pseudonym") in withdrawn]
        except (OSError, ValueError, AttributeError) as error:
            problems.append(f"{visitors} cannot be read ({error})")
    redactions = gov.verify_redactions(root, walked)
    if not redactions.ok:
        problems.append(f"redacted copies: {redactions.problem}")
    if problems:
        first = sorted(unfinished)[0] if unfinished else "R0n"
        checklist.add("withdrawals", FAIL, "; ".join(problems[:3]) + (f" (and {len(problems) - 3} more)"
                                                                     if len(problems) > 3 else ""),
                      f"python -m brain.research.participants withdraw {first} (again: it finds done what "
                      f"is done and finishes the rest; the visitors file is written after it)")
        return
    checklist.add("withdrawals", OK, f"{len(withdrawn)} withdrawn, each forgotten (a forget row each, no join "
                  f"token left); every redacted copy as its forget row committed ({found.how})")


def check_disk(checklist: Checklist, checkpoints: Path, needed_gb: float = 60.0) -> None:
    """The space free where the checkpoints are (Docker's disk, in containers) against what a life
    needs (``needed_gb``)."""
    target = checkpoints if checkpoints.exists() else (checkpoints.parent if checkpoints.parent.exists()
                                                         else Path.cwd())
    free = shutil.disk_usage(target).free / 2 ** 30
    # In the containers the life's volumes are on Docker's disk: --checkpoint moves nothing.
    fix = ("Free space on Docker's disk (docker system df; docker info -f '{{.DockerRootDir}}' says where "
           "it is), or move Docker's data root to a larger disk." if in_containers() else
           "Free space there, or put the checkpoints on a larger disk (--checkpoint).")
    checklist.add("disk", OK if free >= needed_gb else FAIL,
                  f"{free:.0f} GiB free on {target} (a life needs ~{needed_gb:.0f})",
                  "" if free >= needed_gb else fix)


def machine_memory_gb() -> float:
    """The memory the brain trains in, in GB: the first CUDA device's, else the machine's
    (/proc/meminfo); 0 when neither is known."""
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 1e9
    except Exception:  # noqa: BLE001
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024 / 1e9
    except OSError:
        pass
    return 0.0


def check_memory(checklist: Checklist, cfg, batch: int, encode_here: bool = False,
                 gate_gb: Optional[float] = None) -> None:
    """Whether the life's brain fits this machine. Where the GPU shares the machine's memory
    (a DGX Spark): day and night, by ``brain.hardware.life_plan`` (the living brain, the
    night's trainer, its activations, both episodic stores, a fork, the gate container at
    its limit and the headroom the machine keeps). Elsewhere (a card, or the CPU) the
    training run alone against 90% of it, as before."""
    if cfg is None:
        checklist.add("memory budget", SKIP, "no brain configured (--preset/--checkpoint)")
        return
    from brain.hardware import eight_bit_available, life_plan, probe, training_memory

    machine = probe()
    have = machine_memory_gb()
    if not machine.unified:
        try:
            need = training_memory(cfg, batch, encoders_here=encode_here)["total_gb"]
        except Exception as error:  # noqa: BLE001
            checklist.add("memory budget", WARN, f"not estimated: {error}"[:200])
            return
        state = OK if need <= 0.9 * have else FAIL
        checklist.add("memory budget", state, f"training at batch {batch}: <= {need:.0f} GB of "
                      f"{have:.0f} GB here", "" if state == OK else
                      "Lower --batch-size, or a smaller preset; scripts/vram_probe.py measures it.")
        return
    eight, _ = eight_bit_available()
    try:
        plan = life_plan(cfg, eight_bit=eight, gate_gb=gate_gb, snapshots="disk",
                         machine_gb=have or None)
    except Exception as error:  # noqa: BLE001
        checklist.add("memory budget", WARN, f"not estimated: {error}"[:200],
                      "Its vocabulary is read from the teacher's tokenizer: fetch it "
                      "(./hbp fetch), or name a preset whose teacher is of the Qwen3.5 family.")
        return
    name, peak = plan["peak"]
    state = OK if plan["fits"] else FAIL
    checklist.add("memory budget", state,
                  f"{plan['trainable'] / 1e9:.2f}B: peak {peak:.0f} GB ({name}) of {plan['machine_gb']:.0f} GB "
                  f"here, headroom included; {plan['margin_gb']:+.0f} GB to spare"
                  + ("" if eight else "; NO 8-bit optimizer backend"),
                  "" if state == OK else
                  "A smaller preset (spark-donor), the 8-bit optimizer (pip install bitsandbytes), or "
                  "a smaller gate_memory; scripts/preflight.py --preset NAME prints every phase, and "
                  "docs/hardware.md has the table.")


def godot_version(text: str) -> Optional[Tuple[int, ...]]:
    """The version ``godot --version`` prints (``4.4.1.stable.official.49a5bc7b6``) as numbers
    to compare, ``(4, 4, 1)``; None when it does not start with MAJOR.MINOR. Each part is read
    whole, so 4.10 is after 4.9."""
    found = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", text.strip())
    return tuple(int(part) for part in found.groups() if part is not None) if found else None


def check_godot(checklist: Checklist) -> None:
    """On the world PC: a Godot binary (``GODOT_BIN``, on the PATH, or the one get_godot.py
    fetched) that runs and is 4.3 or newer."""
    sys.path.insert(0, str(ROOT / "world" / "realistic"))
    try:
        import get_godot
        found = os.environ.get("GODOT_BIN") or shutil.which("godot") or shutil.which("godot4") \
            or (str(get_godot.find_binary()) if get_godot.find_binary() else None)
    finally:
        sys.path.pop(0)
    if not found:
        checklist.add("godot", FAIL, "no Godot 4 binary",
                      "python world/realistic/get_godot.py (or install Godot 4.4 standard build)")
        return
    try:
        version = subprocess.run([found, "--headless", "--version"], capture_output=True,
                                 text=True, timeout=60).stdout.strip().splitlines()[-1]
    except (OSError, subprocess.TimeoutExpired, IndexError) as error:
        checklist.add("godot", FAIL, f"{found} does not run: {error}")
        return
    number = godot_version(version)
    good = number is not None and number >= (4, 3)
    checklist.add("godot", OK if good else FAIL, f"{found}: {version}",
                  "" if good else "Godot 4.3 or newer is needed (4.4+ for Jolt physics).")


def check_assets(checklist: Checklist) -> None:
    """The house is drawn as the project draws it; files of the owner's own, if they put any
    in world/realistic/assets/ and registered them (own_assets.py), replace their roles."""
    manifest = ROOT / "world" / "realistic" / "assets" / "manifest.json"
    if not manifest.exists():
        checklist.add("assets", OK, "the house's own look (no files of your own registered)")
        return
    try:
        data = json.loads(manifest.read_text())
        count = sum(len(v) for v in data.values() if isinstance(v, dict))
    except (OSError, ValueError):
        checklist.add("assets", WARN, f"{manifest} does not read",
                      "python world/realistic/own_assets.py (registers your files again)")
        return
    checklist.add("assets", OK, f"your own files: {count} registered in {manifest}")


def check_llama(checklist: Checklist, url: str = "http://127.0.0.1:8080") -> None:
    """On a phone: the local llama-server answers its /health within 3 seconds."""
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url.rstrip("/") + "/health", timeout=3) as response:
            checklist.add("llama-server", OK, f"{url}: {response.status}")
    except Exception as error:  # noqa: BLE001
        checklist.add("llama-server", FAIL, f"{url}: {error}"[:200],
                      "termux: pkg install llama-cpp; llama-server -m qwen3-1.7b-q4_k_m.gguf "
                      "--host 0.0.0.0 --port 8080 (0.0.0.0 to serve a person's mind to the "
                      "world PC; 127.0.0.1 for an aux brain only).")


#: Where the GPU PC's ASR host listens (``python -m world.asr_host``).
ASR_URL = "http://127.0.0.1:8300/v1"


def check_asr(checklist: Checklist, url: Optional[str] = None, world: Optional[str] = None,
              timeout: float = 60.0) -> None:
    """The visitors' spoken words. ``url``: the ASR host (``world/asr_host.py``) answers a
    second of synthetic sound, sent as the world sends a visitor's voice, with JSON.
    ``world``: the realistic world, asked ``hello``, says whether it was started with
    ``--asr`` (and whether it refused the address as off the home network)."""
    import array
    import io
    import math
    import urllib.request
    import wave

    from world.home_network import home_network, opener

    fix_host = ("On the GPU PC: python -m world.asr_host --port 8300 --device cuda "
                "(deploy/systemd/hbp-asr.service), with TCP 8300 open to the world PC.")
    if url:
        home, why = home_network(url)
        if not home:
            checklist.add("asr host", FAIL, f"{url}: {why}",
                          "Point it at the ASR host on the home network: the being's world "
                          "never reaches the internet.")
        else:
            tone = array.array("h", (int(8000 * math.sin(2 * math.pi * 220 * i / 16000))
                                     for i in range(16000)))
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as sound:
                sound.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                sound.writeframes(tone.tobytes())
            body = (b"--hbp-check\r\nContent-Disposition: form-data; name=\"file\"; "
                    b"filename=\"check.wav\"\r\nContent-Type: audio/wav\r\n\r\n" + buffer.getvalue()
                    + b"\r\n--hbp-check\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
                    b"whisper-1\r\n--hbp-check--\r\n")
            request = urllib.request.Request(
                url.rstrip("/") + "/audio/transcriptions", data=body, method="POST",
                headers={"Content-Type": "multipart/form-data; boundary=hbp-check"})
            began = time.monotonic()
            try:
                with opener().open(request, timeout=timeout) as response:
                    answer = json.loads(response.read().decode("utf-8"))
                if not isinstance(answer, dict) or not isinstance(answer.get("text"), str):
                    raise ValueError(f"no text in its answer: {str(answer)[:80]}")
                checklist.add("asr host", OK, f"{url}: answered a second of sound with JSON in "
                              f"{time.monotonic() - began:.2f} s")
            except Exception as error:  # noqa: BLE001
                checklist.add("asr host", FAIL, f"{url}: {type(error).__name__}: {error}"[:300],
                              fix_host)
    if world:
        from world.realistic_client import RealisticWorld, normalize_url

        client = RealisticWorld(normalize_url(world), timeout=3.0, reconnect=False, admin_token="")
        try:
            state = client.hello().get("asr")
        except Exception:  # noqa: BLE001 — the reference server has no admin messages
            state = None
        finally:
            client.close()
        if state == "on":
            checklist.add("world asr", OK, "visitors' spoken words become words (--asr)")
        elif state == "refused":
            checklist.add("world asr", FAIL, "its --asr address is not on the home network, so it "
                          "was refused: visitors' voices are heard as sound only",
                          "Restart the world with --asr http://<gpu-pc address>:8300/v1.")
        elif state == "off":
            checklist.add("world asr", WARN, "started without --asr: visitors' spoken words reach "
                          "the being as sound only, and the research record holds none of them",
                          "Restart the world with --asr http://<gpu-pc>:8300/v1 (" + fix_host + ")")
        else:
            checklist.add("world asr", SKIP, "the world does not say whether it transcribes "
                          "speech (the reference world has no microphone)")


def check_python(checklist: Checklist, psk: bool = True) -> None:
    """Python 3.11 or newer here and, where devices link (``psk``), built with TLS-PSK (3.13 and
    newer can be)."""
    import ssl

    version = ".".join(map(str, sys.version_info[:3]))
    has_psk = bool(getattr(ssl, "HAS_PSK", False))
    if sys.version_info < (3, 11):
        checklist.add("python", FAIL, version, "Python 3.11+ (3.13+ for the TLS-PSK links).")
    elif psk and not has_psk:
        checklist.add("python", FAIL, f"{version}: no TLS-PSK (enrolled devices cannot link)",
                      "Python 3.13+ built with OpenSSL PSK support.")
    else:
        checklist.add("python", OK, f"{version}" + (", TLS-PSK" if has_psk else ""))


# ------------------------------------------------------------------ running
def plan_config(args):
    """The brain ``--plan PRESET`` would make, for its memory plan alone: a new life's
    shape, its teacher's vocabulary, without its donor's or tokenizer's files (the plan
    counts them by size: ``brain.hardware.sized``). None without ``--plan``."""
    name = getattr(args, "plan", None)
    if not name:
        return None
    import dataclasses

    from brain.config import Config, apply_overrides, apply_preset
    from brain.teachers import choose_teacher

    cfg = apply_overrides(apply_preset(Config(), name), args.set)
    choice = choose_teacher(name, "auto")
    if choice is not None and cfg.tokenizer == "byte":
        cfg = dataclasses.replace(cfg, tokenizer=choice.tokenizer())
    return cfg


def _gigabytes(text: Optional[str]) -> Optional[float]:
    """Docker's ``16g`` (or ``512m``) as GB; None when not given."""
    if not text:
        return None
    text = str(text).strip().lower()
    scale = {"g": 2 ** 30, "m": 2 ** 20, "k": 2 ** 10}.get(text[-1:], None)
    try:
        return float(text[:-1]) * scale / 1e9 if scale else float(text) / 1e9
    except ValueError:
        return None


def run_checks(args, cfg=None) -> Checklist:
    """Every check ``args.role`` needs (only those --only names, when it names any), each guarded
    so that one that raises is a red line; returns the checklist. ``cfg``: the brain's settings, None
    when none could be read."""
    checklist = Checklist(only=tuple(n.strip() for n in (getattr(args, "only", "") or "").split(",") if n.strip()))
    role = args.role
    every = role == "all"
    spark, world_pc = every or role == "spark", every or role == "world"
    if spark or role == "gpu":
        _guard(checklist, "python", lambda: check_python(checklist))
    if args.world and (spark or world_pc):
        from world.realistic_client import admin_token_from, normalize_url

        sees = cfg is not None and "vision" in getattr(cfg, "modalities", ())
        owner = admin_token_from(args.admin_token_file, token=args.admin_token)
        _guard(checklist, "world server", lambda: check_world(checklist, args.world, sees=sees, admin_token=owner,
                                                              being_token_file=args.being_token_file))
        _guard(checklist, "world joins", lambda: check_joins(checklist, args.world, args.visitors_file))
        _guard(checklist, "admin token", lambda: check_admin(
            checklist, normalize_url(args.world),
            admin_token_from(args.admin_token_file, token=args.admin_token)))
    if spark or world_pc:
        _guard(checklist, "admin token file", lambda: check_token_file(checklist, args.admin_token_file))
        _guard(checklist, "being token file", lambda: check_token_file(checklist, args.being_token_file,
                                                                       "being token file"))
    if args.life and (spark or role == "all"):
        from world.hosting import owner_token

        key = owner_token(args.page_token_file, create=False) if args.page_token_file else ""
        _guard(checklist, "life's page", lambda: check_page(checklist, args.life, key))
    if spark:
        _guard(checklist, "feature hosts", lambda: check_feature_hosts(
            checklist, cfg, args.feature_wait, args.encode_on_coordinator))
        _guard(checklist, "teacher host", lambda: check_teacher(checklist, cfg))
        _guard(checklist, "aux brains", lambda: check_aux(checklist))
        _guard(checklist, "caches", lambda: check_caches(checklist))
        _guard(checklist, "containment", lambda: check_containment(checklist))
        _guard(checklist, "night schedule", lambda: check_schedule(checklist))
        _guard(checklist, "disk", lambda: check_disk(checklist, args.checkpoint.parent))
        _guard(checklist, "memory budget", lambda: check_memory(
            checklist, cfg if cfg is not None else plan_config(args), args.batch_size,
            args.encode_on_coordinator, gate_gb=_gigabytes(getattr(args, "gate_memory", None))))
        _guard(checklist, "withdrawals", lambda: check_withdrawals(
            checklist, _record_here(getattr(args, "record_root", RECORD_ROOT)), args.checkpoint,
            getattr(args, "visitors_file", None)))
        _guard(checklist, "life's account", lambda: check_accounts(
            checklist, getattr(args, "record_root", RECORD_ROOT), getattr(args, "record_socket", None),
            getattr(args, "anchors", None),
            admin_files=[LIFE_ADMIN_TOKEN] + ([Path(args.admin_token_file)] if getattr(args, "admin_token_file", None)
                                              else [])))
        _guard(checklist, "web gateway", lambda: check_web(checklist, getattr(args, "web_socket", None)))
    if world_pc:
        _guard(checklist, "godot", lambda: check_godot(checklist))
        _guard(checklist, "assets", lambda: check_assets(checklist))
    if spark or world_pc:
        _guard(checklist, "people's minds", lambda: check_minds(checklist, args.household))
    if role in ("phone", "all") and args.llama:
        _guard(checklist, "llama-server", lambda: check_llama(checklist, args.llama))
    if role == "gpu":
        _guard(checklist, "disk", lambda: check_disk(checklist, Path.home(), needed_gb=30.0))
    if role in ("gpu", "world", "all"):
        asr = getattr(args, "asr", None)
        _guard(checklist, "asr", lambda: check_asr(
            checklist, asr or (None if role == "world" else ASR_URL), args.world if world_pc else None))
    return checklist


def main(argv=None) -> int:
    """Runs the checks for --role and prints the green and red list, the fix under each red line.
    Returns 1 when anything is red, else 0. Nothing is changed."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--role", choices=ROLES, default="spark")
    parser.add_argument("--world", default=None, help="the world server (ws://worldpc:8800)")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/life.pt"))
    parser.add_argument("--preset", default=None)
    parser.add_argument("--set", action="append", metavar="field=value")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--plan", default=None, metavar="PRESET",
                        help="the preset whose memory plan to hold this machine to, when no "
                             "checkpoint gives the brain (./hbp check passes the Spark's)")
    parser.add_argument("--gate-memory", default=None,
                        help="the gate container's memory limit (./hbp's gate_memory, 16g)")
    parser.add_argument("--household", type=Path, default=None,
                        help="the household file whose people's models are checked "
                             "(default world/household.json)")
    parser.add_argument("--feature-wait", type=float, default=10.0,
                        help="seconds to listen for feature hosts")
    parser.add_argument("--encode-on-coordinator", action="store_true")
    parser.add_argument("--admin-token", default="", help="the realistic world's admin token")
    parser.add_argument("--admin-token-file", type=Path, default=None,
                        help="the owner-only file holding it (checked: present, owner-only)")
    parser.add_argument("--being-token-file", type=Path, default=None,
                        help="the life's copy of the world's being token (checked: present, "
                             "owner-only, and the world takes it)")
    parser.add_argument("--visitors-file", type=Path, default=None,
                        help="the visitors file (default world/visitors.json): a researcher's name "
                             "from it must be refused without their join token")
    parser.add_argument("--life", default=None,
                        help="the life's page (http://spark:8080): it must refuse requests without "
                             "the owner's page token")
    parser.add_argument("--page-token-file", type=Path, default=None,
                        help="the owner's page token (research/.page-token), to check it opens the page")
    parser.add_argument("--llama", default="http://127.0.0.1:8080",
                        help="phone role: the local llama-server")
    parser.add_argument("--asr", default=None,
                        help=f"the ASR host to probe (gpu role default {ASR_URL}; on the world "
                             "PC, the address the world was given)")
    parser.add_argument("--record-root", type=Path, default=RECORD_ROOT,
                        help=f"the research record written by its own account (default {RECORD_ROOT})")
    parser.add_argument("--record-socket", default=None,
                        help="the record's writer (default $HBP_RECORD_SOCKET, else "
                             "/run/hbp-record/record.sock)")
    parser.add_argument("--anchors", type=Path, default=None,
                        help="the local copy of the daily anchors (default <record-root>/anchors.jsonl)")
    parser.add_argument("--web-socket", default=None,
                        help="its computer's web gateway's socket (default $HBP_WEB_SOCKET, else "
                             "/run/hbp-web/web.sock; docs/computer.md)")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--only", default="",
                        help="only these checks, by name, comma-separated (./hbp check runs \"teacher host,"
                             "feature hosts,aux brains\" in the life's own container, where its devices are)")
    from brain import modalities

    modalities.add_argument(parser)
    args = parser.parse_args(argv)
    cfg = None
    if args.preset or args.checkpoint.exists() or (args.set and not args.plan):
        try:
            from brain.cli import load_config

            cfg = load_config(args.checkpoint, args.set, args.preset)
        except (Exception, SystemExit) as error:  # noqa: BLE001 — report, do not stop
            print(f"(the brain's configuration could not be read: {error}; the checks that "
                  f"need it are skipped)")
    checklist = run_checks(args, cfg)
    print(f"System check — {args.role}" + (f" · world {args.world}" if args.world else ""))
    for line in checklist.lines(color=sys.stdout.isatty() and not args.no_color):
        print(line)
    reds = checklist.failures
    print(f"\n{'All green.' if not reds else f'{reds} red: fix them before the life starts.'}")
    return 1 if reds else 0


if __name__ == "__main__":
    sys.exit(main())
