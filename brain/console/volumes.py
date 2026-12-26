"""A move's steps on real machines: the part's Docker volumes and containers (``move.py`` orders them).

``DockerSource`` is the machine a part leaves (the main machine's manager, as the owner):
whether now is a quiet moment, the part's containers stopped and started again, each of its
volumes packed by the image's own ``python -m brain.console.move pack`` as root in a container
with no network and the volume read-only, the record's newest row, the move's steps in the
record. ``DockerLanding`` is the destination's agent's side: the pieces received into its own
folder, each volume landed into a staging volume of its own, verified there by the image (the
checkpoint loaded with torch), swapped into the part's own volume only when that is empty,
started with ``./hbp up``, and, should anything fail, its staging discarded and the part stopped
there again (its volumes kept: nothing here deletes a volume that may hold what was lived).

Both act through ``./hbp`` (``H``: the module, with its settings, compose and images), standard
library only, as the owner.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import move as MV
from .. import placement as P


def _image(H, cfg: dict) -> str:
    """The image whose code packs, lands and verifies (this machine's own)."""
    images = [i for i in H.images_for(cfg) if i.startswith("hbp:")]
    return images[0] if images else f"hbp:{H.image_tag(cfg)}"


def _in_image(H, cfg: dict, mounts: List[str], words: List[str], entry: str = "python") -> subprocess.CompletedProcess:
    """``words`` in a fresh container of the image, as root, with no network and only ``mounts``."""
    command = ["docker", "run", "--rm", "--network", "none", "--user", "0:0", "--entrypoint", entry,
               "-w", "/opt/hbp/code", *[w for m in mounts for w in ("-v", m)], _image(H, cfg), *words]
    return subprocess.run(command, capture_output=True, text=True, timeout=6 * 3600)


def _json_of(done: subprocess.CompletedProcess) -> Dict[str, object]:
    """The last JSON line a step printed, or why there is none."""
    for line in reversed((done.stdout or "").splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    return {"ok": False, "why": (done.stderr or done.stdout or "no answer").strip()[-400:]}


#: The containers a move never stops where the part leaves: the door, whose stream carries the agents'
#: link to the console's manager (``commands.door_stream``), the move's own way to its destination.
#: It holds nothing of the life; ``./hbp up`` keeps it from starting once the life has moved away.
KEPT = ("door",)


def _services(H, cfg: dict, role: str) -> List[str]:
    """The part's containers that this machine's settings run."""
    profiles = set(H.role_profiles(cfg))
    wanted = list(P.SERVICES.get(role, ()))
    if role == "brain" and "spark" not in profiles:
        return []
    if role == "world" and "world" not in profiles:
        return []
    return wanted


class DockerSource(MV.Source):
    """The machine a part leaves (the module docstring)."""

    def __init__(self, H, cfg: dict, home: Path, record):
        self.H, self.cfg, self.home, self._record = H, cfg, Path(home), record

    def quiet(self, role: str) -> str:
        """Never in the life's night, never while it is away on a trip."""
        H = self.H
        if H.away(self.home):
            return "the life is away on a training trip: ./hbp trip home first"
        now = H.house_now()
        if role == "brain" and H.in_night(self.cfg, now):
            return (f"it is {now:%H:%M} on the house's clock, inside its night ({H.night_window(self.cfg)[2]}): a move "
                    f"waits for a quiet moment, after the night")
        return ""

    def stop(self, role: str) -> None:
        """``docker compose stop`` its containers (the life saves as it stops: SIGINT, two minutes), but
        the door (``KEPT``): the move's own link to the destination's agent comes in through it."""
        services = [s for s in _services(self.H, self.cfg, role) if s not in KEPT]
        if services:
            subprocess.run([*self.H.compose(self.cfg, self.home, self.H.role_profiles(self.cfg)), "stop", *services],
                           capture_output=True, text=True, timeout=900)

    def start(self, role: str) -> None:
        """``docker compose start`` its containers again (those ``stop`` stopped)."""
        services = [s for s in _services(self.H, self.cfg, role) if s not in KEPT]
        if services:
            subprocess.run([*self.H.compose(self.cfg, self.home, self.H.role_profiles(self.cfg)), "start", *services],
                           capture_output=True, text=True, timeout=900)

    def pack(self, volume: str, folder: Path) -> Dict[str, object]:
        """One volume into ``folder/<volume>.tar`` by the image, as root, the volume read-only; the tar
        given to the owner after."""
        folder = Path(folder)
        name = f"{self.cfg['project']}_{volume}"
        done = _in_image(self.H, self.cfg, [f"{name}:/v:ro", f"{folder}:/out"],
                         ["-m", "brain.console.move", "pack", "--root", "/v", "--out", f"/out/{volume}.tar",
                          "--volume", volume])
        manifest = _json_of(done)
        if "tar" not in manifest:
            raise MV.MoveError(f"{volume} was not packed: {manifest.get('why')}")
        uid, gid = int(self.cfg["owner"]["uid"]), int(self.cfg["owner"]["gid"])
        _in_image(self.H, self.cfg, [f"{folder}:/out"], ["-c", f"chown {uid}:{gid} /out/{volume}.tar"], entry="sh")
        return manifest

    def mark_moved(self, role: str, machine: str, ident: str) -> None:
        """After a move is done: a note in each of the part's volumes here (``move.MARK``, state ``moved``)
        that what it holds moved to ``machine`` by move ``ident``: ./hbp here then refuses to act on it as
        the life (up, trip out, enrol, the backup, restore), whatever its settings say; never deleted."""
        note = json.dumps({"id": ident, "role": role, "state": "moved", "to": machine})
        for volume in MV.VOLUMES.get(role, ()):
            _in_image(self.H, self.cfg, [f"{self.cfg['project']}_{volume}:/v"],
                      ["-m", "brain.console.move", "mark", "--root", "/v", "--note", note])

    def head(self) -> Dict[str, object]:
        """The record's newest row, read from its volume by the image."""
        done = _in_image(self.H, self.cfg, [f"{self.cfg['project']}_{MV.RECORD}:/v:ro"],
                         ["-c", "import json; from brain.trip import record_head; print(json.dumps(record_head('/v')))"])
        found = _json_of(done)
        return found if "seq" in found else {}

    def record(self, step: str, data: Dict[str, object]) -> str:
        """The move's step into the record, as the owner's (``record.py`` through ``./hbp owner``)."""
        return self._record(step, data)


#: Where the destination keeps its plan as it was before a move's start (``DockerLanding.start``).
PLAN_BEFORE = "plan-before.json"
#: The copies a move landed here that do not live here (``held``): the part's containers never start.
HELD = "held.json"


def held(home: Path) -> Dict[str, Dict[str, object]]:
    """The parts whose copy a move landed here but which do not live here (``move/held.json``: each one's
    move id and why): a move that failed after it put its copy in place. ``./hbp up`` here starts none of
    their containers (``scale_away``), so such a copy is never started; the same move asked again takes its
    place where it never lived on."""
    try:
        value = json.loads((Path(home) / "move" / HELD).read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _set_held(home: Path, role: str, entry: Optional[Dict[str, object]]) -> None:
    """``role``'s entry in ``held`` set (or, with None, taken out)."""
    from .agent import _private

    known = held(home)
    if entry is None:
        if role not in known:
            return
        known.pop(role)
    else:
        known[role] = entry
    _private(Path(home) / "move" / HELD, json.dumps(known, indent=1).encode())


class DockerLanding:
    """The destination's side of a move, for its agent (the module docstring): ``step`` answers each."""

    def __init__(self, H, home: Path):
        self.H, self.home = H, Path(home)
        self.incoming = self.home / "move" / "incoming"

    def _cfg(self) -> dict:
        """This machine's settings, read now."""
        return self.H.load(self.home)

    def _volume(self, cfg: dict, volume: str, staging: bool = False) -> str:
        """A volume's name here: the part's own, or its staging copy."""
        return f"{cfg['project']}_{'moving-' if staging else ''}{volume}"

    def _empty(self, cfg: dict, name: str) -> bool:
        """Whether volume ``name`` is absent or holds nothing."""
        if subprocess.run(["docker", "volume", "inspect", name], capture_output=True).returncode != 0:
            return True
        done = _in_image(self.H, cfg, [f"{name}:/v:ro"], ["-c", "ls -A /v | head -1"], entry="sh")
        return not done.stdout.strip()

    def _mark(self, cfg: dict, name: str) -> Dict[str, object]:
        """The note a move left in volume ``name`` (``move.MARK``), {} without one."""
        done = _in_image(self.H, cfg, [f"{name}:/v:ro"], ["-c", f"cat /v/{MV.MARK} 2>/dev/null || true"], entry="sh")
        try:
            note = json.loads(done.stdout or "{}")
        except ValueError:
            return {}
        return note if isinstance(note, dict) else {}

    def _ours(self, cfg: dict, volume: str, ident: object) -> bool:
        """Whether volume ``volume`` here holds the copy move ``ident`` landed (its note says so)."""
        note = self._mark(cfg, self._volume(cfg, volume))
        return bool(ident) and note.get("id") == ident and note.get("state") == "landed"

    def step(self, step: str, data: Dict[str, object], body: bytes = b"") -> Dict[str, object]:
        """One step (``move.py``'s), by name; any other is refused, and so is a step that names a volume
        a move does not carry (``move.VOLUMES``), before it acts."""
        handlers = {"check": self.check, "receive": self.receive, "land": self.land, "verify": self.verify,
                    "swap": self.swap, "start": self.start, "running": self.running, "discard": self.discard}
        if step not in handlers:
            return {"ok": False, "why": f"no move step {step[:40]!r}"}
        named = [*(data.get("manifests") or {}), *(data.get("volumes") or [])] if isinstance(data, dict) else [None]
        carried = {v for vs in MV.VOLUMES.values() for v in vs}
        strange = [str(v)[:60] for v in named if v not in carried]
        if strange:
            return {"ok": False, "why": f"{', '.join(strange)}: not a volume a move carries"}
        try:
            return handlers[step](data, body) if step == "receive" else handlers[step](data)
        except (OSError, ValueError, subprocess.SubprocessError, MV.MoveError) as error:
            return {"ok": False, "why": f"{type(error).__name__}: {error}"}

    def check(self, data: Dict[str, object]) -> Dict[str, object]:
        """Set up for the part (its role in ./hbp setup), its volumes empty, the room it has."""
        cfg = self._cfg()
        role = str(data.get("role"))
        need = {"brain": "spark", "world": "world"}.get(role)
        if need is None or need not in self.H.roles_of(cfg):
            # Set up without provisioning: ./hbp setup (without --no-build) and ./hbp up fill the part's
            # volumes with their own tokens and clone, and a move lands only in empty ones.
            return {"ok": False, "why": f"this machine is not set up for the {role} (./hbp setup {need} --no-build "
                                        f"here first, then ./hbp build: not ./hbp up, nor setup without --no-build, "
                                        f"which fill the volumes the move must find empty)"}
        taken = [v for v in data.get("volumes") or [] if not self._empty(cfg, self._volume(cfg, str(v)))
                 and not self._ours(cfg, str(v), data.get("id"))]
        if taken:
            return {"ok": False, "why": f"it holds a {role} already ({', '.join(taken)}): never overwritten"}
        self.incoming.mkdir(parents=True, exist_ok=True)
        os.chmod(self.incoming, 0o700)
        free = shutil.disk_usage(self.incoming).free
        return {"ok": True, "free_gb": round(free / 1e9, 1)}

    def receive(self, data: Dict[str, object], body: bytes) -> Dict[str, object]:
        """A piece of a volume's tar, at its offset; the last answers the whole tar's digest."""
        volume = str(data.get("volume"))
        if volume not in {v for vs in MV.VOLUMES.values() for v in vs}:
            return {"ok": False, "why": f"{volume!r} is not a volume a move carries"}
        self.incoming.mkdir(parents=True, exist_ok=True)
        file = self.incoming / f"{volume}.tar"
        offset = int(data.get("offset") or 0)
        have = file.stat().st_size if file.exists() else 0
        if offset == 0 and have:
            file.unlink()
            have = 0
        if offset != have:
            return {"ok": False, "why": f"a piece at {offset}, but {have} bytes are here"}
        with open(file, "ab") as handle:
            handle.write(body)
        if data.get("last"):
            return {"ok": True, "tar": MV.digest(file)}
        return {"ok": True}

    def land(self, data: Dict[str, object]) -> Dict[str, object]:
        """Each volume into a fresh staging volume, by the image, as root."""
        cfg = self._cfg()
        for volume, manifest in (data.get("manifests") or {}).items():
            (self.incoming / f"{volume}.manifest.json").write_text(json.dumps(manifest))
            staging = self._volume(cfg, volume, staging=True)
            subprocess.run(["docker", "volume", "rm", "-f", staging], capture_output=True)
            subprocess.run(["docker", "volume", "create", staging], capture_output=True, check=True)
            said = _json_of(_in_image(self.H, cfg, [f"{staging}:/v", f"{self.incoming}:/in:ro"],
                                      ["-m", "brain.console.move", "land", "--tar", f"/in/{volume}.tar", "--root", "/v"]))
            if "members" not in said:
                return {"ok": False, "why": f"{volume}: {said.get('why')}"}
        return {"ok": True}

    def verify(self, data: Dict[str, object]) -> Dict[str, object]:
        """Each staged volume checked by the image against what left."""
        cfg = self._cfg()
        problems: List[str] = []
        for volume in (data.get("manifests") or {}):
            said = _json_of(_in_image(self.H, cfg, [f"{self._volume(cfg, volume, True)}:/v:ro", f"{self.incoming}:/in:ro"],
                                      ["-m", "brain.console.move", "verify", "--root", "/v", "--manifest",
                                       f"/in/{volume}.manifest.json"]))
            problems += [f"{volume}: {p}" for p in said.get("problems") or ([said.get("why")] if not said.get("ok") else [])]
        return {"ok": not problems, "problems": problems}

    def swap(self, data: Dict[str, object]) -> Dict[str, object]:
        """Each checked copy into the part's own volume, made as compose makes it, when that is empty, or
        holds this same move's (``data["id"]``) copy from before, still as it landed (it never lived on
        here: ``move unchanged``), which this one replaces; anything else is never overwritten. Each copy
        is left a note of the move and what it landed (``move.MARK``)."""
        cfg = self._cfg()
        ident = data.get("id")
        role = "brain" if any(v in MV.VOLUMES["brain"] for v in data.get("volumes") or []) else "world"
        for volume in data.get("volumes") or []:
            real = self._volume(cfg, str(volume))
            if not self._empty(cfg, real):
                note = self._mark(cfg, real)
                if not (ident and note.get("id") == ident and note.get("state") == "landed"):
                    return {"ok": False, "why": f"{real} is not empty: never overwritten"}
                still = _json_of(_in_image(self.H, cfg, [f"{real}:/v:ro"], ["-m", "brain.console.move", "unchanged",
                                                                           "--root", "/v", "--digest",
                                                                           str(note.get("digest"))]))
                if not still.get("ok"):
                    return {"ok": False, "why": f"{real} holds this move's earlier copy, which lived on here after "
                                                f"that move's start: never started, never overwritten (look at it, "
                                                f"and remove it by hand if it is not to be kept)"}
                _in_image(self.H, cfg, [f"{real}:/v"], ["-c", "find /v -mindepth 1 -delete"], entry="sh")
            subprocess.run(["docker", "volume", "create", "--label", f"com.docker.compose.project={cfg['project']}",
                            "--label", f"com.docker.compose.volume={volume}", real], capture_output=True, check=True)
            done = _in_image(self.H, cfg, [f"{self._volume(cfg, str(volume), True)}:/from:ro", f"{real}:/to"],
                             ["-c", "cp -a /from/. /to/"], entry="sh")
            if done.returncode != 0:
                return {"ok": False, "why": f"{volume}: {done.stderr.strip()[-300:]}"}
            try:
                landed = json.loads((self.incoming / f"{volume}.manifest.json").read_text())
            except (OSError, ValueError):
                landed = {}
            note = json.dumps({"id": ident, "role": role, "state": "landed",
                               "digest": MV.files_digest(dict(landed.get("files") or {}))})
            _in_image(self.H, cfg, [f"{real}:/v"], ["-m", "brain.console.move", "mark", "--root", "/v", "--note", note])
        return {"ok": True}

    def start(self, data: Dict[str, object]) -> Dict[str, object]:
        """``./hbp up`` here: the part starts from its own volumes, as the move places it (``data["plan"]``,
        the plan with the part here, kept as this machine's copy; the copy it had is set aside, for
        ``discard`` to put back should the move fail after)."""
        role = str(data.get("role"))
        kept = held(self.home).get(role)
        if kept and kept.get("id") != data.get("id"):
            return {"ok": False, "why": f"a copy of the {role} another move landed here is kept, never started "
                                        f"({kept.get('id')}): not started"}
        _set_held(self.home, role, None)                      # this move's copy: it may start now
        forget_moved(self.home, role)                         # it lives here again, if it ever left
        plan = data.get("plan")
        if plan:
            cfg = self._cfg()
            names = P.names_here((cfg.get("spark") or {}).get("address") or "", self.home)
            if not isinstance(plan, dict) or P.check(plan) or str(data.get("role")) not in P.placed_here(plan, names):
                return {"ok": False, "why": "the plan the move sent does not place it here: not started"}
            before = self.home / "move" / PLAN_BEFORE
            if not before.exists():
                from .agent import _private

                _private(before, json.dumps(P.load(self.home)).encode())
            P.save(self.home, plan, by=f"./hbp move {data.get('role')}, on its way here")
        done = subprocess.run([sys.executable, str(self.H.REPO / "hbp"), "up"], capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=3600, env=dict(os.environ, HBP_HOME=str(self.home)))
        if done.returncode != 0:
            return {"ok": False, "why": (done.stderr or done.stdout).strip()[-400:]}
        return {"ok": True}

    def running(self, data: Dict[str, object]) -> Dict[str, object]:
        """The life: its record's head past the row it left with; the world: its container running."""
        cfg = self._cfg()
        if data.get("role") == "brain":
            done = _in_image(self.H, cfg, [f"{self._volume(cfg, MV.RECORD)}:/v:ro"],
                             ["-c", "import json; from brain.trip import record_head; print(json.dumps(record_head('/v')))"])
            head = _json_of(done)
            left = int((data.get("head") or {}).get("seq") or -1)
            if int(head.get("seq", -1)) > left:
                return {"ok": True, "seq": head["seq"]}
            return {"ok": False, "why": f"no new row yet (still {head.get('seq')})"}
        done = subprocess.run([*self.H.compose(cfg, self.home, self.H.role_profiles(cfg)), "ps", "--status", "running",
                               "--services"], capture_output=True, text=True)
        return {"ok": "world" in done.stdout.split(), "why": "the world is not running yet"}

    def discard(self, data: Dict[str, object]) -> Dict[str, object]:
        """The staging volumes and the tars removed (copies: the part's own volumes are untouched where it
        left). After a failed start, the part stopped here first and this machine's plan put back as it
        was before the move (``start`` set it aside), so no later ``./hbp up`` here starts the copy it
        kept; its volumes here are kept. After a move that is done (``staging_only``), the plan stays."""
        cfg = self._cfg()
        before = self.home / "move" / PLAN_BEFORE
        role = "brain" if any(v in MV.VOLUMES["brain"] for v in data.get("volumes") or []) else "world"
        if data.get("staging_only") and data.get("id"):
            # Done: the copy lives here now; the move's notes in it go.
            for volume in data.get("volumes") or []:
                real = self._volume(cfg, str(volume))
                if self._ours(cfg, str(volume), data.get("id")):
                    _in_image(self.H, cfg, [f"{real}:/v"], ["-c", f"rm -f /v/{MV.MARK}"], entry="sh")
            _set_held(self.home, role, None)
        if not data.get("staging_only"):
            services = _services(self.H, cfg, role)
            if services:
                subprocess.run([*self.H.compose(cfg, self.home, self.H.role_profiles(cfg)), "stop", *services],
                               capture_output=True, text=True, timeout=900)
            if data.get("id") and any(self._ours(cfg, str(v), data.get("id")) for v in data.get("volumes") or []):
                # Its copy was put in place: kept, and never started here (./hbp up scales it away), until the
                # same move, asked again, takes its place or brings it to life.
                _set_held(self.home, role, {"id": data.get("id"), "why": "a move that did not finish landed it"})
            if before.exists():
                kept = json.loads(before.read_text() or "{}")
                if kept:
                    P.save(self.home, kept, by=str(kept.get("by") or "put back after a move that failed"))
                else:
                    P.path(self.home).unlink(missing_ok=True)
        before.unlink(missing_ok=True)
        for volume in data.get("volumes") or []:
            subprocess.run(["docker", "volume", "rm", "-f", self._volume(cfg, str(volume), True)], capture_output=True)
        shutil.rmtree(self.incoming, ignore_errors=True)
        return {"ok": True}


#: The moves begun here that put a copy in place there and did not finish (``pending``).
PENDING = "pending.json"


def pending(home: Path) -> Dict[str, Dict[str, object]]:
    """The moves of a part begun here that did not finish after their copy was put in place there
    (``move/pending.json``: each part's move id and machine): the same move asked again takes that id,
    so that the copy there is known as its own."""
    try:
        value = json.loads((Path(home) / "move" / PENDING).read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def move_id(home: Path, role: str, machine: str) -> str:
    """The id a move of ``role`` to ``machine`` goes by: the one it had, when the same move did not finish
    after its copy was put in place there (``pending``), else a new one (``move.new_id``)."""
    begun = pending(home).get(role) or {}
    return str(begun["id"]) if begun.get("machine") == machine and begun.get("id") else MV.new_id(role, machine)


def set_pending(home: Path, role: str, entry: Optional[Dict[str, object]]) -> None:
    """``role``'s entry in ``pending`` set (or, with None, taken out)."""
    from .agent import _private

    known = pending(home)
    if entry is None:
        known.pop(role, None)
    else:
        known[role] = entry
    _private(Path(home) / "move" / PENDING, json.dumps(known, indent=1).encode())


def moved_away(home: Path) -> Dict[str, Dict[str, object]]:
    """The parts that moved from this machine to another (``move/moved.json``): each one's
    destination and its move's id. ``./hbp up`` here starts none of their containers again."""
    try:
        value = json.loads((Path(home) / "move" / "moved.json").read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def mark_moved(home: Path, role: str, machine: str, ident: str) -> None:
    """Say that ``role`` moved from here to ``machine`` (``moved_away``)."""
    from .agent import _private

    known = moved_away(home)
    known[role] = {"to": machine, "id": ident}
    _private(Path(home) / "move" / "moved.json", json.dumps(known, indent=1).encode())


def forget_moved(home: Path, role: str) -> None:
    """``role`` taken out of ``moved_away`` (it lives here again, or its copy here was removed)."""
    from .agent import _private

    known = moved_away(home)
    if role in known:
        known.pop(role)
        _private(Path(home) / "move" / "moved.json", json.dumps(known, indent=1).encode())


def scale_away(home: Path) -> List[str]:
    """``docker compose up``'s words that keep the moved-away parts' containers from starting here, and
    those of a part whose copy a move landed here but which does not live here (``held``)."""
    words: List[str] = []
    for role in dict.fromkeys([*moved_away(home), *held(home)]):
        for service in P.SERVICES.get(role, ()):
            words += ["--scale", f"{service}=0"]
    return words


def world_address(cfg: dict, machine: str, resolve=None) -> Tuple[str, str]:
    """Where the life will reach its world once it moves to ``machine`` (``./hbp move world``): through
    the door, at that machine's address on the home network, ``spark.world`` (``./hbp setup all --world
    ADDRESS``) or else its name; ``(address, "")``, or ``("", why)`` when it does not resolve here to an
    address on the home network (a move then would leave the life without its world)."""
    import ipaddress
    import socket

    resolve = resolve or socket.getaddrinfo
    given = str((cfg.get("spark") or {}).get("world") or "").strip() or machine
    host = given.split("://", 1)[-1].split("/", 1)[0]
    host = host[1:].split("]", 1)[0] if host.startswith("[") else (host.rsplit(":", 1)[0] if host.count(":") == 1 else host)
    try:
        found = {str(info[4][0]) for info in resolve(host, 8800)}
    except (OSError, UnicodeError):
        found = set()
    home = [a for a in found if ipaddress.ip_address(a.split("%")[0]).is_private
            and not ipaddress.ip_address(a.split("%")[0]).is_loopback]
    if home:
        return given, ""
    return "", (f"the life reaches a world on another machine through the door, at that machine's address on the "
                f"home network, and {host} {'is not on the home network from here' if found else 'does not resolve here'}"
                f": give its address first (./hbp setup all --world ADDRESS, or ./hbp setup spark --world ADDRESS), "
                f"then ./hbp move world {machine} again")


def after_world_move(H, home: Path, address: str) -> None:
    """Once the world lives on another machine: this machine's settings name it (``spark.world``: the
    door's relay to it, the life's way there, ./hbp visit), written before ./hbp up applies them."""
    cfg = H.load(home)
    cfg["spark"]["world"] = address
    H.save(cfg, home)


def moving_note(role: str, machine: str, address: str = "") -> Optional[str]:
    """What else a move of ``role`` to ``machine`` asks of the owner, in words (or None)."""
    if role == "brain":
        return (f"{machine} is the main machine from now on: the console, the door and the devices' link are there. "
                f"Each enrolled device's join code names the old address: pair them again from {machine} "
                f"(./hbp add NAME there), and point the world PC at it.")
    if role == "world":
        return (f"the life reaches its world on {machine} through the door now ({address or machine}:8800; ./hbp up "
                f"here applied it). Visit it: ./hbp visit {address or machine}. Its speech recogniser stays here: on "
                f"{machine}, ./hbp setup world --asr THIS_MACHINE'S_ADDRESS, then ./hbp up there.")
    return None
