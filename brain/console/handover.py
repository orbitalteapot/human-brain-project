"""Making another machine the main one: the life with everything it keeps, and the whole management with it.

    ./hbp main laptop[:CARD] [--mode M] --yes     # the owner's command (the console's "Make it the main machine")

The main machine is the one with the life (its brain, its record, its device coordinator), the
console's manager and its door, the placement plan, the machines' list and the keys every other
machine was paired with. Any machine of the house with a machine agent can become it. A handover is a
full backup of the main machine, sent whole to the new one, checked there, and restored there:

1. **check**: a quiet moment (never in the life's night, never while it is away), nothing tied to this
   machine by a cable (a core shard, a robot body), the new machine's agent connected and able to take
   it, its volumes for the life empty, room on its disk, its address on the home network; and what the
   life needs there, made ready while the life still runs here (``volumes.DockerLanding.prepare``): its
   image, built where missing, and its models (the teacher's tokenizer and the donor, the advisor's
   model where the advisor follows it, the household's voices where the world runs there), fetched
   there where missing (the life itself never fetches: its network is internal, its hub offline);
2. **pause**: the record says the main role moves; the life stops here (it saves as it stops);
3. **pack**: each of the life's volumes as a move packs them (``move.py``: every file's digest, the
   record's newest row), and **the management**: this machine's settings folder (the console token,
   the agents' keys, the backup's key, the tokens, the machines' list, the console's log: everything
   but what each machine writes for itself, ``STAYS``) into a tar of the owner's, made here by the
   owner's process (never in a container), every file's digest written down; with it what the new
   machine's settings take of this one's (``handover.json``: the life's settings with its new
   address, the plan with the life there, the machines' list with this machine in it), a new key for
   this machine's own agent there, and where the gateway ran beside the life, a new key between them;
4. **send**: all of it over the new machine's agent link (TLS 1.3 with its pre-shared key: never in
   plain text), in pieces each checked by its digest, each tar whole by its own;
5. **land**: the volumes into staging volumes there (as a move), the settings into a folder of the
   owner's there (``SettingsLanding``);
6. **verify**: there, every file of the volumes with its digest, the record's chain through the row it
   left with, the checkpoint and the memories loading (as a move, ``trip.py``'s checks); every file of
   the settings with its digest, nothing more and nothing less, no link and no path outside;
7. **swap**: the volumes into the life's own there (empty, or refused); the new machine's settings
   take the main role (``take_main``), its own set aside first, to be put back;
8. **start**: ``./hbp up`` there: the life starts with the same record, the console's manager with the
   same console token, the door, the coordinator; until the life writes its first new rows there;
9. **switch**: every machine whose agent is connected here is told the main machine's new address over
   its own link (``agent.py``'s ``main`` frame); one that was off finds it by its announcements
   (``rediscover.py``), with the key it already holds;
10. **done**: this machine becomes an ordinary one of the house (``step_down``): its agent paired with the
    new main machine (the key it made in step 3), its other parts staying (the world, its GPU hosts, the
    gateway, each following the new address), the life's volumes kept here untouched and marked moved
    (nothing here acts on them as the life again), the management's files set aside here (never
    deleted). The research record gets the owner's rows (``main`` steps) on both sides of it.

**Any failure before the life runs there leaves everything here as it was**: the new machine discards
its staging and puts its own settings back (its console's manager, if it began, stopped again), and
the life starts here again from its own volumes, which nothing above changed; this machine's settings
are only changed in step 10. After the life runs there, nothing is taken back: a machine not told now
finds the new main machine by itself.

The engine (``run``) only orders the steps over a ``Source`` (here) and a ``move.Destination`` (there),
so the tests run it with stand-in machines; ``volumes.py`` holds the Docker side.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import io
import json
import os
import shutil
import tarfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import move as MV
from . import rediscover as R
from .. import placement as P

STEPS = ("check", "pause", "pack", "send", "land", "verify", "swap", "start", "switch", "done")
#: The settings' tar among the volumes' (its pieces travel as ``settings_receive``).
SETTINGS = "settings"
#: In the settings' tar: what the new machine's settings take from this one's (``main_sections``).
HANDOVER = "handover.json"
#: What of the main machine's settings folder stays with that machine: what ``./hbp`` writes again on each
#: machine from its own hbp.json, what is that machine's alone (its GPU hosts' codes, its moves, its agent,
#: its handovers, its door's certificate for its own names), and what the new machine's settings are made from
#: instead (hbp.json, the machines' list, the plan: ``take_main``).
STAYS = frozenset({
    "hbp.json", "machines.json", "placement.json", R.MAIN_FILE, "compose.env", "life.env", "door.conf",
    "compose.cards.yaml", "web-gateway.toml", "code-writer.toml", "code-relay.toml", "caches-life.env",
    "caches-host.env", "caches-asr.env", "joins", "move", "agent", "handover", "live", "code-writer.key",
    "door-tls",
})
#: The largest settings folder a handover takes (its trip folder may hold people's held-back prints).
MAX_SETTINGS = 4 << 30


class HandoverError(MV.MoveError):
    """A step of a handover that could not be done, said in words."""


# ------------------------------------------------------------------ the settings: packed, checked, landed
def settings_files(home: Path) -> Dict[str, Path]:
    """Every file of the main machine's settings folder that goes with the main role, by its path relative
    to it: regular files only (never a link), outside ``STAYS``, no temporary file of a write in progress."""
    home = Path(home)
    out: Dict[str, Path] = {}
    for here, folders, files in os.walk(home):
        rel_here = Path(here).relative_to(home)
        if rel_here.parts and rel_here.parts[0] in STAYS:
            folders[:] = []
            continue
        folders[:] = sorted(f for f in folders if not (Path(here) / f).is_symlink()
                            and not (not rel_here.parts and f in STAYS))
        for name in sorted(files):
            path = Path(here) / name
            rel = (rel_here / name).as_posix()
            if (not rel_here.parts and name in STAYS) or path.is_symlink() or not path.is_file() or \
                    name.startswith(".") and name.endswith(".new"):
                continue
            out[rel] = path
    return out


def _safe(rel: str) -> bool:
    """Whether ``rel`` is a path a settings' tar may hold: relative, inside, not one that stays."""
    parts = Path(rel).parts
    return bool(parts) and not Path(rel).is_absolute() and ".." not in parts and parts[0] not in STAYS \
        and all(p not in ("", ".") for p in parts)


def pack_settings(home: Path, tar_path: Path, extra: Optional[Dict[str, bytes]] = None) -> Dict[str, object]:
    """The settings that go (``settings_files``), with ``extra`` (``handover.json``, the keys made for the
    handover) over them, into ``tar_path`` (0600): every file with its mode (never more than its owner's and
    readable), each file's SHA-256 and mode written down. Its manifest: ``{"files", "modes", "tar", "size"}``."""
    import hashlib

    tar_path = Path(tar_path)
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    files: Dict[str, str] = {}
    modes: Dict[str, int] = {}
    contents: Dict[str, Tuple[bytes, int]] = {}
    for rel, path in settings_files(home).items():
        contents[rel] = (path.read_bytes(), path.stat().st_mode & 0o644)
    for rel, data in (extra or {}).items():
        contents[rel] = (data, 0o600)
    if sum(len(d) for d, _ in contents.values()) > MAX_SETTINGS:
        raise HandoverError(f"the settings folder holds more than {MAX_SETTINGS >> 30} GB: look at what is in it")
    fd = os.open(str(tar_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as raw, tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for rel in sorted(contents):
            data, mode = contents[rel]
            if not _safe(rel):
                raise HandoverError(f"{rel!r} is not a settings file a handover takes")
            info = tarfile.TarInfo(rel)
            info.size, info.mode, info.mtime = len(data), mode, int(time.time())
            tar.addfile(info, io.BytesIO(data))
            files[rel] = hashlib.sha256(data).hexdigest()
            modes[rel] = mode
    return {"files": files, "modes": modes, "tar": MV.digest(tar_path), "size": tar_path.stat().st_size}


def read_settings(tar_path: Path, manifest: Dict[str, object]) -> Tuple[Dict[str, Tuple[bytes, int]], List[str]]:
    """The settings' tar as it landed, checked against what left (``manifest``): ``({rel: (bytes, mode)},
    problems)``. A problem: a member that is not a regular file, a path outside or one that stays, a file
    missing, one more, one whose digest differs; empty when it is whole."""
    import hashlib

    problems: List[str] = []
    got: Dict[str, Tuple[bytes, int]] = {}
    want = dict(manifest.get("files") or {})
    if MV.digest(Path(tar_path)) != manifest.get("tar"):
        problems.append("the settings' tar arrived with another digest than it left with")
        return got, problems
    with tarfile.open(tar_path) as tar:
        for member in tar.getmembers():
            if not member.isfile() or not _safe(member.name):
                problems.append(f"{member.name!r} is not a settings file a handover takes")
                continue
            data = tar.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != want.get(member.name):
                problems.append(f"{member.name} arrived different" if member.name in want else
                                f"{member.name} was not sent")
                continue
            got[member.name] = (data, member.mode & 0o644)
    missing = sorted(set(want) - set(got))
    if missing:
        problems.append(f"{len(missing)} settings file(s) did not arrive: {', '.join(missing[:6])}")
    if HANDOVER not in got:
        problems.append(f"{HANDOVER} is not among them")
    return got, problems


# ------------------------------------------------------------------ what the new machine's settings take
def _roles(cfg: Dict[str, object]) -> List[str]:
    """A machine's roles, ``all`` spelled out (``./hbp``'s ``roles_of``)."""
    return R._roles(cfg)


def main_sections(main: Dict[str, object], there: Dict[str, object], old_name: str, old_address: str,
                  machines: Dict[str, object], old_entry: Dict[str, object], plan: Dict[str, object]) -> Dict[str, object]:
    """What the new machine's settings take of the main machine's (``main``: its hbp.json): the life's
    settings (``spark``) with the new machine's address, and, where they stay behind on this machine, its
    world and its gateway named by this machine's address; the owner's name; the nightly backup; the
    console; the machines' list (this machine in it as ``old_entry``, the new one not: it is "here" there);
    the plan (``plan``, the life there). ``there``: the new machine's check answer (its name, address, roles)."""
    spark = json.loads(json.dumps(main.get("spark") or {}))
    roles = _roles(main)
    single = "all" in (main.get("roles") or [])
    moved = main.get("_moved") or {}
    spark["address"] = str(there["address"])
    if "world" in roles and "world" not in moved:
        spark["world"] = old_address                      # its world stays here: reached through the door
    elif single and isinstance(moved.get("world"), dict) and not spark.get("world"):
        spark["world"] = str(moved["world"].get("to") or "")
    if "gateway" in roles:
        spark["gateway"] = old_address                    # its gateway stays here: paired with a new key
    if "gateway" in (there.get("roles") or []):
        spark["gateway"] = ""                             # the new machine runs it: beside the life now
    owner = {k: (main.get("owner") or {}).get(k) for k in ("name", "avatar")}
    listed = {n: e for n, e in (machines or {}).items() if n not in ("this", there["name"], old_name)}
    listed[old_name] = old_entry
    return {"v": 1, "spark": spark, "owner": owner, "backup": dict(main.get("backup") or {}),
            "console": main.get("console", True), "machines": listed, "plan": plan, "from": old_name,
            "from_address": old_address, "name": there["name"], "address": there["address"]}


def take_main(own: Dict[str, object], sections: Dict[str, object]) -> Dict[str, object]:
    """The new machine's hbp.json: its own (its owner's account, its networks, its images, its GPU hosts,
    its world) with the main role added (``spark``) and the main machine's sections laid over it
    (``main_sections``); its own GPU hosts reaching the life's coordinator here now (``rejoin``)."""
    cfg = json.loads(json.dumps(own))
    roles = [r for r in (cfg.get("roles") or []) if r != "all"] or []
    if "all" in (own.get("roles") or []):
        roles = ["spark", "world", "gpu", "gateway"]
    cfg["roles"] = roles + ([] if "spark" in roles else ["spark"])
    cfg["spark"] = dict(cfg.get("spark") or {}, **sections["spark"])
    cfg.setdefault("owner", {}).update({k: v for k, v in (sections.get("owner") or {}).items() if v})
    cfg["backup"] = dict(sections.get("backup") or {})
    cfg["console"] = sections.get("console", True)
    R.follow_settings(cfg, str(sections["address"]))
    gateway = cfg.get("gateway") if isinstance(cfg.get("gateway"), dict) else None
    if gateway is not None and "gateway" in cfg["roles"]:
        gateway["from"] = []                              # beside the life now: it answers no one else
    return cfg


def step_down(main: Dict[str, object], address: str, gateway_paired: bool) -> Dict[str, object]:
    """This machine's hbp.json once the new machine at ``address`` is the main one: the main role gone
    (``all`` spelled out without it), its other roles kept; its own GPU hosts reaching the life's
    coordinator there (``rejoin``); where its gateway ran beside the life, it answers the new machine
    alone now (``gateway_paired``: the key made for it is in place)."""
    cfg = json.loads(json.dumps({k: v for k, v in main.items() if not k.startswith("_") and k != "placement"}))
    cfg["roles"] = [r for r in _roles(main) if r != "spark"]
    R.follow_settings(cfg, address)
    if "gateway" in cfg["roles"] and gateway_paired:
        cfg.setdefault("gateway", {})["from"] = [address]
    return cfg


def plan_for(plan: Dict[str, object], target: Dict[str, object], card: Optional[int], mode: str,
             old_name: str) -> Tuple[Dict[str, object], List[str]]:
    """The placement plan with the life on ``target`` (fit's form) at ``card`` in ``mode``
    (``placement.assign``: ``PlanError`` where its cards cannot hold it), the advisor following it there
    where it ran beside the life (or placed nowhere, said), and the teacher by night beside the advisor
    the same. Returns the plan and what changed beyond the life, in words."""
    new = P.assign(plan, "brain", target, card, mode)
    notes: List[str] = []
    advisor = P.entries(new).get("advisor") or {}
    if advisor.get("machine") == old_name:
        try:
            new = P.assign(new, "advisor", target, None)
            notes.append(f"the advisor follows the life to {target['name']} (on its CPU)")
        except P.PlanError as error:
            new.setdefault("roles", {})["advisor"] = None
            notes.append(f"the advisor is placed nowhere for now ({error}): place it from Machines")
    night = new.get("night_teacher") or {}
    if isinstance(night, dict) and night.get("kind") == "llama" and night.get("machine") == old_name:
        new.pop("night_teacher", None)
        notes.append("its teacher by night (the advisor's model) is off until you place it again (Nights)")
    return new, notes


def image_needed(plan: Dict[str, object], variant: str) -> str:
    """The image tag the life runs from on its machine under ``plan`` (``./hbp``'s ``image_tag``): the CPU's
    where the brain is held on the CPU alone, its card's on the offload path, else the machine's own."""
    brain = plan.get("brain") or {}
    if brain.get("mode") == "cpu":
        return "cpu"
    if brain.get("mode") == "offload":
        return str(brain.get("image") or "gpu")
    return variant or "gpu"


def old_entry(roles: Sequence[str], resources: Dict[str, object], address: str) -> Dict[str, object]:
    """This machine's entry in the new main machine's list (``machines.json``): what it still runs, its
    address, and what it has, as fit reads it (``reported``), so that it is counted there from the start."""
    adds = [r for r in ("encoders", "teacher", "asr", "gateway") if r in roles]
    now = dt.datetime.now().isoformat(timespec="seconds")
    return {"roles": adds, "paired": now, "address": address, "resources": dict(resources),
            "reported": dict(resources, at=now), "was_main": True}


# ------------------------------------------------------------------ the new machine's side: its settings
class SettingsLanding:
    """The settings of a handover on the machine that takes the main role, for its agent, by the owner's
    own process (never a container): the pieces received into ``handover/incoming`` (0700), checked,
    taken (``take``: its own settings set aside first in ``handover/ID/before``), put back (``put_back``)."""

    def __init__(self, home: Path, name: Callable[[], str] = lambda: ""):
        self.home = Path(home)
        self.name = name
        self.incoming = self.home / "handover" / "incoming"

    def _folder(self, ident: object) -> Path:
        """Where handover ``ident``'s own settings are set aside here."""
        text = str(ident or "")
        if not text or not all(c.isalnum() or c in "._-" for c in text) or len(text) > 80:
            raise HandoverError(f"{text[:40]!r} is not a handover's id")
        return self.home / "handover" / text

    def receive(self, data: Dict[str, object], body: bytes) -> Dict[str, object]:
        """A piece of the settings' tar at its offset; the last answers the whole tar's digest."""
        self.incoming.mkdir(parents=True, exist_ok=True)
        os.chmod(self.incoming.parent, 0o700)
        os.chmod(self.incoming, 0o700)
        file = self.incoming / f"{SETTINGS}.tar"
        offset = int(data.get("offset") or 0)
        have = file.stat().st_size if file.exists() else 0
        if offset == 0 and have:
            file.unlink()
            have = 0
        if offset != have:
            return {"ok": False, "why": f"a piece at {offset}, but {have} bytes are here"}
        fd = os.open(str(file), os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "ab") as handle:
            handle.write(body)
        if data.get("last"):
            return {"ok": True, "tar": MV.digest(file)}
        return {"ok": True}

    def verify(self, data: Dict[str, object]) -> Dict[str, object]:
        """The settings' tar checked against what left (``read_settings``)."""
        _, problems = read_settings(self.incoming / f"{SETTINGS}.tar", dict(data.get("manifest") or {}))
        return {"ok": not problems, "problems": problems}

    def take(self, data: Dict[str, object]) -> Dict[str, object]:
        """This machine's settings take the main role: what it had set aside (``before``: every file the
        handover replaces, its agent's folder, its plan, its list, and which files are new), then the main
        machine's files written, owner-only, its hbp.json from its own and the main machine's
        (``take_main``), the machines' list, the plan, and ``main.json`` (this machine is the main one,
        under its own name in the plan)."""
        got, problems = read_settings(self.incoming / f"{SETTINGS}.tar", dict(data.get("manifest") or {}))
        if problems:
            return {"ok": False, "why": "; ".join(problems)}
        sections = json.loads(got.pop(HANDOVER)[0])
        before = self._folder(data.get("id"))
        if (before / "before.json").exists():
            return {"ok": True, "again": True}             # taken already by this handover (asked again)
        own = R._json(self.home / "hbp.json")
        if not own:
            return {"ok": False, "why": "this machine has no settings of its own (./hbp setup) to take it into"}
        written = sorted({*got, "hbp.json", "machines.json", P.FILE, R.MAIN_FILE})
        (before / "files").mkdir(parents=True, exist_ok=True)
        for folder in (before.parent, before, before / "files"):
            os.chmod(folder, 0o700)
        replaced, added = [], []
        for rel in written:
            path = self.home / rel
            if path.is_file() and not path.is_symlink():
                target = before / "files" / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                replaced.append(rel)
            else:
                added.append(rel)
        agent = self.home / "agent"
        if agent.is_dir():
            shutil.move(str(agent), str(before / "agent"))
        R._write(before / "before.json", json.dumps({"replaced": replaced, "added": added,
                                                     "agent": (before / "agent").is_dir()}, indent=1).encode())
        for rel, (content, mode) in got.items():
            path = self.home / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(path.parent, 0o700)
            R._write(path, content)
            os.chmod(path, mode or 0o600)
        cfg = take_main(own, sections)
        R._write(self.home / "hbp.json", (json.dumps(cfg, indent=1, sort_keys=True) + "\n").encode())
        listed = dict(sections.get("machines") or {})
        mine = R._json(before / "files" / "machines.json").get("this")
        if isinstance(mine, dict):
            listed["this"] = dict(mine, spark=f"{sections['address']}:{R.DEVICE_PORT}")
        R._write(self.home / "machines.json", (json.dumps(listed, indent=1, sort_keys=True) + "\n").encode())
        P.save(self.home, dict(sections["plan"]), by=f"./hbp main {sections['name']}, on its way here")
        R.set_main(self.home, name=sections["name"], self=sections["name"], address=sections["address"], here=True,
                   since=dt.datetime.now().isoformat(timespec="seconds"), t=time.time(), id=str(data.get("id")),
                   **{"from": sections["from"], "from_address": sections["from_address"]})
        return {"ok": True, "files": len(got)}

    def put_back(self, data: Dict[str, object]) -> Dict[str, object]:
        """This machine's own settings as they were before the handover (``take``'s ``before``): the files it
        replaced back, the ones it added removed, its agent's folder back. Nothing to do when nothing was taken."""
        before = self._folder(data.get("id"))
        said = R._json(before / "before.json")
        if not said:
            shutil.rmtree(self.incoming, ignore_errors=True)
            return {"ok": True, "put_back": 0}
        for rel in said.get("added") or []:
            if _safe(rel) or rel in ("hbp.json", "machines.json", P.FILE, R.MAIN_FILE):
                (self.home / rel).unlink(missing_ok=True)
        for rel in said.get("replaced") or []:
            source = before / "files" / rel
            if source.is_file():
                R._write(self.home / rel, source.read_bytes())
                os.chmod(self.home / rel, source.stat().st_mode & 0o644 or 0o600)      # its own mode, as it was
        if said.get("agent") and (before / "agent").is_dir():
            # Its agent's folder back; the lines its log took meanwhile kept after the ones it had.
            folder = self.home / "agent"
            folder.mkdir(exist_ok=True)
            os.chmod(folder, 0o700)
            for path in sorted((before / "agent").iterdir()):
                now = folder / path.name
                if path.name == "applied.jsonl" and now.is_file():
                    R._write(now, path.read_bytes() + now.read_bytes())
                    path.unlink()
                else:
                    shutil.move(str(path), str(now))
            (before / "agent").rmdir()
        (before / "before.json").rename(before / f"put-back-{int(time.time())}.json")
        shutil.rmtree(self.incoming, ignore_errors=True)
        return {"ok": True, "put_back": len(said.get("replaced") or []) + len(said.get("added") or [])}

    def settle(self, data: Dict[str, object]) -> Dict[str, object]:
        """The handover is done: the settings' tar goes (its copy is in place); what was set aside stays."""
        shutil.rmtree(self.incoming, ignore_errors=True)
        return {"ok": True}


# ------------------------------------------------------------------ the machine that hands it over
class Source(MV.Source):
    """The main machine handing the main role over (``volumes.DockerMain`` is the real one): a move's
    source, and the handover's own steps."""

    def problems(self, handover: "Handover") -> List[str]:
        """Why this machine cannot hand the main role over now, in words (empty when it can)."""
        raise NotImplementedError

    def needs(self, handover: "Handover") -> Dict[str, object]:
        """What the new machine must have of the main role's settings to make ready what the life needs there
        before anything stops (``volumes.DockerLanding.prepare``): the life's preset. Nothing by default."""
        return {}

    def bundle(self, folder: Path, handover: "Handover") -> Dict[str, object]:
        """The settings' tar into ``folder/settings.tar`` (``pack_settings``, with ``handover.json`` and the
        keys made for it); its manifest."""
        raise NotImplementedError

    def commit(self, handover: "Handover") -> None:
        """The life runs there: its volumes here marked moved (never started here again)."""
        raise NotImplementedError

    def abandon(self, handover: "Handover") -> None:
        """A handover that failed: what it made here for itself (the keys made for it, never used) removed."""
        raise NotImplementedError

    def tell(self, handover: "Handover") -> Dict[str, str]:
        """Every other machine whose agent is connected told the new address; each one's answer in words."""
        raise NotImplementedError

    def step_down(self, handover: "Handover") -> List[str]:
        """This machine an ordinary one of the house (the module docstring, step 10); what changed, in words."""
        raise NotImplementedError


@dataclasses.dataclass
class Handover:
    """One handover: its id, the new main machine (``machine``, the life's ``card`` and ``mode`` there), the
    plan with the life there, what happened at each step, its state, and what the new machine said of itself
    (``there``: its address, its roles), the record's row it left with (``head``), where its console is."""

    id: str
    machine: str
    card: Optional[int] = None
    mode: str = ""
    plan: Dict[str, object] = dataclasses.field(default_factory=dict)
    steps: List[Dict[str, object]] = dataclasses.field(default_factory=list)
    state: str = "planned"            # planned, moving, done, failed (and running here, as it was)
    head: Dict[str, object] = dataclasses.field(default_factory=dict)
    there: Dict[str, object] = dataclasses.field(default_factory=dict)
    notes: List[str] = dataclasses.field(default_factory=list)
    told: Dict[str, str] = dataclasses.field(default_factory=dict)

    @property
    def address(self) -> str:
        """The new main machine's address on the home network (from its check)."""
        return str(self.there.get("address") or "")

    def console(self, port: int = 8070) -> str:
        """Where the console's page is once it runs there (over TLS, with that machine's own certificate)."""
        host = self.address or self.machine
        return f"https://{'[' + host + ']' if ':' in host else host}:{port}/"

    def said(self, step: str, ok: bool, words: str) -> Dict[str, object]:
        """A step's outcome, kept in order."""
        entry = {"step": step, "ok": ok, "words": words, "t": time.time()}
        self.steps.append(entry)
        return entry


def new_id(machine: str) -> str:
    """A handover's id: when, and to where."""
    return f"{time.strftime('%Y%m%d-%H%M%S')}-main-{machine}-{os.urandom(3).hex()}"


def run(handover: Handover, source: Source, destination: MV.Destination, folder: Path,
        say: Callable[[str], None] = print, wait: Optional[float] = None,
        sleep: Callable[[float], None] = time.sleep) -> Handover:
    """The handover, step by step (the module docstring). On any failure before the life runs there, the new
    machine discards what it took and puts its own settings back, and the life starts here again:
    ``handover.state`` is ``failed`` and its last step says why; nothing here was changed. Once the life
    runs there it is done whatever follows (a machine not told finds it by itself). The tars made here
    (copies) are removed either way. Returns ``handover``."""
    volumes = list(MV.VOLUMES["brain"])
    wait = float(MV.START_WAIT["brain"] if wait is None else wait)
    folder = Path(folder)
    stopped = False

    def step(name: str, ok: bool, words: str) -> None:
        handover.said(name, ok, words)
        say(f"[main] {name}: {words}")

    try:
        problems = [why for why in [source.quiet("brain"), *source.problems(handover)] if why]
        if problems:
            raise HandoverError("; ".join(problems))
        answer = destination.ask("check", {"role": "brain", "volumes": volumes, "id": handover.id, "main": True})
        if not answer.get("ok"):
            raise HandoverError(f"{handover.machine} cannot take it: {answer.get('why')}")
        if not R.home_address(answer.get("address")):
            raise HandoverError(f"{handover.machine} did not say an address of its own on the home network "
                                f"({answer.get('address') or 'none'}): its agent is older than this one (git pull, "
                                f"./hbp up there)")
        handover.there = dict(answer, name=handover.machine)
        image = image_needed(handover.plan, str(answer.get("variant") or "gpu"))
        built = destination.ask("prepare", {"image": image, "plan": handover.plan, "id": handover.id,
                                            "needs": source.needs(handover)})
        if not built.get("ok"):
            raise HandoverError(f"{handover.machine} does not have what the life needs there, and could not have it "
                                f"now: {built.get('why')}")
        step("check", True, f"{handover.machine} ({handover.address}) has room ({answer.get('free_gb', '?')} GB free), "
                            f"no life of its own, the life's image (hbp:{image}"
                            f"{', built there now' if built.get('built') else ''}) and the models it needs (fetched "
                            f"there where missing)")
        handover.state = "moving"
        why = source.record("main", {"step": "begins", "to": handover.machine, "id": handover.id})
        step("pause", True, f"the record says the main role moves{'' if not why else ' (NOT in the record: ' + why + ')'}; "
                            f"the life stops here")
        source.stop("brain")
        stopped = True
        handover.head = source.head()
        folder.mkdir(parents=True, exist_ok=True)
        os.chmod(folder, 0o700)
        manifests = {volume: source.pack(volume, folder) for volume in volumes}
        settings = source.bundle(folder, handover)
        total = sum(int(m.get("size") or 0) for m in manifests.values())
        step("pack", True, f"{len(volumes)} volume(s), {total / 1e9:.1f} GB, and the management ({len(settings['files'])} "
                           f"files of the settings, the keys among them), every file's digest written down"
                           + (f"; the record's newest row is {handover.head.get('seq')}" if handover.head else ""))
        for volume in volumes:
            answer = MV.send_tar(destination, volume, folder / f"{volume}.tar")
            if answer.get("tar") != manifests[volume]["tar"]:
                raise HandoverError(f"{volume}: arrived with another digest than it left with")
        answer = MV.send_tar(destination, SETTINGS, folder / f"{SETTINGS}.tar", step="settings_receive")
        if answer.get("tar") != settings["tar"]:
            raise HandoverError("the settings arrived with another digest than they left with")
        step("send", True, f"{(total + int(settings['size'])) / 1e9:.1f} GB over {handover.machine}'s own link "
                           f"(TLS with its key), every piece and every tar checked by digest")
        answer = destination.ask("land", {"manifests": manifests})
        if not answer.get("ok"):
            raise HandoverError(f"landing there: {answer.get('why')}")
        step("land", True, "the life landed in volumes of its own there, the settings in a folder of yours there")
        answer = destination.ask("verify", {"manifests": manifests})
        if not answer.get("ok"):
            raise HandoverError("the copy there is not whole: " + "; ".join(answer.get("problems") or [answer.get("why", "")]))
        answer = destination.ask("settings_verify", {"manifest": settings})
        if not answer.get("ok"):
            raise HandoverError("the settings there are not whole: " + "; ".join(answer.get("problems") or
                                                                                 [answer.get("why", "")]))
        step("verify", True, "every file there with its digest; the record's chain whole and through the row it left "
                             "with; the checkpoint and the memories load; every settings file as it left")
        answer = destination.ask("swap", {"volumes": volumes, "id": handover.id})
        if not answer.get("ok"):
            raise HandoverError(f"putting the life in place there: {answer.get('why')}")
        answer = destination.ask("settings_take", {"manifest": settings, "id": handover.id})
        if not answer.get("ok"):
            raise HandoverError(f"{handover.machine}'s settings did not take the main role: {answer.get('why')}")
        step("swap", True, f"the life's volumes are its own there; {handover.machine}'s settings take the main role "
                           f"(its own set aside, to be put back on a failure)")
        answer = destination.ask("start", {"role": "brain", "card": handover.card, "mode": handover.mode,
                                           "head": handover.head, "plan": handover.plan, "main": True,
                                           "id": handover.id})
        if not answer.get("ok"):
            raise HandoverError(f"starting there: {answer.get('why')}")
        fingerprint = str(answer.get("fingerprint") or "")       # its door's own certificate (TLS), made there
        began = time.monotonic()
        while True:
            answer = destination.ask("running", {"role": "brain", "head": handover.head})
            if answer.get("ok"):
                break
            if time.monotonic() - began > wait:
                raise HandoverError(f"the life did not run there within {wait:.0f} s: {answer.get('why')}")
            sleep(5.0)
        step("start", True, f"the life runs on {handover.machine}" + (f"; the record moved on to row {answer.get('seq')}"
                                                                    if answer.get("seq") is not None else "")
             + f"; its console: {handover.console()} (the same console token"
             + (f"; its certificate's SHA-256, to check on the first visit: {fingerprint})" if fingerprint else ")"))
    except Exception as error:  # noqa: BLE001 — whatever went wrong, it goes on here, as it was
        words = str(error) if isinstance(error, MV.MoveError) else f"{type(error).__name__}: {error}"
        step("failed", False, words)
        try:
            destination.ask("discard", {"volumes": volumes, "id": handover.id, "main": True})
        except Exception as discard:  # noqa: BLE001
            say(f"[main] what {handover.machine} took was not discarded ({discard}): it holds nothing that is not here")
        if stopped:
            source.start("brain")
            say("[main] the life runs here again, from its own volumes, as it was; this machine is still the main one")
        handover.state = "failed"
        source.abandon(handover)
        source.record("main", {"step": "failed", "to": handover.machine, "id": handover.id, "why": words})
        shutil.rmtree(folder, ignore_errors=True)          # the tars: copies of what stays here
        return handover
    # The life runs there: from here on nothing is taken back.
    handover.state = "done"
    shutil.rmtree(folder, ignore_errors=True)
    source.commit(handover)
    try:
        handover.told = source.tell(handover)
    except Exception as error:  # noqa: BLE001 — a machine not told finds it by itself
        handover.told = {"*": f"not told ({type(error).__name__}: {error}): each finds it by its announcements"}
    reached = [n for n, w in handover.told.items() if w == "told"]
    others = "; ".join(f"{n}: {w}" for n, w in handover.told.items() if w != "told")
    step("switch", True, (f"told the new address: {', '.join(reached)}" if reached else "no other machine's agent was "
                          "connected to tell") + (f"; not told: {others}" if others else "")
         + "; a machine off now finds it by its announcements when it starts")
    try:
        destination.ask("discard", {"volumes": volumes, "staging_only": True, "id": handover.id, "main": True})
    except Exception:  # noqa: BLE001 — its staging is a copy: removed by hand if need be
        pass
    try:
        changed = source.step_down(handover)
    except Exception as error:  # noqa: BLE001
        changed = [f"NOT done here ({type(error).__name__}: {error}): ./hbp main --step-down here finishes it"]
    step("done", True, f"{handover.machine} is the main machine: the console is {handover.console()}; this machine "
                       f"is one of the house ({'; '.join(changed)}); its copy of the life is kept here, stopped")
    source.record("main", {"step": "done", "to": handover.machine, "id": handover.id, "told": handover.told})
    return handover
