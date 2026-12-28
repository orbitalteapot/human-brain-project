"""Moving a part that keeps what the life lived to another machine of the house, losing nothing.

    ./hbp move brain laptop:0         # the owner's command (the console's Machines asks for it)
    ./hbp move world xeon:1

The parts that hold no part of a life (the senses, the speech recogniser, the teacher, the
household's models, the web gateway) move by stopping here and starting there (``./hbp place``).
Two parts keep what was lived (``brain/placement.py`` STATEFUL): **the brain**, the life itself (its checkpoint and
every sidecar, every memory, its night's ledger, its archive of the day's frames, its own clone
of its code; the research record with its hash chain and the writer that continues it; the
self-change gate's state) and **the world** (the house's state and the household's memories).
They move with all of it, by the trip's logic with a machine of the house as the destination
(``brain/trip.py``: its file digests, its record head, its chain and checkpoint checks), over
the home network alone, the destination's machine agent doing its side (``agent.py``):

1. **check**: a quiet moment (never in the life's night), the destination's agent connected, room
   on its disk for what goes twice over, and its volumes for the part empty (a life there already
   is never overwritten);
2. **pause**: the part stops here (a save first: the life saves as it stops), after the record
   says it moves;
3. **pack**: each of its volumes into a tar that keeps every owner and mode by number, every file's
   SHA-256 written down, and the record's newest row (``trip.record_head``);
4. **send**: over the agent's link (the device link's TLS with a pre-shared key, in pieces, each
   checked by its digest), and the whole tar checked by its digest there;
5. **land**: into volumes of its own on the destination (staging), never the part's own;
6. **verify**: there, on the landed copy: every file that left is there with its digest; the
   record's chain is whole and still passes through the row it left with
   (``trip.chain_continues``); the checkpoint loads (``trip.checkpoint_loads``, through
   ``brain.checkpoint.load_payload``); the memories load (``trip.memories_load``);
7. **swap**: the checked copy into the part's own volumes there (empty, or refused);
8. **start**: there (``./hbp up``), until it runs and (the life) writes its first new rows: the
   record's head moves past the row it left with;
9. **done**: the plan says it runs there; here it stays stopped, its volumes kept untouched as
   they were (``./hbp`` never deletes a volume: the owner may, later, by hand).

**Any failure before step 9 leaves it running where it was**: the destination discards its
staging (a copy: nothing is lost with it), and the part starts again here from its own volumes,
which nothing above changed. Every step is said as it happens, kept in the move's state
(``~/.config/hbp/move/<id>.json``), and written to the record as the owner's (``moved`` rows).

The pieces that read and write volumes run as root in a container of the image, with no
network, each volume mounted alone (``pack``, ``land``, ``verify``: this module's command line);
the engine (``run``) only orders the steps, over a ``Source`` (here) and a ``Destination``
(there), so the tests run it with stand-ins for both machines (as tests/test_trip.py does).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

#: Each stateful part's volumes (``./hbp``'s BACKUP_VOLUMES for its role), and its containers.
VOLUMES = {"brain": ("life-home", "selfchange-state", "record", "record-home", "web-state", "web-config"),
           "world": ("world-home", "people-home")}
#: The volume the record is in, and the one the life's checkpoint is in (``trip.CLONE``/``CHECKPOINT``).
RECORD, LIFE_HOME = "record", "life-home"
#: The pieces a tar is sent in over the agent's link.
PIECE = 8 << 20
#: The room a destination must have beyond what goes: the tars and the landed copy.
ROOM = 2.2
STEPS = ("check", "pause", "pack", "send", "land", "verify", "swap", "start", "done")
#: How long a part may take there to show it runs (seconds): what its own health check allows before it
#: calls it unhealthy (deploy/compose.yaml: the life's start_period of 15 minutes, then three checks a
#: minute apart; the world's 5 minutes, then three 30 s apart), and a minute more.
START_WAIT = {"brain": 15 * 60 + 3 * 60 + 60, "world": 5 * 60 + 3 * 30 + 60}
#: The note a move leaves in each volume of its copy there (``mark``): which move landed it, and the
#: digest of what it landed, so that a retry of the same move recognises its own copy (``unchanged``).
MARK = ".hbp-move.json"


class MoveError(RuntimeError):
    """A step that could not be done, said in words."""


# ------------------------------------------------------------------ a volume: pack, land, verify
def files_of(root: Path) -> Dict[str, str]:
    """Every file and link under ``root``, by its path relative to it: a file's SHA-256, a link as
    ``link:TARGET``. Everything: a move within the house takes all of it (no trip's ``stays_home``)."""
    from ..trip import sha256_of

    root = Path(root)
    out: Dict[str, str] = {}
    for here, folders, files in os.walk(root):
        folders.sort()
        for name in sorted(files) + [f for f in folders if (Path(here) / f).is_symlink()]:
            path = Path(here) / name
            rel = path.relative_to(root).as_posix()
            if path.is_symlink():
                out[rel] = "link:" + os.readlink(path)
            elif path.is_file():
                out[rel] = sha256_of(path)
    return out


def digest(path: Path) -> str:
    """A file's SHA-256 (``trip.sha256_of``)."""
    from ..trip import sha256_of

    return sha256_of(Path(path))


def pack_volume(root: Path, tar_path: Path, volume: str = "") -> Dict[str, object]:
    """``root`` (a volume, as mounted) into ``tar_path``: every file, link and folder with its owner
    and mode by number. Returns its manifest: each file's digest, the tar's digest and size, and for
    the record its newest row (``trip.record_head``)."""
    from ..trip import record_head

    root, tar_path = Path(root), Path(tar_path)
    files = files_of(root)
    with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as tar:
        tar.add(str(root), arcname=".", recursive=True)
    out: Dict[str, object] = {"volume": volume, "files": files, "tar": digest(tar_path),
                              "size": tar_path.stat().st_size}
    if volume == RECORD:
        out["head"] = record_head(root)
    return out


def land_volume(tar_path: Path, root: Path) -> int:
    """Unpack a volume's tar into ``root`` (empty: a landing never mixes with what is there), owners
    and modes kept by number where this process may (as root, in its container). How many members."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise MoveError(f"{root} is not empty: a landing goes into an empty volume only")
    options: Dict[str, object] = {"numeric_owner": True}
    if hasattr(tarfile, "tar_filter"):
        options["filter"] = "tar"
    with tarfile.open(tar_path) as tar:
        members = tar.getmembers()
        for member in members:
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise MoveError(f"the tar names {member.name!r}: outside its volume")
        tar.extractall(root, members=members, **options)
    return len(members)


def verify_volume(root: Path, manifest: Dict[str, object], load: bool = True) -> List[str]:
    """What is wrong with a landed copy of a volume against what left (``manifest``): a file missing
    or different (a temporary file or lock aside), for the record a chain broken or no longer
    through the row it left with, for the life's home a checkpoint that does not load or a memory
    that does not (``load``: these need torch). Empty when nothing is."""
    from ..trip import CHECKPOINT, CLONE, chain_continues, checkpoint_loads, memories_load, transient

    root = Path(root)
    problems: List[str] = []
    now = files_of(root)
    left = dict(manifest.get("files") or {})
    missing = [rel for rel in left if rel not in now and not transient(rel)]
    changed = [rel for rel, sha in left.items() if rel in now and now[rel] != sha]
    if missing:
        problems.append(f"{len(missing)} file(s) did not arrive: {', '.join(sorted(missing)[:6])}")
    if changed:
        problems.append(f"{len(changed)} file(s) arrived different: {', '.join(sorted(changed)[:6])}")
    volume = manifest.get("volume")
    if volume == RECORD:
        ok, said = chain_continues(root, dict(manifest.get("head") or {}))
        if not ok:
            problems.append(said)
    if volume == LIFE_HOME and load:
        checkpoint = f"{CLONE}/{CHECKPOINT}"
        if checkpoint in left:
            ok, said = checkpoint_loads(root / checkpoint)
            if not ok:
                problems.append(said)
        problems += memories_load(root)
    return problems


# ------------------------------------------------------------------ the two machines
class Source:
    """The machine the part leaves (its interface; ``agent.DockerSource`` is the real one)."""

    def quiet(self, role: str) -> str:
        """Why now is not a moment to move ``role`` ("" when it is)."""
        raise NotImplementedError

    def stop(self, role: str) -> None:
        """Stop the part's containers (the life saves as it stops)."""
        raise NotImplementedError

    def start(self, role: str) -> None:
        """Start the part's containers again, from its own volumes."""
        raise NotImplementedError

    def pack(self, volume: str, folder: Path) -> Dict[str, object]:
        """Pack one volume into ``folder/<volume>.tar``; its manifest (``pack_volume``)."""
        raise NotImplementedError

    def head(self) -> Dict[str, object]:
        """The record's newest row now (``trip.record_head``), {} without a record here."""
        raise NotImplementedError

    def record(self, step: str, data: Dict[str, object]) -> str:
        """A step of the move into the record as the owner's; "" when written, else why not."""
        raise NotImplementedError


class Destination:
    """The machine the part goes to, through its agent: each method one step it does, nothing else."""

    def ask(self, step: str, data: Dict[str, object], body: bytes = b"") -> Dict[str, object]:
        """Its answer to one step: ``{"ok": bool, "why": str, ...}``."""
        raise NotImplementedError


@dataclasses.dataclass
class Move:
    """One move: its id, the part, where it goes, and what happened at each step; ``plan``, the
    placement plan with the part there (the destination starts it so: ``./hbp up`` there reads it)."""

    id: str
    role: str
    machine: str
    card: Optional[int] = None
    mode: str = ""
    steps: List[Dict[str, object]] = dataclasses.field(default_factory=list)
    state: str = "planned"           # planned, moving, done, failed (and running where it was)
    head: Dict[str, object] = dataclasses.field(default_factory=dict)
    plan: Dict[str, object] = dataclasses.field(default_factory=dict)

    def said(self, step: str, ok: bool, words: str) -> Dict[str, object]:
        """A step's outcome, kept in order."""
        entry = {"step": step, "ok": ok, "words": words, "t": time.time()}
        self.steps.append(entry)
        return entry


def send_tar(destination: Destination, volume: str, tar_path: Path, piece: int = PIECE,
             step: str = "receive") -> Dict[str, object]:
    """A tar to the destination in pieces (each frame checked by its digest on the link), then the
    whole checked there by its own digest; the destination's last answer. ``step``: ``receive`` for a
    volume's, ``settings_receive`` for a handover's settings (``handover.py``)."""
    size = Path(tar_path).stat().st_size
    sent = 0
    with open(tar_path, "rb") as handle:
        while True:
            chunk = handle.read(piece)
            answer = destination.ask(step, {"volume": volume, "offset": sent, "last": not chunk}, chunk)
            if not answer.get("ok"):
                raise MoveError(f"{volume}: the destination did not take a piece: {answer.get('why')}")
            if not chunk:
                break
            sent += len(chunk)
    if sent != size:
        raise MoveError(f"{volume}: sent {sent} of {size} bytes")
    return answer


def files_digest(files: Dict[str, str]) -> str:
    """One digest of a volume's files and their digests (``files_of``, or a manifest's), the move's own
    note (``MARK``) left out: what a copy landed with, and whether it is still so."""
    kept = {rel: sha for rel, sha in files.items() if rel != MARK}
    return hashlib.sha256(json.dumps(kept, sort_keys=True).encode("utf-8")).hexdigest()


def run(move: Move, source: Source, destination: Destination, folder: Path,
        say: Callable[[str], None] = print, volumes: Optional[Sequence[str]] = None,
        wait: Optional[float] = None, sleep: Callable[[float], None] = time.sleep) -> Move:
    """The move, step by step (the module docstring). On any failure before it runs there, the
    destination discards its copy and the part starts here again: ``move.state`` is ``failed`` and
    its last step says why; nothing here was changed. It waits for the part to run there as long as
    its own health check allows (``START_WAIT``, unless ``wait``); a copy that landed there is kept
    there, stopped and never started, and the same move asked again (its id) takes its place, where
    that copy never lived on. The tars it packed here (copies) are removed either way. Returns ``move``."""
    volumes = list(volumes if volumes is not None else VOLUMES[move.role])
    wait = float(START_WAIT.get(move.role, 900) if wait is None else wait)
    folder = Path(folder)
    stopped = False

    def step(name: str, ok: bool, words: str) -> None:
        move.said(name, ok, words)
        say(f"[move] {name}: {words}")

    try:
        why = source.quiet(move.role)
        if why:
            raise MoveError(why)
        answer = destination.ask("check", {"role": move.role, "volumes": volumes, "id": move.id})
        if not answer.get("ok"):
            raise MoveError(f"{move.machine} cannot take it: {answer.get('why')}")
        step("check", True, f"{move.machine} has room ({answer.get('free_gb', '?')} GB free) and no {move.role} of its own")
        move.state = "moving"
        why = source.record("moved", {"step": "begins", "role": move.role, "to": move.machine, "id": move.id})
        step("pause", True, f"the record says it moves{'' if not why else ' (NOT in the record: ' + why + ')'}; "
                            f"{move.role} stops here")
        source.stop(move.role)
        stopped = True
        move.head = source.head()
        folder.mkdir(parents=True, exist_ok=True)
        manifests = {}
        for volume in volumes:
            manifests[volume] = source.pack(volume, folder)
        total = sum(int(m.get("size") or 0) for m in manifests.values())
        step("pack", True, f"{len(volumes)} volume(s), {total / 1e9:.1f} GB, every file's digest written down"
                           + (f"; the record's newest row is {move.head.get('seq')}" if move.head else ""))
        for volume in volumes:
            answer = send_tar(destination, volume, folder / f"{volume}.tar")
            if answer.get("tar") != manifests[volume]["tar"]:
                raise MoveError(f"{volume}: arrived with another digest than it left with")
        step("send", True, f"{total / 1e9:.1f} GB sent and checked by digest")
        answer = destination.ask("land", {"manifests": manifests})
        if not answer.get("ok"):
            raise MoveError(f"landing there: {answer.get('why')}")
        step("land", True, "landed in volumes of its own there (not yet its own)")
        answer = destination.ask("verify", {"manifests": manifests})
        if not answer.get("ok"):
            raise MoveError("the copy there is not whole: " + "; ".join(answer.get("problems") or [answer.get("why", "")]))
        step("verify", True, "every file there with its digest; " + ("the record's chain whole and through the row it "
                             "left with; the checkpoint and the memories load" if move.role == "brain" else "it loads"))
        answer = destination.ask("swap", {"volumes": volumes, "id": move.id})
        if not answer.get("ok"):
            raise MoveError(f"putting it in place there: {answer.get('why')}")
        step("swap", True, "the checked copy is now its own there")
        answer = destination.ask("start", {"role": move.role, "card": move.card, "mode": move.mode,
                                           "head": move.head, "plan": move.plan})
        if not answer.get("ok"):
            raise MoveError(f"starting there: {answer.get('why')}")
        began = time.monotonic()
        while True:
            answer = destination.ask("running", {"role": move.role, "head": move.head})
            if answer.get("ok"):
                break
            if time.monotonic() - began > wait:
                raise MoveError(f"it did not run there within {wait:.0f} s: {answer.get('why')}")
            sleep(5.0)
        step("start", True, f"it runs on {move.machine}" + (f"; the record moved on to row {answer.get('seq')}"
                                                             if answer.get("seq") is not None else ""))
    except Exception as error:  # noqa: BLE001 — whatever went wrong, it goes on where it was
        words = str(error) if isinstance(error, MoveError) else f"{type(error).__name__}: {error}"
        step("failed", False, words)
        try:
            destination.ask("discard", {"volumes": volumes, "id": move.id})
        except Exception as discard:  # noqa: BLE001
            say(f"[move] its copy there was not discarded ({discard}): it holds nothing that is not here")
        if stopped:
            source.start(move.role)
            say(f"[move] {move.role} runs here again, from its own volumes, as it was")
        move.state = "failed"
        source.record("moved", {"step": "failed", "role": move.role, "to": move.machine, "id": move.id, "why": words})
        shutil.rmtree(folder, ignore_errors=True)           # the tars: copies of what stays here
        return move
    move.state = "done"
    step("done", True, f"{move.role} runs on {move.machine}; here it stays stopped, its volumes kept as they were")
    destination.ask("discard", {"volumes": volumes, "staging_only": True, "id": move.id})
    shutil.rmtree(folder, ignore_errors=True)               # the tars: copies of what stays here
    return move


# ------------------------------------------------------------------ the command line (in the image, as root)
def main(argv: Optional[Sequence[str]] = None) -> int:
    """``pack``, ``land``, ``verify``, ``mark`` (the move's note in it) and ``unchanged`` (still what a copy
    landed with) one volume, as the steps' containers run them; JSON out."""
    parser = argparse.ArgumentParser(prog="python -m brain.console.move", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="step", required=True)
    pack = sub.add_parser("pack")
    pack.add_argument("--root", required=True)
    pack.add_argument("--out", required=True)
    pack.add_argument("--volume", default="")
    land = sub.add_parser("land")
    land.add_argument("--tar", required=True)
    land.add_argument("--root", required=True)
    mark = sub.add_parser("mark")
    mark.add_argument("--root", required=True)
    mark.add_argument("--note", required=True, help="the note, as JSON (``MARK``)")
    unchanged = sub.add_parser("unchanged")
    unchanged.add_argument("--root", required=True)
    unchanged.add_argument("--digest", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--root", required=True)
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--no-load", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.step == "mark":
            note = json.loads(args.note)
            (Path(args.root) / MARK).write_text(json.dumps(note, sort_keys=True) + "\n")
            print(json.dumps({"ok": True}))
        elif args.step == "unchanged":
            now = files_digest(files_of(Path(args.root)))
            print(json.dumps({"ok": now == args.digest, "digest": now}))
            return 0 if now == args.digest else 1
        elif args.step == "pack":
            print(json.dumps(pack_volume(Path(args.root), Path(args.out), args.volume)))
        elif args.step == "land":
            print(json.dumps({"members": land_volume(Path(args.tar), Path(args.root))}))
        else:
            manifest = json.loads(Path(args.manifest).read_text())
            problems = verify_volume(Path(args.root), manifest, load=not args.no_load)
            print(json.dumps({"ok": not problems, "problems": problems}))
            return 0 if not problems else 1
    except MoveError as error:
        print(json.dumps({"ok": False, "why": str(error)}))
        return 1
    return 0


def new_id(role: str, machine: str) -> str:
    """A move's id: when, what and where."""
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{role}-{machine}-{hashlib.sha256(os.urandom(8)).hexdigest()[:6]}"


if __name__ == "__main__":
    sys.exit(main())
