"""Daily anchors: the record's newest hash, copied each day to another machine, so a rewrite is caught.

    python -m brain.research.anchor push  --root research --ssh hbp-anchor@nas.local
    python -m brain.research.anchor push  --root research --to /mnt/anchors
    python -m brain.research.anchor check --root research --ssh hbp-anchor@nas.local

The record's chain (``record.py``) has no key: whoever can write the record's folder can
rewrite rows and recompute every hash after them, and ``verify`` then finds the chain
intact (``docs/security-review.md``, M8). What makes it mean something is a hash kept
where that someone cannot reach. Each day ``push`` (the ``hbp-anchor.timer`` unit, as
the record's account) appends one line, an **anchor**::

    {"day": "2027-01-05", "hash": "<the newest row's hash>", "seq": 1234, "t": 1767600000.25}

to an append-only log on another machine, and to a local copy (``--local``, default
``<root>/anchors.jsonl``). ``check`` reads the anchors back (the other machine's and the
local copy) and walks the chain: it must pass through every one, each at its very row. A
rewrite since an anchor is reported plainly: which anchors still hold, the first that no
longer does, and so between which rows history was changed. ``push`` checks the same
first, and refuses to anchor a chain that no longer passes through the anchors before it.

**The other machine** keeps the log so that the Spark's accounts can add to it and read
it, never change it:

* ``--ssh USER@HOST``: through SSH with a key that may run one command only
  (``deploy/anchor-authorized_keys.example``: ``restrict,command="anchor-append.sh"``).
  That command (``deploy/anchor-append.sh``) takes ``append`` (one line on standard input,
  checked to be an anchor, appended under a lock) and ``read`` (the log), nothing else;
  ``chattr +a`` on the file makes it append-only even for its owner.
* ``--to DIR``: a folder mounted from elsewhere (a NAS share, a write-once store); the
  anchor is appended to ``DIR/anchors.jsonl``.

``check`` also says when the local copy and the other machine's log disagree (a line
missing or changed on either side), and how old the newest anchor is (``system_check.py``
wants one under 26 hours old).

No external services but ``ssh``: the standard library and files.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .record import DEFAULT_ROOT, day_files, file_mode, utc_day, verify

PathLike = Union[str, Path]

LOG_NAME = "anchors.jsonl"
#: What an anchor line is, exactly (``deploy/anchor-append.sh`` checks the same).
LINE = re.compile(r'^\{"day":"\d{4}-\d{2}-\d{2}","hash":"[0-9a-f]{64}","seq":\d{1,15},"t":\d{1,12}(\.\d{1,6})?\}$')
#: The newest anchor should be younger than this (a day, and slack for the timer).
MAX_AGE_HOURS = 26.0
SSH_TIMEOUT = 60.0


class AnchorError(RuntimeError):
    """Anchors could not be read or written."""


# ------------------------------------------------------------------ anchors
def anchor_line(anchor: Dict[str, Any]) -> str:
    return json.dumps({"day": anchor["day"], "hash": anchor["hash"], "seq": int(anchor["seq"]),
                       "t": round(float(anchor["t"]), 3)}, sort_keys=True, separators=(",", ":"))


def parse(text: str, where: str = "") -> Tuple[List[Dict[str, Any]], List[str]]:
    """The anchors in a log's text, and what in it is not an anchor (said, not skipped
    silently)."""
    anchors, problems = [], []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if not LINE.match(line):
            problems.append(f"{where} line {number} is not an anchor")
            continue
        anchors.append(json.loads(line))
    return anchors, problems


def newest_row(root: PathLike = DEFAULT_ROOT) -> Optional[Dict[str, Any]]:
    """The last complete row of the record (read from the end of the newest day file that
    has one; a line still being written is not one). Changes nothing."""
    for path in reversed(day_files(root)):
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            end = handle.tell()
            block, tail = 1 << 16, b""
            position = end
            while position > 0:
                step = min(block, position)
                position -= step
                handle.seek(position)
                tail = handle.read(step) + tail
                lines = tail.split(b"\n")
                complete = lines[:-1]                      # what follows the last newline is unfinished
                if position > 0:
                    complete = complete[1:]                # the first may be cut by the block
                for line in reversed(complete):
                    if line.strip():
                        try:
                            return json.loads(line)
                        except json.JSONDecodeError:
                            return None
    return None


def make_anchor(root: PathLike = DEFAULT_ROOT, clock: Callable[[], float] = time.time) -> Dict[str, Any]:
    row = newest_row(root)
    if row is None:
        raise AnchorError(f"{root} holds no row to anchor")
    now = clock()
    return {"day": utc_day(now), "hash": row["hash"], "seq": int(row["seq"]), "t": round(now, 3)}


def hashes_at(root: PathLike, seqs: Iterable[int]) -> Dict[int, str]:
    """The hash of the row at each of ``seqs`` (rows the record no longer has are absent)."""
    wanted = set(int(s) for s in seqs)
    found: Dict[int, str] = {}
    if not wanted:
        return found
    last = max(wanted)
    for path in day_files(root):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.endswith("\n"):
                    break
                head = line[:40]
                match = re.match(r'\{"seq":(\d+)', head)
                seq = int(match.group(1)) if match else json.loads(line).get("seq")
                if seq in wanted:
                    found[seq] = json.loads(line).get("hash")
                if seq is not None and seq >= last:
                    return found
    return found


# ------------------------------------------------------------------ where they are kept
def append_line(path: PathLike, line: str) -> None:
    """Append one line to a log: under a lock, never through a symbolic link, synced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
                 file_mode(path.parent))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, (line + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


def read_text(path: PathLike) -> str:
    path = Path(path)
    if not path.exists():
        return ""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        return handle.read()


@dataclass
class Folder:
    """Anchors in ``<folder>/anchors.jsonl`` (a share mounted from another machine)."""
    folder: Path

    @property
    def name(self) -> str:
        return str(Path(self.folder) / LOG_NAME)

    def append(self, line: str) -> None:
        append_line(Path(self.folder) / LOG_NAME, line)

    def read(self) -> str:
        return read_text(Path(self.folder) / LOG_NAME)


@dataclass
class SSH:
    """Anchors on another machine, through a key whose only command is
    ``deploy/anchor-append.sh`` (``append`` or ``read``)."""
    destination: str
    key: Optional[Path] = None
    options: List[str] = field(default_factory=list)
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run

    @property
    def name(self) -> str:
        return f"ssh {self.destination}"

    def _command(self, verb: str) -> List[str]:
        command = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
                   "-o", f"ConnectTimeout={int(SSH_TIMEOUT // 4)}"]
        if self.key is not None:
            command += ["-i", str(self.key), "-o", "IdentitiesOnly=yes"]
        return command + list(self.options) + [self.destination, verb]

    def append(self, line: str) -> None:
        done = self.run(self._command("append"), input=line + "\n", capture_output=True, text=True,
                        timeout=SSH_TIMEOUT)
        if done.returncode != 0 or "ok" not in (done.stdout or ""):
            raise AnchorError(f"{self.name} did not take the anchor: {(done.stderr or done.stdout).strip()[:300]}")

    def read(self) -> str:
        done = self.run(self._command("read"), capture_output=True, text=True, timeout=SSH_TIMEOUT)
        if done.returncode != 0:
            raise AnchorError(f"{self.name} did not give its anchors: {(done.stderr or '').strip()[:300]}")
        return done.stdout or ""


# ------------------------------------------------------------------ checking
@dataclass
class Finding:
    ok: bool
    anchors: int = 0
    newest: Optional[Dict[str, Any]] = None
    lines: List[str] = field(default_factory=list)

    def age_hours(self, now: Optional[float] = None) -> Optional[float]:
        if self.newest is None:
            return None
        return ((time.time() if now is None else now) - float(self.newest["t"])) / 3600.0

    def describe(self) -> str:
        return "\n".join(self.lines)


def _day_of(anchor: Dict[str, Any]) -> str:
    return f"{anchor.get('day')} (row {anchor.get('seq')})"


def check_anchors(root: PathLike, anchors: Sequence[Dict[str, Any]], live: bool = True) -> Finding:
    """Whether the chain at ``root`` is whole and passes through every anchor, each at
    its row; in words, the first anchor it no longer passes through and the last that
    still holds, so the reader knows between which rows history was changed."""
    unique = {(int(a["seq"]), a["hash"]): a for a in anchors}
    ordered = [unique[k] for k in sorted(unique)]
    finding = Finding(ok=True, anchors=len(ordered),
                      newest=max(ordered, key=lambda a: float(a["t"])) if ordered else None)
    whole = verify(root, live=live)
    if not whole.ok:
        finding.ok = False
        finding.lines.append(f"BROKEN: the chain itself is broken: {whole.problem}")
    if not ordered:
        finding.lines.append("no anchors yet: nothing proves the record was not rewritten "
                             "(python -m brain.research.anchor push)")
        return finding
    hashes = hashes_at(root, [a["seq"] for a in ordered])
    held = [a for a in ordered if hashes.get(int(a["seq"])) == a["hash"]]
    failed = [a for a in ordered if hashes.get(int(a["seq"])) != a["hash"]]
    if failed:
        finding.ok = False
        first = failed[0]
        before = [a for a in held if int(a["seq"]) < int(first["seq"])]
        now = hashes.get(int(first["seq"]))
        what = ("the record no longer has that row (rows were removed)" if now is None
                else f"that row's hash is now {now[:16]}, the anchor says {first['hash'][:16]}")
        since = (f"it still matches the anchor of {_day_of(before[-1])}, so history was changed "
                 f"between rows {before[-1]['seq']} and {first['seq']}" if before
                 else "no earlier anchor holds either: history was changed at or before that row")
        finding.lines.append(f"REWRITTEN: the record no longer passes through the anchor of "
                             f"{_day_of(first)}: {what}; {since}. {len(failed)} of {len(ordered)} "
                             f"anchors no longer hold.")
    if finding.ok:
        newest = ordered[-1]
        finding.lines.append(f"intact: {whole.rows} rows, through all {len(ordered)} anchors (the "
                             f"newest of {_day_of(newest)})")
    return finding


def compare(local: Sequence[Dict[str, Any]], remote: Sequence[Dict[str, Any]], where: str) -> List[str]:
    """What the local copy and the other machine's log disagree on."""
    mine = {anchor_line(a) for a in local}
    theirs = {anchor_line(a) for a in remote}
    out = []
    if theirs - mine:
        out.append(f"the local copy lacks {len(theirs - mine)} anchor(s) that {where} has (the local "
                   f"copy was changed, or a push wrote only there)")
    if mine - theirs:
        out.append(f"{len(mine - theirs)} local anchor(s) are not on {where} (a push that did not "
                   f"reach it, or a local copy that was changed)")
    return out


# ------------------------------------------------------------------ push and check
def gather(local: Optional[Path], targets: Sequence[Any]) -> Tuple[List[Dict[str, Any]], List[str], bool]:
    """Every anchor known (local copy and targets), what disagrees, and whether every
    target answered."""
    lines: List[str] = []
    answered = True
    mine: List[Dict[str, Any]] = []
    if local is not None:
        mine, problems = parse(read_text(local), str(local))
        lines += problems
    every = list(mine)
    for target in targets:
        try:
            theirs, problems = parse(target.read(), target.name)
        except (AnchorError, OSError, subprocess.SubprocessError) as error:
            answered = False
            lines.append(f"could not read the anchors on {target.name}: {error}")
            continue
        lines += problems
        if local is not None:
            lines += compare(mine, theirs, target.name)
        every += theirs
    return every, lines, answered


def push(root: PathLike, local: Optional[Path], targets: Sequence[Any],
         clock: Callable[[], float] = time.time) -> Tuple[int, List[str]]:
    """Check the chain against every anchor known, then append a new one to each target
    and to the local copy. (exit status, what to say): 0 pushed everywhere, 1 a target
    did not take it, 2 the chain no longer passes through the anchors (nothing pushed)."""
    known, said, _ = gather(local, targets)
    finding = check_anchors(root, known)
    if not finding.ok:
        return 2, said + finding.lines + ["Not anchored: a new anchor would vouch for a rewritten "
                                          "record. Find out what changed it first."]
    anchor = make_anchor(root, clock)
    line = anchor_line(anchor)
    status = 0
    for target in targets:
        try:
            target.append(line)
            said.append(f"anchored row {anchor['seq']} ({anchor['hash'][:16]}) on {target.name}")
        except (AnchorError, OSError, subprocess.SubprocessError) as error:
            status = 1
            said.append(f"NOT on {target.name}: {error}")
    if local is not None:
        append_line(local, line)
        said.append(f"kept in {local}")
    return status, said


def check(root: PathLike, local: Optional[Path], targets: Sequence[Any],
          max_age_hours: float = MAX_AGE_HOURS, now: Optional[float] = None) -> Tuple[int, List[str]]:
    """(exit status, what to say): 0 intact and fresh, 1 intact but the newest anchor is
    old or a place could not be read, 2 rewritten or broken."""
    known, said, answered = gather(local, targets)
    finding = check_anchors(root, known)
    said += finding.lines
    status = 0 if finding.ok else 2
    age = finding.age_hours(now)
    if age is not None:
        said.append(f"the newest anchor is {age:.1f} hours old")
        if status == 0 and age > max_age_hours:
            status = 1
            said.append(f"older than {max_age_hours:g} hours: is hbp-anchor.timer running?")
    if status == 0 and (not answered or not known):
        status = 1
    return status, said


def default_local(root: PathLike) -> Path:
    return Path(root) / LOG_NAME


def _targets(args) -> List[Any]:
    out: List[Any] = []
    for destination in args.ssh or []:
        out.append(SSH(destination, key=args.key, options=list(args.ssh_option or [])))
    for folder in args.to or []:
        out.append(Folder(Path(folder)))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m brain.research.anchor",
                                     description="The record's newest hash, kept on another machine.")
    parser.add_argument("command", choices=("push", "check"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the record's folder")
    parser.add_argument("--local", type=Path, default=None,
                        help=f"the local copy of the anchors (default <root>/{LOG_NAME})")
    parser.add_argument("--no-local", action="store_true", help="keep no local copy")
    parser.add_argument("--ssh", action="append", default=[], metavar="USER@HOST",
                        help="another machine's anchor log, through the one-command key "
                             "(deploy/anchor-authorized_keys.example); repeatable")
    parser.add_argument("--key", type=Path, default=None,
                        help="the SSH key for --ssh (default: ssh's own, e.g. ~/.ssh/hbp-anchor via "
                             "~/.ssh/config)")
    parser.add_argument("--ssh-option", action="append", default=[], help="an extra ssh argument")
    parser.add_argument("--to", action="append", default=[], metavar="DIR",
                        help="a folder mounted from elsewhere: DIR/anchors.jsonl; repeatable")
    parser.add_argument("--max-age", type=float, default=MAX_AGE_HOURS,
                        help=f"check: the newest anchor may be this many hours old (default {MAX_AGE_HOURS:g})")
    args = parser.parse_args(argv)
    local = None if args.no_local else (args.local or default_local(args.root))
    targets = _targets(args)
    if not (args.root / "days").is_dir():
        print(f"{args.root} holds no record (no days/ folder)")
        return 1
    if args.command == "push":
        if not targets:
            print("push where? --ssh USER@HOST or --to DIR (another machine): a local copy alone "
                  "proves nothing against someone who can write this machine")
            return 1
        status, said = push(args.root, local, targets)
    else:
        status, said = check(args.root, local, targets, max_age_hours=args.max_age)
    for line in said:
        print(line)
    return status


if __name__ == "__main__":
    sys.exit(main())
