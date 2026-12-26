"""Daily anchors: the record's newest hash, copied each day to another machine, so a rewrite is caught.

    python -m brain.research.anchor push  --root research --ssh hbp-anchor@nas.local
    python -m brain.research.anchor push  --root research --to /mnt/anchors
    python -m brain.research.anchor check --root research --ssh hbp-anchor@nas.local
    python -m brain.research.anchor rebase --root research --ssh hbp-anchor@nas.local \
        --reason "the disk failed; restored the backup of 2027-03-01"

The record's chain (``record.py``) has no key: whoever can write the record's folder can
rewrite rows and recompute every hash after them, and ``verify`` then finds the chain
intact (``docs/security-review.md``, M8). What makes it mean something is a hash kept
where that someone cannot reach. Each day ``push`` (the ``hbp-anchor.timer`` unit, as
the record's account) appends one line, an **anchor**::

    {"day": "2027-01-05", "hash": "<the newest row's hash>", "seq": 1234, "t": 1767600000.25}

to an append-only log on another machine, and to a local copy (``--local``, default
``<root>/anchors.jsonl``). ``check`` reads the anchors back (the other machine's and the
local copy) and checks the chain: it must pass through every one, each at its very row. A
rewrite since an anchor is reported plainly: which anchors still hold, the first that no
longer does, and so between which rows history was changed. ``push`` checks the same
first, and refuses to anchor a chain that no longer passes through the anchors before it.

**The verified prefix** (``verified.py``): an anchor also carries ``"verified"``, the hash
of the newest entry of ``<root>/verified.jsonl``, the closed days already walked, each
with the SHA-256 of its bytes. ``push`` walks row by row only what the anchored prefix
does not vouch for (today, and the days closed since the last push), confirms every closed
day against the prefix, adds entries for the days it walked, and anchors the prefix with
the head. ``check`` does the same without writing; the prefix counts only as far as the
other machines' anchors vouch for it, so whoever rewrites a day and the prefix together is
caught there. ``--full`` walks every row (``hbp-verify.timer``, weekly) and, where it may,
keeps its result in the prefix (a ``full`` entry). The other machine's
``deploy/anchor-append.sh`` must be the one that takes the ``verified`` field.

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

**A record restored from a backup** is shorter than its newest anchors (or, once the life
wrote again, different after the backup's last row): ``check`` reports rows removed and
``push`` refuses, every day. ``rebase`` is the owner's explicit answer, run as the record's
own account (the account that owns its ``days/``; on the Spark ``hbp-record``, which only
the owner can become): it checks that the record is whole and is the history every anchor
saw up to the row it names (``--seq``, default the newest row: rebase before the life
writes again), that no anchor beyond that row still holds (the backup is not newer than
it says), and then appends a **re-baseline** line to every log, the other machines' and
the local copy::

    {"day": "2027-03-02", "hash": "<row N's hash>", "rebase": "<the reason>", "seq": N, "t": ...}

It says, in the logs that cannot be changed, that history was restored to row N and why.
From then on an anchor written before it for a row after N is *retired* (that history
was lost with the disk), every other anchor must still hold, the re-baseline itself holds
row N like an anchor, and the daily pushes go on. The old anchors stay in the logs as
they were. The reason is kept in plain ASCII, at most 200 characters, without quotes or
backslashes (``deploy/anchor-append.sh`` checks the same).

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

from . import verified as prefix_log
from .record import DEFAULT_ROOT, GENESIS, day_files, file_mode, utc_day

PathLike = Union[str, Path]

LOG_NAME = "anchors.jsonl"
#: What an anchor line is, exactly — or a re-baseline (``"rebase"``: why history was
#: restored to that row; printable ASCII but quotes and backslashes); ``"verified"``: the
#: newest entry of the verified prefix when it was pushed. ``deploy/anchor-append.sh``
#: checks the same.
LINE = re.compile(r'^\{"day":"\d{4}-\d{2}-\d{2}","hash":"[0-9a-f]{64}",(?:"rebase":"[\x20\x21\x23-\x5b\x5d-\x7e]{1,200}",)?'
                  r'"seq":\d{1,15},"t":\d{1,12}(\.\d{1,6})?(?:,"verified":"[0-9a-f]{64}")?\}$')
#: The longest reason a re-baseline keeps.
REASON_CHARS = 200
#: The newest anchor should be younger than this (a day, and slack for the timer).
MAX_AGE_HOURS = 26.0
SSH_TIMEOUT = 60.0


class AnchorError(RuntimeError):
    """Anchors could not be read or written."""


# ------------------------------------------------------------------ anchors
def anchor_line(anchor: Dict[str, Any]) -> str:
    """An anchor as the one line its logs keep: its day, hash, seq and time (and its
    re-baseline reason and verified prefix when it has them), as canonical JSON."""
    line = {"day": anchor["day"], "hash": anchor["hash"], "seq": int(anchor["seq"]),
            "t": round(float(anchor["t"]), 3)}
    if anchor.get("rebase"):
        line["rebase"] = str(anchor["rebase"])
    if anchor.get("verified"):
        line["verified"] = str(anchor["verified"])
    return json.dumps(line, sort_keys=True, separators=(",", ":"))


def plain_reason(text: str) -> str:
    """A re-baseline's reason as the logs keep it: ASCII (accents dropped), no quotes or
    backslashes, one line, at most ``REASON_CHARS`` characters."""
    import unicodedata

    text = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii")
    text = text.replace('"', "'").replace("\\", "/")
    text = "".join(c if " " <= c <= "~" else " " for c in text)
    return " ".join(text.split())[:REASON_CHARS].strip()


def is_rebase(anchor: Dict[str, Any]) -> bool:
    """Whether the anchor is a re-baseline (it carries a reason for one)."""
    return bool(anchor.get("rebase"))


def standing(anchors: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """``(standing, retired)``: an anchor is retired by a re-baseline written after it to a
    row before its own (that history was restored away); every other one stands, the
    re-baselines among them. Both in the chain's order."""
    rebases = [a for a in anchors if is_rebase(a)]
    keep, gone = [], []
    for anchor in sorted(anchors, key=lambda a: (int(a["seq"]), float(a["t"]))):
        later = [r for r in rebases if r is not anchor and float(r["t"]) > float(anchor["t"])
                 and int(anchor["seq"]) > int(r["seq"])]
        (gone if later else keep).append(anchor)
    return keep, gone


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


def make_anchor(root: PathLike = DEFAULT_ROOT, clock: Callable[[], float] = time.time,
                verified: Optional[str] = None) -> Dict[str, Any]:
    """An anchor for the newest row; ``verified``: the verified prefix's newest entry."""
    row = newest_row(root)
    if row is None:
        raise AnchorError(f"{root} holds no row to anchor")
    now = clock()
    anchor = {"day": utc_day(now), "hash": row["hash"], "seq": int(row["seq"]), "t": round(now, 3)}
    if verified and verified != GENESIS:
        anchor["verified"] = verified
    return anchor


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
    """The text of the file at ``path`` (``""`` when there is none), never read through a
    link."""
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
        """Where its anchors are, for messages."""
        return str(Path(self.folder) / LOG_NAME)

    def append(self, line: str) -> None:
        """Append one anchor line to the folder's log."""
        append_line(Path(self.folder) / LOG_NAME, line)

    def read(self) -> str:
        """The folder's anchor log, as text."""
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
        """Where its anchors are, for messages."""
        return f"ssh {self.destination}"

    def _command(self, verb: str) -> List[str]:
        command = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
                   "-o", f"ConnectTimeout={int(SSH_TIMEOUT // 4)}"]
        if self.key is not None:
            command += ["-i", str(self.key), "-o", "IdentitiesOnly=yes"]
        return command + list(self.options) + [self.destination, verb]

    def append(self, line: str) -> None:
        """Send one anchor line to the other machine (``AnchorError`` unless it answers
        ``ok``)."""
        done = self.run(self._command("append"), input=line + "\n", capture_output=True, text=True,
                        timeout=SSH_TIMEOUT)
        if done.returncode != 0 or "ok" not in (done.stdout or ""):
            said = (done.stderr or done.stdout).strip()[:300]
            if "not an anchor line" in said and '"verified"' in line:
                said += (" (its deploy/anchor-append.sh may be older than the verified prefix: install "
                         "this repository's copy there)")
            raise AnchorError(f"{self.name} did not take the anchor: {said}")

    def read(self) -> str:
        """The other machine's anchor log, as text (``AnchorError`` if it does not give it)."""
        done = self.run(self._command("read"), capture_output=True, text=True, timeout=SSH_TIMEOUT)
        if done.returncode != 0:
            raise AnchorError(f"{self.name} did not give its anchors: {(done.stderr or '').strip()[:300]}")
        return done.stdout or ""


# ------------------------------------------------------------------ checking
@dataclass
class Finding:
    """What checking the anchors found: whether the chain holds through them, how many there
    are, the newest, the lines that say it, and the walk behind it."""

    ok: bool
    anchors: int = 0
    newest: Optional[Dict[str, Any]] = None
    lines: List[str] = field(default_factory=list)
    #: The walk behind it (``verified.Walk``): what it confirmed, and how.
    walk: Optional[Any] = None

    def age_hours(self, now: Optional[float] = None) -> Optional[float]:
        """How old the newest anchor is, in hours (``None`` without one)."""
        if self.newest is None:
            return None
        return ((time.time() if now is None else now) - float(self.newest["t"])) / 3600.0

    def describe(self) -> str:
        """The finding, as lines of text."""
        return "\n".join(self.lines)


def _day_of(anchor: Dict[str, Any]) -> str:
    return f"{anchor.get('day')} (row {anchor.get('seq')})"


def check_anchors(root: PathLike, anchors: Sequence[Dict[str, Any]], live: bool = True,
                  trusted: Optional[Sequence[Dict[str, Any]]] = None, full: bool = False) -> Finding:
    """Whether the chain at ``root`` is whole and passes through every anchor, each at
    its row; in words, the first anchor it no longer passes through and the last that
    still holds, so the reader knows between which rows history was changed. Anchors a
    re-baseline retired (``standing``) are not asked to hold; the re-baselines are said.

    The chain is checked by ``verified.walk``: closed days the verified prefix vouches for
    are confirmed by their digest. ``trusted``: the anchors whose ``verified`` hashes
    vouch for the prefix (default: all of ``anchors``; ``push`` and ``check`` give the
    other machines'); every anchor's must still be in it. ``full``: walk every row."""
    unique = {(int(a["seq"]), a["hash"], str(a.get("rebase") or "")): a for a in anchors}
    every = [unique[k] for k in sorted(unique)]
    ordered, retired = standing(every)
    finding = Finding(ok=True, anchors=len(ordered),
                      newest=max(every, key=lambda a: float(a["t"])) if every else None)
    walked = prefix_log.walk(root, live=live, collect=[int(a["seq"]) for a in ordered],
                             trust=every if trusted is None else list(trusted), require=every, full=full)
    finding.walk = walked
    whole = walked.verdict
    if walked.problem:
        finding.ok = False
        finding.lines.append(f"PREFIX: {walked.problem}")
    if not whole.ok:
        finding.ok = False
        finding.lines.append(f"BROKEN: {whole.problem}")
    if not ordered:
        finding.lines.append("no anchors yet: nothing proves the record was not rewritten "
                             "(python -m brain.research.anchor push)")
        return finding
    # Where the walk stopped early, the anchored rows past the break are read as they are,
    # to say which anchors still hold.
    hashes = walked.hashes if whole.ok else hashes_at(root, [a["seq"] for a in ordered])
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
    finding.lines.append(f"checked: {walked.how()}")
    for rebase in (a for a in every if is_rebase(a)):
        gone = sum(1 for a in retired if float(a["t"]) < float(rebase["t"]) and int(a["seq"]) > int(rebase["seq"]))
        finding.lines.append(f"re-baselined on {rebase['day']}: history was restored to row {rebase['seq']} "
                             f"({rebase['rebase']}); {gone} earlier anchor(s) beyond it retired")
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
    every, lines, answered, _ = gathered(local, targets)
    return every, lines, answered


def gathered(local: Optional[Path], targets: Sequence[Any]) \
        -> Tuple[List[Dict[str, Any]], List[str], bool, Optional[List[Dict[str, Any]]]]:
    """``gather``, and the anchors the other machines gave: the ones that vouch for the
    verified prefix (None when no target answered: then the local copy's do)."""
    lines: List[str] = []
    answered = True
    mine: List[Dict[str, Any]] = []
    remote: Optional[List[Dict[str, Any]]] = None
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
        remote = (remote or []) + theirs
    return every, lines, answered, remote


def extend(root: PathLike, walked: Any, clock: Callable[[], float] = time.time) -> Tuple[Optional[str], List[str]]:
    """Add to the verified prefix the closed days a push's walk confirmed
    (``walked.confirmed``), and give the hash its anchor should carry: the prefix's newest
    entry, when the walk confirmed everything up to it; None when it cannot vouch for the
    prefix (it could not be written, or another process added to it during the walk)."""
    head = walked.prefix.head
    if not walked.confirmed:
        return (head if head != GENESIS else None), []
    where = prefix_log.log_path(root)
    try:
        added = prefix_log.append(root, walked.confirmed, expect=head, clock=clock)
    except OSError as error:
        return None, [f"the verified prefix was not extended ({where}: {error}): this anchor does not "
                      f"vouch for it, and the days it would hold are walked row by row until one does"]
    if added is None:
        return None, [f"the verified prefix ({where}) changed while this push walked: this anchor does not "
                      f"vouch for it; the next push will"]
    days = sorted({e["day"] for e in added})
    span = days[0] if len(days) == 1 else f"{days[0]} to {days[-1]}"
    return added[-1]["hash"], [f"verified prefix: {len(added)} closed day(s) added ({span})"]


def push(root: PathLike, local: Optional[Path], targets: Sequence[Any],
         clock: Callable[[], float] = time.time, full: bool = False) -> Tuple[int, List[str]]:
    """Check the chain against every anchor known, then append a new one to each target
    and to the local copy. (exit status, what to say): 0 pushed everywhere, 1 a target
    did not take it, 2 the chain no longer passes through the anchors (nothing pushed).
    The check confirms closed days by the verified prefix where the other machines'
    anchors vouch for it (``full``: walks every row); the days it walked are added to the
    prefix, and the new anchor carries the prefix's newest entry."""
    known, said, _, remote = gathered(local, targets)
    finding = check_anchors(root, known, trusted=remote, full=full)
    if not finding.ok:
        return 2, said + finding.lines + ["Not anchored: a new anchor would vouch for a rewritten "
                                          "record. Find out what changed it first."]
    verified, words = extend(root, finding.walk, clock)
    said += [line for line in finding.lines if line.startswith("checked:")] + words
    anchor = make_anchor(root, clock, verified=verified)
    line = anchor_line(anchor)
    status = 0
    vouched = f", and the verified prefix ({verified[:16]})" if verified else ""
    for target in targets:
        try:
            target.append(line)
            said.append(f"anchored row {anchor['seq']} ({anchor['hash'][:16]}){vouched} on {target.name}")
        except (AnchorError, OSError, subprocess.SubprocessError) as error:
            status = 1
            said.append(f"NOT on {target.name}: {error}")
    if local is not None:
        append_line(local, line)
        said.append(f"kept in {local}")
    return status, said


def keep_full(root: PathLike, finding: Finding, clock: Callable[[], float] = time.time) -> List[str]:
    """Keep a whole walk's result in the verified prefix (a ``full`` entry, said by
    ``system_check``), where this account may write it."""
    path = prefix_log.log_path(root)
    if not os.access(path if path.exists() else path.parent, os.W_OK):
        return []
    walked = finding.walk
    problem = next((line for line in finding.lines if line.startswith(("BROKEN", "REWRITTEN", "PREFIX"))), "")
    entry = {"kind": "full", "ok": bool(finding.ok), "rows": walked.verdict.rows, "head": walked.verdict.head,
             "problem": problem[:500], "seconds": round(walked.seconds, 1)}
    try:
        prefix_log.append(root, [entry], clock=clock)
    except OSError as error:
        return [f"the whole walk's result was not kept ({path}: {error})"]
    return [f"the whole walk's result was kept in {path}"]


def check(root: PathLike, local: Optional[Path], targets: Sequence[Any],
          max_age_hours: float = MAX_AGE_HOURS, now: Optional[float] = None,
          full: bool = False, clock: Callable[[], float] = time.time) -> Tuple[int, List[str]]:
    """(exit status, what to say): 0 intact and fresh, 1 intact but the newest anchor is
    old or a place could not be read, 2 rewritten or broken. Closed days are confirmed
    by the verified prefix where the other machines' anchors vouch for it; ``full``
    walks every row (and keeps the result in the prefix, where it may)."""
    known, said, answered, remote = gathered(local, targets)
    finding = check_anchors(root, known, trusted=remote, full=full)
    said += finding.lines
    if full:
        said += keep_full(root, finding, clock)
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


def _places(local: Optional[Path], targets: Sequence[Any]) -> List[Tuple[str, Callable[[str], None], set]]:
    """Every place anchors are kept: (name, append, the lines it holds now)."""
    out = []
    if local is not None:
        out.append((str(local), lambda line, where=local: append_line(where, line),
                    {anchor_line(a) for a in parse(read_text(local))[0]}))
    for target in targets:
        out.append((target.name, target.append, {anchor_line(a) for a in parse(target.read())[0]}))
    return out


def rebase(root: PathLike, local: Optional[Path], targets: Sequence[Any], reason: str,
           seq: Optional[int] = None, clock: Callable[[], float] = time.time) -> Tuple[int, List[str]]:
    """Re-baseline the anchors after the record was restored from a backup (see the
    module): (exit status, what to say). 0 recorded everywhere; 1 refused or a place did
    not take it (nothing, or not everything, written: run it again); 2 the record is not
    the anchored history up to row ``seq`` (nothing written)."""
    reason = plain_reason(reason)
    if not reason:
        return 1, ["a re-baseline needs a reason, in words (--reason): it is kept in the logs for good"]
    if not targets:
        return 1, ["rebase where? --ssh USER@HOST or --to DIR: the other machines' logs must say it too"]
    known, said, answered = gather(local, targets)
    if not answered:
        return 1, said + ["Not re-baselined: every machine that keeps the anchors must answer, so the "
                          "restore is said in every log."]
    finding = check_anchors(root, known, full=True)
    whole = finding.walk.verdict
    if not whole.ok:
        return 2, said + [f"Not re-baselined: the restored record itself is broken ({whole.problem}); "
                          f"restore a backup whose chain is whole."]
    places = _places(local, targets)
    if finding.ok:
        # A re-baseline written to some places only (a machine was down): finish it.
        missing = [(name, append, line) for line in sorted({anchor_line(a) for a in known if is_rebase(a)})
                   for name, append, lines in places if line not in lines]
        for name, append, line in missing:
            append(line)
            said.append(f"completed an earlier re-baseline on {name}")
        if missing:
            return 0, said + finding.lines
        return 1, said + finding.lines + ["Nothing to re-baseline: the record passes through every anchor."]
    newest = newest_row(root)
    target_seq = int(newest["seq"]) if seq is None else int(seq)
    unique = {(int(a["seq"]), a["hash"], str(a.get("rebase") or "")): a for a in known}
    held, _ = standing(list(unique.values()))
    hashes = hashes_at(root, [target_seq] + [int(a["seq"]) for a in held])
    if target_seq not in hashes:
        return 1, said + [f"Not re-baselined: the record has no row {target_seq} (its newest is "
                          f"{newest['seq'] if newest else 'none'})."]
    below = [a for a in held if int(a["seq"]) <= target_seq]
    beyond = [a for a in held if int(a["seq"]) > target_seq]
    broken = [a for a in below if hashes.get(int(a["seq"])) != a["hash"]]
    if broken:
        first = broken[0]
        return 2, said + [f"Not re-baselined: the record is not the history the anchors saw up to row "
                          f"{target_seq}: the anchor of {_day_of(first)} no longer holds. A re-baseline "
                          f"vouches only for anchored history: restore a backup that is, or name an "
                          f"earlier row (--seq) if the record was restored to one."]
    still = [a for a in beyond if hashes.get(int(a["seq"])) == a["hash"]]
    if still:
        return 1, said + [f"Not re-baselined: the anchor of {_day_of(still[-1])} still holds, so the record "
                          f"was restored to row {still[-1]['seq']} or later, not {target_seq}: give "
                          f"--seq {still[-1]['seq']} or later."]
    now = clock()
    line = anchor_line({"day": utc_day(now), "hash": hashes[target_seq], "rebase": reason,
                        "seq": target_seq, "t": round(now, 3)})
    status, taken = 0, 0
    for name, append, _ in reversed(places):           # the other machines first, the local copy last
        try:
            append(line)
            taken += 1
            said.append(f"re-baselined on {name}")
        except (AnchorError, OSError, subprocess.SubprocessError) as error:
            status = 1
            said.append(f"NOT on {name}: {error} (run it again: it finishes what is missing)")
    if taken:
        # The prefix vouched for days as they were before the restore: it starts again, and
        # the next push walks every day once (verified.py).
        try:
            moved = prefix_log.set_aside(root, clock)
        except OSError as error:
            status = 1
            said.append(f"the verified prefix could not be set aside ({error}): move "
                        f"{prefix_log.log_path(root)} away by hand")
        else:
            if moved is not None:
                said.append(f"the verified prefix was set aside ({moved.name}): the next push walks every day")
    said.append(f"History was restored to row {target_seq} ({reason}). {len(beyond)} anchor(s) beyond it "
                f"are retired; {len(below)} before it still hold. The daily anchors go on from here.")
    return status, said


def _owns_record(root: Path) -> bool:
    """Whether this process runs as the account that owns the record (its ``days/``)."""
    try:
        return not hasattr(os, "getuid") or (root / "days").stat().st_uid == os.getuid()
    except OSError:
        return False


def default_local(root: PathLike) -> Path:
    """The local copy of the anchors: ``anchors.jsonl`` in the record's folder."""
    return Path(root) / LOG_NAME


def _targets(args) -> List[Any]:
    out: List[Any] = []
    for destination in args.ssh or []:
        out.append(SSH(destination, key=args.key, options=list(args.ssh_option or [])))
    for folder in args.to or []:
        out.append(Folder(Path(folder)))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: ``push`` the newest hash, ``check`` the chain against the anchors,
    or ``rebase``."""
    parser = argparse.ArgumentParser(prog="python -m brain.research.anchor",
                                     description="The record's newest hash, kept on another machine.")
    parser.add_argument("command", choices=("push", "check", "rebase"))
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
    parser.add_argument("--reason", default="",
                        help="rebase: why history was restored (kept in every log, plain ASCII)")
    parser.add_argument("--seq", type=int, default=None,
                        help="rebase: the restored record's last row from the backup (default: its "
                             "newest row; rebase before the life writes again)")
    parser.add_argument("--yes", action="store_true", help="rebase: do not ask for confirmation")
    parser.add_argument("--full", action="store_true",
                        help="push, check: walk every row, not only what the verified prefix does not vouch "
                             "for (hbp-verify.timer runs check --full weekly)")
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
        status, said = push(args.root, local, targets, full=args.full)
    elif args.command == "rebase":
        if not _owns_record(args.root):
            print(f"rebase is run as the account that owns the record ({args.root / 'days'}): on the "
                  f"Spark, sudo -u hbp-record env HOME=/srv/hbp/record ...")
            return 1
        if not args.reason.strip():
            print("rebase needs --reason: why the record was restored, in words (kept in every log)")
            return 1
        if not args.yes:
            newest = newest_row(args.root)
            row = args.seq if args.seq is not None else (newest or {}).get("seq")
            try:
                answer = input(f"Say in every anchor log, for good, that the record's history was restored "
                               f"to row {row}? Type {row} to go on: ")
            except EOFError:
                answer = ""
            if answer.strip() != str(row):
                print("Nothing was written.")
                return 1
        status, said = rebase(args.root, local, targets, args.reason, seq=args.seq)
    else:
        status, said = check(args.root, local, targets, max_age_hours=args.max_age, full=args.full)
    for line in said:
        print(line)
    return status


if __name__ == "__main__":
    sys.exit(main())
