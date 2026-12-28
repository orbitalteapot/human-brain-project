"""The nightly backup: everything the life keeps, to another machine at home, every night.

    ./hbp backup --schedule nightly --to me@nas.lan:/volume1/hbp     # the owner, once
    ./hbp backup --off
    ./hbp restore --from me@nas.lan:/volume1/hbp --night 2027-01-14

The owner's rule is that nothing is lost unless they want it lost (docs/data.md); a disk
that fails would lose everything at once. So every night, once the life's night is over and
saved, the Spark's ``backup`` container (deploy/compose.yaml: by the house's clock, as the
record's jobs and the battery are kept) copies what ``./hbp backup`` covers (the life's home:
its brain and the checkpoints' history, every memory, the day's frames; the record and the
record's home; the gateway's state and settings; the owner's settings folder) to a folder on
another machine of the house the owner chose (the 32 GB PC, a NAS), over ssh, through the
door's relay on a network of its own: it can reach that one machine's ssh port and nothing
else, never the internet. The keys and tokens that open the house's doors are never in it
(``SECRETS``): after a restore they are made, or paired, again.

**What a night's backup is.** A folder ``<PATH>/<night>/`` (the night as the life's ledger names
it: ``2027-01-14`` is the night of the 14th, 01:00-05:00 on the 15th), one folder in it per
volume and ``settings/``, made by ``rsync --link-dest`` against the night before: a file that did
not change is a hard link to the night before's (no second copy), so 30 nights cost one full
copy and what changed. Owners and modes are kept on the backup machine in extended attributes
(``rsync --fake-super``: the account there need not be root; its disk must keep user xattrs,
as ext4, XFS, btrfs and ZFS do), so a restore gives every file its owner back. A night is
written to ``<PATH>/.partial-<night>/`` and renamed only once checked: a folder named by a night
is a whole one. The newest ``keep`` (30) whole nights are kept; older ones are removed, and
with them, within a month, the people who withdrew (docs/operations.md, section 9).

**Checked, every night** (``verify``). rsync checks every file it sends; then the files sent
tonight, and the whole record, are compared again by checksum (``rsync -c``; every file on
Sundays): a file that differs and was not written during the copy is a failed backup. Files the
life wrote while they were copied (its lifelog, its record's day, its logs) are sent again and,
if still moving, counted as such. The record's hash chain is walked on the backup's own copy (the
day files that differ from the Spark's are fetched back and walked in their place): it must be
intact. The outcome goes to ``status.json`` in the owner's ``~/.config/hbp/backup/`` (``./hbp
status``: "last good backup: <when>, <size>"; a warning when one failed or the last good one is
older than ``STALE_HOURS``), to ``history.jsonl`` there (one line a night, for good), and to the
record as a note when one fails, when one is stale, and when one works again.

Only the standard library at import (``./hbp`` loads this file by path for ``status``); the job
itself runs in the image, with ssh and rsync, and the record's code for the chain.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

#: The whole nights kept on the backup machine, and when a last good one is too old.
KEEP, STALE_HOURS = 30, 36.0
#: How long the job waits for a night that has not ended yet (it overran), at most.
WAIT_HOURS, WAIT_EVERY = 3.0, 60.0
#: In the owner's settings folder (``~/.config/hbp/backup``): the key, ssh's known host, the
#: outcome of the last tries, one line a night for good, and the disk's samples.
KEY, KNOWN_HOSTS, STATUS, HISTORY, DISK = "key", "known_hosts", "status.json", "history.jsonl", "disk.jsonl"
#: On the backup machine: a night being written, and what each whole night says of itself.
PARTIAL, SUMMARY = ".partial-", ".hbp-backup.json"
NIGHT = re.compile(r"^\d{4}-\d{2}-\d{2}(\.\d+)?$")
#: Owners and modes kept in xattrs on the backup machine (its account need not be root).
FAKE_SUPER = "rsync --fake-super"
#: The record's folder among the backup's (``./hbp``'s volume name).
RECORD = "record"
#: What a night's backup never holds (rsync's patterns, from the sources' top): the keys and tokens
#: that open the house's doors. The backup machine is another machine, and a month of nights stays
#: there: this backup's own ssh key, the console agent's key, the owner's tokens (the page's, the
#: world's, the console's, the owner's) and pairing and API keys (the gateway's, the code writer's)
#: in the settings; the enrolled devices' keys; the life's world-being token and its research and
#: page tokens; the record's tokens and the visitors' join tokens; the anchor key (its public half
#: stays); the web gateway's pre-shared key; the door's TLS key (``./hbp up`` makes a new one). After a restore they are made again (``./hbp up``
#: makes the research and page tokens and the anchor key) or paired again (docs/operations.md).
#: Everything else of the settings goes, the trip's folder with it (``trip/``: the copy of the life
#: kept from before a trip's return, and the voices and faces held back at home).
SECRETS = ("/settings/backup/key", "/settings/agent/key", "/settings/*token*", "/settings/*.key",
           "/settings/devices.json", "/life-home/.config/", "/life-home/.brain/",
           "/life-home/human-brain-project/research/.token", "/life-home/human-brain-project/research/.page-token",
           "/record/.token", "/record/.page-token", "/record/join/", "/record-home/.ssh/hbp-anchor",
           "/web-config/gateway.key", "/settings/door-tls/")
#: How the nightly job's lines begin in the logs.
TAG = "[backup]"


#: The home network's ranges (``./hbp``'s ``HOME_V4``, ``HOME_V6``): a machine of the house is on them.
HOME_RANGES = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8", "169.254.0.0/16", "100.64.0.0/10",
               "::1/128", "fc00::/7", "fe80::/10")


# ------------------------------------------------------------------ where it goes
def off_home(host: str, resolve: Optional[Callable] = None) -> str:
    """Why ``host`` is not a machine of the house from here: it does not resolve, or one of its addresses is off
    the home network (``HOME_RANGES``); "" when every one is on it. Where no door relays the backup (a machine of
    the house backing up its own world), the job goes nowhere else."""
    import ipaddress
    import socket

    try:
        found = sorted({str(info[4][0]) for info in (resolve or socket.getaddrinfo)(host, 22)})
    except (OSError, UnicodeError):
        return f"{host} does not resolve here"
    ranges = [ipaddress.ip_network(r) for r in HOME_RANGES]
    away = [a for a in found if not any(ipaddress.ip_address(a.split("%")[0]) in n for n in ranges
                                        if n.version == ipaddress.ip_address(a.split("%")[0]).version)]
    if not found or away:
        return (f"{host} is at {', '.join(away)}, off the home network: the nightly backup goes to a machine of the "
                f"house only, never over the internet" if away else f"{host} has no address here")
    return ""


def parse_target(text: str) -> Tuple[str, str, str]:
    """``USER@HOST:PATH`` (or ``HOST:PATH``) as (user, host, path); ValueError for anything else.
    The path is absolute or relative to the account's home there, never with ``..``."""
    text = (text or "").strip()
    where, sep, path = text.partition(":")
    if not sep or not where or not path:
        raise ValueError(f"{text!r} is not HOST:PATH (for example me@nas.lan:/volume1/hbp)")
    user, _, host = where.rpartition("@")
    if not host or any(c.isspace() for c in host) or "/" in host:
        raise ValueError(f"{text!r}: no host before the ':'")
    if host.startswith("-") or user.startswith("-"):           # never an option to ssh or rsync
        raise ValueError(f"{text!r}: a host or user does not begin with '-'")
    path = path.rstrip("/") or "/"
    if ".." in path.split("/") or not all(c.isalnum() or c in "/._-~" for c in path) or path in ("/", "~"):
        raise ValueError(f"{text!r}: the path is a folder of its own (letters, digits, / . _ - ~), not the root")
    return user, host, path


class Target:
    """The backup machine as the job reaches it: ``user@host`` (``host`` is the name ssh is given:
    on the Spark the door's relay, ``alias`` the machine's own name, for its host key), on
    ``port``, with ``key`` and ``known_hosts``; ``path`` the folder of the nights there."""

    def __init__(self, user: str, host: str, path: str, port: int = 22, key: str = "", known_hosts: str = "",
                 alias: str = "", batch: bool = True):
        self.user, self.host, self.path, self.port = user, host, path, int(port)
        self.key, self.known_hosts, self.alias, self.batch = key, known_hosts, alias, batch

    def address(self) -> str:
        """``user@host`` (just ``host`` without a user)."""
        return f"{self.user}@{self.host}" if self.user else self.host

    def ssh(self) -> List[str]:
        """ssh's words, without the address: never asking (a key, BatchMode; ``batch`` False: the
        owner's own ssh, which may ask), the host key kept on first use, alive over a long copy."""
        words = ["ssh", "-p", str(self.port), *(["-o", "BatchMode=yes"] if self.batch else []),
                 "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=30"]
        if self.key:
            words += ["-i", self.key, "-o", "IdentitiesOnly=yes"]
        if self.known_hosts:
            words += ["-o", f"UserKnownHostsFile={self.known_hosts}", "-o", "StrictHostKeyChecking=accept-new"]
        if self.alias:
            words += ["-o", f"HostKeyAlias={self.alias}"]
        return words

    def run(self, script: str, check: bool = True, capture: bool = True) -> subprocess.CompletedProcess:
        """A shell command on the backup machine."""
        done = subprocess.run([*self.ssh(), self.address(), script], text=True,
                              stdout=subprocess.PIPE if capture else None, stderr=subprocess.PIPE if capture else None)
        if check and done.returncode != 0:
            raise BackupFailed(f"on {self.alias or self.host}: {script[:80]!r} failed ({done.returncode}): "
                               f"{(done.stderr or '').strip()[-400:]}")
        return done

    def rsync(self, *words: str) -> List[str]:
        """rsync's words to and from the backup machine (owners kept there in xattrs)."""
        return ["rsync", "-e", " ".join(shlex.quote(w) for w in self.ssh()), f"--rsync-path={FAKE_SUPER}", *words]

    def describe(self) -> str:
        """``USER@HOST:PATH`` as the owner gave it (the machine's own name, not the relay's)."""
        return f"{self.user + '@' if self.user else ''}{self.alias or self.host}:{self.path}"

    def remote(self, rel: str = "") -> str:
        """``user@host:PATH/rel`` for rsync."""
        return f"{self.address()}:{self.path}/{rel}" if rel else f"{self.address()}:{self.path}/"


class BackupFailed(RuntimeError):
    """A night's backup that did not happen or did not check, said in words."""


def nights(target: Target) -> List[str]:
    """The whole nights on the backup machine, oldest first (``YYYY-MM-DD``, a second one the
    same night ``YYYY-MM-DD.1``)."""
    done = target.run(f"mkdir -p {shlex.quote(target.path)} && ls -1A {shlex.quote(target.path)}")
    return sorted((n for n in done.stdout.split() if NIGHT.match(n)), key=_night_order)


def _night_order(name: str) -> Tuple[str, int]:
    day, _, n = name.partition(".")
    return day, int(n or 0)


def night_of(when: dt.datetime) -> str:
    """The night a moment belongs to, as the life's ledger names it (brain/agency/night.py): the
    evening's date, so the night of the 14th is 01:00-05:00 on the 15th."""
    return (when - dt.timedelta(hours=12)).date().isoformat()


# ------------------------------------------------------------------ the outcome, for ./hbp status
def read_status(state: Path) -> Dict[str, object]:
    """``status.json`` of the state folder ({} when there is none)."""
    try:
        value = json.loads((Path(state) / STATUS).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def size_words(n: float) -> str:
    """Bytes in words: ``1.2 GB``, ``340 MB``."""
    for unit, size in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= size:
            return f"{n / size:.1f} {unit}"
    return f"{int(n)} B"


def describe_status(status: Dict[str, object], now: Optional[float] = None,
                    stale_hours: float = STALE_HOURS) -> Tuple[str, bool]:
    """One line for ``./hbp status`` and ``check``: when the last good backup was and how big it is,
    and whether to warn (the last try failed, or the last good one is older than ``stale_hours``,
    or there is none)."""
    now = time.time() if now is None else float(now)
    good = status.get("last_good") if isinstance(status.get("last_good"), dict) else None
    tried = status.get("last_try") if isinstance(status.get("last_try"), dict) else None
    if good:
        when = dt.datetime.fromtimestamp(float(good["t"])).strftime("%Y-%m-%d %H:%M")
        line = (f"last good backup: {when}, {size_words(float(good.get('bytes', 0)))} (the night of {good.get('night')}, "
                f"{size_words(float(good.get('sent', 0)))} new; {len({str(n).split('.')[0] for n in status.get('nights') or []})} "
                f"nights kept "
                f"at {status.get('to', '?')})")
        age = (now - float(good["t"])) / 3600.0
    else:
        line, age = "last good backup: none yet", None
    warn = False
    if tried and not tried.get("ok"):
        when = dt.datetime.fromtimestamp(float(tried["t"])).strftime("%Y-%m-%d %H:%M")
        line += f". WARNING: the backup of {when} FAILED: {tried.get('problem', '?')}"
        warn = True
    if age is None or age > stale_hours:
        line += (f". WARNING: no good backup for {age:.0f} hours" if age is not None else
                 ". WARNING: no good backup yet")
        warn = True
    return line, warn


# ------------------------------------------------------------------ the nightly job
class Job:
    """One night's backup of the folders under ``sources`` (one per volume, and ``settings``) to
    ``target``, its outcome kept in ``state``. ``log`` says what it does; ``clock`` is the time."""

    def __init__(self, sources: Path, target: Target, state: Path, keep: int = KEEP,
                 log: Callable[[str], None] = print, clock: Callable[[], float] = time.time,
                 full: Optional[bool] = None, owner: Tuple[int, int] = (-1, -1)):
        self.sources, self.target, self.state, self.keep = Path(sources), target, Path(state), int(keep)
        self.log, self.clock, self.owner = log, clock, owner
        self.full = full

    # -------------------------------------------------------------- bookkeeping
    def _write_state(self, name: str, text: str, append: bool = False) -> None:
        """A file of the state folder, the owner's (``owner``), readable by them."""
        path = self.state / name
        self.state.mkdir(parents=True, exist_ok=True)
        if append:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(text)
        else:
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, path)
        try:
            os.chmod(path, 0o644)
            if self.owner[0] >= 0:
                os.chown(path, *self.owner)
        except OSError:
            pass

    def _local_files(self) -> Tuple[int, int]:
        """How many files the sources hold, and their bytes (each hard-linked file once)."""
        count, total, seen = 0, 0, set()
        for here, _, files in os.walk(self.sources):
            for name in files:
                try:
                    info = os.lstat(os.path.join(here, name))
                except OSError:
                    continue
                count += 1
                if (info.st_dev, info.st_ino) not in seen:
                    seen.add((info.st_dev, info.st_ino))
                    total += info.st_size
        return count, total

    # -------------------------------------------------------------- the steps
    def wait_for_the_night(self, ledger: Optional[Path], wait_hours: float = WAIT_HOURS,
                           sleep: Callable[[float], None] = time.sleep) -> str:
        """Tonight's night, once it has ended (its ledger says so, or there was none tonight), or
        after ``wait_hours`` (said: what is backed up then is what was saved by then)."""
        tonight = night_of(dt.datetime.fromtimestamp(self.clock()))
        waited = 0.0
        while ledger is not None and ledger.is_file():
            try:
                entry = json.loads(ledger.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                break
            if entry.get("night") != tonight or entry.get("state") == "ended":
                break
            if waited >= wait_hours * 3600.0:
                self.log(f"{TAG} the night of {tonight} has not ended after {wait_hours:.0f} hours: backing up "
                         f"what it has saved")
                break
            if not waited:
                self.log(f"{TAG} the night of {tonight} has not ended yet: waiting for it")
            sleep(WAIT_EVERY)
            waited += WAIT_EVERY
        return tonight

    def copy(self, partial: str, previous: Optional[str], files: Optional[Path] = None) -> List[str]:
        """rsync the sources into ``partial`` on the backup machine (a file unchanged since the night
        ``previous`` is a hard link to it there); with ``files``, only those. Returns the files it
        sent (relative to the sources)."""
        words = ["-aH", "--numeric-ids", "--itemize-changes", "--out-format=%i %n", *_excluded()]
        if files is not None:
            words += [f"--files-from={files}"]
        else:
            words += ["--delete"]
        if previous:
            words += [f"--link-dest=../{previous}"]
        done = subprocess.run(self.target.rsync(*words, f"{self.sources}/", self.target.remote(partial) + "/"),
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if done.returncode not in (0, 24):        # 24: a file vanished as it was copied (the life's own)
            raise BackupFailed(f"rsync to {self.target.alias or self.target.host} failed ({done.returncode}): "
                               f"{done.stderr.strip()[-600:]}")
        return _sent(done.stdout)

    def compare(self, partial: str, files: Optional[Path]) -> List[str]:
        """The files (relative) whose bytes on the backup machine differ from the sources', or that
        are not there: read again whole on both sides (``rsync -c``); ``files``: only those."""
        return self.differences(partial, files)[0]

    def differences(self, partial: str, files: Optional[Path]) -> Tuple[List[str], List[str]]:
        """``compare``'s files, and those whose bytes are the same and only an attribute differs
        (a mode, an owner, a time: ``rsync -i``'s ``.f`` lines), each a list of their own."""
        words = ["-aH", "--numeric-ids", "--dry-run", "--checksum", "--itemize-changes", "--out-format=%i %n",
                 *_excluded()]
        if files is not None:
            words += [f"--files-from={files}"]
        done = subprocess.run(self.target.rsync(*words, f"{self.sources}/", self.target.remote(partial) + "/"),
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if done.returncode not in (0, 24):
            raise BackupFailed(f"the check against {self.target.alias or self.target.host} failed "
                               f"({done.returncode}): {done.stderr.strip()[-600:]}")
        found = [(f, attributes) for f, attributes in _itemized(done.stdout) if (self.sources / f).exists()]
        return [f for f, attributes in found if not attributes], [f for f, attributes in found if attributes]

    def verify(self, partial: str, sent: Sequence[str], began: float) -> Dict[str, object]:
        """What tonight's backup holds is what the sources held (``compare``: the files sent and
        the whole record, or everything with ``full``); a file written during the copy is sent
        again and, still moving, counted; one whose bytes are the same and only an attribute
        differs (a mode changed during the copy) has it set again and is counted as such, never
        as a broken file. Raises ``BackupFailed`` on a difference in bytes that is not the life
        writing. Returns the counts."""
        full = self.full if self.full is not None else dt.datetime.fromtimestamp(self.clock()).weekday() == 6
        listed: Optional[Path] = None
        with tempfile.TemporaryDirectory(prefix="hbp-backup-") as scratch:
            if not full:
                record = self.sources / RECORD
                names = set(sent)
                if record.is_dir():
                    names |= {p.relative_to(self.sources).as_posix() for p in record.rglob("*") if p.is_file()}
                listed = Path(scratch) / "files"
                listed.write_text("".join(f"{n}\n" for n in sorted(names)), encoding="utf-8")
            differ, attributes = self.differences(partial, listed)
            moving = [f for f in differ if _written_since(self.sources / f, began)]
            broken = [f for f in differ if f not in moving]
            if broken:
                raise BackupFailed(f"{len(broken)} files on the backup are not what was sent, though they did not "
                                   f"change here (first: {broken[0]})")
            still: List[str] = []
            left: List[str] = []
            if moving or attributes:
                # Written while they were copied: sent again. The same bytes with another mode, owner
                # or time (changed while they were copied): those set again. Never a broken file.
                again = Path(scratch) / "again"
                again.write_text("".join(f"{n}\n" for n in moving + attributes), encoding="utf-8")
                self.copy(partial, None, files=again)
                still, left = self.differences(partial, again)
                late = [f for f in still if not _written_since(self.sources / f, began)]
                if late:
                    raise BackupFailed(f"{len(late)} files did not reach the backup whole (first: {late[0]})")
        return {"checked": "every file" if full else f"{len(sent)} sent tonight and the record",
                "differed": len(differ), "sent again (written while copied)": len(moving),
                "still being written": len(still), **({"moving": still[:20]} if still else {}),
                "attributes set again (the same bytes)": len(attributes),
                **({"attributes still differ": left[:20]} if left else {})}

    def verify_record(self, partial: str) -> Dict[str, object]:
        """The record's hash chain walked on the backup's copy: its day files that differ from the
        sources' are fetched back, and the chain walked through them (the others are the same
        bytes). Raises ``BackupFailed`` when it is not intact."""
        record = self.sources / RECORD
        if not (record / "days").is_dir():
            return {"record": "none here"}
        from brain.research.record import verify

        days = f"{partial}/{RECORD}/days"
        done = subprocess.run(self.target.rsync("-a", "--dry-run", "--checksum", "--itemize-changes",
                                                "--out-format=%i %n", self.target.remote(days) + "/", f"{record}/days/"),
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if done.returncode not in (0, 24):
            raise BackupFailed(f"the backup's record could not be read ({done.returncode}): {done.stderr.strip()[-400:]}")
        differ = [Path(f).name for f in _sent(done.stdout) if f.endswith(".jsonl")]
        with tempfile.TemporaryDirectory(prefix="hbp-backup-record-") as scratch:
            fetched = Path(scratch) / "fetched"
            fetched.mkdir()
            if differ:
                names = Path(scratch) / "names"
                names.write_text("".join(f"{n}\n" for n in differ), encoding="utf-8")
                got = subprocess.run(self.target.rsync("-a", f"--files-from={names}", self.target.remote(days) + "/",
                                                       f"{fetched}/"), text=True, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE)
                if got.returncode != 0:
                    raise BackupFailed(f"the backup's record days could not be fetched: {got.stderr.strip()[-400:]}")
            view = Path(scratch) / "view"
            (view / "days").mkdir(parents=True)
            names_there = {p.name for p in (record / "days").glob("*.jsonl")} | {p.name for p in fetched.glob("*.jsonl")}
            for name in sorted(names_there):
                source = fetched / name if (fetched / name).exists() else record / "days" / name
                os.symlink(source, view / "days" / name)
            verdict = verify(view, live=True)
        if not verdict.ok:
            raise BackupFailed(f"the record's chain on the backup is not intact: {verdict.describe()}")
        return {"record": verdict.describe(), "record_days_fetched": len(differ)}

    def prune(self, kept: List[str], made: str) -> List[str]:
        """Remove the whole nights past the newest ``keep`` nights (counted as nights: a second
        backup of a night, ``YYYY-MM-DD.1``, is not a night more, and goes with its night; never the
        one just made), and nights begun but never finished before it. Returns the names removed."""
        days = sorted({n.split(".")[0] for n in kept})
        newest = set(days[-self.keep:]) if self.keep > 0 else set(days)
        old = [n for n in kept if n.split(".")[0] not in newest and n != made]
        listing = self.target.run(f"ls -1A {shlex.quote(self.target.path)}").stdout.split()
        stale = [n for n in listing if n.startswith(PARTIAL) and n != PARTIAL + made]
        for name in old + stale:
            self.target.run(f"rm -rf {shlex.quote(self.target.path + '/' + name)}")
        return old + stale

    def note(self, text: str) -> None:
        """A note in the record, as the owner (``brain.backup note``, its uid taken for that one row);
        said in the log when it cannot be written."""
        socket = os.environ.get("HBP_RECORD_SOCKET", "")
        if not socket or not Path(socket).exists() or self.owner[0] < 0:
            self.log(f"{TAG} (not in the record: no writer's socket here) {text}")
            return
        command = [sys.executable, "-m", "brain.backup", "note", "--socket", socket, "--text", text]
        if os.geteuid() == 0:
            command = ["setpriv", f"--reuid={self.owner[0]}", f"--regid={self.owner[1]}", "--clear-groups", *command]
        done = subprocess.run(command, text=True, capture_output=True)
        if done.returncode != 0:
            self.log(f"{TAG} the record did not take the note ({(done.stderr or '').strip()[-200:]}): {text}")

    # -------------------------------------------------------------- the whole night
    def run(self, ledger: Optional[Path] = None, sleep: Callable[[float], None] = time.sleep) -> Dict[str, object]:
        """Tonight's backup, start to end (the module docstring): wait for the night, copy, check,
        commit, prune, and say how it went (``status.json``, ``history.jsonl``, the record).
        Returns the outcome; ``ok`` False when it failed (nothing whole was named then)."""
        before = read_status(self.state)
        night = self.wait_for_the_night(ledger, sleep=sleep)
        began = self.clock()
        outcome: Dict[str, object] = {"t": began, "night": night, "ok": False, "to": self.target.describe()}
        try:
            kept = nights(self.target)
            made = night if night not in kept else f"{night}.{1 + max(_night_order(n)[1] for n in kept if n.split('.')[0] == night)}"
            previous = kept[-1] if kept else None
            partial = PARTIAL + made
            self.log(f"{TAG} the night of {night}: to {outcome['to']}/{made}"
                     + (f" (unchanged files linked to {previous})" if previous else " (the first, whole)"))
            sent = self.copy(partial, previous)
            checks = self.verify(partial, sent, began)
            checks.update(self.verify_record(partial))
            files, total = self._local_files()
            summary = {"night": night, "name": made, "t": self.clock(), "files": files, "bytes": total,
                       "sent_files": len(sent), "sent": sum(_size(self.sources / f) for f in sent),
                       "previous": previous, "checks": checks}
            self._put_summary(partial, summary)
            self.target.run(f"mv {shlex.quote(f'{self.target.path}/{partial}')} "
                            f"{shlex.quote(f'{self.target.path}/{made}')}")
            removed = self.prune(kept + [made], made)
            outcome.update(ok=True, name=made, files=files, bytes=total, sent=summary["sent"],
                           sent_files=len(sent), checks=checks, removed=removed, took=self.clock() - began)
            free = self._free_there()
            if free is not None:
                outcome["free_there"] = free
            self.log(f"{TAG} the night of {night} is backed up and checked: {files:,} files, {size_words(total)} "
                     f"({size_words(summary['sent'])} new), {checks.get('record')}"
                     + (f"; removed {', '.join(removed)}" if removed else ""))
        except (BackupFailed, OSError, subprocess.SubprocessError) as error:
            outcome["problem"] = str(error)[:600]
            self.log(f"{TAG} FAILED, the night of {night}: {error}")
        self._keep(before, outcome)
        self._disk()
        return outcome

    def _disk(self) -> None:
        """A sample of the life's disk for ``./hbp status`` (its rate of filling, the days left), and
        a note in the record when under ``WARN_DAYS`` are left (``brain/diskspace.py``)."""
        try:
            from brain import diskspace
        except ImportError:                       # loaded by path (./hbp): no samples from here
            return
        volume = self.sources / "life-home"
        if not volume.exists():
            return
        total, used, free = diskspace.usage(volume)
        samples = diskspace.Samples(self.state / DISK)
        samples.add(total, used, free, now=self.clock(), every=0.0)
        if self.owner[0] >= 0:
            try:
                os.chown(samples.path, *self.owner)
            except OSError:
                pass
        line, warn = diskspace.describe(total, used, free, samples.rate())
        self.log(f"{TAG} the life's disk: {line}")
        if warn:
            self.note(f"disk: {line}")

    def _put_summary(self, partial: str, summary: Dict[str, object]) -> None:
        """What a night says of itself, written into it on the backup machine."""
        path = shlex.quote(f"{self.target.path}/{partial}/{SUMMARY}")
        done = subprocess.run([*self.target.ssh(), self.target.address(), f"cat > {path}"],
                              input=json.dumps(summary, indent=1), text=True, capture_output=True)
        if done.returncode != 0:
            raise BackupFailed(f"the night's summary could not be written there: {done.stderr.strip()[-300:]}")

    def _free_there(self) -> Optional[int]:
        """Free bytes on the backup machine's disk (None when it does not say)."""
        done = self.target.run(f"df -Pk {shlex.quote(self.target.path)} | tail -n 1", check=False)
        try:
            return int(done.stdout.split()[3]) * 1024
        except (IndexError, ValueError):
            return None

    def _keep(self, before: Dict[str, object], outcome: Dict[str, object]) -> None:
        """The outcome into ``status.json`` and ``history.jsonl``, and a note in the record when it
        failed, when the last good one was too old, or when it works again after failing."""
        status = dict(before)
        status["last_try"] = {k: outcome.get(k) for k in ("t", "night", "ok", "problem", "name")}
        status["to"] = outcome.get("to")
        if outcome.get("ok"):
            status["last_good"] = {k: outcome.get(k) for k in ("t", "night", "name", "files", "bytes", "sent",
                                                                "sent_files", "checks", "free_there")}
            try:
                status["nights"] = nights(self.target)
            except BackupFailed:
                pass
        self._write_state(STATUS, json.dumps(status, indent=1))
        self._write_state(HISTORY, json.dumps(outcome) + "\n", append=True)
        good = before.get("last_good") if isinstance(before.get("last_good"), dict) else None
        stale = good is not None and (float(outcome["t"]) - float(good["t"])) / 3600.0 > STALE_HOURS
        failed_before = isinstance(before.get("last_try"), dict) and not before["last_try"].get("ok")
        if not outcome.get("ok"):
            self.note(f"backup: the night of {outcome['night']} was NOT backed up: {outcome.get('problem')}")
        elif stale or failed_before:
            self.note(f"backup: the night of {outcome['night']} is backed up and checked again "
                      f"({size_words(float(outcome['bytes']))}); the last good one before it was "
                      f"{dt.datetime.fromtimestamp(float(good['t'])).strftime('%Y-%m-%d %H:%M') if good else 'none'}")
        if stale and not outcome.get("ok"):
            self.note(f"backup: no good backup for {(float(outcome['t']) - float(good['t'])) / 3600.0:.0f} hours")


def _excluded() -> List[str]:
    """rsync's words that leave ``SECRETS`` out of a copy and its check."""
    return [f"--exclude={pattern}" for pattern in SECRETS]


def _sent(output: str) -> List[str]:
    """The files (not folders, links or deletions) of rsync's itemized lines (``%i %n``)."""
    return [name for name, _ in _itemized(output)]


def _itemized(output: str) -> List[Tuple[str, bool]]:
    """The files (not folders, links or deletions) of rsync's itemized lines (``%i %n``), each
    with whether only its attributes differ: no transfer and neither checksum nor size (``.f``,
    with ``c`` and ``s`` unset: a mode, an owner, a group, a time, an ACL or extended attribute)."""
    out = []
    for line in output.splitlines():
        code, _, name = line.partition(" ")
        if len(code) >= 2 and code[1] == "f" and code[0] in "<>ch.":
            if code[0] == "." and set(code[2:]) <= {".", " "}:
                continue                                    # unchanged
            attributes = code[0] == "." and code[2:4] in ("..", "  ", ". ", " .")
            out.append((name.split(" => ")[0].strip(), attributes))   # a hard link names what it links to
    return out


def _written_since(path: Path, began: float) -> bool:
    """Whether ``path`` was written at or after ``began`` (by the life, during the copy)."""
    try:
        return path.stat().st_mtime >= began - 2.0
    except OSError:
        return True


def _size(path: Path) -> int:
    """A file's size (0 when it is gone)."""
    try:
        return path.stat().st_size
    except OSError:
        return 0


# ------------------------------------------------------------------ the command line
def _note(socket: str, text: str) -> int:
    """Write ``text`` as a note in the record through the writer's ``socket`` (as whoever runs it)."""
    from brain.research.recorder import RemoteRecord

    record = RemoteRecord(socket)
    record.note(text, who="backup")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``nightly``: tonight's backup (the backup container's clock runs it); ``note``: a note in the
    record; ``status``: the last outcome in one line."""
    parser = argparse.ArgumentParser(prog="python -m brain.backup", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    night = sub.add_parser("nightly", help="tonight's backup, once the night has ended")
    night.add_argument("--sources", type=Path, required=True, help="a folder per volume, and settings/")
    night.add_argument("--state", type=Path, required=True, help="the owner's ~/.config/hbp/backup")
    night.add_argument("--to", default=os.environ.get("HBP_BACKUP_TO", ""), help="USER@HOST:PATH")
    night.add_argument("--via", default=os.environ.get("HBP_BACKUP_VIA", ""),
                       help="HOST:PORT ssh connects to (the door's relay), the target's own name kept for its key")
    night.add_argument("--keep", type=int, default=int(os.environ.get("HBP_BACKUP_KEEP") or KEEP))
    night.add_argument("--ledger", type=Path, default=None, help="the night's ledger beside the checkpoint")
    night.add_argument("--full", action="store_true", help="compare every file, not only tonight's (Sundays do)")
    night.add_argument("--home-only", action="store_true",
                       help="only to a backup machine whose every address here is on the home network (no door relays "
                            "it: a machine of the house backing up its own world)")
    note = sub.add_parser("note", help="a note in the record")
    note.add_argument("--socket", required=True)
    note.add_argument("--text", required=True)
    look = sub.add_parser("status", help="the last backup, in one line")
    look.add_argument("--state", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "note":
        return _note(args.socket, args.text)
    if args.command == "status":
        line, warn = describe_status(read_status(args.state))
        print(line)
        return 1 if warn else 0
    if not args.to:
        print(f"{TAG} no backup machine set (./hbp backup --schedule nightly --to HOST:PATH): nothing to do")
        return 0
    user, host, path = parse_target(args.to)
    port, alias = 22, ""
    if args.via:
        via_host, _, via_port = args.via.rpartition(":")
        host, alias, port = via_host, host, int(via_port)
    target = Target(user, host, path, port=port, key=str(args.state / KEY), known_hosts=str(args.state / KNOWN_HOSTS),
                    alias=alias)
    owner = (int(os.environ.get("HBP_OWNER_UID", "-1") or -1), int(os.environ.get("HBP_OWNER_GID", "-1") or -1))
    if args.home_only and off_home(host):
        # Never over the internet: a failed night, said as any (status, history), and nothing sent.
        job = Job(args.sources, target, args.state, keep=args.keep, owner=owner)
        now = time.time()
        job._keep(read_status(args.state), {"t": now, "night": night_of(dt.datetime.fromtimestamp(now)), "ok": False,
                                            "to": target.describe(), "problem": off_home(host)})
        print(f"{TAG} not backed up: {off_home(host)}")
        return 1
    ledger = args.ledger
    if ledger is None:                   # the life's checkpoint's night ledger (the newest, if several)
        found = sorted((args.sources / "life-home" / "human-brain-project" / "checkpoints").glob("*.night.json"),
                       key=lambda p: p.stat().st_mtime)
        ledger = found[-1] if found else None
    outcome = Job(args.sources, target, args.state, keep=args.keep, full=True if args.full else None,
                  owner=owner).run(ledger)
    return 0 if outcome.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
