"""The life's log, kept for good: a command's output as Docker shows it, and in a file a day.

    keep_log.py --to /srv/hbp/life/logs --name life -- python run_life.py ...

Docker keeps a container's output in a log of its own, capped (``HBP_LOG_SIZE`` x
``HBP_LOG_FILES``, 100 MB by default) so a disk never fills with it; past the cap the oldest
lines are deleted. The life's own lines are worth more than that (its nights, its battery, its
saves, what failed and when: docs/data.md), so its command runs under this keeper, which passes
every line on to its own output (Docker's log, as before) and appends it to
``<to>/<name>/YYYY-MM-DD.log`` (the house's day: this container's local time). Once a day is
over its file is compressed (``.log.gz``), checked (it decompresses to exactly the day's bytes)
and only then is the plain file removed. Nothing deletes the compressed days.

A signal to the keeper (SIGINT, as the life's container is stopped; SIGTERM; SIGHUP) goes on to
the command, and the keeper ends with the command's exit status. When the day's file cannot be
written (a full disk) the line still reaches Docker's log, and the keeper says so there, once
an hour, loudly: the life itself pauses on a full disk (``brain/diskspace.py``).

Only the standard library: it runs from the image's code, never the life's clone.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence

#: How often a log that cannot be written is said again, at most (seconds).
SAY_AGAIN = 3600.0


def day_of(t: float) -> str:
    """The house's day at ``t`` (local time: Europe/Oslo in the containers)."""
    return time.strftime("%Y-%m-%d", time.localtime(t))


def compress(path: Path) -> bool:
    """``path`` (a day's plain log) to ``path.gz``: written beside it, read back and compared
    byte for byte (by SHA-256), renamed, and only then the plain file removed. True when done;
    False leaves the plain file as it was."""
    target = path.with_name(path.name + ".gz")
    partial = path.with_name("." + path.name + ".gz.partial")
    try:
        plain = hashlib.sha256()
        with open(path, "rb") as source, gzip.open(partial, "wb", compresslevel=6) as out:
            for block in iter(lambda: source.read(1 << 20), b""):
                plain.update(block)
                out.write(block)
        back = hashlib.sha256()
        with gzip.open(partial, "rb") as again:
            for block in iter(lambda: again.read(1 << 20), b""):
                back.update(block)
        if back.digest() != plain.digest():
            partial.unlink(missing_ok=True)
            return False
        with open(partial, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(partial, target)
        path.unlink()
        return True
    except OSError:
        partial.unlink(missing_ok=True)
        return False


def compress_past_days(folder: Path, today: str) -> List[str]:
    """Compress every plain day file in ``folder`` older than ``today``. Returns their names."""
    done = []
    for path in sorted(folder.glob("????-??-??.log")):
        if path.stem < today and compress(path):
            done.append(path.name)
    return done


class Keeper:
    """Appends lines to the file of the day they came on, opening the next day's file as the
    house's day turns, and compressing the day before in the background."""

    def __init__(self, folder: Path, out=None, clock=time.time):
        self.folder, self.clock = Path(folder), clock
        self.out = out if out is not None else sys.stdout.buffer
        self.day, self.handle = "", None
        self.said = 0.0
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            compress_past_days(self.folder, day_of(self.clock()))
        except OSError as error:
            self._say(f"cannot keep its log in {self.folder}: {error}")

    def _say(self, text: str) -> None:
        """A problem with the kept log, in Docker's log (at most once an hour)."""
        now = time.monotonic()
        if self.said and now - self.said < SAY_AGAIN:
            return
        self.said = now
        self.out.write(f"!! [log] {text}: these lines are in Docker's capped log only\n".encode())
        self.out.flush()

    def line(self, data: bytes) -> None:
        """One line of the command's output: on to Docker's log, and into the day's file."""
        self.out.write(data)
        self.out.flush()
        try:
            day = day_of(self.clock())
            if day != self.day:
                if self.handle is not None:
                    self.handle.close()
                    finished = self.folder / f"{self.day}.log"
                    threading.Thread(target=compress, args=(finished,), daemon=True).start()
                self.day, self.handle = day, open(self.folder / f"{day}.log", "ab")
            self.handle.write(data)
            self.handle.flush()
        except OSError as error:
            self.handle = None
            self.day = ""
            self._say(f"cannot write {self.folder}: {error}")

    def close(self) -> None:
        """The day's file closed (it is compressed when a later day starts)."""
        if self.handle is not None:
            try:
                self.handle.close()
            except OSError:
                pass
            self.handle = None


def run(command: Sequence[str], folder: Path) -> int:
    """Run ``command`` with its output through a ``Keeper`` into ``folder``; signals go on to it.
    Returns its exit status."""
    child = subprocess.Popen(list(command), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)

    def forward(number, _frame) -> None:
        try:
            child.send_signal(number)
        except OSError:
            pass

    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, forward)
    keeper = Keeper(folder)
    try:
        for data in iter(child.stdout.readline, b""):
            keeper.line(data)
    finally:
        keeper.close()
    return child.wait()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (the module docstring)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("usage: keep_log.py --to DIR --name NAME -- COMMAND ...")
    split = argv.index("--")
    parser = argparse.ArgumentParser(prog="keep_log.py")
    parser.add_argument("--to", required=True, help="the folder the logs are kept in")
    parser.add_argument("--name", required=True, help="this command's own folder in it")
    args = parser.parse_args(argv[:split])
    command = argv[split + 1:]
    if not command:
        raise SystemExit("keep_log.py: no command given after --")
    return run(command, Path(args.to) / args.name)


if __name__ == "__main__":
    raise SystemExit(main())
