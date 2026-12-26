"""Disk space: what is left, how fast it goes, and what the life does when it runs out.

Nothing the life keeps is let go to make room (docs/data.md), so a disk fills as it lives:
the day's frames, the checkpoints' history, its memories, its record. Two things keep that
from ever costing anything:

* **Warned well before** (``./hbp status`` and ``./hbp check``, the nightly backup): the
  machine's free space and how fast it went over the days measured (``Samples``, one line a
  check in a file of the owner's) give the days left at that rate; under ``WARN_DAYS`` (30)
  they say so, every time, with what to do.
* **Paused, never dropped** (``Guard``, in the life's loop, ``live_in_world.Living.run``):
  once the life's disk has less than ``$HBP_DISK_FLOOR_GB`` (``FLOOR_GB``, 10 GB) free, or a
  write fails for want of space (``ENOSPC``, ``EDQUOT``: ``full``), the life stops living: no
  tick is lived, so nothing new is made that could not be kept, and what it holds stays in
  memory. It says so, loudly, every ``SAY_EVERY`` seconds, and looks again every
  ``LOOK_EVERY``; it lives on by itself once space is back (more disk, or the owner moved
  something off it). Its saves refuse rather than half-write (``checkpoint.safe_save``).

Only the standard library: ``./hbp`` (Python 3.9, no packages) loads this file by path.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

PathLike = Union[str, Path]

#: Free space under which the life pauses (GB), unless ``$HBP_DISK_FLOOR_GB`` says otherwise.
FLOOR_ENV, FLOOR_GB = "HBP_DISK_FLOOR_GB", 10.0
#: Days of space left at the measured rate under which status, check and the backup warn.
WARN_DAYS = 30.0
#: A paused life looks for space again this often, and says it is paused this often (seconds).
LOOK_EVERY, SAY_EVERY = 60.0, 600.0
#: The rate is measured over this many days at most, and over half a day at least.
RATE_DAYS, RATE_MIN_DAYS = 30.0, 0.5
#: Samples kept in the file (a few years of one an hour, at a few dozen bytes each).
SAMPLES_KEPT = 50_000
GB = 1e9


def full(error: BaseException) -> bool:
    """Whether ``error`` is a write refused for want of space (a full disk, or a quota)."""
    return isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT)


def usage(path: PathLike) -> Tuple[int, int, int]:
    """``(total, used, free)`` bytes of the file system ``path`` is on (its nearest existing
    parent when it does not exist yet)."""
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    return tuple(shutil.disk_usage(path))


def floor_gb() -> float:
    """The free space (GB) under which the life pauses: ``$HBP_DISK_FLOOR_GB``, else ``FLOOR_GB``."""
    try:
        return max(float(os.environ.get(FLOOR_ENV, FLOOR_GB)), 0.0)
    except ValueError:
        return FLOOR_GB


class Samples:
    """How full a disk was, over time: one JSON line a sample (``{"t", "used", "free", "total"}``)
    in a file of its own, from which ``days_left`` measures the rate it fills."""

    def __init__(self, path: PathLike):
        self.path = Path(path)

    def read(self) -> List[dict]:
        """Every sample, oldest first (a line that does not parse is not one)."""
        out = []
        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError:
            return out
        for line in text.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and {"t", "used", "free"} <= row.keys():
                out.append(row)
        return out

    def add(self, total: int, used: int, free: int, now: Optional[float] = None, every: float = 3600.0) -> dict:
        """Append a sample (none when the last one is less than ``every`` seconds old); the file
        is cut back to its newest ``SAMPLES_KEPT`` now and then (a sample is a measurement of the
        disk, not data the life lives with). Returns the sample."""
        now = time.time() if now is None else float(now)
        row = {"t": now, "used": int(used), "free": int(free), "total": int(total)}
        rows = self.read()
        if rows and now - float(rows[-1]["t"]) < every:
            return row
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if len(rows) >= SAMPLES_KEPT:
                kept = rows[-(SAMPLES_KEPT // 2):] + [row]
                temporary = self.path.with_name(self.path.name + ".tmp")
                temporary.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
                os.replace(temporary, self.path)
            else:
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
        except OSError:
            pass
        return row

    def rate(self, now: Optional[float] = None) -> Optional[float]:
        """Bytes a day the disk fills, measured from the oldest sample of the last ``RATE_DAYS``
        to the newest (at least ``RATE_MIN_DAYS`` apart); None until there are such samples."""
        rows = self.read()
        if len(rows) < 2:
            return None
        now = float(rows[-1]["t"]) if now is None else float(now)
        recent = [r for r in rows if now - float(r["t"]) <= RATE_DAYS * 86400.0]
        if len(recent) < 2:
            return None
        first, last = recent[0], recent[-1]
        days = (float(last["t"]) - float(first["t"])) / 86400.0
        if days < RATE_MIN_DAYS:
            return None
        return (float(last["used"]) - float(first["used"])) / days


def days_left(free: float, rate: Optional[float]) -> Optional[float]:
    """Days until ``free`` bytes are gone at ``rate`` bytes a day (None: not measured, or not
    filling)."""
    if rate is None or rate <= 0:
        return None
    return free / rate


def describe(total: int, used: int, free: int, rate: Optional[float], warn_days: float = WARN_DAYS
             ) -> Tuple[str, bool]:
    """One line for ``./hbp status``: free space, the rate it fills, and the days left; and whether
    it warns (under ``warn_days`` left, or under the life's floor already)."""
    left = days_left(free, rate)
    line = f"{free / GB:,.0f} GB free of {total / GB:,.0f} GB"
    if rate is None:
        line += " (how fast it fills: not measured yet, it needs half a day of samples)"
    elif rate <= 0:
        line += f" (not filling: {rate / GB:+.1f} GB a day over the last days measured)"
    else:
        line += f", filling {rate / GB:.1f} GB a day: ~{left:,.0f} days left"
    warn = free < floor_gb() * GB or (left is not None and left < warn_days)
    if warn:
        line += (f". WARNING: under {warn_days:.0f} days left" if free >= floor_gb() * GB else
                 f". WARNING: under {floor_gb():.0f} GB free: the life has paused")
        line += (": add disk, or move what is old off it (docs/data.md, \"When the disk fills\"); nothing "
                 "is deleted to make room")
    return line, warn


class Guard:
    """The life's watch on its disk (``Living.run``): ``paused()`` says whether it must stop
    living now, looking at the disk at most every ``LOOK_EVERY`` seconds (every call while
    paused). ``failed(error)`` takes a write that failed for want of space and pauses."""

    def __init__(self, paths: Sequence[PathLike], floor: Optional[float] = None,
                 log: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic):
        self.paths = [Path(p) for p in paths]
        self.floor = floor_gb() * GB if floor is None else float(floor)
        self.log, self.clock = log, clock
        self.why = ""
        self._looked, self._said = -1e18, -1e18

    def lowest(self) -> Tuple[Path, int]:
        """The path among ``paths`` whose disk has the least free space, and that space."""
        found = [(p, usage(p)[2]) for p in self.paths]
        return min(found, key=lambda pair: pair[1]) if found else (Path("."), 1 << 62)

    def failed(self, error: BaseException) -> bool:
        """A write failed: when for want of space, the life is paused (True); else False."""
        if not full(error):
            return False
        self.why = f"a write failed: {error}"
        self._said = -1e18
        self._looked = self.clock()                 # looked again only after LOOK_EVERY
        self._say()
        return True

    def _say(self) -> None:
        now = self.clock()
        if now - self._said >= SAY_EVERY:
            self._said = now
            self.log(f"!! [disk] THE LIFE IS PAUSED: {self.why}. Nothing it holds is dropped; it lives on "
                     f"once {self.floor / GB:.0f} GB are free (docs/data.md, \"When the disk fills\").")

    def paused(self) -> bool:
        """Whether the life must not live a tick now (and says so while it must not)."""
        now = self.clock()
        if now - self._looked < LOOK_EVERY:
            if self.why:
                self._say()
            return bool(self.why)
        self._looked = now
        path, free = self.lowest()
        if free < self.floor:
            self.why = f"{free / GB:.1f} GB free on the disk of {path}, under {self.floor / GB:.0f} GB"
            self._say()
            return True
        if self.why:
            self.log(f"[disk] space is back ({free / GB:.0f} GB free): the life lives on")
            self.why = ""
        return False
