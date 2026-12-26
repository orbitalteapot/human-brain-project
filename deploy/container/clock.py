"""Schedules for the containers, by the house's clock (world/locale.json: Oslo), not the
machine's: what the systemd timers were (hbp-battery.timer, hbp-anchor.timer,
hbp-verify.timer, hbp-web-names.path).

    clock.py --at 05:30 [--spread SECONDS] [--nice N] [--idle-io] [--name NAME] -- COMMAND...
    clock.py --at "sun 07:20" ... -- COMMAND ... ";;" --at 06:10 ... -- COMMAND ...
    clock.py --watch FILE [--watch FILE ...] [--every SECONDS] -- COMMAND...

``--at HH:MM`` runs COMMAND each day at that time of the house's clock (``sun HH:MM``, or
any weekday's first three letters: once a week), ``--spread`` seconds later at most (a
random delay, as RandomizedDelaySec). Several jobs are separated by ``;;``; each keeps its
own time, and one job runs at a time. ``--watch`` runs COMMAND once at start and again
whenever a watched file changes (checked every ``--every`` seconds), as a ``.path`` unit.

Every run is said in the log with its exit code. A run that has not ended when the next
is due is not started twice. Times are taken from the zone database where there is one
(summer time included): 05:30 is 05:30 in Oslo the night the clocks change, too. Only the
standard library and this image's world/locale.py (read from the image's code, never the
life's clone).
"""

from __future__ import annotations

import datetime as dt
import os
import random
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

CODE = Path(os.environ.get("HBP_CODE", "/opt/hbp/code"))
DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def house_now() -> dt.datetime:
    """The house's time now (aware), from the image's code."""
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    from world.locale import load_locale

    return load_locale(CODE / "world" / "locale.json").now()


@dataclass
class Job:
    """One schedule: its command; a time of the house's day (with ``weekday``, once a week) or the
    files it watches and how often it looks (``every``); how it runs (up to ``spread`` seconds late at
    random, at ``nice``, with ``idle_io`` in ionice's idle class); and its ``name`` in the log."""
    command: List[str]
    hour: int = 0
    minute: int = 0
    weekday: Optional[int] = None          # 0 Monday ... 6 Sunday; None: every day
    spread: float = 0.0
    nice: int = 0
    idle_io: bool = False
    name: str = ""
    watch: List[str] = field(default_factory=list)
    every: float = 10.0

    def label(self) -> str:
        """Its name in the log: ``name``, else its command's last word, cut to 60 characters."""
        return self.name or (self.command[-1] if self.command else "?")[:60]


def parse_at(text: str) -> Tuple[Optional[int], int, int]:
    """``HH:MM``, or ``DAY HH:MM`` (a weekday's first three letters, or more), as (weekday or None,
    hour, minute); ValueError for anything else."""
    parts = text.strip().lower().split()
    weekday = None
    if len(parts) == 2:
        if parts[0][:3] not in DAYS:
            raise ValueError(f"{text!r}: a weekday is one of {', '.join(DAYS)}")
        weekday = DAYS.index(parts[0][:3])
        parts = parts[1:]
    if len(parts) != 1 or ":" not in parts[0]:
        raise ValueError(f"{text!r} is not HH:MM (or 'sun HH:MM')")
    hour, minute = (int(x) for x in parts[0].split(":", 1))
    if not (0 <= hour < 24 and 0 <= minute < 60):
        raise ValueError(f"{text!r} is not a time of day")
    return weekday, hour, minute


def parse(argv: Sequence[str]) -> List[Job]:
    """The jobs on a command line: each ``OPTIONS -- COMMAND``, separated by ``;;``. ValueError says
    what is wrong (an unknown option, a job without a command, or with neither --at nor --watch)."""
    jobs: List[Job] = []
    groups: List[List[str]] = [[]]
    for word in argv:
        if word == ";;":
            groups.append([])
        else:
            groups[-1].append(word)
    for words in groups:
        if not words:
            continue
        if "--" not in words:
            raise ValueError("each job needs -- COMMAND")
        split = words.index("--")
        options, command = words[:split], words[split + 1:]
        if not command:
            raise ValueError("each job needs a command after --")
        job = Job(command=list(command))
        at = None
        i = 0
        while i < len(options):
            option = options[i]
            value = options[i + 1] if i + 1 < len(options) else None
            if option in ("--idle-io",):
                job.idle_io = True
                i += 1
                continue
            if value is None:
                raise ValueError(f"{option} needs a value")
            if option == "--at":
                at = value
            elif option == "--spread":
                job.spread = float(value)
            elif option == "--nice":
                job.nice = int(value)
            elif option == "--name":
                job.name = value
            elif option == "--watch":
                job.watch.append(value)
            elif option == "--every":
                job.every = float(value)
            else:
                raise ValueError(f"unknown option {option}")
            i += 2
        if at is None and not job.watch:
            raise ValueError("a job needs --at or --watch")
        if at is not None:
            job.weekday, job.hour, job.minute = parse_at(at)
        jobs.append(job)
    if not jobs:
        raise ValueError("no job given")
    return jobs


def next_time(job: Job, now: dt.datetime) -> dt.datetime:
    """The next time the job is due after ``now`` (aware, the house's zone)."""
    zone = now.tzinfo
    day = now.date()
    for offset in range(0, 8):
        date = day + dt.timedelta(days=offset)
        if job.weekday is not None and date.weekday() != job.weekday:
            continue
        # A wall-clock time in the house's zone (the zone database decides the offset that
        # day: summer time or not).
        candidate = dt.datetime(date.year, date.month, date.day, job.hour, job.minute, tzinfo=zone)
        if candidate > now:
            return candidate
    raise RuntimeError("no next time within a week")          # cannot happen


def run(job: Job, log: Callable[[str], None] = print) -> int:
    """Runs one job's command to its end (under ionice's idle class with ``idle_io``, lowered by
    ``nice``), saying in the log when it starts and how it ended. Returns its exit code; 127 when it
    could not start."""
    command = list(job.command)
    if job.idle_io:
        command = ["ionice", "-c", "3", *command]

    def lower() -> None:
        if job.nice:
            os.nice(job.nice)

    started = time.monotonic()
    log(f"[clock] {job.label()}: starting ({' '.join(job.command)[:160]})")
    try:
        code = subprocess.call(command, preexec_fn=lower)
    except OSError as error:
        log(f"[clock] {job.label()}: could not start: {error}")
        return 127
    log(f"[clock] {job.label()}: ended with {code} after {time.monotonic() - started:.0f} s")
    return code


def stamp(paths: Sequence[str]) -> Tuple:
    """The watched files as they are now (each one's inode, modification time and size; a missing
    file is a state too): when this changes, the files did."""
    out = []
    for path in paths:
        try:
            info = os.stat(path)
            out.append((path, info.st_ino, info.st_mtime_ns, info.st_size))
        except OSError:
            out.append((path, None))
    return tuple(out)


def serve(jobs: List[Job], now: Callable[[], dt.datetime] = house_now, sleep: Callable[[float], None] = time.sleep,
          log: Callable[[str], None] = print, rounds: Optional[int] = None) -> None:
    """Runs ``jobs`` until SIGTERM (or ``rounds`` turns, in tests): a watching job once at the start
    and again whenever its files change; a timed job when it is due by the house's clock, then at its
    next time plus its random spread. Jobs run one at a time, in this loop, so a run that has not
    ended when the next is due is never started twice. Between looks it sleeps until the next is due
    (a second at least, a minute at most) or a watcher's ``every``, whichever is sooner."""
    stop: List[int] = []
    try:
        signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    except ValueError:
        pass                                       # not the main thread (tests)
    watchers = [j for j in jobs if j.watch]
    timed = [j for j in jobs if not j.watch]
    seen = {id(j): None for j in watchers}
    due = {}
    current = now()
    for job in timed:
        due[id(job)] = next_time(job, current) + dt.timedelta(seconds=random.uniform(0, job.spread))
        log(f"[clock] {job.label()}: next at {due[id(job)].strftime('%Y-%m-%d %H:%M %Z')} (the house's clock)")
    for job in watchers:
        log(f"[clock] {job.label()}: whenever {', '.join(job.watch)} change(s)")
    turns = 0
    while not stop and (rounds is None or turns < rounds):
        turns += 1
        for job in watchers:
            state = stamp(job.watch)
            if state != seen[id(job)]:
                seen[id(job)] = state
                run(job, log)
        current = now()
        for job in timed:
            if current >= due[id(job)]:
                run(job, log)
                current = now()
                due[id(job)] = next_time(job, current) + dt.timedelta(seconds=random.uniform(0, job.spread))
                log(f"[clock] {job.label()}: next at {due[id(job)].strftime('%Y-%m-%d %H:%M %Z')}")
        waits = [min(watcher.every for watcher in watchers)] if watchers else []
        waits += [max(1.0, min(60.0, (due[id(j)] - now()).total_seconds())) for j in timed]
        sleep(min(waits) if waits else 60.0)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The jobs on ``argv`` (default: the command line), served until stopped; the usage without
    any, and 2 for a command line it cannot read."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    try:
        jobs = parse(argv)
    except ValueError as error:
        print(f"clock.py: {error}", file=sys.stderr)
        return 2
    serve(jobs, log=lambda line: print(line, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
