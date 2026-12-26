"""Health checks for deploy/compose.yaml (standard library only).

    health.py life               the life: its page answers, or it is still growing up
    health.py socket PATH        a Unix socket accepts a connection (the writer, the gateway)
    health.py tcp HOST:PORT      a TCP port accepts a connection
    health.py listening PORT     something listens on that TCP port here (read from /proc/net/tcp*,
                                 not by connecting: the gateway PC's listener would refuse and log it)

Exit 0 healthy, 1 not.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import urllib.request
from pathlib import Path


def tcp(where: str) -> bool:
    """Whether ``HOST:PORT`` accepts a TCP connection within 5 seconds."""
    host, _, port = where.rpartition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=5):
            return True
    except OSError:
        return False


def unix(path: str) -> bool:
    """A server listens on the Unix socket at ``path``: read from /proc/net/unix (a listening
    socket's flags carry __SO_ACCEPTCON), not by connecting, which the writer and the
    gateway would refuse, and log, as an account that may not ask."""
    try:
        lines = Path("/proc/net/unix").read_text().splitlines()[1:]
    except OSError:
        return False
    for line in lines:
        fields = line.split()
        if len(fields) >= 8 and fields[7] == path and int(fields[3], 16) & 0x10000:
            return True
    return False


def listening(port: str) -> bool:
    """A TCP socket in this network namespace listens on ``port`` (state 0A in /proc/net/tcp)."""
    want = f"{int(port):04X}"
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) > 3 and fields[1].rsplit(":", 1)[-1] == want and fields[3] == "0A":
                return True
    return False


def life() -> bool:
    """Healthy when its page answers (real time), or while it grows up (its infancy runs
    before the page starts: ``<checkpoint>.life.json`` says so)."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:8080/", timeout=10) as answer:
            return answer.status == 200
    except OSError:
        pass
    repo = Path("/srv/hbp/life/human-brain-project")
    checkpoint = os.environ.get("CHECKPOINT", "checkpoints/life.pt")
    schedule = repo / (checkpoint + ".life.json")
    try:
        state = json.loads(schedule.read_text())
    except (OSError, ValueError):
        # Not started its schedule yet: not healthy, so Docker says "starting" through the
        # start period and "unhealthy" after, never "healthy" for a life that stops at its start.
        return False
    days, done = state.get("accelerated_days"), state.get("days_done")
    growing = state.get("stage") == "accelerated" and isinstance(days, int) and isinstance(done, int) \
        and done < days
    return growing


def main(argv) -> int:
    """``health.py CHECK [ARG]``: 0 healthy, 1 not; the usage and 2 for a check it does not know."""
    if argv[:1] == ["life"]:
        return 0 if life() else 1
    if argv[:1] == ["socket"] and len(argv) == 2:
        return 0 if unix(argv[1]) else 1
    if argv[:1] == ["tcp"] and len(argv) == 2:
        return 0 if tcp(argv[1]) else 1
    if argv[:1] == ["listening"] and len(argv) == 2:
        return 0 if listening(argv[1]) else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
