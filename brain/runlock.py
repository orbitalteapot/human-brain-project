"""Knowing whether training currently owns the GPU.

A 1.5B brain training with truncated BPTT uses about 25 GB of a 32 GB card. A second
process loading the same model for inference wants roughly 5 GB more. That is 30 of 32
with no headroom for fragmentation, which in practice means one of the two dies.

So a trainer records that it is running, and the conversational entry points look for
that record. Finding it, they run on the CPU instead of failing halfway through loading
— a reply takes a few seconds rather than milliseconds, and the training run is not
disturbed at all.

The alternative, if you want a fast reply, is to pause training from the dashboard,
which frees the whole card.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

LOCK_NAME = ".training.lock"


@dataclass
class RunLock:
    pid: int
    started: float
    stage: str = ""
    port: int = 0
    checkpoint: str = ""

    @property
    def alive(self) -> bool:
        """Whether the recorded process still exists.

        A crashed trainer leaves its file behind; treating a stale lock as live would
        push every future conversation onto the CPU for no reason.
        """
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True  # exists, owned by someone else
        return True

    @property
    def hours(self) -> float:
        return (time.time() - self.started) / 3600


def lock_path(checkpoints: Path) -> Path:
    return Path(checkpoints) / LOCK_NAME


def acquire(checkpoints: Path, stage: str = "", port: int = 0, checkpoint: str = "") -> Path:
    """Record that this process is training. Overwrites a stale lock."""
    path = lock_path(checkpoints)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "started": time.time(),
                "stage": stage,
                "port": port,
                "checkpoint": str(checkpoint),
            }
        )
    )
    return path


def release(checkpoints: Path) -> None:
    lock = lock_path(checkpoints)
    try:
        if lock.exists() and json.loads(lock.read_text()).get("pid") == os.getpid():
            lock.unlink()
    except (ValueError, OSError):
        pass


def active(checkpoints: Path) -> Optional[RunLock]:
    """The live training run, if there is one."""
    path = lock_path(checkpoints)
    if not path.exists():
        return None
    try:
        lock = RunLock(**json.loads(path.read_text()))
    except (ValueError, TypeError, OSError):
        return None
    if not lock.alive:
        path.unlink(missing_ok=True)  # stale; clean it up rather than misreport
        return None
    return lock


def choose_device(requested: str, checkpoints: Path) -> tuple[str, Optional[RunLock]]:
    """Resolve ``--device auto`` against whether training currently holds the GPU."""
    lock = active(Path(checkpoints))
    if requested != "auto":
        return requested, lock
    if lock is not None:
        return "cpu", lock
    import torch

    return ("cuda" if torch.cuda.is_available() else "cpu"), None


def explain(lock: RunLock) -> str:
    return (
        f"Training is running (pid {lock.pid}"
        + (f", stage {lock.stage}" if lock.stage else "")
        + f", {lock.hours:.1f}h in) and needs most of the GPU.\n"
        "Running this conversation on the CPU instead — replies take a few seconds,\n"
        "and the training run is not disturbed.\n"
        + (f"Dashboard: http://127.0.0.1:{lock.port} — 'Pause' there frees the GPU.\n"
           if lock.port else "")
    )
