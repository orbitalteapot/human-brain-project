"""Which GPU is training, and which one is free.

A brain training with truncated BPTT uses most of the card it is on. A second process
loading the same model for inference wants several gigabytes more, and on one card that
is how both processes die. So a trainer records what it holds, and the conversational
entry points look for that record before choosing where to run.

The record is **per device**, which matters as soon as there is more than one card.
A single global lock could only answer "is training happening", and the honest response
to that on a two-GPU machine was to fall back to the CPU while a perfectly idle second
card sat there. Keyed by device, the same file answers the useful question — *which*
cards are busy — so a conversation moves to the free one and only reaches the CPU when
every GPU is genuinely taken.

It also lets two trainers coexist. Growing the reading and the vision cortices at once
was previously impossible on one card, and with a lock that could not tell them apart
the second would silently overwrite the first's record and the first's release would
then be a no-op. One file per device, and both are tracked correctly.

A lock naming a dead process is stale and is deleted rather than obeyed: a crashed
trainer must not push every future conversation onto the CPU forever.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

# The old single-file name. Still read, so a lock written by a previous version is
# understood rather than ignored while its process is genuinely still training.
LEGACY_LOCK = ".training.lock"
LOCK_PREFIX = ".training."
LOCK_SUFFIX = ".lock"


def normalize(device: str) -> str:
    """``cuda`` and ``cuda:0`` name the same card and must share a lock."""
    device = str(device).strip().lower()
    if device == "cuda":
        return "cuda:0"
    return device


def _slug(device: str) -> str:
    return normalize(device).replace(":", "")


@dataclass
class RunLock:
    """One device's training record: the trainer's process id, when it started, its stage, its
    dashboard port, its checkpoint and the device it holds."""

    pid: int
    started: float
    stage: str = ""
    port: int = 0
    checkpoint: str = ""
    device: str = ""

    @property
    def alive(self) -> bool:
        """Whether the recorded process still exists.

        A crashed trainer leaves its file behind; treating a stale lock as live would
        strand every later conversation on the CPU.
        """
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True          # exists, owned by someone else
        except OSError:
            return False
        return True

    @property
    def hours(self) -> float:
        """How long the trainer has been running, in hours."""
        return max(time.time() - self.started, 0.0) / 3600.0


def lock_path(checkpoints: Path, device: str = "") -> Path:
    """Where the record for one device lives."""
    if not device:
        return Path(checkpoints) / LEGACY_LOCK
    return Path(checkpoints) / f"{LOCK_PREFIX}{_slug(device)}{LOCK_SUFFIX}"


def acquire(
    checkpoints: Path, stage: str = "", port: int = 0, checkpoint: str = "",
    device: str = "",
) -> Path:
    """Record that this process is training on ``device``. Overwrites a stale lock."""
    device = normalize(device) if device else ""
    path = lock_path(checkpoints, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "started": time.time(),
                "stage": stage,
                "port": port,
                "checkpoint": str(checkpoint),
                "device": device,
            }
        )
    )
    return path


def release(checkpoints: Path, device: str = "") -> None:
    """Drop this process's record. Other processes' locks are left alone."""
    for path in _lock_files(Path(checkpoints)) if not device else [lock_path(checkpoints, device)]:
        try:
            if path.exists() and json.loads(path.read_text()).get("pid") == os.getpid():
                path.unlink()
        except (ValueError, OSError):
            continue


def _lock_files(checkpoints: Path) -> List[Path]:
    directory = Path(checkpoints)
    if not directory.is_dir():
        return []
    found = sorted(directory.glob(f"{LOCK_PREFIX}*{LOCK_SUFFIX}"))
    legacy = directory / LEGACY_LOCK
    if legacy.exists() and legacy not in found:
        found.append(legacy)
    return found


def _read(path: Path) -> Optional[RunLock]:
    if not path.exists():
        return None
    try:
        fields = json.loads(path.read_text())
        lock = RunLock(**{k: v for k, v in fields.items() if k in RunLock.__annotations__})
    except (ValueError, TypeError, OSError):
        return None
    if not lock.alive:
        path.unlink(missing_ok=True)      # stale; clean it up rather than misreport
        return None
    return lock


def active(checkpoints: Path, device: str = "") -> Optional[RunLock]:
    """A live training run — on ``device`` if named, otherwise any of them."""
    if device:
        return _read(lock_path(checkpoints, normalize(device)))
    for path in _lock_files(Path(checkpoints)):
        lock = _read(path)
        if lock is not None:
            return lock
    return None


def held_devices(checkpoints: Path) -> Dict[str, RunLock]:
    """Every device currently being trained on, keyed by normalized device string.

    A lock written without a device — by an older version — is counted against
    ``cuda:0``, which is what it would have meant.
    """
    holders: Dict[str, RunLock] = {}
    for path in _lock_files(Path(checkpoints)):
        lock = _read(path)
        if lock is not None:
            holders[normalize(lock.device) if lock.device else "cuda:0"] = lock
    return holders


def free_device(checkpoints: Path) -> Optional[str]:
    """The first CUDA device nobody is training on, or None if they are all taken."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    busy = held_devices(checkpoints)
    for index in range(torch.cuda.device_count()):
        candidate = f"cuda:{index}"
        if candidate not in busy:
            return candidate
    return None


def choose_device(requested: str, checkpoints: Path) -> tuple[str, Optional[RunLock]]:
    """Resolve ``--device auto`` against what training currently holds.

    Returns the device to use and the lock that constrained the choice, if any. With a
    second card free this now hands back that card rather than the CPU — the difference
    between a reply in milliseconds and one in seconds, on hardware that was idle.
    """
    checkpoints = Path(checkpoints)
    lock = active(checkpoints)
    if requested != "auto":
        return requested, lock
    if lock is None:
        import torch

        return ("cuda" if torch.cuda.is_available() else "cpu"), None

    spare = free_device(checkpoints)
    return (spare or "cpu"), lock


def explain(lock: RunLock, chosen: str = "cpu") -> str:
    """Why this conversation is running where it is."""
    where = lock.device or "the GPU"
    header = (
        f"Training is running (pid {lock.pid}"
        + (f", stage {lock.stage}" if lock.stage else "")
        + f", {lock.hours:.1f}h in) on {where}.\n"
    )
    if chosen.startswith("cuda"):
        return header + (
            f"Running this conversation on {chosen} instead — a free card, so replies\n"
            "are fast and the training run is not disturbed.\n"
        )
    return header + (
        "Every GPU is busy, so this conversation runs on the CPU — replies take a few\n"
        "seconds, and the training run is not disturbed.\n"
        "For a fast reply, pause training from the dashboard to free the card.\n"
    )
