"""What a worker's owner allows it to do. The worker enforces these itself.

The coordinator sees a worker's limits (they are in its ``hello``) and schedules around
them, but it is not trusted to: the worker checks every task against its own limits
before running it and declines, with the reason, anything outside them. Between tasks it
keeps checking, so a phone that is unplugged, or a PC whose active hours end, stops
taking work and says why in its heartbeat. A task already running is finished.

``max_cpu``     fraction of the cores a task may use (sets ffmpeg's ``-threads`` and the
                tokenizer's thread pool), and below 1.0 the work runs at a lower
                priority (``nice``) so the device's owner does not feel it.
``gpu``         whether tasks may use the GPU at all.
``hours``       when work is allowed, local time: ``"22:00-07:00"``, or several windows
                ``"09:00-12:00,13:00-17:00"``. A window may wrap past midnight.
``charging_only`` take work only while plugged in; an unknown charging state counts
                as not charging. A machine with no battery is always plugged in.
``max_disk``    bytes a single task may use in its work folder (input + output).
``shared_folder`` the one folder tasks may read by path. Nothing outside it, ever.
``models``      names of models this worker's owner allows it to host (none by default).
                Nothing is hosted unless named here, exactly as the task names it;
                a model may use the GPU only if ``gpu`` is also allowed.
``aux``         names of the aux brains this worker's owner declared (``--aux
                NAME=...``: a small model served on the device by llama.cpp or Ollama,
                ``auxbrain.py``). A ``complete`` task runs only for a name listed here; the
                worker fills this in from the aux brains it was started with.
``max_tasks``   tasks run at once.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

_CLOCK = re.compile(r"^(\d{1,2}):(\d{2})$")
_SIZE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]?)i?b?\s*$", re.IGNORECASE)


def parse_hours(text: Optional[str]) -> List[Tuple[int, int]]:
    """``"22:00-07:00,12:00-13:00"`` to minute-of-day windows ``[(1320, 420), ...]``."""
    if not text:
        return []
    windows = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        start, sep, end = part.partition("-")
        if not sep:
            raise ValueError(f"hours {part!r}: expected HH:MM-HH:MM")
        minutes = []
        for clock in (start.strip(), end.strip()):
            match = _CLOCK.match(clock)
            if not match:
                raise ValueError(f"hours {part!r}: {clock!r} is not HH:MM")
            hour, minute = int(match.group(1)), int(match.group(2))
            if hour > 24 or minute > 59 or (hour == 24 and minute):
                raise ValueError(f"hours {part!r}: {clock!r} is not a time of day")
            minutes.append(hour * 60 + minute)
        if minutes[0] == minutes[1]:
            raise ValueError(f"hours {part!r}: an empty window")
        windows.append((minutes[0], minutes[1]))
    return windows


def within(windows: Sequence[Tuple[int, int]], minute: int) -> bool:
    """Whether ``minute`` (minutes since midnight) falls in one of ``windows``; a window
    whose start is after its end wraps past midnight. No windows means always."""
    if not windows:
        return True
    for start, end in windows:
        if start < end and start <= minute < end:
            return True
        if start > end and (minute >= start or minute < end):   # wraps midnight
            return True
    return False


def parse_size(text) -> Optional[int]:
    """``"10G"``, ``"512M"``, ``"1.5GB"``, or a number of bytes."""
    if text is None or text == "":
        return None
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return int(text)
    match = _SIZE.match(str(text))
    if not match:
        raise ValueError(f"size {text!r}: expected e.g. 512M or 10G")
    scale = {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}
    return int(float(match.group(1)) * scale[match.group(2).lower()])


@dataclass
class Limits:
    """What a worker's owner allows it, field by field as the module docstring
    describes. Built from the command line (``cli.py``) and sent in the worker's
    ``hello``; out-of-range values raise ``ValueError`` here."""

    max_cpu: float = 0.5
    gpu: bool = False
    hours: Optional[str] = None
    charging_only: bool = False
    max_disk: Optional[int] = None
    shared_folder: Optional[str] = None
    models: List[str] = field(default_factory=list)
    max_tasks: int = 1
    aux: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not (isinstance(self.max_cpu, (int, float)) and 0 < self.max_cpu <= 1):
            raise ValueError(f"max_cpu must be in (0, 1], not {self.max_cpu!r}")
        parse_hours(self.hours)
        if self.max_disk is not None and int(self.max_disk) <= 0:
            raise ValueError("max_disk must be positive")
        if not isinstance(self.max_tasks, int) or not 1 <= self.max_tasks <= 64:
            raise ValueError("max_tasks must be between 1 and 64")
        if self.shared_folder is not None and not isinstance(self.shared_folder, str):
            self.shared_folder = str(self.shared_folder)
        self.aux = [str(name) for name in (self.aux or [])]

    def resolved(self) -> "Limits":
        """These limits with the shared folder made absolute, on the worker's own
        filesystem (the coordinator only reads limits; it never resolves them)."""
        if self.shared_folder is None:
            return self
        folder = Path(self.shared_folder).expanduser().resolve()
        if not folder.is_dir():
            raise ValueError(f"shared folder {folder} is not a folder")
        data = self.to_json()
        data["shared_folder"] = str(folder)
        return Limits(**data)

    def to_json(self) -> dict:
        """These limits as a JSON-ready dict."""
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "Limits":
        """Limits from a ``hello``'s JSON, ignoring fields this version does not know (a
        newer worker may send more)."""
        known = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def threads(self, cores: int) -> int:
        """Threads a task may use on a device with ``cores`` cores: ``max_cpu`` of them,
        at least 1."""
        return max(1, int(math.floor(max(1, cores) * self.max_cpu)))

    @property
    def niceness(self) -> int:
        """The ``nice`` increment for task processes: 10 when the owner allows less than
        the whole CPU, so the device's own use comes first, else 0."""
        return 0 if self.max_cpu >= 1 else 10

    def available(self, power: Optional[dict], *, now: Optional[float] = None
                  ) -> Optional[str]:
        """None if work is allowed right now, else the reason it is not."""
        moment = time.localtime(time.time() if now is None else now)
        if not within(parse_hours(self.hours), moment.tm_hour * 60 + moment.tm_min):
            return f"outside active hours {self.hours}"
        if self.charging_only:
            power = power or {}
            if power.get("present") is False:
                return None                       # no battery: always on mains
            charging = power.get("charging")
            if charging is None:
                return "charging-only, and the charging state is unknown"
            if not charging:
                return "charging-only, and the device is not charging"
        return None

    def admits(self, needs: Optional[dict], capabilities: dict) -> Optional[str]:
        """None if a task with these ``needs`` fits these limits, else why not."""
        needs = needs or {}
        if needs.get("gpu"):
            if not self.gpu:
                return "the owner has not allowed GPU work"
            if not capabilities.get("gpus"):
                return "no GPU"
        if needs.get("hosting"):
            if not self.models:
                return "the owner has not allowed hosting any model"
            if not capabilities.get("hosting"):
                return "cannot host models here (needs torch and the brain package)"
        model = needs.get("model")
        if model and model not in self.models:
            return f"the owner has not allowed hosting {model!r}"
        aux = needs.get("aux")
        if aux:
            if not self.aux:
                return "the owner has not declared any aux brain"
            if isinstance(aux, str) and aux not in self.aux:
                return f"no aux brain named {aux!r} here"
        disk = needs.get("disk")
        if disk:
            if self.max_disk is not None and int(disk) > self.max_disk:
                return f"needs {int(disk):,} bytes of disk; the limit is {self.max_disk:,}"
            free = capabilities.get("disk_free")
            if free is not None and int(disk) > free:
                return f"needs {int(disk):,} bytes of disk; {free:,} free"
        if needs.get("shared_folder") and not self.shared_folder:
            return "no shared folder"
        for tool in ("ffmpeg", "tokenizers"):
            if needs.get(tool) and not capabilities.get(tool):
                return f"{tool} is not available"
        return None
