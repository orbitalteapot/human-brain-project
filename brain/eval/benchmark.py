"""Benchmark suite and regression alarm.

Run against held-out data after every consolidation cycle. Its job during autonomous
operation is not to report progress but to catch the opposite: continual learning on
live input erodes what was learned from the corpora, and the erosion is gradual enough
to miss by eye.

When a metric degrades past its tolerance the caller is told to roll back. That is what
makes leaving the being running overnight a reasonable thing to do rather than a
gamble on a checkpoint.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

# Direction each metric should move, and how far it may regress before rollback.
# Tolerances are relative; hearing and reading are the two that actually protect the
# capabilities most vulnerable to being overwritten.
GUARDED = {
    "wer": ("lower", 0.10),
    "bits_per_byte": ("lower", 0.05),
    "recall": ("higher", 0.15),
    "slot_usage_uniformity": ("higher", 0.20),
}


@dataclass
class Benchmark:
    """A named snapshot of held-out metrics."""

    step: int
    age_years: float
    metrics: Dict[str, float] = field(default_factory=dict)


class RegressionAlarm:
    """Compares each cycle against the best seen, and says when to roll back."""

    def __init__(self, guarded: Optional[Dict[str, tuple]] = None):
        self.guarded = dict(guarded or GUARDED)
        self.best: Dict[str, float] = {}
        self.history: List[Benchmark] = []

    def _improved(self, name: str, value: float) -> bool:
        direction, _ = self.guarded[name]
        current = self.best.get(name)
        if current is None:
            return True
        return value < current if direction == "lower" else value > current

    def check(self, benchmark: Benchmark) -> Dict[str, object]:
        """Record a benchmark and report any regressions worth acting on. A guarded metric
        that is not a finite number (a diverged model scores NaN) is never taken as a best,
        and is a regression whenever there is a best to fall from."""
        self.history.append(benchmark)
        regressions = []

        for name, value in benchmark.metrics.items():
            if name not in self.guarded:
                continue
            direction, tolerance = self.guarded[name]
            reference = self.best.get(name)

            if not math.isfinite(float(value)):
                if reference is not None:
                    regressions.append({"metric": name, "value": value, "best": reference,
                                        "drift": float("inf"), "tolerance": tolerance})
                continue
            if reference is None or self._improved(name, value):
                self.best[name] = value
                continue

            # Relative to the best ever seen, not to the previous cycle: slow drift
            # across many cycles is exactly the failure this exists to catch.
            if direction == "lower":
                drift = (value - reference) / max(abs(reference), 1e-8)
            else:
                drift = (reference - value) / max(abs(reference), 1e-8)

            if drift > tolerance:
                regressions.append(
                    {
                        "metric": name,
                        "value": value,
                        "best": reference,
                        "drift": drift,
                        "tolerance": tolerance,
                    }
                )

        return {
            "should_rollback": bool(regressions),
            "regressions": regressions,
            "best": dict(self.best),
        }

    def save(self, path: Union[str, Path]) -> None:
        """Write the best values and the history to ``path`` as JSON, through a temporary
        file so a crash mid-write leaves the old file whole."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "best": self.best,
            "history": [
                {"step": b.step, "age_years": b.age_years, "metrics": b.metrics}
                for b in self.history
            ],
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        if temporary.is_symlink() or temporary.exists():
            temporary.unlink()                    # a leftover, or a link planted there
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(json.dumps(payload, indent=2))
            out.flush()
            os.fsync(out.fileno())                # on disk before it replaces the old file
        temporary.replace(path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "RegressionAlarm":
        """The alarm saved at ``path``, or a fresh one when there is none yet."""
        alarm = cls()
        path = Path(path)
        if not path.exists():
            return alarm
        payload = json.loads(path.read_text())
        alarm.best = dict(payload.get("best", {}))
        alarm.history = [Benchmark(**record) for record in payload.get("history", [])]
        return alarm
