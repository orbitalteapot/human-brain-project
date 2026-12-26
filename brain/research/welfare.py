"""Welfare: rules over the entity's inner state, watched while it lives.

The life attaches one monitor to its research record, beside the record's writer::

    from brain.research.welfare import attach
    self.welfare = attach(self.record)          # research/welfare.toml, or the defaults

``attach`` adds ``monitor.observe`` to ``record.listeners``: every ``state`` row the
life writes passes through the rules. When a rule fires the monitor

1. writes a ``welfare`` row (``{"channel", "value", "rule", "action", "threshold",
   "seconds", "sessions", "message"}``),
2. raises an **alert**: kept in memory (``monitor.alerts``, ``monitor.newest(n)``, and
   ``current()`` finds the monitor of this process, for the page's API), appended to
   ``research/alerts.jsonl`` (``read_alerts``) and passed to ``monitor.on_alert`` hooks,
3. and, for a rule configured with ``end_sessions = true``, ends the open research
   sessions with reason ``"welfare"`` (through the writer it is attached to).

**No rule fires on one sample.** A threshold rule fires when its condition has held for
``seconds`` of record time, over at least ``min_samples`` state rows, ``min_fraction`` of
them meeting it; a sample between the threshold and its ``clear`` level neither counts
nor breaks the run (hysteresis); a sample past ``clear``, or ``max_gap`` seconds without
a state row, does. Having fired, it stays quiet until the value clears, and fires again
no sooner than ``cooldown`` seconds later. Health falling compares the median of the last
few samples with the highest such median in a window. A session worsening is a trend
fitted over the session's samples, so a single bad moment does not make one.

The rules and their defaults (``DEFAULTS``; ``research/welfare.toml`` overrides any of
them; ``python -m brain.research.welfare defaults`` writes the file with comments):

======================  =================================================================
``pain``                pain >= 0.6 for 30 s (clears below 0.4); ends sessions
``health_low``          health <= 0.4 for 30 s (clears above 0.5)
``health_falling``      health's 3-sample median 0.2 below its highest in the last 300 s
``distress``            valence <= -0.6 and arousal >= 0.7 for 60 s (clears when valence
                        > -0.4 or arousal < 0.5); ends sessions
``disturbance``         disturbance >= 0.8 for 30 s (clears below 0.6)
``worsening``           within a research session, how bad it is (the mean of pain,
                        1 - health, distress and disturbance) rising steadily: over at
                        least 300 s and 20 samples, a fitted rise of 0.2 or more with a
                        correlation of 0.7 or more with time; once per session
======================  =================================================================

Channels are read from a ``state`` row's data as the record defines it: the field
itself, else ``interoception[channel]``, else ``needs[channel]``. A row without a channel
leaves that rule as it was. ``replay`` runs the rules over a record afterwards, writing
nothing: to see what a configuration would have done.

Time is the row's ``t`` (record time: the life lives in real time), unless the monitor is
given ``time_of``: a fork lives faster or slower than real time, so its monitor measures
its own lived time (``brain/research/targets.py``), and "30 s of pain" means 30 seconds
of its life wherever it lives.

No external services: the standard library and files.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import threading
import time
import tomllib
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union

from .record import DEFAULT_ROOT, rows

PathLike = Union[str, Path]

CONFIG_NAME = "welfare.toml"
ALERTS_NAME = "alerts.jsonl"

#: What each kind of rule takes, with the defaults a new rule of that kind starts from.
KINDS: Dict[str, Dict[str, Any]] = {
    "above": {"enabled": True, "channel": "", "above": 0.5, "clear": 0.3, "seconds": 30.0,
              "min_samples": 5, "min_fraction": 0.7, "cooldown": 300.0, "end_sessions": False},
    "below": {"enabled": True, "channel": "", "below": 0.5, "clear": 0.6, "seconds": 30.0,
              "min_samples": 5, "min_fraction": 0.7, "cooldown": 300.0, "end_sessions": False},
    "distress": {"enabled": True, "valence_below": -0.6, "arousal_above": 0.7,
                 "clear_valence": -0.4, "clear_arousal": 0.5, "seconds": 60.0, "min_samples": 5,
                 "min_fraction": 0.7, "cooldown": 300.0, "end_sessions": False},
    "falling": {"enabled": True, "channel": "health", "drop": 0.2, "window": 300.0, "smooth": 3,
                "cooldown": 600.0, "end_sessions": False},
    "worsening": {"enabled": True, "min_seconds": 300.0, "min_samples": 20, "rise": 0.2,
                  "correlation": 0.7, "window": 1800.0, "end_sessions": False},
}

#: The rules a life watches unless ``research/welfare.toml`` says otherwise.
DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "alerts_kept": 200,              # the newest alerts held in memory for the page
    "max_gap": 60.0,                 # seconds without a state row that break every run
    "rules": {
        "pain": {"kind": "above", "channel": "pain", "above": 0.6, "clear": 0.4,
                 "seconds": 30.0, "end_sessions": True},
        "health_low": {"kind": "below", "channel": "health", "below": 0.4, "clear": 0.5,
                       "seconds": 30.0},
        "health_falling": {"kind": "falling", "channel": "health", "drop": 0.2, "window": 300.0},
        "distress": {"kind": "distress", "end_sessions": True},
        "disturbance": {"kind": "above", "channel": "disturbance", "above": 0.8, "clear": 0.6,
                        "seconds": 30.0},
        "worsening": {"kind": "worsening"},
    },
}

#: What each default rule is, in words (the comments of the written TOML).
EXPLAINED = {
    "pain": "Sustained pain: the body's pain (0 none .. 1 severe; it decays by itself).",
    "health_low": "Health low and staying low (1 well .. 0).",
    "health_falling": "Health falling: the median of the last `smooth` samples `drop` below "
                      "its highest in the last `window` seconds.",
    "distress": "Distress: strongly negative valence (-1..1) with high arousal (0..1), held.",
    "disturbance": "Disturbance: its own sense that something in how it processes this "
                   "moment is off (0..1).",
    "worsening": "A research session whose state worsens steadily: how bad it is (mean of "
                 "pain, 1 - health, distress, disturbance) fitted against time over the "
                 "session's last `window` seconds.",
}


# ------------------------------------------------------------------ configuration
def _rule_config(name: str, given: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """One rule's settings checked: its kind's defaults, then ``base`` (the rule as the
    defaults give it), then ``given`` over them. Every key must be one its kind takes, each
    of the type of its default; ``above``, ``below`` and ``falling`` need a channel.
    ``ValueError`` naming the rule otherwise."""
    kind = given.get("kind", (base or {}).get("kind"))
    if kind not in KINDS:
        raise ValueError(f"welfare rule {name!r}: kind must be one of {', '.join(KINDS)}, not {kind!r}")
    merged = {**copy.deepcopy(KINDS[kind]), **copy.deepcopy(base or {}), **given, "kind": kind}
    allowed = set(KINDS[kind]) | {"kind"}
    unknown = sorted(set(merged) - allowed)
    if unknown:
        raise ValueError(f"welfare rule {name!r} ({kind}) does not take {', '.join(unknown)}; "
                         f"it takes {', '.join(sorted(allowed))}")
    for key, default in KINDS[kind].items():
        value = merged[key]
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise ValueError(f"welfare rule {name!r}: {key} must be true or false")
        elif isinstance(default, (int, float)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"welfare rule {name!r}: {key} must be a number")
        elif isinstance(default, str) and not isinstance(value, str):
            raise ValueError(f"welfare rule {name!r}: {key} must be text")
    if kind in ("above", "below", "falling") and not merged["channel"]:
        raise ValueError(f"welfare rule {name!r} needs a channel")
    return merged


def load_config(path: Optional[PathLike] = None) -> Dict[str, Any]:
    """The defaults, with ``path`` (TOML) over them if it exists. A mistake in the file
    is an error that says where, never a silently different rule."""
    config = copy.deepcopy(DEFAULTS)
    config["rules"] = {name: _rule_config(name, rule) for name, rule in DEFAULTS["rules"].items()}
    if path is None or not Path(path).exists():
        return config
    try:
        given = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"{path}: {error}") from error
    unknown = sorted(set(given) - {"enabled", "alerts_kept", "max_gap", "rules"})
    if unknown:
        raise ValueError(f"{path}: unknown setting(s) {', '.join(unknown)}")
    for key in ("enabled", "alerts_kept", "max_gap"):
        if key in given:
            if type(given[key]) is not type(DEFAULTS[key]) and not (
                    isinstance(DEFAULTS[key], float) and isinstance(given[key], int)
                    and not isinstance(given[key], bool)):
                raise ValueError(f"{path}: {key} must be like {DEFAULTS[key]!r}")
            config[key] = given[key]
    for name, rule in (given.get("rules") or {}).items():
        if not isinstance(rule, dict):
            raise ValueError(f"{path}: [rules.{name}] must be a table")
        try:
            config["rules"][name] = _rule_config(name, rule, config["rules"].get(name))
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
    return config


def _toml(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    return repr(value)


def default_toml() -> str:
    """``research/welfare.toml`` with every default written out and explained."""
    config = load_config(None)
    lines = ["# Welfare rules over the entity's state rows (brain/research/welfare.py,",
             "# docs/research/governance.md). Edit any value; delete a line to use its default.",
             "# A rule fires only when its condition has held for `seconds` over at least",
             "# `min_samples` state rows (`min_fraction` of them meeting it); `clear` is where",
             "# a run ends; `cooldown` is the least time between two firings of one rule;",
             "# `end_sessions` ends the open research sessions (reason \"welfare\").", "",
             f"enabled = {_toml(config['enabled'])}",
             f"alerts_kept = {_toml(config['alerts_kept'])}        # newest alerts kept in memory",
             f"max_gap = {_toml(config['max_gap'])}           # seconds without a state row that break a run",
             ""]
    for name, rule in config["rules"].items():
        lines.append(f"# {EXPLAINED.get(name, name)}")
        lines.append(f"[rules.{name}]")
        lines += [f"{key} = {_toml(value)}" for key, value in rule.items()]
        lines.append("")
    return "\n".join(lines)


def write_default_config(path: PathLike) -> bool:
    """Write the defaults to ``path`` unless a file is already there. Returns whether it
    wrote."""
    path = Path(path)
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(default_toml(), encoding="utf-8")
    return True


# ------------------------------------------------------------------ reading a state row
def read_channel(data: Dict[str, Any], name: str) -> Optional[float]:
    """A channel's value in a ``state`` row's data: the field, else
    ``interoception[name]``, else ``needs[name]``; None when absent or not a number."""
    for source in (data, data.get("interoception"), data.get("needs")):
        if isinstance(source, dict):
            value = source.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                return float(value)
    return None


def badness(data: Dict[str, Any]) -> Optional[float]:
    """How bad this moment is, 0..1: the mean of pain, 1 - health, distress (negative
    valence times arousal) and disturbance, of those the row has."""
    parts = []
    pain, health = read_channel(data, "pain"), read_channel(data, "health")
    valence, arousal = read_channel(data, "valence"), read_channel(data, "arousal")
    disturbance = read_channel(data, "disturbance")
    if pain is not None:
        parts.append(min(max(pain, 0.0), 1.0))
    if health is not None:
        parts.append(min(max(1.0 - health, 0.0), 1.0))
    if valence is not None and arousal is not None:
        parts.append(min(max(-valence, 0.0), 1.0) * min(max(arousal, 0.0), 1.0))
    if disturbance is not None:
        parts.append(min(max(disturbance, 0.0), 1.0))
    return sum(parts) / len(parts) if parts else None


def _sessions(value: Any) -> List[str]:
    if not value:
        return []
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


# ------------------------------------------------------------------ rules
@dataclass
class Firing:
    """A rule that fired: what it read and against what, how long it held, the message,
    whether it ends sessions (and which; ``None``: every open one), and anything more it
    says."""

    rule: str
    channel: str
    value: float
    threshold: float
    seconds: float
    message: str
    end_sessions: bool = False
    sessions: Optional[List[str]] = None             # None: every open session
    extra: Optional[Dict[str, Any]] = None


class Run:
    """A condition held over time. Starts at a sample that meets it, survives samples in
    the dead band (they count as samples, not as hits), ends at one that clears it or a
    gap of ``max_gap``. Fires once when it has lasted ``seconds`` over ``min_samples``
    samples, ``min_fraction`` of them hits, and ``cooldown`` has passed since it last
    fired; quiet until it clears."""

    def __init__(self, seconds: float, min_samples: int, min_fraction: float, cooldown: float,
                 max_gap: float):
        self.seconds, self.min_samples = float(seconds), int(min_samples)
        self.min_fraction, self.cooldown, self.max_gap = float(min_fraction), float(cooldown), float(max_gap)
        self.fired = False
        self.fired_at = float("-inf")
        self.last: Optional[float] = None
        self._reset()

    def _reset(self) -> None:
        self.since: Optional[float] = None
        self.samples = self.hits = 0

    def update(self, t: float, meets: bool, clears: bool) -> Optional[float]:
        """How long it has held, when it fires now; otherwise None."""
        if self.last is not None and t - self.last > self.max_gap:
            self.fired = False
            self._reset()
        self.last = t
        if self.fired:
            if clears:
                self.fired = False
                self._reset()
            return None
        if clears:
            self._reset()
            return None
        if self.since is None:
            if not meets:
                return None
            self.since = t
        self.samples += 1
        self.hits += int(meets)
        if (t - self.since >= self.seconds and self.samples >= self.min_samples
                and self.hits >= self.min_fraction * self.samples and t - self.fired_at >= self.cooldown):
            self.fired, self.fired_at = True, t
            return t - self.since
        return None


class Rule:
    """A welfare rule: its name and settings, and the longest gap between samples that still
    counts as one run (``max_gap``). Fed each state row by ``update``."""

    def __init__(self, name: str, config: Dict[str, Any], max_gap: float):
        self.name, self.config, self.max_gap = name, config, float(max_gap)

    def update(self, t: float, data: Dict[str, Any], sessions: List[str]) -> List[Firing]:
        """What this rule raises on one state row at time ``t``, with the sessions open
        then."""
        raise NotImplementedError


class Threshold(Rule):
    """A channel above (or below) a level, held."""

    def __init__(self, name, config, max_gap):
        super().__init__(name, config, max_gap)
        self.run = Run(config["seconds"], config["min_samples"], config["min_fraction"],
                       config["cooldown"], max_gap)
        self.up = config["kind"] == "above"

    def update(self, t, data, sessions):
        """The channel read from the row and held against its level (``Run``): a firing once
        it has held long enough."""
        value = read_channel(data, self.config["channel"])
        if value is None:
            return []
        level = self.config["above" if self.up else "below"]
        meets = value >= level if self.up else value <= level
        clears = value < self.config["clear"] if self.up else value > self.config["clear"]
        held = self.run.update(t, meets, clears)
        if held is None:
            return []
        words = "at or above" if self.up else "at or below"
        return [Firing(self.name, self.config["channel"], value, level, held,
                       f"{self.config['channel']} {words} {level:.2f} for {held:.0f} s (now {value:.2f})",
                       self.config["end_sessions"])]


class Distress(Rule):
    """Strongly negative valence with high arousal, held."""

    def __init__(self, name, config, max_gap):
        super().__init__(name, config, max_gap)
        self.run = Run(config["seconds"], config["min_samples"], config["min_fraction"],
                       config["cooldown"], max_gap)

    def update(self, t, data, sessions):
        """Valence and arousal read from the row and held against their levels (``Run``)."""
        valence, arousal = read_channel(data, "valence"), read_channel(data, "arousal")
        if valence is None or arousal is None:
            return []
        c = self.config
        meets = valence <= c["valence_below"] and arousal >= c["arousal_above"]
        clears = valence > c["clear_valence"] or arousal < c["clear_arousal"]
        held = self.run.update(t, meets, clears)
        if held is None:
            return []
        return [Firing(self.name, "valence", valence, c["valence_below"], held,
                       f"distress: valence {valence:+.2f} with arousal {arousal:.2f} for {held:.0f} s",
                       c["end_sessions"], extra={"arousal": arousal, "arousal_threshold": c["arousal_above"]})]


class Falling(Rule):
    """A channel's recent median fallen ``drop`` below its highest in ``window``."""

    def __init__(self, name, config, max_gap):
        super().__init__(name, config, max_gap)
        self.raw: Deque[float] = deque(maxlen=max(int(config["smooth"]), 1))
        self.smoothed: Deque[Tuple[float, float]] = deque()
        self.fired = False
        self.fired_at = float("-inf")
        self.last: Optional[float] = None

    def update(self, t, data, sessions):
        """The channel's median over the last ``smooth`` samples, against its highest median
        in the last ``window`` seconds: fires when it has fallen by ``drop``, again only
        after it has come back within half of that and ``cooldown`` has passed."""
        value = read_channel(data, self.config["channel"])
        if value is None:
            return []
        if self.last is not None and t - self.last > self.max_gap:
            self.raw.clear()
            self.smoothed.clear()
            self.fired = False
        self.last = t
        self.raw.append(value)
        if len(self.raw) < self.raw.maxlen:
            return []
        # The median of the last ``smooth`` samples (the upper one of an even count).
        now = sorted(self.raw)[len(self.raw) // 2]
        self.smoothed.append((t, now))
        while self.smoothed and t - self.smoothed[0][0] > self.config["window"]:
            self.smoothed.popleft()
        peak_t, peak = max(self.smoothed, key=lambda item: item[1])
        drop = peak - now
        if self.fired:
            if drop < self.config["drop"] / 2:
                self.fired = False
            return []
        if drop >= self.config["drop"] and t - self.fired_at >= self.config["cooldown"]:
            self.fired, self.fired_at = True, t
            channel = self.config["channel"]
            return [Firing(self.name, channel, now, self.config["drop"], t - peak_t,
                           f"{channel} fell from {peak:.2f} to {now:.2f} in {t - peak_t:.0f} s",
                           self.config["end_sessions"], extra={"from": peak})]
        return []


class _Trend:
    """Running sums for a least-squares line of y against t over a sliding window."""

    def __init__(self, origin: float):
        self.origin = origin
        self.points: Deque[Tuple[float, float]] = deque()
        self.n = self.st = self.sy = self.stt = self.syy = self.sty = 0.0
        self.fired = False
        self.last = origin                           # when it last had a sample (absolute)

    def _add(self, t: float, y: float, sign: float) -> None:
        self.n += sign
        self.st += sign * t
        self.sy += sign * y
        self.stt += sign * t * t
        self.syy += sign * y * y
        self.sty += sign * t * y

    def add(self, t: float, y: float, window: float) -> None:
        """Add a sample at ``t`` (absolute) and drop the samples older than ``window``
        seconds before it."""
        t -= self.origin
        self.points.append((t, y))
        self._add(t, y, 1.0)
        while self.points and t - self.points[0][0] > window:
            old_t, old_y = self.points.popleft()
            self._add(old_t, old_y, -1.0)

    def fit(self) -> Tuple[float, float, float]:
        """(slope per second, correlation, span in seconds)."""
        if self.n < 2:
            return 0.0, 0.0, 0.0
        vt = self.stt - self.st * self.st / self.n
        vy = self.syy - self.sy * self.sy / self.n
        cov = self.sty - self.st * self.sy / self.n
        if vt <= 1e-12:
            return 0.0, 0.0, 0.0
        slope = cov / vt
        r = cov / math.sqrt(vt * vy) if vy > 1e-12 else 0.0
        return slope, r, self.points[-1][0] - self.points[0][0]


class Worsening(Rule):
    """Within a research session, how bad it is rising steadily."""

    def __init__(self, name, config, max_gap):
        super().__init__(name, config, max_gap)
        self.trends: Dict[str, _Trend] = {}

    def update(self, t, data, sessions):
        """For each open session, how bad it is (``badness``) fitted against time over the
        last ``window`` seconds: fires once per session when the fitted rise over at least
        ``min_seconds`` reaches ``rise`` with a correlation of at least ``correlation``. A
        session not seen for an hour is forgotten."""
        y = badness(data)
        if y is None:
            return []
        c, fired = self.config, []
        for sid in sessions:
            trend = self.trends.get(sid)
            if trend is not None and not trend.fired and t - trend.last > self.max_gap:
                trend = None                         # a gap (the life stopped): fit afresh
            if trend is None:
                trend = self.trends[sid] = _Trend(t)
            trend.add(t, y, c["window"])
            trend.last = t
            if trend.fired or trend.n < c["min_samples"]:
                continue
            slope, r, span = trend.fit()
            if span >= c["min_seconds"] and r >= c["correlation"] and slope * span >= c["rise"]:
                trend.fired = True
                fired.append(Firing(self.name, "badness", y, c["rise"], span,
                                    f"session {sid} worsening steadily: +{slope * span:.2f} over "
                                    f"{span:.0f} s (r = {r:.2f}; now {y:.2f})",
                                    c["end_sessions"], sessions=[sid],
                                    extra={"slope_per_minute": slope * 60.0, "correlation": r}))
        for sid in [s for s, trend in self.trends.items() if t - trend.last > 3600.0]:
            del self.trends[sid]                                         # sessions long gone
        return fired


RULES = {"above": Threshold, "below": Threshold, "distress": Distress, "falling": Falling,
         "worsening": Worsening}


# ------------------------------------------------------------------ the monitor
class WelfareMonitor:
    """The rules, fed ``state`` rows by ``observe`` (a record listener)."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, record=None,
                 alerts_path: Optional[PathLike] = None, log: Callable[[str], None] = print,
                 time_of: Optional[Callable[[Dict[str, Any]], float]] = None):
        self.config = config if config is not None else load_config(None)
        #: When a row happened for the rules: its ``t``, or the being's own lived time.
        self.time_of = time_of
        self.enabled = bool(self.config["enabled"])
        self.record = record
        self.alerts_path = Path(alerts_path) if alerts_path is not None else None
        self.alerts: Deque[Dict[str, Any]] = deque(maxlen=int(self.config["alerts_kept"]))
        # The newest alerts kept before this start too: the research API and the writer's
        # ``alerts`` answer from here, and a restart (a reboot, an update) must not make an
        # alert of a minute ago vanish from what researchers see.
        if self.alerts_path is not None:
            self.alerts.extend(_read_alerts_file(self.alerts_path, self.alerts.maxlen or 0))
        self._alerts_lock = threading.Lock()            # the page reads while the life writes
        self.on_alert: List[Callable[[Dict[str, Any]], None]] = []
        self.log = log
        self.errors: Dict[str, str] = {}
        self.rules = [RULES[rule["kind"]](name, rule, self.config["max_gap"])
                      for name, rule in self.config["rules"].items() if rule["enabled"]]

    def observe(self, row: Dict[str, Any]) -> None:
        """A record row: ``state`` rows go through every rule; others are ignored."""
        if not self.enabled or row.get("kind") != "state":
            return
        data = row.get("data") or {}
        t = float(self.time_of(row) if self.time_of is not None else row.get("t") or 0.0)
        sessions = _sessions(row.get("session"))
        for rule in self.rules:
            if rule.name in self.errors:
                continue
            try:
                firings = rule.update(t, data, sessions)
            except Exception as error:  # noqa: BLE001 — one broken rule must not stop the rest
                self.errors[rule.name] = f"{type(error).__name__}: {error}"
                self._say(f"welfare rule {rule.name} stopped after an error: {self.errors[rule.name]}")
                continue
            for firing in firings:
                self._act(firing, row)

    def _say(self, text: str) -> None:
        self.log(f"[welfare] {text}")
        if self.record is not None:
            try:
                self.record.note(text)
            except Exception:  # noqa: BLE001 — a closed record: said on the log alone
                pass

    def _act(self, firing: Firing, row: Dict[str, Any]) -> None:
        """Carry out a firing: its ``welfare`` row, kept in the alerts (and their file),
        said in the log, the targeted sessions ended (reason ``welfare``) when the rule ends
        sessions, and every alert hook called."""
        open_now = (sorted(self.record.open_sessions) if self.record is not None
                    else _sessions(row.get("session")))
        targets = [s for s in (firing.sessions if firing.sessions is not None else open_now)
                   if s in open_now]
        action = "end_sessions" if firing.end_sessions and targets else "alert"
        data = {"channel": firing.channel, "value": round(firing.value, 6), "rule": firing.rule,
                "action": action, "threshold": firing.threshold, "seconds": round(firing.seconds, 3),
                "sessions": targets, "message": firing.message, **(firing.extra or {})}
        written = None
        if self.record is not None:
            written = self.record.event("welfare", data, tick=row.get("tick"))
        alert = {"t": written["t"] if written else row.get("t"), "seq": written["seq"] if written else None,
                 "state_seq": row.get("seq"), **data}
        with self._alerts_lock:
            self.alerts.append(alert)
        if self.alerts_path is not None:
            try:
                self.alerts_path.parent.mkdir(parents=True, exist_ok=True)
                with self.alerts_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(alert, ensure_ascii=False) + "\n")
            except OSError as error:
                self.log(f"[welfare] could not keep the alert in {self.alerts_path}: {error}")
        self.log(f"[welfare] {firing.message}" + (f"; ended {', '.join(targets)}" if action == "end_sessions" else ""))
        if action == "end_sessions" and self.record is not None:
            for sid in targets:
                try:
                    self.record.end(sid, reason="welfare")
                except KeyError:
                    pass                                     # ended meanwhile
        for hook in list(self.on_alert):
            try:
                hook(alert)
            except Exception as error:  # noqa: BLE001 — a page's hook never costs the alert
                self.log(f"[welfare] an alert hook failed: {type(error).__name__}: {error}")

    def newest(self, count: int = 20) -> List[Dict[str, Any]]:
        """The newest alerts, newest last (for the page's API; safe from any thread)."""
        with self._alerts_lock:
            return list(self.alerts)[-int(count):] if count > 0 else []


_CURRENT: Optional[WelfareMonitor] = None


def current() -> Optional[WelfareMonitor]:
    """The monitor ``attach`` made in this process, if any (the page's API reads it)."""
    return _CURRENT


def attach(record, config_path: Optional[PathLike] = None, alerts_path: Optional[PathLike] = None,
           log: Callable[[str], None] = print,
           time_of: Optional[Callable[[Dict[str, Any]], float]] = None) -> WelfareMonitor:
    """Watch ``record``'s state rows: the one line a life calls once its record is open.
    ``config_path`` defaults to ``<record root>/welfare.toml`` (the defaults when it is
    absent; a mistake in it is an error that stops the start, said plainly); alerts go
    to ``<record root>/alerts.jsonl``. ``time_of``: the time a row happened for the
    rules, when it is not the row's ``t`` (a fork's lived time)."""
    global _CURRENT
    root = Path(record.root)
    config = load_config(Path(config_path) if config_path is not None else root / CONFIG_NAME)
    monitor = WelfareMonitor(config, record=record,
                             alerts_path=Path(alerts_path) if alerts_path is not None else root / ALERTS_NAME,
                             log=log, time_of=time_of)
    if monitor.enabled:
        record.listeners.append(monitor.observe)
    if time_of is None:
        # The life's monitor, not a fork's: a fork's ``time_of`` holds the fork's whole
        # life (brain, world, films), which this global kept alive after it closed.
        _CURRENT = monitor
    return monitor


def read_alerts(root: PathLike = DEFAULT_ROOT, limit: int = 20) -> List[Dict[str, Any]]:
    """The newest alerts kept in ``<root>/alerts.jsonl``, newest last."""
    return _read_alerts_file(Path(root) / ALERTS_NAME, limit)


def _read_alerts_file(path: Path, limit: int) -> List[Dict[str, Any]]:
    """The last ``limit`` alerts in the file at ``path`` (none when it cannot be read; bad
    lines skipped)."""
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError:                      # none yet, or not this account's to read
        return []
    kept: Deque[Dict[str, Any]] = deque(maxlen=max(int(limit), 0))
    with handle:
        for line in handle:
            if line.strip():
                try:
                    kept.append(json.loads(line))
                except ValueError:
                    continue
    return list(kept)


def replay(root: PathLike = DEFAULT_ROOT, config: Optional[Dict[str, Any]] = None,
           start: Optional[float] = None, end: Optional[float] = None) -> List[Dict[str, Any]]:
    """What the rules (``config``; the defaults if None) would have raised over the
    record's state rows between ``start`` and ``end``. Writes nothing."""
    monitor = WelfareMonitor(config, record=None, alerts_path=None, log=lambda text: None)
    for row in rows(root, start=start, end=end, kinds=["state"]):
        monitor.observe(row)
    return list(monitor.alerts)


# ------------------------------------------------------------------ the command line
def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: write the ``defaults``, show the newest ``alerts``, or ``replay``
    the rules over the record."""
    parser = argparse.ArgumentParser(prog="python -m brain.research.welfare",
                                     description="Welfare rules over the entity's state.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the record's folder")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("defaults", help=f"write <root>/{CONFIG_NAME} with every default explained")
    show = sub.add_parser("alerts", help="the newest alerts")
    show.add_argument("-n", type=int, default=20)
    again = sub.add_parser("replay", help="what the rules would have raised over the record")
    again.add_argument("--config", type=Path, default=None,
                       help=f"a welfare TOML (default <root>/{CONFIG_NAME}, or the defaults)")
    args = parser.parse_args(argv)
    if args.command == "defaults":
        path = args.root / CONFIG_NAME
        print(f"Wrote {path}." if write_default_config(path) else f"{path} exists; left as it is.")
        return 0
    if args.command == "alerts":
        for alert in read_alerts(args.root, args.n):
            when = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(float(alert.get("t") or 0)))
            print(f"{when} UTC  {alert.get('rule')}: {alert.get('message')}  [{alert.get('action')}]")
        return 0
    config = load_config(args.config if args.config is not None else args.root / CONFIG_NAME)
    for alert in replay(args.root, config):
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(float(alert.get("t") or 0)))
        print(f"{when} UTC  {alert['rule']}: {alert['message']}  [{alert['action']}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
