"""Trajectories: each measure across its life, with its uncertainty, its trend, the days its
regime changed, its plateaus, and how development periods compare.

A trajectory (``milestones.toml``, ``[[trajectory]]``) is one number per measured day: a
battery's result field (``measure`` + ``path``: the mean of that day's measurements), or
something about its own words (``source = "speech"``: utterances, mean length, known
words used, cumulative vocabulary, questions). For each one:

* **the daily series**, with a 95% t-interval for the day when it was measured more than
  once (or, for the length of its utterances, over that day's utterances);
* **the trend**: the mean of the daily values in a centred window ``smooth_days`` wide
  (in days of age, so a missing day is missing, not interpolated), and its **confidence
  band**: the 95% t-interval of that mean (shown where the window holds three values or
  more);
* **change points** by binary segmentation: the split of the series into two parts that
  most reduces the squared error (``k(n-k)/n (mean_after - mean_before)^2``, each part at
  least ``min_segment`` measured days), kept only if a **permutation test** of the
  largest such statistic over shuffled orders gives p < ``alpha``; each part is then
  searched again (at ``alpha / 2**depth``), up to ``max_changes``. Under no change, shuffling changes nothing, so a
  series without one is called changed in about ``alpha`` of cases (the tests check
  this); a gradual climb also splits, and the trend shows which it was;
* **segments** between change points, each with its slope and a permutation test of it:
  ``rising``, ``falling``, or level; a level segment of ``plateau_days`` days or more is
  a **plateau**;
* a **version change** of the instrument (a new battery version) is flagged where it
  falls within a day of a change point: then the instrument, not the entity, may have
  changed.

``compare_periods`` compares consecutive development periods (``[periods]``: blocks of
``length_days``, or named ``[[period]]`` spans) with ``analysis.compare``: difference,
Hedges' g, Cliff's delta and a permutation p, with daily values as the unit.
"""

from __future__ import annotations

import dataclasses
import math
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .analysis import ResearchData, compare
from .milestones import (Definitions, Life, TrajectorySpec, _number, is_question, life_of, load_definitions,
                         rows_of, speech, value_at)

#: Two-sided 97.5% Student t quantiles by degrees of freedom (no SciPy here).
_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
         2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
         2.045, 2.042)
SPOKEN = ("reply", "speech", "draft")


def t975(df: int) -> float:
    """The two-sided 95% Student t quantile (97.5th percentile) for ``df`` degrees of
    freedom: from the table up to 30, then ``1.96 + 2.4 / df``, a close approximation
    beyond; ``NaN`` below 1."""
    if df < 1:
        return float("nan")
    return _T975[df - 1] if df <= len(_T975) else 1.96 + 2.4 / df


# ------------------------------------------------------------------ results
@dataclass
class ChangePoint:
    """The series changed regime at ``age`` (the first day of the new regime); ``before``
    and ``after`` are the means of the segments on either side, as finally cut; ``p`` the
    permutation p-value of the split when it was found."""

    age: int
    day: str
    index: int
    before: float
    after: float
    p: float
    statistic: float
    version_change: bool = False

    def describe(self) -> str:
        """The change point in one line: when, the means on either side, and its p."""
        return (f"day {self.age} ({self.day}): {self.before:.3g} -> {self.after:.3g}, permutation p = {self.p:.3g}"
                + ("; the instrument's version changed here too" if self.version_change else ""))


@dataclass
class Segment:
    """A stretch of a trajectory between change points: its ages, how many days it holds,
    its mean and slope (per day of age), the permutation p of that slope, and what it is
    (``rising``, ``falling``, ``plateau`` when long and flat, or ``level``)."""

    from_age: int
    to_age: int
    n: int
    mean: float
    slope: float                       # per day of age
    p_trend: Optional[float]
    kind: str                          # plateau | rising | falling | level

    @property
    def days(self) -> int:
        """How many days of age it spans, both ends included."""
        return self.to_age - self.from_age + 1


@dataclass
class Trajectory:
    """One measure's (or its speech's) value by age: the daily series with its trend and
    band, the change points found in it, the segments between them, where the instrument's
    version changed, and the milestone it belongs beside."""

    label: str
    key: str
    source: str
    series: pd.DataFrame               # day, age, n, value, sd, lo, hi, chance, trend, band_lo, band_hi, version
    change_points: List[ChangePoint] = field(default_factory=list)
    segments: List[Segment] = field(default_factory=list)
    version_changes: List[Tuple[int, str]] = field(default_factory=list)
    milestone: str = ""
    chance_label: str = ""
    note: str = ""

    @property
    def plateaus(self) -> List[Segment]:
        """The segments that are plateaus."""
        return [s for s in self.segments if s.kind == "plateau"]

    def as_dict(self) -> Dict[str, Any]:
        """The trajectory as plain values (for JSON)."""
        series = self.series.replace({np.nan: None}).to_dict(orient="records")
        return {"label": self.label, "key": self.key, "source": self.source, "milestone": self.milestone,
                "chance": self.chance_label, "note": self.note, "series": series,
                "change_points": [dataclasses.asdict(c) for c in self.change_points],
                "segments": [dataclasses.asdict(s) for s in self.segments],
                "version_changes": [list(v) for v in self.version_changes]}


# ------------------------------------------------------------------ statistics
def split_statistics(values: np.ndarray, min_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """For each row of ``values`` (one series per row) and each split leaving at least
    ``min_size`` values on each side: ``k(n-k)/n (mean_after - mean_before)^2``, the
    squared error a step at ``k`` removes. Returns the split positions and the matrix."""
    x = np.atleast_2d(np.asarray(values, dtype=float))
    n = x.shape[1]
    k = np.arange(min_size, n - min_size + 1)
    if not len(k):
        return k, np.zeros((x.shape[0], 0))
    sums = np.cumsum(x, axis=1)
    left = sums[:, k - 1]
    total = sums[:, -1:]
    before, after = left / k, (total - left) / (n - k)
    return k, k * (n - k) / n * (after - before) ** 2


def split_test(values: Sequence[float], min_size: int, permutations: int,
               rng: np.random.Generator) -> Tuple[int, float, float]:
    """The best single split of a series and its permutation p-value: the largest
    statistic over shuffled orders against the observed largest (p = (k + 1) / (P + 1))."""
    x = np.asarray(values, dtype=float)
    positions, stats = split_statistics(x, min_size)
    if not len(positions):
        return 0, 0.0, 1.0
    best = int(np.argmax(stats[0]))
    observed = float(stats[0, best])
    extreme, done = 0, 0
    chunk = max(1, 2_000_000 // max(1, len(x)))
    while done < permutations:
        count = min(chunk, permutations - done)
        shuffled = rng.permuted(np.tile(x, (count, 1)), axis=1)
        _, null = split_statistics(shuffled, min_size)
        extreme += int(np.sum(null.max(axis=1) >= observed - 1e-12 * max(1.0, abs(observed))))
        done += count
    return int(positions[best]), observed, (extreme + 1) / (permutations + 1)


def change_points(values: Sequence[float], min_size: int = 7, alpha: float = 0.05, permutations: int = 999,
                  seed: int = 0, max_changes: int = 3) -> List[Tuple[int, float, float, float, float]]:
    """Binary segmentation with a permutation test at each step: ``(index, p, statistic,
    mean before, mean after)`` per change point, in order; ``index`` is the first value of
    the new regime. The whole series is tested at ``alpha``; each part a change point
    leaves is searched again at ``alpha / 2**depth`` (Bonferroni over the parts at that
    depth), so a series with one real change seldom gets a spurious second one. NaNs
    must be removed first."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    found: List[Tuple[int, float, float, float, float]] = []
    queue: List[Tuple[int, int, int]] = [(0, len(x), 0)]
    while queue and len(found) < max_changes:
        lo, hi, depth = queue.pop(0)
        part = x[lo:hi]
        if len(part) < 2 * min_size or float(np.ptp(part)) == 0.0:
            continue
        k, statistic, p = split_test(part, min_size, permutations, rng)
        if p < alpha / 2 ** depth:
            found.append((lo + k, p, statistic, float(part[:k].mean()), float(part[k:].mean())))
            queue += [(lo, lo + k, depth + 1), (lo + k, hi, depth + 1)]
    return sorted(found)


def trend_test(ages: Sequence[float], values: Sequence[float], permutations: int,
               rng: np.random.Generator) -> Tuple[float, Optional[float]]:
    """The least-squares slope per day and a permutation p-value of its correlation with
    age (two-sided). None: fewer than four values."""
    a, v = np.asarray(ages, dtype=float), np.asarray(values, dtype=float)
    if len(v) < 4 or float(np.ptp(a)) == 0.0:
        return 0.0, None
    a0, v0 = a - a.mean(), v - v.mean()
    slope = float((a0 * v0).sum() / (a0 * a0).sum())
    if float(np.ptp(v)) == 0.0:
        return slope, 1.0
    observed = abs(float((a0 * v0).sum()))
    shuffled = rng.permuted(np.tile(v0, (permutations, 1)), axis=1)
    null = np.abs(shuffled @ a0)
    return slope, (int(np.sum(null >= observed - 1e-12 * max(1.0, observed))) + 1) / (permutations + 1)


# ------------------------------------------------------------------ series
def measure_points(rows: Sequence[Dict[str, Any]], spec: TrajectorySpec) -> pd.DataFrame:
    """One row per measurement: seq, day, version, value, chance."""
    out = []
    for row in rows:
        if row["kind"] != "measure" or row["data"].get("name") != spec.measure:
            continue
        result = row["data"].get("result")
        value = _number(value_at(result, spec.path))
        if value is None:
            continue
        if isinstance(spec.chance, (int, float)) and not isinstance(spec.chance, bool):
            chance = float(spec.chance)
        elif isinstance(spec.chance, str) and spec.chance:
            chance = _number(value_at(result, spec.chance))
        else:
            chance = None
        out.append({"seq": row["seq"], "day": row["day"], "version": str(row["data"].get("version") or ""),
                    "value": value, "chance": chance})
    return pd.DataFrame(out, columns=["seq", "day", "version", "value", "chance"])


def speech_daily(rows: Sequence[Dict[str, Any]], life: Life, measure: str) -> pd.DataFrame:
    """Its own spoken words per active day (``reply`` it worded itself, ``speech``,
    ``draft``): ``utterances``, ``mlu`` (mean words per utterance, with the day's spread),
    ``words`` (distinct known words used), ``vocabulary`` (distinct known words used so
    far), ``questions``."""
    said, _ = speech(rows)
    spoken = [u for u in said if u.voice in SPOKEN]
    by_day: Dict[str, list] = {}
    for u in spoken:
        by_day.setdefault(u.day, []).append(u)
    out, seen = [], set()
    for day in life.active:
        key = day.isoformat()
        mine = by_day.get(key, [])
        lengths = [len(u.words) for u in mine if u.words]
        used = {w for u in mine for w in u.known}
        seen |= used
        value: Optional[float]
        sd = None
        if measure == "utterances":
            value = float(len(mine))
        elif measure == "mlu":
            value = float(np.mean(lengths)) if lengths else None
            sd = float(np.std(lengths, ddof=1)) if len(lengths) > 1 else None
        elif measure == "words":
            value = float(len(used))
        elif measure == "vocabulary":
            value = float(len(seen))
        else:
            value = float(sum(1 for u in mine if is_question(u)))
        if value is None:
            continue
        n = len(lengths) if measure == "mlu" else 1
        out.append({"day": key, "version": "", "n": n, "value": value, "sd": sd, "chance": None})
    return pd.DataFrame(out, columns=["day", "version", "n", "value", "sd", "chance"])


def daily_series(points: pd.DataFrame, life: Life) -> pd.DataFrame:
    """Per measured day: n, the mean value, its SD and 95% t-interval (n >= 2), chance,
    and the instrument's version (the last that day)."""
    columns = ["day", "age", "n", "value", "sd", "lo", "hi", "chance", "version"]
    if points.empty:
        return pd.DataFrame(columns=columns)
    if "n" in points and "sd" in points:                  # already one row per day (speech)
        frame = points.copy()
    else:
        grouped = points.groupby("day", sort=True)
        frame = grouped["value"].agg(n="count", value="mean", sd="std").reset_index()
        frame["chance"] = grouped["chance"].apply(lambda c: c.dropna().mean() if c.notna().any() else np.nan).values
        frame["version"] = grouped["version"].agg("last").values
    frame["age"] = [life.age(d) for d in frame["day"]]
    frame = frame[frame["age"] >= 0].sort_values("age").reset_index(drop=True)
    sd = pd.to_numeric(frame["sd"], errors="coerce")
    n = frame["n"].astype(float)
    half = np.array([t975(int(k) - 1) if k >= 2 else np.nan for k in n]) * sd / np.sqrt(n)
    frame["lo"], frame["hi"] = frame["value"] - half, frame["value"] + half
    frame["chance"] = pd.to_numeric(frame["chance"], errors="coerce")
    return frame[columns]


def smooth(frame: pd.DataFrame, days: int) -> pd.DataFrame:
    """The trend (centred mean over ``days`` days of age) and its 95% band."""
    frame = frame.copy()
    ages = frame["age"].to_numpy(float)
    values = frame["value"].to_numpy(float)
    half = (max(1, int(days)) - 1) / 2.0
    trend, low, high = [], [], []
    for age in ages:
        inside = values[(np.abs(ages - age) <= half + 1e-9) & np.isfinite(values)]
        mean = float(inside.mean()) if len(inside) else np.nan
        trend.append(mean)
        if len(inside) >= 3:
            spread = t975(len(inside) - 1) * float(inside.std(ddof=1)) / math.sqrt(len(inside))
            low.append(mean - spread)
            high.append(mean + spread)
        else:
            low.append(np.nan)
            high.append(np.nan)
    frame["trend"], frame["band_lo"], frame["band_hi"] = trend, low, high
    return frame


def _seed(seed: int, key: str) -> int:
    return (int(seed) * 1_000_003 + zlib.crc32(key.encode("utf-8"))) % (2 ** 32)


def segments_of(frame: pd.DataFrame, cuts: Sequence[int], settings: Dict[str, Any],
                rng: np.random.Generator) -> List[Segment]:
    """The segments between ``cuts`` (row positions in ``frame``), each judged by a
    permutation test of its trend: ``rising`` or ``falling`` when the slope is significant
    at ``alpha``, a ``plateau`` when it is not and the segment spans at least
    ``plateau_days`` days, else ``level`` (too short, or under four values: untested)."""
    bounds = [0] + list(cuts) + [len(frame)]
    out = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        part = frame.iloc[lo:hi]
        if part.empty:
            continue
        slope, p = trend_test(part["age"], part["value"], int(settings["permutations"]), rng)
        span = int(part["age"].iloc[-1]) - int(part["age"].iloc[0]) + 1
        if p is not None and p < float(settings["alpha"]):
            kind = "rising" if slope > 0 else "falling"
        elif span >= int(settings["plateau_days"]) and p is not None:
            kind = "plateau"
        else:
            kind = "level"
        out.append(Segment(int(part["age"].iloc[0]), int(part["age"].iloc[-1]), len(part),
                           float(part["value"].mean()), slope, p, kind))
    return out


def trajectory(spec: TrajectorySpec, rows: Sequence[Dict[str, Any]], life: Life, settings: Dict[str, Any],
               seed: int = 0) -> Trajectory:
    """One trajectory: its daily series, trend and band, change points and segments."""
    if spec.source == "speech":
        frame = daily_series(speech_daily(rows, life, spec.field), life)
        chance_label = ""
    else:
        frame = daily_series(measure_points(rows, spec), life)
        chance_label = spec.chance_label or (f"{spec.chance:g}" if isinstance(spec.chance, (int, float)) and
                                             not isinstance(spec.chance, bool) else str(spec.chance or ""))
    out = Trajectory(spec.label, spec.key, spec.source, frame, milestone=spec.milestone, chance_label=chance_label)
    if frame.empty:
        out.note = ("no measurements" if spec.source == "measure" else "it has said nothing in its own words yet")
        out.series = smooth(frame.assign(value=pd.Series(dtype=float)), int(settings["smooth_days"]))
        return out
    frame = frame[np.isfinite(frame["value"].to_numpy(float))].reset_index(drop=True)
    frame = smooth(frame, int(settings["smooth_days"]))
    out.series = frame
    versions = frame["version"].fillna("").astype(str).tolist()
    out.version_changes = [(int(frame["age"].iloc[i]), versions[i]) for i in range(1, len(versions))
                           if versions[i] and versions[i - 1] and versions[i] != versions[i - 1]]
    rng = np.random.default_rng(_seed(seed, spec.key))
    found = change_points(frame["value"].to_numpy(float), int(settings["min_segment"]), float(settings["alpha"]),
                          int(settings["permutations"]), _seed(seed, spec.key), int(settings["max_changes"]))
    for index, p, statistic, before, after in found:
        age = int(frame["age"].iloc[index])
        moved = any(abs(age - a) <= 1 for a, _ in out.version_changes)
        out.change_points.append(ChangePoint(age, str(frame["day"].iloc[index]), index, before, after, p, statistic,
                                             moved))
    out.segments = segments_of(frame, [c.index for c in out.change_points], settings, rng)
    for point, (left, right) in zip(out.change_points, zip(out.segments[:-1], out.segments[1:])):
        point.before, point.after = left.mean, right.mean      # the regimes on either side, as finally cut
    if len(frame) < 2 * int(settings["min_segment"]):
        out.note = (f"{len(frame)} measured days: change points need at least {2 * int(settings['min_segment'])}")
    return out


def trajectories(data: ResearchData, definitions: Optional[Definitions] = None, seed: int = 0,
                 rows: Optional[Sequence[Dict[str, Any]]] = None, life: Optional[Life] = None) -> List[Trajectory]:
    """Every ``[[trajectory]]`` in the definitions over ``data``."""
    definitions = definitions or load_definitions()
    rows = rows if rows is not None else rows_of(data)
    life = life if life is not None else life_of(data, rows, definitions)
    if life is None:
        return []
    return [trajectory(spec, rows, life, definitions.settings, seed) for spec in definitions.trajectories]


# ------------------------------------------------------------------ periods
def periods_of(definitions: Definitions, life: Optional[Life]) -> List[Tuple[str, int, int]]:
    """``(name, from_age, to_age)`` (``to_age`` excluded): the named ``[[period]]`` spans,
    or blocks of ``length_days`` covering its life."""
    if definitions.periods.get("list"):
        return list(definitions.periods["list"])
    if life is None:
        return []
    length = max(1, int(definitions.periods.get("length_days", 30)))
    out, start = [], 0
    while start <= life.span:
        out.append((f"{start}–{start + length - 1}", start, start + length))
        start += length
    return out


def compare_periods(series: Sequence[Trajectory], definitions: Definitions, life: Optional[Life],
                    seed: int = 0) -> pd.DataFrame:
    """Consecutive development periods compared, per trajectory: daily values in each
    period, ``analysis.compare`` (difference of means, Hedges' g, Cliff's delta, a
    two-sided permutation p)."""
    columns = ["trajectory", "key", "period_a", "period_b", "n_a", "n_b", "mean_a", "mean_b", "difference",
               "hedges_g", "cliffs_delta", "p"]
    spans = periods_of(definitions, life)
    out = []
    permutations = max(999, int(definitions.settings["permutations"]))
    for item in series:
        frame = item.series
        if frame.empty:
            continue
        groups = [(name, frame.loc[(frame["age"] >= lo) & (frame["age"] < hi), "value"].dropna().to_numpy(float))
                  for name, lo, hi in spans]
        for (name_a, a), (name_b, b) in zip(groups[:-1], groups[1:]):
            if len(a) < 2 or len(b) < 2:
                continue
            result = compare(a, b, permutations=permutations, seed=_seed(seed, item.key + name_a), label_a=name_a,
                             label_b=name_b, unit="day",
                             note="Daily values of one life: neighbouring days are not independent.")
            out.append({"trajectory": item.label, "key": item.key, "period_a": name_a, "period_b": name_b,
                        "n_a": result.n_a, "n_b": result.n_b, "mean_a": result.mean_a, "mean_b": result.mean_b,
                        "difference": result.difference, "hedges_g": result.hedges_g,
                        "cliffs_delta": result.cliffs_delta, "p": result.p})
    return pd.DataFrame(out, columns=columns)
